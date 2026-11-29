#!/usr/bin/env python3
"""Adapt a completed LIO-SAM archive to the original Go2 navigation map contract."""
import argparse
import csv
import fcntl
import hashlib
import inspect
import json
import math
import os
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import yaml

from prepare_map import apply, point_array, read_json, rigid, transforms

HERE = Path(__file__).resolve().parent
GO2 = HERE / 'original_go2' / 'go2_3d'
NOETIC = HERE.parent / 'noetic'
sys.path.insert(0, str(NOETIC))
sys.path.insert(0, str(GO2))
from surveyed_corridor import index_from_document, read_document
from corridor_reference import trajectory_reference
from denoise import clean_directory
from geometry import ObservedGrid, quaternion_from_matrix
from ground import floor_and_obstacles
from map_library import map_name, validate_bundle
from map_start import validate_start_pose
from mapping_store import _keys
from navigation_grid import current_settings
from terrain import build_terrain, load_terrain, GroundWithRoadReference, TerrainModel
from live_ground import ground_candidates, grounded_components
from corridor_boundary import (export_boundary, validate_boundary, polygon_cells,
                               recorded_footprint_cells, PADDED_FOOTPRINT)


class Progress:
    """Keep preparation visible on stderr; stdout is the cache-path protocol."""
    def __init__(self, stage, total):
        self.stage, self.total = stage, total
        self.started = self.last = time.monotonic()
        self.report(0, force=True)

    def report(self, done, force=False):
        now = time.monotonic()
        if force or done == self.total or now - self.last >= 5.:
            print(f'{self.stage}: {done:,}/{self.total:,} '
                  f'({100.*done/max(1,self.total):.1f}%)，耗时 {now-self.started:.1f}s',
                  file=sys.stderr, flush=True)
            self.last = now


def cache_key(version, inputs, *, geometry_only=False):
    digest = hashlib.sha256()
    digest.update(b'go2-prepared-geometry-v1' if geometry_only else b'go2-navigation-cache-v2')
    # The container always sees /map_source. Include actual per-version input
    # identities and the original grid policy used to generate the cached map.
    dependencies = [Path(__file__), HERE / 'prepare_map.py', HERE / 'corridor_reference.py',
                 NOETIC / 'surveyed_corridor.py', NOETIC / 'corridor_export.py',
                 *[GO2 / p for p in ('geometry.py', 'grid_io.py', 'ground.py', 'terrain.py', 'live_ground.py', 'denoise.py',
                                     'free_space.py', 'navigation_grid.py',
                                     'navigation_grid.yaml', 'navigation_filter.yaml', 'map_start.py',
                                     'mapping_store.py')]]
    # Only the map voxel size is consumed by trace_archive. Localization timing,
    # scan ranges and matching settings must not invalidate a completed map.
    dense = yaml.safe_load((GO2 / 'gicp_dense.yaml').read_text())['go2_gicp']['ros__parameters']
    voxel = float(dense['map_voxel_size'])
    if not np.isfinite(voxel) or voxel <= 0:
        raise ValueError('map_voxel_size must be finite and positive')
    digest.update(repr(('map_voxel_size', voxel)).encode())
    if geometry_only:
        # Only these boundary primitives contribute to the expensive geometry.
        # Gradient/export-policy fixes must not reaggregate millions of points.
        digest.update(inspect.getsource(polygon_cells).encode())
        digest.update(inspect.getsource(recorded_footprint_cells).encode())
        digest.update(PADDED_FOOTPRINT.tobytes())
    else:
        dependencies.append(GO2/'corridor_boundary.py')
    for path in dependencies:
        digest.update(path.read_bytes())
    for name in inputs:
        path = version / name
        if path.exists():
            stat = path.stat()
            digest.update(repr((name, stat.st_dev, stat.st_ino, stat.st_size,
                                stat.st_mtime_ns, stat.st_ctime_ns)).encode())
    if (version / 'SHA256SUMS').is_file():
        digest.update((version / 'SHA256SUMS').read_bytes())
    return ('original-go2-core-' if geometry_only else 'original-go2-') + digest.hexdigest()[:24]


def export_grid(chunks, grid, directory, policy, model, surveyed_free=None):
    """Compress duplicate XY evidence before invoking Go2's grid exporter.

    XYZI archives keep repeated scans of every surface. Go2's export only
    needs one obstacle and two floor returns per cell. Work on bounded chunks
    and retain one real obstacle sample per cell, including single hits.
    """
    floor_once = set()
    occupied = {}
    low, high = policy['obstacle_min_height'], policy['obstacle_max_height']
    terrain = model.get('_terrain')
    if terrain is not None:
        # A ray above a slope/gap proves line of sight, not ground support.
        # A fitted 0.4m terrain cell also cannot prove all of its 5cm pixels
        # contain ground. Rebuild free evidence from real floor endpoints below.
        grid.free = set()
    for cloud in chunks:
        xyz = cloud[:, :3]
        floor, obstacles = floor_and_obstacles(xyz, model, low, high)
        floor_cells, counts = np.unique(np.floor(floor[:, :2]/grid.resolution).astype(np.int64),
                                        axis=0, return_counts=True)
        for cell, count in zip(map(tuple, floor_cells), counts):
            if cell in grid.free:
                continue
            if count > 1 or cell in floor_once:
                grid.free.add(cell)
                floor_once.discard(cell)
            else:
                floor_once.add(cell)
        cells, indices = np.unique(np.floor(obstacles[:, :2]/grid.resolution).astype(np.int64),
                                   axis=0, return_index=True)
        occupied.update(zip(map(tuple, cells), map(tuple, obstacles[indices])))
    if surveyed_free:
        # Explicit operator survey evidence is recorded only in new sessions.
        # This is not inferred from missing returns or a terrain fit. Preserve
        # full-cell footprint boundaries and never extend through pose gaps.
        grid.free.update(surveyed_free)
        for cell in surveyed_free:
            occupied.pop(cell, None)
        print(f'人工确认的前行通行带：{len(surveyed_free):,} 格（前方 1m、左右各 0.5m）',
              file=sys.stderr, flush=True)
    print(f'正在导出完整导航栅格：通行 {len(grid.free):,} 格，'
          f'障碍 {len(occupied):,} 格，分辨率 {grid.resolution:g} m',
          file=sys.stderr, flush=True)
    samples = np.asarray(list(occupied.values()), dtype=np.float32).reshape(-1, 3)
    grid.export(samples, directory, floor_z=0., min_height=low, max_height=high,
                ground_model=model, allow_empty_obstacles=bool(surveyed_free))


def observed_free_support(grid, xy):
    """Query fine observed-floor evidence, never the entire terrain-fit cell."""
    cells = np.floor(np.asarray(xy, dtype=float) / grid.resolution).astype(np.int64)
    return np.fromiter((tuple(cell) in grid.free for cell in cells), dtype=bool, count=len(cells))


def accumulate_voxels(db, points, resolution):
    # Canonical floor(XYZ/resolution), including signed coordinates. Combine
    # a whole batch in NumPy before upserting its distinct keys on disk.
    values = points.astype(np.float64)
    keys = _keys(values[:, :3], resolution)
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    keys, values = keys[order], values[order]
    starts = np.flatnonzero(np.r_[True, np.any(keys[1:] != keys[:-1], axis=1)])
    finite_i = np.isfinite(values[:, 3])
    values[~finite_i, 3] = 0.
    totals = np.add.reduceat(values, starts, axis=0).tolist()
    hits = np.diff(np.r_[starts, len(points)]).tolist()
    valid_i = np.add.reduceat(finite_i.astype(np.int64), starts).tolist()
    rows = ((*key, *total, count, valid) for key, total, count, valid in
            zip(keys[starts].tolist(), totals, hits, valid_i))
    db.executemany("""INSERT INTO voxels VALUES (?,?,?,?,?,?,?,?,?)
                      ON CONFLICT(x,y,z) DO UPDATE SET
                      sx=sx+excluded.sx, sy=sy+excluded.sy, sz=sz+excluded.sz,
                      si=si+excluded.si, hits=hits+excluded.hits, ni=ni+excluded.ni""", rows)


def write_voxel_map(db, dest, voxel):
    retained = db.execute('SELECT count(*) FROM voxels').fetchone()[0]
    if retained < 100:
        raise ValueError('转换后不足 100 个独立体素，原 Go2 GICP 无法加载此地图')
    header = (f'VERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\n'
              f'COUNT 1 1 1 1\nWIDTH {retained}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n'
              f'POINTS {retained}\nDATA binary\n')
    cursor = db.execute('SELECT x,y,z,sx/hits,sy/hits,sz/hits,si/NULLIF(ni,0) '
                        'FROM voxels ORDER BY x,y,z')
    progress = Progress('写入定位地图体素', retained)
    written = 0
    with dest.open('xb') as out:
        out.write(header.encode('ascii'))
        while True:
            block = cursor.fetchmany(32768)
            if not block:
                break
            data = np.asarray(block, dtype=np.float64)
            centroids = np.ascontiguousarray(data[:, 3:], dtype='<f4')
            # The archive uses float32. Rounding a centroid at a voxel boundary
            # can push it to the neighbour. There is a representable interior
            # sample because each contributing source point is float32.
            xyz = centroids[:, :3]
            rounded = _keys(xyz.astype(np.float64), voxel)
            keys = data[:, :3].astype(np.int64)
            xyz[rounded < keys] = np.nextafter(xyz[rounded < keys], np.float32(np.inf))
            xyz[rounded > keys] = np.nextafter(xyz[rounded > keys], np.float32(-np.inf))
            out.write(memoryview(centroids).cast('B'))
            written += len(block)
            progress.report(written)
    return retained


def aligned_chunks(raw, transform, db, voxel):
    progress = Progress('转换全部原始回波并聚合定位体素', len(raw))
    for offset in range(0, len(raw), 131072):
        points = np.array(raw[offset:offset+131072], copy=True)
        points[:, :3] = apply(points, transform)
        accumulate_voxels(db, points, voxel)
        yield points
        progress.report(min(offset+len(points), len(raw)))


def voxel_chunks(db):
    """Stream real averaged XYZ from the existing disk index, without a full copy."""
    cursor = db.execute('SELECT sx/hits,sy/hits,sz/hits FROM voxels ORDER BY x,y,z')
    while True:
        rows = cursor.fetchmany(65536)
        if not rows:
            return
        yield np.asarray(rows, dtype=np.float64)


def voxel_ground(db, anchors, voxel, block_size=65536, progress=None, allow_unobserved=False):
    """Fit shared local ground directly from the existing localization voxels.

    Read complete coarse-X slabs so XY cells never straddle fitting batches.
    The index is already ordered by fine voxel X. One extra coarse slab is
    retained at a boundary for centroid round-off; no full point-cloud copy or
    second per-return SQLite statistics database is created.
    """
    if not np.isfinite(voxel) or voxel <= 0. or type(block_size) is not int or block_size <= 0:
        raise ValueError('Invalid voxel ground stream configuration')
    candidates, parameters = ground_candidates(np.empty((0, 3)))
    resolution = float(parameters['resolution'])
    pending, observations = {}, 0
    cursor = db.execute('SELECT x,sx/hits,sy/hits,sz/hits FROM voxels ORDER BY x,y,z')

    def finish(keys):
        for key in keys:
            points = np.concatenate(pending.pop(key), axis=0)
            fitted, actual = ground_candidates(points, parameters)
            if actual != parameters or candidates.keys() & fitted.keys():
                raise ValueError('Ground stream split a physical terrain cell')
            candidates.update(fitted)

    while True:
        rows = cursor.fetchmany(block_size)
        if not rows:
            break
        values = np.asarray(rows, dtype=np.float64)
        points = values[:, 1:]
        coarse_x = np.floor(points[:, 0] / resolution).astype(np.int64)
        order = np.argsort(coarse_x, kind='stable')
        ordered = coarse_x[order]
        begins = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
        for first, last in zip(begins, np.r_[begins[1:], len(order)]):
            pending.setdefault(int(ordered[first]), []).append(points[order[first:last]])
        # Future records have fine X >= the last key in this ordered batch.
        completed_before = math.floor(float(values[-1, 0]) * voxel / resolution) - 1
        finish(sorted(key for key in pending if key < completed_before))
        observations += len(points)
        if progress:
            progress(observations)
    finish(sorted(pending))
    model = grounded_components(candidates, anchors, parameters)
    if model is None:
        if not allow_unobserved:
            raise ValueError('No measured local ground agrees with the saved body trajectory')
        # Only a separately validated operator corridor permits preparation to
        # continue. An empty model claims no measured ground anywhere; the
        # explicit road reference remains a distinct, narrow fallback.
        model = TerrainModel([], [], parameters, dict(
            evidence='no_supported_measured_ground', candidate_cells=len(candidates),
            supported_cells=0, anchor_cells=0, discontinuity_cells=0,
            failure_reason='no broad measured surface agrees with trajectory anchors'))
    model.statistics.update(observations=observations,
                            source='existing_localization_voxels',
                            secondary_point_statistics_database=False)
    return model


def classification_chunks(raw, transform):
    progress = Progress('按局部地形分类原始回波', len(raw))
    for offset in range(0, len(raw), 131072):
        values = np.array(raw[offset:offset+131072], copy=True)
        values[:, :3] = apply(values, transform)
        yield values
        progress.report(min(offset+len(values), len(raw)))


def survey_contract(version, manifest):
    """Only an explicit new-session export can authorize a cleared corridor."""
    filename = manifest['dense'].get('surveyed_corridor')
    if filename is None:
        return None, []
    if (not isinstance(filename, str) or not filename or Path(filename).name != filename
            or filename in ('.', '..')):
        raise ValueError('无效的建图通行带文件名')
    document = read_document(version / filename,
                             expected_frame=manifest['dense']['frame_id'].strip('/'))
    names = [filename]
    if document['version'] == 1 and document['poses']:
        terrain = document.get('terrain')
        if not isinstance(terrain, dict):
            raise ValueError('已清理通行带的地图缺少清理前地形模型')
        name = terrain.get('file')
        if not isinstance(name, str) or not name or Path(name).name != name or name in ('.', '..'):
            raise ValueError('无效的建图地形模型文件名')
        names.append(name)
    return document, names


def recorded_body_cells(keyframes, scans, survey, ground, mount, resolution):
    """Measured body sweeps close start/end caps, never an arbitrary escape disk.

    The forward survey begins ahead of the first moving body. Its already
    occupied footprint and the actually recorded path to that first strip are
    evidence too. Reuse the saved corridor's outage/jump/reverse checks, and
    never connect separate path pieces across missing tracking history.
    """
    from corridor_export import continuous_paths
    paths = [[ground @ np.asarray(event['body_pose']) for event in path]
             for path in survey.get('paths', [[event] for event in survey['poses']])]
    events = [dict(event, body_pose=(ground @ np.asarray(event['body_pose'])).tolist())
              for event in survey['poses']]
    poses = {stamp: [*pose[:3,3], *quaternion_from_matrix(pose)]
             for stamp,pose in keyframes.items()}
    inverse_mount = np.linalg.inv(mount)
    def body_event(stamp):
        return dict(stamp_ns=stamp, anchor_stamp_ns=stamp,
                    body_pose=(keyframes[stamp] @ inverse_mount).tolist())
    with closing(sqlite3.connect(':memory:')) as db:
        db.execute('CREATE TABLE scans(stamp INTEGER PRIMARY KEY,anchor INTEGER NOT NULL)')
        db.executemany('INSERT INTO scans VALUES (?,?)',scans)
        endpoints = []
        if min(poses) < events[0]['stamp_ns']:
            endpoints.append([body_event(min(poses)),events[0]])
        if max(poses) > events[-1]['stamp_ns']:
            endpoints.append([events[-1],body_event(max(poses))])
        for pair in endpoints:
            for path in continuous_paths(db, poses, pair, np.eye(4), mount):
                paths.append([np.asarray(event['body_pose']) for event in path])
    cells = set()
    for path in paths:
        if not path:
            continue
        samples = [path[0]]
        for first,last in zip(path,path[1:]):
            a,b = math.atan2(first[1,0],first[0,0]),math.atan2(last[1,0],last[0,0])
            turn = math.atan2(math.sin(b-a),math.cos(b-a))
            count = max(1,math.ceil(np.linalg.norm(last[:2,3]-first[:2,3])/(resolution*.25)),
                        math.ceil(abs(turn)/math.radians(.5)))
            for step in range(1,count+1):
                fraction = step/count
                yaw = a+turn*fraction
                pose = np.eye(4)
                pose[:2,:2] = [[math.cos(yaw),-math.sin(yaw)],
                               [math.sin(yaw),math.cos(yaw)]]
                pose[:3,3] = first[:3,3] + fraction*(last[:3,3]-first[:3,3])
                samples.append(pose)
        for pose in samples:
            yaw = math.atan2(pose[1,0],pose[0,0])
            c,s = math.cos(yaw),math.sin(yaw)
            polygon = PADDED_FOOTPRINT @ np.array([[c,s],[-s,c]]) + pose[:2,3]
            cells.update(map(tuple,recorded_footprint_cells(polygon,resolution)))
    return cells


def trace_archive(version, dest, manifest, files, require_corridor=True, *, defer_boundary=False):
    source = manifest['dense']['frame_id'].strip('/')
    ground, mount, sensor = transforms(version, source)
    survey, _ = survey_contract(version, manifest)
    geometry_kind = manifest['dense'].get('pc_geometry',
        'corridor_cleared_legacy' if survey is not None else 'full_registered_returns')
    if geometry_kind != 'full_registered_returns':
        print('此旧版本的定位 PCD 已清理通行带，缺失的匹配几何不能由栅格恢复。'
              '若原始运行归档仍在，执行 python3 ~/go2-detail/noetic/restore_map_geometry.py '
              + str(manifest.get('name', version.name)) + ' 生成保留完整几何的新版本。', file=sys.stderr, flush=True)
    raw = point_array(version / files[0])
    if len(raw) != manifest['dense']['points'] or len(raw) < 100:
        raise ValueError('地图点数不足或与 manifest 不符')
    print(f'存档：{len(raw):,} 个原始回波，{manifest["dense"]["scans"]:,} 帧，'
          f'XYZI 数据 {raw.nbytes/(1024**3):.2f} GiB；完整读取，不裁剪地图。',
          file=sys.stderr, flush=True)
    with (version / files[2]).open(newline='') as stream:
        keyframes = {}
        for row in csv.DictReader(stream):
            stamp = int(row['stamp_ns'])
            if stamp in keyframes:
                raise ValueError('关键帧时间戳重复')
            keyframes[stamp] = ground @ rigid([float(row[k]) for k in 'xyz'],
                                               [float(row['q' + k]) for k in 'xyzw'])
    if not keyframes:
        raise ValueError('缺少已优化的关键帧位姿')
    start_pose = validate_start_pose(keyframes[min(keyframes)] @ np.linalg.inv(mount))
    body_height = float(start_pose[2, 3])
    if not 0.1 < body_height < 1.0:
        raise ValueError('建图起点机身离地高度与已保存的地面/安装外参不符')

    policy = current_settings()
    grid = ObservedGrid(policy['grid_resolution'])
    surveyed_free = set()
    saved_terrain = None
    corridor = None
    continuous = survey is not None and survey['version'] == 2
    if survey is not None and survey['poses']:
        contract = survey['calibration'] if continuous else survey['terrain']
        for field, expected in [('map_from_source_map', ground), ('body_from_lidar', mount)]:
            actual = np.asarray(contract.get(field), dtype=float)
            if actual.shape != (4, 4) or not np.isfinite(actual).all() or not np.allclose(actual, expected, atol=1e-7, rtol=0):
                raise ValueError('通行带标定与地图不一致：' + field)
        if (contract.get('source_frame') != source or
                not np.isclose(float(contract.get('body_height_above_ground', float('nan'))),
                               body_height, atol=1e-6, rtol=0)):
            raise ValueError('通行带的坐标系或机身高度与地图不一致')
        if not continuous:
            saved_terrain = load_terrain(version, {'terrain_model': contract})
            if saved_terrain is None:
                raise ValueError('旧版通行带缺少清理前地形，请保留该地图的原始配套文件')
        # The source LIO frame may be tilted. Define the all-height rectangle
        # in the calibrated ground frame, with heading from the full body pose.
        corridor = index_from_document(survey, ground)
        for cells in corridor.free_cells(grid.resolution):
            surveyed_free.update(map(tuple, cells))
    if continuous and not surveyed_free:
        raise ValueError('本地图没有有效的前进通行带记录，不能生成连续通行栅格；请检查建图前进计数')
    if require_corridor and not surveyed_free:
        raise ValueError('本地图没有人工确认通行带；严格道路导航不会切换成全地图导航。请使用记录过通行带的地图。')
    n = len(raw)
    scan_chronology = []
    n_scans = first = exact = 0
    progress = Progress('恢复实测通行区域（扫描帧）', manifest['dense']['scans'])
    with (version / files[1]).open(newline='') as stream:
        for row in csv.DictReader(stream):
            stamp, anchor = int(row['stamp_ns']), int(row['anchor_stamp_ns'])
            scan_chronology.append((stamp, anchor))
            offset, count = int(row['first_point_index']), int(row['point_count'])
            if (offset != first or count < 0 or (count == 0 and survey is None)
                    or offset + count > n or anchor not in keyframes):
                raise ValueError('逐帧索引与地图或关键帧不一致')
            # Other scan poses are unavailable in this archive. Their endpoints
            # are valid; their keyframe anchors are not their beam origins.
            if count and stamp == anchor:
                xyz = apply(raw[offset:offset+count], ground).astype('<f4')
                if not np.isfinite(xyz).all():
                    raise ValueError('点云包含无效 XYZ')
                grid.observe(xyz, keyframes[stamp][:3, 3])
                exact += 1
            first += count
            n_scans += 1
            progress.report(n_scans)
    if first != n or n_scans != manifest['dense']['scans']:
        raise ValueError('逐帧索引数量与地图不符')

    body_cells = (recorded_body_cells(keyframes, scan_chronology, survey, ground, mount, grid.resolution)
                  if require_corridor else set())
    allowed_cells = surveyed_free | body_cells
    dense = yaml.safe_load((GO2 / 'gicp_dense.yaml').read_text())['go2_gicp']['ros__parameters']
    voxel = float(dense['map_voxel_size'])
    if not np.isfinite(voxel) or voxel <= 0.:
        raise ValueError('原 Go2 dense 的体素尺寸无效')
    model = dict(plane=[0., 0., 1., 0.], height_at_origin=0.)
    # Full localization voxels and raw navigation endpoints stay unchanged.
    # Terrain is fitted to supported local surfaces using the optimized body
    # trajectory, then every original endpoint is classified against it.
    inverse_mount = np.linalg.inv(mount)
    anchors = np.asarray([(pose @ inverse_mount)[:3, 3] for pose in keyframes.values()])
    anchors[:, 2] -= body_height
    road_metadata = None
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix='voxels-') as tmp:
        with closing(sqlite3.connect(Path(tmp)/'map.sqlite')) as db:
            db.execute('PRAGMA journal_mode=OFF')
            db.execute('PRAGMA synchronous=OFF')
            db.execute('PRAGMA cache_size=-32768')
            db.execute('CREATE TABLE voxels (x INTEGER,y INTEGER,z INTEGER,sx REAL,sy REAL,'
                       'sz REAL,si REAL,hits INTEGER,ni INTEGER, PRIMARY KEY(x,y,z)) WITHOUT ROWID')
            for _ in aligned_chunks(raw, ground, db, voxel):
                pass
            if saved_terrain is None:
                print('正在复用定位体素，按实测局部地面和优化机身轨迹分类道路两侧……',
                      file=sys.stderr, flush=True)
                total_voxels = db.execute('SELECT count(*) FROM voxels').fetchone()[0]
                ground_progress = Progress('识别已聚合体素的局部地面', total_voxels)
                terrain = voxel_ground(db, anchors, voxel, progress=ground_progress.report,
                                       allow_unobserved=continuous)
            else:
                terrain = saved_terrain
                print('复用本次建图清理前记录的局部地形；通行带作为单独人工确认信息。',
                      file=sys.stderr, flush=True)
            statistics = terrain.statistics
            print(f'实测局部地面完成：支持 {statistics["supported_cells"]:,}/'
                  f'{statistics["candidate_cells"]:,} 个候选格；'
                  f'台阶/不连续边界 {statistics["discontinuity_cells"]:,} 格保守保留。',
                  file=sys.stderr, flush=True)
            terrain_metadata = terrain.save(dest/'terrain.npz')
            if continuous:
                road_reference = trajectory_reference(corridor, body_height, grid.resolution,
                                                       surveyed_free, start_pose=start_pose)
                road_metadata = road_reference.save(dest/'road_reference.npz')
                terrain = GroundWithRoadReference(terrain, road_reference)
                print('保留人工确认的连续通行带；道路高度仅补充实测地面尚无支持的已记录通行区。',
                      file=sys.stderr, flush=True)
            export_grid(classification_chunks(raw, ground), grid, dest, policy,
                        dict(model, _terrain=terrain), surveyed_free=(allowed_cells if require_corridor else surveyed_free))
            retained = write_voxel_map(db, dest/'map.pcd', voxel)
    print('正在按原规则去除导航栅格孤立噪点……', file=sys.stderr, flush=True)
    report = clean_directory(dest, free_support=lambda xy: observed_free_support(grid, xy))
    if defer_boundary:
        np.savez_compressed(dest/'corridor_cells.npz',
            allowed=np.asarray(list(allowed_cells),dtype=np.int64).reshape(-1,2),
            body=np.asarray(list(body_cells),dtype=np.int64).reshape(-1,2))
    boundary = (export_boundary(dest, allowed_cells, body_cells=body_cells)
                if require_corridor and not defer_boundary else None)
    name = map_name(manifest.get('name', Path(files[0]).stem))
    metadata = dict(frame_id='map', map_type='lio_sam', point_count=retained, source_point_count=n,
                    pc_geometry=geometry_kind,
                    ground_aligned=True,
                    body_height_above_ground=body_height, ground_model=model,
                    terrain_model=terrain_metadata,
                    map_start_pose=start_pose.tolist(), map_from_source_map=ground.tolist(),
                    body_from_lidar=mount.tolist(), sensor_frame=sensor, source_frame=source,
                    parameters=dict(policy, map_name=name, floor_z=0., map_voxel_size=voxel), free_area_version=2,
                    exact_origin_scans=exact, scans=n_scans, navigation_denoise=report)
    if boundary is not None:
        metadata['corridor_boundary'] = boundary
    if road_metadata is not None:
        metadata['road_reference_model'] = road_metadata
    if survey is not None:
        runtime_survey = dict(survey)
        if 'terrain' in survey:
            runtime_survey['terrain'] = dict(survey['terrain'], file='terrain.npz')
        (dest/'surveyed_corridor.json').write_text(json.dumps(runtime_survey, ensure_ascii=False, indent=2)+'\n')
        metadata['surveyed_corridor'] = dict(file='surveyed_corridor.json',
            events=len(survey['poses']), free_cells=len(surveyed_free), policy=survey['policy'])
    (dest / 'metadata.yaml').write_text(yaml.safe_dump(metadata))
    print(f'原始回波 {n}，定位地图 {retained} 个体素（{voxel:g} m）', file=sys.stderr, flush=True)


def checkpoint_cells(directory, key, require_corridor):
    """Validate a completed conversion before reusing it after a late failure."""
    directory = Path(directory)
    marker = read_json(directory/'conversion_complete.json')
    if (marker.get('version') != 1 or marker.get('key') != key or
            marker.get('require_corridor') is not require_corridor):
        raise ValueError(f'地图转换缓存完成标记无效：{directory}')
    validate_bundle(directory)
    metadata = yaml.safe_load((directory/'metadata.yaml').read_text())
    if len(point_array(directory/'map.pcd')) != metadata['point_count']:
        raise ValueError(f'地图转换缓存点数不完整：{directory}')
    if load_terrain(directory, metadata) is None or not (directory/'observed_free.npz').is_file():
        raise ValueError(f'地图转换缓存地形或通行依据不完整：{directory}')
    cell_file = directory/'corridor_cells.npz'
    if hashlib.sha256(cell_file.read_bytes()).hexdigest() != marker.get('cells_sha256'):
        raise ValueError(f'地图转换缓存通行带校验失败：{directory}')
    with np.load(cell_file,allow_pickle=False) as archive:
        cells = [archive[name] for name in ('allowed','body')]
    if any(value.ndim != 2 or value.shape[1] != 2 or value.dtype != np.int64 for value in cells):
        raise ValueError(f'地图转换缓存通行带格式无效：{directory}')
    if require_corridor and not len(cells[0]):
        raise ValueError(f'地图转换缓存没有已确认通行带：{directory}')
    return cells


def copy_conversion(source, destination):
    """Share only immutable geometry; boundary export gets private mutable grids."""
    immutable = {'map.pcd','terrain.npz','road_reference.npz','surveyed_corridor.json'}
    def copy_file(src,dst):
        if Path(src).name in immutable:
            os.link(src,dst)
            return dst
        return shutil.copy2(src,dst)
    shutil.copytree(source,destination,copy_function=copy_file,
                    ignore=shutil.ignore_patterns('conversion_complete.json','corridor_cells.npz'))


def prepare(version, cache, require_corridor=True):
    version = Path(version).resolve(strict=True)
    cache = Path(cache).resolve()
    if version == cache or version in cache.parents:
        raise ValueError('缓存必须在原始地图目录之外')
    manifest = read_json(version / 'manifest.json')
    files = [manifest[field] for field in ('map_file', 'scan_index', 'optimized_keyframes')]
    if any(not isinstance(v, str) or not v or v != Path(v).name or v in ('.', '..') for v in files):
        raise ValueError('地图清单包含无效的输入文件名')
    survey, survey_files = survey_contract(version, manifest)
    inputs = files + survey_files + ['manifest.json', 'live/reference_transforms.json',
                                      'live/body_from_lidar.json', 'calibration/floor.json',
                                      'calibration/body_from_lidar.json']
    key = cache_key(version, inputs)
    conversion_key = cache_key(version, inputs, geometry_only=True)
    # Keep explicit geometry-only offline work separate from executable navigation caches.
    if not require_corridor:
        key += '-geometry-only'
        conversion_key += '-geometry-only'
    cache.mkdir(parents=True, exist_ok=True)
    output = cache / key
    conversion = cache / conversion_key
    with (cache / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.exists():
            validate_bundle(output)
            metadata = yaml.safe_load((output/'metadata.yaml').read_text())
            if require_corridor:
                validate_boundary(output, metadata)
            if load_terrain(output, metadata) is None:
                raise ValueError(f'导航缓存缺少局部地形模型: {output}')
            if not (output / 'observed_free.npz').is_file():
                raise ValueError(f'导航缓存缺少通行区域文件: {output}')
            if survey is not None:
                cached_survey = read_document(output/'surveyed_corridor.json',
                                              expected_frame=survey['frame_id'])
                expected_survey = dict(survey)
                if 'terrain' in survey:
                    expected_survey['terrain'] = dict(survey['terrain'], file='terrain.npz')
                if cached_survey != expected_survey:
                    raise ValueError(f'导航缓存通行带与源地图不一致: {output}')
            print(f'复用已完成的导航地图缓存：{output.name}', file=sys.stderr, flush=True)
            return output
        if conversion.exists():
            cells = checkpoint_cells(conversion,conversion_key,require_corridor)
            print(f'复用已完成的地图转换缓存：{conversion.name}；只完成后续导航边界。',
                  file=sys.stderr,flush=True)
        else:
            print('正在适配点云坐标，并使用原 Go2 的实测通行栅格和去噪策略生成导航地图……',
                  file=sys.stderr, flush=True)
            with tempfile.TemporaryDirectory(dir=cache,prefix='.converting-go2-') as tmp:
                converted = Path(tmp)/'ready'
                converted.mkdir()
                trace_archive(version,converted,manifest,files,require_corridor=require_corridor,
                              defer_boundary=True)
                marker = dict(version=1,key=conversion_key,require_corridor=require_corridor,
                    cells_sha256=hashlib.sha256((converted/'corridor_cells.npz').read_bytes()).hexdigest())
                (converted/'conversion_complete.json').write_text(json.dumps(marker)+'\n')
                cells = checkpoint_cells(converted,conversion_key,require_corridor)
                converted.rename(conversion)
            print('地图转换缓存已保存；后续步骤失败也无需重新聚合、写入定位点云。',
                  file=sys.stderr,flush=True)
        print('正在从转换缓存生成通行带边界和导航代价……',file=sys.stderr,flush=True)
        with tempfile.TemporaryDirectory(dir=cache, prefix='.preparing-go2-') as tmp:
            stage = Path(tmp) / 'ready'
            copy_conversion(conversion,stage)
            if require_corridor:
                metadata = yaml.safe_load((stage/'metadata.yaml').read_text())
                metadata['corridor_boundary'] = export_boundary(stage,cells[0],body_cells=cells[1])
                (stage/'metadata.yaml').write_text(yaml.safe_dump(metadata))
            validate_bundle(stage)
            load_terrain(stage, yaml.safe_load((stage/'metadata.yaml').read_text()))
            if require_corridor:
                validate_boundary(stage, yaml.safe_load((stage/'metadata.yaml').read_text()))
            stage.rename(output)
    return output


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('version', type=Path)
    ap.add_argument('cache', type=Path)
    args = ap.parse_args()
    try:
        print(prepare(args.version, args.cache))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        ap.exit(1, f'导航地图适配失败：{exc}\n')

