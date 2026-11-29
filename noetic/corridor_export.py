"""Freeze continuous surveyed corridors without scanning/fitting terrain."""
import json
from pathlib import Path
import sys

import numpy as np

from dense_map import geometry, transform


class SourceFrameCorridor:
    """Test source-frame returns against gravity-aligned, physical body strips."""
    def __init__(self, ground, document):
        from surveyed_corridor import index_from_document
        self.ground = rigid_matrix(ground)
        self.index = index_from_document(document, self.ground)

    def contains(self, points):
        xyz = np.asarray(points[:, :3], dtype=np.float64)
        level = xyz @ self.ground[:3, :3].T + self.ground[:3, 3]
        return self.index.contains(level)


def pose_matrix(values):
    rotation, translation = geometry(values)
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = rotation, translation
    return result


def rigid_matrix(value):
    result = np.asarray(value, dtype=np.float64)
    if (result.shape != (4, 4) or not np.isfinite(result).all() or
            not np.allclose(result[3], [0., 0., 0., 1.], atol=1e-8) or
            not np.allclose(result[:3, :3].T @ result[:3, :3], np.eye(3), atol=1e-6) or
            not np.isclose(np.linalg.det(result[:3, :3]), 1., atol=1e-6)):
        raise ValueError('人工通行区的锚点相对机身位姿无效')
    return result


def world_scans(db, poses):
    """Replay a caller-owned frozen SQLite snapshot, one measured scan at a time."""
    for stamp, anchor, blob in db.execute('SELECT stamp,anchor,points FROM scans ORDER BY stamp'):
        if not blob or len(blob) % 16 or anchor not in poses:
            raise ValueError(f'扫描 {stamp} 的点数据损坏或缺少对应关键帧 {anchor}')
        local = np.frombuffer(blob, dtype='<f4').reshape(-1, 4)
        world = transform(local, poses[anchor])
        if not np.isfinite(world[:, :3]).all():
            raise ValueError(f'扫描 {stamp} 的地图坐标无效')
        yield stamp, anchor, world


def load_corridor_document(db, frame, poses=None):
    """Read corrected events in a caller-owned SQLite snapshot; no files written."""
    marker = db.execute("SELECT value FROM meta WHERE name='surveyed_corridor'").fetchone()
    if marker is None:
        return None
    from surveyed_corridor import POLICY, make_document

    marker = json.loads(marker[0])
    if (not isinstance(marker, dict) or marker.get('enabled') is not True or
            marker.get('policy') != POLICY):
        raise ValueError('新建图人工通行区策略无效；不能按旧地图猜测清理范围')
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if 'corridor_events' not in tables:
        raise ValueError('新建图已声明人工通行区，但缺少逐帧确认记录')
    if poses is None:
        poses = {stamp: json.loads(pose) for stamp, pose in db.execute('SELECT stamp,pose FROM poses ORDER BY stamp')}
    events = []
    for stamp, anchor, relative, scan_anchor in db.execute(
            'SELECT e.stamp,e.anchor,e.body_relative,s.anchor FROM corridor_events e '
            'LEFT JOIN scans s ON s.stamp=e.stamp ORDER BY e.stamp'):
        if stamp <= 0 or anchor not in poses or scan_anchor != anchor:
            raise ValueError('人工通行区缺少同时间戳扫描或对应的优化锚点')
        body = pose_matrix(poses[anchor]) @ rigid_matrix(json.loads(relative))
        events.append(dict(stamp_ns=int(stamp), anchor_stamp_ns=int(anchor), body_pose=body.tolist()))
    return make_document(frame, events)


def continuous_paths(db, poses, events, ground, mount):
    """Follow recorded optimized keyframes, never shortcut a curved trajectory.

    Confirmed forward events bound this operation. Scan outages or implausible
    tracking jumps break a path; a missing forward event alone does not. These
    transport checks do not impose any map-size or total route-length limit.
    """
    if not events:
        return []
    first, last = events[0]['stamp_ns'], events[-1]['stamp_ns']
    inverse_mount = np.linalg.inv(mount)
    route = {stamp: dict(stamp_ns=int(stamp), anchor_stamp_ns=int(stamp),
                         body_pose=(pose_matrix(pose) @ inverse_mount).tolist())
             for stamp, pose in poses.items() if first <= stamp <= last}
    route.update((event['stamp_ns'], event) for event in events)
    scans = list(db.execute(
        'SELECT stamp,anchor FROM scans WHERE stamp BETWEEN ? AND ? ORDER BY stamp',
        (first, last)))
    stamps = np.array([row[0] for row in scans], dtype=np.int64)
    if not len(stamps):
        # No measured chronology can justify connecting otherwise valid poses.
        return [[event] for event in events]
    # Counting large source-stamp gaps by prefix sum keeps per-edge checks O(log N).
    outages = np.r_[0, np.cumsum(np.diff(stamps) > 2_000_000_000)]
    missing_anchors = np.r_[0, np.cumsum([anchor not in poses for _, anchor in scans])]
    paths, current = [], []
    previous = None
    reverse_excursion = 0.
    for event in (route[stamp] for stamp in sorted(route)):
        stamp = event['stamp_ns']
        body = ground @ np.asarray(event['body_pose'], dtype=float)
        broken = False
        if previous is not None:
            old_stamp, old_body = previous
            lo = max(0, int(np.searchsorted(stamps, old_stamp, side='right'))-1)
            hi = min(len(stamps)-1, int(np.searchsorted(stamps, stamp, side='left')))
            dt = (stamp-old_stamp)*1e-9
            delta = body[:3, 3]-old_body[:3, 3]
            forward = old_body[:2, 0]+body[:2, 0]
            heading_norm = float(np.linalg.norm(forward))
            # Measure sustained setback, not just one sampled edge: repeated
            # 2--4 cm reverse steps must not bypass the same 5 cm tolerance.
            # A bounded pause wobble recovers as the body moves forward again.
            if heading_norm > 1e-6:
                progress = float(delta[:2] @ (forward/heading_norm))
                reverse_excursion = max(0., reverse_excursion-progress)
            reversed_motion = reverse_excursion > .05
            broken = (dt <= 0 or outages[hi] > outages[lo] or
                      missing_anchors[hi+1] > missing_anchors[lo] or
                      float(np.linalg.norm(delta)) > .5 + 3.*dt or reversed_motion)
        if broken and current:
            paths.append(current)
            current = []
            reverse_excursion = 0.
        current.append(event)
        previous = stamp, body
    if current:
        paths.append(current)
    # After a tracking break, only connect portions bounded by actual forward
    # confirmations. Unconfirmed leading/trailing keyframes do not grant free space.
    confirmed = {event['stamp_ns'] for event in events}
    bounded = []
    for path in paths:
        confirmations = [i for i, event in enumerate(path) if event['stamp_ns'] in confirmed]
        if confirmations:
            bounded.append(path[confirmations[0]:confirmations[-1]+1])
    return bounded


def snapshot_document(db, poses, frame, ground, mount, events=None):
    """Build the same continuous corridor for live views and saved maps.

    The caller owns a consistent SQLite/pose snapshot. The live dense preview
    passes its active anchor versions and corrected events, so a loop correction
    cannot mix old point geometry with new clearance geometry. No raw clouds are
    read or changed, and a stop never breaks a path while scans remain continuous.
    """
    from surveyed_corridor import POLICY, make_document

    row = db.execute("SELECT value FROM meta WHERE name='surveyed_corridor'").fetchone()
    if row is None:
        return None
    marker = json.loads(row[0])
    if (not isinstance(marker, dict) or marker.get('enabled') is not True or
            marker.get('policy') != POLICY):
        raise ValueError('新建图人工通行区策略无效；不能按旧地图猜测清理范围')
    ground, mount = rigid_matrix(ground), rigid_matrix(mount)
    physical = marker.get('mount')
    if not isinstance(physical, dict) or physical.get('parent') != 'base_link':
        raise ValueError('人工通行区缺少建图时的物理安装外参')
    recorded_mount = pose_matrix([*physical['xyz'], *physical['xyzw']])
    if not np.allclose(recorded_mount, mount, atol=1e-6, rtol=0.):
        raise ValueError('通行区快照安装外参与建图记录不同')
    if events is None:
        events = load_corridor_document(db, frame, poses)['poses']
    # Validate/sort copies without editing caller-owned timestamps or XYZ.
    events = make_document(frame, events)['poses']
    if events:
        captured = {stamp: (anchor, relative, scan_anchor) for stamp, anchor, relative, scan_anchor
                    in db.execute('SELECT e.stamp,e.anchor,e.body_relative,s.anchor '
                                  'FROM corridor_events e LEFT JOIN scans s ON s.stamp=e.stamp '
                                  'WHERE e.stamp BETWEEN ? AND ?',
                                  (events[0]['stamp_ns'], events[-1]['stamp_ns']))}
        for event in events:
            recorded = captured.get(event['stamp_ns'])
            anchor = event['anchor_stamp_ns']
            if recorded is None or anchor not in poses or recorded[0] != anchor or recorded[2] != anchor:
                raise ValueError('人工通行区缺少同时间戳扫描或对应的优化锚点')
            expected = pose_matrix(poses[anchor]) @ rigid_matrix(json.loads(recorded[1]))
            if not np.allclose(expected, event['body_pose'], atol=1e-7, rtol=0.):
                raise ValueError('人工通行区事件与当前点云快照的锚点版本不同')
    if not poses:
        raise ValueError('人工通行区缺少已记录的关键帧位姿')
    inverse_mount = np.linalg.inv(mount)
    first_body = ground @ pose_matrix(poses[min(poses)]) @ inverse_mount
    body_height = float(first_body[2, 3])
    if not np.isfinite(body_height) or not .1 < body_height < 1.:
        raise ValueError('人工通行区地图的建图起点站立高度无效')
    calibration = dict(map_from_source_map=ground.tolist(), source_frame=frame.strip('/'),
                       body_height_above_ground=body_height, body_from_lidar=mount.tolist())
    paths = continuous_paths(db, poses, events, ground, mount)
    return make_document(frame, events, paths=paths, calibration=calibration)


def prepare_corridor(db, poses, frame, directory, created, build_index=True):
    """Return (document, index), or (None, None) for unmarked historical runs.

    Save compact source-frame path/calibration metadata independently of the
    complete localization PCD; no point-cloud terrain fit or NPZ.
    """
    document = load_corridor_document(db, frame, poses)
    if document is None:
        return None, None
    events = document['poses']
    marker = json.loads(db.execute("SELECT value FROM meta WHERE name='surveyed_corridor'").fetchone()[0])

    # Calibration reads only small metadata files. It does not replay raw points.
    navigation = Path(__file__).resolve().parents[1] / 'navigation'
    sys.path.insert(0, str(navigation))
    from prepare_map import transforms

    ground, mount, sensor = transforms(Path(directory), frame)
    physical = marker.get('mount')
    if (not isinstance(physical, dict) or physical.get('parent') != 'base_link' or
            str(physical.get('child', '')).lstrip('/') != sensor):
        raise ValueError('人工通行区缺少建图时的物理安装外参')
    recorded_mount = pose_matrix([*physical['xyz'], *physical['xyzw']])
    if not np.allclose(recorded_mount, mount, atol=1e-6):
        raise ValueError('保存时安装外参与人工通行区使用的外参不同')
    document = snapshot_document(db, poses, frame, ground, mount, events=events)
    index = SourceFrameCorridor(ground, document) if build_index else None
    print(f'正在沿优化轨迹连接 {len(events):,} 段通行区（{len(document["paths"]):,} 条连续记录）；'
          '仅保存导航通行带，保留完整定位点云，不执行地形拟合。', flush=True)
    return document, index
