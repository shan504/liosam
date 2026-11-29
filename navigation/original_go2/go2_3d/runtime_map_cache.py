"""Immutable prepared localization arrays, separate from the original map.

Binary XYZ/XYZI PCDs are memory mapped, never copied into Python point objects.
Exact Open3D voxel centroids and a reusable spatial tile index are prepared once
in the derived navigation cache. No spatial range or source-map point is cut.
"""
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np

SCHEMA = 1
TILE_SIZE = 5.0


def map_signature(path):
    stat = Path(path).stat()
    # A new boundary-cache directory hardlinks the unchanged prepared PCD.
    # Link-count changes update ctime but do not change geometry. Writes update
    # mtime; replacements change the inode, so both still invalidate assets.
    return dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                device=stat.st_dev, inode=stat.st_ino)


def pcd_xyz(path):
    """Return a read-only XYZ view for our binary PCD; preserve other formats."""
    path = Path(path)
    fields = {}
    with path.open('rb') as stream:
        for _ in range(128):
            line = stream.readline(65536)
            if not line:
                raise ValueError('Incomplete PCD header: '+str(path))
            parts = line.decode('ascii').strip().split()
            if not parts or parts[0].startswith('#'):
                continue
            fields[parts[0].upper()] = parts[1:]
            if parts[0].upper() == 'DATA':
                offset = stream.tell()
                break
        else:
            raise ValueError('PCD header exceeds supported size')
    names = fields.get('FIELDS', [])
    size = fields.get('SIZE', [])
    types = fields.get('TYPE', [])
    counts = fields.get('COUNT', ['1']*len(names))
    simple = (fields['DATA'] == ['binary'] and names[:3] == ['x', 'y', 'z']
              and len(names) >= 3 and len(size) == len(types) == len(counts) == len(names)
              and len(set(size)) == 1 and size[0] in ('4', '8')
              and all(value == 'F' for value in types)
              and all(value == '1' for value in counts))
    if simple:
        count = int(fields['POINTS'][0])
        step = len(names)*int(size[0])
        if count < 1 or path.stat().st_size != offset+count*step:
            raise ValueError('PCD payload size does not match POINTS: '+str(path))
        values = np.memmap(path, dtype='<f'+size[0], mode='r', offset=offset,
                           shape=(count, len(names)))
        return values[:, :3]
    # Compatibility for legacy ASCII/compressed maps; still exact geometry.
    import open3d as o3d
    points = np.asarray(o3d.io.read_point_cloud(str(path)).points).copy()
    points.setflags(write=False)
    return points


def _identity(directory, voxel, backend):
    if not math.isfinite(voxel) or voxel <= 0:
        raise ValueError('Localization voxel must be finite and positive')
    implementation = hashlib.sha256(Path(__file__).read_bytes())
    implementation.update(Path(__file__).with_name('registration.py').read_bytes())
    return dict(schema=SCHEMA, source=map_signature(Path(directory)/'map.pcd'),
                voxel=float(voxel), backend=str(backend), tile_size=TILE_SIZE,
                implementation=implementation.hexdigest())


def _asset_directory(directory, identity):
    digest = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:24]
    return Path(directory)/'runtime_assets'/('localization-'+digest)


def _checked_array(path, descriptor):
    if map_signature(path) != descriptor['stat']:
        raise ValueError('Localization cache file changed: '+str(path))
    value = np.load(path, mmap_mode='r', allow_pickle=False)
    if list(value.shape) != descriptor['shape'] or value.dtype.str != descriptor['dtype']:
        raise ValueError('Localization cache array header changed: '+str(path))
    return value


class SpatialTileIndex:
    """Exact spherical queries over persistent lexicographically sorted tiles."""
    def __init__(self, points, keys, offsets, tile_size=TILE_SIZE):
        self.points, self.keys, self.offsets = points, keys, offsets
        self.tile_size = float(tile_size)
        if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 100
                or keys.ndim != 2 or keys.shape[1] != 3 or keys.dtype.kind != 'i'
                or offsets.ndim != 1 or offsets.dtype.kind != 'i'
                or len(offsets) != len(keys)+1 or offsets[0] != 0
                or offsets[-1] != len(points) or (np.diff(offsets) <= 0).any()
                or not math.isfinite(self.tile_size) or self.tile_size <= 0):
            raise ValueError('Invalid localization spatial index')
        self._lookup = {tuple(map(int,key)): index for index,key in enumerate(keys)}
        if len(self._lookup) != len(keys):
            raise ValueError('Duplicate localization tile keys')

    def radius_indices(self, center, radius):
        center = np.asarray(center, dtype=np.float64)
        if center.shape != (3,) or not np.isfinite(center).all() or not math.isfinite(radius) or radius <= 0:
            raise ValueError('Invalid localization radius query')
        low = np.floor((center-radius)/self.tile_size).astype(np.int64)
        high = np.floor((center+radius)/self.tile_size).astype(np.int64)
        results = []
        # Normal tracking looks up a few local tiles. A very large manual
        # query visits existing tiles only instead of iterating empty space.
        box_count = math.prod(int(b)-int(a)+1 for a,b in zip(low,high))
        if box_count <= len(self.keys):
            items = (self._lookup[key] for key in
                     itertools.product(*(range(int(a),int(b)+1) for a,b in zip(low,high)))
                     if key in self._lookup)
        else:
            items = np.flatnonzero(np.all((self.keys >= low) & (self.keys <= high),axis=1))
        for item in items:
            first,last = self.offsets[item:item+2]
            block = self.points[first:last]
            squared = np.sum((block-center)**2,axis=1)
            selected = np.flatnonzero(squared < radius*radius)+first
            if len(selected):
                results.append(selected)
        return np.concatenate(results) if results else np.empty(0,dtype=np.int64)


def load_localization_assets(directory, voxel, backend):
    identity = _identity(directory,voxel,backend)
    asset = _asset_directory(directory,identity)
    manifest = json.loads((asset/'manifest.json').read_text())
    if manifest.get('identity') != identity:
        raise ValueError('Localization cache belongs to different map or settings')
    arrays = {name:_checked_array(asset/(name+'.npy'),manifest['arrays'][name])
              for name in ('points','keys','offsets')}
    return SpatialTileIndex(arrays['points'],arrays['keys'],arrays['offsets'])


def _reuse_localization_assets(directory, asset, identity, progress):
    """Reuse exact immutable arrays when only a sibling's road boundary changed."""
    for candidate in directory.parent.glob('*/runtime_assets/'+asset.name):
        if candidate == asset:
            continue
        try:
            manifest = json.loads((candidate/'manifest.json').read_text())
            if manifest.get('identity') != identity:
                continue
            # Never trust a directory name alone: verify every source array.
            for name in ('points','keys','offsets'):
                _checked_array(candidate/(name+'.npy'),manifest['arrays'][name])
            with tempfile.TemporaryDirectory(dir=asset.parent,prefix='.reuse-') as temporary:
                stage = Path(temporary)/'ready'
                stage.mkdir()
                for name in ('points.npy','keys.npy','offsets.npy','manifest.json'):
                    os.link(candidate/name,stage/name)
                for name in ('points','keys','offsets'):
                    _checked_array(stage/(name+'.npy'),manifest['arrays'][name])
                os.replace(stage,asset)
            progress('地图点云与定位设置未变，复用已有定位数组和空间索引')
            return True
        except (OSError,ValueError,KeyError,TypeError):
            # Missing/invalid other caches cannot prevent a fresh preparation.
            continue
    return False


def prepare_localization_assets(directory, voxel, backend, voxelize, *, progress=print):
    """Cache the exact existing voxelizer output; caller owns preparation lock."""
    directory = Path(directory)
    identity = _identity(directory,voxel,backend)
    asset = _asset_directory(directory,identity)
    try:
        loaded = load_localization_assets(directory,voxel,backend)
        progress(f'复用定位数组与空间索引缓存：{len(loaded.points):,} 点')
        return loaded
    except (FileNotFoundError,ValueError,KeyError,json.JSONDecodeError):
        pass
    asset.parent.mkdir(parents=True,exist_ok=True)
    if asset.exists():
        # Only derivative assets move aside; never alter the saved map bundle.
        damaged = asset.with_name(asset.name+'.invalid-'+str(time.time_ns()))
        os.replace(asset,damaged)
        progress('定位运行缓存损坏，已隔离并重新生成：'+str(damaged))
    if _reuse_localization_assets(directory,asset,identity,progress):
        return load_localization_assets(directory,voxel,backend)
    started = time.monotonic()
    source = pcd_xyz(directory/'map.pcd')
    if len(source) < 100 or not np.isfinite(source).all():
        raise ValueError('Localization source map needs finite points')
    progress(f'首次准备定位运行缓存：{len(source):,} 点，体素 {voxel:g}m；原始 PCD 保留')
    points = np.asarray(voxelize(source,voxel),dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 100 or not np.isfinite(points).all():
        raise ValueError('Voxelizer returned an invalid localization map')
    cells = np.floor(points/TILE_SIZE)
    if np.max(np.abs(cells)) >= np.iinfo(np.int64).max:
        raise ValueError('Localization coordinates exceed spatial index precision')
    tiles = cells.astype(np.int64)
    order = np.lexsort((tiles[:,2],tiles[:,1],tiles[:,0]))
    points,tiles = points[order],tiles[order]
    new = np.r_[True,np.any(tiles[1:] != tiles[:-1],axis=1)]
    first = np.flatnonzero(new)
    values = dict(points=points, keys=tiles[first], offsets=np.r_[first,len(points)].astype(np.int64))
    with tempfile.TemporaryDirectory(dir=asset.parent,prefix='.localization-') as temporary:
        stage = Path(temporary)/'ready'
        stage.mkdir()
        manifest = dict(identity=identity, arrays={})
        for name,value in values.items():
            path = stage/(name+'.npy')
            np.save(path,value,allow_pickle=False)
            manifest['arrays'][name] = dict(stat=map_signature(path),shape=list(value.shape),dtype=value.dtype.str)
        if _identity(directory,voxel,backend) != identity:
            raise ValueError('Localization source/settings changed during cache preparation')
        (stage/'manifest.json').write_text(json.dumps(manifest,sort_keys=True)+'\n')
        # Renaming a directory preserves files' timestamps and identities.
        os.replace(stage,asset)
    progress(f'定位运行缓存已保存：{len(points):,} 点，{len(first):,} 空间块，耗时 {time.monotonic()-started:.1f}s')
    return load_localization_assets(directory,voxel,backend)
