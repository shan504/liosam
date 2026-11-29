"""Prepared full-extent visualization; never a localization/collision input.

The viewer gets one measured point per 10 cm display voxel. Source PCD,
localization density, obstacle classification and map bounds remain unchanged.
The expensive ground/corridor classification runs once during preparation,
then every navigation startup memory-maps the checked display asset directly.
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import yaml

from runtime_map_cache import map_signature

SCHEMA = 1
DISPLAY_VOXEL = .10
BLOCK_SIZE = 65536


def _identity(directory):
    directory = Path(directory)
    metadata = yaml.safe_load((directory/'metadata.yaml').read_text())
    sources = {'map.pcd': map_signature(directory/'map.pcd'),
               'metadata.yaml': hashlib.sha256((directory/'metadata.yaml').read_bytes()).hexdigest()}
    for name in ('terrain_model', 'road_reference_model', 'surveyed_corridor'):
        descriptor = metadata.get(name)
        if descriptor is None:
            continue
        filename = descriptor.get('file')
        if (not isinstance(filename, str) or not filename or
                Path(filename).name != filename or filename in ('.', '..')):
            raise ValueError('Display source must be a local map bundle filename')
        path = (directory/filename).resolve(strict=True)
        if path.parent != directory.resolve():
            raise ValueError('Display source escapes selected map bundle')
        sources[filename] = map_signature(path)
    boundary = metadata.get('corridor_boundary')
    if boundary is not None:
        keys = ['mask_yaml', 'mask_image']
        core_keys = ('core_mask_yaml', 'core_mask_image', 'core_mask_sha256')
        if any(key in boundary for key in core_keys):
            if not all(key in boundary for key in core_keys):
                raise ValueError('Display road core descriptor is incomplete')
            keys += ['core_mask_yaml', 'core_mask_image']
        for key in keys:
            filename = boundary.get(key)
            if (not isinstance(filename, str) or not filename or Path(filename).name != filename or
                    filename in ('.', '..')):
                raise ValueError('Display mask source must be a local map bundle filename')
            path = (directory/filename).resolve(strict=True)
            if path.parent != directory.resolve():
                raise ValueError('Display mask source escapes selected map bundle')
            sources[filename] = map_signature(path)
    here = Path(__file__).resolve().parent
    navigation = here.parents[1]
    if not (navigation/'obstacle_view.py').is_file():
        navigation = Path('/repo/navigation')
    implementation = hashlib.sha256()
    for path in (Path(__file__), here/'display_cloud.py', here/'ground.py', here/'terrain.py', here/'grid_io.py',
                 navigation/'obstacle_view.py', navigation.parent/'noetic/surveyed_corridor.py'):
        implementation.update(path.read_bytes())
    return dict(schema=SCHEMA, voxel=DISPLAY_VOXEL, frame='map', sources=sources,
                implementation=implementation.hexdigest())


def _load(directory, assetsroot, identity):
    manifest = json.loads((assetsroot/'display.json').read_text())
    if manifest['identity'] != identity:
        return None
    path = assetsroot/'display_preview.npy'
    if manifest['array']['stat'] != map_signature(path):
        return None
    points = np.load(path, mmap_mode='r', allow_pickle=False)
    if (points.ndim != 2 or points.shape[1] != 3 or points.dtype.str != '<f4' or
            list(points.shape) != manifest['array']['shape']):
        raise ValueError('Invalid display preview array')
    return points


def load_display_assets(directory):
    """Return the read-only preview, or None for missing/outdated assets."""
    directory = Path(directory)
    try:
        return _load(directory, directory/'runtime_assets', _identity(directory))
    except FileNotFoundError:
        return None


def voxel_representatives(points, voxel=DISPLAY_VOXEL):
    """Keep an actual measured point from every occupied XYZ voxel, no caps."""
    points = np.asarray(points, dtype='<f4').reshape(-1, 3)
    if not len(points):
        return points
    coordinates = np.floor(points.astype(np.float64)/voxel)
    if (not np.isfinite(coordinates).all() or
            np.max(np.abs(coordinates)) >= np.iinfo(np.int64).max):
        raise ValueError('Display voxel coordinates must be finite and representable')
    keys = np.ascontiguousarray(coordinates, dtype=np.int64)
    packed = keys.view(np.dtype((np.void, keys.dtype.itemsize*3))).reshape(-1)
    _, indices = np.unique(packed, return_index=True)
    return points[np.sort(indices)]


def prepare_display_assets(points, directory, assetsroot=None):
    """Cache a selected map's static visualization once; return a small report."""
    from display_cloud import ground_model, load_display_corridor, static_display_mask
    from terrain import load_terrain

    started = time.monotonic()
    directory = Path(directory)
    assetsroot = Path(assetsroot) if assetsroot is not None else directory/'runtime_assets'
    identity = _identity(directory)
    try:
        cached = _load(directory, assetsroot, identity)
    except (OSError, ValueError, KeyError, TypeError):
        cached = None
    if cached is not None:
        return dict(cached=True, points=len(cached), seconds=time.monotonic()-started,
                    voxel=DISPLAY_VOXEL, bytes=int(cached.nbytes))

    metadata = yaml.safe_load((directory/'metadata.yaml').read_text())
    model = ground_model(metadata)
    terrain = load_terrain(directory, metadata)
    corridor = load_display_corridor(directory, metadata)
    if points is None:
        from runtime_map_cache import pcd_xyz
        points = pcd_xyz(directory/'map.pcd')
    chunks = []
    for first in range(0, len(points), BLOCK_SIZE):
        block = np.asarray(points[first:first+BLOCK_SIZE])
        selected = static_display_mask(block, model, terrain, corridor)
        # Classify before display decimation so ground in a mixed voxel cannot
        # discard an obstacle. Local reduction lowers the final merge memory.
        chunks.append(voxel_representatives(block[selected]))
    preview = voxel_representatives(np.concatenate(chunks)) if chunks else np.empty((0,3), dtype='<f4')
    assetsroot.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='display-', suffix='.npy', dir=assetsroot)
    os.close(descriptor)
    temporary = Path(temporary)
    try:
        with temporary.open('wb') as stream:
            np.save(stream, preview, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        # Input mutation during preparation must never bless a stale preview.
        if _identity(directory) != identity:
            raise ValueError('Selected map changed while preparing display cache')
        path = assetsroot/'display_preview.npy'
        os.replace(temporary, path)
        manifest = dict(identity=identity, array=dict(shape=list(preview.shape), stat=map_signature(path)),
                        source_points=len(points), display_points=len(preview))
        descriptor, name = tempfile.mkstemp(prefix='display-', suffix='.json', dir=assetsroot)
        try:
            with os.fdopen(descriptor, 'w') as stream:
                json.dump(manifest, stream, ensure_ascii=False, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(name, assetsroot/'display.json')
        finally:
            if os.path.exists(name):
                os.unlink(name)
    finally:
        temporary.unlink(missing_ok=True)
    return dict(cached=False, points=len(preview), seconds=time.monotonic()-started,
                voxel=DISPLAY_VOXEL, bytes=int(preview.nbytes))
