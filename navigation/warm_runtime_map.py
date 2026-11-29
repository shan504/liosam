#!/usr/bin/env python3
"""Prepare derivative runtime assets once, outside the map geometry cache key."""
import argparse
import fcntl
from pathlib import Path
import sys

GO2 = Path(__file__).resolve().parent/'original_go2'/'go2_3d'
sys.path.insert(0, str(GO2))


def warm(directory, config=GO2/'gicp_dense.yaml'):
    import numpy as np
    import open3d as o3d
    import yaml
    from registration import cloud
    from runtime_map_cache import prepare_localization_assets
    from display_cache import prepare_display_assets

    directory = Path(directory).resolve(strict=True)
    settings = yaml.safe_load((GO2/'gicp.yaml').read_text())['go2_gicp']['ros__parameters']
    settings.update(yaml.safe_load(Path(config).read_text())['go2_gicp']['ros__parameters'])
    voxel = float(settings['localization_voxel_size'])
    assets = directory/'runtime_assets'
    assets.mkdir(exist_ok=True)
    log = lambda message: print(message, file=sys.stderr, flush=True)
    # Two simultaneous startup attempts must not publish half-written assets.
    with (assets/'.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare_localization_assets(directory, voxel, o3d.__version__,
            lambda points, size: np.asarray(cloud(points, size).points), progress=log)
        display = prepare_display_assets(None, directory, assets)
        log(('复用' if display['cached'] else '已保存')+
            f"全范围三维显示缓存：{display['points']:,} 点，"
            f"显示体素 {display['voxel']:g}m，耗时 {display['seconds']:.1f}s；定位原图不变")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--config', type=Path, default=GO2/'gicp_dense.yaml')
    args = parser.parse_args()
    warm(args.directory, args.config)
