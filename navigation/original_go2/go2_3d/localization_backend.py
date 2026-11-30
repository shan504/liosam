"""Process-owned Open3D localization work; no ROS state or motion authority.

Open3D shipped with older Humble images holds the Python GIL during GICP and
some point-cloud operations. A persistent spawned interpreter owns these calls
and its target cache, leaving the mapper's sensor/TF callbacks runnable.
"""
from pathlib import Path

import numpy as np
import open3d as o3d

from localization_target import LocalizationTarget, bounded_cloud
from registration import Match, align, cloud
from runtime_map_cache import load_localization_assets, pcd_xyz


class LocalizationBackend:
    def __init__(self, map_directory, parameters, warm_start_xyz=None):
        self.p = dict(parameters)
        directory = Path(map_directory)
        try:
            spatial_index = load_localization_assets(
                directory, self.p['localization_voxel_size'], o3d.__version__)
            points = spatial_index.points
            cache = 'prepared_mmap'
        except FileNotFoundError:
            spatial_index = None
            points = np.asarray(cloud(
                pcd_xyz(directory / 'map.pcd'), self.p['localization_voxel_size']).points).copy()
            cache = 'legacy_in_memory'
        self.target = LocalizationTarget(
            points, radius=self.p['localization_submap_radius'],
            coarse_voxel=self.p['localization_coarse_voxel'],
            fine_voxel=self.p['localization_voxel_size'],
            fine_limit=self.p['localization_max_target_points'], spatial_index=spatial_index)
        if warm_start_xyz is not None:
            self.target.get(warm_start_xyz)
        self.worker_info = dict(open3d_version=o3d.__version__, map_cache=cache,
                                map_points=len(points), target_warmed=warm_start_xyz is not None)

    @staticmethod
    def _result(match, source_count, target_count, stage):
        # Plain values cross the process boundary. No Open3D objects or ROS
        # publishers, timestamps, validity flags, or motion permissions do.
        return dict(match=dict(accepted=bool(match.accepted),
                               transform=np.asarray(match.transform).copy(),
                               fitness=float(match.fitness), rmse=float(match.rmse),
                               reason=str(match.reason)),
                    source_count=int(source_count), target_count=int(target_count), stage=stage)

    def solve(self, input_points, guess, seeded):
        p = self.p
        source = bounded_cloud(input_points, p['localization_voxel_size'],
                               p['localization_max_source_points'])
        source_count = len(source.points)
        if source_count < 100:
            result = Match(False, guess.copy(), 0., float('inf'), 'too few points')
            return self._result(result, source_count, 0, 'source')
        targets = self.target.get(guess[:3, 3], need_coarse=not seeded)
        target_count = len(targets.fine.points)
        matched = guess
        if not seeded:
            coarse_source = bounded_cloud(input_points, p['localization_coarse_voxel'],
                                          min(3000, p['localization_max_source_points']))
            coarse = align(coarse_source, targets.coarse, guess,
                           correspondence=p['localization_initial_correspondence'],
                           min_fitness=p['localization_min_fitness'], max_rmse=0.60,
                           max_translation=p['localization_initial_max_translation'],
                           max_rotation=np.deg2rad(p['localization_initial_max_rotation_degrees']),
                           iterations=p['localization_coarse_iterations'],
                           relative_fitness=1e-4, relative_rmse=1e-4)
            if not coarse.accepted:
                return self._result(coarse, source_count, target_count, 'coarse')
            matched = coarse.transform
        result = align(source, targets.fine, matched,
                       correspondence=p['localization_correspondence'],
                       min_fitness=p['localization_min_fitness'], max_rmse=p['localization_max_rmse'],
                       max_translation=(p['localization_max_translation'] if seeded else
                                        p['localization_initial_max_translation']),
                       max_rotation=np.deg2rad(p['localization_max_rotation_degrees'] if seeded else
                                              p['localization_initial_max_rotation_degrees']),
                       iterations=p['localization_fine_iterations'], innovation_guess=guess,
                       relative_fitness=1e-4, relative_rmse=1e-4)
        return self._result(result, source_count, target_count, 'fine')

    def voxel_output(self, mapped_points, voxel):
        # Localization visualization uses the same complete filtered input
        # and voxel size as before; only the execution process changes.
        return np.asarray(cloud(mapped_points, voxel).points).copy()
