"""Measured local ground for navigation, independent of saved corridor clearing.

Fit only a nearby part of the current, timestamp-aligned scan. The fit radius
limits estimation work, not sensor output or the obstacle detection range.
Unobserved or discontinuous surfaces keep their saved-map classification.
"""
from collections import deque
import math

import numpy as np

from terrain import TerrainModel, _candidate, _cells, _options


# The body height is a search prior, not a ground measurement. A walking Go2
# can change its trunk height by more than the old 8 cm anchor tolerance.
# These are fit/selection tolerances, NOT the obstacle height threshold.
FIT_PARAMETERS = dict(max_fit_rmse=0.035, anchor_height_tolerance=0.22,
                      anchor_radius=1.6)


def _parameters(parameters=None):
    settings = dict(FIT_PARAMETERS)
    if parameters is not None:
        settings.update(parameters)
    return _options(settings)


def ground_candidates(points, parameters=None):
    """Fit observed low surfaces, with no map extent or sensor-height crop.

    Return ``(cell -> [slope_x, slope_y, center_z], parameters)``. A caller
    streaming a large map must pass COMPLETE XY cells, then merge the returned
    dictionaries before grounding them against the historical foot anchors.
    Original coordinates and point records are never changed.
    """
    source = np.asarray(points, dtype=float)
    if source.ndim != 2 or source.shape[1] != 3:
        raise ValueError('Ground fitting expects Nx3 points')
    p = _parameters(parameters)
    source = source[np.isfinite(source).all(axis=1)]
    if not len(source):
        return {}, p
    keys = np.column_stack((_cells(source[:, :2], p['resolution']),
                            _cells(source[:, 2:3], p['vertical_bin'])[:, 0]))
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    keys, source = keys[order], source[order]
    local = source.copy()
    local[:, :2] -= (keys[:, :2]+.5)*p['resolution']
    # Sufficient statistics use local Z as well as local XY. A translated map
    # must not lose the tiny ground residual to cancellation in sum(z*z).
    z_origin = float(np.median(local[:, 2]))
    local[:, 2] -= z_origin
    x,y,z = local.T
    moments = np.column_stack((np.ones(len(local)),x,y,z,x*x,x*y,x*z,y*y,y*z,z*z))
    begin = np.flatnonzero(np.r_[True, np.any(keys[1:] != keys[:-1], axis=1)])
    sums = np.add.reduceat(moments, begin, axis=0)
    lower, upper = np.minimum.reduceat(local[:, :2], begin), np.maximum.reduceat(local[:, :2], begin)
    bins = keys[begin]
    stats = np.column_stack((bins[:, 2], sums, lower[:, 0],upper[:, 0],lower[:, 1],upper[:, 1]))
    columns = np.flatnonzero(np.r_[True,np.any(bins[1:, :2] != bins[:-1, :2], axis=1)])
    candidates = {}
    for first,last in zip(columns,np.r_[columns[1:],len(bins)]):
        plane = _candidate(stats[first:last],p)
        if plane is not None:
            plane[2] += z_origin
            candidates[tuple(map(int,bins[first,:2]))] = plane
    return candidates, p


def grounded_components(candidates, foot_anchors, parameters=None):
    """Select measured, continuous ground near each historical/current foot.

    ``foot_anchors`` are expected ground XYZ (body position minus calibrated
    standing height), all in the SAME gravity-aligned coordinates as the
    candidates. The anchor only selects a nearby supported surface; it never
    sets the fitted Z or creates free-space observations.

    Each anchor selects at most ONE connected height component. In particular,
    a nearby low step cannot independently seed a second ground layer merely
    because it is inside the broad body-height prior.
    """
    p = _parameters(parameters)
    anchors = np.asarray(foot_anchors, dtype=float)
    if anchors.ndim != 2 or anchors.shape[1] != 3 or not np.isfinite(anchors).all():
        raise ValueError('Ground selection expects finite Nx3 foot anchors')
    if not candidates or not len(anchors):
        return None
    resolution = p['resolution']
    tolerance = p['continuity_tolerance']
    # Construct the graph once, including diagonal neighbors for the sparse,
    # non-repeating MID-360 pattern. Every edge still checks both local planes.
    offsets = ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1))
    def neighbors(cell):
        return ((cell[0]+dx,cell[1]+dy) for dx,dy in offsets)
    def agrees(a,b):
        dx,dy = (b[0]-a[0])*resolution,(b[1]-a[1])*resolution
        first,second = candidates[a],candidates[b]
        return max(abs(first[2]+first[0]*dx+first[1]*dy-second[2]),
                   abs(second[2]-second[0]*dx-second[1]*dy-first[2])) <= tolerance

    labels, components = {}, []
    for start in candidates:
        if start in labels:
            continue
        label = len(components)
        labels[start] = label
        cells, queue = [], deque([start])
        while queue:
            cell = queue.popleft()
            cells.append(cell)
            for neighbor in neighbors(cell):
                if neighbor in candidates and neighbor not in labels and agrees(cell,neighbor):
                    labels[neighbor] = label
                    queue.append(neighbor)
        components.append(cells)

    accepted_labels, seed_cells = set(), set()
    ground_estimates, prior_errors = [], []
    expanded_searches = 0
    reach = int(math.ceil(p['anchor_radius']/resolution)) + 1
    for anchor in anchors:
        cell = _cells(anchor[None,:2],resolution)[0]
        nearby = {}
        for dx in range(-reach,reach+1):
            for dy in range(-reach,reach+1):
                key = (int(cell[0]+dx),int(cell[1]+dy))
                plane = candidates.get(key)
                if plane is None:
                    continue
                delta_x = anchor[0]-(key[0]+.5)*resolution
                delta_y = anchor[1]-(key[1]+.5)*resolution
                distance = math.hypot(delta_x,delta_y)
                if distance <= p['anchor_radius']:
                    height = float(plane[2]+plane[0]*delta_x+plane[1]*delta_y)
                    if abs(height-anchor[2]) <= p['anchor_height_tolerance']:
                        nearby.setdefault(labels[key],[]).append((key,height,distance))
        choices = []
        # Prefer actual support next to the feet. A tilted/front-only lidar
        # can have no ground returns in that first 0.8 m, so try a modest
        # 1.6 m search only if the near search cannot support a surface. This
        # fits two 0.4 m columns beyond a 1 m blind gap across grid phases. The
        # resulting model still supports ONLY observed cells, never the gap.
        near_radius = min(.8, p['anchor_radius'])
        for search_radius in (near_radius, p['anchor_radius']):
            for label,all_samples in nearby.items():
                samples = [s for s in all_samples if s[2] <= search_radius]
                # Spatial area support excludes isolated returns, lines and
                # small obstacle tops. At least 6 observed component cells
                # and 3 non-collinear near-anchor cells are required.
                if len(samples) < 3 or len(components[label]) < 6:
                    continue
                xy = np.asarray([sample[0] for sample in samples],dtype=float)
                if min(np.ptp(xy,axis=0)) < 1.:
                    continue
                centered = xy-xy.mean(axis=0)
                if np.linalg.eigvalsh(centered.T@centered/len(xy))[0] < .08:
                    continue
                heights = np.asarray([sample[1] for sample in samples])
                ground_z = float(np.median(heights))
                if float(np.median(np.abs(heights-ground_z))) > tolerance:
                    continue
                choices.append((label,ground_z,min(s[2] for s in samples),samples))
            if choices:
                if search_radius > near_radius:
                    expanded_searches += 1
                break
        if not choices:
            continue
        # Prior height alone is not a score: during a 12 cm trunk bounce a
        # 15 cm step can be closer to that prior than the actual floor. Prefer
        # the lower supported surface among components equally close to the
        # foot XY; a distant hole cannot win over ground beside the feet.
        nearest = min(choice[2] for choice in choices)
        local_choices = [choice for choice in choices if choice[2] <= nearest+resolution*.5]
        label,ground_z,_,samples = min(local_choices,key=lambda c:(c[1],-len(c[3])))
        accepted_labels.add(label)
        seed_cells.update(sample[0] for sample in samples)
        ground_estimates.append(ground_z)
        prior_errors.append(ground_z-float(anchor[2]))
    if not accepted_labels:
        return None
    accepted = {cell for label in accepted_labels for cell in components[label]}
    # A rejected step/drop remains unsupported. Keep the adjacent LOWER ground
    # cells classified correctly instead of painting a 40 cm obstacle ring on
    # an otherwise observed road. If both levels were actually anchored by the
    # trajectory, preserve their discontinuity boundary as unknown.
    discontinuities = set()
    for cell in accepted:
        for neighbor in neighbors(cell):
            if neighbor in accepted and labels[neighbor] != labels[cell] and not agrees(cell,neighbor):
                discontinuities.add(cell)
    accepted -= discontinuities
    if not accepted:
        return None
    cells = sorted(accepted)
    return TerrainModel(cells,[candidates[cell] for cell in cells],p,
                        dict(evidence='measured_connected_ground',candidate_cells=len(candidates),
                             supported_cells=len(cells),anchor_cells=len(seed_cells),
                             ground_components=len(accepted_labels),
                             accepted_anchors=len(ground_estimates),
                             expanded_anchor_searches=expanded_searches,
                             ground_z_min=float(min(ground_estimates)),
                             ground_z_max=float(max(ground_estimates)),
                             max_anchor_offset=float(max(map(abs,prior_errors))),
                             discontinuity_cells=len(discontinuities)))


def measured_ground(points, body_position, standing_height, radius=4.0):
    """Return supported local planes or None; never invent free-space returns."""
    points = np.asarray(points, dtype=float)
    body = np.asarray(body_position, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or body.shape != (3,) or
            not np.isfinite(body).all() or not math.isfinite(standing_height) or
            not .1 < standing_height < 1. or not math.isfinite(radius) or radius <= 0.):
        raise ValueError('Invalid live terrain geometry')
    p = _parameters()
    nearby = np.isfinite(points).all(axis=1) & (np.linalg.norm(points[:, :2]-body[:2], axis=1) <= radius)
    source = points[nearby]
    if len(source) < p['min_points']:
        return None
    candidates,p = ground_candidates(source,p)
    anchor = body.copy()
    anchor[2] -= standing_height
    model = grounded_components(candidates,anchor[None,:],p)
    if model is not None:
        model.statistics.update(evidence='current_scan_measured_ground',observations=len(source))
    return model


def relative_heights(points, plane, saved=None, measured=None):
    """Prefer directly measured local surface; preserve all unsupported flags."""
    points = np.asarray(points)
    if saved is None:
        normal = np.asarray(plane['plane'])
        heights = points@normal[:3]+normal[3]
        support = np.isfinite(points).all(axis=1)
    else:
        heights,support = saved.evaluate(points)
    heights,support = heights.copy(),support.copy()
    live_support = np.zeros(len(points),dtype=bool)
    if measured is not None:
        actual,live_support = measured.evaluate(points)
        heights[live_support],support[live_support] = actual[live_support],True
    return heights,support,live_support
