"""Authoritative surveyed-road boundary for map, keepout filters and commands.

The graded mask uses 100 for forbidden cells and 0..99 within the recorded
road. These soft costs favor its center without clearing real live obstacles.
"""
import hashlib
import math
from pathlib import Path

import numpy as np
import yaml
from grid_io import create_pgm, read_pgm, cell_chunks, write_observed_free

MASK_TOPIC = '/navigation/corridor_mask'
INFO_TOPIC = '/navigation/corridor_filter_info'
PADDED_FOOTPRINT = np.array([[-.41, -.23], [-.41, .23], [.41, .23], [.41, -.23]])


def validate_filter_info(message):
    if (message.type != 0 or message.base != 0. or message.multiplier != 1. or
            message.filter_mask_topic != MASK_TOPIC):
        raise ValueError('通行带 filter info 无效；需要 keepout 类型和本轮通行带话题')
    return True


def polygon_cells(vertices, resolution, origin=(0., 0.)):
    """All grid cells intersecting a convex footprint, using separating axes.

    Checking only corners misses a forbidden island inside a large footprint.
    This returns every intersected cell, including its interior and boundary.
    """
    vertices = np.asarray(vertices, dtype=float)
    origin = np.asarray(origin, dtype=float)
    if (vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 3 or
            not np.isfinite(vertices).all() or origin.shape != (2,) or
            not np.isfinite(origin).all() or not math.isfinite(resolution) or resolution <= 0):
        raise ValueError('Invalid footprint geometry')
    vertices = vertices - origin
    edges = np.roll(vertices, -1, axis=0) - vertices
    normals = np.column_stack((-edges[:, 1], edges[:, 0]))
    norms = np.linalg.norm(normals, axis=1)
    if (norms <= 1e-10).any():
        raise ValueError('Degenerate footprint edge')
    normals = np.vstack((np.eye(2), normals / norms[:, None]))
    projection = vertices @ normals.T
    # Positive-area overlap suffices; touching a cell boundary is not entering
    # that cell. This also avoids rejecting an exactly aligned footprint edge.
    low = np.floor(vertices.min(axis=0)/resolution + 1e-9).astype(np.int64)
    high = np.ceil(vertices.max(axis=0)/resolution - 1e-9).astype(np.int64)-1
    columns, rows = np.meshgrid(np.arange(low[0], high[0]+1), np.arange(low[1], high[1]+1))
    cells = np.column_stack((columns.ravel(), rows.ravel()))
    centers = (cells + .5)*resolution
    radius = np.sum(np.abs(normals), axis=1)*resolution*.5
    dots = centers @ normals.T
    intersects = np.all((dots+radius > projection.min(axis=0)+1e-10) &
                        (dots-radius < projection.max(axis=0)-1e-10), axis=1)
    return cells[intersects]


class BoundaryGrid:
    def __init__(self, allowed, resolution, origin):
        self.allowed = np.asarray(allowed, dtype=bool)
        self.resolution = float(resolution)
        self.origin = np.asarray(origin, dtype=float)
        if (self.allowed.ndim != 2 or not self.allowed.size or
                not math.isfinite(self.resolution) or self.resolution <= 0 or
                self.origin.shape != (2,) or not np.isfinite(self.origin).all()):
            raise ValueError('Invalid corridor grid geometry')
        if not self.allowed.any():
            raise ValueError('通行带没有允许通行的栅格')
        self.height, self.width = self.allowed.shape

    @classmethod
    def from_message(cls, msg):
        if msg.header.frame_id != 'map':
            raise ValueError('通行带 mask 必须使用 map 坐标系')
        info, pose = msg.info, msg.info.origin
        q = pose.orientation
        if (not np.isfinite([q.x,q.y,q.z,q.w,pose.position.z]).all() or
                not np.allclose([q.x,q.y,q.z,abs(q.w)],[0.,0.,0.,1.], atol=1e-8)):
            raise ValueError('通行带 mask 原点旋转无效')
        data = np.asarray(msg.data)
        if (not isinstance(info.width,int) or not isinstance(info.height,int) or
                info.width <= 0 or info.height <= 0 or data.size != info.width*info.height or
                data.ndim != 1 or data.dtype.kind not in 'iu' or (data < 0).any() or (data > 100).any()):
            raise ValueError('通行带 mask 必须是 0..100 的整数，尺寸必须完整')
        return cls((data < 100).reshape(info.height,info.width),info.resolution,
                   [pose.position.x,pose.position.y])

    def contains(self, xy):
        xy = np.asarray(xy,dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 2:
            raise ValueError('Corridor queries require Nx2 points')
        local = (xy-self.origin)/self.resolution
        inside = (np.isfinite(local).all(axis=1) & (local[:,0] >= 0) &
                  (local[:,1] >= 0) & (local[:,0] < self.width) & (local[:,1] < self.height))
        result = np.zeros(len(xy),dtype=bool)
        cells = np.floor(local[inside]).astype(np.int64)
        result[inside] = self.allowed[cells[:,1],cells[:,0]]
        return result

    def footprint_allowed(self, x, y, yaw, footprint=None):
        local = PADDED_FOOTPRINT if footprint is None else np.asarray(footprint,dtype=float)
        if not np.isfinite([x,y,yaw]).all():
            return False
        c,s = math.cos(yaw),math.sin(yaw)
        polygon = local @ np.array([[c,s],[-s,c]]) + [x,y]
        relative = (polygon-self.origin)/self.resolution
        if (relative.min(axis=0) < -1e-8).any() or (relative.max(axis=0) > [self.width+1e-8,self.height+1e-8]).any():
            return False
        cells = polygon_cells(polygon,self.resolution,self.origin)
        if (not len(cells) or (cells < 0).any() or
                (cells[:,0] >= self.width).any() or (cells[:,1] >= self.height).any()):
            return False
        return bool(self.allowed[cells[:,1],cells[:,0]].all())


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def _bounded_obstacle_distance(supported, limit):
    """Exact Euclidean cell distance up to limit, using only existing NumPy.

    A row's nearest forbidden column is found with two cumulative scans. The
    minimum of those squared horizontal distances plus each row offset squared
    is the 2D Euclidean distance. Rows farther than limit cannot improve a
    clipped result. This avoids an optional SciPy import late in map export.
    """
    supported = np.pad(supported, 1, constant_values=False)
    height, width = supported.shape
    columns = np.arange(width, dtype=np.int64)[None, :]
    left = np.maximum.accumulate(np.where(supported, -width, columns), axis=1)
    right = np.minimum.accumulate(np.where(supported, 2*width, columns)[:, ::-1],
                                  axis=1)[:, ::-1]
    horizontal = np.minimum(np.minimum(columns-left, right-columns), limit).astype(float)
    horizontal *= horizontal
    squared = horizontal.copy()
    for offset in range(1, min(limit, height-1)+1):
        np.minimum(squared[offset:], horizontal[:-offset] + offset*offset,
                   out=squared[offset:])
        np.minimum(squared[:-offset], horizontal[offset:] + offset*offset,
                   out=squared[:-offset])
    return np.sqrt(squared[1:-1, 1:-1])


def center_preference(mask, resolution):
    """Graded keepout costs in bounded tiles; no erosion of the allowed road.

    Humble map_server's raw mode preserves bytes 0..100, and KeepoutFilter maps
    them to 0..254 then max-merges AFTER all costmap plugins. Costs 0..99 are
    nonlethal; 100 alone defines the exact containment boundary. This is only a
    road-edge preference, not a second inflation layer around live obstacles.
    """
    radius = .50
    if not math.isfinite(resolution) or resolution <= 0:
        raise ValueError('Corridor resolution must be finite and positive')
    # Distances beyond the influence radius produce the same zero cost. Include
    # the half-cell boundary correction before choosing the exact-distance cap.
    distance_limit = math.ceil(radius/resolution + .5)
    body_clearance = float(np.min(np.max(np.abs(PADDED_FOOTPRINT),axis=0)))
    halo = math.ceil(radius/resolution)+2
    height,width = mask.shape
    block = max(1,65536//width)
    for first in range(0,height,block):
        last = min(height,first+block)
        lo,hi = max(0,first-halo),min(height,last+halo)
        supported = np.asarray(mask[lo:hi] < 100)
        distance = _bounded_obstacle_distance(supported, distance_limit)
        distance = np.maximum(0.,distance*resolution-.5*resolution)
        fraction = np.clip((radius-distance)/(radius-body_clearance),0.,1.)
        costs = np.rint(99*fraction**2).astype('u1')
        selected = slice(first-lo,last-lo)
        target = mask[first:last]
        inside = supported[selected]
        target[inside] = costs[selected][inside]
    return dict(kind='boundary_distance_squared',radius_m=radius,
                full_cost_clearance_m=body_clearance,maximum_soft_occupancy=99,
                hard_forbidden_occupancy=100)


def export_boundary(directory, allowed_cells, *, body_cells=()):
    """Restrict the real static nav grid, after denoising, and write its mask."""
    directory = Path(directory)
    nav = yaml.safe_load((directory/'nav.yaml').read_text())
    resolution = float(nav['resolution'])
    if nav.get('mode') != 'trinary' or nav.get('negate') != 0 or nav['origin'][2] != 0:
        raise ValueError('Corridor mask requires the aligned runtime navigation grid')
    lower = np.rint(np.asarray(nav['origin'][:2])/resolution).astype(np.int64)
    if not np.allclose(lower*resolution,nav['origin'][:2],atol=1e-8):
        raise ValueError('Corridor map origin is not on its canonical cell lattice')
    source = read_pgm(directory/nav['image'],mode='r+')
    height,width = source.shape
    mask = create_pgm(directory/'corridor_keepout.pgm',width,height,fill=100)
    count = 0
    try:
        for cells in cell_chunks(allowed_cells):
            x,y = cells[:,0]-lower[0],height-1-(cells[:,1]-lower[1])
            if ((x < 0)|(y < 0)|(x >= width)|(y >= height)).any():
                raise ValueError('Recorded corridor extends outside its prepared map grid')
            mask[y,x] = 0
        # Body footprint additions have already been witnessed by actual poses;
        # unlike arbitrary nearby free bubbles, they have explicit provenance.
        for cells in cell_chunks(body_cells):
            x,y = cells[:,0]-lower[0],height-1-(cells[:,1]-lower[1])
            if ((x < 0)|(y < 0)|(x >= width)|(y >= height)).any():
                raise ValueError('Recorded body endcap extends outside its prepared map grid')
            mask[y,x] = 0
            source[y,x] = 254
        for y in range(0,height,max(1,65536//width)):
            rows = slice(y,min(height,y+max(1,65536//width)))
            blocked = mask[rows] == 100
            source[rows][blocked] = 0
            count += int(np.count_nonzero(~blocked))
        if not count:
            raise ValueError('本地图没有有效通行带；不会自动切换成全地图导航')
        preference = center_preference(mask,resolution)
        source.flush(); mask.flush()
        write_observed_free(source,directory/'observed_free.npz',lower)
    finally:
        source._mmap.close(); mask._mmap.close()
    descriptor = dict(nav,image='corridor_keepout.pgm',mode='raw')
    (directory/'corridor_keepout.yaml').write_text(yaml.safe_dump(descriptor))
    return dict(version=2,mode='surveyed_corridor_only',frame_id='map',
                mask_yaml='corridor_keepout.yaml',mask_image='corridor_keepout.pgm',
                mask_sha256=_hash(directory/'corridor_keepout.pgm'),allowed_cells=count,
                recorded_body_cells=len(body_cells),center_preference=preference,
                body_evidence='recorded_optimized_body_footprint_with_scan_continuity',
                mask_topic=MASK_TOPIC,filter_info_topic=INFO_TOPIC)


def validate_boundary(directory, metadata):
    directory = Path(directory)
    descriptor = metadata.get('corridor_boundary')
    if (not isinstance(descriptor,dict) or descriptor.get('version') != 2 or
            descriptor.get('mode') != 'surveyed_corridor_only' or
            descriptor.get('mask_yaml') != 'corridor_keepout.yaml' or
            descriptor.get('mask_image') != 'corridor_keepout.pgm' or
            descriptor.get('mask_topic') != MASK_TOPIC or descriptor.get('filter_info_topic') != INFO_TOPIC):
        raise ValueError('地图缺少有效的通行带导航边界，不能启动不受限导航')
    path = directory/'corridor_keepout.pgm'
    if _hash(path) != descriptor.get('mask_sha256'):
        raise ValueError('通行带导航 mask 校验失败')
    nav = yaml.safe_load((directory/'nav.yaml').read_text())
    config = yaml.safe_load((directory/'corridor_keepout.yaml').read_text())
    if config != dict(nav,image='corridor_keepout.pgm',mode='raw'):
        raise ValueError('通行带 mask 与导航栅格坐标不一致')
    pixels = read_pgm(path)
    nav_pixels = read_pgm(directory/nav['image'])
    try:
        if pixels.shape != nav_pixels.shape:
            raise ValueError('通行带 mask 像素尺寸无效')
        count = 0
        height,width = pixels.shape
        block = max(1,65536//width)
        for first in range(0,height,block):
            rows = slice(first,min(height,first+block))
            values = pixels[rows]
            if (values > 100).any():
                raise ValueError('通行带 mask 像素必须是 raw 0..100')
            blocked = values == 100
            if np.any(blocked & (nav_pixels[rows] != 0)):
                raise ValueError('静态地图在通行带外仍有可通行区域')
            count += int(np.count_nonzero(~blocked))
        if count != descriptor['allowed_cells']:
            raise ValueError('通行带 mask 数量与记录不符')
    finally:
        pixels._mmap.close(); nav_pixels._mmap.close()
    return descriptor
