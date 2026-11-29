"""Authoritative surveyed-road boundary for map, keepout filters and commands.

The binary mask uses 0 inside the recorded road plus its authorized one-meter
shoulder and 100 beyond that area. A separate immutable core preserves the
original road for display; live obstacles remain independent of permission.
"""
import hashlib
import math
from pathlib import Path
import sys

import numpy as np
import yaml
from grid_io import create_pgm, read_pgm, cell_chunks, write_observed_free

MASK_TOPIC = '/navigation/corridor_mask'
INFO_TOPIC = '/navigation/corridor_filter_info'
PREFERENCE_TOPIC = '/navigation/corridor_preference'
PREFERENCE_INFO_TOPIC = '/navigation/corridor_preference_info'
PREFERENCE_RADIUS_M = .50
PREFERENCE_CORE_MAX = 10
PREFERENCE_MAX = 30
ROAD_BUFFER_M = 1.0
PADDED_FOOTPRINT = np.array([[-.41, -.23], [-.41, .23], [.41, .23], [.41, -.23]])
# Operator-authorized tolerance around the recorded body's swept support.
# This is static map permission, never an exemption from live obstacles.
BODY_CLEARANCE_M = .15


def validate_filter_info(message, mask_topic=MASK_TOPIC):
    if (message.type != 0 or message.base != 0. or message.multiplier != 1. or
            message.filter_mask_topic != mask_topic):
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


def recorded_footprint_cells(vertices, resolution, origin=(0., 0.)):
    """Rasterize an observed body, including Nav2's inclusive edge samples.

    The containment query above deliberately uses positive-area intersections.
    DWB instead scores floor-indexed vertices and inclusive Bresenham edges
    (Humble dwb_critics/line_iterator.hpp). At an exact grid boundary those
    include cells absent from the positive-area polygon. Leaving them lethal
    can reject every trajectory at the very same recorded start pose.

    This adds only that recorded polygon's edge raster, without enlarging its
    physical footprint or dilating the road. Check both edge directions since
    DWB and the rotation collision checker traverse the closing edge differently.
    """
    interior = polygon_cells(vertices, resolution, origin)
    vertices = np.asarray(vertices, dtype=float)
    indices = np.floor((vertices-np.asarray(origin))/resolution).astype(np.int64)
    pieces = [interior]
    for first, last in zip(indices, np.roll(indices, -1, axis=0)):
        for a, b in ((first, last), (last, first)):
            delta = b-a
            major = int(np.argmax(np.abs(delta)))
            minor = 1-major
            steps = int(abs(delta[major]))
            if steps == 0:
                pieces.append(a[None, :])
                continue
            along = np.arange(steps+1, dtype=np.int64)
            edge = np.empty((steps+1, 2), dtype=np.int64)
            edge[:, major] = a[major] + np.sign(delta[major])*along
            across = (steps//2 + along*abs(delta[minor]))//steps
            edge[:, minor] = a[minor] + np.sign(delta[minor])*across
            pieces.append(edge)
    return np.unique(np.concatenate(pieces), axis=0)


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
                data.ndim != 1 or data.dtype.kind not in 'iu' or not np.isin(data, [0, 100]).all()):
            raise ValueError('通行带 mask 必须是 0/100 二值整数，尺寸必须完整')
        return cls((data == 0).reshape(info.height,info.width),info.resolution,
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

    def box_allowed(self, lower, upper):
        """Conservative fast proof: EVERY cell in this bounding box is allowed.

        A failed proof says nothing about the enclosed footprint: callers must
        still run the exact polygon query. Include edge-touching cells here,
        so rounding or a forbidden island can never produce a false approval.
        """
        bounds = (np.asarray([lower, upper], dtype=float)-self.origin)/self.resolution
        if (bounds.shape != (2, 2) or not np.isfinite(bounds).all() or
                (bounds[0] > bounds[1]).any() or (bounds < 0).any() or
                (bounds >= [self.width, self.height]).any()):
            return False
        low, high = np.floor(bounds).astype(np.int64)
        return bool(self.allowed[low[1]:high[1]+1, low[0]:high[0]+1].all())

    def footprint_allowed(self, x, y, yaw, footprint=None):
        local = PADDED_FOOTPRINT if footprint is None else np.asarray(footprint,dtype=float)
        if not np.isfinite([x,y,yaw]).all():
            return False
        c,s = math.cos(yaw),math.sin(yaw)
        polygon = local @ np.array([[c,s],[-s,c]]) + [x,y]
        if self.box_allowed(polygon.min(axis=0), polygon.max(axis=0)):
            return True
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


def _bounded_obstacle_distance(supported, limit, pad_value=False):
    """Exact Euclidean distance up to limit, without optional SciPy packages."""
    supported = np.pad(supported, 1, constant_values=pad_value)
    height, width = supported.shape
    columns = np.arange(width, dtype=np.int64)[None, :]
    left = np.maximum.accumulate(np.where(supported, -limit, columns), axis=1)
    right = np.minimum.accumulate(np.where(supported, width+limit, columns)[:, ::-1],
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


def road_permission_rows(core, resolution, block_cells=65536):
    """One-meter authorized shoulder and separate, nonlethal global preference.

    The core is the immutable surveyed road plus the existing 15cm body
    clearance. Its costs are 0..10, the new 1m shoulder has costs 10..30.
    Hard permission remains a separate 0/100 grid. No live obstacle is cleared.
    """
    if not math.isfinite(resolution) or resolution <= 0:
        raise ValueError('Corridor resolution must be finite and positive')
    radius = PREFERENCE_RADIUS_M
    # The cap must be STRICTLY beyond the buffer: otherwise a cell arbitrarily
    # far from any core would be clipped to the accepted one-meter boundary.
    limit = max(math.ceil(radius/resolution + .5),math.ceil(ROAD_BUFFER_M/resolution)+1)
    halo = limit+1
    height,width = core.shape
    block = max(1,int(block_cells)//width)
    for first in range(0,height,block):
        last = min(height,first+block)
        lo,hi = max(0,first-halo),min(height,last+halo)
        inside = np.asarray(core[lo:hi] == 0)
        inward = np.maximum(0.,_bounded_obstacle_distance(inside,limit)*resolution-.5*resolution)
        # True padding represents NO core beyond the image. False padding
        # here would invent a free shoulder around the entire image boundary.
        outward = _bounded_obstacle_distance(~inside,limit,pad_value=True)*resolution
        allowed = outward <= ROAD_BUFFER_M+1e-9
        costs = np.rint(np.where(inside,
            PREFERENCE_CORE_MAX*np.clip(1.-inward/radius,0.,1.),
            PREFERENCE_CORE_MAX+(PREFERENCE_MAX-PREFERENCE_CORE_MAX)*
                np.clip(outward/ROAD_BUFFER_M,0.,1.))).astype('u1')
        costs[~allowed] = 0
        selected = slice(first-lo,last-lo)
        yield first,last,allowed[selected],costs[selected]


def preference_rows(core, resolution, block_cells=65536):
    """Read-only convenience for tests and offline NavFn reproductions."""
    for first,last,_allowed,costs in road_permission_rows(core,resolution,block_cells):
        yield first,last,costs


def export_preference(directory, nav, core):
    directory = Path(directory)
    height,width = core.shape
    path = directory/'corridor_preference.pgm'
    image = create_pgm(path,width,height,fill=0)
    try:
        for first,last,values in preference_rows(core,float(nav['resolution'])):
            image[first:last] = values
        image.flush()
    finally:
        image._mmap.close()
    (directory/'corridor_preference.yaml').write_text(yaml.safe_dump(
        dict(nav,image=path.name,mode='raw')))
    return dict(version=2,kind='global_only_core_and_shoulder_preference',
        mask_yaml='corridor_preference.yaml',mask_image=path.name,mask_sha256=_hash(path),
        mask_topic=PREFERENCE_TOPIC,filter_info_topic=PREFERENCE_INFO_TOPIC,
        radius_m=PREFERENCE_RADIUS_M,maximum_soft_occupancy=PREFERENCE_MAX,
        core_maximum_soft_occupancy=PREFERENCE_CORE_MAX,buffer_width_m=ROAD_BUFFER_M,
        outside_occupancy=0)


def validate_preference_message(message, boundary):
    """Startup check: a separate same-lattice mask, never motion permission."""
    info,pose = message.info,message.info.origin
    q = pose.orientation
    if (message.header.frame_id != 'map' or info.width != boundary.width or
            info.height != boundary.height or
            not math.isclose(info.resolution,boundary.resolution,rel_tol=0.,abs_tol=1e-9) or
            not np.allclose([pose.position.x,pose.position.y],boundary.origin,rtol=0.,atol=1e-8) or
            not np.allclose([q.x,q.y,q.z,abs(q.w),pose.position.z],[0.,0.,0.,1.,0.],atol=1e-8)):
        raise ValueError('道路居中偏好与通行带坐标不一致')
    values = np.asarray(message.data)
    if (values.ndim != 1 or values.size != boundary.width*boundary.height or
            values.dtype.kind not in 'iu' or (values < 0).any() or
            (values > PREFERENCE_MAX).any()):
        raise ValueError('道路居中偏好必须完整且只有 0..30 非致命代价')
    if (values.reshape(boundary.allowed.shape)[~boundary.allowed] != 0).any():
        raise ValueError('道路居中偏好不得改变通行带外的权限')
    return True


def validate_preference(directory, nav, mask, descriptor):
    expected = dict(version=2,kind='global_only_core_and_shoulder_preference',
        mask_yaml='corridor_preference.yaml',mask_image='corridor_preference.pgm',
        mask_topic=PREFERENCE_TOPIC,filter_info_topic=PREFERENCE_INFO_TOPIC,
        radius_m=PREFERENCE_RADIUS_M,maximum_soft_occupancy=PREFERENCE_MAX,
        core_maximum_soft_occupancy=PREFERENCE_CORE_MAX,buffer_width_m=ROAD_BUFFER_M,outside_occupancy=0)
    if not isinstance(descriptor,dict) or any(descriptor.get(k) != v for k,v in expected.items()):
        raise ValueError('地图缺少有效的全局道路居中偏好')
    path = Path(directory)/'corridor_preference.pgm'
    if _hash(path) != descriptor.get('mask_sha256'):
        raise ValueError('道路居中偏好校验失败')
    config = yaml.safe_load((Path(directory)/'corridor_preference.yaml').read_text())
    if config != dict(nav,image=path.name,mode='raw'):
        raise ValueError('道路居中偏好与导航栅格坐标不一致')
    image = read_pgm(path)
    try:
        if image.shape != mask.shape:
            raise ValueError('道路居中偏好尺寸无效')
        height,width = mask.shape
        block = max(1,65536//width)
        for first in range(0,height,block):
            rows = slice(first,min(height,first+block))
            if ((image[rows] > PREFERENCE_MAX).any() or
                    (image[rows][mask[rows] == 100] != 0).any()):
                raise ValueError('道路居中偏好包含禁止的代价值')
    finally:
        image._mmap.close()


def export_boundary(directory, allowed_cells, *, body_cells=()):
    """Preserve road/body core and export its authorized 1m navigation buffer."""
    directory = Path(directory)
    nav = yaml.safe_load((directory/'nav.yaml').read_text())
    resolution = float(nav['resolution'])
    if nav.get('mode') != 'trinary' or nav.get('negate') != 0 or nav['origin'][2] != 0:
        raise ValueError('Corridor mask requires the aligned runtime navigation grid')
    lower = np.rint(np.asarray(nav['origin'][:2])/resolution).astype(np.int64)
    if not np.allclose(lower*resolution,nav['origin'][:2],atol=1e-8):
        raise ValueError('Corridor map origin is not on its canonical cell lattice')
    old_grid = read_pgm(directory/nav['image'])
    height,width = old_grid.shape
    old_grid._mmap.close()
    upper = lower + [width-1,height-1]
    radius = int(math.ceil(BODY_CLEARANCE_M/resolution - 1e-10))
    offsets = [(x,y) for x in range(-radius,radius+1)
               for y in range(-radius,radius+1) if x*x+y*y <= radius*radius]
    core_lower = core_upper = None
    for cells in cell_chunks(allowed_cells):
        core_lower = cells.min(axis=0) if core_lower is None else np.minimum(core_lower,cells.min(axis=0))
        core_upper = cells.max(axis=0) if core_upper is None else np.maximum(core_upper,cells.max(axis=0))
    # Preserve existing map bounds and the complete authorized body/core
    # margin, then include its full one-meter buffer without clipping.
    for cells in cell_chunks(body_cells):
        lo,hi = cells.min(axis=0)-radius,cells.max(axis=0)+radius
        core_lower = lo if core_lower is None else np.minimum(core_lower,lo)
        core_upper = hi if core_upper is None else np.maximum(core_upper,hi)
    if core_lower is None:
        raise ValueError('本地图没有有效通行带；不会自动切换成全地图导航')
    buffer_cells = int(math.ceil(ROAD_BUFFER_M/resolution))
    lower = np.minimum(lower,core_lower-buffer_cells)
    upper = np.maximum(upper,core_upper+buffer_cells)
    width,height = map(int,upper-lower+1)
    nav['origin'] = [float(lower[0]*resolution),float(lower[1]*resolution),0.]
    # The previous implementation already overwrote every final static pixel
    # from permission. Recreate it directly in the private cache stage. The
    # new shoulder is explicitly authorized static permission; its live
    # obstacles are still marked independently by Nav2 after this map loads.
    source = create_pgm(directory/nav['image'],width,height,fill=0)
    mask = create_pgm(directory/'corridor_keepout.pgm',width,height,fill=100)
    core = create_pgm(directory/'corridor_core.pgm',width,height,fill=100)
    count = core_count = 0
    try:
        for cells in cell_chunks(allowed_cells):
            x,y = cells[:,0]-lower[0],height-1-(cells[:,1]-lower[1])
            if ((x < 0)|(y < 0)|(x >= width)|(y >= height)).any():
                raise ValueError('Recorded corridor extends outside its prepared map grid')
            core[y,x] = 0
        # Add a bounded margin only along the recorded body trajectory. A
        # current live pose never creates a moving free bubble. This prevents
        # a few cm of placement/localization/grid-phase variation from putting
        # the physical footprint outside a cap that was exactly body-sized.
        for cells in cell_chunks(body_cells):
            for dx,dy in offsets:
                x = cells[:,0]+dx-lower[0]
                y = height-1-(cells[:,1]+dy-lower[1])
                core[y,x] = 0
        for first,last,allowed,_soft in road_permission_rows(core,resolution):
            rows = slice(first,last)
            mask[rows] = np.where(allowed,0,100)
            source[rows] = np.where(allowed,254,0)
            count += int(np.count_nonzero(allowed))
            core_count += int(np.count_nonzero(core[rows] == 0))
        if not count:
            raise ValueError('本地图没有有效通行带；不会自动切换成全地图导航')
        source.flush(); mask.flush();core.flush()
        write_observed_free(source,directory/'observed_free.npz',lower)
        preference = export_preference(directory,nav,core)
    finally:
        source._mmap.close(); mask._mmap.close();core._mmap.close()
    (directory/'nav.yaml').write_text(yaml.safe_dump(nav))
    descriptor = dict(nav,image='corridor_keepout.pgm',mode='raw')
    (directory/'corridor_keepout.yaml').write_text(yaml.safe_dump(descriptor))
    (directory/'corridor_core.yaml').write_text(yaml.safe_dump(dict(nav,image='corridor_core.pgm',mode='raw')))
    print(f'通行带边界：已记录机身覆盖区向四周放宽 {BODY_CLEARANCE_M*100:g}cm'
          f'（{radius} 格）；道路外侧增加 {ROAD_BUFFER_M:g}m 缓冲，'
          f'静态地图和禁行掩码同步更新，可通行 {count:,} 格。',
          file=sys.stderr,flush=True)
    print('已缓存全局道路偏好：原道路 0..10，外侧缓冲 10..30 非致命代价；'
          '实时障碍仍按原规则阻挡。三维显示只清理原道路核心。',file=sys.stderr,flush=True)
    return dict(version=6,mode='surveyed_corridor_only',frame_id='map',
                mask_yaml='corridor_keepout.yaml',mask_image='corridor_keepout.pgm',
                mask_sha256=_hash(directory/'corridor_keepout.pgm'),allowed_cells=count,
                recorded_body_cells=len(body_cells),interior_policy='all_confirmed_cells_free',
                body_clearance_m=BODY_CLEARANCE_M,body_clearance_cells=radius,
                body_evidence='recorded_optimized_body_footprint_with_scan_continuity',
                buffer_width_m=ROAD_BUFFER_M,core_cells=core_count,
                core_mask_yaml='corridor_core.yaml',core_mask_image='corridor_core.pgm',
                core_mask_sha256=_hash(directory/'corridor_core.pgm'),
                mask_topic=MASK_TOPIC,filter_info_topic=INFO_TOPIC,
                global_preference=preference)


def validate_boundary(directory, metadata):
    directory = Path(directory)
    descriptor = metadata.get('corridor_boundary')
    if (not isinstance(descriptor,dict) or descriptor.get('version') != 6 or
            descriptor.get('mode') != 'surveyed_corridor_only' or
            descriptor.get('body_clearance_m') != BODY_CLEARANCE_M or
            descriptor.get('buffer_width_m') != ROAD_BUFFER_M or
            descriptor.get('core_mask_yaml') != 'corridor_core.yaml' or
            descriptor.get('core_mask_image') != 'corridor_core.pgm' or
            descriptor.get('interior_policy') != 'all_confirmed_cells_free' or
            descriptor.get('mask_yaml') != 'corridor_keepout.yaml' or
            descriptor.get('mask_image') != 'corridor_keepout.pgm' or
            descriptor.get('mask_topic') != MASK_TOPIC or descriptor.get('filter_info_topic') != INFO_TOPIC):
        raise ValueError('地图缺少有效的通行带导航边界，不能启动不受限导航')
    path = directory/'corridor_keepout.pgm'
    if _hash(path) != descriptor.get('mask_sha256'):
        raise ValueError('通行带导航 mask 校验失败')
    nav = yaml.safe_load((directory/'nav.yaml').read_text())
    if descriptor.get('body_clearance_cells') != int(math.ceil(BODY_CLEARANCE_M/float(nav['resolution'])-1e-10)):
        raise ValueError('通行带机身余量与当前栅格分辨率不一致')
    config = yaml.safe_load((directory/'corridor_keepout.yaml').read_text())
    if config != dict(nav,image='corridor_keepout.pgm',mode='raw'):
        raise ValueError('通行带 mask 与导航栅格坐标不一致')
    core_config = yaml.safe_load((directory/'corridor_core.yaml').read_text())
    if (core_config != dict(nav,image='corridor_core.pgm',mode='raw') or
            _hash(directory/'corridor_core.pgm') != descriptor.get('core_mask_sha256')):
        raise ValueError('原道路核心 mask 坐标或校验无效')
    pixels = read_pgm(path)
    nav_pixels = read_pgm(directory/nav['image'])
    core = read_pgm(directory/'corridor_core.pgm')
    try:
        if pixels.shape != nav_pixels.shape or core.shape != pixels.shape:
            raise ValueError('通行带 mask 像素尺寸无效')
        count = core_count = 0
        height,width = pixels.shape
        block = max(1,65536//width)
        for first in range(0,height,block):
            rows = slice(first,min(height,first+block))
            values = pixels[rows]
            if not np.isin(values, [0, 100]).all():
                raise ValueError('通行带 mask 像素必须是 raw 0/100 二值')
            original = core[rows]
            if not np.isin(original,[0,100]).all() or np.any((original == 0)&(values != 0)):
                raise ValueError('原道路核心必须完整保留在通行范围内')
            core_count += int(np.count_nonzero(original == 0))
            blocked = values == 100
            if np.any(blocked & (nav_pixels[rows] != 0)):
                raise ValueError('静态地图在通行带外仍有可通行区域')
            if np.any(~blocked & (nav_pixels[rows] != 254)):
                raise ValueError('人工确认通行区的静态栅格未全部设为可通行')
            count += int(np.count_nonzero(~blocked))
        if count != descriptor['allowed_cells']:
            raise ValueError('通行带 mask 数量与记录不符')
        if core_count != descriptor.get('core_cells'):
            raise ValueError('原道路核心数量与记录不符')
        validate_preference(directory,nav,pixels,descriptor.get('global_preference'))
    finally:
        pixels._mmap.close(); nav_pixels._mmap.close();core._mmap.close()
    return descriptor
