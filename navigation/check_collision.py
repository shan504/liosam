#!/usr/bin/env python3
"""Read-only footprint collision evidence from the running navigation stack.

Samples each grid in its own origin/frame; no grid, parameter, goal or command
is written. A snapshot can identify a current intersection, not retrospectively
prove which cell rejected a previously simulated DWB trajectory.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/'original_go2/go2_3d'))
from corridor_boundary import polygon_cells


def dwb_edge_cells(vertices, resolution):
    """Humble ObstacleFootprintCritic's inclusive, floor-indexed edge samples.

    Consecutive edges follow vertex order; the final closing edge is traversed
    from the first vertex to the last, as obstacle_footprint.cpp does.
    """
    indices = np.floor(np.asarray(vertices)/resolution).astype(np.int64)
    result = []
    pairs = list(zip(indices[:-1], indices[1:])) + [(indices[0], indices[-1])]
    for a,b in pairs:
        delta = b-a
        major = int(np.argmax(np.abs(delta)))
        minor = 1-major
        steps = int(abs(delta[major]))
        along = np.arange(steps+1, dtype=np.int64)
        edge = np.repeat(a[None,:], steps+1, axis=0)
        if steps:
            edge[:,major] += np.sign(delta[major])*along
            edge[:,minor] += np.sign(delta[minor]) * ((steps//2 + along*abs(delta[minor]))//steps)
        result.append(edge)
    return np.unique(np.concatenate(result), axis=0)


def quaternion_matrix(q):
    values = np.array([q.x, q.y, q.z, q.w], dtype=float)
    norm = np.linalg.norm(values)
    if not np.isfinite(values).all() or norm < 1e-8:
        raise ValueError('Invalid quaternion')
    x,y,z,w = values/norm
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def apply_transform(points, transform):
    points = np.asarray(points, dtype=float)
    t = transform.translation
    return points @ quaternion_matrix(transform.rotation).T + [t.x,t.y,t.z]


class Grid:
    def __init__(self, msg):
        info = msg.info
        self.data = np.asarray(msg.data, dtype=np.int16)
        self.width, self.height = int(info.width), int(info.height)
        self.resolution = float(info.resolution)
        if (self.width <= 0 or self.height <= 0 or
                not math.isfinite(self.resolution) or self.resolution <= 0 or
                self.data.size != self.width*self.height or
                (self.data < -1).any() or (self.data > 100).any()):
            raise ValueError('Invalid OccupancyGrid')
        self.data = self.data.reshape(self.height, self.width)
        self.rotation = quaternion_matrix(info.origin.orientation)
        if not np.allclose(self.rotation[2], [0.,0.,1.], atol=1e-6):
            raise ValueError('OccupancyGrid origin is not planar')
        p = info.origin.position
        self.origin = np.array([p.x,p.y,p.z], dtype=float)
        if not np.isfinite(self.origin).all():
            raise ValueError('Invalid grid origin')
        self.frame = msg.header.frame_id

    def local(self, xyz):
        return (np.asarray(xyz)-self.origin) @ self.rotation

    def centers(self, cells):
        xyz = np.column_stack(((cells+.5)*self.resolution, np.zeros(len(cells))))
        return xyz @ self.rotation.T + self.origin

    def values(self, xyz):
        xy = self.local(xyz)[:,:2]/self.resolution
        if not np.isfinite(xy).all():
            raise ValueError('Nonfinite grid query')
        cells = np.floor(xy).astype(np.int64)
        inside = ((cells[:,0] >= 0) & (cells[:,0] < self.width) &
                  (cells[:,1] >= 0) & (cells[:,1] < self.height))
        result = np.full(len(cells), -2, dtype=np.int16)  # outside differs from unknown -1
        result[inside] = self.data[cells[inside,1],cells[inside,0]]
        return result

    def footprint(self, xyz):
        polygon = self.local(xyz)[:,:2]
        interior = polygon_cells(polygon, self.resolution)
        edges = dwb_edge_cells(polygon, self.resolution)
        cells = np.unique(np.concatenate((interior,edges)), axis=0)
        centers = self.centers(cells)
        values = self.values(centers)
        edge_values = self.values(self.centers(edges))
        counts = {str(int(value)): int(count) for value,count in
                  zip(*np.unique(values, return_counts=True))}
        return cells, centers, values, dict(cells=len(cells), values=counts,
            lethal=int(np.sum(values == 100)), inscribed=int(np.sum(values == 99)),
            unknown=int(np.sum(values == -1)), outside=int(np.sum(values == -2)),
            dwb_edge_cells=len(edges), dwb_edge_lethal=int(np.sum(edge_values == 100)),
            dwb_edge_unknown=int(np.sum(edge_values == -1)),
            dwb_edge_outside=int(np.sum(edge_values == -2)),
            extra_boundary_cells=len(cells)-len(interior))


def stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec/1e9


def bounded_latest_tf(requested, latest, now):
    """A labelled snapshot fallback, never authority for motion or old faults."""
    requested, latest, now = map(float, (requested, latest, now))
    if not all(math.isfinite(x) for x in (requested,latest,now)):
        raise ValueError('Nonfinite TF snapshot time')
    age, difference = now-latest, requested-latest
    if age < -.1 or age > .5 or abs(difference) > .5:
        raise ValueError('Latest TF outside snapshot bounds: age=%.3fs requested_delta=%.3fs' %
                         (age,difference))
    return dict(fallback=True, requested_stamp_s=requested, used_stamp_s=latest,
                tf_age_s=round(age,6), requested_minus_used_s=round(difference,6))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=10.)
    args = parser.parse_args()
    if not 1. <= args.seconds <= 60.:
        parser.error('--seconds must be 1..60')
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from rclpy.time import Time
    from nav_msgs.msg import OccupancyGrid
    from geometry_msgs.msg import PolygonStamped
    from std_msgs.msg import String
    from tf2_ros import Buffer, TransformListener

    rclpy.init()
    node = rclpy.create_node('go2_read_collision_sources')
    buffer = Buffer()
    listener = TransformListener(buffer, node)
    messages = {}
    receipts = {}
    subscriptions = []

    def callback(name):
        def receive(message):
            messages[name] = message
            receipts[name] = time.monotonic()
        return receive

    retained = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                          durability=DurabilityPolicy.TRANSIENT_LOCAL)
    live = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                      durability=DurabilityPolicy.VOLATILE)
    for name, topic, kind, qos in (
        ('mask','/navigation/corridor_mask',OccupancyGrid,retained),
        ('map','/map',OccupancyGrid,retained),
        ('local','/local_costmap/costmap',OccupancyGrid,live),
        ('footprint','/local_costmap/published_footprint',PolygonStamped,live),
        ('control','/control/status',String,retained),
        ('operator','/operator/status',String,retained)):
        subscriptions.append(node.create_subscription(kind, topic, callback(name), qos))
    print('只读检查：采集足迹、局部代价地图、静态地图、通行带及 TF；不发送运动。', flush=True)
    end = time.monotonic()+args.seconds
    try:
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.1)
        for name in ('control','operator'):
            print(name+': '+(messages[name].data[:2000] if name in messages else '未收到'))
        missing = [name for name in ('mask','map','local','footprint') if name not in messages]
        if missing:
            print('未收到：'+', '.join(missing))
        if 'local' not in messages or 'footprint' not in messages:
            return 2
        now = node.get_clock().now().nanoseconds/1e9
        foot = messages['footprint']
        xyz = np.array([[p.x,p.y,p.z] for p in foot.polygon.points])
        if xyz.shape[0] < 3 or not np.isfinite(xyz).all():
            raise ValueError('Invalid published footprint')
        print('footprint='+json.dumps(dict(frame=foot.header.frame_id,
            age_s=round(now-stamp_seconds(foot.header.stamp),3),vertices=xyz.round(4).tolist())))
        grids = {}
        transforms = {}
        errors = {}
        tf_cache = {}
        approximate = False

        def transform(points, target, source, stamp):
            nonlocal approximate
            if target == source:
                return points
            key = (target,source,stamp.sec,stamp.nanosec)
            if key in tf_cache:
                return apply_transform(points, tf_cache[key])
            requested = stamp_seconds(stamp)
            try:
                value = buffer.lookup_transform(target, source, Time.from_msg(stamp))
                used = stamp_seconds(value.header.stamp)
                timing = dict(fallback=False,requested_stamp_s=requested,used_stamp_s=used,
                    tf_age_s=round(node.get_clock().now().nanoseconds/1e9-used,6))
            except Exception as exact_error:
                value = buffer.lookup_transform(target, source, Time())
                timing = bounded_latest_tf(requested,stamp_seconds(value.header.stamp),
                    node.get_clock().now().nanoseconds/1e9)
                timing['exact_lookup_error'] = str(exact_error)[:500]
                approximate = True
            print('tf_snapshot='+json.dumps(dict(target=target,source=source,**timing)))
            tf_cache[key] = value.transform
            return apply_transform(points, value.transform)

        for name in ('local','mask','map'):
            if name not in messages:
                continue
            msg = messages[name]
            try:
                grid = Grid(msg)
                polygon = transform(xyz,grid.frame,foot.header.frame_id,foot.header.stamp)
                cells, centers, values, counts = grid.footprint(polygon)
                grids[name] = grid
                transforms[name] = (cells,centers,values)
                # Mask 99 means soft preference, NOT costmap inscribed obstacle.
                if name == 'mask':
                    counts.pop('inscribed')
                    counts['forbidden'] = counts.pop('lethal')
                    counts['dwb_edge_forbidden'] = counts.pop('dwb_edge_lethal')
                    counts['allowed'] = int(np.sum((values >= 0) & (values < 100)))
                    counts['nonbinary_mask_cells'] = int(np.sum((values > 0) & (values < 100)))
                print(name+'='+json.dumps(dict(frame=grid.frame,resolution=grid.resolution,
                    source_age_s=round(now-stamp_seconds(msg.header.stamp),3),
                    receipt_age_s=round(time.monotonic()-receipts[name],3),**counts)))
            except Exception as exc:
                errors[name] = str(exc)
                print(name+' 检查不可用：'+str(exc))
        if 'local' in transforms:
            cells,centers,values = transforms['local']
            bad = np.flatnonzero(values == 100)
            samples = []
            # Spatially spread bounded samples; no image or entire map dump.
            selected = bad[np.linspace(0,len(bad)-1,min(8,len(bad)),dtype=int)] if len(bad) else []
            for index in selected:
                row = dict(local_cell=cells[index].tolist(),local_value=int(values[index]),
                           local_xyz=centers[index].round(4).tolist())
                for name in ('mask','map'):
                    if name not in grids:
                        row[name] = 'unavailable'
                        continue
                    try:
                        other = transform(centers[index:index+1], grids[name].frame,
                            grids['local'].frame, foot.header.stamp)
                        row[name] = int(grids[name].values(other)[0])
                    except Exception as exc:
                        row[name] = 'TF unavailable: '+str(exc)
                samples.append(row)
            print('local_lethal_samples='+json.dumps(samples))
        print('数值说明：局部代价图 100=致命障碍，99=内切膨胀，0..98=其他代价；'
              '通行带 mask 100=禁行，0..99=允许；-1=未知，-2=范围外。')
        print('足迹统计含内部和 DWB 栅格边界；dwb_edge_* 单列控制器边界采样。'
              '这是当前足迹快照，不等同于完整未来轨迹检查。'
              'mask 禁行与 local 致命重合说明边界参与；mask 允许而 local 致命需再看静态图/实时障碍，'
              '以及不同栅格原点投影时的相邻边界格；单个格子中心采样不能排除这些影响。')
        if approximate:
            print('注意：部分坐标转换采用明确标注的最近 TF（年龄及时间差均受 0.5 秒限制）；'
                  '来源归因属于近似现场快照，不能作为先前目标失败时的同时间证据。')
        if now-stamp_seconds(foot.header.stamp) > 1.5 or now-stamp_seconds(messages['local'].header.stamp) > 1.5:
            print('注意：足迹或局部代价图超过 1.5 秒，不能据此判断当前碰撞。')
            return 3
        return 2 if errors or missing else 0
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
