"""Strict production surveyed-road boundary, without ROS or a moving robot."""
import ast
import copy
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
GO2 = ROOT/'navigation/original_go2/go2_3d'
for directory in (ROOT/'navigation', ROOT/'noetic', GO2):
    sys.path.insert(0,str(directory))
from corridor_boundary import (BoundaryGrid, polygon_cells, validate_filter_info,
                               validate_boundary, MASK_TOPIC, INFO_TOPIC)
from prepare_go2_map import prepare
from prepare_map import apply, point_array, rigid
from test_surveyed_corridor_map import (make_recording, save_recording, digest_tree,
                                       read_grid, pose_values)
from test_nav2_terrain_height import generated_config
import test_goal_frames as goal_fixture
goal=goal_fixture.goal


def grid_message(allowed, resolution=.05, origin=(-1.,-1.)):
    allowed = np.asarray(allowed,dtype=bool)
    return NS(header=NS(frame_id='map'),data=np.where(allowed,0,100).ravel().tolist(),
              info=NS(width=int(allowed.shape[1]),height=int(allowed.shape[0]),resolution=resolution,
                      origin=NS(position=NS(x=origin[0],y=origin[1],z=0.),
                                orientation=NS(x=0.,y=0.,z=0.,w=1.))))


def boundary_from_bundle(bundle,mask_name='corridor_keepout.pgm'):
    meta = yaml.safe_load((bundle/'metadata.yaml').read_text())
    validate_boundary(bundle,meta)
    config,pixels = read_grid(bundle)
    # Read the ordinary map helper with the mask image, preserving lower-left orientation.
    from grid_io import read_pgm
    mask = read_pgm(bundle/mask_name)
    try:
        return BoundaryGrid(np.array(mask[::-1] < 100),config['resolution'],config['origin'][:2]), pixels,meta
    finally:
        mask._mmap.close()


class BoundaryGeometry(unittest.TestCase):
    def test_whole_footprint_forbidden_interior_and_map_edges(self):
        allowed = np.ones((40,40),dtype=bool)
        grid = BoundaryGrid(allowed,.05,[-1.,-1.])
        self.assertTrue(grid.footprint_allowed(0.,0.,.4))
        allowed[20,20] = False  # No polygon vertex is inside this tiny hole.
        self.assertFalse(grid.footprint_allowed(0.,0.,.4))
        self.assertFalse(grid.footprint_allowed(1.,0.,0.))
        self.assertFalse(grid.footprint_allowed(0.,0.,float('nan')))
        np.testing.assert_array_equal(grid.contains([[0.,0.],[0.,.7],[10.,0.],[np.nan,0.]]),
                                      [False,True,False,False])
        # Tiny positive-area overlap beyond array bounds must never wrap or throw.
        for x in (-1.-1e-10,1.-1e-10):
            self.assertFalse(grid.footprint_allowed(x,0.,0.,[[0,0],[0,.05],[.05,.05],[.05,0]]))

    def test_rotated_and_concave_road_not_its_bounding_box(self):
        allowed = np.zeros((100,100),dtype=bool)
        allowed[10:30,10:90] = True
        allowed[30:90,70:90] = True
        grid = BoundaryGrid(allowed,.05,[0.,0.])
        np.testing.assert_array_equal(grid.contains([[1.,1.],[4.,3.],[1.,3.]]),[True,True,False])
        self.assertTrue(grid.footprint_allowed(2.,1.,0.))
        self.assertFalse(grid.footprint_allowed(3.4,1.45,math.pi/4))
        self.assertGreater(len(polygon_cells([[-.4,-.2],[-.4,.2],[.4,.2],[.4,-.2]],.05)),100)

    def test_strict_mask_and_filter_info(self):
        good = grid_message(np.ones((4,4),dtype=bool))
        self.assertTrue(BoundaryGrid.from_message(good).contains([[-.95,-.95]])[0])
        for mutate in (lambda m:setattr(m.header,'frame_id','odom'),
                       lambda m:m.data.__setitem__(0,-1),
                       lambda m:m.data.__setitem__(0,99),
                       lambda m:m.data.__setitem__(0,101),
                       lambda m:m.data.__setitem__(0,1.5),
                       lambda m:m.data.pop(),
                       lambda m:setattr(m.info.origin.orientation,'z',.1)):
            bad = copy.deepcopy(good); mutate(bad)
            with self.assertRaises(ValueError):
                BoundaryGrid.from_message(bad)
        info = NS(type=0,base=0.,multiplier=1.,filter_mask_topic=MASK_TOPIC)
        self.assertTrue(validate_filter_info(info))
        for field,value in [('type',1),('base',1.),('multiplier',2.),('filter_mask_topic','/other')]:
            bad=copy.deepcopy(info);setattr(bad,field,value)
            with self.assertRaises(ValueError):
                validate_filter_info(bad)


class StrictMapBoundary(unittest.TestCase):
    def test_all_confirmed_cells_free_in_static_map_and_binary_mask_two_shapes(self):
        from corridor_boundary import export_boundary
        from grid_io import create_pgm,read_pgm
        with tempfile.TemporaryDirectory() as tmp:
            for name,turn in [('free_straight',False),('free_corner',True)]:
                with self.subTest(map=name):
                    directory=Path(tmp)/name
                    directory.mkdir()
                    # Include real old obstacle (0), unknown (205), and free
                    # (254) pixels; the confirmed set must override them all.
                    source=create_pgm(directory/'nav.pgm',80,70,fill=205)
                    source[:,::3]=0;source[:,1::3]=254
                    source.flush();source._mmap.close()
                    nav=dict(image='nav.pgm',resolution=.05,origin=[-2.,-1.5,0.],
                             mode='trinary',negate=0,occupied_thresh=.65,free_thresh=.25)
                    (directory/'nav.yaml').write_text(yaml.safe_dump(nav))
                    allowed=np.zeros((70,80),dtype=bool)
                    allowed[20:40,10:70]=True
                    if turn:allowed[40:60,50:70]=True
                    y,x=np.nonzero(allowed)
                    cells=set(zip(x-40,y-30))
                    descriptor=export_boundary(directory,cells)
                    validate_boundary(directory,{'corridor_boundary':descriptor})
                    mask=read_pgm(directory/'corridor_keepout.pgm')
                    static=read_pgm(directory/'nav.pgm')
                    core=read_pgm(directory/'corridor_core.pgm')
                    try:
                        updated=yaml.safe_load((directory/'nav.yaml').read_text())
                        lower=np.rint(np.asarray(updated['origin'][:2])/.05).astype(int)
                        cy,cx=np.nonzero(core[::-1]==0)
                        self.assertEqual(set(zip(cx+lower[0],cy+lower[1])),cells)
                        expanded=mask[::-1]==0
                        np.testing.assert_array_equal(static[::-1],np.where(expanded,254,0))
                        self.assertTrue(np.all(expanded[core[::-1]==0]))
                        self.assertEqual(descriptor['interior_policy'],'all_confirmed_cells_free')
                        # Keepout is a max merge; static permission never
                        # clears a fresh live obstacle inside the same road.
                        column,row=-lower
                        live=np.zeros(expanded.shape,dtype='u1');live[row,column]=254
                        merged=np.maximum(live,np.where(expanded,0,254))
                        self.assertEqual(merged[row,column],254)
                        self.assertTrue((merged[~expanded]==254).all())
                        pixel_row=expanded.shape[0]-1-row
                    finally:
                        mask._mmap.close();static._mmap.close();core._mmap.close()
                    static=read_pgm(directory/'nav.pgm',mode='r+')
                    static[pixel_row,column]=0
                    static.flush();static._mmap.close()
                    with self.assertRaisesRegex(ValueError,'未全部设为可通行'):
                        validate_boundary(directory,{'corridor_boundary':descriptor})
                    static=read_pgm(directory/'nav.pgm',mode='r+')
                    static[pixel_row,column]=254
                    static.flush();static._mmap.close()
                    mask=read_pgm(directory/'corridor_keepout.pgm',mode='r+')
                    mask[pixel_row,column]=99
                    mask.flush();mask._mmap.close()
                    descriptor['mask_sha256']=hashlib.sha256((directory/'corridor_keepout.pgm').read_bytes()).hexdigest()
                    with self.assertRaisesRegex(ValueError,'0/100 二值'):
                        validate_boundary(directory,{'corridor_boundary':descriptor})

    def test_two_map_names_and_frames_default_prepare_cache_body_start_and_full_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name,tilted in [('boundary_level',False),('boundary_tilted',True)]:
                with self.subTest(name=name):
                    record=make_recording(root,name,tilted=tilted)
                    save_recording(record)
                    before=digest_tree(record['version'])
                    bundle=prepare(record['version'],root/'cache')
                    grid,pixels,meta=boundary_from_bundle(bundle)
                    self.assertEqual(digest_tree(record['version']),before)
                    self.assertEqual(prepare(record['version'],root/'cache'),bundle)
                    self.assertEqual(digest_tree(record['version']),before)
                    self.assertGreater(meta['corridor_boundary']['recorded_body_cells'],0)
                    np.testing.assert_array_equal(pixels[~grid.allowed],0)
                    np.testing.assert_array_equal(pixels[grid.allowed],254)
                    probes=apply(np.array([[.1,0.,0.],[2.,0.,0.],[3.5,0.,0.],
                                           [2.,.85,0.],[-1.,0.,0.]]),record['lane'])[:,:2]
                    core,_,_=boundary_from_bundle(bundle,'corridor_core.pgm')
                    np.testing.assert_array_equal(core.contains(probes),[True,True,True,False,False])
                    np.testing.assert_array_equal(grid.contains(probes),[True,True,True,True,True])
                    start=np.asarray(meta['map_start_pose'])
                    yaw=math.atan2(start[1,0],start[0,0])
                    self.assertTrue(grid.footprint_allowed(start[0,3],start[1,3],yaw))
                    self.assertTrue(grid.footprint_allowed(start[0,3],start[1,3],yaw+math.pi))
                    # A valid path still has the original high 3D matching geometry.
                    localized=apply(point_array(bundle/'map.pcd'),np.linalg.inv(record['lane']))
                    self.assertTrue(np.any((localized[:,2]>14.) & (abs(localized[:,1])<.5)))

    def test_hairpin_core_preserves_unsurveyed_middle_and_dynamic_marking_can_still_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            record=make_recording(root,'boundary_hairpin',tilted=True)
            route=[(0.,0.,0.),(.8,0.,.3),(1.6,.4,math.pi/2),
                   (1.6,1.2,math.pi/2),(.8,1.6,2.8),(0.,1.6,math.pi)]
            xy=(np.indices((100,80)).reshape(2,-1).T+.5)*.05-[1.5,1.]
            source=np.column_stack((apply(apply(np.column_stack((xy,np.zeros(len(xy)))),
                                              record['lane']),record['saved_from_map']),np.ones(len(xy))))
            with sqlite3.connect(record['database']) as db:
                for table in ('scans','poses','corridor_events'):
                    db.execute('DELETE FROM '+table)
                for i,(x,y,yaw) in enumerate(route):
                    stamp=(i+1)*1_000_000_000
                    body=record['saved_from_map']@record['lane']@rigid(
                        [x,y,.37],[0.,0.,math.sin(yaw/2),math.cos(yaw/2)])
                    lidar=body@record['mount']
                    local=np.column_stack((apply(source,np.linalg.inv(lidar)),source[:,3])).astype('<f4')
                    db.execute('INSERT INTO poses VALUES (?,?)',(stamp,json.dumps(pose_values(lidar))))
                    db.execute('INSERT INTO scans VALUES (?,?,?)',(stamp,stamp,local.tobytes()))
                    if i in (0,len(route)-1):
                        db.execute('INSERT INTO corridor_events VALUES (?,?,?)',
                                   (stamp,stamp,json.dumps(np.linalg.inv(record['mount']).tolist())))
            save_recording(record)
            bundle=prepare(record['version'],root/'cache')
            grid,pixels,_=boundary_from_bundle(bundle)
            probes=apply(np.array([[0.,0.,0.],[1.6,.8,0.],[0.,1.6,0.],[0.,.8,0.]]),
                         record['lane'])[:,:2]
            core,_,_=boundary_from_bundle(bundle,'corridor_core.pgm')
            np.testing.assert_array_equal(core.contains(probes),[True,True,True,False])
            # This narrow gap is within the user's newly authorized 1m
            # shoulder. Core provenance is unchanged; permission expands.
            np.testing.assert_array_equal(grid.contains(probes),[True,True,True,True])
            # Actual Humble filter is max-merged after ALL plugins. These exact
            # binary input costs assert intended contract; config test below
            # ensures that contract is wired as a filter, never as an early plugin.
            live=np.zeros_like(pixels,dtype=np.uint8)
            active=tuple(np.argwhere(grid.allowed)[len(np.argwhere(grid.allowed))//2])
            live[active]=254
            keepout=np.where(grid.allowed,0,254).astype(np.uint8)
            combined=np.maximum(live,keepout)
            np.testing.assert_array_equal(combined[~grid.allowed],254)
            self.assertEqual(combined[active],254)
            # Even a subsequent clearing cycle produces the same forbidden boundary.
            live[:]=0
            np.testing.assert_array_equal(np.maximum(live,keepout)[~grid.allowed],254)

    def test_scan_outage_never_connects_core_across_unconfirmed_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            record=make_recording(root,'boundary_outage')
            with sqlite3.connect(record['database']) as db:
                db.execute('DELETE FROM scans WHERE stamp > ? AND stamp < ?',
                           (2_000_000_000,6_000_000_000))
            save_recording(record)
            bundle=prepare(record['version'],root/'cache')
            grid,_,_=boundary_from_bundle(bundle)
            core,_,_=boundary_from_bundle(bundle,'corridor_core.pgm')
            probes=apply(np.array([[.4,0.,0.],[2.,0.,0.],[3.5,0.,0.]]),record['lane'])[:,:2]
            np.testing.assert_array_equal(core.contains(probes),[True,False,True])
            np.testing.assert_array_equal(grid.contains(probes),[True,True,True])

    def test_missing_corridor_fails_default_and_old_geometry_mode_cannot_supply_nav_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            record=make_recording(root,'missing_boundary',marked=False,events=False)
            save_recording(record)
            with self.assertRaisesRegex(ValueError,'通行带'):
                prepare(record['version'],root/'cache')
            self.assertFalse(any(p.name.startswith('original-go2-') for p in (root/'cache').iterdir()))
            geometry=prepare(record['version'],root/'cache',require_corridor=False)
            self.assertTrue(geometry.name.endswith('-geometry-only'))
            with self.assertRaisesRegex(ValueError,'通行带'):
                validate_boundary(geometry,yaml.safe_load((geometry/'metadata.yaml').read_text()))


class KeepoutConfiguration(unittest.TestCase):
    def test_both_filters_are_post_plugins_and_launch_mask_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            config,_=generated_config(Path(tmp)/'config')
            for name in ('local_costmap','global_costmap'):
                params=config[name][name]['ros__parameters']
                self.assertEqual(params['filters'],['corridor_keepout'] +
                                 (['corridor_preference'] if name == 'global_costmap' else []))
                from corridor_boundary import PADDED_FOOTPRINT
                footprint=np.asarray(json.loads(params['footprint']))
                padded=footprint+np.sign(footprint)*params['footprint_padding']
                np.testing.assert_allclose(padded,PADDED_FOOTPRINT)
                self.assertNotIn('corridor_keepout',params['plugins'])
                self.assertEqual(params['corridor_keepout'],dict(plugin='nav2_costmap_2d::KeepoutFilter',
                    enabled=True,filter_info_topic=INFO_TOPIC))
                self.assertTrue(params['obstacle_layer']['scan']['clearing'])
                self.assertTrue(params['obstacle_layer']['scan']['marking'])
            source=(GO2/'stack.launch.py').read_text()
            self.assertIn("'node_names':['map_server','corridor_mask_server','corridor_filter_info_server',",source)
            self.assertIn("'mask_topic':'/navigation/corridor_mask'",source)
            self.assertIn('nav2_costmap_2d::KeepoutFilter',(GO2/'check_nav2_plugins.py').read_text())

    def test_production_ready_tick_missing_mask_or_info_waits_without_recursion(self):
        path=GO2/'nav2_ready.py'
        body=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.ClassDef))
        ns=dict(Node=object,time=NS(monotonic=lambda:10.))
        exec(compile(ast.Module(body=[body],type_ignores=[]),str(path),'exec'),ns)
        node=ns['Nav2Ready'].__new__(ns['Nav2Ready'])
        node.attempted=False;node.ready_since=1.;node.wait_reason=None;node.wait_reported=0.
        node.corridor_error='waiting for mask/info';reports=[];node.report=reports.append
        # No localization/TF/client fields exist: the production tick must stop
        # at boundary readiness before touching any of those later checks.
        for grid,info in [(None,False),(None,True),(object(),False)]:
            node.corridor=grid;node.corridor_info=info;node.tick()
            self.assertIsNone(node.ready_since)
            self.assertFalse(node.attempted)
        self.assertEqual(len(reports),1)
        self.assertIn('waiting for mask/info',reports[0])


class CorridorGoalInput(unittest.TestCase):
    setUp=goal_fixture.GoalQueue.setUp

    def test_goal_center_inside_but_body_crosses_edge_is_rejected(self):
        allowed=np.zeros((100,100),dtype=bool);allowed[49:52,49:53]=True
        self.op.corridor=BoundaryGrid(allowed,1.,[-50.,-50.])
        self.op.on_goal(goal(x=2.8,y=1.,frame='map'))
        self.assertFalse(self.op.waypoints)
        self.assertIn('机身足迹超出',self.reports[-1])

    def test_missing_mask_cannot_queue_even_when_other_state_is_ready(self):
        self.op.corridor=None;self.op.corridor_error='missing mask'
        self.op.on_goal(goal(frame='map'))
        self.assertFalse(self.op.waypoints)
        self.assertIn('通行带边界未就绪',self.reports[-1])

    def test_goal_outside_allowed_mask_rejected_before_queue_even_if_static_map_free(self):
        allowed=np.ones((100,100),dtype=bool);allowed[51,52]=False
        self.op.corridor=BoundaryGrid(allowed,1.,[-50.,-50.])
        self.op.on_goal(goal(x=2.,y=1.,frame='map'))
        self.assertFalse(self.op.waypoints)
        self.assertIn('通行带',self.reports[-1])
        self.assertFalse(self.op.route_started)


if __name__=='__main__':
    unittest.main()
