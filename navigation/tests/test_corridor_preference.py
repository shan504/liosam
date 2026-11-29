"""A global-only planning preference cannot become static permission/obstacles."""
import ast
import copy
import hashlib
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
GO2 = ROOT/'navigation/original_go2/go2_3d'
sys.path[:0] = [str(ROOT/'navigation'),str(GO2)]
import corridor_boundary as boundary
import prepare_go2_map as maps
from grid_io import create_pgm,read_pgm
from test_corridor_boundary import grid_message
from test_corridor_without_scipy import no_scipy
from test_nav2_terrain_height import generated_config


def preference(mask,resolution=.05,block_cells=65536):
    output = np.zeros_like(mask,dtype='u1')
    for first,last,values in boundary.preference_rows(mask,resolution,block_cells):
        output[first:last] = values
    return output


def permission(core,resolution=.05):
    result = np.zeros(core.shape,dtype=bool)
    for first,last,allowed,_costs in boundary.road_permission_rows(core,resolution):
        result[first:last] = allowed
    return result


def disk_dilation(core,radius):
    """Independent integer-circle oracle, without the production distance code."""
    output = core.copy()
    y,x = np.nonzero(core)
    for dy in range(-radius,radius+1):
        for dx in range(-radius,radius+1):
            if dx*dx+dy*dy>radius*radius:continue
            yy,xx = y+dy,x+dx
            inside = (xx>=0)&(yy>=0)&(xx<core.shape[1])&(yy<core.shape[0])
            output[yy[inside],xx[inside]] = True
    return output


class GlobalRoadPreference(unittest.TestCase):
    def test_exact_distance_and_chunk_seams_without_scipy(self):
        rng = np.random.default_rng(17)
        with no_scipy():
            for shape in [(19,31),(35,17)]:
                allowed = rng.random(shape)>.15
                allowed[3:-3,3:-3] = True
                padded = np.pad(allowed,1,constant_values=False)
                forbidden = np.argwhere(~padded)
                exact = np.empty(shape)
                for y,x in np.ndindex(shape):
                    exact[y,x] = min(7.,np.linalg.norm(forbidden-[y+1,x+1],axis=1).min())
                np.testing.assert_allclose(boundary._bounded_obstacle_distance(allowed,7),exact)
                mask = np.where(allowed,0,100)
                before = mask.copy()
                np.testing.assert_array_equal(preference(mask,block_cells=shape[1]*2),
                                              preference(mask,block_cells=10**6))
                np.testing.assert_array_equal(mask,before)

    def test_no_phantom_core_at_small_image_boundaries_and_exact_one_meter(self):
        for shape in [(3,5),(80,4),(4,80),(80,90)]:
            core = np.full(shape,100,dtype='u1')
            self.assertFalse(permission(core).any())
            self.assertFalse(preference(core).any())
        core = np.full((80,90),100,dtype='u1');core[40,45]=0
        expanded = permission(core)
        np.testing.assert_array_equal(expanded,disk_dilation(core==0,20))
        self.assertTrue(expanded[40,65]);self.assertFalse(expanded[40,66])
        self.assertFalse(expanded[0,0]);self.assertFalse(expanded[-1,-1])
        soft = preference(core)
        self.assertEqual(soft[40,65],30)
        self.assertEqual(soft[40,66],0)

    def test_bent_and_concave_roads_keep_binary_static_permission_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp,no_scipy():
            for name,corner in [('soft_straight',False),('soft_hairpin',True)]:
                directory = Path(tmp)/name;directory.mkdir()
                allowed = np.zeros((140,160),dtype=bool)
                allowed[25:45,25:135] = True
                if corner:
                    allowed[25:115,115:135] = True
                    allowed[95:115,25:135] = True
                expected = disk_dilation(allowed,20)
                image = create_pgm(directory/'nav.pgm',160,140,fill=205)
                image.flush();image._mmap.close()
                nav = dict(image='nav.pgm',resolution=.05,origin=[-2.,-1.,0.],
                           mode='trinary',negate=0,occupied_thresh=.65,free_thresh=.25)
                (directory/'nav.yaml').write_text(yaml.safe_dump(nav))
                y,x = np.nonzero(allowed)
                descriptor = boundary.export_boundary(directory,set(zip(x-40,y-20)))
                boundary.validate_boundary(directory,{'corridor_boundary':descriptor})
                mask = read_pgm(directory/'corridor_keepout.pgm')
                static = read_pgm(directory/'nav.pgm')
                soft = read_pgm(directory/'corridor_preference.pgm')
                core = read_pgm(directory/'corridor_core.pgm')
                try:
                    np.testing.assert_array_equal(core[::-1],np.where(allowed,0,100))
                    np.testing.assert_array_equal(mask[::-1],np.where(expected,0,100))
                    np.testing.assert_array_equal(static[::-1],np.where(expected,254,0))
                    values = np.array(soft[::-1])
                    self.assertTrue((values[~expected] == 0).all())
                    self.assertGreater(values[25,60],values[34,60])
                    self.assertLessEqual(int(values[allowed].max()),10)
                    self.assertTrue((values[expected&~allowed]>=10).all())
                    self.assertLessEqual(int(values.max()),30)
                    # Exact Humble Costmap2D occupancy conversion; neither
                    # NavFn's inscribed cutoff nor DWB's lethal cutoff is hit.
                    costs = np.floor(values.astype(float)*254/100+.5).astype('u1')
                    self.assertLess(int(costs.max()),253)
                    live = np.zeros_like(costs);live[34,60] = 254
                    self.assertEqual(np.maximum(costs,live)[34,60],254)
                    if corner:self.assertEqual(mask[::-1][69,50],100)
                finally:
                    mask._mmap.close();static._mmap.close();soft._mmap.close();core._mmap.close()
                broken = read_pgm(directory/'corridor_preference.pgm',mode='r+')
                broken[0,0] = 100;broken.flush();broken._mmap.close()
                with self.assertRaisesRegex(ValueError,'偏好校验失败'):
                    boundary.validate_boundary(directory,{'corridor_boundary':descriptor})

    def test_preference_cache_change_does_not_reaggregate_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            core = maps.cache_key(directory,[],geometry_only=True)
            final = maps.cache_key(directory,[])
            original = Path.read_bytes
            def read(path):
                value = original(path)
                return value+b'\n# preference changed\n' if path == GO2/'corridor_boundary.py' else value
            with patch.object(Path,'read_bytes',read):
                self.assertEqual(maps.cache_key(directory,[],geometry_only=True),core)
                self.assertNotEqual(maps.cache_key(directory,[]),final)

    def test_runtime_mask_alignment_range_and_info_are_checked(self):
        allowed = np.zeros((100,130),bool);allowed[40:60,50:80] = True
        msg = grid_message(permission(np.where(allowed,0,100)))
        grid = boundary.BoundaryGrid.from_message(msg)
        good = copy.deepcopy(msg)
        good.data = preference(np.where(allowed,0,100)).ravel().tolist()
        self.assertTrue(boundary.validate_preference_message(good,grid))
        for mutate in (lambda m:setattr(m.header,'frame_id','odom'),
                       lambda m:setattr(m.info.origin.position,'x',3.),
                       lambda m:setattr(m.info,'resolution',.1),
                       lambda m:m.data.__setitem__(0,10),
                       lambda m:m.data.__setitem__(100,99),
                       lambda m:m.data.pop()):
            bad = copy.deepcopy(good);mutate(bad)
            with self.assertRaises(ValueError):boundary.validate_preference_message(bad,grid)
        info = NS(type=0,base=0.,multiplier=1.,filter_mask_topic=boundary.PREFERENCE_TOPIC)
        self.assertTrue(boundary.validate_filter_info(info,boundary.PREFERENCE_TOPIC))
        with self.assertRaises(ValueError):boundary.validate_filter_info(info)

    def test_generated_global_only_filter_and_both_launch_lifecycles(self):
        with tempfile.TemporaryDirectory() as tmp:
            config,_ = generated_config(Path(tmp)/'config')
        local = config['local_costmap']['local_costmap']['ros__parameters']
        glob = config['global_costmap']['global_costmap']['ros__parameters']
        self.assertEqual(local['filters'],['corridor_keepout'])
        self.assertNotIn('corridor_preference',local)
        self.assertEqual(glob['filters'],['corridor_keepout','corridor_preference'])
        self.assertEqual(glob['corridor_preference'],dict(plugin='nav2_costmap_2d::KeepoutFilter',
                         enabled=True,filter_info_topic=boundary.PREFERENCE_INFO_TOPIC))
        for node in (local,glob):
            self.assertEqual(node['inflation_layer']['inflation_radius'],.05)
        for filename in (GO2/'stack.launch.py',ROOT/'navigation/replay.launch.py'):
            tree = ast.parse(filename.read_text())
            nodes = [n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='Node']
            named = {next((k.value.value for k in n.keywords if k.arg=='name' and isinstance(k.value,ast.Constant)),None):n for n in nodes}
            for name in ('corridor_preference_server','corridor_preference_info_server'):
                self.assertIn(name,named)
                if filename.name == 'stack.launch.py':
                    self.assertTrue(any(k.arg=='condition' and ast.unparse(k.value)=='navigation'
                                        for k in named[name].keywords))
            lifecycle = named['lifecycle_manager_map']
            lists = [v for d in ast.walk(lifecycle) if isinstance(d,ast.Dict)
                     for k,v in zip(d.keys,d.values) if isinstance(k,ast.Constant) and k.value=='node_names']
            self.assertIn('corridor_preference_server',ast.literal_eval(lists[0]))
            self.assertIn('corridor_preference_info_server',ast.literal_eval(lists[0]))

    def test_readiness_waits_for_valid_preference_and_recovers_from_replacement(self):
        tree = ast.parse((GO2/'nav2_ready.py').read_text())
        klass = next(n for n in tree.body if isinstance(n,ast.ClassDef))
        ns = dict(Node=object,time=NS(monotonic=lambda:10.),
            validate_preference_message=boundary.validate_preference_message,
            validate_filter_info=boundary.validate_filter_info,PREFERENCE_TOPIC=boundary.PREFERENCE_TOPIC)
        exec(compile(ast.Module(body=[klass],type_ignores=[]),'nav2_ready','exec'),ns)
        node = ns['Nav2Ready'].__new__(ns['Nav2Ready'])
        msg = grid_message(np.ones((20,30),bool))
        node.corridor = boundary.BoundaryGrid.from_message(msg);node.corridor_info = True
        node.preference_message = None;node.preference_ready = node.preference_info = False
        node.preference_error='waiting for preference';node.attempted=False;node.ready_since=1.
        reports=[];node.wait_reason=None;node.wait_reported=0.;node.report=reports.append
        node.tick();self.assertIsNone(node.ready_since)
        self.assertIn('preference',reports[-1])
        good = copy.deepcopy(msg);good.data = [0]*600
        node.on_preference(good);self.assertTrue(node.preference_ready)
        bad = copy.deepcopy(good);bad.data[0]=100
        node.on_preference(bad);self.assertFalse(node.preference_ready)
        node.on_preference(good);self.assertTrue(node.preference_ready)
        node.tick();self.assertFalse(node.attempted)  # Missing info still blocks.
        node.on_preference_info(NS(type=0,base=0.,multiplier=1.,filter_mask_topic=boundary.PREFERENCE_TOPIC))
        self.assertTrue(node.preference_info)


if __name__=='__main__':unittest.main()
