#!/usr/bin/env python3
"""Offline NavFn-core reproduction, using caller-provided official Humble source.

No downloads, ROS installation, simulator or robot are used. The only ROS stub
is a no-op logging macro; the supplied NavFn implementation is compiled intact.
See NAVFN_CORRIDOR_EXPERIMENT.md for source URLs, scope and the run command.
"""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'original_go2/go2_3d'))
from corridor_boundary import BoundaryGrid,road_permission_rows,_bounded_obstacle_distance

DRIVER = r'''
#include <fstream>
#include <iostream>
#include <vector>
#include <cstdlib>
#include <algorithm>
#include "nav2_navfn_planner/navfn.hpp"
int main(int argc,char**argv) {
  if(argc!=8)return 2;
  int nx=std::atoi(argv[2]),ny=std::atoi(argv[3]);
  std::vector<unsigned char> costs(nx*ny);
  std::ifstream f(argv[1],std::ios::binary);
  f.read(reinterpret_cast<char*>(costs.data()),costs.size());if(!f)return 3;
  int start[2]={std::atoi(argv[4]),std::atoi(argv[5])};
  int goal[2]={std::atoi(argv[6]),std::atoi(argv[7])};
  costs[start[1]*nx+start[0]]=0;
  nav2_navfn_planner::NavFn nav(nx,ny);
  nav.setCostmap(costs.data(),true,false);
  // Match Humble NavfnPlanner::makePlan/getPlanFromPotential: expansion from
  // robot start, extraction from goal, and reverse the returned path array.
  nav.setStart(goal);nav.setGoal(start);
  if(!nav.calcNavFnAstar())return 4;
  nav.setStart(goal);
  if(!nav.calcPath(std::max(nx,ny)*4))return 5;
  for(int i=nav.getPathLen()-1;i>=0;--i)
    std::cout<<nav.getPathX()[i]<<','<<nav.getPathY()[i]<<'\n';
}
'''


def run_case(executable,directory,name,radius,origin):
    resolution,n = .05,180
    xy = (np.indices((n,n))[::-1].transpose(1,2,0)+.5)*resolution
    center = np.array([2.,2.])
    relative = xy-center
    distance = np.linalg.norm(relative,axis=2)
    theta = np.arctan2(relative[:,:,1],relative[:,:,0])
    allowed = (abs(distance-radius)<.5)&(theta>=-.2)&(theta<=math.pi/2+.2)
    mask = np.where(allowed,0,100)
    def binary_costmap(permission):
        grid = np.where(permission,0,254).astype('u1')
        edge_distance = _bounded_obstacle_distance(permission,2)*resolution
        grid[permission&(edge_distance<=.05)] = 253
        return grid
    binary = binary_costmap(allowed)
    # Existing .05m inflation: neighboring cells are within the inscribed
    # radius and therefore cost253; this does not invent a new safety band.
    soft = np.zeros_like(binary)
    expanded = np.zeros(allowed.shape,bool)
    for first,last,permission,values in road_permission_rows(mask,resolution):
        soft[first:last] = values
        expanded[first:last] = permission
    expanded_binary = binary_costmap(expanded)
    costs = np.floor(soft.astype(float)*254/100+.5).astype('u1')
    start = ((center+radius*np.array([math.cos(.05),math.sin(.05)]))/resolution).astype(int)
    goal = ((center+radius*np.array([math.sin(.05),math.cos(.05)]))/resolution).astype(int)
    result = dict(name=name,radius_m=radius,origin=origin,
        start_cell=start.tolist(),goal_cell=goal.tolist(),width_m=1.,results={})
    for label,grid,permission in [('old_binary',binary,allowed),
                                 ('expanded_binary',expanded_binary,expanded),
                                 ('expanded_soft',np.maximum(expanded_binary,costs),expanded)]:
        boundary = BoundaryGrid(permission,resolution,origin)
        path = directory/(name+'-'+label+'.bin');grid.tofile(path)
        output = subprocess.check_output([str(executable),str(path),str(n),str(n),
                    *map(str,start),*map(str,goal)],text=True)
        # Official NavfnPlanner::mapToWorld does not add half a cell.
        poses = np.loadtxt(io.StringIO(output),delimiter=',')*resolution+origin
        bad = 0
        # Use a centered 25cm tangent window. Omit first/last 25cm so this
        # checks bend clearance, not caller-selected endpoint orientation.
        for i in range(10,len(poses)-11):
            delta = poses[i+5]-poses[i-5]
            bad += not boundary.footprint_allowed(*poses[i],math.atan2(delta[1],delta[0]))
        clearance = .5-abs(np.linalg.norm(poses-(center+origin),axis=1)-radius)
        result['results'][label] = dict(path_points=len(poses),body_overlap_samples=bad,
            minimum_original_core_edge_clearance_m=round(float(clearance.min()),4),
            median_original_core_edge_clearance_m=round(float(np.median(clearance)),4),
            median_distance_from_original_road_center_m=round(float(np.median(.5-clearance)),4),
            outside_original_core_samples=int(np.sum(clearance<0)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True,help='official Humble navfn.cpp')
    parser.add_argument('--include',type=Path,required=True,help='directory containing nav2_navfn_planner/navfn.hpp')
    args = parser.parse_args()
    compiler = shutil.which('g++')
    if not compiler:parser.error('g++ is required only for this offline experiment')
    source = args.source.resolve(strict=True);include = args.include.resolve(strict=True)
    header = include/'nav2_navfn_planner/navfn.hpp'
    result = dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  header_sha256=hashlib.sha256(header.read_bytes()).hexdigest())
    with tempfile.TemporaryDirectory(prefix='go2-navfn-experiment-') as temp:
        directory = Path(temp);(directory/'rclcpp').mkdir()
        (directory/'rclcpp/rclcpp.hpp').write_text('#pragma once\n#define RCLCPP_DEBUG(...) ((void)0)\n')
        (directory/'driver.cpp').write_text(DRIVER)
        executable = directory/'probe'
        subprocess.run([compiler,'-O2','-std=c++17','-I'+str(directory),'-I'+str(include),
                        str(source),str(directory/'driver.cpp'),'-o',str(executable)],check=True)
        result['cases'] = [run_case(executable,directory,'bend_zero_origin',3.,[0.,0.]),
                           run_case(executable,directory,'bend_shifted_origin',4.,[17.,-9.])]
    print(json.dumps(result,indent=2))
    for case in result['cases']:
        before,after = case['results']['old_binary'],case['results']['expanded_soft']
        expanded = case['results']['expanded_binary']
        if not (after['body_overlap_samples'] < before['body_overlap_samples'] and
                after['median_distance_from_original_road_center_m'] <
                expanded['median_distance_from_original_road_center_m']):
            raise SystemExit('Road-centering regression in the supplied NavFn source')


if __name__=='__main__':main()
