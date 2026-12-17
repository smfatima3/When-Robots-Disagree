"""Harness-only replay state. Evaluator physics never enters policy features."""
import pickle,shutil
from pathlib import Path
import cv2,magnum as mn
import numpy as np
from .rgbd_icp import RGBDHybrid
from .common_navigation import CommonController

def save(path,world,odoms,controllers,payload):
    data=dict(payload)
    data['physics']=[{'position':list(r.translation),'rotation':[r.rotation.scalar,*r.rotation.vector],
         'linear_velocity':list(r.linear_velocity),'angular_velocity':list(r.angular_velocity)} for r in world.robots]
    data['odometry']=[]
    for odom in odoms:
        previous=odom.previous
        if previous is None:data['odometry'].append(None);continue
        points=[(k.pt[0],k.pt[1],k.size,k.angle,k.response,k.octave,k.class_id) for k in previous[0]]
        data['odometry'].append((points,)+previous[1:])
    data['controller_previous_v']=[c.previous_v for c in controllers]
    path=Path(path)
    with path.with_suffix('.partial').open('wb') as f:pickle.dump(data,f,protocol=5)
    path.with_suffix('.partial').replace(path)

def restore(path,world):
    # Only load artifacts created by this trusted run, never supplied pickle files.
    with Path(path).open('rb') as f:data=pickle.load(f)
    for robot,state in zip(world.robots,data['physics']):
        robot.translation=mn.Vector3(*state['position']);q=state['rotation']
        robot.rotation=mn.Quaternion(mn.Vector3(*q[1:]),q[0])
        robot.linear_velocity=mn.Vector3(*state['linear_velocity']);robot.angular_velocity=mn.Vector3(*state['angular_velocity'])
    world.sim.perform_discrete_collision_detection();world.start_t=world.sim.get_world_time()-data['t']
    odoms=[]
    for previous in data['odometry']:
        odom=RGBDHybrid()
        if previous is not None:odom.previous=([cv2.KeyPoint(*point) for point in previous[0]],)+previous[1:]
        odoms.append(odom)
    controllers=[]
    for value in data['controller_previous_v']:
        controller=CommonController();controller.previous_v=value;controllers.append(controller)
    return data,odoms,controllers
