"""Frozen E05 faults. All simulator transforms are confined to the harness."""
import copy,hashlib
import numpy as np
from .common_navigation import SensorBelief
from .e02_mapping import aligned

def uniform(seed,event,source):
    value=hashlib.sha256(f'{seed}:{event}:{source}'.encode()).digest()
    return int.from_bytes(value[:8],'big')/2**64

def delivered(messages,receiver,case,now):
    loss=case.get('map_packet_loss',0.)
    result=[m for m in messages if m['original_source']==receiver or uniform(case['env_seed'],int(now*5),m['original_source'])>=loss]
    if case.get('duplicate_lineage'):result=result+[dict(m) for m in result if m['original_source']!=receiver]
    return result

def feature_maps(maps,messages):
    if len(maps)==2 and len({m['original_source'] for m in messages})==2:return maps
    peer=SensorBelief(maps[0].origin+6.4);values=[]
    for source in sorted({m['original_source'] for m in messages}-{0}):values.append(aligned(maps[source],peer))
    if values:
        array=np.stack(values);peer.log_odds=array.sum(0)/np.maximum(1,(np.abs(array)>.001).sum(0))
    return [maps[0],peer]

class CameraCovers:
    """Rendered opaque camera housings: no navigable view within any yaw.

    Noncollidable optical covers represent sensor occlusion, not additional robot
    collision geometry. Both RGB and depth observe the same rendered surfaces.
    """
    def __init__(self,world,enabled):
        self.world=world;self.covers=[]
        if not enabled:return
        import habitat_sim,magnum as mn
        tm=world.sim.get_object_template_manager();rm=world.sim.get_rigid_object_manager();base=tm.get_template_handles('cubeSolid')[0]
        for i in range(len(world.robots)):
            for axis in range(3):
                for sign in [-1,1]:
                    scale=np.full(3,.2);scale[axis]=.008;offset=np.array([0.,.75,0.]);offset[axis]+=.18*sign
                    template=tm.get_template_by_handle(base);template.scale=mn.Vector3(*scale)
                    tid=tm.register_template(template,f'optical_cover_{i}_{axis}_{sign}');obj=rm.add_object_by_template_id(tid)
                    obj.motion_type=habitat_sim.physics.MotionType.KINEMATIC;obj.collidable=False
                    self.covers.append((i,obj,offset))
        self.update()
    def update(self):
        import magnum as mn
        for i,obj,offset in self.covers:
            body=self.world.robots[i];obj.translation=body.translation+body.rotation.transform_vector(mn.Vector3(*offset));obj.rotation=body.rotation

def corrupt_response(data,case):
    used=copy.deepcopy(data)
    if case.get('wrong_response'):
        for box in used['valid_boxes']:
            x0,y0,x1,y1=box['bbox_xyxy'];box['bbox_xyxy']=[320-x1,y0,320-x0,y1]
    return used
