"""Evaluator-only annotations of disputed map cells and current-view visibility."""
import json,math
from pathlib import Path
import habitat_sim
import magnum as mn
import numpy as np
from .primary_rollout import HabitatWorld

def annotate(world,point):
    r=world.robots[0];hits=[]
    for height in [-.1,0.,.1]:
        for dx,dz in [(1,0),(0,1)]:
            origin=mn.Vector3(point[0]-.25*dx,r.translation.y+height,point[1]-.25*dz)
            ray=habitat_sim.geo.Ray(origin,mn.Vector3(dx,0,dz))
            for hit in world.sim.cast_ray(ray,max_distance=.5,buffer_distance=0.).hits:
                if np.linalg.norm(np.array(hit.point)[[0,2]]-point)<=.18:
                    hits.append({'object_id':hit.object_id,'point':list(hit.point),'normal':list(hit.normal)})
    ids={h['object_id'] for h in hits};robot_ids={b.object_id for b in world.robots}
    if ids-robot_ids:label='non_robot_obstacle_surface_confirmed'
    elif r.object_id in ids:label='self_robot_surface_confirmed'
    elif ids&robot_ids:label='peer_robot_surface_confirmed'
    else:label='unresolved_no_surface_hit_not_proven_free'
    camera=r.translation+r.rotation.transform_vector(mn.Vector3(0,.75,0));target=mn.Vector3(point[0],r.translation.y,point[1])
    local=r.rotation.inverted().transform_vector(target-camera);depth=-local.z
    u=159.5+160*local.x/max(depth,1e-8);v=119.5-160*local.y/max(depth,1e-8)
    in_frame=depth>0 and 0<=u<320 and 0<=v<240
    delta=target-camera;distance=delta.length();occluders=[]
    if distance>1e-8:
        ray=habitat_sim.geo.Ray(camera,delta.normalized())
        occluders=[{'object_id':h.object_id,'point':list(h.point),'distance_m':h.ray_distance}
                   for h in world.sim.cast_ray(ray,max_distance=distance,buffer_distance=0.).hits
                   if h.object_id!=r.object_id and h.ray_distance<distance-.05]
    return {'point_xz':point,'surface_label':label,'surface_hits':hits,'current_view':{
        'pixel_uv_at_body_height':[float(u),float(v)],'in_frame':bool(in_frame),'occluders':occluders,
        'visible_at_body_height':bool(in_frame and not occluders)},
        'limitations':'finite surface probes; negative probe does not prove free volume; body-height projection only'}

def run(folder):
    folder=Path(folder);rows=[json.loads(l) for l in (folder/'episodes.jsonl').read_text().splitlines()]
    annotations=[];seen=set()
    for row in rows:
        key=(row['seed'],row['condition'])
        if key in seen:continue
        seen.add(key);data=json.loads((folder/row['episode_id']/'intervention.json').read_text())['intervention']
        if not data['applicable']:
            annotations.append({'seed':key[0],'condition':key[1],'applicable':False});continue
        world=HabitatWorld(row['seed']);point=data['center_xz']
        annotations.append({'seed':key[0],'condition':key[1],'applicable':True,**annotate(world,point)})
        world.close()
    report={'annotations':annotations,'source':'independent evaluator raycasts; never supplied to planner',
            'purpose':'distinguish obstacles, teammate/self evidence and unverified visibility boundary labels'}
    (folder/'geometry_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    return report
if __name__=='__main__':
    import sys
    for folder in sys.argv[1:]:run(folder)
