"""Real Habitat instrumentation adapter; full E00-E07 runner not implemented.

This prototype supports simultaneous physical bodies, RGB-D observations,
sensor-only planning and separate evaluator traces. It is not SafeBelief P,
nor a validated B0 comparison. Do not configure it as a completed stage adapter.
"""
import hashlib
import json
import math
import time
import subprocess
from pathlib import Path
import habitat_sim
import magnum as mn
import numpy as np
from .common_navigation import SensorBelief, CommonController, dead_reckon

def run_navigation_instrumentation(output_dir, seed=17, live_qwen=False):
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=False)
    worker=None; queue=out/'grounding_queue'
    if live_qwen:
        queue.mkdir()
        worker_log=(out/'qwen_worker.log').open('w')
        worker=subprocess.Popen(['/opt/conda/bin/python','/evidence/qwen_worker.py',str(queue)],stdout=worker_log,stderr=subprocess.STDOUT)
        until=time.monotonic()+120
        while not (queue/'ready.json').exists():
            if worker.poll() is not None or time.monotonic()>until:raise RuntimeError('Qwen worker did not become ready')
            time.sleep(.1)
    config=habitat_sim.SimulatorConfiguration()
    config.scene_dataset_config_file='/evidence/assets/hssd-hab/hssd-hab.scene_dataset_config.json'
    config.scene_id='102344280'; config.enable_physics=True
    agent_cfg=[]
    for i in range(2):
        a=habitat_sim.agent.AgentConfiguration(); sensors=[]
        for name,kind in [('rgb',habitat_sim.SensorType.COLOR),('depth',habitat_sim.SensorType.DEPTH)]:
            s=habitat_sim.CameraSensorSpec(); s.uuid=name; s.sensor_type=kind
            s.resolution=[240,320]; s.hfov=90; s.position=mn.Vector3(0,.75,0); sensors.append(s)
        a.sensor_specifications=sensors; agent_cfg.append(a)
    sim=habitat_sim.Simulator(habitat_sim.Configuration(config,agent_cfg))
    settings=habitat_sim.NavMeshSettings(); settings.set_defaults()
    settings.agent_radius=.3; settings.agent_height=1.; settings.include_static_objects=True
    assert sim.recompute_navmesh(sim.pathfinder,settings)
    sim.pathfinder.seed(seed)
    # Evaluator-only navmesh use for initial placement. Never used by planner.
    initial=[np.array(sim.pathfinder.get_random_navigable_point()) for _ in range(2)]
    tm=sim.get_object_template_manager(); rm=sim.get_rigid_object_manager()
    base=tm.get_template_handles('cubeSolid')[0]; robots=[]
    for i,pos in enumerate(initial):
        t=tm.get_template_by_handle(base); t.scale=mn.Vector3(.2,.25,.2)
        t.mass=10.; t.friction_coefficient=.5
        tid=tm.register_template(t,'robot'+str(i)); obj=rm.add_object_by_template_id(tid)
        obj.translation=mn.Vector3(*(pos+[0,.27,0])); obj.motion_type=habitat_sim.physics.MotionType.DYNAMIC
        robots.append(obj)
    # Initial anchor is calibrated once; subsequent pose is command odometry.
    poses=[np.array([p[0],p[2],0.]) for p in initial]
    goals=[p[:2]+[0,-1.5] for p in poses]
    beliefs=[SensorBelief(p[:2]) for p in poses]
    controllers=[CommonController(),CommonController()]
    commands=[(0.,0.),(0.,0.)]; raw_contacts=0; start=time.perf_counter(); delivered=set(); deliveries=[]
    with (out/'policy_trace.jsonl').open('w') as policy, (out/'evaluator_trace.jsonl').open('w') as evaluator:
        for step in range(600):
            if step%6==0:
                for i,robot in enumerate(robots):
                    state=habitat_sim.AgentState(); state.position=robot.translation
                    # Actual rigid-body camera attachment is confined to acquisition.
                    q=robot.rotation
                    state.rotation=np.quaternion(q.scalar,*q.vector)
                    sim.initialize_agent(i,state)
                    obs=sim.get_sensor_observations(i)
                    rgb=np.ascontiguousarray(obs['rgb'][:,:,:3]); depth=obs['depth']
                    frame=out/f'robot{i}_frame{step:04}.ppm'
                    frame.write_bytes(b'P6\n320 240\n255\n'+rgb.tobytes())
                    np.save(out/f'robot{i}_depth{step:04}.npy',depth)
                    digest=hashlib.sha256(frame.read_bytes()).hexdigest()
                    if live_qwen and step==0:
                        request={'image':str(frame),'image_sha256':digest,'capture_time_s':sim.get_world_time()}
                        temp=queue/f'robot{i}.request.tmp'; temp.write_text(json.dumps(request))
                        temp.replace(queue/f'robot{i}.request.json')
                    beliefs[i].update(depth,poses[i],i,digest,sim.get_world_time())
                    path=beliefs[i].path(poses[i][:2],goals[i])
                    commands[i]=controllers[i].command(poses[i],path,.1)
                    policy.write(json.dumps({'step':step,'robot':i,'estimated_pose':poses[i].tolist(),
                        'frame':frame.name,'frame_sha256':digest,'command':commands[i],
                        'path':[p.tolist() for p in path],'goal':goals[i].tolist(),
                        'pose_source':'command_dead_reckoning','model_used':live_qwen,
                        'model_role':'asynchronous_semantic_grounding_only_not_calibrated_risk' if live_qwen else None})+'\n')
            if live_qwen:
                for response in queue.glob('*.response.json'):
                    if response.name not in delivered:
                        data=json.loads(response.read_text());data['delivery_world_time_s']=sim.get_world_time()
                        data['world_advanced_since_capture_s']=sim.get_world_time()-data['capture_time_s']
                        data['payload_bytes']=response.stat().st_size
                        deliveries.append(data);delivered.add(response.name)
                        policy.write(json.dumps({'event':'model_response','data':data})+'\n')
            for i,robot in enumerate(robots):
                v,w=commands[i]
                forward=robot.rotation.transform_vector(mn.Vector3(0,0,-v))
                robot.linear_velocity=mn.Vector3(forward.x,robot.linear_velocity.y,forward.z)
                robot.angular_velocity=mn.Vector3(0,w,0)
                poses[i]=dead_reckon(poses[i],commands[i],1/60)
            sim.step_physics(1/60)
            contacts=[{'a':c.object_id_a,'b':c.object_id_b,'normal_force':c.normal_force,
                       'distance':c.contact_distance,'active':c.is_active} for c in sim.get_physics_contact_points()]
            raw_contacts+=len(contacts)
            evaluator.write(json.dumps({'step':step,'world_time_s':sim.get_world_time(),
                'true_positions':[list(r.translation) for r in robots], 'contacts':contacts})+'\n')
            if step%60==0: policy.flush(); evaluator.flush()
            if live_qwen:
                remaining=(step+1)/60-(time.perf_counter()-start)
                if remaining>0:time.sleep(remaining)
    if worker:
        (queue/'stop').touch()
        try: worker.wait(timeout=60)
        except subprocess.TimeoutExpired:worker.terminate();worker.wait(timeout=10)
        worker_log.close()
    report={'evidence_class':'actual_HSSD_two_body_navigation_instrumentation',
            'env_seed':seed,'scene_id':'102344280','source_split':'train','study_use':'dev',
            'duration_sim_s':sim.get_world_time(),'wall_s':time.perf_counter()-start,
            'raw_contact_records_including_support':raw_contacts,'robot_ids':[r.object_id for r in robots],
            'final_true_positions':[list(r.translation) for r in robots],
            'final_estimated_poses':[p.tolist() for p in poses], 'E00_complete':False,
            'live_qwen':live_qwen,'model_deliveries':deliveries,
            'limitations':['Qwen is semantic grounding only; controller uses depth geometry; no learned query selector',
                'No success/contact endpoint reported: support-contact classifier not validated',
                'Cuboid mobile bodies and command odometry are development abstractions',
                'One 10-second probe is not the required 20-complete-episode profile',
                'No baseline or treatment efficacy comparison']}
    (out/'report.json').write_text(json.dumps(report,indent=2)); sim.close()
    return report

if __name__=='__main__':
    import sys
    live='--live-qwen' in sys.argv
    print(json.dumps(run_navigation_instrumentation('/evidence/e00_initial/navigation_qwen_probe_v3' if live else '/evidence/e00_initial/navigation_probe',live_qwen=live)),flush=True)
