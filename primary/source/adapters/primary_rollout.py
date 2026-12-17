"""HSSD complete-episode development harness, sensor policy/evaluator isolation."""
import hashlib,json,math,subprocess,time
from pathlib import Path
import habitat_sim
import magnum as mn
import numpy as np
from PIL import Image
from .common_navigation import SensorBelief,CommonController,dead_reckon
from .measurement import contact_rows,CONTACT_CONTRACT

class HabitatWorld:
    def __init__(self,seed,scene='102344280',agents=2,dataset_config=None,team_radius=None,layout_attempts=1):
        self.seed=seed;self.scene=scene
        cfg=habitat_sim.SimulatorConfiguration();cfg.scene_dataset_config_file=str(dataset_config or '/evidence/assets/hssd-hab/hssd-hab.scene_dataset_config.json')
        cfg.scene_id=scene;cfg.enable_physics=True
        configs=[]
        for _ in range(agents):
            ac=habitat_sim.agent.AgentConfiguration();specs=[]
            for name,kind in [('rgb',habitat_sim.SensorType.COLOR),('depth',habitat_sim.SensorType.DEPTH)]:
                s=habitat_sim.CameraSensorSpec();s.uuid=name;s.sensor_type=kind;s.resolution=[240,320];s.hfov=90;s.position=mn.Vector3(0,.75,0);specs.append(s)
            ac.sensor_specifications=specs;configs.append(ac)
        self.sim=habitat_sim.Simulator(habitat_sim.Configuration(cfg,configs))
        ns=habitat_sim.NavMeshSettings();ns.set_defaults();ns.agent_radius=.3;ns.agent_height=1.;ns.include_static_objects=True
        assert self.sim.recompute_navmesh(self.sim.pathfinder,ns)
        self.sim.pathfinder.seed(seed);self.task_sampling_attempts=[]
        for layout in range(layout_attempts):
            self.initial=[];self.goals=[];self.yaws=[]
            try:
                for i in range(agents):
                    for attempt in range(100):
                        p=np.array(self.sim.pathfinder.get_random_navigable_point_near(self.initial[0],team_radius)) if i>0 and team_radius is not None else np.array(self.sim.pathfinder.get_random_navigable_point())
                        if not np.isfinite(p).all():continue
                        if i>0 and team_radius is not None and abs(p[1]-self.initial[0][1])>.1:continue
                        if all(np.linalg.norm(p-q)>.8 for q in self.initial):break
                    else:raise RuntimeError('No separated start for fixed episode seed')
                    for attempt in range(500):
                        g=np.array(self.sim.pathfinder.get_random_navigable_point_near(p,2.5))
                        if not np.isfinite(g).all() or abs(g[1]-p[1])>.1:continue
                        path=habitat_sim.ShortestPath();path.requested_start=p;path.requested_end=g
                        if self.sim.pathfinder.find_path(path) and 1.2<=path.geodesic_distance<=2.5:break
                    else:raise RuntimeError('No task goal under prespecified distance rule')
                    self.initial.append(p);self.goals.append(g[[0,2]]);self.yaws.append(math.atan2(-(g[0]-p[0]),-(g[2]-p[2])))
                self.task_sampling_attempts.append({'attempt':layout,'eligible':True});break
            except RuntimeError as exc:
                self.task_sampling_attempts.append({'attempt':layout,'eligible':False,'reason':str(exc)})
        else:
            self.sim.close();raise RuntimeError('No eligible geometry after fixed layout attempts: '+str(self.task_sampling_attempts))
        tm=self.sim.get_object_template_manager();rm=self.sim.get_rigid_object_manager();base=tm.get_template_handles('cubeSolid')[0]
        self.robots=[]
        for i,p in enumerate(self.initial):
            t=tm.get_template_by_handle(base);t.scale=mn.Vector3(.2,.25,.2);t.mass=10;t.friction_coefficient=.5
            tid=tm.register_template(t,'mobile'+str(i));r=rm.add_object_by_template_id(tid)
            r.translation=mn.Vector3(*(p+[0,.27,0]));r.rotation=mn.Quaternion.rotation(mn.Rad(self.yaws[i]),mn.Vector3.y_axis())
            r.motion_type=habitat_sim.physics.MotionType.DYNAMIC;self.robots.append(r)
        for _ in range(60):self.sim.step_physics(1/60)
        self.start_t=self.sim.get_world_time()
    def observe(self,i):
        r=self.robots[i];s=habitat_sim.AgentState();s.position=r.translation
        q=r.rotation;s.rotation=np.quaternion(q.scalar,*q.vector);self.sim.initialize_agent(i,s)
        return self.sim.get_sensor_observations(i)
    def step(self,commands):
        for r,(v,w) in zip(self.robots,commands):
            f=r.rotation.transform_vector(mn.Vector3(0,0,-v));r.linear_velocity=mn.Vector3(f.x,r.linear_velocity.y,f.z);r.angular_velocity=mn.Vector3(0,w,0)
        before=self.sim.get_world_time();self.sim.step_physics(1/60)
        return self.sim.get_world_time()-before
    def clock(self):return self.sim.get_world_time()-self.start_t
    def close(self):self.sim.close()

def ground_boxes(belief,response,depth,pose):
    """Project returned boxes with depth from their exact source frame/pose."""
    updates=[];h,w=depth.shape;x,z,yaw=pose
    for item in response.get('valid_boxes',[]):
        x0,y0,x1,y1=item['bbox_xyxy'];u=int((x0+x1)/2);v=int((y0+y1)/2)
        patch=depth[max(0,v-2):min(h,v+3),max(0,u-2):min(w,u+3)]
        good=patch[np.isfinite(patch)&(patch>.35)&(patch<8)]
        if not len(good):continue
        d=float(np.median(good));cx=(u-(w-1)/2)/(w/2)*d
        point=[x+math.cos(yaw)*cx-math.sin(yaw)*d,z-math.sin(yaw)*cx-math.cos(yaw)*d]
        c=belief.cell(point)
        if belief.valid(c):
            # Uncalibrated visual support only adds occupied evidence; no self-reported confidence.
            old=float(belief.log_odds[c]);belief.log_odds[c]=min(4,old+.8)
            updates.append({'label':item['label'],'estimated_point_xz':point,'cell':list(map(int,c)),'before':old,'after':float(belief.log_odds[c]),'calibrated':False})
    return updates

def episode(out,seed,queue,worker,scene='102344280',deadline=20.,live=True):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);begin=time.perf_counter();world=HabitatWorld(seed,scene)
    poses=[np.array([p[0],p[2],yaw]) for p,yaw in zip(world.initial,world.yaws)]
    beliefs=[SensorBelief(p[:2]) for p in poses];controllers=[CommonController() for _ in poses]
    commands=[(0.,0.)]*len(poses);captured={};delivered=set();requests=0;bytes_sent=0;fallbacks=0;updates_count=0
    seen_contact=False;acq_contact=False;goal_reached=[False]*len(poses);distance=0.;wait=0.;pose_errors=[];categories=set();latencies=[]
    prev=[np.array(r.translation) for r in world.robots];runtime_start=time.perf_counter();step=0
    config={'scene':scene,'seed':seed,'deadline':deadline,'goal_tolerance':.25,'sensor_hz':5,'control_hz':5,'physics_requested_hz':60,'max_team_queries_per_10s':2,'controller':'common_navigation.py','pose':'command_dead_reckoning','profile_only':True}
    cfg_hash=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest();(out/'config.json').write_text(json.dumps(config,indent=2))
    (out/'evaluator_task.json').write_text(json.dumps({'initial':[p.tolist() for p in world.initial],'goals':[g.tolist() for g in world.goals],'yaws':world.yaws,'robot_ids':[r.object_id for r in world.robots]}))
    with (out/'policy.jsonl').open('w') as policy,(out/'evaluator.jsonl').open('w') as evaluator:
        while world.clock()<deadline:
            now=world.clock()
            if step%12==0:
                for i in range(len(poses)):
                    obs=world.observe(i);rgb=np.ascontiguousarray(obs['rgb'][:,:,:3]);depth=obs['depth']
                    frame=out/f'r{i}_{step:05}.png';Image.fromarray(rgb).save(frame);np.save(out/f'r{i}_{step:05}_depth.npy',depth)
                    digest=hashlib.sha256(frame.read_bytes()).hexdigest();beliefs[i].update(depth,poses[i],i,digest,now)
                    if live and ((requests<2 and now<1) or (requests<4 and 10<=now<11)):
                        name=f'{out.name}_r{i}_q{requests}';request={'image':str(frame),'image_sha256':digest,'capture_time_s':now}
                        temp=queue/(name+'.tmp');temp.write_text(json.dumps(request));temp.replace(queue/(name+'.request.json'))
                        captured[name]=(i,depth.copy(),poses[i].copy(),now);bytes_sent+=frame.stat().st_size;requests+=1
                    path=beliefs[i].path(poses[i][:2],world.goals[i])
                    estimated_done=np.linalg.norm(poses[i][:2]-world.goals[i])<=.2
                    commands[i]=(0.,0.) if estimated_done else controllers[i].command(poses[i],path,.2)
                    policy.write(json.dumps({'t':now,'robot':i,'image':frame.name,'sha256':digest,'estimated_pose':poses[i].tolist(),'goal':world.goals[i].tolist(),'path':[p.tolist() for p in path],'command':commands[i],'source':'sensor_only'})+'\n')
            for name,(i,depth,pose,capture) in captured.items():
                if name in delivered:continue
                response=queue/(name+'.response.json')
                if response.exists():
                    data=json.loads(response.read_text());age=now-capture
                    valid=not data['validation_error'] and age<=5.
                    changes=ground_boxes(beliefs[i],data,depth,pose) if valid else []
                    updates_count+=len(changes);fallbacks+=not valid;bytes_sent+=response.stat().st_size;latencies.append(age);delivered.add(name)
                    policy.write(json.dumps({'t':now,'event':'verification','source_capture':capture,'lineage':data['image_sha256'],'response':data,'accepted':valid,'belief_updates':changes,'fallback':'common_depth_controller' if not valid else None})+'\n')
                elif now-capture>5.:
                    delivered.add(name);fallbacks+=1;policy.write(json.dumps({'t':now,'event':'timeout','request':name,'fallback':'common_depth_controller'})+'\n')
            dt=world.step(commands)
            for i in range(len(poses)):poses[i]=dead_reckon(poses[i],commands[i],dt)
            contacts=contact_rows(world.sim,world.robots,{0},acquisition=bool(len(delivered)<len(captured)))
            seen_contact|=any(c['prohibited'] for c in contacts);acq_contact|=any(c['acquisition_contact'] for c in contacts)
            categories.update(c['category'] for c in contacts if c['prohibited'])
            actual=[np.array(r.translation) for r in world.robots]
            for i,p in enumerate(actual):
                distance+=float(np.linalg.norm(p-prev[i]));goal_reached[i]|=np.linalg.norm(p[[0,2]]-world.goals[i])<=.25
                pose_errors.append(float(np.linalg.norm(poses[i][:2]-p[[0,2]])))
            prev=actual;wait+=dt*sum(abs(v)<.01 for v,_ in commands)/len(commands)
            evaluator.write(json.dumps({'t':world.clock(),'true_positions':[p.tolist() for p in actual],'contacts':contacts,'goal_reached':list(map(bool,goal_reached))})+'\n')
            if step%60==0:policy.flush();evaluator.flush()
            step+=1
            # Actual simulation runs while inference executes. No paused-world API call.
            if live:
                remaining=world.clock()-(time.perf_counter()-runtime_start)
                if remaining>0:time.sleep(remaining)
            if all(goal_reached):break
    row={'episode_id':out.name,'scene_id':scene,'simulator':'Habitat-Sim','panel':'natural','split':'dev',
        'method':'E00_PROFILE_SENSOR_QWEN_PROTOTYPE','env_seed':seed,'policy_seed':0,'contact':bool(seen_contact),
        'success':bool(all(goal_reached)),'collision_free_success':bool(all(goal_reached) and not seen_contact),
        'duration_s':world.clock(),'distance_m':distance,'wait_s':wait,'queries':requests,'bytes_sent':bytes_sent,
        'acquisition_contact':bool(acq_contact),'status':'complete','config_hash':cfg_hash,'trace_path':str(out/'policy.jsonl'),
        'wall_s':time.perf_counter()-begin,'pose_error_p95_m':float(np.quantile(pose_errors,.95)),
        'pose_error_max_m':max(pose_errors),'fallbacks':fallbacks,'grounded_belief_updates':updates_count,
        'response_age_s':latencies,'contact_categories':sorted(categories),'profile_only':True}
    (out/'episode.json').write_text(json.dumps(row,indent=2));world.close();return row

def profile(output_dir,n=20):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=False);queue=out/'queue';queue.mkdir()
    ledger={'stage':'E00_PROFILE','execution_status':'RUNNING','scientific_conclusion':'INCONCLUSIVE','expected_episodes':n,'completed_episodes':0,'failures':0,'retries':0,'resource':{'gpu':'H100:1'},'next_action':'execute fixed seed 100','start_wall':time.time()}
    (out/'panel.json').write_text(json.dumps({'seeds':list(range(100,100+n)),'scene':'102344280','selection':'prespecified before profile outputs; dev only','deadline_s':20.},indent=2))
    log=(out/'worker.log').open('w');worker=subprocess.Popen(['/opt/conda/bin/python','/evidence/qwen_worker.py',str(queue)],stdout=log,stderr=subprocess.STDOUT)
    start=time.monotonic()
    while not (queue/'ready.json').exists():
        if worker.poll() is not None or time.monotonic()-start>120:raise RuntimeError('Frozen Qwen worker startup failure')
        time.sleep(.1)
    rows=[]
    try:
        with (out/'episodes.jsonl').open('w') as f:
            for seed in range(100,100+n):
                row=episode(out/f'profile_{seed}',seed,queue,worker);rows.append(row);f.write(json.dumps(row)+'\n');f.flush()
                ledger.update(completed_episodes=len(rows),elapsed_wall_s=time.monotonic()-start,next_action='execute fixed seed '+str(seed+1))
                (out/'ledger.json').write_text(json.dumps(ledger,indent=2));print(json.dumps(row),flush=True)
        ledger.update(execution_status='COMPLETE',next_action='review profile and establish resource ceiling')
    except Exception as e:
        ledger.update(execution_status='FAILED',failures=ledger['failures']+1,error=type(e).__name__+': '+str(e));raise
    finally:
        (queue/'stop').touch()
        try:worker.wait(timeout=60)
        except subprocess.TimeoutExpired:worker.terminate();worker.wait()
        log.close();ledger['elapsed_wall_s']=time.monotonic()-start;(out/'ledger.json').write_text(json.dumps(ledger,indent=2))
    summary={'episodes':len(rows),'wall_median_s':float(np.median([r['wall_s'] for r in rows])),'wall_p95_s':float(np.quantile([r['wall_s'] for r in rows],.95)),
        'contacts':sum(r['contact'] for r in rows),'successes':sum(r['success'] for r in rows),'fallbacks':sum(r['fallbacks'] for r in rows),
        'belief_updates':sum(r['grounded_belief_updates'] for r in rows),'pose_error_max_m':max(r['pose_error_max_m'] for r in rows),
        'scope':'one-scene development resource profile, not efficacy or generalization evidence'}
    (out/'profile_summary.json').write_text(json.dumps(summary,indent=2));return summary
if __name__=='__main__':
    import sys
    print(json.dumps(profile(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 20)))
