"""Actual Habitat controlled development branches with live frozen Qwen.

This initial phase does not complete E01's natural-panel or B6/B7 headroom work.
All simulator truth is written by the evaluator and is never an intervention input.
"""
import hashlib,json,math,subprocess,time
from pathlib import Path
import cv2
import habitat_sim
import numpy as np
from PIL import Image
from .primary_rollout import HabitatWorld,ground_boxes
from .common_navigation import CommonController,dead_reckon,SensorBelief
from .shared_belief import SharedBelief
from .rgbd_odometry import RGBDOdometry
from .measurement import contact_rows

CONDITIONS=['action_relevant','irrelevant_region','clean_agreement','confidently_wrong_agreement','restricted_view','natural_relevant']
CONDITION_SEEDS={name:100+i for i,name in enumerate(CONDITIONS[:5])};CONDITION_SEEDS['natural_relevant']=119
BRANCHES=['fresh','wait','consistent','conflicting','corrected','failed']
PROTOCOL={'phase':'E01_initial_controlled','revision':3,'condition_seeds':CONDITION_SEEDS,
    'conditions':CONDITIONS,'branches':BRANCHES,'candidate_actions':['toward','away'],
    'scene':'102344280','split':'development','deadline_s':20.,'goal_tolerance_m':.25,
    'query_capture_s':1.,'query_timeout_after_capture_s':5.,'sensor_control_hz':5,
    'physics_requested_hz':60,'common_fallback':'retain_prequery_belief_and_continue_common_controller',
    'fusion':'correlated competing versions averaged once; uncalibrated development diagnostic',
    'restricted_view':'query camera fixed to current heading; no alternate viewpoint search',
    'selection':'fixed seeds; sensor-supported occupied region; crossing goal 0.8m beyond it, away goal opposite; irrelevant condition retains original task goal',
    'scope':'controlled RGB-D evidence corruption; no natural-disagreement or efficacy claim',
    'budget_authorization':'user-set workspace credit limit; stop on provider resource errors'}

def save_frame(out,obs,robot,step):
    frame=out/f'r{robot}_{step:05d}.png';Image.fromarray(np.ascontiguousarray(obs['rgb'][:,:,:3])).save(frame)
    np.save(frame.with_name(frame.stem+'_depth.npy'),obs['depth'])
    return frame,hashlib.sha256(frame.read_bytes()).hexdigest()

def branch(out,seed,condition,action,treatment,queue,matched_duration=None,deadline=20.,world_factory=None,legal_goals=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);cv2.setRNGSeed(seed)
    begin=time.perf_counter();world=world_factory(seed,condition) if world_factory else HabitatWorld(seed)
    poses=[np.array([p[0],p[2],a]) for p,a in zip(world.initial,world.yaws)]
    odom=[RGBDOdometry() for _ in poses];belief=[SharedBelief(p[:2]) for p in poses]
    controllers=[CommonController() for _ in poses];goals=[g.copy() for g in world.goals]
    initial_truth=[list(r.translation) for r in world.robots]
    # Initial calibrated anchor is shared by all treatments; subsequent localization sees RGB-D only.
    initial_hashes=[];initial_observations=[]
    for i in range(len(poses)):
        obs=world.observe(i);initial_observations.append(obs);frame,digest=save_frame(out,obs,i,0);initial_hashes.append(digest)
        poses[i],_=odom[i].update(obs['rgb'],obs['depth'],poses[i])
        belief[i].observe(obs['depth'],poses[i],i,digest,0.,0.)
    # Deliver the teammate's actual RGB-D record in the common calibrated world frame.
    # Duplicate deliveries of the same source frame do not strengthen evidence.
    obs1=world.observe(1)
    belief[0].observe(obs1['depth'],poses[1],1,initial_hashes[1],0.,0.)
    if world_factory and world.prepare_occlusion():
        for b in belief:
            for record in b.records:record['capture_time_s']=-1.
        initial_truth=[list(r.translation) for r in world.robots]
    if world_factory:(out/'evaluator_blueprint.json').write_text(json.dumps(world.blueprint,indent=2))
    reference=belief[0].map.log_odds.copy()
    selector=belief[0].select_route_region if world_factory else belief[0].select_region
    center=selector(poses[0],goals[0],condition=='irrelevant_region')
    intervention=belief[0].intervene(reference,center,condition,treatment)
    if condition=='natural_relevant':
        source_maps=[]
        for i,obs in enumerate(initial_observations):
            source_map=SensorBelief(poses[0][:2]);source_map.update(obs['depth'],poses[i],i,initial_hashes[i],0.)
            source_maps.append(source_map.log_odds.copy())
        a,b=source_maps;mask=((a>.5)&(b<-.15))|((b>.5)&(a<-.15))
        cells=np.argwhere(mask);points=belief[0].map.origin+(cells+.5)*belief[0].map.resolution
        ego=SensorBelief(poses[0][:2]);ego.log_odds=a.copy();ego_path=ego.path(poses[0][:2],goals[0])
        distance=np.min(np.linalg.norm(points[:,None,:]-np.asarray(ego_path)[None,:,:],axis=2),axis=1) if len(points) and ego_path else np.array([])
        relevant=np.flatnonzero(distance<=.35)
        center=points[relevant[np.argmin(distance[relevant])]] if len(relevant) else None
        belief[0].map.log_odds=(a+b)/2
        if center is not None:
            region=mask.copy();grid=belief[0].map.origin+(np.stack(np.indices(mask.shape),axis=-1)+.5)*belief[0].map.resolution
            region&=np.linalg.norm(grid-center,axis=-1)<=.4
            positive=np.maximum(a[region],b[region]);first=a[region].copy();second=b[region].copy()
            if treatment in ['consistent','corrected']:first=positive.copy();second=positive.copy()
            belief[0].map.log_odds[region]=(first+second)/2;belief[0].disputed_cells=np.argwhere(region).tolist()
            belief[0].hypotheses=[{'version':'robot_0_observed','values':first.tolist()},{'version':'robot_1_observed','values':second.tolist()}]
            intervention={'applicable':True,'condition':condition,'branch':treatment,'center_xz':center.tolist(),
                'cells':belief[0].disputed_cells,'source_values':[a[region].tolist(),b[region].tolist()],
                'hypotheses':belief[0].hypotheses,'lineage':belief[0].records,
                'natural_conflict':True,'synthetic_intervention':treatment in ['consistent','corrected'],
                'consistent_definition':'occupied-source counterfactual; correctness requires independent geometry annotation',
                'selection':'only path-relevant state in fixed 100-state screen; no contact/task outcomes used'}
        else:
            belief[0].disputed_cells=[];belief[0].hypotheses=[]
            intervention={'applicable':False,'reason':'screened disagreement not reproduced from current sensor frames'}
    toward=goals[0].copy()
    if center is not None and not legal_goals and condition not in ['irrelevant_region','natural_relevant']:
        toward=center+.8*(center-poses[0][:2])/max(np.linalg.norm(center-poses[0][:2]),1e-8)
    goals[0]=toward.copy()
    away=poses[0][:2]-(toward-poses[0][:2])/max(np.linalg.norm(toward-poses[0][:2]),1e-8)*1.2
    if legal_goals:away=world.away_goal.copy()
    if action=='away':goals[0]=away
    if world_factory and center is not None:
        from .e01_geometry_audit import annotate
        (out/'evaluator_dispute_annotation.json').write_text(json.dumps(annotate(world,center.tolist()),indent=2))
    candidates={}
    for name,goal in [('toward',toward),('away',away)]:
        path=belief[0].map.path(poses[0][:2],goal)
        straight=[poses[0][:2]+t*(goal-poses[0][:2]) for t in np.linspace(0,1,100)]
        candidates[name]={'goal':goal.tolist(),'path':[p.tolist() for p in path],
                          'proposed_straight_action_risk':belief[0].action_risk(straight),
                          'risk':belief[0].action_risk(path),'command':CommonController().command(poses[0],path,.2)}
    (out/'intervention.json').write_text(json.dumps({'intervention':intervention,'candidate_actions':candidates},indent=2))
    reachable=[]
    for i,g in enumerate(goals):
        point=np.array([g[0],world.initial[i][1],g[1]]);snap=np.array(world.sim.pathfinder.snap_point(point))
        shortest=habitat_sim.ShortestPath();shortest.requested_start=world.initial[i];shortest.requested_end=snap
        reachable.append(bool(np.isfinite(snap).all() and np.linalg.norm(snap[[0,2]]-g)<=.25 and world.sim.pathfinder.find_path(shortest)))
    if legal_goals and not all(reachable):
        (out/'ineligible_geometry.json').write_text(json.dumps({'reachable':reachable,'goals':[g.tolist() for g in goals]}))
        world.close();raise RuntimeError('Prospective reachable-goal precondition failed; no rollout executed')
    (out/'evaluator_task.json').write_text(json.dumps({'initial':initial_truth,'goals':[g.tolist() for g in goals],'navmesh_goal_reachable':reachable,
        'yaws':world.yaws,'initial_images_sha256':initial_hashes,'source_scene':world.scene},indent=2))
    commands=[(0.,0.) for _ in poses];step=0;query=None;delivered=False;response_record=None
    waiting=treatment in ['fresh','wait','failed'];release=matched_duration if treatment in ['wait','failed'] else None
    if treatment in ['wait','failed'] and release is None:raise ValueError('matched branch requires observed fresh duration')
    contact=False;acq_contact=False;goals_reached=[False]*len(poses);pose_errors=[];query_updates=[];odom_valid=0;odom_total=0
    control_actions=[];runtime=time.perf_counter();duration_wait=0.;progress=[]
    with (out/'policy.jsonl').open('w') as policy,(out/'evaluator.jsonl').open('w') as evaluator:
        policy.write(json.dumps({'event':'decision_state','t':0.,'intervention':intervention,'candidate_actions':candidates,'selected_action':action})+'\n')
        while world.clock()<deadline:
            now=world.clock()
            if waiting and release is not None and now>=release and step%12==0:
                waiting=False;duration_wait=now
                policy.write(json.dumps({'event':'matched_release','t':now,'branch':treatment,
                    'response_status':'explicit_inconclusive' if treatment=='failed' else 'no_fresh_evidence'})+'\n')
            if step%12==0:
                for i in range(len(poses)):
                    obs=world.observe(i);frame,digest=save_frame(out,obs,i,step+1)
                    poses[i],odinfo=odom[i].update(obs['rgb'],obs['depth'],poses[i]);odom_total+=1;odom_valid+=odinfo['valid']
                    # Hold robot-0's decision belief fixed for the short branch horizon;
                    # otherwise repeated depth immediately erases the intended intervention.
                    # RGB-D remains available to odometry, equally in all treatments.
                    if i>0:belief[i].observe(obs['depth'],poses[i],i,digest,now,now)
                    if i==0 and treatment=='fresh' and query is None and now>=PROTOCOL['query_capture_s']:
                        name=out.name+'_q0';request={'image':str(frame),'image_sha256':digest,'capture_time_s':now}
                        temp=queue/(name+'.tmp');temp.write_text(json.dumps(request));temp.replace(queue/(name+'.request.json'))
                        query={'name':name,'depth':obs['depth'].copy(),'pose':poses[0].copy(),'capture':now,'image':digest}
                        policy.write(json.dumps({'event':'fresh_capture','t':now,'request':request,'estimated_pose':poses[0].tolist()})+'\n')
                    path=belief[i].map.path(poses[i][:2],goals[i]);done=np.linalg.norm(poses[i][:2]-goals[i])<=.2
                    command=(0.,0.) if done or (i==0 and waiting) else controllers[i].command(poses[i],path,.2)
                    commands[i]=command
                    if i==0:control_actions.append({'t':now,'command':command,'belief_hash':belief[i].digest()})
                    policy.write(json.dumps({'event':'control','t':now,'robot':i,'image':frame.name,'image_sha256':digest,
                        'estimated_pose':poses[i].tolist(),'odometry':odinfo,'path':[p.tolist() for p in path],
                        'command':command,'belief_hash':belief[i].digest(),'goal':goals[i].tolist()})+'\n')
            if query is not None and not delivered:
                response=queue/(query['name']+'.response.json');age=now-query['capture']
                if response.exists() or age>=PROTOCOL['query_timeout_after_capture_s']:
                    data=json.loads(response.read_text()) if response.exists() else None
                    valid=data is not None and not data['validation_error'] and age<=PROTOCOL['query_timeout_after_capture_s']
                    before=belief[0].digest()
                    if valid:
                        belief[0].observe(query['depth'],query['pose'],0,query['image'],query['capture'],now)
                        query_updates=ground_boxes(belief[0].map,data,query['depth'],query['pose'])
                    delivered=True
                    # Release on the following common control tick in every matched branch.
                    release=now+1e-6
                    response_record={'event':'verification','t':now,'capture':query['capture'],'age':age,
                        'valid':valid,'response':data,'before_hash':before,'after_hash':belief[0].digest(),
                        'grounded_box_updates':query_updates,'fallback':None if valid else PROTOCOL['common_fallback']}
                    policy.write(json.dumps(response_record)+'\n')
            dt=world.step(commands)
            for i in range(len(poses)):poses[i]=dead_reckon(poses[i],commands[i],dt)
            contacts=contact_rows(world.sim,world.robots,{0},acquisition=waiting,probe_support=True)
            contact|=any(c['prohibited'] for c in contacts);acq_contact|=any(c['acquisition_contact'] for c in contacts)
            positions=[np.array(r.translation) for r in world.robots]
            errors=[float(np.linalg.norm(pose[:2]-p[[0,2]])) for pose,p in zip(poses,positions)];pose_errors.extend(errors)
            for i,p in enumerate(positions):goals_reached[i]|=np.linalg.norm(p[[0,2]]-goals[i])<=.25
            evaluator.write(json.dumps({'t':world.clock(),'true_positions':[p.tolist() for p in positions],
                'contacts':contacts,'pose_errors_m':errors,'goal_reached':list(map(bool,goals_reached))})+'\n')
            if step%60==0:policy.flush();evaluator.flush()
            step+=1
            remaining=world.clock()-(time.perf_counter()-runtime)
            if remaining>0:time.sleep(remaining)
    row={'episode_id':out.name,'seed':seed,'scene_id':world.scene,'condition':condition,'action':action,'branch':treatment,
        'split':'dev','panel':'natural_selected' if condition=='natural_relevant' else 'controlled','method':'E01_UNCALIBRATED_CAUSAL_DIAGNOSTIC','status':'complete',
        'contact':bool(contact),'acquisition_contact':bool(acq_contact),'success':bool(all(goals_reached)),
        'goals_reached':list(map(bool,goals_reached)),'navmesh_goal_reachable':reachable,'duration_s':world.clock(),'query_or_matched_wait_s':duration_wait,
        'fresh_response_valid':response_record['valid'] if response_record else None,'grounded_box_updates':len(query_updates),
        'pose_error_max_m':max(pose_errors),'pose_error_p95_m':float(np.quantile(pose_errors,.95)),
        'odom_valid_fraction':odom_valid/max(odom_total,1),'applicable':intervention['applicable'],
        'initial_images_sha256':initial_hashes,'initial_true_positions':initial_truth,
        'candidate_actions':candidates,'executed_actions':control_actions,'wall_s':time.perf_counter()-begin,
        'limitations':['single development scene','frozen decision belief during branch','controlled corruption, not natural errors',
                       'restricted-view boundary not verified until trace review','no trained SafeBelief or B6/B7 comparison']}
    (out/'episode.json').write_text(json.dumps(row,indent=2));world.close();return row

def run(output_dir,conditions=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);queue=out/'queue';queue.mkdir(exist_ok=False)
    selected=CONDITIONS if conditions is None else conditions
    protocol={**PROTOCOL,'executed_conditions':selected}
    import sys
    from scripts.primary_stage import ready,read
    root=Path(__file__).resolve().parents[1]
    manifest=read(root/'experiment_manifest.json');progress=read(root/'protocol/progress.json');lock=read(root/'protocol/source_lock.json')
    errors=ready('E01',manifest,progress,lock)
    if errors:raise RuntimeError('E01 prerequisite failures: '+str(errors))
    progress['E01'].update(execution_status='RUNNING',phase='initial_controlled',run_dir=str(out),readiness_review='PENDING')
    (root/'protocol/progress.json').write_text(json.dumps(progress,indent=2))
    (out/'source_lock.json').write_text(json.dumps(lock,indent=2))
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2));rows=[];start=time.perf_counter()
    ledger={'stage':'E01','phase':'initial_controlled','execution_status':'RUNNING','expected_branches':12*len(selected),
            'completed_branches':0,'failures':[],'next_action':'load frozen Qwen'}
    log=(out/'worker.log').open('w');worker=subprocess.Popen(['/opt/conda/bin/python',str(root/'adapters/qwen_worker.py'),str(queue)],stdout=log,stderr=subprocess.STDOUT)
    while not (queue/'ready.json').exists():
        if worker.poll() is not None or time.perf_counter()-start>120:raise RuntimeError('Qwen worker failed to initialize')
        time.sleep(.1)
    try:
        with (out/'episodes.jsonl').open('w') as f:
            for condition in selected:
                seed=CONDITION_SEEDS[condition]
                for action in ['toward','away']:
                    matched=None
                    for treatment in BRANCHES:
                        name=f'{seed}_{condition}_{action}_{treatment}'
                        row=branch(out/name,seed,condition,action,treatment,queue,matched)
                        if treatment=='fresh':matched=row['query_or_matched_wait_s']
                        rows.append(row);f.write(json.dumps(row)+'\n');f.flush()
                        ledger.update(completed_branches=len(rows),elapsed_wall_s=time.perf_counter()-start,next_action='continue fixed paired panel')
                        (out/'ledger.json').write_text(json.dumps(ledger,indent=2));print(json.dumps({k:v for k,v in row.items() if k not in ['executed_actions','candidate_actions']}),flush=True)
        ledger.update(execution_status='COMPLETE',next_action='audit matched branches; extend natural panel and B6/B7 headroom')
    except Exception as exc:
        ledger['execution_status']='FAILED';ledger['failures'].append({'type':type(exc).__name__,'message':str(exc)});raise
    finally:
        (out/'ledger.json').write_text(json.dumps(ledger,indent=2));(queue/'stop').touch()
        try:worker.wait(timeout=30)
        except subprocess.TimeoutExpired:worker.terminate();worker.wait()
        log.close()
    summary={'phase_execution_status':'COMPLETE','E01_execution_status':'RUNNING','scientific_conclusion':'INCONCLUSIVE',
        'branches':len(rows),'contacts':sum(r['contact'] for r in rows),'team_successes':sum(r['success'] for r in rows),
        'valid_fresh_responses':sum(r['fresh_response_valid'] is True for r in rows),'scope':PROTOCOL['scope'],
        'required_remaining':['audit action/contact differences and boundary labels','natural conflict panel','native B6/B7 headroom']}
    (out/'stage_report.json').write_text(json.dumps(summary,indent=2));return summary

if __name__=='__main__':
    import sys
    run(sys.argv[1],sys.argv[2:] or None)
