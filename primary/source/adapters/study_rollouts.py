"""Shared physical evaluation engine. Policy inputs and evaluator labels stay separate.

Not approved for held-out use until its development integration evidence and
the prospective protocol are frozen. This runner never closes that gate itself.
"""
import copy,hashlib,json,math,resource,subprocess,sys,time,traceback
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from .primary_rollout import HabitatWorld,ground_boxes
from .common_navigation import SensorBelief,CommonController,dead_reckon
from .e02_mapping import aligned
from .rgbd_icp import RGBDHybrid
from .robust_fusion import TimedBelief,fuse
from .measurement import contact_rows
from .scene_cache import isolated_scene_config
from .training_rollouts import features,write,digest
from .study_metrics import GeometryMetrics,ground_se3
from .study_stress import CameraCovers,delivered,feature_maps,uniform,corrupt_response

LEARNED={'P','B8','A1','A2','A3','A4','A5','A6'}
WORKER=LEARNED|{'B5','B6','B7'}

def episode(output,case,method,policy_seed,qwen_queue,policy_queue,calibration,deadline=30.):
 out=Path(output);out.mkdir(parents=True,exist_ok=False);started=time.perf_counter();seed=case['env_seed'];scene=case['scene_id']
 n=case.get("agents",2)
 cv2.setRNGSeed(seed);world=HabitatWorld(seed,scene,agents=n,dataset_config=isolated_scene_config(scene),team_radius=case.get('team_radius_m',3.),layout_attempts=64)
 covers=CameraCovers(world,case.get('no_reachable_view',False))
 poses=[np.array([p[0],p[2],yaw]) for p,yaw in zip(world.initial,world.yaws)];maps=[TimedBelief(p[:2],i) for i,p in enumerate(poses)]
 odoms=[RGBDHybrid() for _ in poses];controllers=[CommonController() for _ in poses];commands=[(0.,0.)]*n
 goals=[g.copy() for g in world.goals];scan=[0.]*n;step=0;next_control=0.;pending=None;query=None;selection=None;next_decision=4.
 budget=case.get('budget',2);query_starts=[];query_records=[];hold_until=0.;hold_sender=None;hold_sender_until=0.
 method_commands=None;method_command_until=0.;last_native_request=-1e9;lineage=[];initial_hashes=[];map_messages=[]
 references=[];images=[];infos=[];paths=[];beliefs=[];semantic=[np.zeros((128,128),np.float32) for _ in poses]
 contact=False;acq_contact=False;strict_contact=False;success=[False]*n;categories=set();errors=[];distance=0.;wait=0.;bytes_sent=0
 previous=[np.array(r.translation) for r in world.robots];control_times=[];selector_delays=[];max_lag=0.;decision_records=[];policy_failures=[]
 geometry=GeometryMetrics(world);prior_beliefs=[];last_semantic=0.;robot_distances=np.zeros(n);last_motion=0.
 initial_goal_distances=[float(np.linalg.norm(p[[0,2]]-g)) for p,g in zip(previous,goals)]
 shortest=[]
 import habitat_sim
 for p,g in zip(world.initial,goals):
  path=habitat_sim.ShortestPath();path.requested_start=p;path.requested_end=np.array([g[0],p[1],g[1]])
  shortest.append(float(path.geodesic_distance) if world.sim.pathfinder.find_path(path) else None)
 write(out/'evaluator_task.json',{'scene_id':scene,'env_seed':seed,'initial_positions':[p.tolist() for p in previous],
  'nominal_anchors':[p.tolist() for p in world.initial],'goals':[g.tolist() for g in goals],'yaws':world.yaws,'geometry_attempts':world.task_sampling_attempts})
 runtime=time.perf_counter()
 def submit(kind,now,base_features):
  name=out.name+'_'+kind+'_'+str(step);path=policy_queue/(name+'.request.json')
  request={'kind':kind,'episode_id':out.name,'t':now,'features':base_features,'poses':[p.tolist() for p in poses],
   'frames':[str(p) for p in images],'odometry':infos,'reference':references,'paths':[[p.tolist() for p in path] for path in paths],
   'grids':[b.log_odds.tolist() for b in beliefs],'origins':[b.origin.tolist() for b in beliefs],'allow_query':budget>0 and sum(t>now-10 for t in query_starts)<budget}
  write(path,request);return {'path':path.with_name(name+'.response.json'),'t':now,'wall':time.perf_counter(),'kind':kind}
 native_pending=None
 try:
  with (out/'policy.jsonl').open('w') as pf,(out/'evaluator.jsonl').open('w') as ef:
   while world.clock()<deadline:
    now=world.clock();wall=time.perf_counter()-runtime;max_lag=max(max_lag,wall-now)
    if pending is not None and now>=pending['available']:
     commands=pending['commands'];pending=None
    if next_control<=now and pending is None:
     begin=time.perf_counter();observations=[];infos=[];images=[]
     covers.update()
     prior_beliefs=copy.deepcopy(beliefs)
     for i in range(n):semantic[i]*=math.exp(-(now-last_semantic)/calibration.get('age_decay_s',2.))
     last_semantic=now
     for i in range(n):
      cv2.setRNGSeed((seed+step*n+i)%(2**31-1));obs=world.observe(i);poses[i],info=odoms[i].update(obs['rgb'],obs['depth'],poses[i]);infos.append(info)
      if case.get('correlated_pose_bias_m'):poses[i][:2]+=np.asarray(case['correlated_pose_bias_m'])
      image=out/f'r{i}_{step:05d}.png';Image.fromarray(np.ascontiguousarray(obs['rgb'][:,:,:3])).save(image)
      np.savez_compressed(image.with_name(image.stem+'_depth.npz'),depth=obs['depth']);h=digest(image);images.append(image);observations.append(obs)
      if not initial_hashes or len(initial_hashes)<n:initial_hashes.append(h)
      maps[i].update_body_band(obs['depth'],poses[i],info,i,h,now)
      if case.get('confidently_wrong_agreement'):maps[i].log_odds=np.where(maps[i].log_odds>0,-np.maximum(2.,maps[i].log_odds),maps[i].log_odds)
      lineage.append({'original_source':i,'frame_sha256':h,'capture_s':now,'delivery_s':now,'estimated_pose':poses[i].tolist()})
     map_messages=[{'belief':m,'original_source':i,'capture_s':now,'delivery_s':now,'frame_sha256':lineage[-n+i]['frame_sha256']} for i,m in enumerate(maps)]
     message_path=out/f'messages_{step:05d}.npz'
     np.savez_compressed(message_path,**{key:value for i,m in enumerate(maps) for key,value in
       [(f'log_odds_{i}',m.log_odds),(f'times_{i}',m.observation_times),(f'origin_{i}',m.origin),(f'semantic_{i}',semantic[i])]})
     # This exact encoded payload is the declared team map transport.
     if method!='B0':bytes_sent+=message_path.stat().st_size*(2 if case.get('duplicate_lineage') else 1)
     beliefs=[];paths=[];references=[];fusion_records=[]
     for i in range(n):
      messages=delivered(map_messages,i,case,now)
      belief,details=fuse(messages,maps[i],now,calibration,ego_only=method=='B0',remove_lineage=method=='A3',remove_calibration=method=='A6')
      own=SensorBelief(maps[i].origin+6.4);own.log_odds=semantic[i]
      # Semantics from a frame are part of that source, not an independent vote.
      evidence=aligned(own,belief)
      belief.log_odds=np.where(evidence>0,np.maximum(belief.log_odds,evidence),belief.log_odds).astype(np.float32)
      if method!='B0':
       for j in {m['original_source'] for m in messages}-{i}:
        peer=SensorBelief(maps[j].origin+6.4);peer.log_odds=semantic[j];evidence=aligned(peer,belief)
        belief.log_odds=np.where(evidence>0,np.maximum(belief.log_odds,evidence),belief.log_odds).astype(np.float32)
      path=belief.path(poses[i][:2],goals[i],goal_tolerance=.15)
      done=np.linalg.norm(poses[i][:2]-goals[i])<=.2;unavailable=not infos[i].get('localization_available',True)
      if done or unavailable:reference=(0.,0.)
      elif not path and scan[i]<16:reference=(0.,.4);scan[i]+=.2
      else:reference=controllers[i].command(poses[i],path,.2)
      if method=='CONSERVATIVE' and (not path or any(belief.log_odds[belief.cell(p)]>-.15 for p in path[:8])):reference=(0.,0.)
      beliefs.append(belief);paths.append(path);references.append(reference);fusion_records.append(details)
     proposed=list(references)
     nearest_peer=min(range(1,n),key=lambda i:np.linalg.norm(poses[i][:2]-poses[0][:2]))
     base=features(feature_maps(maps,delivered(map_messages,0,case,now)),beliefs[0],poses[0],poses[nearest_peer],goals[0],paths[0],references[0],infos[0],now,deadline)
     if method=='A2':base[4]=base[5]=0.
     allow=budget>0 and sum(t>now-10 for t in query_starts)<budget
     if now>=next_decision and query is None and selection is None and hold_sender is None and (allow or method in LEARNED) and method not in ['B0','B3','CONSERVATIVE']:
      if method in WORKER:selection=submit('query',now,base)
      else:
       rotation=0.;sender=0
       if method=='RANDOM':rng=np.random.default_rng(seed+len(query_records));sender=int(rng.integers(0,n));rotation=float(rng.choice([-np.pi/4,0,np.pi/4]))
       selection={'t':now,'wall':time.perf_counter(),'kind':'query','inline':{'selected':{'kind':'query','candidate':{'sender':sender,'relative_yaw':rotation,'post_hold_s':0.}}}}
      next_decision=now+10/max(budget,1)
     if method in ['B6','B7'] and native_pending is None and selection is None and now-last_native_request>=1.:
      native_pending=submit('control',now,base);last_native_request=now
     if method_commands is not None and now<method_command_until:
      for i in range(n):
       if infos[i].get('localization_available',True):proposed[i]=tuple(method_commands[i])
     if query is not None:
      i=query['sender'];proposed[i]=(0.,0.)
      if query['phase']=='acquiring':
       error=(query['target_yaw']-poses[i][2]+np.pi)%(2*np.pi)-np.pi
       if now>query['decision'] and abs(error)<.08 and infos[i].get('localization_available',True):
        name=out.name+'_q'+str(query['index']);frame=images[i];qpath=qwen_queue/(name+'.request.json')
        write(qpath,{'image':str(frame),'image_sha256':digest(frame),'capture_time_s':now})
        query.update(phase='inference',response_path=qwen_queue/(name+'.response.json'),capture_s=now,
          depth=observations[i]['depth'].copy(),pose=poses[i].copy(),odometry=copy.deepcopy(infos[i]),source_sha256=digest(frame))
        bytes_sent+=frame.stat().st_size
       elif infos[i].get('localization_available',True):proposed[i]=(0.,float(np.clip(1.5*error,-.6,.6)))
     if hold_sender is not None:
      if now<hold_sender_until:proposed[hold_sender]=(0.,0.)
      else:hold_sender=None
     if now<hold_until:proposed[0]=(0.,0.)
     for i in range(n):
      state_path=out/f'belief_r{i}_{step:05d}.npz'
      np.savez_compressed(state_path,origin=beliefs[i].origin,fused=beliefs[i].log_odds,
        hypotheses=fusion_records[i]['hypotheses'],weights=fusion_records[i].get('weights',[]),disagreement=fusion_records[i]['disagreement'])
      pf.write(json.dumps({'t':now,'robot':i,'image':images[i].name,'image_sha256':digest(images[i]),'estimated_pose':poses[i].tolist(),
       'odometry':infos[i],'path':[p.tolist() for p in paths[i]],'proposed_command':references[i],'command':proposed[i],
       'source_lineage':lineage[-n:],'belief_sha256':hashlib.sha256(beliefs[i].log_odds.tobytes()).hexdigest(),
       'belief_file':state_path.name,'message_payload':message_path.name,'fusion_sources':fusion_records[i]['sources'],
       'disagreement_cells':int(np.count_nonzero(fusion_records[i]['disagreement'])),'localization_unavailable_stop':not infos[i].get('localization_available',True)})+'\n')
     control_times.append(time.perf_counter()-begin);available=max(now+.2,time.perf_counter()-runtime)
     pending={'commands':proposed,'available':available};next_control=available
    for kind in ['selection','native']:
     current=selection if kind=='selection' else native_pending
     if current is None:continue
     response=current.get('inline');path=current.get('path')
     if response is None and path is not None and path.exists():response=json.loads(path.read_text())
     if response is None and now-current['t']<(deadline if kind=='selection' else 5.):continue
     if response is None or response.get('error'):
      policy_failures.append({'t':now,'kind':kind,'error':response.get('error') if response else 'selector_timeout'})
      if path is not None:path.with_name(path.name.replace('.response.json','.cancelled')).touch()
     else:
      if 'arrival_delay' not in current:current['arrival_delay']=time.perf_counter()-current['wall']
      delay=current['arrival_delay'];due=current['t']+delay
      if now<due:continue
      selector_delays.append(delay);bytes_sent+=response.get('consensus_bytes',0)
      if response.get('controls'):
       method_commands=[r['command'] for r in response['controls']];method_command_until=now+1.
      if kind=='selection':
       chosen=response['selected'];q=chosen['candidate'];record={'t':now,'request_t':current['t'],'response':response,'wall_delay_s':delay}
       decision_records.append(record);pf.write(json.dumps({'event':'query_selection',**record})+'\n')
       if chosen['kind']=='query':
        query_starts.append(now);i=q['sender'];query={'sender':i,'decision':now,'wall':time.perf_counter(),'phase':'acquiring',
         'target_yaw':poses[i][2]+q['relative_yaw'],'candidate':q,'selection':chosen,'index':len(query_records),'capture_s':None,'arrival':None}
       elif chosen['kind']=='wait':hold_sender=q['sender'];hold_sender_until=now+5.;hold_until=hold_sender_until+q['post_hold_s']
       else:hold_until=now+q['post_hold_s']
     if kind=='selection':selection=None
     else:native_pending=None
    if query is not None:
     response_path=query.get('response_path');age=now-query['decision']
     if response_path is not None and response_path.exists() and query['arrival'] is None and uniform(seed,'query_'+str(query['index']),query['sender'])>=case.get('response_loss',0.):
      query['arrival']={'wall_latency':time.perf_counter()-query['wall']+case.get('response_delay_s',0.),'response':json.loads(response_path.read_text())}
     due=min(query['arrival']['wall_latency'],5.) if query['arrival'] else 5.
     if age>=due:
      data=query['arrival']['response'] if query['arrival'] else None
      valid=bool(data is not None and not data['validation_error'] and query['arrival']['wall_latency']<=5. and age<=5.1)
      if uniform(seed,'query_'+str(query['index']),query['sender'])<case.get('response_loss',0.):valid=False
      updates=[];i=query['sender'];control=case.get('response_control',method)
      if control in ['SHUFFLED','WAIT']:raise ValueError('Matched waiting/shuffled responses require the E04 snapshot runner')
      if valid and control!='MASKED':
       used=corrupt_response(data,case)
       target=SensorBelief(maps[i].origin+6.4);updates=ground_se3(target,used,query['depth'],query['pose'],query['odometry'])
       semantic[i]=np.maximum(semantic[i],target.log_odds)
      response_outcome=3 if data is None else (2 if not valid else (0 if updates else 1))
      plans=query['selection'].get('response_continuations');hold=plans[response_outcome]['candidate']['post_hold_s'] if plans else query['candidate']['post_hold_s']
      hold_until=now+hold
      record={'decision_s':query['decision'],'delivery_s':now,'capture_s':query['capture_s'],'sender':i,'relative_yaw':query['candidate']['relative_yaw'],
       'valid':valid,'response_outcome':response_outcome,'response':data,'updates':updates,'post_hold_s':hold,'latency_s':age,
       'response_control':control,'fallback':None if valid else 'retain_RGBD_belief'}
      record['stress_response_transform']='horizontal_mirror' if case.get('wrong_response') else None
      query_records.append(record);pf.write(json.dumps({'event':'query_response',**record})+'\n');write(out/f'query_{len(query_records)-1}.json',record)
      if response_path is not None and response_path.exists():bytes_sent+=response_path.stat().st_size
      query=None
    dt=world.step(commands)
    for i in range(n):poses[i]=dead_reckon(poses[i],commands[i],dt)
    # Evaluator-only block. These values never enter policy requests/features.
    contacts=contact_rows(world.sim,world.robots,{0},acquisition=query is not None,probe_support=True)
    contact|=any(c['prohibited'] for c in contacts);strict_contact|=any(c['strict_normal_prohibited'] for c in contacts);acq_contact|=any(c['acquisition_contact'] for c in contacts)
    categories.update(c['category'] for c in contacts if c['prohibited']);actual=[np.array(r.translation) for r in world.robots]
    for i,p in enumerate(actual):
     moved=float(np.linalg.norm(p-previous[i]));distance+=moved;robot_distances[i]+=moved
     if moved/dt>.01:last_motion=world.clock()
     errors.append(float(np.linalg.norm(poses[i][:2]-p[[0,2]])));success[i]|=bool(np.linalg.norm(p[[0,2]]-goals[i])<=.25)
    previous=actual;wait+=dt*sum(abs(v)<.01 for v,_ in commands)/n
    sampled=geometry.sample(prior_beliefs,contacts)
    ef.write(json.dumps({'t':world.clock(),'true_positions':[p.tolist() for p in actual],'contacts':contacts,'goal_reached':success,'geometry_metrics':sampled})+'\n')
    if step%60==0:pf.flush();ef.flush()
    step+=1;remaining=world.clock()-(time.perf_counter()-runtime)
    if remaining>0:time.sleep(remaining)
    if all(success):break
  row={'episode_id':case['episode_id'],'condition_id':case.get('condition_id','default'),'scene_id':scene,'env_seed':seed,'policy_seed':policy_seed,
   'simulator':'Habitat-Sim','panel':case.get('panel','natural'),'split':case.get('split','dev'),'method':method,
   'contact':bool(contact),'strict_normal_contact':bool(strict_contact),'success':bool(all(success)),
   'collision_free_success':bool(all(success) and not contact),'duration_s':world.clock(),'distance_m':distance,'wait_s':wait,
   'queries':len(query_starts),'bytes_sent':bytes_sent,'acquisition_contact':bool(acq_contact),'status':'complete',
   'trace_path':str(out/'policy.jsonl'),'wall_s':time.perf_counter()-started,'pose_error_p95_m':float(np.quantile(errors,.95)),
   'pose_error_max_m':max(errors),'controller_wall_p95_s':float(np.quantile(control_times,.95)),
   'selector_delays_s':selector_delays,'max_wall_minus_sim_lag_s':max_lag,'query_fallbacks':sum(not q['valid'] for q in query_records),
   'query_valid_responses':sum(q['valid'] for q in query_records),'grounded_updates':sum(len(q['updates']) for q in query_records),
   'initial_images_sha256':initial_hashes,'contact_categories':sorted(categories),'policy_component_failures':policy_failures,
   'query_budget_per_10s':budget,'decisions':len(decision_records),'query_inflight_at_end':query is not None,'physical_robots':n,'stress_configuration':case}
  row.update(geometry.summary())
  final_distances=[float(np.linalg.norm(p[[0,2]]-g)) for p,g in zip(actual,goals)]
  row.update(timeout=not all(success),deadlock=bool(not all(success) and world.clock()-last_motion>=5.),
    team_goal_progress_m=float(sum(initial_goal_distances)-sum(final_distances)),goal_distances_initial_m=initial_goal_distances,
    goal_distances_final_m=final_distances,robot_distances_m=robot_distances.tolist(),shortest_paths_m=shortest,
    team_spl=float(np.mean([float(s)*l/max(l,d,1e-9) if l is not None else 0. for s,l,d in zip(success,shortest,robot_distances)])),
    wait_fraction=wait/world.clock(),movement_fraction=1-wait/world.clock(),
    query_latency_s=[q['latency_s'] for q in query_records],useful_query_update_fraction=sum(bool(q['updates']) for q in query_records)/max(1,len(query_records)),
    max_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.,
    resource_scope='main Habitat process RSS; GPU model resources separately recorded by workers')
  write(out/'episode.json',row);return row
 finally:
  for request in [selection,native_pending]:
   if request is not None and request.get('path') is not None:
    p=request['path'];p.with_name(p.name.replace('.response.json','.cancelled')).touch()
  world.close()

def run(output,spec_path):
 out=Path(output);out.mkdir(parents=True,exist_ok=False);spec=json.loads(Path(spec_path).read_text());root=Path(__file__).resolve().parents[1]
 if any(c.get('split')=='test' for c in spec['cases']):
  from .study_freeze import verify
  verify(spec,root)
 calibration=json.loads(Path(spec['fusion_calibration']).read_text());config_hash=digest(spec_path);write(out/'config.json',spec)
 cv2.setNumThreads(2);workers=[];logs=[];queues={};start=time.monotonic()
 def worker(name,command):
  queue=out/name;queue.mkdir();log=(out/(name+'.log')).open('w');logs.append(log)
  process=subprocess.Popen(command(queue),cwd=root,stdout=log,stderr=subprocess.STDOUT);workers.append((process,queue))
  while not (queue/'ready.json').exists():
   if process.poll() is not None or time.monotonic()-start>300:raise RuntimeError(name+' startup failed')
   time.sleep(.05)
  return queue
 ledger={'stage':spec['stage'],'execution_status':'RUNNING','scientific_conclusion':'INCONCLUSIVE','config_hash':config_hash,
  'expected_episodes':len(spec['cases']),'completed_episodes':0,'failures':[]}
 try:
  method=spec['method'];seed=spec.get('policy_seed',0)
  if method not in ['B0','B3','CONSERVATIVE'] and any(c.get('budget',2)>0 for c in spec['cases']):
   qwen=worker('qwen',lambda q:['/opt/conda/bin/python','-m','adapters.qwen_worker',str(q)])
  else:qwen=out/'qwen';qwen.mkdir()
  policy=worker('selector',lambda q:['/opt/conda/bin/python','-m','adapters.study_policy_worker',str(q),spec.get('checkpoint_folder','NONE'),method,str(seed)]) if method in WORKER else None
  for index,case in enumerate(spec['cases']):
   ledger['next_action']=case['episode_id'];write(out/'ledger.json',ledger)
   try:
    from .isolated_episode import execute
    row=execute('study',out/f'episode_{index:04d}',{'case':case,'method':method,'policy_seed':seed,
      'qwen_queue':str(qwen),'policy_queue':str(policy) if policy else None,'calibration':calibration})
   except Exception as exc:
    failure={'case':case,'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()};ledger['failures'].append(failure);write(out/'ledger.json',ledger);print(json.dumps(failure),flush=True);continue
   row['config_hash']=config_hash;row['stage']=spec['stage'];write(out/f'episode_{index:04d}'/'episode.json',row)
   with (out/'episodes.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
   ledger['completed_episodes']+=1;ledger['elapsed_wall_s']=time.monotonic()-start;write(out/'ledger.json',ledger);print(json.dumps(row),flush=True)
  ledger['execution_status']='COMPLETE' if ledger['completed_episodes']==ledger['expected_episodes'] else 'FAILED'
 except Exception as exc:
  ledger['execution_status']='FAILED';ledger['failures'].append({'type':type(exc).__name__,'message':str(exc)});raise
 finally:
  for process,queue in workers:
   (queue/'stop').touch()
   try:process.wait(timeout=30)
   except subprocess.TimeoutExpired:process.terminate();process.wait()
  for log in logs:log.close()
  ledger['elapsed_wall_s']=time.monotonic()-start;write(out/'ledger.json',ledger);subprocess.run(['sync'],check=True)
 return ledger
if __name__=='__main__':
 result=run(sys.argv[1],sys.argv[2]);print(json.dumps(result),flush=True);sys.exit(0 if result['execution_status']=='COMPLETE' else 1)
