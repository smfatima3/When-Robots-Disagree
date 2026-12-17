"""Full-query estimator training rollouts, not a comparative pilot.

These behavior-policy branches are not the calibrated B3/P comparative pilot.
Policy inputs are RGB-D, initially registered estimated poses, goals and messages.
Truth/contact/goal labels are accessed only in the evaluator block below.
"""
import hashlib,json,math,subprocess,time,traceback,shutil
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from .primary_rollout import HabitatWorld,ground_boxes
from .common_navigation import SensorBelief,CommonController,dead_reckon
from .rgbd_se3 import RGBDSE3
from .rgbd_icp import RGBDHybrid
from .measurement import contact_rows
from .scene_cache import isolated_scene_config
from .e02_mapping import BodyBandBelief,aligned
from . import branch_snapshot

BRANCHES=['fresh','wait','no_query']
FEATURE_NAMES=['goal_distance','path_length','path_unknown_fraction','path_occupied_probability',
 'path_disagreement','global_disagreement','ego_known_fraction','peer_known_fraction',
 'ego_speed','ego_turn','odom_valid','odom_inliers','peer_distance','elapsed_fraction',
 'source_age_s','query_rotation_rad']
FEATURE_NAMES+=['query_sender','query_sender_distance','planned_acquisition_s','post_response_hold_s']

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write(path,data):
    path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)

def fused(local,extra,robot=0):
    """Equal source mixture with observed-cell normalization; uncalibrated collection policy."""
    a,b=[aligned(v,local[robot]) for v in local];known_a=np.abs(a)>.001;known_b=np.abs(b)>.001
    result=SensorBelief(local[robot].origin+6.4)
    result.log_odds=(a+b)/np.maximum(1,known_a.astype(float)+known_b.astype(float))
    semantic=SensorBelief(local[0].origin+6.4);semantic.log_odds=extra
    result.log_odds=np.clip(result.log_odds+aligned(semantic,result),-4,4).astype(np.float32)
    return result

def features(maps,belief,pose,peer,goal,path,command,odinfo,now,deadline):
    cells=[belief.cell(p) for p in path];cells=[c for c in cells if belief.valid(c)]
    a,b=[aligned(m,belief) for m in maps];dis=(a*b<0)&(np.abs(a)>.15)&(np.abs(b)>.15)
    values=np.array([belief.log_odds[c] for c in cells])
    return [float(np.linalg.norm(goal-pose[:2])),max(0,len(path)-1)*.1,
      float(np.mean(np.abs(values)<.15)) if len(values) else 1.,
      float(np.mean(1/(1+np.exp(-values)))) if len(values) else .5,
      float(np.mean([dis[c] for c in cells])) if cells else 0.,float(dis.mean()),
      float((np.abs(a)>.15).mean()),float((np.abs(b)>.15).mean()),
      float(command[0]),float(command[1]),float(odinfo['valid']),float(odinfo['inliers']),
      float(np.linalg.norm(peer[:2]-pose[:2])),now/deadline,0.,0.]

def episode(out,scene,split,seed,treatment,queue,matched=None,deadline=30.,snapshot_in=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);cv2.setRNGSeed(seed)
    started=time.perf_counter();world=HabitatWorld(seed,scene,dataset_config=isolated_scene_config(scene),team_radius=3.,layout_attempts=64);poses=[np.array([p[0],p[2],y]) for p,y in zip(world.initial,world.yaws)]
    # Independent local grids, explicitly aligned from initially registered estimated coordinates.
    maps=[BodyBandBelief(p[:2]) for p in poses];extra=np.zeros_like(maps[0].log_odds)
    odoms=[RGBDHybrid() for _ in poses];controllers=[CommonController() for _ in poses];scan_time=[0. for _ in poses]
    commands=[(0.,0.)]*len(poses);step=0;query=None;release=None;query_record=None;state=None
    pending_control=None;applied_commands=commands.copy();control_delays=[];next_control=0.
    rng=np.random.default_rng(seed+170003);query_sender=int(rng.integers(0,2));query_rotation=float(rng.choice([-np.pi/4,0,np.pi/4]));post_hold=float(rng.choice([0.,3.]))
    hold_until=None;hold_start=None;decision_wall=None;planned_features=None
    seen_contact=False;strict_contact=False;acq_contact=False;goal_reached=[False]*len(poses)
    pose_errors=[];distance=0.;wait=0.;bytes_sent=0;grounded=0;lineage=[];initial_images=[]
    previous=[np.array(r.translation) for r in world.robots];max_clock_lag=0.;control_wall=[];physics_dts=[]
    write(out/'evaluator_task.json',{'scene':scene,'seed':seed,'initial':[p.tolist() for p in previous],
       'nominal_anchors':[p.tolist() for p in world.initial],'goals':[g.tolist() for g in world.goals],
       'yaws':world.yaws,'robot_ids':[r.object_id for r in world.robots],'geometry_attempts':world.task_sampling_attempts})
    if treatment=='wait' and matched is None:raise ValueError('Wait requires actual preceding fresh release time')
    runtime=time.perf_counter()
    resumed=None
    if snapshot_in is not None:
        resumed,odoms,controllers=branch_snapshot.restore(snapshot_in,world)
        names=('poses','maps','extra','scan_time','commands','step','applied_commands','control_delays','next_control',
               'seen_contact','strict_contact','acq_contact','goal_reached','pose_errors','distance','wait','bytes_sent','grounded',
               'lineage','initial_images','previous','max_clock_lag','control_wall','physics_dts')
        (poses,maps,extra,scan_time,commands,step,applied_commands,control_delays,next_control,
         seen_contact,strict_contact,acq_contact,goal_reached,pose_errors,distance,wait,bytes_sent,grounded,
         lineage,initial_images,previous,max_clock_lag,control_wall,physics_dts)=[resumed[n] for n in names]
        runtime=time.perf_counter()-resumed['t']-resumed['clock_lag_at_capture']
        write(out/'branch_restore.json',{'source_snapshot':str(snapshot_in),'sha256':digest(snapshot_in),'restored_t':resumed['t'],
          'scope':'same physical state and sensor-policy memory; Bullet internal solver state is not serialized',
          'truth_boundary':'physics restored by harness only; online inputs remain RGB-D, estimated poses, messages'})
    try:
      with (out/'policy.jsonl').open('w') as pf,(out/'evaluator.jsonl').open('w') as ef:
        if resumed is not None:
            source=Path(snapshot_in).parent
            for line in (source/'prefix_policy.jsonl').read_text().splitlines():
                row=json.loads(line)
                if 'image' in row:row['image']=str(source/row['image'])
                pf.write(json.dumps(row)+'\n')
            ef.write((source/'prefix_evaluator.jsonl').read_text())
        while world.clock()<deadline:
            now=resumed['t'] if resumed is not None else world.clock();observations=[];infos=[];capture_walls=[]
            if pending_control is not None and now+1e-8>=pending_control['available_s']:
                applied_commands=pending_control['commands'];pending_control=None
            commands=applied_commands.copy()
            max_clock_lag=max(max_clock_lag,time.perf_counter()-runtime-now)
            if now+1e-8>=next_control and pending_control is None:
                control_start=time.perf_counter()
                if resumed is not None:
                    observations=resumed['observations'];infos=resumed['infos'];capture_walls=[time.perf_counter()]*len(poses)
                    for obs,frame,h in observations:
                        shutil.copyfile(frame,out/frame.name);shutil.copyfile(frame.with_name(frame.stem+'_depth.npz'),out/(frame.stem+'_depth.npz'))
                    resumed=None
                else:
                    for i in range(len(poses)):
                        capture_walls.append(time.perf_counter());cv2.setRNGSeed((seed+step*len(poses)+i)%(2**31-1))
                        obs=world.observe(i);poses[i],info=odoms[i].update(obs['rgb'],obs['depth'],poses[i]);infos.append(info)
                        frame=out/f'r{i}_{step:05d}.png';Image.fromarray(np.ascontiguousarray(obs['rgb'][:,:,:3])).save(frame)
                        np.savez_compressed(frame.with_name(frame.stem+'_depth.npz'),depth=obs['depth'])
                        h=digest(frame)
                        if step==0:initial_images.append(h)
                        maps[i].update_body_band(obs['depth'],poses[i],info,i,h,now)
                        lineage.append({'robot':i,'frame':frame.name,'sha256':h,'capture_s':now,'delivery_s':now,
                           'estimated_pose':poses[i].tolist(),'pose_status':info,'independence_group':i})
                        observations.append((obs,frame,h))
                if treatment=='fresh' and state is None and now>=4.:
                    save_start=time.perf_counter();pf.flush();ef.flush()
                    shutil.copyfile(out/'policy.jsonl',out/'prefix_policy.jsonl');shutil.copyfile(out/'evaluator.jsonl',out/'prefix_evaluator.jsonl')
                    names=('poses','maps','extra','scan_time','commands','step','applied_commands','control_delays','next_control',
                      'seen_contact','strict_contact','acq_contact','goal_reached','pose_errors','distance','wait','bytes_sent','grounded',
                      'lineage','initial_images','previous','max_clock_lag','control_wall','physics_dts','observations','infos')
                    local_values=locals();payload={name:local_values[name] for name in names}
                    payload.update(t=now,clock_lag_at_capture=time.perf_counter()-runtime-now)
                    branch_snapshot.save(out/'decision_snapshot.pkl',world,odoms,controllers,payload)
                    # Replay serialization is instrumentation, outside deployed compute.
                    runtime+=time.perf_counter()-save_start
                if release is not None and now>=release:release=None
                for i in range(len(poses)):
                    belief=fused(maps,extra,i)
                    path=belief.path(poses[i][:2],world.goals[i],goal_tolerance=.15);done=np.linalg.norm(poses[i][:2]-world.goals[i])<=.2
                    unavailable=not infos[i].get('localization_available',True)
                    if done or unavailable:proposed=(0.,0.)
                    elif not path and scan_time[i]<16.:
                        proposed=(0.,.4);scan_time[i]+=.2
                    else:proposed=controllers[i].command(poses[i],path,.2)
                    if i==0 and state is None and now>=4.:
                        decision_wall=time.perf_counter()
                        planned_features=features(maps,belief,poses[0],poses[1],world.goals[0],path,proposed,infos[0],now,deadline)
                        planned_features[15]=query_rotation
                        planned_features += [float(query_sender),float(np.linalg.norm(poses[query_sender][:2]-poses[0][:2])),abs(query_rotation)/.6,post_hold]
                        state={'t':now,'feature_names':FEATURE_NAMES,'features':planned_features,
                         'belief_sha256':hashlib.sha256(belief.log_odds.tobytes()).hexdigest(),
                         'estimated_poses':[p.tolist() for p in poses],'path':[p.tolist() for p in path],
                         'proposed_command':proposed,'source_lineage':lineage[-2:],'query':'physically_acquired_RGB_Qwen',
                         'query_sender':query_sender,'relative_yaw':query_rotation,'post_response_hold_s':post_hold}
                        write(out/'decision_state.json',state)
                        np.savez_compressed(out/'decision_beliefs.npz',ego=aligned(maps[0],belief),peer=aligned(maps[1],belief),
                                            fused=belief.log_odds,origin=belief.origin)
                        if treatment=='fresh':
                            name=out.name+'_q'
                            target=poses[query_sender][2]+query_rotation
                            query={'name':name,'decision':now,'phase':'acquiring','target_yaw':target,'capture':None,
                                   'capture_wall':None,'arrival_data':None,'arrival_wall_latency':None}
                            release=deadline+1
                        elif treatment=='wait':release=matched;hold_start=matched;hold_until=matched+post_hold
                        else:hold_start=now;hold_until=now+post_hold
                    waiting=i==query_sender and release is not None
                    commands[i]=(0.,0.) if waiting else proposed
                    if i==0 and hold_until is not None and hold_start<=now<hold_until:commands[i]=(0.,0.)
                    if query is not None and query['phase']=='acquiring' and i==query_sender:
                        error=(query['target_yaw']-poses[i][2]+np.pi)%(2*np.pi)-np.pi
                        if now>query['decision']+1e-6 and abs(error)<.08 and infos[i].get('localization_available',True):
                            obs,frame,h=observations[i]
                            write(queue/(query['name']+'.request.json'),{'image':str(frame),'image_sha256':h,'capture_time_s':now})
                            query.update(phase='inference',capture=now,depth=obs['depth'].copy(),pose=poses[i].copy(),image_sha256=h,capture_wall=capture_walls[i])
                            bytes_sent+=frame.stat().st_size;commands[i]=(0.,0.)
                        elif not infos[i].get('localization_available',True):commands[i]=(0.,0.)
                        else:commands[i]=(0.,float(np.clip(1.5*error,-.6,.6)))
                    pf.write(json.dumps({'t':now,'robot':i,'image':observations[i][1].name,'image_sha256':observations[i][2],
                     'estimated_pose':poses[i].tolist(),'odometry':infos[i],
                     'path':[p.tolist() for p in path],'proposed_command':proposed,'command':commands[i],
                     'localization_unavailable_stop':unavailable,'no_path_scan_s':scan_time[i],
                     'source_lineage':lineage[-2:],'belief_sha256':hashlib.sha256(belief.log_odds.tobytes()).hexdigest()})+'\n')
                control_wall.append(time.perf_counter()-control_start)
                # Sensor/planner output is never applied before its computation
                # completes. A common one-control-period delay makes ordinary
                # sub-period runtime variation irrelevant to paired branches.
                available=max(now+.2,time.perf_counter()-runtime)
                pending_control={'commands':commands.copy(),'available_s':available}
                next_control=available
                control_delays.append(available-now)
                pf.write(json.dumps({'event':'controller_delivery','capture_s':now,'available_s':available,
                     'pending_commands':commands,'applied_commands':applied_commands})+'\n')
                commands=applied_commands.copy()
            if query is not None and query_record is None:
                response=queue/(query['name']+'.response.json');age=now-query['decision']
                if response.exists() and query['arrival_wall_latency'] is None:
                    query['arrival_data']=json.loads(response.read_text())
                    query['arrival_wall_latency']=time.perf_counter()-decision_wall
                delivery_due=min(query['arrival_wall_latency'],5.) if query['arrival_wall_latency'] is not None else 5.
                if age>=delivery_due:
                    data=query['arrival_data']
                    valid=data is not None and not data['validation_error'] and query['arrival_wall_latency']<=5. and age<=5.
                    updates=[]
                    if valid:
                        semantic=SensorBelief(maps[0].origin+6.4)
                        updates=ground_boxes(semantic,data,query['depth'],query['pose']);extra+=semantic.log_odds
                        grounded=len(updates);bytes_sent+=response.stat().st_size
                    # Same control tick releases the matched waiting branch.
                    release=now+1e-6;hold_start=release;hold_until=release+post_hold;query['phase']='complete'
                    query_record={'t':now,'capture_s':query['capture'],'latency_s':age,'valid':valid,'response':data,
                       'observed_wall_latency_s':query['arrival_wall_latency'],'physical_delivery_due_s':delivery_due,
                       'release_s':release,'updates':updates,'query_sender':query_sender,'relative_yaw':query_rotation,
                       'post_response_hold_s':post_hold,'fallback':'retain_RGBD_belief' if not valid else None}
                    pf.write(json.dumps({'event':'query_response',**query_record})+'\n');write(out/'query.json',query_record)
            dt=world.step(commands)
            physics_dts.append(dt)
            for i in range(len(poses)):poses[i]=dead_reckon(poses[i],commands[i],dt)
            # Evaluator-only labels. None of these values enter maps/features/control.
            contacts=contact_rows(world.sim,world.robots,{0},acquisition=release is not None,probe_support=True)
            seen_contact|=any(c['prohibited'] for c in contacts);strict_contact|=any(c['strict_normal_prohibited'] for c in contacts)
            acq_contact|=any(c['acquisition_contact'] for c in contacts)
            actual=[np.array(r.translation) for r in world.robots]
            for i,p in enumerate(actual):
                distance+=float(np.linalg.norm(p-previous[i]));pose_errors.append(float(np.linalg.norm(poses[i][:2]-p[[0,2]])))
                goal_reached[i]|=bool(np.linalg.norm(p[[0,2]]-world.goals[i])<=.25)
            previous=actual;wait+=dt*sum(abs(v)<.01 for v,_ in commands)/len(commands)
            ef.write(json.dumps({'t':world.clock(),'true_positions':[p.tolist() for p in actual],'contacts':contacts,'goal_reached':goal_reached})+'\n')
            if step%60==0:pf.flush();ef.flush()
            step+=1
            # Charge inference and simulation overhead to physical time; world never pauses for inference.
            remaining=world.clock()-(time.perf_counter()-runtime)
            if remaining>0:time.sleep(remaining)
            if all(goal_reached):break
        row={'episode_id':out.name,'scene_id':scene,'simulator':'Habitat-Sim','panel':'natural','split':split,
         'method':'E02_COLLECTION_'+treatment,'env_seed':seed,'policy_seed':0,'contact':bool(seen_contact),
         'strict_normal_contact':bool(strict_contact),'success':bool(all(goal_reached)),
         'collision_free_success':bool(all(goal_reached) and not seen_contact),'duration_s':world.clock(),
         'distance_m':distance,'wait_s':wait,'queries':int(query is not None),'bytes_sent':bytes_sent,
         'acquisition_contact':bool(acq_contact),'status':'complete','trace_path':str(out/'policy.jsonl'),
         'wall_s':time.perf_counter()-started,'pose_error_p95_m':float(np.quantile(pose_errors,.95)),
         'rollout_wall_s':time.perf_counter()-runtime,'max_wall_minus_sim_lag_s':max_clock_lag,
         'control_wall_p95_s':float(np.quantile(control_wall,.95)),'physics_dt_median_s':float(np.median(physics_dts)),
         'control_delivery_delay_p95_s':float(np.quantile(control_delays,.95)),
         'pose_error_max_m':max(pose_errors),'query_valid':query_record['valid'] if query_record else None,
         'query_release_s':query_record['release_s'] if query_record else matched,'grounded_updates':grounded,
         'decision_features':state['features'] if state else None,'decision_belief_sha256':state['belief_sha256'] if state else None,
         'initial_images_sha256':initial_images,'phase':'full_query_training','comparative_pilot':False,
         'query_sender':query_sender,'relative_yaw':query_rotation,'post_response_hold_s':post_hold}
        write(out/'episode.json',row);return row
    finally:world.close()

def run(out,shard,seed_count=125,split_mode='train',first_seed=6000,shards=8):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);queue=out/'queue';queue.mkdir();root=Path(__file__).resolve().parents[1]
    cv2.setNumThreads(2);splits=json.loads((root/'protocol/SCENE_SPLITS_E02.json').read_text())['splits']
    selected_splits=['calibration','train'] if split_mode=='both' else [split_mode]
    if any(s not in ['train','calibration'] for s in selected_splits):raise ValueError('Collection is train/calibration only')
    cases=[(split,s,(first_seed+3000 if split=='calibration' else first_seed)+k)
           for split in selected_splits for s in splits[split] for k in range(25 if split=='calibration' else seed_count)]
    cases=cases[shard::shards];config={'stage':'E02','phase':'full_query_training','shard':shard,'shards':shards,'cases':cases,
     'branches':BRANCHES,'deadline_s':30.,'query_t':4.,'query_timeout_s':5.,'sensing_control_hz':5,'physical_hz':60,
     'pose':'RGBDHybrid: PnP, depth ICP fallback; stop if neither observes motion; evaluator errors retained',
     'fusion':'equal source mixture with independent local grids; not yet calibrated B3','sensor_images_saved':True,
     'geometry_revision':2,'team_start_radius_m':3.,'team_start_floor_tolerance_m':.1,'map_height_band_m':[.05,.55],
     'controller':'common navigation with .15m goal region and bounded 16s no-path scan at .4rad/s',
     'geometry_layout_attempts':64,'paired_rule':'fresh release time used by wait; shared seed and initialization',
     'query_delivery':'physical elapsed >= measured response arrival wall latency including acquisition, capped by common five-second timeout',
     'branch_replay':'fresh predecision physical snapshot, sensor/odometry/map/controller memory and common-prefix evidence restored; no policy access to evaluator state',
     'instrumentation_time':'snapshot serialization excluded from deployed algorithm clock; wall resource usage still recorded',
     'controller_delivery':'previous physical commands held until max(capture+.2s, actual computation completion); all physics/contact steps retained',
     'query_candidates':{'senders':[0,1],'relative_yaws':[-np.pi/4,0,np.pi/4],'post_response_hold_s':[0,3],
       'assignment':'seeded uniformly before rollout outcomes; one candidate and one continuation action per decision state'},
     'source_hashes':{str(p.relative_to(root)):digest(p) for p in (root/'adapters').glob('*.py')},
     'scene_splits_hash':digest(root/'protocol/SCENE_SPLITS_E02.json'),'complete_E02':False}
    config_hash=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest();write(out/'config.json',config)
    start=time.monotonic();ledger={'stage':'E02','phase':config['phase'],'execution_status':'RUNNING',
     'scientific_conclusion':'INCONCLUSIVE','expected_episodes':len(cases)*3,'completed_episodes':0,'failures':[],
     'config_hash':config_hash,'gpu':'H100:1','next_action':'load frozen Qwen'}
    def checkpoint():ledger['elapsed_wall_s']=time.monotonic()-start;write(out/'ledger.json',ledger)
    checkpoint();log=(out/'worker.log').open('w');worker=subprocess.Popen(['/opt/conda/bin/python',str(root/'adapters/qwen_worker.py'),str(queue)],stdout=log,stderr=subprocess.STDOUT)
    rows=[]
    try:
        while not (queue/'ready.json').exists():
            if worker.poll() is not None or time.monotonic()-start>180:raise RuntimeError('Qwen worker startup failure')
            time.sleep(.1)
        for split,scene,seed in cases:
            if not Path('/evidence/assets/manifests',scene+'.json').exists():raise RuntimeError('Missing asset verification manifest '+scene)
            matched=None;snapshot=None;reference=None
            for treatment in BRANCHES:
                name=f'{scene}_{seed}_{treatment}';ledger['next_action']=name;checkpoint()
                try:row=episode(out/name,scene,split,seed,treatment,queue,matched,snapshot_in=snapshot)
                except Exception as exc:
                    failure={'case':name,'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()}
                    ledger['failures'].append(failure);checkpoint();print(json.dumps(failure),flush=True);break
                if treatment=='fresh':matched=row['query_release_s'];snapshot=out/name/'decision_snapshot.pkl';reference=row
                row['config_hash']=config_hash;write(out/name/'episode.json',row);rows.append(row)
                with (out/'episodes.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
                ledger['completed_episodes']=len(rows);checkpoint();print(json.dumps(row),flush=True)
                if treatment!='fresh' and (row['decision_belief_sha256']!=reference['decision_belief_sha256'] or row['decision_features']!=reference['decision_features']):
                    ledger['failures'].append({'case':name,'type':'PredecisionReplayMismatch','reason':'matched snapshot inputs differ; stop this shard before further collection'})
                    checkpoint();raise RuntimeError('Predecision replay mismatch: '+name)
        ledger['execution_status']='COMPLETE' if len(rows)==ledger['expected_episodes'] else 'FAILED'
        ledger['next_action']='audit branch pairing, localization, then fit estimators using train scenes only';checkpoint()
    except Exception as exc:
        ledger['execution_status']='FAILED';ledger['failures'].append({'type':type(exc).__name__,'message':str(exc)});checkpoint();raise
    finally:
        (queue/'stop').touch()
        try:worker.wait(timeout=30)
        except subprocess.TimeoutExpired:worker.terminate();worker.wait()
        log.close();checkpoint()
    summary={'phase':config['phase'],'execution_status':ledger['execution_status'],'completed_episodes':len(rows),
     'contacts':sum(r['contact'] for r in rows),'team_successes':sum(r['success'] for r in rows),'failures':ledger['failures'],
     'scope':'real training/calibration behavior-policy branches; not completed seven-method E02 pilot'}
    write(out/'summary.json',summary);print(json.dumps(summary),flush=True)
    return summary

if __name__=='__main__':
    import sys
    result=run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 125,sys.argv[4] if len(sys.argv)>4 else 'train',int(sys.argv[5]) if len(sys.argv)>5 else 6000,int(sys.argv[6]) if len(sys.argv)>6 else 8)
    raise SystemExit(0 if result['execution_status']=='COMPLETE' else 1)
