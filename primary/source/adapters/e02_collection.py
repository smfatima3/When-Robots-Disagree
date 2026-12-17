"""Scene-disjoint real rollout data for E02, prior to estimator training.

These behavior-policy branches are not the calibrated B3/P comparative pilot.
Policy inputs are RGB-D, initially registered estimated poses, goals and messages.
Truth/contact/goal labels are accessed only in the evaluator block below.
"""
import hashlib,json,math,subprocess,time,traceback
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

BRANCHES=['fresh','wait','no_query']
FEATURE_NAMES=['goal_distance','path_length','path_unknown_fraction','path_occupied_probability',
 'path_disagreement','global_disagreement','ego_known_fraction','peer_known_fraction',
 'ego_speed','ego_turn','odom_valid','odom_inliers','peer_distance','elapsed_fraction',
 'source_age_s','query_rotation_rad']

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

def episode(out,scene,split,seed,treatment,queue,matched=None,deadline=30.):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);cv2.setRNGSeed(seed)
    started=time.perf_counter();world=HabitatWorld(seed,scene,dataset_config=isolated_scene_config(scene),team_radius=3.,layout_attempts=64);poses=[np.array([p[0],p[2],y]) for p,y in zip(world.initial,world.yaws)]
    # Independent local grids, explicitly aligned from initially registered estimated coordinates.
    maps=[BodyBandBelief(p[:2]) for p in poses];extra=np.zeros_like(maps[0].log_odds)
    odoms=[RGBDHybrid() for _ in poses];controllers=[CommonController() for _ in poses];scan_time=[0. for _ in poses]
    commands=[(0.,0.)]*len(poses);step=0;query=None;release=None;query_record=None;state=None
    seen_contact=False;strict_contact=False;acq_contact=False;goal_reached=[False]*len(poses)
    pose_errors=[];distance=0.;wait=0.;bytes_sent=0;grounded=0;lineage=[];initial_images=[]
    previous=[np.array(r.translation) for r in world.robots];max_clock_lag=0.;control_wall=[];physics_dts=[]
    write(out/'evaluator_task.json',{'scene':scene,'seed':seed,'initial':[p.tolist() for p in previous],
       'nominal_anchors':[p.tolist() for p in world.initial],'goals':[g.tolist() for g in world.goals],
       'yaws':world.yaws,'robot_ids':[r.object_id for r in world.robots],'geometry_attempts':world.task_sampling_attempts})
    if treatment=='wait' and matched is None:raise ValueError('Wait requires actual preceding fresh release time')
    runtime=time.perf_counter()
    try:
      with (out/'policy.jsonl').open('w') as pf,(out/'evaluator.jsonl').open('w') as ef:
        while world.clock()<deadline:
            now=world.clock();observations=[];infos=[];capture_walls=[]
            max_clock_lag=max(max_clock_lag,time.perf_counter()-runtime-now)
            if step%12==0:
                control_start=time.perf_counter()
                for i in range(len(poses)):
                    capture_walls.append(time.perf_counter())
                    obs=world.observe(i);poses[i],info=odoms[i].update(obs['rgb'],obs['depth'],poses[i]);infos.append(info)
                    frame=out/f'r{i}_{step:05d}.png';Image.fromarray(np.ascontiguousarray(obs['rgb'][:,:,:3])).save(frame)
                    np.savez_compressed(frame.with_name(frame.stem+'_depth.npz'),depth=obs['depth'])
                    h=digest(frame)
                    if step==0:initial_images.append(h)
                    maps[i].update_body_band(obs['depth'],poses[i],info,i,h,now)
                    lineage.append({'robot':i,'frame':frame.name,'sha256':h,'capture_s':now,'delivery_s':now,
                       'estimated_pose':poses[i].tolist(),'pose_status':info,'independence_group':i})
                    observations.append((obs,frame,h))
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
                        state={'t':now,'feature_names':FEATURE_NAMES,'features':features(maps,belief,poses[0],poses[1],world.goals[0],path,proposed,infos[0],now,deadline),
                         'belief_sha256':hashlib.sha256(belief.log_odds.tobytes()).hexdigest(),
                         'estimated_poses':[p.tolist() for p in poses],'path':[p.tolist() for p in path],
                         'proposed_command':proposed,'source_lineage':lineage[-2:],'query':'current_rgb_Qwen'}
                        write(out/'decision_state.json',state)
                        np.savez_compressed(out/'decision_beliefs.npz',ego=aligned(maps[0],belief),peer=aligned(maps[1],belief),
                                            fused=belief.log_odds,origin=belief.origin)
                        if treatment=='fresh':
                            obs,frame,h=observations[0];name=out.name+'_q'
                            request={'image':str(frame),'image_sha256':h,'capture_time_s':now}
                            write(queue/(name+'.request.json'),request)
                            query={'name':name,'capture':now,'depth':obs['depth'].copy(),'pose':poses[0].copy(),'image_sha256':h,
                                   'capture_wall':capture_walls[0],'arrival_data':None,'arrival_wall_latency':None}
                            bytes_sent+=frame.stat().st_size;release=deadline+1
                        elif treatment=='wait':release=matched
                    waiting=i==0 and release is not None
                    commands[i]=(0.,0.) if waiting else proposed
                    pf.write(json.dumps({'t':now,'robot':i,'image':observations[i][1].name,'image_sha256':observations[i][2],
                     'estimated_pose':poses[i].tolist(),'odometry':infos[i],
                     'path':[p.tolist() for p in path],'proposed_command':proposed,'command':commands[i],
                     'localization_unavailable_stop':unavailable,'no_path_scan_s':scan_time[i],
                     'source_lineage':lineage[-2:],'belief_sha256':hashlib.sha256(belief.log_odds.tobytes()).hexdigest()})+'\n')
                control_wall.append(time.perf_counter()-control_start)
            if query is not None and query_record is None:
                response=queue/(query['name']+'.response.json');age=now-query['capture']
                if response.exists() and query['arrival_wall_latency'] is None:
                    query['arrival_data']=json.loads(response.read_text())
                    query['arrival_wall_latency']=time.perf_counter()-query['capture_wall']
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
                    release=now+1e-6
                    query_record={'t':now,'capture_s':query['capture'],'latency_s':age,'valid':valid,'response':data,
                       'observed_wall_latency_s':query['arrival_wall_latency'],'physical_delivery_due_s':delivery_due,
                       'release_s':release,'updates':updates,'fallback':'retain_RGBD_belief' if not valid else None}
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
         'pose_error_max_m':max(pose_errors),'query_valid':query_record['valid'] if query_record else None,
         'query_release_s':query_record['release_s'] if query_record else matched,'grounded_updates':grounded,
         'decision_features':state['features'] if state else None,'decision_belief_sha256':state['belief_sha256'] if state else None,
         'initial_images_sha256':initial_images,'phase':'training_calibration_data_collection','comparative_pilot':False}
        write(out/'episode.json',row);return row
    finally:world.close()

def run(out,shard,seed_count=1,split_mode='train',first_seed=3000):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);queue=out/'queue';queue.mkdir();root=Path(__file__).resolve().parents[1]
    cv2.setNumThreads(2);splits=json.loads((root/'protocol/SCENE_SPLITS_E02.json').read_text())['splits']
    selected_splits=['train','calibration'] if split_mode=='both' else [split_mode]
    if any(s not in ['train','calibration'] for s in selected_splits):raise ValueError('Collection is train/calibration only')
    cases=[(split,s,first_seed+k) for split in selected_splits for s in splits[split] for k in range(seed_count)]
    cases=cases[shard::3];config={'stage':'E02','phase':'training_calibration_data_collection','shard':shard,'cases':cases,
     'branches':BRANCHES,'deadline_s':30.,'query_t':4.,'query_timeout_s':5.,'sensing_control_hz':5,'physical_hz':60,
     'pose':'RGBDHybrid: PnP, depth ICP fallback; stop if neither observes motion; evaluator errors retained',
     'fusion':'equal source mixture with independent local grids; not yet calibrated B3','sensor_images_saved':True,
     'geometry_revision':2,'team_start_radius_m':3.,'team_start_floor_tolerance_m':.1,'map_height_band_m':[.05,.55],
     'controller':'common navigation with .15m goal region and bounded 16s no-path scan at .4rad/s',
     'geometry_layout_attempts':64,'paired_rule':'fresh release time used by wait; shared seed and initialization',
     'query_delivery':'physical elapsed >= measured response arrival wall latency, capped by common five-second timeout',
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
            matched=None
            for treatment in BRANCHES:
                name=f'{scene}_{seed}_{treatment}';ledger['next_action']=name;checkpoint()
                try:row=episode(out/name,scene,split,seed,treatment,queue,matched)
                except Exception as exc:
                    failure={'case':name,'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()}
                    ledger['failures'].append(failure);checkpoint();print(json.dumps(failure),flush=True);break
                if treatment=='fresh':matched=row['query_release_s']
                row['config_hash']=config_hash;write(out/name/'episode.json',row);rows.append(row)
                with (out/'episodes.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
                ledger['completed_episodes']=len(rows);checkpoint();print(json.dumps(row),flush=True)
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
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 1,sys.argv[4] if len(sys.argv)>4 else 'train',int(sys.argv[5]) if len(sys.argv)>5 else 3000)
