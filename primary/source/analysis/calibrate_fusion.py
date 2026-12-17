"""Scene-separated cross-view RGB-D calibration using completed calibration rows."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from adapters.e02_mapping import BodyBandBelief,aligned

def fit(rows):
    scenes=sorted(set(r['scene'] for r in rows));counts={s:sum(r['scene']==s for r in rows) for s in scenes}
    def score(logt):
        total=0.
        for row in rows:
            z=row['logits']/np.exp(logt);loss=np.logaddexp(0,z)-row['labels']*z
            total+=float(loss.mean())/counts[row['scene']]/len(scenes)
        return total
    result=minimize_scalar(score,bounds=(np.log(.25),np.log(8.)),method='bounded')
    return float(np.exp(result.x))

def main(output,batch_roots):
    out=Path(output);out.mkdir(parents=True,exist_ok=False);samples=[];episodes=[];exclusions=[]
    for batch in map(Path,batch_roots):
      for shard in batch.glob('shard_*'):
        for line in (shard/'episodes.jsonl').read_text().splitlines():
            row=json.loads(line)
            if row['split']!='calibration' or not row['episode_id'].endswith('_no_query'):continue
            folder=shard/row['episode_id'];state=json.loads((folder/'decision_state.json').read_text());maps=np.load(folder/'decision_beliefs.npz')
            observations=[json.loads(line) for line in (folder/'policy.jsonl').read_text().splitlines() if '"robot"' in line]
            for source_robot,key in [(0,'ego'),(1,'peer')]:
                candidates=[r for r in observations if r['robot']==1-source_robot and r['t']>=state['t']+2.]
                if not candidates:exclusions.append({'episode':row['episode_id'],'source':source_robot,'reason':'no_future_peer_frame'});continue
                target=candidates[0];pose=np.asarray(target['estimated_pose']);reference=BodyBandBelief(pose[:2])
                depth_path=folder/(str(Path(target['image']).with_suffix(''))+'_depth.npz')
                depth=np.load(depth_path)['depth'];reference.update_body_band(depth,pose,target['odometry'],1-source_robot,target['image_sha256'],target['t'])
                destination=BodyBandBelief(maps['origin']+6.4);destination.origin=maps['origin'].copy()
                other=aligned(reference,destination);predicted=maps[key]
                valid=(np.abs(predicted)>.15)&(np.abs(other)>.001)
                indices=np.flatnonzero(valid);rng=np.random.default_rng(row['env_seed']+source_robot)
                if len(indices)>2048:indices=rng.choice(indices,2048,replace=False)
                if not len(indices):exclusions.append({'episode':row['episode_id'],'source':source_robot,'reason':'no_cross_view_overlap'});continue
                samples.append({'scene':row['scene_id'],'episode':row['episode_id'],'source':source_robot,
                    'logits':predicted.ravel()[indices].astype(float),'labels':(other.ravel()[indices]>0).astype(float)})
            episodes.append({'episode':row['episode_id'],'decision_hash':hashlib.sha256((folder/'decision_state.json').read_bytes()).hexdigest()})
    scenes=sorted(set(r['scene'] for r in samples))
    if len(scenes)<4:raise ValueError('Calibration requires all four disjoint scenes')
    temperature=fit(samples);folds=[]
    for scene in scenes:
        t=fit([r for r in samples if r['scene']!=scene]);held=[r for r in samples if r['scene']==scene]
        folds.append({'scene':scene,'temperature_from_other_scenes':t,
           'brier':float(np.mean([np.mean((1/(1+np.exp(-r['logits']/t))-r['labels'])**2) for r in held])),
           'reference_positive_rate':float(np.mean([r['labels'].mean() for r in held]))})
    result={'execution_status':'COMPLETE','temperature':temperature,'age_decay_s':2.,'age_decay_selection':'fixed before held-out evaluation, no test tuning',
       'target':'probability of agreement with independent-robot future RGB-D body-band occupancy observation',
       'scenes':scenes,'episode_count':len(episodes),'cross_view_pairs':len(samples),'cells':sum(len(r['labels']) for r in samples),
       'leave_one_scene_out':folds,'exclusions':exclusions,'source_episodes':episodes,
       'limits':['reference labels include RGB-D and estimated-pose error; they are not oracle occupancy','four calibration scenes give limited scene coverage','not evidence of reduced physical contacts']}
    (out/'fusion_calibration.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2:])
