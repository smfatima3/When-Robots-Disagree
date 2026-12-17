"""Extract supervised future labels; evaluator truth is never a model feature."""
import collections,hashlib,json,sys
import numpy as np
from pathlib import Path

def build(batch_roots,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);rows=[];excluded=[];sources=[]
    for batch in map(Path,batch_roots):
        for shard in sorted(batch.glob('shard_*')):
            ledger=json.loads((shard/'ledger.json').read_text())
            termination=json.loads((shard/'shutdown_audit.json').read_text()) if (shard/'shutdown_audit.json').exists() else None
            if ledger['execution_status'] not in ['COMPLETE','FAILED'] and not (termination and termination['sandbox_exit_code'] is not None):raise RuntimeError('Collection still active: '+str(shard))
            sources.append({'ledger':str(shard/'ledger.json'),'sha256':hashlib.sha256((shard/'ledger.json').read_bytes()).hexdigest(),'state':ledger,'external_shutdown':termination})
            if not (shard/'episodes.jsonl').exists():continue
            for line in (shard/'episodes.jsonl').read_text().splitlines():
                row=json.loads(line);row['folder']=str(shard/row['episode_id']);rows.append(row)
    groups=collections.defaultdict(list)
    for row in rows:groups[(row['split'],row['scene_id'],row['env_seed'])].append(row)
    samples=[]
    for key,group in groups.items():
        types={r['method'].removeprefix('E02_COLLECTION_'):r for r in group}
        if len(group)!=3 or set(types)!={'fresh','wait','no_query'}:
            excluded.append({'key':key,'reason':'incomplete_or_duplicate_paired_group'});continue
        if len({tuple(r['initial_images_sha256']) for r in group})!=1 or len({r['decision_belief_sha256'] for r in group})!=1:
            excluded.append({'key':key,'reason':'initial_or_decision_mismatch'});continue
        if any(r['decision_features'] is None for r in group):
            excluded.append({'key':key,'reason':'no_decision_before_task_end'});continue
        if len({tuple(r['decision_features']) for r in group})!=1:
            excluded.append({'key':key,'reason':'feature_mismatch'});continue
        for treatment,row in types.items():
            folder=Path(row['folder']);decision=json.loads((folder/'decision_state.json').read_text());future_contact=False;acquisition=False;nonacquisition=False
            for line in (folder/'evaluator.jsonl').open():
                frame=json.loads(line)
                if frame['t']<decision['t']:continue
                future_contact|=any(c['prohibited'] for c in frame['contacts']);acquisition|=any(c['acquisition_contact'] for c in frame['contacts'])
                nonacquisition|=any(c['prohibited'] and not c['acquisition_contact'] for c in frame['contacts'])
            outcome=None;latency=None
            if treatment=='fresh':
                q=json.loads((folder/'query.json').read_text());latency=q['latency_s']
                if q['response'] is None:outcome=3
                elif not q['valid']:outcome=2
                elif q['updates']:outcome=0
                else:outcome=1
            independent=list(row['decision_features'])
            if len(independent)>=20:
                maps=np.load(folder/'decision_beliefs.npz');combined=maps['ego']+maps['peer']
                cells=[tuple(np.floor((np.asarray(p)-maps['origin'])/.1).astype(int)) for p in decision['path']]
                values=np.array([combined[c] for c in cells if 0<=c[0]<combined.shape[0] and 0<=c[1]<combined.shape[1]])
                independent[2]=float(np.mean(np.abs(values)<.15)) if len(values) else 1.
                independent[3]=float(np.mean(1/(1+np.exp(-values)))) if len(values) else .5
            samples.append({'split':key[0],'scene_id':key[1],'env_seed':key[2],'branch':treatment,'features':row['decision_features'],
                'features_independent_sources':independent,'nonacquisition_contact':bool(nonacquisition),
                'feature_names':decision['feature_names'],'response_outcome':outcome,'future_contact':bool(future_contact),
                'task_success':row['success'],'future_duration_fraction':max(0,row['duration_s']-decision['t'])/30.,
                'acquisition_contact':bool(acquisition),'observed_query_latency_s':latency,'source_episode':row['folder'],
                'pose_error_max_m':row['pose_error_max_m'],'clock_lag_s':row.get('max_wall_minus_sim_lag_s')})
    full_query=bool(samples and len(samples[0]['features'])==20)
    document={'scope':('multi-query/action training data; full method readiness reviewed separately' if full_query else 'current-view response and outcome-model development; not full multi-query SafeBelief checkpoint'),
        'response_outcomes':['valid_occupied_update','valid_no_update_ambiguous','invalid_or_late','timeout'],
        'samples':samples,'exclusions':excluded,'sources':sources,'truth_boundary':'evaluator-derived targets only; features copied from prequery policy state',
        'complete_E02':False,'full_query_features':full_query,'remaining_training_target':('audit allocated groups and fit/calibrate estimators' if full_query else '1000 distinct training decision states plus richer query/action coverage before final estimator')}
    (out/'dataset.json').write_text(json.dumps(document,indent=2))
    print(json.dumps({'samples':len(samples),'scene_counts':{s:len({r['scene_id'] for r in samples if r['split']==s}) for s in ['train','calibration']},'exclusions':excluded}),flush=True)
if __name__=='__main__':build(sys.argv[2:],sys.argv[1])
