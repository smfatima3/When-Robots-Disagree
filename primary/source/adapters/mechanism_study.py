"""Checkpointed E04 interventions from the same predecision physical snapshot."""
import copy,json,subprocess,sys,time,traceback
from pathlib import Path
import cv2
from .mechanism_rollouts import episode,write,digest


def run(output,spec_path):
    root=Path(__file__).resolve().parents[1];spec=json.loads(Path(spec_path).read_text())
    if any(c['split']=='test' for c in spec['cases']):
        from .study_freeze import verify
        verify(spec,root)
    out=Path(output);out.mkdir(parents=True,exist_ok=False);queue=out/'qwen';queue.mkdir()
    cal=json.loads(Path(spec['fusion_calibration']).read_text())
    donors=json.loads((root/'protocol/mechanism_donors.json').read_text())['responses']
    if not donors:raise ValueError('Independent calibration response donors required')
    write(out/'config.json',spec);config_hash=digest(spec_path)
    ledger={'stage':'E04','execution_status':'RUNNING','expected_episodes':len(spec['cases'])*5,
            'completed_episodes':0,'failures':[],'config_hash':config_hash,'scientific_conclusion':'INCONCLUSIVE'}
    log=(out/'qwen.log').open('w');worker=subprocess.Popen(['/opt/conda/bin/python','-m','adapters.qwen_worker',str(queue)],cwd=root,stdout=log,stderr=subprocess.STDOUT)
    start=time.monotonic();cv2.setNumThreads(2)
    try:
        while not (queue/'ready.json').exists():
            if worker.poll() is not None or time.monotonic()-start>300:raise RuntimeError('Qwen worker startup failure')
            time.sleep(.05)
        for case in spec['cases']:
            first=None;snapshot=None;matched=None;source_query=None;state_rows=[]
            for branch in ['fresh','wait','no_query','masked','shuffled']:
                folder=out/(case['episode_id']+'_'+branch);ledger['next_action']=folder.name;write(out/'ledger.json',ledger)
                control=None
                if branch in ['masked','shuffled']:
                    control=copy.deepcopy(source_query);control['kind']=branch
                    if branch=='shuffled':
                        donor=donors[case['env_seed']%len(donors)]
                        control['response']=copy.deepcopy(source_query['response'])
                        if control['response'] is not None:control['response']['valid_boxes']=donor['response']['valid_boxes']
                        control['donor_source']=donor['source'];control['donor_sha256']=donor['sha256']
                try:
                    from .isolated_episode import execute
                    row=execute('mechanism',folder,{'scene':case['scene_id'],'split':case['split'],'seed':case['env_seed'],
                        'treatment':'fresh' if control else branch,'queue':str(queue),'matched':matched,
                        'snapshot_in':str(snapshot) if snapshot else None,'calibration':cal,'response_control':control})
                    if branch=='fresh':
                        first=row;snapshot=folder/'decision_snapshot.pkl';matched=row['query_release_s']
                        source_query=json.loads((folder/'query.json').read_text())
                    else:
                        if row['decision_belief_sha256']!=first['decision_belief_sha256'] or row['decision_features']!=first['decision_features']:
                            raise RuntimeError('Predecision replay mismatch; paired block invalid')
                        if branch!='no_query' and abs(row['query_release_s']-matched)>1/60+1e-5:
                            raise RuntimeError('Matched release-time mismatch; paired block invalid')
                    row.update(stage='E04',episode_id=case['episode_id'],condition_id=branch,method='MECHANISM',panel='control',config_hash=config_hash,
                               replay_scope='physical state and sensor/controller memory restored; Bullet solver warm state unavailable',
                               donor_source=control.get('donor_source') if control else None)
                    write(folder/'episode.json',row);state_rows.append(row)
                    with (out/'episodes.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                    ledger['completed_episodes']+=1;write(out/'ledger.json',ledger)
                except Exception as exc:
                    ledger['failures'].append({'case':case,'branch':branch,'error':str(exc),'traceback':traceback.format_exc()});write(out/'ledger.json',ledger);break
            if len(state_rows)==5:
                write(out/(case['episode_id']+'_paired_audit.json'),{'pairing_valid':True,'predecision_belief_sha256':first['decision_belief_sha256'],
                      'release_s':matched,'rows':[{k:r[k] for k in ['condition_id','contact','success','acquisition_contact','duration_s']} for r in state_rows]})
        ledger['execution_status']='COMPLETE' if ledger['completed_episodes']==ledger['expected_episodes'] else 'FAILED'
    finally:
        (queue/'stop').touch()
        try:worker.wait(timeout=30)
        except subprocess.TimeoutExpired:worker.terminate();worker.wait()
        log.close();ledger['elapsed_wall_s']=time.monotonic()-start;write(out/'ledger.json',ledger)
    return ledger

if __name__=='__main__':
    result=run(*sys.argv[1:]);print(json.dumps(result),flush=True);sys.exit(0 if result['execution_status']=='COMPLETE' else 1)
