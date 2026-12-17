"""Independent, checkpointed E01 H100 shards with prospective geometric recipes."""
import hashlib,json,subprocess,time,traceback
from pathlib import Path
import cv2
from .e01_diagnostics import branch,BRANCHES
from .e01_scene_recipe import RecipeWorld

SHARDS={0:[(200,'action_relevant'),(203,'confidently_wrong_agreement')],
        1:[(201,'irrelevant_region'),(204,'restricted_view')],
        2:[(202,'clean_agreement'),(205,'action_relevant')]}

def run(out,shard,cases=None,phase='controlled_reachable_v5'):
    cases=SHARDS[shard] if cases is None else cases
    out=Path(out);out.mkdir(parents=True,exist_ok=False);queue=out/'queue';queue.mkdir()
    root=Path(__file__).resolve().parents[1];cv2.setNumThreads(2)
    from scripts.primary_stage import ready,read
    manifest=read(root/'experiment_manifest.json');progress=read(root/'protocol/progress.json');lock=read(root/'protocol/source_lock.json')
    errors=ready('E01',manifest,progress,lock)
    if errors:raise RuntimeError('Stage-specific E01 prerequisites: '+str(errors))
    config={'stage':'E01','phase':phase,'shard':shard,'cases':cases,
        'branches':BRANCHES,'actions':['toward','away'],'deadline_s':30.,'scene':'102344280','split':'dev',
        'query_set':'one current robot-0 RGB-D observation; no viewpoint translation',
        'map_scope':'robot-0 decision map frozen except query update; RGB-D odometry and robot-1 map continue',
        'selection':'fixed seeds; geometry-only task generation and reachable goals checked before rollout',
        'pose':'unchanged planar RGB-D PnP, measured evaluator error; SE3 proposal not deployed',
        'warmup':'gray non-study frame before episodes; recorded in queue/ready.json',
        'primary_stage_complete':False}
    config_hash=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    (out/'config.json').write_text(json.dumps(config,indent=2));(out/'source_lock.json').write_text(json.dumps(lock,indent=2))
    ledger={'stage':'E01','phase':phase,'execution_status':'RUNNING','shard':shard,
        'expected_branches':len(cases)*12,'completed_branches':0,'failures':[],'config_hash':config_hash,
        'next_action':'initialize frozen Qwen','started_unix':time.time()}
    def checkpoint():
        ledger['elapsed_wall_s']=time.monotonic()-start
        temporary=out/'ledger.tmp';temporary.write_text(json.dumps(ledger,indent=2));temporary.replace(out/'ledger.json')
    start=time.monotonic();checkpoint();rows=[];log=(out/'worker.log').open('w')
    worker=subprocess.Popen(['/opt/conda/bin/python',str(root/'adapters/qwen_worker.py'),str(queue)],stdout=log,stderr=subprocess.STDOUT)
    try:
        while not (queue/'ready.json').exists():
            if worker.poll() is not None or time.monotonic()-start>180:raise RuntimeError('Frozen worker failed to initialize')
            time.sleep(.1)
        for seed,condition in cases:
            case_failed=False
            for action in ['toward','away']:
                matched=None
                for treatment in BRANCHES:
                    name=f'{seed}_{condition}_{action}_{treatment}';ledger['next_action']=name;checkpoint()
                    try:
                        row=branch(out/name,seed,condition,action,treatment,queue,matched,deadline=30.,world_factory=RecipeWorld,legal_goals=True)
                    except Exception as exc:
                        ledger['failures'].append({'case':name,'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()})
                        case_failed=True;checkpoint();print(json.dumps({'case_failed':name,'error':str(exc)}),flush=True);break
                    if treatment=='fresh':matched=row['query_or_matched_wait_s']
                    row.update(config_hash=config_hash,phase=phase,shard=shard)
                    rows.append(row)
                    # Closing after every record makes each completed episode visible on the durable volume.
                    with (out/'episodes.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
                    ledger['completed_branches']=len(rows);checkpoint()
                    print(json.dumps({k:v for k,v in row.items() if k not in ['candidate_actions','executed_actions']}),flush=True)
                if case_failed:break
        ledger['execution_status']='COMPLETE' if len(rows)==ledger['expected_branches'] else 'FAILED'
        ledger['next_action']='audit pairing, correctness of disputed regions, visibility and physical outcomes'
        checkpoint()
    except Exception as exc:
        ledger['execution_status']='FAILED';ledger['failures'].append({'type':type(exc).__name__,'message':str(exc)});checkpoint();raise
    finally:
        (queue/'stop').touch()
        try:worker.wait(timeout=30)
        except subprocess.TimeoutExpired:worker.terminate();worker.wait()
        log.close();checkpoint()
    summary={'execution_status':ledger['execution_status'],'scientific_conclusion':'INCONCLUSIVE','expected_branches':ledger['expected_branches'],
        'completed_branches':len(rows),'contacts':sum(r['contact'] for r in rows),'team_successes':sum(r['success'] for r in rows),
        'valid_fresh_responses':sum(r['fresh_response_valid'] is True for r in rows),'failures':ledger['failures'],
        'E01_remaining':['complete causal/visibility audit','native B6/B7 headroom after E02 fidelity work'],
        'scope':'controlled one-scene development diagnostics; not SafeBelief efficacy'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
    if rows:
        from analysis.e01_audit import audit
        audit(out)
    return summary

if __name__=='__main__':
    import sys
    run(sys.argv[1],int(sys.argv[2]))
