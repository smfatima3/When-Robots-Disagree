"""Audit actual paired E01 traces without treating branches as independent scenes."""
import json,hashlib
from pathlib import Path
import numpy as np

def compare_commands(a,b):
    x=np.asarray([r['command'] for r in a['executed_actions']]);y=np.asarray([r['command'] for r in b['executed_actions']])
    n=min(len(x),len(y));delta=np.abs(x[:n]-y[:n])
    return {'matched_control_ticks':n,'ticks_with_command_difference':int(np.any(delta>1e-6,axis=1).sum()),
            'max_command_difference':float(delta.max()) if n else None}

def compare_trajectories(folder,a,b):
    records=[]
    for row in [a,b]:
        p=folder/row['episode_id']/'evaluator.jsonl'
        records.append([json.loads(line) for line in p.read_text().splitlines()])
    n=min(map(len,records));xa=np.asarray([r['true_positions'] for r in records[0][:n]])
    xb=np.asarray([r['true_positions'] for r in records[1][:n]])
    return {'matched_physics_steps':n,'max_position_difference_m':float(np.abs(xa-xb).max()) if n else None,
            'same_length':len(records[0])==len(records[1])}

def audit(folder):
    folder=Path(folder);rows=[json.loads(l) for l in (folder/'episodes.jsonl').read_text().splitlines()]
    groups={}
    for row in rows:groups.setdefault((row['seed'],row['condition'],row['action']),{})[row['branch']]=row
    pairs=[];pair_errors=[]
    for key,g in groups.items():
        if len(g)!=6:pair_errors.append({'group':key,'incomplete_branches':sorted(g)});continue
        base=g['consistent'];poses=np.asarray([r['initial_true_positions'] for r in g.values()])
        initial_error=float(np.max(np.abs(poses-poses[0])))
        matching_images=len({tuple(r['initial_images_sha256']) for r in g.values()})==1
        wait_error=abs(g['fresh']['query_or_matched_wait_s']-g['wait']['query_or_matched_wait_s'])
        valid=initial_error<=.005 and matching_images and wait_error<=1e-5
        if not valid:pair_errors.append({'group':key,'initial_position_difference_m':initial_error,'matching_initial_images':matching_images,'matched_wait_difference_s':wait_error})
        comparisons={}
        for left,right in [('conflicting','consistent'),('corrected','conflicting'),('fresh','wait'),('failed','wait')]:
            a,b=g[left],g[right]
            comparisons[left+'_minus_'+right]={**compare_commands(a,b),'contact_difference':int(a['contact'])-int(b['contact']),
                'task_success_difference':int(a['success'])-int(b['success'])}
            if (folder/a['episode_id']/'evaluator.jsonl').exists():
                comparisons[left+'_minus_'+right]['trajectory_difference']=compare_trajectories(folder,a,b)
        replay=compare_trajectories(folder,g['consistent'],g['corrected']) if (folder/base['episode_id']/'evaluator.jsonl').exists() else None
        pairs.append({'seed':key[0],'condition':key[1],'action':key[2],'pairing_valid':valid,
            'initial_position_difference_m':initial_error,'matching_initial_images':matching_images,'matched_wait_difference_s':wait_error,
            'comparisons':comparisons,'identical_evidence_replay':replay,
            'candidate_action_relevance':g['conflicting']['candidate_actions'],
            'goal_reachability':base.get('navmesh_goal_reachable'),
            'treatment_0_successes':{k:v['goals_reached'][0] for k,v in g.items()}})
    out={'branches':len(rows),'complete_paired_groups':len(pairs),'pairing_errors':pair_errors,
         'any_intervention_changed_commands':any(x['comparisons']['conflicting_minus_consistent']['ticks_with_command_difference'] for x in pairs),
         'any_fresh_changed_commands_vs_wait':any(x['comparisons']['fresh_minus_wait']['ticks_with_command_difference'] for x in pairs),
         'contacts':sum(r['contact'] for r in rows),'team_successes':sum(r['success'] for r in rows),
         'valid_fresh_responses':sum(r['fresh_response_valid'] is True for r in rows),'pairs':pairs,
         'conclusion':'INCONCLUSIVE','scope':'development causal diagnostics in one scene; no independent-scene efficacy inference',
         'source_sha256':hashlib.sha256((folder/'episodes.jsonl').read_bytes()).hexdigest()}
    destination=folder/'paired_audit.json'
    if destination.exists():destination=folder/'paired_audit_with_trajectory_v2.json'
    if destination.exists():raise FileExistsError('Preserving existing audit: '+str(destination))
    destination.write_text(json.dumps(out,indent=2));return out
if __name__=='__main__':
    import sys
    report=audit(sys.argv[1]);print(json.dumps({k:v for k,v in report.items() if k!='pairs'},indent=2))
