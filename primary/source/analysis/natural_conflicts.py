"""Retrospective sensor-only natural-disagreement screen of fixed development records.

This does not relabel the old profile as E01 causal evidence. It selects no state
on contact/task outcomes. Every screened state is retained, including zero conflicts.
"""
import json,hashlib
from pathlib import Path
import numpy as np
from adapters.common_navigation import SensorBelief

def screen(profile,output):
    root=Path(profile);out=Path(output);out.mkdir(parents=True,exist_ok=False);rows=[]
    for seed in range(100,120):
        folder=root/f'profile_{seed}'
        records=[json.loads(line) for line in (folder/'policy.jsonl').read_text().splitlines()]
        controls=[r for r in records if 'robot' in r]
        # Five fixed time points per episode; nearest available frame, before looking at outcomes.
        for target in [0.,4.,8.,12.,16.]:
            selected=[min([r for r in controls if r['robot']==i],key=lambda r:abs(r['t']-target)) for i in [0,1]]
            anchor=selected[0]['estimated_pose'][:2];maps=[];lineages=[]
            for r in selected:
                b=SensorBelief(anchor);depth=np.load(folder/(Path(r['image']).stem+'_depth.npy'))
                b.update(depth,r['estimated_pose'],r['robot'],r['sha256'],r['t']);maps.append(b.log_odds)
                lineages.append({'robot':r['robot'],'image':str(folder/r['image']),'image_sha256':r['sha256'],
                                 'capture_s':r['t'],'estimated_pose':r['estimated_pose']})
            conflict=((maps[0]>.5)&(maps[1]<-.15))|((maps[1]>.5)&(maps[0]<-.15))
            occupied_agreement=(maps[0]>.5)&(maps[1]>.5)
            known_both=(np.abs(maps[0])>.15)&(np.abs(maps[1])>.15)
            cells=np.argwhere(conflict);b=SensorBelief(anchor)
            positions=(b.origin+(cells+.5)*b.resolution).tolist()
            path=selected[0]['path'];relevant=[]
            for point in positions:
                if path and np.min(np.linalg.norm(np.asarray(path)-point,axis=1))<=.35:relevant.append(point)
            rows.append({'seed':seed,'target_time_s':target,'source_records':lineages,'conflicting_cells':len(cells),
                'conflicting_world_xz':positions,'path_relevant_world_xz':relevant,'occupied_agreement_cells':int(occupied_agreement.sum()),
                'jointly_known_cells':int(known_both.sum()),'label':'natural_sensor_disagreement_not_truth_verified',
                'selection_uses_outcomes':False,'pose_source':'profile command odometry; measured drift limits interpretation'})
    with (out/'screened_states.jsonl').open('w') as f:
        for row in rows:f.write(json.dumps(row)+'\n')
    summary={'states':len(rows),'episodes':20,'scenes':1,'states_with_disagreement':sum(r['conflicting_cells']>0 for r in rows),
             'states_with_path_relevant_disagreement':sum(bool(r['path_relevant_world_xz']) for r in rows),
             'states_with_occupied_agreement':sum(r['occupied_agreement_cells']>0 for r in rows),
             'causal_conclusion':'INCONCLUSIVE','scope':'retrospective development observation screen, not E01 matched execution',
             'all_states_sha256':hashlib.sha256((out/'screened_states.jsonl').read_bytes()).hexdigest()}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));return summary
if __name__=='__main__':
    import sys
    screen(sys.argv[1],sys.argv[2])
