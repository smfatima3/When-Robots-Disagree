"""Post-hoc development contact decomposition; primary team endpoint unchanged."""
import collections,json
from pathlib import Path

def run(folder):
    folder=Path(folder);episodes=[json.loads(l) for l in (folder/'episodes.jsonl').read_text().splitlines()];rows=[]
    for episode in episodes:
        root=folder/episode['episode_id'];trace=[json.loads(l) for l in (root/'evaluator.jsonl').read_text().splitlines()]
        blueprint=json.loads((root/'evaluator_blueprint.json').read_text()) if (root/'evaluator_blueprint.json').exists() else {}
        votes=collections.defaultdict(collections.Counter)
        for row in trace:
            for contact in row['contacts']:
                if contact['category']!='support' or 0 not in [contact['a'],contact['b']]:continue
                body=contact['a'] if contact['b']==0 else contact['b'];point=contact['point_on_robot']
                distance=[sum((point[j]-p[j])**2 for j in [0,2]) for p in row['true_positions']]
                if min(distance)<.2:votes[body][distance.index(min(distance))]+=1
        robot_ids={}
        for body,count in votes.items():
            index,total=count.most_common(1)[0]
            if total>=10 and total/sum(count.values())>=.95:robot_ids[index]=body
        forbidden=[c for row in trace for c in row['contacts'] if c['prohibited']]
        actor={str(i):any(body in [c['a'],c['b']] for c in forbidden) for i,body in robot_ids.items()}
        target=blueprint.get('target_id');ego=robot_ids.get(0)
        target_contact=any(ego in [c['a'],c['b']] and target in [c['a'],c['b']] for c in forbidden) if target is not None and ego is not None else None
        annotation=json.loads((root/'evaluator_dispute_annotation.json').read_text()) if (root/'evaluator_dispute_annotation.json').exists() else {}
        rows.append({'episode_id':episode['episode_id'],'seed':episode['seed'],'condition':episode['condition'],'action':episode['action'],'branch':episode['branch'],
            'team_contact':episode['contact'],'actor_contact':actor,'robot_ids_inferred_from_support_geometry':robot_ids,
            'ego_target_contact':target_contact,'target_source_surface_confirmed':any(h['object_id']==target for h in annotation.get('surface_hits',[])),
            'current_view':annotation.get('current_view'),'goal_reached':episode['goals_reached']})
    report={'scope':'post-hoc E01 development diagnostic, not replacement of preregistered team endpoint',
            'reason_added':'high team-contact rates can hide which actor and inserted obstacle are involved',
            'rows':rows}
    destination=folder/'actor_audit.json'
    if destination.exists():raise FileExistsError(destination)
    destination.write_text(json.dumps(report,indent=2));print(json.dumps({'actor_audit_rows':len(rows)}),flush=True)
    return report
if __name__=='__main__':
    import sys
    for folder in sys.argv[1:]:run(folder)
