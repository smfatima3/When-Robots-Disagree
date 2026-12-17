"""Physical measurement extension prompted by HSSD floor-edge contacts."""
import json
from pathlib import Path
import numpy as np
from .e00_validation import World
from .primary_rollout import HabitatWorld
from .measurement import contact_rows

def run(out,reference):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);results=[]
    cases=[('floor_translation',False,0.,-.2,.2,False),
           ('obstacle_contact',True,0.,.4,0.,True),
           ('robot_contact',False,0.,.4,-.4,True),
           ('near_miss',False,.5,.4,-.4,False)]
    for name,obstacle,z,v0,v1,expected in cases:
        world=World(obstacle=obstacle,peer_z=z);raw=[]
        for step in range(240):
            world.step([(v0,0,0),(v1,0,0)]);raw.extend(contact_rows(world.sim,world.robots,{world.floor.object_id},probe_support=True))
        observed=any(r['prohibited'] for r in raw)
        results.append({'case':name,'expected':expected,'observed':observed,'passed':observed==expected})
        (out/(name+'.json')).write_text(json.dumps(raw));world.close()
    # Replay the actual failing HSSD control sequence, with no changed controller or policy.
    folder=Path(reference);policy=[json.loads(l) for l in (folder/'policy.jsonl').read_text().splitlines()]
    controls=[r for r in policy if r.get('event')=='control'];world=HabitatWorld(100);commands=[(0.,0.)]*2
    idx=0;raw=[];strict=0;revised=0;reclassified=0
    while world.clock()<20.:
        now=world.clock()
        while idx<len(controls) and controls[idx]['t']<=now+1e-7:
            row=controls[idx];commands[row['robot']]=row['command'];idx+=1
        world.step(commands);contacts=contact_rows(world.sim,world.robots,{0},probe_support=True)
        strict+=sum(c['strict_normal_prohibited'] for c in contacts);revised+=sum(c['prohibited'] for c in contacts)
        reclassified+=sum(c['strict_normal_prohibited'] and not c['prohibited'] for c in contacts)
        raw.append({'t':world.clock(),'contacts':contacts,'positions':[list(r.translation) for r in world.robots]})
    (out/'hssd_replay.json').write_text(json.dumps(raw));world.close()
    report={'measurement_cases':results,'measurement_passed':all(r['passed'] for r in results),
        'hssd_reference':str(folder),'hssd_strict_normal_prohibited_records':strict,
        'hssd_surface_checked_prohibited_records':revised,'surface_confirmed_support_records':reclassified,
        'interpretation':'reclassification requires independent upward surface hits, not a relaxed normal threshold alone',
        'scope':'development measurement revision; old endpoint retained for sensitivity; no efficacy finding'}
    (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    if not report['measurement_passed']:raise RuntimeError('Revised contact rule failed physical labelled cases')
    return report
if __name__=='__main__':
    import sys
    run(sys.argv[1],sys.argv[2])
