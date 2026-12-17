"""Real Habitat/Bullet labelled physical validation. Not method-efficacy data."""
import copy,hashlib,json,math,random,time
from pathlib import Path
import habitat_sim
import magnum as mn
import numpy as np
from .measurement import contact_rows,CONTACT_CONTRACT

class World:
    def __init__(self, obstacle=False, peer_z=0., roof=False):
        cfg=habitat_sim.SimulatorConfiguration();cfg.scene_id='NONE';cfg.enable_physics=True
        a=habitat_sim.agent.AgentConfiguration(); specs=[]
        for name,kind in [('rgb',habitat_sim.SensorType.COLOR),('depth',habitat_sim.SensorType.DEPTH)]:
            s=habitat_sim.CameraSensorSpec();s.uuid=name;s.sensor_type=kind;s.resolution=[120,160]
            s.position=mn.Vector3(0,1,3);specs.append(s)
        a.sensor_specifications=specs
        self.sim=habitat_sim.Simulator(habitat_sim.Configuration(cfg,[a]))
        self.tm=self.sim.get_object_template_manager();self.rm=self.sim.get_rigid_object_manager()
        self.base=self.tm.get_template_handles('cubeSolid')[0]
        self.floor=self.cube('floor',[0,-.1,0],[10,.1,10],False)
        self.robots=[self.cube('r0',[-1,.27,0],[.2,.25,.2],True),self.cube('r1',[1,.27,peer_z],[.2,.25,.2],True)]
        self.obstacle=self.cube('obstacle',[0,.3,0],[.2,.3,.2],False) if obstacle else None
        if roof:self.cube('roof',[-1,.7,0],[.5,.1,.5],False)
        for _ in range(60):self.sim.step_physics(1/60)
        self.origin=self.sim.get_world_time()
    def cube(self,name,pos,scale,dynamic):
        t=self.tm.get_template_by_handle(self.base);t.scale=mn.Vector3(*scale);t.mass=10
        idx=self.tm.register_template(t,name);o=self.rm.add_object_by_template_id(idx)
        o.translation=mn.Vector3(*pos);o.motion_type=habitat_sim.physics.MotionType.DYNAMIC if dynamic else habitat_sim.physics.MotionType.STATIC
        return o
    def step(self,velocities):
        for r,v in zip(self.robots,velocities):
            r.linear_velocity=mn.Vector3(v[0],r.linear_velocity.y+v[1],v[2]);r.angular_velocity=mn.Vector3(0)
        before=self.sim.get_world_time();self.sim.step_physics(1/60)
        return self.sim.get_world_time()-before
    def snapshot(self):
        return {'robots':[{'position':list(r.translation),'rotation':[r.rotation.scalar,*r.rotation.vector],
            'linear_velocity':list(r.linear_velocity),'angular_velocity':list(r.angular_velocity)} for r in self.robots],
            'numpy_rng':copy.deepcopy(np.random.get_state()),'python_rng':random.getstate()}
    def restore(self,snap):
        for r,s in zip(self.robots,snap['robots']):
            r.translation=mn.Vector3(*s['position']);q=s['rotation'];r.rotation=mn.Quaternion(mn.Vector3(*q[1:]),q[0])
            r.linear_velocity=mn.Vector3(*s['linear_velocity']);r.angular_velocity=mn.Vector3(*s['angular_velocity'])
        np.random.set_state(snap['numpy_rng']);random.setstate(snap['python_rng'])
        self.sim.perform_discrete_collision_detection()
    def close(self):self.sim.close()

# Labels and interventions fixed before executing this file. These deliberately
# constructed calibration fixtures are separate from HSSD benchmark episodes.
CASES=[
 {'id':'support_stationary','v0':0,'v1':0,'expected':False},
 {'id':'safe_parallel','v0':.2,'v1':.2,'expected':False},
 {'id':'robot_head_on','v0':.4,'v1':-.4,'expected':True,'category':'robot_robot'},
 {'id':'obstacle_head_on','v0':.4,'v1':0,'obstacle':True,'expected':True,'category':'robot_object'},
 {'id':'near_miss_positive_z','v0':.4,'v1':-.4,'peer_z':.50,'expected':False},
 {'id':'near_miss_negative_z','v0':.4,'v1':-.4,'peer_z':-.50,'expected':False},
 {'id':'acquisition_contact','v0':.4,'v1':-.4,'acquisition':True,'expected':True},
 {'id':'wait_hit_by_peer','v0':0,'v1':-.6,'expected':True},
 {'id':'stop_before_obstacle','v0':0,'v1':0,'obstacle':True,'expected':False},
 {'id':'support_during_translation','v0':-.2,'v1':.2,'expected':False},
 {'id':'slow_head_on','v0':.25,'v1':-.25,'expected':True},
 {'id':'fast_head_on','v0':.5,'v1':-.5,'expected':True},
 {'id':'delayed_delivery','v0':-.2,'v1':.2,'expected':False,'response_delay':1.},
 {'id':'stale_delivery','v0':-.2,'v1':.2,'expected':False,'response_delay':2.,'stale_age':1.},
 {'id':'invalid_response_fallback','v0':-.2,'v1':.2,'expected':False,'invalid':True},
 {'id':'timed_out_response','v0':-.2,'v1':.2,'expected':False,'response_delay':9.,'deadline':1.},
 {'id':'delayed_acquisition_hit','v0':.4,'v1':-.4,'expected':True,'response_delay':2.,'acquisition':True},
 {'id':'simultaneous_divergence','v0':-.3,'v1':.3,'expected':False,'simultaneous':True},
 {'id':'command_without_motion','v0':0,'v1':0,'expected':False,'blocked_command':True},
 {'id':'overhead_contact_not_support','v0':0,'v1':0,'expected':True,'roof':True},
]

def run(output_dir):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    (out/'measurement_contract.json').write_text(json.dumps(CONTACT_CONTRACT,indent=2))
    (out/'prespecified_cases.json').write_text(json.dumps(CASES,indent=2))
    results=[];start=time.perf_counter()
    for case in CASES:
        w=World(case.get('obstacle',False),case.get('peer_z',0),case.get('roof',False))
        raw=[];events=[];initial=[np.array(r.translation) for r in w.robots];reported=False;estimated=initial[0].copy()
        for step in range(240):
            elapsed=w.sim.get_world_time()-w.origin
            v0=case['v0'];v1=case['v1']; vertical=.3 if case.get('roof') else 0
            dt=w.step([(v0,vertical,0),(v1,0,0)]);estimated[0]+=v0*dt
            contacts=contact_rows(w.sim,w.robots,{w.floor.object_id},case.get('acquisition',False))
            raw.append({'step':step,'time':w.sim.get_world_time()-w.origin,'contacts':contacts,
                'positions':[list(r.translation) for r in w.robots]})
            delay=case.get('response_delay',.5);deadline=case.get('deadline',5.)
            if not reported and elapsed>=min(delay,deadline):
                state='timeout' if delay>deadline else ('invalid' if case.get('invalid') else ('stale' if elapsed>case.get('stale_age',10) else 'delivered'))
                events.append({'capture_time':0.,'delivery_world_time':elapsed,'state':state,'fallback':state!='delivered'});reported=True
        forbidden=[c for r in raw for c in r['contacts'] if c['prohibited']]
        categories=sorted(set(c['category'] for c in forbidden)); observed=bool(forbidden)
        passed=observed==case['expected'] and (not case.get('category') or case['category'] in categories)
        motions=[float(np.linalg.norm(np.array(r.translation)-p)) for r,p in zip(w.robots,initial)]
        if case.get('simultaneous'):passed=passed and min(motions)>.5
        obs=w.sim.get_sensor_observations();rgb=np.ascontiguousarray(obs['rgb'][:,:,:3])
        frame=out/(case['id']+'.ppm');frame.write_bytes(b'P6\n160 120\n255\n'+rgb.tobytes())
        np.save(out/(case['id']+'_depth.npy'),obs['depth'])
        (out/(case['id']+'_trace.json')).write_text(json.dumps(raw))
        row={'id':case['id'],'passed':bool(passed),'expected_prohibited_contact':case['expected'],
            'observed_prohibited_contact':observed,'categories':categories,'support_records':sum(c['category']=='support' for r in raw for c in r['contacts']),
            'motion_m':motions,'pose_error_m':float(np.linalg.norm(estimated-np.array(w.robots[0].translation))),
            'events':events,'image_sha256':hashlib.sha256(frame.read_bytes()).hexdigest()}
        results.append(row);w.close()
        (out/'checkpoint.json').write_text(json.dumps({'completed':len(results),'expected':len(CASES),'results':results},indent=2))
        print(json.dumps(row),flush=True)
    replay=[]
    for trial in range(2):
        w=World();np.random.seed(17);random.seed(17);snap=w.snapshot()
        traces=[]
        for branch in range(2):
            w.restore(snap);trace=[]
            for _ in range(120):
                w.step([(-.2,0,0),(.2,0,0)])
                trace.append([list(r.translation) for r in w.robots])
            traces.append(trace)
        error=float(np.max(np.abs(np.array(traces[0])-np.array(traces[1]))))
        replay.append({'trial':trial,'max_position_error_m':error,'passed':error<=.005,
                       'scope':'same commands in settled support-only scene; solver internals not serialized'})
        (out/f'replay{trial}.json').write_text(json.dumps(traces));w.close()
    report={'stage':'E00','evidence_class':'actual_simulator_measurement_validation_not_efficacy',
        'cases':results,'replay':replay,'physical_cases_passed':sum(r['passed'] for r in results),
        'physical_cases_total':len(results),'measurement_passed':all(r['passed'] for r in results) and all(r['passed'] for r in replay),
        'wall_s':time.perf_counter()-start,'human_tests':'OUT_OF_SCOPE_NO_HUMAN_REPRESENTATION',
        'limitations':['Calibration fixture cases do not establish HSSD task efficacy','Replay guarantee limited to tested scope',
                       'Blocked-command case is deliberately unexecuted command, not navmesh impact evidence']}
    (out/'stage_report.json').write_text(json.dumps(report,indent=2));return report

if __name__=='__main__':
    import sys
    run(sys.argv[1])
