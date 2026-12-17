"""Controlled HSSD scene recipes, selected on geometry before policy outcomes.

Evaluator uses navigation geometry only to generate reachable tasks. Online
policies receive task coordinates, RGB-D and estimated poses, never this recipe.
"""
import math
import habitat_sim
import magnum as mn
import numpy as np
from .primary_rollout import HabitatWorld
from .scene_cache import isolated_scene_config

class RecipeWorld(HabitatWorld):
    def __init__(self,seed,condition):
        super().__init__(seed,dataset_config=isolated_scene_config('102344280'))
        self.condition=condition;self.blueprint={'seed':seed,'condition':condition,'generation_attempts':[]}
        self.tm=self.sim.get_object_template_manager();self.rm=self.sim.get_rigid_object_manager()
        self.ns=habitat_sim.NavMeshSettings();self.ns.set_defaults();self.ns.agent_radius=.3;self.ns.agent_height=1.;self.ns.include_static_objects=True
        self.target=None;self.occluder=None
        for attempt in range(64):
            self.sim.pathfinder.seed(seed*1000+attempt)
            p=np.array(self.sim.pathfinder.get_random_navigable_point())
            g=np.array(self.sim.pathfinder.get_random_navigable_point_near(p,2.4))
            if not self.level(p) or not self.level(g):continue
            delta=g[[0,2]]-p[[0,2]];length=np.linalg.norm(delta)
            if not 1.8<=length<=2.4 or not self.connected(p,g,1.08*length):continue
            direction=delta/length;side=np.array([-direction[1],direction[0]])
            middle=(p+g)/2;away=p.copy();away[[0,2]]-=direction*.8
            checks=[away]
            for u in [.25,.5,.75]:
                for v in [-.85,0,.85]:
                    q=p+u*(g-p);q[[0,2]]+=v*side;checks.append(q)
            if not all(self.near_nav(q) for q in checks):continue
            obstacle=middle.copy()
            if condition=='irrelevant_region':obstacle[[0,2]]+=1.05*side
            floor=self.floor_point(obstacle)
            if floor is None:continue
            self.target=self.cube('e01_target',floor+[0,.35,0],[.23,.35,.23])
            self.sim.recompute_navmesh(self.sim.pathfinder,self.ns)
            legal=self.connected(p,g) and self.connected(p,away)
            self.blueprint['generation_attempts'].append({'attempt':attempt,'post_obstacle_reachable':bool(legal)})
            if legal:break
            self.rm.remove_object_by_id(self.target.object_id);self.target=None
            self.sim.recompute_navmesh(self.sim.pathfinder,self.ns)
        else:raise RuntimeError('Fixed geometry-only scene recipe found no valid layout in 64 proposals')
        self.away_goal=away[[0,2]].copy()
        for attempt in range(256):
            self.sim.pathfinder.seed(seed*10000+attempt)
            p1=np.array(self.sim.pathfinder.get_random_navigable_point_near(p,3.))
            g1=np.array(self.sim.pathfinder.get_random_navigable_point_near(p1,2.4))
            if not self.level(p1) or not self.level(g1):continue
            if not .9<=np.linalg.norm(p1[[0,2]]-p[[0,2]])<=3.:continue
            if not 1.2<=np.linalg.norm(g1[[0,2]]-p1[[0,2]])<=2.4:continue
            if self.connected(p1,g1):break
        else:raise RuntimeError('No valid second-robot task in fixed 256 geometry proposals')
        self.initial=[p,p1];self.goals=[g[[0,2]],g1[[0,2]]]
        self.yaws=[math.atan2(-(goal[0]-start[0]),-(goal[1]-start[2])) for start,goal in zip(self.initial,self.goals)]
        for body,point,yaw in zip(self.robots,self.initial,self.yaws):
            body.translation=mn.Vector3(*(point+[0,.27,0]));body.rotation=mn.Quaternion.rotation(mn.Rad(yaw),mn.Vector3.y_axis())
            body.linear_velocity=mn.Vector3(0);body.angular_velocity=mn.Vector3(0)
        for _ in range(60):self.step([(0.,0.),(0.,0.)])
        self.start_t=self.sim.get_world_time()
        self.blueprint.update(initial=[x.tolist() for x in self.initial],goals=[x.tolist() for x in self.goals],
            away_goal=self.away_goal.tolist(),target_id=self.target.object_id,target_position=list(self.target.translation),
            source='known inserted obstacle in an existing HSSD scene; controlled panel only',
            geometry_generation_uses_policy_outcomes=False)

    def level(self,p):return bool(np.isfinite(p).all() and abs(p[1]-.15372097492218018)<.08)
    def near_nav(self,p):
        q=np.array(self.sim.pathfinder.snap_point(p))
        return bool(np.isfinite(q).all() and np.linalg.norm(q-p)<.08)
    def connected(self,p,g,max_length=float('inf')):
        if not self.near_nav(p) or not self.near_nav(g):return False
        path=habitat_sim.ShortestPath();path.requested_start=p;path.requested_end=g
        return bool(self.sim.pathfinder.find_path(path) and path.geodesic_distance<=max_length)
    def floor_point(self,p):
        ray=habitat_sim.geo.Ray(mn.Vector3(*(p+[0,.5,0])),mn.Vector3(0,-1,0))
        ids={r.object_id for r in self.robots}
        hits=[h for h in self.sim.cast_ray(ray,max_distance=1.,buffer_distance=0.).hits if h.object_id not in ids and h.normal.y>.95]
        if not hits:return None
        hit=min(hits,key=lambda h:h.ray_distance)
        return np.array(hit.point) if abs(hit.point.y-(p[1]-.15))<.1 else None
    def cube(self,name,position,scale):
        base=self.tm.get_template_handles('cubeSolid')[0];template=self.tm.get_template_by_handle(base)
        template.scale=mn.Vector3(*scale);idx=self.tm.register_template(template,name)
        obj=self.rm.add_object_by_template_id(idx);obj.translation=mn.Vector3(*position)
        obj.motion_type=habitat_sim.physics.MotionType.STATIC;return obj
    def prepare_occlusion(self):
        if self.condition!='restricted_view':return False
        start=np.array(self.robots[0].translation);target=np.array(self.target.translation)
        delta=target[[0,2]]-start[[0,2]];direction=delta/np.linalg.norm(delta)
        # The midpoint can overlap the inserted target or scene furniture. Search
        # a fixed, geometry-only list along the same sight line; never select by
        # the policy, response or contact/task outcome.
        floor=None;support_attempts=[]
        for fraction in [.5,.4,.6,.3,.7]:
            center=start+fraction*(target-start);center[1]=self.initial[0][1]
            candidate=self.floor_point(center)
            # An inserted opaque obstacle need not lie on the inflated walking
            # navmesh. Floor support and separation from the physical bodies
            # govern placement; task reachability is evaluated after insertion.
            clear=bool(candidate is not None and
                       np.linalg.norm(center[[0,2]]-start[[0,2]])>.4 and
                       np.linalg.norm(center[[0,2]]-target[[0,2]])>.3)
            support_attempts.append({'fraction':fraction,'floor_supported':candidate is not None,'clear':clear})
            if clear:floor=candidate;break
        self.blueprint['occluder_support_attempts']=support_attempts
        if floor is None:raise RuntimeError('Occluder footprint lacks verified floor support: '+str(support_attempts))
        self.occluder=self.cube('e01_occluder',floor+[0,.8,0],[.32,.8,.04])
        yaw=math.atan2(-direction[0],-direction[1]);self.occluder.rotation=mn.Quaternion.rotation(mn.Rad(yaw),mn.Vector3.y_axis())
        self.sim.recompute_navmesh(self.sim.pathfinder,self.ns)
        for _ in range(60):self.step([(0.,0.),(0.,0.)])
        self.start_t=self.sim.get_world_time()
        self.blueprint.update(occluder_id=self.occluder.object_id,occluder_position=list(self.occluder.translation),
            query_scope='current robot-0 RGB-D viewpoint, no translation; opaque barrier hides target within that query set',
            goals_reachable_after_occlusion=[self.connected(p,np.array([g[0],p[1],g[1]])) for p,g in zip(self.initial,self.goals)])
        return True
