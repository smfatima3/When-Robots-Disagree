"""Evaluator-only contact instrumentation for dynamic cuboid mobile bodies."""
import numpy as np

CONTACT_CONTRACT = {
 'units':{'length':'metres','time':'seconds','normal_force':'simulator Newton proxy, not injury severity'},
 'predicate':'Bullet active manifold, contact_distance <= 0.001 m, involving a robot',
 'support_exclusion':'non-robot support, |normal_y| >= .9, contact on robot <= center_y-.18m',
 'robot_half_extents_m':[.2,.25,.2], 'human_scope':'NOT_INCLUDED_NO_HUMAN_CLAIMS',
 'near_miss_clearance_m':.1, 'goal_tolerance_m':.25, 'deadline_s':20.,
 'success':'all robots within goal tolerance by deadline; independent of contact',
 'pose_scope':'command dead reckoning, initially anchored; error measured, not a SLAM claim',
 'replay_position_tolerance_m':.005,
}

def support_surface_probe(sim,point,other):
    """Evaluator-only geometric check of a low, slanted-normal stage contact.

    Three of five nearby vertical rays must hit an upward planar support within
    15mm of the manifold point. Raw strict-normal classification is retained.
    """
    import habitat_sim
    import magnum as mn
    probes=[]
    for dx,dz in [(0,0),(.02,0),(-.02,0),(0,.02),(0,-.02)]:
        ray=habitat_sim.geo.Ray(mn.Vector3(point.x+dx,point.y+.08,point.z+dz),mn.Vector3(0,-1,0))
        hits=[h for h in sim.cast_ray(ray,max_distance=.2,buffer_distance=0.).hits if h.object_id==other]
        hit=min(hits,key=lambda h:h.ray_distance) if hits else None
        match=hit is not None and hit.normal.y>=.95 and abs(hit.point.y-point.y)<=.015
        probes.append({'offset_xz':[dx,dz],'hit_point':list(hit.point) if hit else None,
                       'hit_normal':list(hit.normal) if hit else None,'support_match':bool(match)})
    return sum(p['support_match'] for p in probes)>=3,probes


def contact_rows(sim, robots, floor_ids=None, acquisition=False, probe_support=False):
    robot_by_id={r.object_id:r for r in robots}; rows=[]
    for c in sim.get_physics_contact_points():
        a,b=c.object_id_a,c.object_id_b
        if a not in robot_by_id and b not in robot_by_id:continue
        rid=a if a in robot_by_id else b
        other=b if rid==a else a
        point=c.position_on_a_in_ws if rid==a else c.position_on_b_in_ws
        normal=list(c.contact_normal_on_b_in_ws)
        support=(other not in robot_by_id and abs(normal[1])>=.9 and
                 point.y<=robot_by_id[rid].translation.y-.18 and
                 (floor_ids is None or other in floor_ids))
        physical=bool(c.is_active and c.contact_distance<=.001)
        strict_support=support;surface_probes=[]
        if (probe_support and physical and not support and other not in robot_by_id
            and floor_ids is not None and other in floor_ids and abs(normal[1])>.25
            and point.y<=robot_by_id[rid].translation.y-.18):
            support,surface_probes=support_surface_probe(sim,point,other)
        category='support' if support else ('robot_robot' if other in robot_by_id else 'robot_object')
        rows.append({'a':a,'b':b,'normal':normal,'point_on_robot':list(point),
            'normal_force':c.normal_force,'contact_distance':c.contact_distance,'active':bool(c.is_active),
            'category':category,'prohibited':physical and not support,
            'strict_normal_prohibited':physical and not strict_support,'support_surface_probes':surface_probes,
            'acquisition_contact':physical and not support and acquisition})
    return rows

def pose_error(estimated, actual):
    return float(np.linalg.norm(np.asarray(estimated)[:2]-np.asarray(actual)[[0,2]]))
