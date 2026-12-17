"""Sensor-only B6/B7 adapter components. Comparative integration is still gated.

B6 retains private RGB-D Gaussian maps, rendered Fisher, trajectory masks,
grid-distance weighting, and C-ADMM. B7 uses rendered Fisher (rather than the
official example's visibility proxy), hard AVaR safety, and two soft perception
constraints. These functions alone are not a completed physical experiment.
"""
import heapq,math,time
import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.special import softmax
from .gsplat_fisher import eig
from .baseline_objectives import risk_mask,avar_clearance,smooth_safety_margin,safety_perception_qp
from analysis.b6_yaw_grid import solve

def sensor_view(view,template=None,initial_view=None,device='cuda'):
    if template is None:return torch.as_tensor(view,device=device,dtype=torch.float32)
    pose=torch.as_tensor(template,device=device,dtype=torch.float32).clone()
    initial=np.asarray(initial_view);delta=float(view[3]-initial[3]);c,s=np.cos(delta),np.sin(delta)
    rotation=torch.tensor([[c,0,s],[0,1,0],[-s,0,c]],device=device,dtype=pose.dtype)
    pose[:3,:3]=rotation@pose[:3,:3];pose[0,3]+=float(view[0]-initial[0]);pose[2,3]+=float(view[2]-initial[2])
    return pose

def graph_weights(grid,origin,position,means,resolution=.1,gamma1=1.,gamma2=1.):
    """Eq.13, four-neighbour free/unknown grid distance; occupied endpoint on boundary.

    Unknown cells remain traversable for distance computation, matching the
    common planner's unknown-space convention. Occupied endpoints receive the
    shortest adjacent free-cell distance plus the final cell edge. No truth map.
    """
    occupied=np.asarray(grid)>1.5;shape=occupied.shape
    cell=lambda p:tuple(np.floor((np.asarray(p)-origin)/resolution).astype(int))
    valid=lambda c:0<=c[0]<shape[0] and 0<=c[1]<shape[1]
    start=cell(position);distance=np.full(shape,np.inf)
    if not valid(start):return np.zeros(len(means))
    distance[start]=0.;queue=[(0.,start)]
    while queue:
        cost,c=heapq.heappop(queue)
        if cost!=distance[c]:continue
        for delta in [(1,0),(-1,0),(0,1),(0,-1)]:
            neighbor=(c[0]+delta[0],c[1]+delta[1])
            if not valid(neighbor) or occupied[neighbor]:continue
            candidate=cost+resolution
            if candidate<distance[neighbor]:distance[neighbor]=candidate;heapq.heappush(queue,(candidate,neighbor))
    result=[]
    for mean in means:
        c=cell(mean[[0,2]]);value=np.inf
        if valid(c):
            value=distance[c]
            for dx,dz in [(1,0),(-1,0),(0,1),(0,-1)]:
                neighbor=(c[0]+dx,c[1]+dz)
                if valid(neighbor):value=min(value,distance[neighbor]+resolution)
        result.append(gamma1*np.exp(-gamma2*value))
    return np.asarray(result)

def private_nbv(owners,viewpoints,paths,yaw_points=17,probes=16,rho=.2,sensor_transforms=None):
    """Each owner evaluates its own map; only scalar curves/consensus are combined.

    `owners` contains local parameters, prior Fisher and sensor occupancy grids.
    Position is fixed at the current navigable waypoint; orientation is optimized.
    The physical harness must rotate the selected body and charge all elapsed time.
    """
    start=time.monotonic();count=len(viewpoints);angles=np.linspace(-np.pi/4,np.pi/4,yaw_points)
    table=np.zeros((len(owners),count,yaw_points));contexts=[]
    for owner_index,owner in enumerate(owners):
        parameters=owner['parameters'];prior=owner['prior_fisher'];device=parameters.device
        means=parameters[:,:3].detach().cpu().numpy();sigma=parameters[:,3:6].detach().exp().max(1).values.cpu().numpy()
        local=[]
        for robot,view in enumerate(viewpoints):
            path=np.asarray(paths[robot])
            if not len(path):path=np.asarray([[view[0],0.,view[2]]])
            mask=torch.tensor(risk_mask(path,means,sigma),device=device)
            weights=torch.tensor(graph_weights(owner['grid'],owner['origin'],np.asarray(view)[[0,2]],means),device=device,dtype=parameters.dtype)
            local.append((mask,weights))
            for j,angle in enumerate(angles):
                candidate=np.asarray(view).copy();candidate[3]+=float(angle)
                pose=sensor_view(candidate,None if sensor_transforms is None else sensor_transforms[robot],view,device)
                table[owner_index,robot,j]=float(eig(parameters,prior,pose,mask,weights,probes=probes).detach())
        contexts.append(local)
    curves=[[CubicSpline(angles,table[o,d],bc_type='natural') for d in range(count)] for o in range(len(owners))]
    initial=np.asarray([v[3] for v in viewpoints]);result=solve(curves,np.zeros(count),rho,angles)
    relative=np.asarray(result['selected_best_feasible_yaw'])
    # Common finite query set: quantization is part of the adaptation and audited.
    relative=np.asarray([angles[[0,len(angles)//2,-1]][np.argmin(abs(angles[[0,len(angles)//2,-1]]-a))] for a in relative])
    selected=initial+relative
    def actual(yaws):
        total=0.
        for o,owner in enumerate(owners):
            for robot,view in enumerate(viewpoints):
                candidate=np.asarray(view).copy();candidate[3]=float(yaws[robot])
                pose=sensor_view(candidate,None if sensor_transforms is None else sensor_transforms[robot],view,owner['parameters'].device)
                mask,weights=contexts[o][robot]
                total+=float(eig(owner['parameters'],owner['prior_fisher'],pose,mask,weights,probes=probes).detach())
        return total
    before=actual(initial);after=actual(selected);fallback=None
    if after<before:selected=initial;after=before;fallback='direct_render_did_not_verify_interpolated_gain'
    central=sum(float(table[:,d,[0,yaw_points//2,-1]].sum(0).max()) for d in range(count))
    return {'selected_yaws':selected.tolist(),'relative_yaws':(selected-initial).tolist(),'initial_eig':before,'selected_eig':after,'fallback':fallback,
            'centralized_common_grid_reference':central,'relative_gap_to_grid_reference':(central-after)/max(abs(central),1e-8),
            'solver':result,'wall_s':time.monotonic()-start,'private_scalar_scores':table.tolist(),
            'adaptation':'common fixed-waypoint +/-45 degree yaw set; bounded C-ADMM and quantization; native-resolution bounded splats, degree-zero color, Rademacher Fisher'}

def fisher_cbf(owner,view,planned_path,reference,probes=16,sensor_transform=None):
    """Planar unicycle Eq.2 with source native negative-margin clamp.

    No formal safety claim applies with approximate maps, delayed estimates,
    sampled physics, or model mismatch. A failed solve returns the common stop.
    """
    start=time.monotonic();parameters=owner['parameters'];prior=owner['prior_fisher'];device=parameters.device
    means=parameters[:,:3].detach().cpu().numpy();sigma=parameters[:,3:6].detach().exp().max(1).values.cpu().numpy()
    # Sensor map height is relative to the initial body center. Body occupies +/- .25m.
    body_height=owner.get('body_height',0.)
    body=(means[:,1]>body_height-.25)&(means[:,1]<body_height+.25)&(parameters[:,10].detach().sigmoid().cpu().numpy()>.05)
    position=np.array([view[0],body_height,view[2]]);heading=np.array([-np.sin(view[3]),-np.cos(view[3])]);heading_derivative=np.array([-np.cos(view[3]),np.sin(view[3])])
    if body.any():
        selected=means[body];rhos=avar_clearance(position,selected,sigma[body])-.3
        hs=smooth_safety_margin(rhos);delta=position-selected;directions=delta/np.maximum(np.linalg.norm(delta,axis=1,keepdims=True),1e-8)
        gradient=(softmax(-20*rhos)[:,None]*directions).sum(0)[[0,2]]
    else:hs=8.;gradient=np.zeros(2)
    path=np.asarray(planned_path)
    if not len(path):path=np.asarray([position])
    mask=torch.tensor(risk_mask(path,means,sigma,r_min=0.),device=device)
    def information(p):
        pose=sensor_view(p,sensor_transform,view,device)
        return float(eig(parameters,prior,pose,mask,probes=probes).detach())
    base=np.asarray(view,dtype=float);partials=[]
    for dimension,epsilon in [(0,.05),(2,.05),(3,.05)]:
        plus=base.copy();minus=base.copy();plus[dimension]+=epsilon;minus[dimension]-=epsilon
        partials.append((information(plus)-information(minus))/(2*epsilon))
    spatial=np.asarray(partials[:2]);magnitude=float(np.linalg.norm(spatial));direction=spatial/max(magnitude,1e-12)
    # Intrinsic heading derivative defines a tangent ascent vector on the unit circle.
    angular=heading_derivative*np.sign(partials[2]) if abs(partials[2])>1e-10 else np.zeros(2)
    hpi=float(heading@direction-np.cos(np.pi/3)) if magnitude>1e-10 else 0.
    heta=float(heading@angular)
    P=np.array([[0.,heading_derivative@direction],[0.,heading_derivative@angular]])
    q=np.array([-(1+np.exp(-magnitude))*hpi,-.6*heta])
    result=safety_perception_qp(reference,[[float(gradient@heading),0.]],[-np.sqrt(max(hs,0.))],P,q,[(0.,.25),(-.6,.6)],weights=(.01,.01))
    return {'command':result['control'].tolist() if result['feasible'] else [0.,0.], 'feasible':result['feasible'],
      'slacks':result['slack'].tolist(),'safety_margin':hs,'spatial_barrier':hpi,'angular_barrier':heta,
      'fisher_derivatives':partials,'wall_s':time.monotonic()-start,'solver_message':result['message'],
      'scope':'model-based physical-harness adapter component; runtime/response integration pending'}
