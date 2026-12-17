"""Differentiable anisotropic RGB-D Gaussian splatting and diagonal Fisher.

Source equations: arXiv:2606.04158v1, Eqs.1-5. This is a development
implementation; quantitative baseline fidelity is recorded separately.
Degree-zero color, perspective covariance projection, sorted alpha compositing.
Fisher uses reproducible Rademacher VJP probes (unbiased diagonal J'J estimate),
with an exact small-output option for numerical/reference fidelity assessment.
"""
import math
import numpy as np
import torch

def camera(pose):
    x,y,z,yaw=pose.unbind();c,s=torch.cos(yaw),torch.sin(yaw);zero=x*0;one=zero+1
    rotation=torch.stack([c,zero,-s,zero,-one,zero,-s,zero,-c]).reshape(3,3)
    return rotation,torch.stack([x,y,z])

def covariance(parameters):
    q=parameters[:,6:10];q=q/q.norm(dim=1,keepdim=True).clamp_min(1e-8)
    w,x,y,z=q.unbind(1)
    rotation=torch.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
      2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
      2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],dim=1).reshape(-1,3,3)
    scales=parameters[:,3:6].clamp(-6.,0.).exp()
    return rotation@torch.diag_embed(scales.square())@rotation.transpose(1,2)

def render(parameters,pose,width=32,height=24):
    R,position=camera(pose);p=(parameters[:,:3]-position)@R
    depth=p[:,2];safe_depth=depth.clamp_min(.05);focal=width/2
    mean=torch.stack([p[:,0]/safe_depth*focal+(width-1)/2,p[:,1]/safe_depth*focal+(height-1)/2],dim=1)
    zero=depth*0
    J=torch.stack([focal/safe_depth,zero,-focal*p[:,0]/safe_depth.square(),zero,focal/safe_depth,-focal*p[:,1]/safe_depth.square()],dim=1).reshape(-1,2,3)
    cov_camera=R.T[None]@covariance(parameters)@R[None]
    cov_image=J@cov_camera@J.transpose(1,2)+.3*torch.eye(2,device=p.device)[None]
    inv=torch.linalg.inv(cov_image)
    yy,xx=torch.meshgrid(torch.arange(height,device=p.device),torch.arange(width,device=p.device),indexing='ij')
    pixels=torch.stack([xx,yy],dim=-1).to(p.dtype)
    delta=pixels[None]-mean[:,None,None]
    power=torch.einsum('nhwi,nij,nhwj->nhw',delta,inv,delta)
    alpha=(parameters[:,10].sigmoid()[:,None,None]*torch.exp(-.5*power)).clamp(max=.99)
    alpha=alpha*((depth>.1)&(depth<8))[:,None,None]
    order=torch.argsort(depth);alpha=alpha[order]
    trans=torch.cumprod(torch.cat([torch.ones_like(alpha[:1]),1-alpha+1e-8],dim=0),dim=0)[:-1]
    weight=alpha*trans
    rgb=torch.einsum('nhw,nc->hwc',weight,parameters[order,11:14].sigmoid())
    rendered_depth=torch.einsum('nhw,n->hw',weight,depth[order])
    coverage=weight.sum(0)
    return rgb,rendered_depth,coverage

def render_vector(parameters,pose,width=32,height=24):
    rgb,depth,_=render(parameters,pose,width,height)
    return torch.cat([rgb.flatten(),.1*depth.flatten()])

def fisher(parameters,pose,probes=8,seed=17,width=32,height=24,create_graph=False,exact=False):
    parameters=parameters if parameters.requires_grad else parameters.detach().requires_grad_(True)
    if exact:
        jac=torch.autograd.functional.jacobian(lambda p:render_vector(p,pose,width,height),parameters,vectorize=True,create_graph=create_graph)
        return jac.square().sum(0)
    output=render_vector(parameters,pose,width,height);generator=torch.Generator(device=parameters.device).manual_seed(seed)
    terms=[]
    for _ in range(probes):
        sign=torch.randint(0,2,output.shape,device=output.device,generator=generator).to(output.dtype)*2-1
        derivative=torch.autograd.grad(output,parameters,grad_outputs=sign,create_graph=create_graph,retain_graph=True)[0]
        terms.append(derivative.square())
    return torch.stack(terms).mean(0)

def initialize(rgb,depth,pose,max_splats=256,device='cuda'):
    h,w=depth.shape;yy,xx=np.meshgrid(np.arange(4,h,8),np.arange(4,w,8),indexing='ij');d=depth[yy,xx]
    valid=np.isfinite(d)&(d>.25)&(d<6);xx,yy,d=xx[valid],yy[valid],d[valid]
    if not len(d):raise ValueError('No RGB-D Gaussian initialization points')
    choice=np.linspace(0,len(d)-1,min(max_splats,len(d)),dtype=int);xx,yy,d=xx[choice],yy[choice],d[choice]
    p=torch.tensor(np.stack([(xx-(w-1)/2)*d/(w/2),(yy-(h-1)/2)*d/(w/2),d],axis=1),device=device,dtype=torch.float32)
    pose=torch.as_tensor(pose,device=device,dtype=torch.float32);R,pos=camera(pose);means=p@R.T+pos
    params=torch.zeros((len(d),14),device=device);params[:,:3]=means
    params[:,3:6]=torch.tensor(np.log(np.clip(d/(w/2)*5,.015,.15)),device=device)[:,None]
    params[:,6]=1.;params[:,10]=0.
    color=torch.tensor(rgb[yy,xx,:3]/255.,device=device,dtype=torch.float32).clamp(.001,.999)
    params[:,11:14]=torch.logit(color)
    return torch.nn.Parameter(params)

def fit(parameters,frames,iterations=60,width=32,height=24):
    optimizer=torch.optim.Adam([parameters],lr=.005);history=[]
    for step in range(iterations):
        rgb,depth,pose=frames[step%len(frames)]
        optimizer.zero_grad();prediction,pred_depth,coverage=render(parameters,pose,width,height)
        valid=(depth>.1)&(depth<8)&torch.isfinite(depth)
        loss=(prediction-rgb).abs().mean()+.1*(pred_depth[valid]-depth[valid]).abs().mean()
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite Gaussian map loss')
        loss.backward();optimizer.step()
        with torch.no_grad():parameters[:,3:6].clamp_(-6.,0.);parameters[:,10:].clamp_(-8.,8.)
        history.append({'iteration':step,'rgbd_l1':float(loss.detach()),'coverage_mean':float(coverage.detach().mean())})
    return history

def eig(parameters,prior,pose,mask,weights=None,probes=8,create_graph=False):
    information=fisher(parameters,pose,probes=probes,create_graph=create_graph)
    weight=torch.ones(len(parameters),device=parameters.device) if weights is None else weights
    return ((information/(prior+.01))*mask[:,None]*weight[:,None]).sum()
