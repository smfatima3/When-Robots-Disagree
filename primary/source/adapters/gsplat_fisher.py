"""CUDA RGB-D rasterization and rendered Fisher at the actual sensor resolution.

Pinned gsplat 1.5.3, classic alpha compositing, accumulated RGB+D. Source API:
https://docs.gsplat.studio/versions/1.5.3/apis/rasterization.html
The mathematical objective is unchanged from gaussian_fisher.py.
"""
import numpy as np
import torch
from gsplat import rasterization
from .gaussian_fisher import camera as planar_camera

def camera(pose):
    if pose.ndim==2:return pose[:3,:3],pose[:3,3]
    return planar_camera(pose)

def render(parameters,pose,width=320,height=240):
    rotation,position=camera(pose);view=torch.eye(4,device=parameters.device,dtype=parameters.dtype)
    view[:3,:3]=rotation.T;view[:3,3]=-rotation.T@position
    intrinsic=torch.tensor([[width/2,0,(width-1)/2],[0,width/2,(height-1)/2],[0,0,1]],device=parameters.device,dtype=parameters.dtype)
    colors,alpha,_=rasterization(means=parameters[:,:3].contiguous(),quats=parameters[:,6:10].contiguous(),
       scales=parameters[:,3:6].clamp(-6.,0.).exp().contiguous(),opacities=parameters[:,10].sigmoid().contiguous(),
       colors=parameters[:,11:14].sigmoid().contiguous(),viewmats=view[None],Ks=intrinsic[None],width=width,height=height,
       near_plane=.1,far_plane=8.,eps2d=.3,packed=False,render_mode='RGB+D',rasterize_mode='classic')
    return colors[0,:,:,:3],colors[0,:,:,3],alpha[0,:,:,0]

def render_vector(parameters,pose,width=320,height=240):
    rgb,depth,_=render(parameters,pose,width,height)
    return torch.cat([rgb.flatten(),.1*depth.flatten()])

def fisher(parameters,pose,probes=16,seed=17,width=320,height=240):
    parameters=parameters if parameters.requires_grad else parameters.detach().requires_grad_(True)
    output=render_vector(parameters,pose,width,height);generator=torch.Generator(device=parameters.device).manual_seed(seed)
    diagonal=torch.zeros_like(parameters)
    for _ in range(probes):
        signs=torch.randint(0,2,output.shape,device=parameters.device,generator=generator,dtype=torch.int32).to(output.dtype)*2-1
        derivative=torch.autograd.grad(output,parameters,grad_outputs=signs,retain_graph=True)[0]
        diagonal+=derivative.square()
    return diagonal/probes

def initialize(rgb,depth,pose,max_splats=4096,device='cuda'):
    h,w=depth.shape;v,u=np.mgrid[2:h:4,2:w:4];d=depth[v,u]
    valid=np.isfinite(d)&(d>.25)&(d<8);u,v,d=u[valid],v[valid],d[valid]
    if not len(d):raise ValueError('No RGB-D samples for Gaussian initialization')
    choice=np.linspace(0,len(d)-1,min(max_splats,len(d)),dtype=int);u,v,d=u[choice],v[choice],d[choice]
    points=torch.tensor(np.stack([(u-(w-1)/2)*d/(w/2),(v-(h-1)/2)*d/(w/2),d],1),device=device,dtype=torch.float32)
    pose=torch.as_tensor(pose,device=device,dtype=torch.float32);rotation,position=camera(pose)
    parameters=torch.zeros(len(d),14,device=device);parameters[:,:3]=points@rotation.T+position
    parameters[:,3:6]=torch.tensor(np.log(np.clip(d/(w/2)*2.5,.01,.15)),device=device)[:,None]
    parameters[:,6]=1.;parameters[:,10]=0.
    colors=torch.tensor(rgb[v,u,:3]/255.,device=device,dtype=torch.float32).clamp(.001,.999)
    parameters[:,11:14]=torch.logit(colors)
    return torch.nn.Parameter(parameters)

def fit(parameters,frames,iterations=80,width=320,height=240):
    optimizer=torch.optim.Adam([parameters],lr=.005);history=[]
    for iteration in range(iterations):
        target_rgb,target_depth,pose=frames[iteration%len(frames)]
        optimizer.zero_grad();rgb,depth,alpha=render(parameters,pose,width,height)
        valid=torch.isfinite(target_depth)&(target_depth>.1)&(target_depth<8)
        # RGB remains alpha composited; sensor depth is conditional on a hit.
        # Penalize missing coverage separately instead of pulling distant means
        # toward the camera to compensate for low accumulated opacity.
        expected_depth=depth/alpha.clamp_min(.01)
        loss=(rgb-target_rgb).abs().mean()+.1*(expected_depth[valid]-target_depth[valid]).abs().mean()+.1*(1-alpha[valid]).mean()
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite map fitting loss')
        loss.backward();optimizer.step()
        with torch.no_grad():parameters[:,3:6].clamp_(-6.,0.);parameters[:,10:].clamp_(-8.,8.)
        if iteration%10==0 or iteration==iterations-1:history.append({'iteration':iteration,'loss':float(loss.detach()),'coverage':float(alpha.mean().detach())})
    return history

def eig(parameters,prior,pose,mask,weights=None,probes=16):
    information=fisher(parameters,pose,probes=probes)
    if weights is None:weights=torch.ones(len(parameters),device=parameters.device)
    return ((information/(prior+.01))*mask[:,None]*weights[:,None]).sum()

def sensor_pose(estimated_pose,odometry,device='cuda'):
    rotation=np.asarray(odometry['estimated_camera_world_rotation']);body=np.array([estimated_pose[0],odometry['estimated_body_height'],estimated_pose[1]])
    transform=np.eye(4);transform[:3,:3]=rotation;transform[:3,3]=body+rotation@np.array([0.,-.75,0.])
    return torch.tensor(transform,device=device,dtype=torch.float32)

class OnlineGaussianMap:
    """Private RGB-D keyframes with bounded insertion, no simulator geometry."""
    def __init__(self,max_splats=8192):
        self.parameters=None;self.frames=[];self.max_splats=max_splats;self.last_t=-1e9
        self.prior_fisher=None;self.history=[]
    def update(self,rgb,depth,pose,t,force=False):
        if not force and t-self.last_t<1.:return None
        frame=(torch.as_tensor(rgb/255.,dtype=torch.float32,device='cuda'),
               torch.as_tensor(depth,dtype=torch.float32,device='cuda'),pose)
        new=initialize(rgb,depth,pose,max_splats=3072).detach()
        if self.parameters is not None:
            with torch.no_grad():
                _,_,coverage=render(self.parameters,pose)
                # Retain real sensor samples in poorly represented image areas.
                R,p=camera(pose);points=(new[:,:3]-p)@R;z=points[:,2].clamp_min(.1)
                u=(points[:,0]/z*160+159.5).round().long().clamp(0,319);v=(points[:,1]/z*160+119.5).round().long().clamp(0,239)
                new=new[coverage[v,u]<.75]
                available=self.max_splats-len(self.parameters)
                if len(new)>available:new=new[torch.linspace(0,len(new)-1,max(0,available),device='cuda').long()]
                new=torch.cat([self.parameters.detach(),new],0)
        self.parameters=torch.nn.Parameter(new);self.frames.append(frame);self.frames=self.frames[-6:]
        result=fit(self.parameters,self.frames,iterations=120 if len(self.frames)==1 else 60)
        self.prior_fisher=sum(fisher(self.parameters,f[2],probes=16).detach() for f in self.frames)
        self.last_t=t;self.history.append({'t':t,'splats':len(new),'fit':result})
        return self.history[-1]
