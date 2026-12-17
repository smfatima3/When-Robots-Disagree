"""Bidirectional RGB-D feature geometry with depth-consistent rigid RANSAC."""
import math
import numpy as np
from .rgbd_icp import RGBDHybrid
from .rgbd_se3 import FLIP,OFFSET

def rigid(a,b):
    ca,cb=a.mean(0),b.mean(0);u,_,vt=np.linalg.svd((a-ca).T@(b-cb))
    rotation=vt.T@u.T
    if np.linalg.det(rotation)<0:vt[-1]*=-1;rotation=vt.T@u.T
    return rotation,cb-rotation@ca

def point(kp,depth):
    u,v=kp.pt;h,w=depth.shape;x,y=int(u),int(v)
    if not 1<=x<w-1 or not 1<=y<h-1:return None
    patch=depth[y-1:y+2,x-1:x+2];valid=patch[np.isfinite(patch)&(patch>.3)&(patch<6)]
    if len(valid)<9 or valid.max()-valid.min()>.05:return None
    d=float(np.median(valid));return np.array([(u-(w-1)/2)*d/(w/2),(v-(h-1)/2)*d/(w/2),d])

class RGBDGeometry(RGBDHybrid):
    def update(self,rgb,depth,predicted_pose):
        old=self.previous;pose,info=super().update(rgb,depth,predicted_pose)
        if old is None:return pose,info
        oldkp,olddesc,olddepth,oldR,oldcamera,_=old;kp,desc=self.previous[:2]
        if olddesc is None or desc is None:return pose,info
        a=[];b=[]
        for pair in self.matcher.knnMatch(olddesc,desc,k=2):
            if len(pair)!=2 or pair[0].distance>=.7*pair[1].distance:continue
            m=pair[0];p=point(oldkp[m.queryIdx],olddepth);q=point(kp[m.trainIdx],depth)
            if p is not None and q is not None:a.append(p);b.append(q)
        if len(a)<12:return pose,info
        a,b=np.asarray(a),np.asarray(b);rng=np.random.default_rng(17);best=np.zeros(len(a),dtype=bool)
        for _ in range(80):
            idx=rng.choice(len(a),3,replace=False);R,t=rigid(a[idx],b[idx])
            inliers=np.linalg.norm(a@R.T+t-b,axis=1)<.025
            if inliers.sum()>best.sum():best=inliers
        if best.sum()<10 or best.mean()<.4:return pose,info
        R,t=rigid(a[best],b[best]);delta=-R.T@t
        angle=math.acos(float(np.clip((np.trace(R)-1)/2,-1,1)))
        if np.linalg.norm(delta)>.3 or angle>.35:return pose,info
        currentR=oldR@R.T;camera=oldcamera+oldR@delta;body=camera-currentR@FLIP@OFFSET
        pose=np.array([body[0],body[2],math.atan2(-currentR[0,2],-currentR[2,2])])
        self.previous=(kp,desc,depth.copy(),currentR.copy(),camera.copy(),pose.copy())
        info.update(valid=True,localization_available=True,fallback=None,method='two_depth_rigid_RANSAC',inliers=int(best.sum()),
            matches=len(a),depth_ransac_rmse_m=float(np.sqrt(np.mean((a[best]@R.T+t-b[best])**2))),
            estimated_camera_world_rotation=currentR.tolist(),estimated_body_height=float(body[1]))
        return pose,info
