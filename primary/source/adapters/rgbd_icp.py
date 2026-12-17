"""RGB-D odometry with geometric fallback when feature PnP is unavailable.

Point-to-plane ICP uses only consecutive depth maps. No commanded translation
is accepted as measured motion. Degenerate registration retains the previous
pose and explicitly marks localization unavailable for the common controller.
"""
import math
import numpy as np
import cv2
from scipy.spatial import cKDTree
from .rgbd_se3 import RGBDSE3,FLIP,OFFSET

def cloud(depth,stride=6):
    h,w=depth.shape;v,u=np.mgrid[0:h,0:w];d=depth.astype(float);f=w/2
    points=np.stack([(u-(w-1)/2)*d/f,(v-(h-1)/2)*d/f,d],axis=-1)
    dx=np.roll(points,-1,axis=1)-np.roll(points,1,axis=1)
    dy=np.roll(points,-1,axis=0)-np.roll(points,1,axis=0)
    normal=np.cross(dx,dy);length=np.linalg.norm(normal,axis=-1)
    valid=np.isfinite(points).all(-1)&(d>.3)&(d<6)&(length>1e-6)
    valid[:2]=False;valid[-2:]=False;valid[:,:2]=False;valid[:,-2:]=False
    # Exclude discontinuities where a local normal does not describe one surface.
    valid&=(np.linalg.norm(dx,axis=-1)<.15)&(np.linalg.norm(dy,axis=-1)<.15)
    normal=normal/np.maximum(length[:,:,None],1e-8)
    sample=valid[::stride,::stride]
    return points[::stride,::stride][sample],normal[::stride,::stride][sample]

def register(previous,current):
    source,_=cloud(previous);target,normals=cloud(current)
    info={'method':'depth_point_to_plane_ICP','valid':False,'points':[len(source),len(target)]}
    if min(len(source),len(target))<80:return None,None,info
    tree=cKDTree(target);rotation=np.eye(3);translation=np.zeros(3)
    for _ in range(12):
        transformed=source@rotation.T+translation
        distance,index=tree.query(transformed,workers=1);keep=distance<.15
        if keep.sum()<80:return None,None,info
        p=transformed[keep];q=target[index[keep]];n=normals[index[keep]]
        residual=np.einsum('ij,ij->i',q-p,n);robust=np.abs(residual)<.05
        p,q,n,residual=p[robust],q[robust],n[robust],residual[robust]
        if len(p)<80:return None,None,info
        A=np.c_[np.cross(p,n),n];delta,_,rank,singular=np.linalg.lstsq(A,residual,rcond=1e-3)
        info.update(inliers=len(p),rank=int(rank),median_plane_error_m=float(np.median(np.abs(residual))),
                    condition=float(singular[0]/max(singular[-1],1e-12)))
        if rank<5:return None,None,info
        angle=np.linalg.norm(delta[:3]);shift=np.linalg.norm(delta[3:])
        if angle>.15 or shift>.2:return None,None,info
        incremental=cv2.Rodrigues(delta[:3])[0]
        rotation=incremental@rotation;translation=incremental@translation+delta[3:]
        if angle<1e-5 and shift<1e-5:break
    info['valid']=bool(info['median_plane_error_m']<.025 and info['inliers']/len(source)>.35 and np.linalg.norm(translation)<.25)
    return rotation,translation,info

class RGBDHybrid(RGBDSE3):
    def update(self,rgb,depth,predicted_pose):
        previous=self.previous
        pose,info=super().update(rgb,depth,predicted_pose)
        if previous is None:info['localization_available']=True;return pose,info
        if info['valid']:info['localization_available']=True;return pose,info
        rotation,translation,icp=register(previous[2],depth)
        kp,desc,_,_,_,_=self.previous
        oldR,oldcamera,oldpose=previous[3:]
        if icp['valid']:
            R=oldR@rotation.T;camera=oldcamera+oldR@(-rotation.T@translation)
            info.update(valid=True,fallback='depth_ICP',localization_available=True,icp=icp)
        else:
            R=oldR.copy();camera=oldcamera.copy()
            info.update(valid=False,fallback='retain_last_measured_pose_stop',localization_available=False,icp=icp)
        body=camera-R@FLIP@OFFSET;pose=np.array([body[0],body[2],math.atan2(-R[0,2],-R[2,2])])
        self.previous=(kp,desc,depth.copy(),R.copy(),camera.copy(),pose.copy())
        info['estimated_camera_world_rotation']=R.tolist();info['estimated_body_height']=float(body[1])
        return pose,info

def audit(folder,include_geometry=False):
    import json
    from pathlib import Path
    from PIL import Image
    from .common_navigation import dead_reckon
    folder=Path(folder);task=json.loads((folder/'evaluator_task.json').read_text())
    policy=[json.loads(l) for l in (folder/'policy.jsonl').read_text().splitlines() if '"robot"' in l]
    truth=[json.loads(l) for l in (folder/'evaluator.jsonl').read_text().splitlines()]
    output={};methods=[('SE3_command_fallback',RGBDSE3),('SE3_ICP_or_unavailable',RGBDHybrid)]
    if include_geometry:
        from .rgbd_geometry import RGBDGeometry
        methods.append(('two_depth_geometry',RGBDGeometry))
    for name,cls in methods:
        errors=[];unavailable=0;fallbacks=0
        for robot in [0,1]:
            odom=cls();p=task['nominal_anchors'][robot];pose=np.array([p[0],p[2],task['yaws'][robot]])
            old_t=0.;command=(0.,0.);cv2.setRNGSeed(3000)
            for row in policy:
                if row['robot']!=robot:continue
                pose=dead_reckon(pose,command,row['t']-old_t)
                rgb=np.array(Image.open(folder/row['image']));depth=np.load(folder/(Path(row['image']).stem+'_depth.npz'))['depth']
                pose,info=odom.update(rgb,depth,pose)
                actual=min(truth,key=lambda r:abs(r['t']-row['t']))['true_positions'][robot]
                errors.append(float(np.linalg.norm(pose[:2]-np.array(actual)[[0,2]])))
                unavailable+=not info.get('localization_available',True);fallbacks+=info.get('fallback')=='depth_ICP'
                old_t=row['t'];command=row['command']
        output[name]={'frames':len(errors),'p95_m':float(np.quantile(errors,.95)),'max_m':max(errors),
                      'median_m':float(np.median(errors)),'unavailable_frames':unavailable,'ICP_frames':fallbacks}
    return {'episode':str(folder),'scope':'offline fixed RGB-D audit, not rerun physical trajectories','results':output}

if __name__=='__main__':
    import json,sys
    from pathlib import Path
    results=[]
    for p in sys.argv[2:]:
        results.append(audit(p,include_geometry=True));Path(sys.argv[1]).write_text(json.dumps(results,indent=2));print(json.dumps(results[-1]),flush=True)
