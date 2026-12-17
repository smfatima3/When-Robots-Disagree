"""Development RGB-D PnP odometry retaining full camera rotation/translation.

The previous planar approximation discards pitch/roll and the rotating camera
lever arm. This variant subtracts the fixed body-to-camera offset after PnP.
No simulator poses or contact labels enter the estimator.
"""
import math
import cv2
import numpy as np

def yaw_matrix(angle):
    c,s=math.cos(angle),math.sin(angle)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])

FLIP=np.diag([1.,-1.,-1.]);OFFSET=np.array([0.,.75,0.])

class RGBDSE3:
    def __init__(self):
        self.orb=cv2.ORB_create(nfeatures=1200);self.matcher=cv2.BFMatcher(cv2.NORM_HAMMING)
        self.previous=None

    def update(self,rgb,depth,predicted_pose):
        gray=cv2.cvtColor(rgb[:,:,:3],cv2.COLOR_RGB2GRAY);kp,desc=self.orb.detectAndCompute(gray,None)
        x,z,yaw=map(float,predicted_pose);info={'valid':False,'inliers':0,'fallback':'command_prediction'}
        Rwc=yaw_matrix(yaw)@FLIP;camera=np.array([x,0.,z])+Rwc@FLIP@OFFSET
        if self.previous is not None:
            oldkp,olddesc,olddepth,oldR,oldcamera,oldpose=self.previous
            delta_yaw=(yaw-oldpose[2]+math.pi)%(2*math.pi)-math.pi
            Rwc=yaw_matrix(delta_yaw)@oldR
            oldbody=oldcamera-oldR@FLIP@OFFSET
            camera=np.array([x,oldbody[1],z])+Rwc@FLIP@OFFSET
            if olddesc is not None and desc is not None:
                h,w=depth.shape;f=w/2;cx=(w-1)/2;cy=(h-1)/2;points=[];pixels=[]
                for pair in self.matcher.knnMatch(olddesc,desc,k=2):
                    if len(pair)!=2 or pair[0].distance>=.7*pair[1].distance:continue
                    m=pair[0];u,v=oldkp[m.queryIdx].pt;d=float(olddepth[min(h-1,int(v)),min(w-1,int(u))])
                    if not np.isfinite(d) or not .35<d<8:continue
                    points.append([(u-cx)*d/f,(v-cy)*d/f,d]);pixels.append(kp[m.trainIdx].pt)
                if len(points)>=12:
                    intrinsic=np.array([[f,0,cx],[0,f,cy],[0,0,1.]],dtype=np.float64)
                    ok,rvec,tvec,inliers=cv2.solvePnPRansac(np.array(points,dtype=np.float32),np.array(pixels,dtype=np.float32),intrinsic,None,
                        iterationsCount=100,reprojectionError=2.,confidence=.999,flags=cv2.SOLVEPNP_ITERATIVE)
                    if ok and inliers is not None and len(inliers)>=10:
                        rotation=cv2.Rodrigues(rvec)[0];delta=-rotation.T@tvec[:,0]
                        candidate_R=oldR@rotation.T;candidate_camera=oldcamera+oldR@delta
                        candidate_yaw=math.atan2(-candidate_R[0,2],-candidate_R[2,2])
                        dyaw=(candidate_yaw-oldpose[2]+math.pi)%(2*math.pi)-math.pi
                        if np.linalg.norm(delta)<.3 and abs(dyaw)<.35:
                            Rwc=candidate_R;camera=candidate_camera
                            info={'valid':True,'inliers':int(len(inliers)),'matches':len(points),'fallback':None}
        body=camera-Rwc@FLIP@OFFSET
        pose=np.array([body[0],body[2],math.atan2(-Rwc[0,2],-Rwc[2,2])])
        self.previous=(kp,desc,depth.copy(),Rwc.copy(),camera.copy(),pose.copy())
        info['estimated_camera_world_rotation']=Rwc.tolist();info['estimated_body_height']=float(body[1])
        return pose,info

def compare_episode(folder):
    import json
    from pathlib import Path
    from PIL import Image
    from .rgbd_odometry import RGBDOdometry
    from .common_navigation import dead_reckon
    folder=Path(folder);task=json.loads((folder/'evaluator_task.json').read_text())
    policy=[json.loads(l) for l in (folder/'policy.jsonl').read_text().splitlines() if '"robot"' in l]
    truth=[json.loads(l) for l in (folder/'evaluator.jsonl').read_text().splitlines()]
    errors={'planar':[],'se3':[]};valid={'planar':0,'se3':0}
    for name,cls in [('planar',RGBDOdometry),('se3',RGBDSE3)]:
        for robot in range(len(task['initial'])):
            cv2.setRNGSeed(17);odom=cls();pose=np.array([task['initial'][robot][0],task['initial'][robot][2],task['yaws'][robot]])
            previous_t=0.;command=(0.,0.)
            for row in policy:
                if row.get('robot')!=robot:continue
                pose=dead_reckon(pose,command,row['t']-previous_t)
                rgb=np.array(Image.open(folder/row['image']).convert('RGB'));depth=np.load(folder/(Path(row['image']).stem+'_depth.npy'))
                pose,info=odom.update(rgb,depth,pose)
                actual=min(truth,key=lambda r:abs(r['t']-row['t']))['true_positions'][robot]
                errors[name].append(float(np.linalg.norm(pose[:2]-np.asarray(actual)[[0,2]])));valid[name]+=info['valid']
                command=row['command'];previous_t=row['t']
    return {'episode':folder.name,'scope':'offline localization audit of fixed recorded images, not new simulator trajectories',
            'opencv':cv2.__version__,'results':{k:{'frames':len(v),'valid_fraction':valid[k]/len(v),'p95_error_m':float(np.quantile(v,.95)),
                'max_error_m':max(v),'median_error_m':float(np.median(v))} for k,v in errors.items()}}

if __name__=='__main__':
    import sys,json
    print(json.dumps([compare_episode(p) for p in sys.argv[1:]],indent=2))
