"""Frame-to-frame RGB-D PnP odometry. Only images, depth and prior pose enter."""
import math
import cv2
import numpy as np

class RGBDOdometry:
    def __init__(self):
        self.orb=cv2.ORB_create(nfeatures=1200);self.matcher=cv2.BFMatcher(cv2.NORM_HAMMING)
        self.previous=None
    def update(self,rgb,depth,predicted_pose):
        gray=cv2.cvtColor(rgb[:,:,:3],cv2.COLOR_RGB2GRAY);kp,desc=self.orb.detectAndCompute(gray,None)
        pose=np.array(predicted_pose,dtype=float);info={'valid':False,'inliers':0,'fallback':'command_prediction'}
        if self.previous is not None and desc is not None:
            oldkp,olddesc,olddepth,oldpose=self.previous
            if olddesc is not None:
                matched=self.matcher.knnMatch(olddesc,desc,k=2);h,w=depth.shape;f=w/2;cx=(w-1)/2;cy=(h-1)/2
                points=[];pixels=[]
                for pair in matched:
                    if len(pair)!=2 or pair[0].distance>=.7*pair[1].distance:continue
                    m=pair[0];u,v=oldkp[m.queryIdx].pt;z=float(olddepth[min(h-1,int(v)),min(w-1,int(u))])
                    if not np.isfinite(z) or not .35<z<8:continue
                    points.append([(u-cx)*z/f,(v-cy)*z/f,z]);pixels.append(kp[m.trainIdx].pt)
                if len(points)>=12:
                    camera=np.array([[f,0,cx],[0,f,cy],[0,0,1.]],dtype=np.float64)
                    ok,rvec,tvec,inliers=cv2.solvePnPRansac(np.array(points,dtype=np.float32),np.array(pixels,dtype=np.float32),camera,None,
                        iterationsCount=100,reprojectionError=2.,confidence=.999,flags=cv2.SOLVEPNP_ITERATIVE)
                    if ok and inliers is not None and len(inliers)>=10:
                        R=cv2.Rodrigues(rvec)[0];delta=-R.T@tvec[:,0];forward=R.T[:,2];yaw=oldpose[2]
                        x=oldpose[0]+math.cos(yaw)*delta[0]-math.sin(yaw)*delta[2]
                        z=oldpose[1]-math.sin(yaw)*delta[0]-math.cos(yaw)*delta[2]
                        wx=math.cos(yaw)*forward[0]-math.sin(yaw)*forward[2];wz=-math.sin(yaw)*forward[0]-math.cos(yaw)*forward[2]
                        angle=math.atan2(-wx,-wz);da=(angle-yaw+math.pi)%(2*math.pi)-math.pi
                        if np.linalg.norm(delta)<.3 and abs(da)<.35:
                            pose=np.array([x,z,yaw+da]);info={'valid':True,'inliers':int(len(inliers)),'matches':len(points),'fallback':None}
        self.previous=(kp,desc,depth.copy(),pose.copy())
        return pose,info

def audit_saved_episode(folder):
    """Evaluator-only audit; truth never enters the odometry update."""
    import json
    from pathlib import Path
    from PIL import Image
    folder=Path(folder);task=json.loads((folder/'evaluator_task.json').read_text())
    rows=[json.loads(l) for l in (folder/'policy.jsonl').open() if '"robot"' in l]
    truth=[json.loads(l) for l in (folder/'evaluator.jsonl').open()]
    output=[]
    for robot in range(len(task['initial'])):
        odom=RGBDOdometry();pose=np.array([task['initial'][robot][0],task['initial'][robot][2],task['yaws'][robot]])
        previous_t=0.;previous_command=(0.,0.)
        for row in rows:
            if row.get('robot')!=robot:continue
            dt=row['t']-previous_t;v,w=previous_command;pose+=np.array([-v*math.sin(pose[2])*dt,-v*math.cos(pose[2])*dt,w*dt])
            image=np.array(Image.open(folder/row['image']).convert('RGB'));depth=np.load(folder/(Path(row['image']).stem+'_depth.npy'))
            pose,info=odom.update(image,depth,pose)
            gt=min(truth,key=lambda r:abs(r['t']-row['t']))['true_positions'][robot]
            output.append({'t':row['t'],'robot':robot,'pose':pose.tolist(),'error_m':float(np.linalg.norm(pose[:2]-np.array(gt)[[0,2]])),**info})
            previous_t=row['t'];previous_command=row['command']
    return output
