"""RGB-D occupancy in the actual mobile-body height band; no evaluator inputs."""
import numpy as np
from .common_navigation import SensorBelief

class BodyBandBelief(SensorBelief):
    def __init__(self,anchor):super().__init__(np.floor(np.asarray(anchor)/.1)*.1)

    def update_body_band(self,depth,pose,info,robot,frame_hash,t):
        # SE3 camera rotation maps OpenCV camera rays to initially registered world.
        R=np.asarray(info['estimated_camera_world_rotation']);height=info['estimated_body_height']
        body=np.array([pose[0],height,pose[1]])
        camera=body+R@np.array([0.,-.75,0.]);h,w=depth.shape;f=w/2
        # Initial body center is .27m above its support plane; odometry maintains relative height.
        floor=-.27
        for v in range(0,h,12):
            for u in range(0,w,12):
                d=float(depth[v,u])
                if not np.isfinite(d) or not .2<d<8:continue
                ray=R@np.array([(u-(w-1)/2)*d/f,(v-(h-1)/2)*d/f,d])
                end=camera+ray
                count=max(1,int(np.linalg.norm(ray[[0,2]])/.08))
                points=camera+np.arange(count)[:,None]/count*ray
                relevant=points[(points[:,1]-floor>.05)&(points[:,1]-floor<.55)]
                for point in relevant:
                    c=self.cell(point[[0,2]])
                    if self.valid(c):
                        self.log_odds[c]=max(-4,self.log_odds[c]-.08)
                        if hasattr(self,'observation_times'):self.observation_times[c]=t
                c=self.cell(end[[0,2]])
                if .05<end[1]-floor<.55 and self.valid(c):
                    self.log_odds[c]=min(4,self.log_odds[c]+.8)
                    if hasattr(self,'observation_times'):self.observation_times[c]=t
        self.lineage.append({'robot':robot,'frame_sha256':frame_hash,'capture_time_s':t,'estimated_pose':pose.tolist()})

def aligned(source,target):
    result=np.zeros_like(target.log_odds);shift=np.rint((source.origin-target.origin)/target.resolution).astype(int)
    n,m=result.shape;dx,dz=map(int,shift)
    xs,xe=max(0,dx),min(n,n+dx);zs,ze=max(0,dz),min(m,m+dz)
    if xs<xe and zs<ze:result[xs:xe,zs:ze]=source.log_odds[xs-dx:xe-dx,zs-dz:ze-dz]
    return result
