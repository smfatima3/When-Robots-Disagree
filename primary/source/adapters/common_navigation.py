"""Sensor-only occupancy and common risk-weighted A*/velocity follower prototype.

No simulator object, true pose, navmesh, or contact label crosses this interface.
Development constants are not a frozen experimental operating point.
"""
import heapq
import math
import numpy as np

class SensorBelief:
    def __init__(self, anchor_xz, resolution=.1, cells=128):
        self.resolution = resolution
        self.origin = np.asarray(anchor_xz) - cells * resolution / 2
        self.log_odds = np.zeros((cells, cells), dtype=np.float32)
        self.lineage = []

    def cell(self, xz):
        return tuple(np.floor((np.asarray(xz)-self.origin)/self.resolution).astype(int))

    def valid(self, cell):
        return all(0 <= c < self.log_odds.shape[i] for i, c in enumerate(cell))

    def update(self, depth, estimated_xzyaw, source_robot, frame_hash, capture_time_s):
        x, z, yaw = estimated_xzyaw
        h, w = depth.shape
        focal = w/2  # 90-degree horizontal FOV
        start = self.cell((x,z))
        for v in range(h//3, h, 24):
            for u in range(0,w,16):
                d = float(depth[v,u])
                if not np.isfinite(d) or not .35 < d < 8: continue
                camera_x = (u-(w-1)/2)/focal*d
                height = 1.02-(v-(h-1)/2)/focal*d
                end = self.cell((x+math.cos(yaw)*camera_x-math.sin(yaw)*d,
                                 z-math.sin(yaw)*camera_x-math.cos(yaw)*d))
                n = max(abs(end[0]-start[0]), abs(end[1]-start[1]))
                if n == 0: continue
                for t in range(n):
                    c = (round(start[0]+(end[0]-start[0])*t/n), round(start[1]+(end[1]-start[1])*t/n))
                    if self.valid(c): self.log_odds[c] = max(-4,self.log_odds[c]-.08)
                if .12 < height < 1.7 and self.valid(end):
                    self.log_odds[end] = min(4,self.log_odds[end]+.8)
        self.lineage.append({'robot':source_robot,'frame_sha256':frame_hash,
                             'capture_time_s':capture_time_s,'estimated_pose':list(estimated_xzyaw)})

    def path(self, start_xz, goal_xz,goal_tolerance=0.):
        start, goal = self.cell(start_xz), self.cell(goal_xz)
        blocked = self.log_odds > 1.5
        inflated = blocked.copy()
        for dx in range(-3,4):
            for dz in range(-3,4):
                if dx*dx+dz*dz <= 9:
                    # Pad, do not wrap edges as np.roll would.
                    xs,xe=max(0,dx),min(blocked.shape[0],blocked.shape[0]+dx)
                    zs,ze=max(0,dz),min(blocked.shape[1],blocked.shape[1]+dz)
                    inflated[xs:xe,zs:ze] |= blocked[xs-dx:xe-dx,zs-dz:ze-dz]
        if not self.valid(start) or not self.valid(goal): return []
        goals={goal} if not inflated[goal] else set()
        if goal_tolerance>0:
            radius=int(math.ceil(goal_tolerance/self.resolution))+1
            for dx in range(-radius,radius+1):
                for dz in range(-radius,radius+1):
                    c=(goal[0]+dx,goal[1]+dz)
                    if self.valid(c) and not inflated[c] and np.linalg.norm(self.origin+(np.array(c)+.5)*self.resolution-np.asarray(goal_xz))<=goal_tolerance:goals.add(c)
        if not goals:return []
        queue=[(0,start)]; cost={start:0.}; parent={}; visited=set()
        while queue and len(visited)<12000:
            _,c=heapq.heappop(queue)
            if c in visited: continue
            visited.add(c)
            if c in goals:
                route=[c]
                while c!=start: c=parent[c]; route.append(c)
                return [self.origin+(np.array(p)+.5)*self.resolution for p in route[::-1]]
            for dx,dz in [(1,0),(-1,0),(0,1),(0,-1)]:
                nxt=(c[0]+dx,c[1]+dz)
                if not self.valid(nxt) or inflated[nxt]: continue
                # Unknown space retains a nonzero risk cost.
                risk=1/(1+math.exp(-float(self.log_odds[nxt])))
                nc=cost[c]+1+3*risk
                if nc<cost.get(nxt,float('inf')):
                    cost[nxt]=nc; parent[nxt]=c
                    heapq.heappush(queue,(nc+math.hypot(nxt[0]-goal[0],nxt[1]-goal[1]),nxt))
        return []

class CommonController:
    def __init__(self): self.previous_v=0.

    def command(self, estimated_xzyaw, path, dt):
        if len(path)<2: desired_v,omega=0.,0.
        else:
            x,z,yaw=estimated_xzyaw
            target=path[min(4,len(path)-1)]
            dx,dz=target[0]-x,target[1]-z
            err=(math.atan2(-dx,-dz)-yaw+math.pi)%(2*math.pi)-math.pi
            omega=float(np.clip(2*err,-.6,.6))
            desired_v=.25*max(0,1-abs(err)/.7)
        v=float(np.clip(desired_v,self.previous_v-.5*dt,self.previous_v+.5*dt))
        self.previous_v=v
        return v,omega

def dead_reckon(pose, command, dt):
    x,z,yaw=pose; v,w=command
    return np.array([x-v*math.sin(yaw)*dt,z-v*math.cos(yaw)*dt,yaw+w*dt])
