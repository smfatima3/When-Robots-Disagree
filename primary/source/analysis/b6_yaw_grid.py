"""Resolve nonconvex yaw optimization on the same saved real-RGBD maps.

Local map owners tabulate their own rendered-Fisher objective. C-ADMM uses
only local copies and duals; centralized objective is an offline reference.
No image/map parameters are used as exchanged consensus messages.
"""
import json,sys,time
from pathlib import Path
import numpy as np
import torch
from scipy.interpolate import CubicSpline
from adapters.gaussian_fisher import eig
from adapters.baseline_objectives import risk_mask

def solve(curves,initial,rho,angles,max_iter=400,tolerance=1e-3):
    owners=len(curves);dimensions=len(initial);z=initial.copy();x=np.tile(z,(owners,1));u=np.zeros_like(x)
    dense=np.linspace(float(angles[0]),float(angles[-1]),4097);history=[]
    def value(yaw):return float(sum(curves[o][d](yaw[d]) for o in range(owners) for d in range(dimensions)))
    best=z.copy();best_value=value(z);scale=max(1,abs(best_value))
    for iteration in range(max_iter):
        for owner in range(owners):
            for d in range(dimensions):
                augmented=-curves[owner][d](dense)/scale+rho/2*(dense-z[d]+u[owner,d])**2
                x[owner,d]=dense[np.argmin(augmented)]
        previous=z.copy();z=np.clip(np.mean(x+u,axis=0),angles[0],angles[-1]);u+=x-z
        primal=float(np.linalg.norm(x-z));dual=float(rho*np.linalg.norm(z-previous));score=value(z)
        if score>best_value:best_value=score;best=z.copy()
        history.append({'iteration':iteration,'primal':primal,'dual':dual,'objective':score,'yaw':z.tolist()})
        if max(primal,dual)<tolerance:break
    return {'rho':rho,'converged':max(primal,dual)<tolerance,'iterations':iteration+1,'last_yaw':z.tolist(),
            'selected_best_feasible_yaw':best.tolist(),'selected_objective':best_value,'history':history,
            'consensus_bytes':(iteration+1)*owners*dimensions*8}

def main(episode,checkpoint,out):
    start=time.monotonic();episode=Path(episode);checkpoint=Path(checkpoint);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    rows=[json.loads(l) for l in (episode/'policy.jsonl').read_text().splitlines() if '"robot"' in l]
    inputs=[next(r for r in rows if r['robot']==robot and r['t']>=.5) for robot in [0,1]]
    poses=[np.array([r['estimated_pose'][0],.75,r['estimated_pose'][1],r['estimated_pose'][2]],dtype=np.float32) for r in inputs]
    initial=np.array([p[3] for p in poses]);angles=np.linspace(-np.pi,np.pi,65);tables=np.zeros((2,2,len(angles)))
    maps=[];masks=[]
    for owner in [0,1]:
        data=torch.load(checkpoint/f'private_map_{owner}.pt',map_location='cuda',weights_only=True)
        params=torch.nn.Parameter(data['parameters']);prior=data['prior_fisher'];maps.append((params,prior))
        means=params[:,:3].detach().cpu().numpy();sigma=params[:,3:6].detach().exp().max(1).values.cpu().numpy();local_masks=[]
        for robot,row in enumerate(inputs):
            path=np.array([[p[0],0.,p[1]] for p in row['path']])
            if not len(path):path=np.array([[poses[robot][0],0.,poses[robot][2]]])
            mask=torch.tensor(risk_mask(path,means,sigma),device='cuda');local_masks.append(mask)
            for j,angle in enumerate(angles):
                pose=torch.tensor(poses[robot],device='cuda');pose[3]=float(angle)
                tables[owner,robot,j]=float(eig(params,prior,pose,mask,probes=16).detach())
            # Periodic endpoint equality is imposed only within floating-point roundoff.
            tables[owner,robot,-1]=tables[owner,robot,0]
            np.save(out/'local_fisher_yaw_scores.npy',tables)
            print(json.dumps({'owner':owner,'robot_view':robot,'angles_completed':len(angles)}),flush=True)
        masks.append(local_masks)
    curves=[[CubicSpline(angles,tables[o,d],bc_type='periodic') for d in range(2)] for o in range(2)]
    candidates=[solve(curves,initial,rho,angles) for rho in [.2,1.,5.]]
    selected=max(candidates,key=lambda r:r['selected_objective']);yaw=np.array(selected['selected_best_feasible_yaw'])
    def exact_score(values):
        total=0.
        for owner,(params,prior) in enumerate(maps):
            for robot in [0,1]:
                pose=torch.tensor(poses[robot],device='cuda');pose[3]=float(values[robot])
                total+=float(eig(params,prior,pose,masks[owner][robot],probes=16).detach())
        return total
    before=exact_score(initial);after=exact_score(yaw)
    if after<before:
        yaw=initial.copy();after=before;fallback='retain initial feasible viewpoint: direct Fisher did not verify interpolation improvement'
    else:fallback=None
    central=np.array([angles[np.argmax(tables[:,d,:].sum(0))] for d in [0,1]])
    central_score=exact_score(central)
    report={'execution_status':'COMPLETE','scientific_conclusion':'INCONCLUSIVE','source':'https://arxiv.org/html/2606.04158v1',
       'input_episode':str(episode),'checkpoint':str(checkpoint),'private_owners':2,'rendered_fisher_probes':16,'yaw_grid_points':65,
       'objective_initial':before,'objective_selected':after,'centralized_grid_reference':central_score,
       'relative_gap_to_grid_reference':(central_score-after)/max(abs(central_score),1e-8),'selected_yaw':yaw.tolist(),
       'selected_rho':selected['rho'],'admm_converged':selected['converged'],'interpolation_fallback':fallback,
       'wall_s':time.monotonic()-start,'native_tuning_budget':'three prespecified rho values on one training example',
       'solver_runs':candidates,'comparative_B6_ready':False,
       'remaining':['graph-distance weights','approximation sensitivity','physical actuation and inference-time integration','common calibrated fusion']}
    (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='solver_runs'}),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
