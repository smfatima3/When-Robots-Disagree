"""Real recorded training RGB-D -> private 3DGS -> Fisher -> yaw C-ADMM.

This runs the source objective in its map/view-selection domain, not a physical
comparison. The Habitat B6 adapter is not considered complete by this report.
"""
import json,sys,time,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from adapters.gaussian_fisher import initialize,fit,fisher,eig,render
from adapters.baseline_objectives import risk_mask,consensus_admm

def main(episode,out,resume=None):
    episode=Path(episode);out=Path(out);out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    rows=[json.loads(l) for l in (episode/'policy.jsonl').read_text().splitlines() if '"robot"' in l]
    maps=[];source=[]
    for robot in [0,1]:
        chosen=[r for r in rows if r['robot']==robot][:4];frames=[];parameters=None
        for row in chosen:
            rgb=np.array(Image.open(episode/row['image']).convert('RGB'))
            depth=np.load(episode/(Path(row['image']).stem+'_depth.npz'))['depth']
            x,z,yaw=row['estimated_pose'];pose=torch.tensor([x,.75,z,yaw],device='cuda',dtype=torch.float32)
            if parameters is None:parameters=initialize(rgb,depth,pose,max_splats=256)
            target_rgb=torch.tensor(np.array(Image.fromarray(rgb).resize((32,24)))/255.,device='cuda',dtype=torch.float32)
            target_depth=torch.tensor(np.array(Image.fromarray(depth).resize((32,24),Image.Resampling.NEAREST)),device='cuda')
            frames.append((target_rgb,target_depth,pose));source.append({'robot':robot,'image':row['image'],'sha256':row['image_sha256'],'estimated_pose':row['estimated_pose']})
        if resume:
            checkpoint=torch.load(Path(resume)/f'private_map_{robot}.pt',map_location='cuda',weights_only=True)
            parameters=torch.nn.Parameter(checkpoint['parameters']);prior=checkpoint['prior_fisher']
            history={'reused_from':str(Path(resume)/f'private_map_{robot}.pt'),'reason':'mapping and prior Fisher completed before numerical optimizer failure'}
        else:
            history=fit(parameters,frames,iterations=80)
            prior=sum(fisher(parameters,p,probes=16).detach() for _,_,p in frames)
        torch.save({'parameters':parameters.detach(),'prior_fisher':prior},out/f'private_map_{robot}.pt')
        (out/f'mapping_{robot}.json').write_text(json.dumps(history,indent=2))
        rgb,depth,coverage=render(parameters,frames[-1][2])
        Image.fromarray((rgb.detach().cpu().numpy().clip(0,1)*255).astype('uint8')).resize((320,240)).save(out/f'reconstruction_{robot}.png')
        maps.append((parameters,prior,frames[-1][2]))
    poses=[m[2].detach().cpu().numpy() for m in maps];initial=np.array([p[3] for p in poses])
    masks=[]
    for parameters,prior,pose in maps:
        means=parameters[:,:3].detach().cpu().numpy();sigma=parameters[:,3:6].detach().exp().max(1).values.cpu().numpy()
        local=[]
        for robot in [0,1]:
            row=[r for r in rows if r['robot']==robot][3]
            path=np.array([[p[0],0.,p[1]] for p in row['path']])
            if not len(path):path=np.array([[poses[robot][0],0.,poses[robot][2]]])
            local.append(torch.tensor(risk_mask(path,means,sigma),device='cuda'))
        masks.append(local)
    payload=[0];calls=[0]
    def owner_objective(owner):
        params,prior,_=maps[owner]
        def evaluate(yaws):
            value=0.
            for robot in [0,1]:
                p=torch.tensor(poses[robot],device='cuda');p[3]=float(yaws[robot])
                value+=float(eig(params,prior,p,masks[owner][robot],probes=8).detach())
            payload[0]+=8*(len(yaws)+1);calls[0]+=1
            return value
        return evaluate
    objectives=[owner_objective(i) for i in [0,1]]
    before=sum(f(initial) for f in objectives)
    # Objective normalization changes the conditioning, not its maximizer.
    scale=max(1.,abs(before));normalized=[lambda x,f=f:f(x)/scale for f in objectives]
    result=consensus_admm(normalized,initial,[(-np.pi,np.pi)]*2,rho=.2,max_iterations=12,tolerance=1e-3,solver='Powell')
    after=sum(f(result['viewpoints']) for f in objectives)
    torch.cuda.synchronize()
    summary={'execution_status':'COMPLETE','scientific_conclusion':'INCONCLUSIVE','source':'https://arxiv.org/html/2606.04158v1',
      'episode':str(episode),'input_boundary':'RGB-D and estimated policy poses/paths only; no evaluator files read',
      'objective_before':before,'objective_after':after,'yaw_initial':initial.tolist(),'yaw_result':result['viewpoints'].tolist(),
      'admm_converged':result['converged'],'admm_history':result['history'],'scalar_view_payload_bytes':payload[0],
      'objective_calls':calls[0],'wall_s':time.monotonic()-start,'source_frames':source,
      'local_solver':'Powell; same local augmented-Lagrangian objective; fixed deterministic Fisher probes',
      'mapping_checkpoint_reused':resume,
      'fidelity_pending':['Fisher approximation convergence','graph-distance proximity weights',
      'native objective comparison to centralized yaw optimization','full Habitat actuation and timing integration'],
      'comparative_B6_ready':False}
    (out/'report.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2],sys.argv[3] if len(sys.argv)>3 else None)
