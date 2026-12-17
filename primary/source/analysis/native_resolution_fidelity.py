"""Native-resolution map/Fisher audit from recorded training frames, no pilot rollouts."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from adapters.gsplat_fisher import initialize,fit,render,fisher,eig,sensor_pose,OnlineGaussianMap
from adapters.baseline_objectives import risk_mask

def main(episode,output):
 episode=Path(episode);out=Path(output);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
 rows=[json.loads(l) for l in (episode/'prefix_policy.jsonl').read_text().splitlines() if '"robot"' in l]
 report={'execution_status':'RUNNING','scope':'recorded training RGB-D; map/render/Fisher fidelity and runtime, no comparative efficacy',
  'input_episode':str(episode),'resolution':[320,240],'max_splats':4096,'fit_iterations':80,'private_maps':[]}
 for robot in [0,1]:
  local=[r for r in rows if r['robot']==robot];selected=[local[i] for i in sorted(set([0,len(local)//2,len(local)-1]))]
  frames=[];sources=[]
  for row in selected:
   path=episode/row['image'];depthpath=path.with_name(path.stem+'_depth.npz')
   rgb=np.asarray(Image.open(path).convert('RGB'));depth=np.load(depthpath)['depth'];pose=sensor_pose(row['estimated_pose'],row['odometry'])
   frames.append((torch.tensor(rgb/255.,device='cuda',dtype=torch.float32),torch.tensor(depth,device='cuda'),pose))
   sources.append({'rgb':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'depth_sha256':hashlib.sha256(depthpath.read_bytes()).hexdigest(),'pose':pose.tolist()})
  start=time.monotonic();mapper=OnlineGaussianMap()
  for k,frame in enumerate(frames):mapper.update(np.uint8(frame[0].cpu().numpy()*255),frame[1].cpu().numpy(),frame[2],float(k),force=True)
  params=mapper.parameters;history=mapper.history
  torch.cuda.synchronize();fit_s=time.monotonic()-start
  with torch.no_grad():
   predicted,depth,alpha=render(params,frames[-1][2]);valid=(frames[-1][1]>.1)&(frames[-1][1]<8)&torch.isfinite(frames[-1][1])
   psnr=float(-10*torch.log10((predicted-frames[-1][0]).square().mean().clamp_min(1e-12)))
   rmse=float((depth[valid]/alpha[valid].clamp_min(.01)-frames[-1][1][valid]).square().mean().sqrt());coverage=float(alpha.mean())
   Image.fromarray(np.uint8(predicted.clamp(0,1).cpu().numpy()*255)).save(out/f'owner_{robot}_render.png')
  start=time.monotonic();prior=fisher(params,frames[-1][2],probes=64).detach();torch.cuda.synchronize();prior_s=time.monotonic()-start
  means=params[:,:3].detach().cpu().numpy();sigma=params[:,3:6].detach().exp().max(1).values.cpu().numpy()
  row=selected[-1];path=np.asarray([[p[0],0.,p[1]] for p in row['path']])
  if not len(path):path=np.asarray([[row['estimated_pose'][0],0.,row['estimated_pose'][1]]])
  mask=torch.tensor(risk_mask(path,means,sigma),device='cuda');sensitivity=[]
  for probes in [8,16,64]:
   scores=[];start=time.monotonic()
   for angle in [-np.pi/4,0.,np.pi/4]:
    pose=frames[-1][2].clone();c,s=np.cos(angle),np.sin(angle)
    rotation=torch.tensor([[c,0.,s],[0.,1.,0.],[-s,0.,c]],device='cuda',dtype=pose.dtype)
    pose[:3,:3]=rotation@pose[:3,:3]
    scores.append(float(eig(params,prior,pose,mask,probes=probes).detach()))
   torch.cuda.synchronize();sensitivity.append({'probes':probes,'scores':scores,'selected_index':int(np.argmax(scores)),'wall_s':time.monotonic()-start})
  reference=np.asarray(sensitivity[-1]['scores'])
  for item in sensitivity:item['relative_l2_to_64_probes']=float(np.linalg.norm(np.asarray(item['scores'])-reference)/max(np.linalg.norm(reference),1e-12))
  checkpoint=out/f'private_map_{robot}.pt';torch.save({'parameters':params.detach(),'prior_fisher':prior,'sensor_pose':frames[-1][2],'source_frames':sources},checkpoint)
  result={'robot':robot,'splats':len(params),'rgb_psnr_db':psnr,'depth_rmse_m':rmse,'coverage':coverage,'fit_s':fit_s,'prior64_s':prior_s,
   'fit_history':history,'fisher_sensitivity':sensitivity,'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'source_frames':sources}
  report['private_maps'].append(result);(out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(result),flush=True)
 report.update(execution_status='COMPLETE',comparative_ready=False,remaining=['physical common-harness integration','baseline adaptation review','prospective freeze'])
 (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({'execution_status':'COMPLETE','maps':2,'comparative_ready':False}),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
