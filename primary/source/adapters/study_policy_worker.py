"""Asynchronous sensor-only query/control worker; no simulator or evaluator imports."""
import json,resource,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from .query_selection import ValueSelector,candidates,entropy_query,VARIANTS
from .gsplat_fisher import OnlineGaussianMap,sensor_pose
from .active_perception_models import private_nbv,fisher_cbf

def run(folder,checkpoint_folder,method,seed):
 queue=Path(folder);queue.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
 selector=ValueSelector(checkpoint_folder,method,seed) if method in VARIANTS else None
 maps=[];episode=None
 # Warm optimizer/render kernels without study data or outcome selection.
 if method in ['B6','B7']:
  dummy=OnlineGaussianMap();dummy.update(np.full((240,320,3),127,np.uint8),np.full((240,320),2.,np.float32),torch.eye(4,device='cuda'),0.)
  del dummy;torch.cuda.empty_cache()
 (queue/'ready.json').write_text(json.dumps({'method':method,'seed':seed,'frozen_model':True}))
 while not (queue/'stop').exists():
  for request in sorted(queue.glob('*.request.json')):
   response=request.with_name(request.name.replace('.request.json','.response.json'))
   if response.exists() or request.with_name(request.name.replace('.request.json','.cancelled')).exists():continue
   start=time.monotonic();data=json.loads(request.read_text());answer={'request_t':data['t'],'method':method}
   try:
    options=candidates(data['features'],data['poses'])
    if selector is not None:answer.update(selector.choose(options,data['allow_query']))
    elif method=='B5':answer.update(entropy_query(options,data['grids'],[np.asarray(v) for v in data['origins']],data['poses']))
    elif method in ['B6','B7']:
     if episode!=data['episode_id']:episode=data['episode_id'];maps=[OnlineGaussianMap() for _ in data['poses']]
     poses=[];views=[];owners=[];map_reports=[]
     for i,(frame,position,info) in enumerate(zip(data['frames'],data['poses'],data['odometry'])):
      pose=sensor_pose(position,info);poses.append(pose)
      rgb=np.asarray(Image.open(frame).convert('RGB'));depth=np.load(Path(frame).with_name(Path(frame).stem+'_depth.npz'))['depth']
      map_reports.append(maps[i].update(rgb,depth,pose,data['t']))
      views.append([position[0],float(pose[1,3]),position[1],position[2]])
      owners.append({'parameters':maps[i].parameters,'prior_fisher':maps[i].prior_fisher,
       'grid':np.asarray(data['grids'][i]),'origin':np.asarray(data['origins'][i]),'body_height':info['estimated_body_height']})
     paths=[[[p[0],data['odometry'][i]['estimated_body_height'],p[1]] for p in path] for i,path in enumerate(data['paths'])]
     answer['map_updates']=map_reports
     if method=='B6' and data['kind']=='query':
      native=private_nbv(owners,views,paths,sensor_transforms=poses,probes=64)
      scores=np.asarray(native['private_scalar_scores']).sum(0)
      # Distributed orientation choices are retained; team sends one allowed
      # query per budget slot, selecting its scalar gain over the current view.
      selected=[]
      for i,angle in enumerate(native['relative_yaws']):
       options_i=[q for q in options if q['sender']==i and q['post_hold_s']==0]
       q=min(options_i,key=lambda q:abs(q['relative_yaw']-angle))
       idx=int(round((q['relative_yaw']+np.pi/4)/(np.pi/2)*(scores.shape[1]-1)))
       selected.append((float(scores[i,idx]-scores[i,scores.shape[1]//2]),q))
      gain,q=max(selected,key=lambda pair:(pair[0],-abs(pair[1]['relative_yaw'])))
      answer.update(selected={'kind':'query','candidate':q},native=native,selected_gain=gain,
        consensus_bytes=native['solver']['consensus_bytes'])
     elif method=='B7':
      controls=[fisher_cbf(owners[i],views[i],paths[i],data['reference'][i],sensor_transform=poses[i],probes=64) for i in range(len(maps))]
      answer['controls']=controls
      if data['kind']=='query':
       # Query direction follows the native angular Fisher ascent, constrained
       # by the same finite physical camera-orientation set as every method.
       i=max(range(len(controls)),key=lambda i:abs(controls[i]['fisher_derivatives'][2]))
       direction=float(np.sign(controls[i]['fisher_derivatives'][2]))*np.pi/4
       q=min([q for q in options if q['sender']==i and q['post_hold_s']==0],key=lambda q:abs(q['relative_yaw']-direction))
       answer['selected']={'kind':'query','candidate':q}
    else:raise ValueError('Unsupported query policy '+method)
   except Exception as exc:answer.update(error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc())
   answer['worker_wall_s']=time.monotonic()-start
   answer['resource']={'max_rss_mb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.,
                       'cuda_peak_allocated_bytes':torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else 0}
   temp=response.with_suffix('.tmp');temp.write_text(json.dumps(answer));temp.replace(response)
  time.sleep(.005)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]))
