"""Three-seed study estimators and retrained ablations on full-query data."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from adapters.value_model import ResponseCritic
from analysis.calibration_diagnostics import scene_folds

BRANCH={'fresh':0,'wait':1,'no_query':2}

def main(dataset_path,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);document=json.loads(Path(dataset_path).read_text());samples=document['samples']
    train=[r for r in samples if r['split']=='train'];cal=[r for r in samples if r['split']=='calibration']
    if set(r['scene_id'] for r in train)&set(r['scene_id'] for r in cal):raise ValueError('Scene leakage')
    allocation=json.loads((Path(__file__).resolve().parents[1]/'protocol/TRAINING_REDUCTION_20261114.json').read_text())
    if len({(r['scene_id'],r['env_seed']) for r in train})!=allocation['training_states'] or len({r['scene_id'] for r in train})!=8 or len({r['scene_id'] for r in cal})!=4 or len(cal)//3!=allocation['calibration_states']:raise ValueError('Reduced user-authorized allocation incomplete; inspect missingness before fitting')
    if len(train[0]['features'])!=20:raise ValueError('Expected physical multi-query/action features')
    target_names=['contact','success','duration','acquisition_contact','nonacquisition_contact']
    torch.set_num_threads(2);device='cuda';mean=np.mean([r['features'] for r in train],0);std=np.std([r['features'] for r in train],0).clip(.01)
    def tensors(rows,variant):
        key='features_independent_sources' if variant=='A3_no_lineage' else 'features'
        array=(np.array([r[key] for r in rows])-mean)/std
        mask=[1,2,3,4,8,9,19] if variant=='A1_no_action' else ([4,5] if variant=='A2_collapsed' else [])
        array[:,mask]=0.
        x=torch.tensor(array,dtype=torch.float32,device=device)
        branch=torch.nn.functional.one_hot(torch.tensor([BRANCH[r['branch']] for r in rows],device=device),3).float()
        outcome=torch.zeros(len(rows),4,device=device)
        for i,r in enumerate(rows):
            if r['response_outcome'] is not None:outcome[i,r['response_outcome']]=1
        targets=torch.tensor([[r['future_contact'],r['task_success'],r['future_duration_fraction'],r['acquisition_contact'],r['nonacquisition_contact']] for r in rows],dtype=torch.float32,device=device)
        counts={s:sum(r['scene_id']==s for r in rows) for s in {r['scene_id'] for r in rows}}
        weights=torch.tensor([1/counts[r['scene_id']] for r in rows],dtype=torch.float32,device=device);weights/=weights.sum()
        return x,branch,outcome,targets,weights
    reports=[]
    for variant in ['safety_and_task','task_only','A1_no_action','A2_collapsed','A3_no_lineage']:
      tx,tb,to,ty,tw=tensors(train,variant);cx,cb,co,cy,cw=tensors(cal,variant)
      for seed in [17,29,43]:
        start=time.monotonic();torch.manual_seed(seed);np.random.seed(seed);model=ResponseCritic(tx.shape[1]).to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01);history=[]
        for epoch in range(400):
            optimizer.zero_grad();logits=model.outcome(tx,tb,to)
            binary=torch.nn.functional.binary_cross_entropy_with_logits(logits[:,[0,1,3,4]],ty[:,[0,1,3,4]],reduction='none')
            if variant=='task_only':binary=binary[:,1:2]
            response=torch.nn.functional.cross_entropy(model.response(tx[tb[:,0]>0]),to[tb[:,0]>0].argmax(1),reduction='none')
            response_weights=tw[tb[:,0]>0];response_weights=response_weights/response_weights.sum()
            loss=(binary.mean(1)*tw).sum()+(((logits[:,2].sigmoid()-ty[:,2])**2)*tw).sum()+(response*response_weights).sum()
            loss.backward();optimizer.step()
            if epoch%20==0:history.append({'epoch':epoch,'loss':float(loss.detach())})
        model.eval()
        with torch.no_grad():logits=model.outcome(cx,cb,co).cpu().numpy();truth=cy.cpu().numpy();response_logits=model.response(cx[cb[:,0]>0]).cpu().numpy();response_truth=co[cb[:,0]>0].argmax(1).cpu().numpy()
        temperatures=[]
        for k in range(5):
            if variant=='task_only' and k in [0,3,4]:temperatures.append(1.);continue
            def objective(logt):
                z=logits[:,k]/np.exp(logt)
                if k==2:return np.mean((1/(1+np.exp(-np.clip(z,-30,30)))-truth[:,k])**2)
                return np.mean(np.logaddexp(0,z)-truth[:,k]*z)
            result=minimize_scalar(objective,bounds=(np.log(.25),np.log(8)),method='bounded');temperatures.append(float(np.exp(result.x)))
        def outcome_nll(logt):
            from scipy.special import logsumexp
            z=response_logits/np.exp(logt);return np.mean(logsumexp(z,axis=1)-z[np.arange(len(z)),response_truth])
        temp_response=float(np.exp(minimize_scalar(outcome_nll,bounds=(np.log(.25),np.log(8)),method='bounded').x))
        predicted=1/(1+np.exp(-np.clip(logits/np.array(temperatures),-30,30)))
        heldout=scene_folds(logits,truth,response_logits,response_truth,[r['scene_id'] for r in cal],
          [r['scene_id'] for r in cal if r['branch']=='fresh'],skip=([0,3,4] if variant=='task_only' else []))
        np.savez_compressed(out/f'{variant}_{seed}_calibration_predictions.npz',logits=logits,truth=truth,
          response_logits=response_logits,response_truth=response_truth,scenes=np.array([r['scene_id'] for r in cal]))
        checkpoint={'model_state':model.state_dict(),'input_mean':mean.tolist(),'input_std':std.tolist(),'temperatures':temperatures,
            'response_temperature':temp_response,'seed':seed,'variant':variant,'feature_names':train[0]['feature_names'],
            'target_names':target_names,'masked_feature_indices':([1,2,3,4,8,9,19] if variant=='A1_no_action' else ([4,5] if variant=='A2_collapsed' else [])),
            'dataset_sha256':hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest(),'estimator_fit_complete':True,'comparative_ready':False}
        path=out/f'{variant}_{seed}.pt';torch.save(checkpoint,path)
        reports.append({'variant':variant,'seed':seed,'training_states':len(train)//3,'calibration_states':len(cal)//3,
            'calibration_brier':{target_names[k]:float(np.mean((predicted[:,k]-truth[:,k])**2)) for k in ([1] if variant=='task_only' else [0,1,3,4])},
            'calibration_duration_mse':float(np.mean((predicted[:,2]-truth[:,2])**2)),'response_nll':float(outcome_nll(np.log(temp_response))),
            'checkpoint':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'temperatures':temperatures,
            'leave_one_scene_out_calibration':heldout,'training_history':history,'wall_s':time.monotonic()-start,
            'scope':'final calibration fitted on four separate scenes; scene-held-out temperature diagnostics included; not E03 efficacy evidence'})
        (out/'reports.json').write_text(json.dumps(reports,indent=2));print(json.dumps({k:v for k,v in reports[-1].items() if k!='training_history'}),flush=True)
    (out/'status.json').write_text(json.dumps({'execution_status':'COMPLETE','scientific_conclusion':'INCONCLUSIVE','comparative_ready':False,
         'scope':'full-query estimator fitting, not held-out efficacy','trained_checkpoints':15,
         'actual_training_states':len(train)//3,'actual_calibration_states':len(cal)//3,
         'remaining':['full baseline/common-harness integration','frozen test manifest and evidence review']},indent=2))
if __name__=='__main__':main(*sys.argv[1:])
