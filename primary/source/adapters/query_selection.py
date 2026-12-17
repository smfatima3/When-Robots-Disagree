"""Query-value inference and shared candidate construction; no evaluator inputs."""
import math
from pathlib import Path
import numpy as np
import torch
from .value_model import ResponseCritic

VARIANTS={'P':'safety_and_task','B8':'task_only','A1':'A1_no_action','A2':'A2_collapsed','A3':'A3_no_lineage',
          'A4':'safety_and_task','A5':'safety_and_task','A6':'safety_and_task'}

def candidates(features,poses):
    result=[]
    views=[(sender,yaw) for sender in range(len(poses)) for yaw in [-math.pi/4,0.,math.pi/4]]
    for sender,yaw in views:
            for hold in [0.,3.]:
                x=list(features);x[15]=yaw
                x.extend([float(sender!=0),float(np.linalg.norm(np.asarray(poses[sender])[:2]-np.asarray(poses[0])[:2])),abs(yaw)/.6,hold])
                result.append({'sender':sender,'relative_yaw':yaw,'post_hold_s':hold,'features':x})
    return result

class ValueSelector:
    def __init__(self,folder,method,seed):
        self.method=method;path=Path(folder)/(VARIANTS[method]+'_'+str(seed)+'.pt')
        self.checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        if len(self.checkpoint['input_mean'])!=20:raise ValueError('Main comparison requires full-query checkpoint')
        self.model=ResponseCritic(20);self.model.load_state_dict(self.checkpoint['model_state']);self.model.eval();self.model.requires_grad_(False)
        self.mean=np.asarray(self.checkpoint['input_mean']);self.std=np.asarray(self.checkpoint['input_std'])
        self.temperatures=np.ones(5) if method=='A6' else np.asarray(self.checkpoint['temperatures'])
        self.response_temperature=1. if method=='A6' else self.checkpoint['response_temperature']

    def predict(self,options,branch):
        values=(np.asarray([q['features'] for q in options])-self.mean)/self.std
        values[:,self.checkpoint['masked_feature_indices']]=0.
        x=torch.tensor(values,dtype=torch.float32)
        with torch.no_grad():
            if self.method=='A4' and branch==0:
                outcome=torch.nn.functional.one_hot(self.model.response(x).argmax(1),4).float()
                b=torch.nn.functional.one_hot(torch.zeros(len(x),dtype=torch.long),3).float()
                return (self.model.outcome(x,b,outcome)/torch.tensor(self.temperatures)).sigmoid().numpy()
            return self.model.expected(x,branch,self.temperatures,self.response_temperature).numpy()

    def choose(self,options,allow_query=True):
        # One shared, prespecified loss. Acquisition contacts are already included
        # in the joint contact target and are not counted a second time.
        def loss(values,query=False):
            harm=0. if self.method=='B8' else values[:,4 if self.method=='A5' else 0]
            duration=values[:,2].copy()
            if self.method=='A5' and query:duration=np.maximum(0,duration-5/30.)
            return harm+(1-values[:,1])+.05*duration
        rows=[]
        for branch,kind in [(2,'no_query'),(1,'wait')]:
            predicted=self.predict(options,branch);cost=loss(predicted,kind=='query')
            # A no-query action has no sender/view geometry; duplicate estimates
            # are collapsed after the network masks those fields for this branch.
            for i,q in enumerate(options):rows.append({'kind':kind,'candidate':q,'predictions':predicted[i].tolist(),'loss':float(cost[i])})
        if allow_query:
            # Minimize over continuation actions separately for each possible
            # response, then take its expectation, as specified in V(q).
            groups={}
            for q in options:groups.setdefault((q['sender'],q['relative_yaw']),[]).append(q)
            for pair in groups.values():
                values=(np.asarray([q['features'] for q in pair])-self.mean)/self.std
                values[:,self.checkpoint['masked_feature_indices']]=0.
                x=torch.tensor(values,dtype=torch.float32);b=torch.nn.functional.one_hot(torch.zeros(len(x),dtype=torch.long),3).float()
                plans=[];losses=[]
                with torch.no_grad():
                    probabilities=(self.model.response(x[:1])/self.response_temperature).softmax(-1)[0].numpy()
                    for outcome_id in range(4):
                        response=torch.nn.functional.one_hot(torch.full((len(x),),outcome_id),4).float()
                        predicted=(self.model.outcome(x,b,response)/torch.tensor(self.temperatures)).sigmoid().numpy()
                        costs=loss(predicted,True);index=int(np.argmin(costs));losses.append(float(costs[index]))
                        plans.append({'response_outcome':outcome_id,'candidate':pair[index],'predictions':predicted[index].tolist(),'loss':float(costs[index])})
                weights=probabilities.copy()
                if self.method=='A4':weights=np.eye(4)[int(weights.argmax())]
                rows.append({'kind':'query','candidate':pair[0],'response_probabilities':probabilities.tolist(),
                  'response_continuations':plans,'loss':float(weights@np.array(losses))})
        selected=min(rows,key=lambda row:(row['loss'],row['kind']=='query',abs(row['candidate']['relative_yaw'])))
        no_query=min(row['loss'] for row in rows if row['kind']=='no_query')
        return {'selected':selected,'expected_value':no_query-selected['loss'],'candidates':rows,
           'loss_weights':{'contact':0 if self.method=='B8' else 1,'failure':1,'duration_fraction':.05},
           'scope':'two continuation actions; six physically acquired sender/orientation options; probabilities calibrated on separate scenes'}

def entropy_query(options,grids,origins,poses,resolution=.1):
    """B5 visibility-weighted Bernoulli entropy under the current estimated map."""
    scores=[]
    for q in options:
        if q['post_hold_s']!=0:continue
        sender=q['sender'];grid=np.asarray(grids[sender]);pose=np.asarray(poses[sender]);yaw=pose[2]+q['relative_yaw']
        probability=1/(1+np.exp(-grid));entropy=-(probability*np.log(probability+1e-9)+(1-probability)*np.log(1-probability+1e-9))
        cells=set()
        for angle in np.linspace(yaw-np.pi/4,yaw+np.pi/4,45):
            for distance in np.arange(.3,6.01,.1):
                point=pose[:2]+distance*np.array([-np.sin(angle),-np.cos(angle)])
                c=tuple(np.floor((point-origins[sender])/resolution).astype(int))
                if not all(0<=c[i]<grid.shape[i] for i in [0,1]):break
                cells.add(c)
                if grid[c]>1.5:break
        score=sum(float(entropy[c]) for c in cells)
        scores.append({'candidate':q,'entropy_score':score,'visible_cells':len(cells)})
    chosen=max(scores,key=lambda r:(r['entropy_score'],-abs(r['candidate']['relative_yaw'])))
    return {'selected':{'kind':'query','candidate':chosen['candidate']},'candidate_entropy':scores}
