"""Scene-held-out probability calibration, separate from held-out task evaluation."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit,logsumexp,softmax

def temperatures(logits,truth,weights,skip=()):
 weights=np.asarray(weights);weights=weights/weights.sum();result=[]
 for k in range(logits.shape[1]):
  if k in skip:result.append(1.);continue
  def loss(logt):
   z=logits[:,k]/np.exp(logt)
   terms=(expit(z)-truth[:,k])**2 if k==2 else np.logaddexp(0,z)-truth[:,k]*z
   return float(weights@terms)
  result.append(float(np.exp(minimize_scalar(loss,bounds=(np.log(.25),np.log(8.)),method='bounded').x)))
 return result

def response_temperature(logits,truth,weights):
 weights=np.asarray(weights);weights=weights/weights.sum()
 def loss(logt):
  z=logits/np.exp(logt);return float(weights@(logsumexp(z,axis=1)-z[np.arange(len(z)),truth]))
 return float(np.exp(minimize_scalar(loss,bounds=(np.log(.25),np.log(8.)),method='bounded').x))

def scene_folds(logits,truth,response_logits,response_truth,scenes,response_scenes,skip=()):
 scenes=np.asarray(scenes);response_scenes=np.asarray(response_scenes);folds=[]
 def weights(labels):return np.asarray([1/np.count_nonzero(labels==s) for s in labels])
 for scene in sorted(set(scenes)):
  fit=scenes!=scene;held=~fit;rf=response_scenes!=scene;rh=~rf
  temp=temperatures(logits[fit],truth[fit],weights(scenes[fit]),skip)
  rt=response_temperature(response_logits[rf],response_truth[rf],weights(response_scenes[rf]))
  predicted=expit(logits[held]/np.asarray(temp));rprob=softmax(response_logits[rh]/rt,axis=1)
  folds.append({'held_out_scene':scene,'temperatures_from_other_scenes':temp,'response_temperature':rt,
   'brier_by_head':np.mean((predicted-truth[held])**2,axis=0).tolist(),
   'response_nll':float(-np.log(rprob[np.arange(len(rprob)),response_truth[rh]].clip(1e-12)).mean()),
   'sample_count':int(held.sum()),'scope':'scene-held-out calibration diagnostic; no model refit on calibration scenes and no E03 evidence'})
 return folds
