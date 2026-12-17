"""Age-aware source opinion pooling with explicit competing hypotheses.

Calibration targets cross-robot future RGB-D consistency, not oracle occupancy.
Actual physical contacts remain an independent outcome in the simulator study.
"""
import numpy as np
from .common_navigation import SensorBelief
from .e02_mapping import BodyBandBelief,aligned

class TimedBelief(BodyBandBelief):
    def __init__(self,anchor,source_robot):
        super().__init__(anchor);self.source_robot=source_robot
        self.observation_times=np.full_like(self.log_odds,-1e9)

def align_field(source,target,field,missing=0.):
    output=np.full_like(target.log_odds,missing);shift=np.rint((source.origin-target.origin)/target.resolution).astype(int)
    n,m=output.shape;dx,dz=map(int,shift);xs,xe=max(0,dx),min(n,n+dx);zs,ze=max(0,dz),min(m,m+dz)
    if xs<xe and zs<ze:output[xs:xe,zs:ze]=field[xs-dx:xe-dx,zs-dz:ze-dz]
    return output

def fuse(messages,target,now,calibration,ego_only=False,remove_lineage=False,remove_calibration=False):
    """Messages contain original source identity, delivered map and timestamps.

    A forwarded source map contributes once. Repeated correlated readings from
    one robot remain one capped source hypothesis. Unknown remains probability .5.
    """
    selected={}
    for index,message in enumerate(messages):
        source=message['belief'];origin=message['original_source']
        if ego_only and origin!=target.source_robot:continue
        if message['delivery_s']>now:continue
        key=(origin,index) if remove_lineage else origin
        if key not in selected or message['capture_s']>selected[key]['capture_s']:selected[key]=message
    hypotheses=[];weights=[];records=[]
    temp=1. if remove_calibration else calibration['temperature']
    tau=calibration.get('age_decay_s',2.)
    for message in selected.values():
        source=message['belief'];values=np.clip(aligned(source,target),-4,4)/temp
        observed=np.abs(aligned(source,target))>.001
        times=align_field(source,target,source.observation_times,missing=-1e9)
        age=np.maximum(0,now-times);weight=np.exp(-np.minimum(age/tau,80))*observed
        hypotheses.append(values);weights.append(weight)
        records.append({k:v for k,v in message.items() if k!='belief'})
    result=SensorBelief(target.origin+6.4)
    if not hypotheses:
        return result,{'sources':records,'disagreement':np.zeros_like(result.log_odds),'hypotheses':np.empty((0,)+result.log_odds.shape)}
    h=np.stack(hypotheses);w=np.stack(weights);normalization=np.maximum(w.sum(0),1e-9)
    pooled=(h*w).sum(0)/(1. if remove_lineage else normalization)
    # Age reduces evidence toward the unknown prior even with one remaining source.
    if not remove_lineage:pooled*=np.minimum(1,w.sum(0))
    result.log_odds=np.clip(pooled,-4,4).astype(np.float32)
    occupied=((h>.15)&(w>.05)).any(0);free=((h<-.15)&(w>.05)).any(0)
    return result,{'sources':records,'disagreement':occupied&free,'hypotheses':h,'weights':w,
       'calibration_target':calibration.get('target'),'independent_groups':len(selected)}
