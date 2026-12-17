"""Paired equal-scene estimand; scene-cluster t approximation, three joint claims.

Training seeds are averaged within each matched environmental episode. A
deterministic comparator is reused without counting it as independent data.
Boundary/zero-variance contrasts fail closed using bounded-variable intervals.
This is an analysis implementation, not evidence that a study is powered.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from scipy import stats

def contrast(scene_differences,margin=0.,direction='less',alpha=.05):
    x=np.asarray(scene_differences,dtype=float);n=len(x);mean=float(np.mean(x))
    if n<2:return {'mean':mean,'ci95':[-1.,1.],'p':1.,'n_scenes':n,'method':'insufficient_scenes'}
    se=float(np.std(x,ddof=1)/np.sqrt(n))
    if se<1e-12:
        # Independent scene contrasts lie in [-1,1]; no fake certainty at boundaries.
        radius=math.sqrt(2*math.log(2/alpha)/n)
        p=1. if (mean>=margin if direction=='less' else mean<=margin) else min(1.,math.exp(-n*(mean-margin)**2/2))
        return {'mean':mean,'ci95':[max(-1,mean-radius),min(1,mean+radius)],'p':p,'n_scenes':n,'method':'Hoeffding_boundary'}
    t=(mean-margin)/se
    p=float(stats.t.cdf(t,n-1) if direction=='less' else stats.t.sf(t,n-1))
    radius=float(stats.t.ppf(1-alpha/2,n-1)*se)
    return {'mean':mean,'ci95':[max(-1,mean-radius),min(1,mean+radius)],'p':p,'n_scenes':n,'se':se,'method':'scene_cluster_t_approximation'}

def holm(pvalues):
    order=np.argsort(pvalues);out=np.zeros(len(pvalues));previous=0.
    for rank,index in enumerate(order):
        previous=max(previous,(len(pvalues)-rank)*pvalues[index]);out[index]=min(1.,previous)
    return out.tolist()

def analyze(rows,comparators=('B3','B6','B7'),seeds=(17,29,43),margin=.02,minimum_scenes=20):
    keys=('scene_id','episode_id','panel','condition_id','env_seed')
    index={}
    for r in rows:
        if r.get('split')!='test':raise ValueError('Confirmatory entry point requires test rows; use pilot explicitly for development')
        key=tuple(r.get(k,'default') for k in keys)+(r['method'],r['policy_seed'])
        if key in index:raise ValueError('Duplicate rollout: '+str(key))
        index[key]=r
    blocks=sorted(set(k[:-2] for k in index));results={};missing=[]
    if len(set(b[2] for b in blocks))!=1:raise ValueError('Analyze natural and challenge panels separately')
    for baseline in comparators:
        scene={};seed_effects={s:[] for s in seeds}
        for block in blocks:
            p=[index.get(block+('P',s)) for s in seeds]
            b=index.get(block+(baseline,0))
            if b is None or any(r is None for r in p):missing.append({'block':block,'baseline':baseline,'reason':'missing_pair'});continue
            if any(r.get('contact') is None or r.get('success') is None for r in p+[b]):
                missing.append({'block':block,'baseline':baseline,'reason':'censored_endpoint'});continue
            differences=np.mean([[float(r['contact'])-float(b['contact']),float(r['success'])-float(b['success'])] for r in p],axis=0)
            scene.setdefault(block[0],[]).append(differences)
            for s,r in zip(seeds,p):seed_effects[s].append([float(r['contact'])-float(b['contact']),float(r['success'])-float(b['success'])])
        if not scene:results[baseline]={'conclusion':'INCONCLUSIVE','reason':'no_complete_pairs'};continue
        effects=np.array([np.mean(v,axis=0) for v in scene.values()])
        h=contrast(effects[:,0],direction='less');s=contrast(effects[:,1],margin=-margin,direction='greater')
        results[baseline]={'safety':h,'success':s,'p_joint':max(h['p'],s['p']),
            'n_scenes':len(scene),'paired_episodes':sum(map(len,scene.values())),
            'seed_effect_means':{str(seed):np.mean(v,axis=0).tolist() for seed,v in seed_effects.items()},
            'scene_effects':{name:np.mean(v,axis=0).tolist() for name,v in scene.items()}}
    adjusted=holm([results[b].get('p_joint',1.) for b in comparators])
    for b,p in zip(comparators,adjusted):
        r=results[b];r['p_joint_holm']=p
        if missing or r.get('n_scenes',0)<minimum_scenes:r['conclusion']='INCONCLUSIVE'
        elif p<=.05 and r['safety']['mean']<0 and r['success']['mean']>-margin:r['conclusion']='SUPPORTED'
        elif r['safety']['ci95'][0]>=0 or r['success']['ci95'][1]<=-margin:r['conclusion']='NOT_SUPPORTED'
        else:r['conclusion']='INCONCLUSIVE'
    return {'estimand':'uniform-scene mean of matched episode differences, averaged over three learned seeds',
        'family':'three joint P-vs-B3/B6/B7 claims','margin':margin,'results':results,'missingness':missing,
        'primary_inference_valid':not missing and all(r.get('n_scenes',0)>=minimum_scenes for r in results.values()),
        'limitations':['Cluster-t inference is approximate; independent held-out scenes required',
                       'Three trained seeds do not establish arbitrary-training-run generalization',
                       'Missing/censored blocks prevent a supported primary claim; best/worst sensitivity must accompany final report']}

def validate_statistics(trials=10000,seed=2718):
    rng=np.random.default_rng(seed);rejections=0;bias=[]
    for _ in range(trials):
        # Cluster means, not individual correlated episodes, enter the statistic.
        shared=rng.normal(0,.05,30)
        p=[]
        for j in range(3):
            x=shared+rng.normal(0,.03,30)
            p.append(contrast(x)['p'])
        rejections+=min(holm(p))<=.05
    rate=rejections/trials
    return {'evidence_class':'statistical_software_simulation_not_robotics_evidence','trials':trials,'seed':seed,
        'null_family_error_rate':rate,'monte_carlo_se':math.sqrt(rate*(1-rate)/trials),
        'boundary_no_superiority':contrast(np.zeros(30))['p']==1.,
        'scope':'Gaussian scene-null and degenerate-boundary checks; binary pilot-based validation still required'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rows');p.add_argument('--validate',action='store_true');p.add_argument('--out',required=True);a=p.parse_args()
    result=validate_statistics() if a.validate else analyze([json.loads(l) for l in Path(a.rows).open()])
    Path(a.out).write_text(json.dumps(result,indent=2));print(json.dumps(result) if a.validate else 'Analysis written')
