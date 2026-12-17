"""Frozen descriptive and paired scene-aware analysis for the exploratory study."""
import collections,csv,json,math,sys
from pathlib import Path
import numpy as np
from .confirmatory import analyze,contrast

METRICS=['contact','success','collision_free_success','duration_s','distance_m','wait_fraction','team_spl','team_goal_progress_m',
         'minimum_sampled_clearance_m','near_miss_entries','occupancy_brier','occupancy_nll','false_free_rate','queries',
         'query_valid_responses','query_fallbacks','bytes_sent','acquisition_contact','pose_error_p95_m','wall_s','max_rss_mb']

def summarize(rows):
    groups=collections.defaultdict(list)
    for r in rows:groups[(r['stage'],r['panel'],r['method'],r.get('condition_id','default'))].append(r)
    result=[]
    for key,items in sorted(groups.items()):
        row=dict(zip(['stage','panel','method','condition_id'],key));row.update(rollouts=len(items),scenes=len({r['scene_id'] for r in items}))
        for metric in METRICS:
            values=[float(r[metric]) for r in items if r.get(metric) is not None]
            row[metric]=float(np.mean(values)) if values else None
            if metric in ['contact','success','collision_free_success']:
                means=[np.mean([r[metric] for r in items if r['scene_id']==scene and r.get(metric) is not None]) for scene in sorted({r['scene_id'] for r in items})]
                row[metric+'_equal_scene']=float(np.mean(means))
                row[metric+'_scene_ci95']=contrast(means)['ci95']
        query_times=[t for r in items for t in r.get('query_latency_s',[])]
        row['query_latency_p50_s']=float(np.quantile(query_times,.5)) if query_times else None
        row['query_latency_p95_s']=float(np.quantile(query_times,.95)) if query_times else None
        row['selector_failures']=sum(len(r.get('policy_component_failures',[])) for r in items)
        result.append(row)
    return result

def paired(rows,reference,method,condition,reference_condition='default'):
    index={(r['scene_id'],r['episode_id'],r['method'],r['policy_seed'],r.get('condition_id','default')):r for r in rows}
    scenes=collections.defaultdict(list);missing=[]
    selected=[r for r in rows if r['method']==method and r.get('condition_id','default')==condition]
    for r in selected:
        seeds=([r['policy_seed']] if r['policy_seed'] else [17,29,43]) if reference in ['P','A3'] else [0]
        refs=[index.get((r['scene_id'],r['episode_id'],reference,seed,reference_condition)) for seed in seeds]
        if any(b is None for b in refs):missing.append(r['episode_id']);continue
        scenes[r['scene_id']].append([int(r['contact'])-np.mean([b['contact'] for b in refs]),int(r['success'])-np.mean([b['success'] for b in refs])])
    if not scenes:return {'status':'INCONCLUSIVE','reason':'no_complete_pairs','missing':missing}
    values=np.asarray([np.mean(v,axis=0) for v in scenes.values()])
    return {'scene_count':len(scenes),'paired_rollouts':sum(map(len,scenes.values())),'safety_difference':contrast(values[:,0]),
            'success_difference':contrast(values[:,1]),'missing':missing,'scope':'exploratory scene-aware contrast; no multiplicity-adjusted ablation claim'}

def main(records,out,manifest):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);rows=[json.loads(l) for l in Path(records).read_text().splitlines()]
    if any(r['split']!='test' for r in rows):raise ValueError('Development data must not enter held-out results')
    keys=[(r['stage'],r['episode_id'],r['scene_id'],r['method'],r['policy_seed'],r.get('condition_id','default')) for r in rows]
    if len(keys)!=len(set(keys)):raise ValueError('Duplicate episode records require explicit retry adjudication')
    document=json.loads(Path(manifest).read_text());expected=[]
    for u in document['units']:
        c=u['case'];conditions=['fresh','wait','no_query','masked','shuffled'] if u['method']=='MECHANISM' else [c['condition_id']]
        expected.extend((u['stage'],c['episode_id'],c['scene_id'],u['method'],u['policy_seed'],condition) for condition in conditions)
    missing=sorted(set(expected)-set(keys));table=summarize(rows)
    result={'study_design':'EXPLORATORY','expected_rollouts':len(expected),'saved_rollouts':len(rows),'missing':missing,
            'scientific_conclusion':'INCONCLUSIVE','main_comparisons':{},'ablations':{},'stress':{},'mechanism':{}}
    for panel in ['natural','challenge']:
        subset=[r for r in rows if r['stage']=='E03' and r['panel']==panel]
        if subset:
            report=analyze(subset);report['interpretation']='Exploratory joint endpoints; no prespecified power demonstrated'
            result['main_comparisons'][panel]=report
    for method in ['A1','A2','A3','A4','A5','A6','RANDOM','FIXED','CONSERVATIVE']:
        result['ablations'][method]=paired(rows,'P',method,'default')
    for condition in ['masked_closed_loop','budget_0','budget_1','budget_4']:
        result['ablations'][condition]=paired(rows,'P','P',condition)
    for method in ['B3','B6','P','A3']:
        for condition in sorted({r['condition_id'] for r in rows if r['stage']=='E05' and r['method']==method}):
            result['stress'][method+'/'+condition]=paired(rows,method,method,condition)
    for condition in ['fresh','no_query','masked','shuffled']:
        result['mechanism'][condition+'_minus_wait']=paired(rows,'MECHANISM','MECHANISM',condition,'wait')
    totals=collections.Counter((u['stage'],u['case']['panel'],u['method']) for u in document['units'] if u['method']!='MECHANISM')
    bounds=[]
    for key,total in sorted(totals.items()):
        observed=[r for r in rows if (r['stage'],r['panel'],r['method'])==key and r.get('contact') is not None]
        contacts=sum(r['contact'] for r in observed);unobserved=total-len(observed)
        bounds.append({'stage':key[0],'panel':key[1],'method':key[2],'expected':total,'observed':len(observed),
                       'marginal_contact_rate_bounds':[contacts/total,(contacts+unobserved)/total]})
    result['missing_safety_sensitivity']={'scope':'Marginal worst/best outcome bounds; missing paired blocks also prevent primary support',
                                        'bounds':bounds,'missing_rollouts':len(missing)}
    (out/'analysis.json').write_text(json.dumps(result,indent=2));(out/'tables.json').write_text(json.dumps(table,indent=2))
    with (out/'tables.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=sorted({k for r in table for k in r}));writer.writeheader();writer.writerows(table)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for panel in ['natural','challenge']:
        subset=[r for r in table if r['stage']=='E03' and r['panel']==panel]
        if not subset:continue
        fig,axes=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
        for axis,metric in zip(axes,['contact','success']):
            axis.bar([r['method'] for r in subset],[r[metric+'_equal_scene'] for r in subset]);axis.set_ylim(0,1);axis.set_ylabel(metric+' rate');axis.set_title(panel)
        fig.savefig(out/(panel+'_main.pdf'));fig.savefig(out/(panel+'_main.png'),dpi=200);plt.close(fig)
    return result

if __name__=='__main__':
    report=main(*sys.argv[1:]);print(json.dumps({k:report[k] for k in ['study_design','expected_rollouts','saved_rollouts','scientific_conclusion']}))
