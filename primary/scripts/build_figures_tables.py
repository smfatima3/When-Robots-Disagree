"""Rebuild paper tables and figures solely from saved frozen records/analysis."""
from pathlib import Path
import json,csv,collections,math,hashlib,sys,shutil
import textwrap
import numpy as np
import os
os.environ['MPLBACKEND']='Agg'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
W=Path(__file__).resolve().parents[1]
load=lambda p:json.loads(Path(p).read_text())
rows=[json.loads(x) for x in (W/'records/primary_4220.jsonl').read_text().splitlines()]
frozen=load(W/'audit/frozen_analysis.json');table=load(W/'tables/frozen_all_groups.json')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.titleweight':'bold'})
COL={'P':'#007C91','B0':'#8798A5','B3':'#37474F','B5':'#D99B2B','B6':'#9B59B6','B7':'#C65C46','B8':'#6B8E23'}
catalog=[];tcatalog=[]
def savefig(fig,name,caption,source):
 for ext in ['png','pdf','svg']:fig.savefig(W/'figures'/(name+'.'+ext),dpi=300,bbox_inches='tight',facecolor='white')
 plt.close(fig);catalog.append(dict(id=name,caption=caption,source=source))
def tab(name,rs,caption):
 if not rs:return
 fields=list(dict.fromkeys(k for r in rs for k in r))
 with (W/'tables'/(name+'.csv')).open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows({k:json.dumps(v) if isinstance(v,(list,dict,tuple)) else v for k,v in r.items()} for r in rs)
 (W/'tables'/(name+'.json')).write_text(json.dumps(rs,indent=2));tcatalog.append(dict(id=name,caption=caption,rows=len(rs)))
def fmt(v):
 if v is None:return 'NA'
 if isinstance(v,float):return f'{v:.4f}'
 if isinstance(v,(list,dict)):return json.dumps(v)
 return str(v)
def gridtable(name,rs,cols):
 txt=['| '+' | '.join(cols)+' |','| '+' | '.join('---' for _ in cols)+' |']
 txt+=['| '+' | '.join(fmt(r.get(c)).replace('|','/') for c in cols)+' |' for r in rs]
 (W/'tables'/(name+'.md')).write_text('\n'.join(txt)+'\n')
 def esc(s):return str(s).replace('_',r'\_').replace('%',r'\%').replace('&',r'\&')
 tex=[r'\begin{tabular}{'+'l'*len(cols)+'}',r'\hline',' & '.join(esc(c) for c in cols)+r' \\',r'\hline']
 tex+=[' & '.join(esc(fmt(r.get(c))) for c in cols)+r' \\' for r in rs];tex+=[r'\hline',r'\end{tabular}']
 (W/'tables'/(name+'.tex')).write_text('\n'.join(tex))
# Frozen estimates are copied exactly; only display bounds intersect [0,1].
main=[r for r in table if r['stage']=='E03']
tab('T01_primary_methods',main,'Seven methods, natural and congestion panels separately; frozen scene-aware rates and recorded costs.')
gridtable('T01_primary_methods',main,['panel','method','rollouts','contact','success','collision_free_success','queries','wait_fraction'])
joint=[]
for panel,report in frozen['main_comparisons'].items():
 for method,r in report['results'].items():
  joint.append(dict(result_id=f'E03/{panel}/P_minus_{method}',panel=panel,baseline=method,contact_difference_pp=100*r['safety']['mean'],contact_ci95_pp=[100*x for x in r['safety']['ci95']],success_difference_pp=100*r['success']['mean'],success_ci95_pp=[100*x for x in r['success']['ci95']],joint_holm_p=r['p_joint_holm'],conclusion=r['conclusion'],margin_pp=2.,scenes=r['n_scenes'],paired_environment_ids=r['paired_episodes']))
tab('T02_joint_statistics',joint,'Frozen P-minus-baseline paired scene-aware contrasts. Three joint claims; success noninferiority margin 2 pp.')
gridtable('T02_joint_statistics',joint,['panel','baseline','contact_difference_pp','contact_ci95_pp','success_difference_pp','success_ci95_pp','joint_holm_p','conclusion'])
for key,name in [('ablations','T03_ablations'),('mechanism','T04_mechanism'),('stress','T06_robustness_contrasts')]:
 rr=[]
 for condition,r in frozen[key].items():
  if 'safety_difference' not in r:continue
  rr.append(dict(contrast=condition,contact_difference_pp=100*r['safety_difference']['mean'],contact_ci95_pp=[100*x for x in r['safety_difference']['ci95']],success_difference_pp=100*r['success_difference']['mean'],success_ci95_pp=[100*x for x in r['success_difference']['ci95']],paired_rollouts=r['paired_rollouts'],scenes=r['scene_count'],scope=r['scope']))
 tab(name,rr,'Frozen exploratory paired contrasts; ablation minus P, mechanism treatment minus wait, or stress minus same-method default. No adjusted superiority claim.')
 gridtable(name,rr,['contrast','contact_difference_pp','contact_ci95_pp','success_difference_pp','success_ci95_pp'])
extras=['timeout','deadlock','movement_fraction','strict_normal_contact','grounded_updates','query_inflight_at_end','useful_query_update_fraction','max_wall_minus_sim_lag_s','controller_wall_p95_s']
metric_rows=[]
for t in table:
 items=[r for r in rows if all(r.get(k,'default')==t[k] for k in ['stage','panel','method','condition_id'])]
 d=dict(t)
 for k in extras:
  vs=[float(r[k]) for r in items if r.get(k) is not None];d[k]=float(np.mean(vs)) if vs else None;d[k+'_n']=len(vs)
 d['acquisition_contact_scope']='Any team prohibited contact while query pending; observer-specific causal harm not established'
 metric_rows.append(d)
tab('T08_all_evaluation_metrics',metric_rows,'All measured metrics by stage, panel, method and condition; missing fields retained as NA. Raw rates are recorded endpoints, not validated injury metrics.')
stress=[r for r in metric_rows if r['stage']=='E05'];tab('T06_robustness_rates',stress,'Every frozen stress condition, with costs and diagnostics.')
scaling=[r for r in stress if 'robot' in r['condition_id'] or 'team' in r['condition_id']]
tab('T07_team_scaling',scaling,'Physical 3/4-robot stress groups. Matched two-robot reference contrasts are in T06.')
# Budget 2 reference is restricted to the exact episode subset used by E04 budgets.
budids={(r['scene_id'],r['episode_id'],r['env_seed']) for r in rows if r['stage']=='E04' and r['condition_id']=='budget_0'}
budget=[]
for b in [0,1,2,4]:
 sub=[r for r in rows if r['method']=='P' and ((r['stage']=='E04' and r['condition_id']==f'budget_{b}') if b!=2 else (r['stage']=='E03' and r['condition_id']=='default' and (r['scene_id'],r['episode_id'],r['env_seed']) in budids))]
 d=dict(budget_per_10s=b,rollouts=len(sub),scenes=len({r['scene_id'] for r in sub}),reference='Identical E03 episode/seed subset' if b==2 else 'E04 frozen allocation')
 for m in ['contact','success','collision_free_success','queries','bytes_sent','duration_s','wait_fraction','acquisition_contact']:d[m]=float(np.mean([r[m] for r in sub])) if sub else None
 budget.append(d)
tab('T05_matched_budget_frontier',budget,'Same episode subset across budgets; descriptive frontier. Budget 2 reuses identical E03 records.')
# Development evidence remains separate.
e1=load(W/'protocol/E01_FINAL_REVIEW.json')
e1rows=[dict(panel='controlled',branches=e1['controlled_branches'],contacts=sum(x['contacts'] for x in e1['controlled_review']),successes=sum(x['successes'] for x in e1['controlled_review']),scope='One development scene; intervention diagnostics'),dict(panel='natural',branches=e1['natural_branches'],contacts=e1['natural_review']['contacts'],successes=e1['natural_review']['team_successes'],scope='Two selected natural development states; diagnostic only')]
tab('T12_E01_diagnostics',e1rows,'E01 final development diagnostic panels; not main-study estimates.')
model=load(W/'protocol/MODEL_FITTING_REVIEW.json');cal=[]
for r in model['reports']:
 d={k:r[k] for k in ['variant','seed','training_states','calibration_states','response_nll']}
 d.update({f'brier_{k}':v for k,v in r['calibration_brier'].items()});d['duration_mse']=r['calibration_duration_mse'];cal.append(d)
tab('T13_estimator_calibration',cal,'Fifteen checkpoints, scene-disjoint calibration. These are development estimates, not test risk calibration.')
# Overview architecture.
fig,ax=plt.subplots(figsize=(14,7.8));ax.set(xlim=(0,14),ylim=(0,8));ax.axis('off')
def box(x,y,w,h,title,body,color='#EAF3F5'):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.12',facecolor=color,edgecolor='#48636E',linewidth=1.2))
 ax.text(x+.13,y+h-.2,title,va='top',fontsize=10.5,fontweight='bold',color='#16343D')
 body='\n'.join(textwrap.fill(line,width=int(w*10)) for line in body.splitlines())
 ax.text(x+.13,y+h-.65,body,va='top',fontsize=10,color='#263D45',linespacing=1.5)
def arrow(a,b,label=None):
 ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=13,color='#48636E',linewidth=1.6))
 if label:ax.text((a[0]+b[0])/2,(a[1]+b[1])/2+.13,label,ha='center',fontsize=9)
ax.text(0,7.65,'SafeBelief: action-conditioned visual verification',fontsize=20,fontweight='bold',color='#123C48')
ax.text(0,7.25,'Implemented framework | frozen Qwen2.5-VL-7B | shared navigation limits',fontsize=11,color='#526670')
box(.1,4.7,2.7,1.8,'1  Observe and share','RGB-D + estimated poses\nSource identity + capture time\nAge-aware evidence delivery')
box(3.35,4.7,2.7,1.8,'2  Fuse shared evidence','Robust occupancy fusion\nCompeting source hypotheses\nCommon proposed action')
box(6.6,4.7,3.0,1.8,'3  Predict query value','Learned response/outcome critic\nContact, success and delay loss\nResponse-conditioned continuation')
box(10.15,4.7,3.5,1.8,'4  Choose within budget','No query | matched wait | query\nSender + feasible camera rotation\nExpected loss, including query cost')
arrow((2.92,5.6),(3.22,5.6));arrow((6.17,5.6),(6.47,5.6));arrow((9.72,5.6),(10.02,5.6))
box(.1,1.95,3.1,1.85,'Separate development','1,200 train + 300 calibration\n15 small critic checkpoints\nQwen backbone remains frozen','#F4F1EA')
box(4.0,1.95,3.8,1.85,'6  Update and execute','Fresh RGB-D grounding, if valid\nOtherwise keep depth-based belief\nCommon controller; robots move')
box(8.7,1.95,4.95,1.85,'5  Acquire real visual evidence','Physical sensor rotation + frozen Qwen inference\nTime, bytes and contacts involving both robots are charged\nLate / invalid / missing response: common fallback')
arrow((11.9,4.58),(11.9,3.92));arrow((8.58,2.85),(7.92,2.85));arrow((5.0,3.92),(4.7,4.58),'feedback')
arrow((1.65,3.92),(7.1,4.58),'fit / calibrate')
ax.axhline(1.45,color='#B3BDC1',ls='--',lw=1)
ax.text(.2,1.02,'Evaluator only — never supplied to the policy',fontsize=12,fontweight='bold',color='#7C3F35')
ax.text(.2,.55,'True poses · contact manifolds · clearance rays · goal completion · timing and resource records',fontsize=11)
ax.text(.2,.03,'Diagram describes the implementation, not evidence that the intended safety–success benefit was achieved.',fontsize=10,color='#526670')
savefig(fig,'F01_framework','Implemented information flow. The evaluator is isolated from sensor-only policy inputs. Mechanism illustration, not efficacy evidence.','source/adapters/query_selection.py; study_rollouts.py; robust_fusion.py')
# Main method rates, 2 panels by 3 outcomes.
methods=['B0','B3','B5','B6','B7','B8','P'];fig,axs=plt.subplots(2,3,figsize=(12,6),layout='constrained')
for i,panel in enumerate(['natural','challenge']):
 for j,m in enumerate(['contact','success','collision_free_success']):
  ax=axs[i,j];rs=[next(r for r in main if r['panel']==panel and r['method']==method) for method in methods]
  vals=np.array([r[m+'_equal_scene'] for r in rs]);ci=np.clip(np.array([r[m+'_scene_ci95'] for r in rs]),0,1)
  ax.bar(methods,vals,color=[COL[x] for x in methods],width=.7)
  ax.errorbar(range(7),vals,yerr=np.maximum(0,np.stack([vals-ci[:,0],ci[:,1]-vals])),fmt='none',color='#1C2930',capsize=3,lw=1)
  ax.set_ylim(0,1.05);ax.set_title(panel.capitalize()+' · '+m.replace('_',' '));ax.set_ylabel('Team episode rate');ax.grid(axis='y',alpha=.15)
savefig(fig,'F02_primary_outcomes','Recorded contact, success and collision-free success. Frozen 95% scene intervals; displayed rate bounds intersect [0,1]. Primary support-contact caveat applies.','tables/T01_primary_methods.csv')
# Joint effects.
fig,axs=plt.subplots(1,2,figsize=(11,4.3),layout='constrained')
rs=[r for r in joint if r['panel']=='natural']
for ax,metric,title in zip(axs,['contact','success'],['Recorded contact difference','Task-success difference']):
 for i,r in enumerate(rs):
  mean=r[metric+'_difference_pp'];lo,hi=r[metric+'_ci95_pp'];ax.errorbar(mean,i,xerr=[[mean-lo],[hi-mean]],fmt='o',capsize=4,color=COL[r['baseline']],ms=7)
 ax.axvline(0,color='gray',ls='--')
 if metric=='success':ax.axvline(-2,color='#C65C46',ls=':',label='Noninferiority margin: −2 pp');ax.legend(fontsize=9,loc='lower right')
 ax.set_yticks(range(3),['P − '+r['baseline'] for r in rs]);ax.invert_yaxis();ax.set_xlabel('Percentage points (95% CI)');ax.set_title(title);ax.grid(axis='x',alpha=.15)
savefig(fig,'F03_joint_effects','Natural-panel paired contrasts. Reduced recorded contacts do not establish a joint benefit: B3/B6 success noninferiority is not supported, B7 is inconclusive.','tables/T02_joint_statistics.csv')
# Ablation forest.
ab=[r for r in load(W/'tables/T03_ablations.json') if r['contrast'] in ['A1','A2','A3','A4','A5','A6']]
fig,axs=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
for ax,m in zip(axs,['contact','success']):
 for i,r in enumerate(ab):
  val=r[m+'_difference_pp'];lo,hi=r[m+'_ci95_pp'];ax.errorbar(val,i,xerr=[[val-lo],[hi-val]],fmt='o',capsize=3,color=COL['P'])
 ax.set_yticks(range(6),[r['contrast'] for r in ab]);ax.invert_yaxis();ax.axvline(0,color='gray',ls='--');ax.set_title(m.capitalize()+' · ablation minus P');ax.set_xlabel('Percentage points (95% CI)')
savefig(fig,'F04_six_ablations','Six frozen ablations, exploratory paired contrasts. Intervals are not family-adjusted. Full labels are in METHODS_AND_EXPERIMENTS.md.','tables/T03_ablations.csv')
mech=load(W/'tables/T04_mechanism.json');fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
for ax,m in zip(axs,['contact','success']):
 for i,r in enumerate(mech):
  val=r[m+'_difference_pp'];lo,hi=r[m+'_ci95_pp'];ax.errorbar(val,i,xerr=[[val-lo],[hi-val]],fmt='o',capsize=3,color=COL['B6'])
 ax.set_yticks(range(len(mech)),[r['contrast'].replace('_minus_wait','') for r in mech]);ax.invert_yaxis();ax.axvline(0,color='gray',ls='--');ax.set_title(m.capitalize()+' · treatment minus wait');ax.set_xlabel('Percentage points (95% CI)')
savefig(fig,'F05_mechanism_controls','Fresh, no-query, masked and shuffled evidence against matched wait; 20 paired development-independent test states, exploratory. No causal superiority established by an interval crossing zero.','tables/T04_mechanism.csv')
fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
for m,c in [('contact',COL['B7']),('success',COL['P']),('collision_free_success',COL['B8'])]:axs[0].plot([r['budget_per_10s'] for r in budget],[r[m] for r in budget],marker='o',label=m.replace('_',' '),color=c)
axs[0].set(xlabel='Allowed queries / team / 10 s',ylabel='Recorded episode rate',ylim=(0,1));axs[0].legend(fontsize=9)
axs[1].plot([r['budget_per_10s'] for r in budget],[r['queries'] for r in budget],marker='o',color=COL['P']);axs[1].set(xlabel='Allowed queries / team / 10 s',ylabel='Mean actual queries / episode')
savefig(fig,'F06_budget_tradeoff','Matched-subset budget frontier; descriptive means, no test-time operating-point selection.','tables/T05_matched_budget_frontier.csv')
# All stress groups as heatmaps, physical team size remains identified by condition.
conditions=sorted({r['condition_id'] for r in stress});sm=['B3','B6','P','A3'];fig,axs=plt.subplots(1,2,figsize=(11,8),layout='constrained')
for ax,m in zip(axs,['contact','success']):
 mat=np.full((len(conditions),len(sm)),np.nan)
 for i,c in enumerate(conditions):
  for j,method in enumerate(sm):
   match=[r for r in stress if r['condition_id']==c and r['method']==method]
   if match:mat[i,j]=match[0][m]
 im=ax.imshow(mat,vmin=0,vmax=1,cmap='YlGnBu',aspect='auto');ax.set_xticks(range(len(sm)),sm);ax.set_yticks(range(len(conditions)),[c.replace('_',' ') for c in conditions]);ax.set_title('Recorded '+m+' rate')
 for i in range(len(conditions)):
  for j in range(len(sm)):
   if np.isfinite(mat[i,j]):ax.text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if mat[i,j]>.65 else '#16343D')
 fig.colorbar(im,ax=ax,shrink=.65)
savefig(fig,'F07_robustness_and_scaling','All E05 robustness and actual-team-scaling groups. Empty cells were not allocated; methods and factors were not fully crossed.','tables/T06_robustness_rates.csv')
fig,axs=plt.subplots(1,3,figsize=(12,3.5),layout='constrained')
for ax,m,title in zip(axs,['wait_fraction','queries','bytes_sent'],['Waiting fraction','Queries per episode','Communication (MB / episode)']):
 rs=[next(r for r in main if r['panel']=='natural' and r['method']==method) for method in methods];vals=[r[m]/1e6 if m=='bytes_sent' else r[m] for r in rs]
 ax.bar(methods,vals,color=[COL[x] for x in methods]);ax.set_title(title);ax.grid(axis='y',alpha=.15)
savefig(fig,'F08_runtime_and_communication','Natural-panel resource trade-offs. Actual payload bytes and team query counts are recorded; waiting is not evidence of safe task completion.','tables/T01_primary_methods.csv')
rep=load(W/'audit/reproduction_comparison.json');fig,ax=plt.subplots(figsize=(7,3.8),layout='constrained')
labels=['contact','success','collision_free_success'];values=[rep['endpoints'][m]['exactly_equal']/419 for m in labels]
ax.bar([m.replace('_',' ') for m in labels],values,color=[COL['B7'],COL['P'],COL['B8']]);ax.set(ylim=(0,1.08),ylabel='Exact endpoint agreement')
for i,v in enumerate(values):ax.text(i,v+.02,f'{v:.1%}',ha='center')
savefig(fig,'F09_reproduction_agreement','419 fresh-environment reproduction runs; identical initial RGB hashes, non-identical timed closed-loop outcomes. Original and reproduction rows remain separate.','audit/reproduction_comparison.json')
fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
for label,color in [('safety_and_task',COL['P']),('task_only',COL['B8']),('A1_no_action',COL['B3']),('A2_collapsed',COL['B6']),('A3_no_lineage',COL['B7'])]:
 sub=[r for r in cal if r['variant']==label]
 for ax,m in zip(axs,['brier_success','response_nll']):ax.scatter([label]*len(sub),[r.get(m,np.nan) for r in sub],label=label,color=color,s=35)
for ax,title in zip(axs,['Calibration success Brier score','Calibration response NLL']):
 ax.set_title(title);ax.tick_params(axis='x',rotation=35);ax.grid(axis='y',alpha=.15)
savefig(fig,'F10_estimator_calibration','Separate development calibration, three training seeds per critic variant. No test-data calibration or reliable-risk claim is inferred.','tables/T13_estimator_calibration.csv')
# Keep an exact registry for claims and figure captions.
(W/'figures/FIGURE_CAPTIONS.json').write_text(json.dumps(catalog,indent=2))
(W/'tables/TABLE_CATALOG.json').write_text(json.dumps(tcatalog,indent=2))
(W/'audit/claim_to_result.json').write_text(json.dumps(joint,indent=2))
print(json.dumps({'figures':len(catalog),'table_groups':len(tcatalog),'primary_rows':len(rows),'E01':e1rows,'scaling_conditions':[r['condition_id'] for r in scaling]}))
