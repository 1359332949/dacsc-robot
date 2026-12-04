"""Independent read-only NumPy audit of Lighting30 source fits and raw traces.

No model inference, producer imports or gate fitting on trajectory outcomes.
Source refits merely verify the sealed source-only numbers. Plots show ALL30.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def ref(x):return np.quantile(x,.5,axis=0),np.maximum(np.quantile(x,.75,axis=0)-np.quantile(x,.25,axis=0),1e-6)
def score(x,r):return np.maximum((r[0]-x)/r[1],0).max(-1).mean(-1)
def array_hash(x):
 x=np.ascontiguousarray(x)
 return hashlib.sha256(str(x.dtype).encode()+str(x.shape).encode()+x.tobytes()).hexdigest()

def stats(rows,field):
 vals=[f for r in rows for f in r['trace']]
 select=lambda f: f['deep'] if field=='deep' else f[field]['combined']
 n=sum(bool(select(f)) for f in vals)
 return dict(accepted=n,replans=len(vals),pooled_rate=n/len(vals),mean_episode_rate=float(np.mean([sum(select(f) for f in r['trace'])/r['steps'] for r in rows])))

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root;repo=root.parents[1]
 m=read(root/'manifest.json');s=read(root/'summary.json');base=read(root/'preflight.json');producer=read(root/'raw_audit.json')
 assert sha(root/'manifest.json')==s['manifest_sha256']==base['manifest_sha256'] and base['status']=='PASS'
 assert sha(root/'raw_audit.json')==s['audit_sha256'] and s['audit_status']=='PASS'
 source=read(root/'source_measurements.json');fits={k:read(root/(k+'_source_fit.json')) for k in ('absolute','weber')}
 assert len(source['rows'])==source['total']==214
 raw={t:np.asarray([r['weber'] for r in source['rows'] if r['task']==t]) for t in range(10)}
 refit_error=0.
 for t in range(10):
  f=fits['weber'][str(t)];outer=set(range(10))-{t};assert set(f['outer_tasks'])==outer
  values=[]
  for h,inner in f['inner_tasks'].items():
   assert set(inner)==outer-{int(h)};values.extend(score(raw[int(h)],ref(np.concatenate([raw[k] for k in inner]))))
  mu,sd=ref(np.concatenate([raw[k] for k in sorted(outer)]))
  for expected,actual in ((mu,f['median']),(sd,f['scale']),(np.quantile(values,.95),f['threshold'])):
   refit_error=max(refit_error,float(np.abs(np.asarray(expected)-np.asarray(actual)).max()))
   assert np.allclose(expected,actual,atol=2e-5,rtol=2e-5)
 assert sha(root/'absolute_source_fit.json')==m['assets']['runs/soh_competence_audit_v1/source_fit.json']
 rows=[];score_error=0.;historical_first={};rounding_diagnostics=[];keyframes=0
 for job in m['jobs']:
  path=root/'episodes'/(job['id']+'.json');r=read(path)
  assert sha(path)==producer['files'][job['id']] and r['job']==job and r['manifest_sha256'] in [sha(root/'manifest.json'),*m.get('accepted_parent_manifest_sha256',[])]
  assert r['steps']==len(r['trace']) and 0<r['steps']<=220
  assert r['model_parameter_sha256']==base['parameter_sha256'] and r['normalization_sha256']==base['normalization_sha256'] and r['versions_unchanged']
  history_path=repo/'runs/phase4_closeout_20261201/safety/pairs'/(job['id']+'.json')
  assert sha(history_path)==m['historical_raw_sha256'][job['id']]
  history=read(history_path);oldf=history['arms']['frozen'];oldsoh=history['arms']['soh'];ah=hashlib.sha256()
  assert oldf['start']==oldf['observed_start']
  for field in ('sim','eef','quat','gripper'):assert r['initial_snapshot'][field]==oldf['start'][field]
  assert r['trace'][0]['render_state']==oldf['trace'][0]['render_state']
  for field,view in [('agent','agentview_image'),('wrist','robot0_eye_in_hand_image')]:
   if r['initial_snapshot'][field]!=oldf['start'][field]:
    evidence=[e for e in oldf['rounding_events'] if e['step']==0 and e['view']==view and e['native_sha256']==r['initial_snapshot'][field] and e['canonical_sha256']==oldf['start'][field] and e['physical_hash']==r['initial_snapshot']['sim'] and e['render_hash']==r['trace'][0]['render_state'] and 0<e['pixels']<=64 and 0<e['max_lsb']<=1]
    assert len(evidence)==1,'Unknown initial RGB difference' 
  for step,f in enumerate(r['trace']):
   assert f['step']==step and f['native_calls']==dict(encoder=2,prefill=1,flow=10)
   action=np.asarray(f['action'],np.float32);assert action.shape==(7,) and np.isfinite(action).all();ah.update(action.tobytes())
   assert bool(f['deep_score']>f['deep_threshold'])==f['deep']
   assert abs(float(np.mean(f['R12_views']))-f['deep_score'])<1e-7
   if step:assert r['trace'][step-1]['rng_after']==f['rng_before']
   for candidate in ('absolute','weber'):
    fit=fits[candidate][str(job['case']['task_id'])];g=f[candidate]
    val=float(score(np.asarray(g['features']),(np.asarray(fit['median']),np.asarray(fit['scale']))))
    score_error=max(score_error,abs(val-g['score']));assert np.isclose(val,g['score'],rtol=2e-5,atol=2e-5)
    assert g['threshold']==fit['threshold'] and bool(val>fit['threshold'])==g['optical']
    assert g['combined']==(g['optical'] and f['deep'])
   if step<len(oldf['trace']):
    hf=oldf['trace'][step];comparison=f['historical_comparison']
    assert comparison['same_snapshot']==(f['snapshot']==hf['snapshot'])
    assert comparison['same_render_state']==(f['render_state']==hf['render_state'])
    assert comparison['action_bit_exact']==bool(np.array_equal(action,np.asarray(hf['action'],np.float32)))
    assert f['rng_before']==hf['rng_before'] and f['rng_after']==hf['rng_after']
  assert ah.hexdigest()==r['action_sha256'] and r['full_historical_action_hash_equal']==(r['action_sha256']==oldf['action_sha256'])
  assert sha(root/'progress'/(job['id']+'.jsonl'))==r['progress_sha256']
  for k in r['keyframes']:
   pth=root/k['path'];assert sha(pth)==k['sha256'];keyframes+=1
   with np.load(pth,allow_pickle=False) as z:
    for name,label in [('agentview_image','agent'),('robot0_eye_in_hand_image','wrist')]:
     assert array_hash(z[name])==k['snapshot'][label]==r['trace'][k['step']]['snapshot'][label]
  first=next((f for f in r['trace'] if f['historical_comparison']['available'] and not f['historical_comparison']['same_snapshot']),None)
  if first:
   diffs=[k for k in first['snapshot'] if first['snapshot'][k]!=oldf['trace'][first['step']]['snapshot'][k]]
   events=[e for e in oldf['rounding_events'] if e['step']==first['step']]
   matching=[]
   for e in events:
    view={'agentview_image':'agent','robot0_eye_in_hand_image':'wrist'}[e['view']]
    matching.append(dict(view=view,pixels=e['pixels'],max_lsb=e['max_lsb'],current_matches_old_precanonical=first['snapshot'][view]==e['native_sha256'],
       old_matches_canonical=oldf['trace'][first['step']]['snapshot'][view]==e['canonical_sha256']))
   rounding_diagnostics.append(dict(episode=job['id'],first_difference=first['step'],different_snapshot_fields=diffs,
     same_render=first['historical_comparison']['same_render_state'],matching_legacy_events=matching,
     qualification='Do not infer LSB magnitude without matching original/canonical images or logged native hash'))
  if job['id'] in m['historical_harmed_episode_ids']:
   at=next(f['step'] for f in oldsoh['trace'] if f['gate']['accepted'])
   now=r['trace'][at] if at<len(r['trace']) else None;then=oldsoh['trace'][at]
   prefix_same=at<=len(r['trace']) and all(np.array_equal(np.asarray(x['action'],np.float32),np.asarray(y['action'],np.float32)) for x,y in zip(r['trace'][:at],oldsoh['trace'][:at]))
   matched=now is not None and now['snapshot']==then['snapshot'] and now['render_state']==then['render_state'] and now['rng_before']==then['rng_before'] and prefix_same
   historical_first[job['id']]=dict(old_first_intervention_step=at,prefix_actions_identical=prefix_same,observation_exactly_matched=matched,
      absolute_would_accept=now['absolute']['combined'] if matched else None,weber_would_accept=now['weber']['combined'] if matched else None,
      qualification='Same-first-input counterfactual decision only;not new gated trajectory or success')
  rows.append(r)
 assert len(rows)==30 and sum(r['success'] for r in rows)==s['native_Frozen_success']
 for k,name in [('deep','deep_Frozen'),('absolute','absolute'),('weber','weber')]:
  recalculated=stats(rows,k);recorded=s['rates_on_new_Frozen_paths'][name]
  for key,v in recalculated.items():assert np.isclose(v,recorded[key],atol=1e-12)
 t0=[read(p) for p in (root/'t0').glob('*.json')];assert len(t0)==50
 for candidate in ('absolute','weber'):
  for group,g in s['t0'][candidate].items():
   rr=[r for r in t0 if r['case']['group']==group or r['case']['subgroup']==group]
   assert len(rr)==g['n'] and sum(r[candidate]['combined'] for r in rr)==g['combined']
  eligible=s['t0'][candidate]['Sensor']['combined']>=18 and s['t0'][candidate]['Background']['combined']<=2 and stats(rows,candidate)['pooled_rate']<=.03
  assert eligible==s['decision']['eligible_by_fixed_counts_and_Frozen_rate'][candidate]
 clusters=sorted({r['job']['case']['task_id'] for r in rows});draws=np.random.default_rng(2026120401).integers(0,len(clusters),(10000,len(clusters)));ci={}
 for k in ('deep','absolute','weber'):
  nums=[];dens=[]
  for t in clusters:
   rr=[r for r in rows if r['job']['case']['task_id']==t];d=stats(rr,k);nums.append(d['accepted']);dens.append(d['replans'])
  samples=np.asarray(nums)[draws].sum(1)/np.asarray(dens)[draws].sum(1)
  ci[k]=np.percentile(samples,[2.5,97.5]).tolist()
 result=dict(status='PASS',script_sha256=sha(Path(__file__)),manifest_sha256=sha(root/'manifest.json'),summary_sha256=sha(root/'summary.json'),
  episodes=30,replans=sum(r['steps'] for r in rows),keyframes_verified=keyframes,all_native_calls_2_1_10=True,
  max_source_refit_difference=refit_error,max_shadow_score_difference=score_error,
  source_task_exclusion=True,all_counts_and_fixed_decisions_match=True,
  historical_first_intervention_checks=historical_first,historical_reproduction_diagnostics=rounding_diagnostics,
  task_cluster95_rates=ci,no_extra_policy_inference=True,
  limitation='Historical replication qualifications remain separate;bootstrap intervals on correlated observations are not safety certificates')
 (root/'external_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ('historical_reproduction_diagnostics',)},indent=2))
 plots(root,rows,m)


def plots(root,rows,m):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(6,5,figsize=(17,16),sharey=True)
 maximum=max(max(f['absolute']['score']/f['absolute']['threshold'],f['weber']['score']/f['weber']['threshold'],f['deep_score']/f['deep_threshold']) for r in rows for f in r['trace'])
 for ax,r in zip(axes.flat,rows):
  tr=r['trace'];x=[f['step'] for f in tr]
  for name,color in [('deep','black'),('absolute','#d55e00'),('weber','#0072b2')]:
   y=[f['deep_score']/f['deep_threshold'] if name=='deep' else f[name]['score']/f[name]['threshold'] for f in tr]
   ax.plot(x,y,color=color,lw=.8,label=name)
  ax.axhline(1,color='gray',ls='--',lw=.6);ax.set_yscale('symlog',linthresh=1);ax.set_ylim(0,maximum*1.05)
  a=sum(f['absolute']['combined'] for f in tr);w=sum(f['weber']['combined'] for f in tr)
  ax.set_title(f"{r['job']['id'].replace('_light_asset_i1','')} | abs/web {a}/{w}",fontsize=8)
  ax.grid(alpha=.15)
 axes[0,0].legend(fontsize=7);fig.supxlabel('Frozen replan step');fig.supylabel('Score / source-only threshold; lines are diagnostics, not applied adaptations')
 fig.suptitle('All30 native Frozen Lighting trajectories | no SOH application',fontsize=14)
 fig.tight_layout(rect=(.02,.02,1,.98));fig.savefig(root/'all30_shadow_curves.png',dpi=150);plt.close(fig)
 harmed=[r for r in rows if r['job']['id'] in m['historical_harmed_episode_ids']]
 fig,axes=plt.subplots(3,1,figsize=(12,8))
 for ax,r in zip(axes,harmed):
  x=[f['step'] for f in r['trace']]
  for key,color in [('deep','black'),('absolute','#d55e00'),('weber','#0072b2')]:
   yy=[f['deep_score']/f['deep_threshold'] if key=='deep' else f[key]['score']/f[key]['threshold'] for f in r['trace']]
   ax.plot(x,yy,color=color,label=key)
  ax.axhline(1,color='gray',ls='--');ax.set_yscale('symlog',linthresh=1);ax.set_title(r['job']['id']);ax.legend();ax.grid(alpha=.15)
 fig.suptitle('Three historically harmed episodes: diagnostics on NEW Frozen paths')
 fig.supxlabel('Frozen replan step');fig.supylabel('Score / source-only threshold');fig.tight_layout();fig.savefig(root/'historical_harmed_shadow_curves.png',dpi=150);plt.close(fig)

if __name__=='__main__':main()
