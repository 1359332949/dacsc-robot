"""Independent saved-evidence audit and fixed task-cluster interval report."""
from pathlib import Path
import numpy as np
from audit_smolvla_causal_source import read,write,sha
from probe_source_contraction import OUT,CENSUS,ORACLE,lock


def main():
 m=lock();e=read(OUT/'evaluation.json');c=read(OUT/'calibration.json');cap=read(OUT/'capture_receipt.json')
 assert e['status']=='COMPLETE' and e['parameters_buffers_versions_rng_unchanged'] and e['no_dev_blind']
 assert e['manifest_sha256']==c['manifest_sha256']==cap['manifest_sha256']==sha(OUT/'manifest.json')
 revision=read(OUT/'evaluation_revision.json')
 assert e['evaluation_revision_sha256']==sha(OUT/'evaluation_revision.json')
 assert revision['evaluation_code_sha256']==sha(OUT.parents[1]/'scripts/evaluate_source_contraction_v2.py')
 assert revision['operator_calibration_and_retention_thresholds_unchanged']
 assert read(OUT/'geometry_cache_diagnosis.json')['status']=='CONFIRMED_STALE_DERIVED_POSITION'
 assert e['preflight_sha256']==sha(OUT/'preflight.json') and read(OUT/'preflight.json')['status']=='PASS'
 assert read(OUT/'capture_numeric_audit.json')['status']=='PASS'
 assert len(e['clean'])==214 and len(e['textures'])==20
 assert {(r['task'],r['style']) for r in e['textures']}=={(t,s) for t in range(10) for s in ('table','scene')}
 assert len(c['inner_folds'])==180
 for r in c['inner_folds']:assert set(r['fit_tasks'])==set(range(10))-{r['outer'],r['inner']}
 primal=[];moment=[]
 for t in range(10):
  path=OUT/'capture'/f'task{t}.npz';assert sha(path)==cap['files'][str(t)]
  with np.load(path) as z:x=z['features'].astype(np.float64);a=z['actions']
  rows=read(CENSUS/'tasks'/f'task{t}.json')['rows']
  assert len(rows)==len(a)
  for i,r in enumerate(rows):
   assert np.array_equal(a[i,0],np.array(r['executed_first_action'],dtype=np.float32))
   primal.append([t,i])
  with np.load(CENSUS/'stats'/f'task{t}.npz') as s:
   for v in range(2):
    sx=x[:,v].sum((0,1));ref=s[f'post_v{v}_sx'];err=float(np.max(np.abs(sx-ref)))
    assert err==0,(t,v,err);moment.append(dict(task=t,view=v,sum_max_error=err))
 for r in e['clean']:
  for arm in ('candidate','control'):
   assert len(r[arm]['gate'])==2
   for v,g in enumerate(r[arm]['gate']):
    assert np.isfinite(g['score']) and 0<=g['alpha']<.5
    assert g['passthrough']==(g['score']<=c['radii'][r['task']][v])
   assert all(np.isfinite(v) and v>=0 for v in r[arm]['error'].values())
 assert all(r['oracle_action_replay_bit_exact'] for r in e['textures'])
 source={arm:dict(full_chunk_bit_exact=sum(r[arm]['native_bit_exact'] for r in e['clean']),first6_changed_frames=sum(any(v>0 for v in r[arm]['error'].values()) for r in e['clean']),active_frames=sum(any(not g['passthrough'] for g in r[arm]['gate']) for r in e['clean']),
  max_xyz_drift=max(r[arm]['error']['xyz'] for r in e['clean']),max_rotation_drift=max(r[arm]['error']['rotation'] for r in e['clean']),
  active_views=sum(not g['passthrough'] for r in e['clean'] for g in r[arm]['gate'])) for arm in ('candidate','control')}
 # Native raw distance was computed on float32 arrays; JSON candidate arrays
 # were promoted to float64. Recompute baseline from the sealed action replay
 # in float64 as well, preserving original raw error values and drift audit.
 precision=[]
 for r in e['textures']:
  original=read(ORACLE/'tasks'/f"task{r['task']}.json")
  clean=np.asarray(original['clean_action'],dtype=np.float64)
  shifted=np.asarray(original['results'][r['style']]['arms']['Shift']['action'],dtype=np.float64)
  for comp,sl in [('xyz',slice(0,3)),('rotation',slice(3,6))]:
   baseline=float(np.linalg.norm(shifted[sl]-clean[sl]));old=r['shift'][comp]
   assert abs(baseline-old)<1e-6*max(1.,baseline)
   precision.append(dict(task=r['task'],style=r['style'],component=comp,raw_float32_norm=old,canonical_float64_norm=baseline))
   r['shift'][comp]=baseline
   for arm in ('candidate','control'):
    if all(g['passthrough'] for g in r[arm]['gate']):assert r[arm]['error'][comp]==baseline
 texture={};rng=np.random.default_rng(20261204);sample=rng.integers(0,10,(10000,10))
 for comp in ('xyz','rotation'):
  totals=np.array([[sum(r['shift'][comp] for r in e['textures'] if r['task']==t),
   sum(r['candidate']['error'][comp] for r in e['textures'] if r['task']==t),
   sum(r['control']['error'][comp] for r in e['textures'] if r['task']==t)] for t in range(10)])
  boot=totals[sample].sum(1);base,cand,ctrl=totals.sum(0);assert base>0 and (boot[:,0]>0).all()
  recovery=1-boot[:,1]/boot[:,0];adv=(boot[:,2]-boot[:,1])/boot[:,0]
  texture[comp]=dict(shift_error_sum=float(base),candidate_error_sum=float(cand),control_error_sum=float(ctrl),
   candidate_recovery=float(1-cand/base),control_recovery=float(1-ctrl/base),candidate_recovery_ci95=np.quantile(recovery,[.025,.975]).tolist(),
   advantage_over_control=float((ctrl-cand)/base),advantage_ci95=np.quantile(adv,[.025,.975]).tolist(),
   active_views=sum(not g['passthrough'] for r in e['textures'] for g in r['candidate']['gate']))
 activity=read(OUT/'geometry_activity.json');assert activity['status']=='PASS' and activity['manifest_sha256']==sha(OUT/'manifest.json')
 av={(r['task'],r['axis'],r['offset']):r for r in activity['rows'] if r['axis']>=0}
 assert set(av)=={(r['task'],r['axis'],r['offset']) for r in e['geometry']}
 for row in e['geometry']:
  other=av[row['task'],row['axis'],row['offset']];assert other['status']==row['status']
  assert set(other['contacts'])==set(row['contacts'])
  assert all(abs(other['contacts'][key]-row['contacts'][key])<1e-12 for key in row['contacts'])
 valid=[r for r in e['geometry'] if r['status']=='VALID'];responses=[r['responses']['candidate']['xyz'] for r in valid]
 defined=[r for r in responses if r['cosine'] is not None and r['amplitude'] is not None]
 geo=dict(total=len(e['geometry']),valid=len(valid),excluded=len(e['geometry'])-len(valid),defined_xyz=len(defined),active_views=sum(not g['passthrough'] for r in activity['rows'] if r['status']=='VALID' for g in r['gate']),valid_tasks=sorted(set(r['task'] for r in valid)),
  minimum_cosine=min((r['cosine'] for r in defined),default=None),amplitude_range=[min((r['amplitude'] for r in defined),default=None),max((r['amplitude'] for r in defined),default=None)])
 gates=dict(clean=source['candidate']['full_chunk_bit_exact']==214,
  geometry=set(r['task'] for r in valid)==set(range(10)) and len(defined)==len(valid) and all(r['cosine']>.99 and .99<=r['amplitude']<=1.01 for r in defined),
  texture=texture['xyz']['candidate_recovery']>0 and texture['xyz']['advantage_ci95'][0]>0)
 audit=dict(status='PASS',scope='independent saved-evidence consistency,not a second rollout',manifest_sha256=sha(OUT/'manifest.json'),
  evaluation_sha256=sha(OUT/'evaluation.json'),evaluation_revision_sha256=sha(OUT/'evaluation_revision.json'),calibration_sha256=sha(OUT/'calibration.json'),native_census_first_actions_bit_exact=len(primal),capture_numeric_audit_sha256=sha(OUT/'capture_numeric_audit.json'),
  distance_precision_alignment=precision,inactive_texture_errors_exact_at_float64=True,geometry_activity_sha256=sha(OUT/'geometry_activity.json'),source_feature_sum_checks=moment,inner_fits_exclude_both_tasks=True,oracle_clean_shift_action_replays=40)
 write(OUT/'independent_audit.json',audit)
 summary=dict(audit_status='PASS',audit_sha256=sha(OUT/'independent_audit.json'),manifest_sha256=sha(OUT/'manifest.json'),
  clean=source,texture=texture,geometry=geo,gates=gates,admitted=all(gates.values()),
  euclidean_full_strength_map_norm_range=[min(r['euclidean_full_strength_map_norm'] for r in c['fits']),max(r['euclidean_full_strength_map_norm'] for r in c['fits'])],
  scope='known-style source-state finite diagnostic;no correctness,success,unseen-style or blanket impossibility claim')
 write(OUT/'summary.json',summary);plot(e,summary);print(summary,flush=True)


def plot(e,summary):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
 for v in range(2):
  curves=np.array([r['localization'][v]['cumulative_high_to_low'] for r in e['textures']])
  x=np.arange(1,961)/960;axes[0].plot(x,np.median(curves,0),label=f'view{v}')
  axes[0].fill_between(x,curves.min(0),curves.max(0),alpha=.15)
 axes[0].plot([0,1],[0,1],':',color='gray');axes[0].set(xlabel='Fraction of dimensions (high to low action eigenvalue)',ylabel='Whitened texture-shift energy',title='20 known-style source pairs');axes[0].legend()
 for i,arm in enumerate(('candidate','control')):
  vals=[r[arm]['error']['xyz']-r['shift']['xyz'] for r in e['textures']]
  axes[1].scatter(np.arange(20)+i*.15,vals,s=22,label=arm,alpha=.75)
 axes[1].axhline(0,color='gray',linestyle=':');axes[1].set(xlabel='Source task/style pair',ylabel='XYZ command error change vs Shift',title='Negative = closer to Clean Frozen');axes[1].legend()
 vals=[r['candidate']['error']['xyz'] for r in e['clean']]
 colors=['#b6342c' if any(not g['passthrough'] for g in r['candidate']['gate']) else '#999999' for r in e['clean']]
 axes[2].scatter(np.arange(len(vals)),vals,c=colors,s=10);axes[2].set(xlabel='Held-source frame index',ylabel='XYZ command drift from Frozen',title='214 Clean frames (red = active gate)')
 fig.suptitle('Finite contraction diagnostic | source only; action distance is not success')
 fig.savefig(OUT/'finite_diagnostic.png',dpi=150);plt.close(fig)

if __name__=='__main__':main()
