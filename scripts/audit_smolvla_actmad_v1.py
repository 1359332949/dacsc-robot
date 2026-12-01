"""Independent raw evidence audit for the explicit LN-only ActMAD-inspired control."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
ROOT=Path('/hy-tmp/patch-diag');OUT=ROOT/'runs/smolvla_actmad_v1'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
m=read(OUT/'manifest.json');s=read(OUT/'summary.json');pre=read(OUT/'preflight.json')
assert pre['status']=='PASS' and pre['zero_lr_action_exact'] and pre['post_close_action_exact'] and pre['all_parameter_bytes_restored']
for f,h in m['code_sha256'].items():assert sha(ROOT/f)==h
assert sha(ROOT/'runs/phase3_smolvla/spatial_init0_calib.npz')==m['calib_sha256']
rows=[];updates=0;replans=0;off_exact=0
for c in m['cases']:
 p=OUT/'pairs'/(c['id']+'.json');r=read(p);rows.append(r)
 assert r['case']==c and r['seed']==0 and r['paired_initial_pixels_and_rng'] and r['all_episode_parameter_hash']==pre['full_parameter_sha256']
 assert s['raw_sha256'][p.name]==sha(p) and c['init_index']==1 and c['severity']==3
 f=r['arms']['frozen']
 for name,a in r['arms'].items():
  assert a['start']==f['start'] and a['observed_start']==f['observed_start'] and a['steps']==len(a['trace']) and 0<a['steps']<=220
  h=hashlib.sha256()
  for i,x in enumerate(a['trace']):
   action=np.asarray(x['action'],np.float32);assert x['step']==i and action.shape==(7,) and np.isfinite(action).all();h.update(action.tobytes());replans+=1
   if name=='actmad':
    u=x['adaptation'];assert u['updated'] and u['steps']==i+1 and u['lr']==1e-4 and u['parameter_l2']>0 and u['nonzero_grad_tensors']>0 and np.isfinite(u['loss'])
    assert {(y['layer'],y['view']) for y in u['view_stats']}=={(l,v) for l in (3,6,9,12) for v in (0,1)};updates+=1
   if name=='soh':
    g=x['gate'];assert g['ema_beta']==0 and g['encoder_calls']==(4 if g['accepted'] else 2) and g['accepted']==(g['score']>g['threshold'])
  assert h.hexdigest()==a['action_sha256']
  for e in a['rounding_events']:assert e['pixels']<=64 and e['max_lsb']<=1
  if name=='actmad':
   v=a['restoration'];assert all(v[k] for k in ('layernorm_values_exact','non_layernorm_versions_unchanged','all_requires_grad_false','all_grad_none','optimizer_state_cleared')) and v['updates']==a['steps']
  if name!='frozen':
   for x,y in zip(f['trace'],a['trace']):
    assert x['rng_before']==y['rng_before'] and x['rng_after']==y['rng_after']
    if name=='soh' and x['snapshot']==y['snapshot'] and x['render_state']==y['render_state'] and not y['gate']['accepted']:
     assert np.array_equal(np.asarray(x['action'],np.float32),np.asarray(y['action'],np.float32));off_exact+=1
for comp,groups in s['tables'].items():
 a,b=comp.split('_vs_');v=groups['Sensor20'];f=np.array([r['arms'][b]['success'] for r in rows],bool);g=np.array([r['arms'][a]['success'] for r in rows],bool)
 res=int((~f&g).sum());harm=int((f&~g).sum());assert v['reference_success']==int(f.sum()) and v['success']==int(g.sum()) and v['rescued']==res and v['harmed']==harm
 assert v['p']==(float(binomtest(res,res+harm,.5).pvalue) if res+harm else 1.)
r=dict(status='PASS',triplets=len(rows),episodes=3*len(rows),replans=replans,online_updates=updates,soh_same_input_off_checks=off_exact,
 exact_full_parameter_restore_each_episode=True,paired_rng_prefix=True,code_files_verified=len(m['code_sha256']))
(OUT/'independent_audit.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
