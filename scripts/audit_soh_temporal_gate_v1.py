"""Read-only independent automaton, pairing, hash and outcome audit."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
ROOT=Path('/hy-tmp/patch-diag');OUT=ROOT/'runs/soh_temporal_gate_v1'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
m=read(OUT/'manifest.json');s=read(OUT/'summary.json');pre=read(OUT/'preflight.json')
assert len(m['cases'])==s['triplets']==50 and s['episodes']==150 and pre['status']=='PASS'
for name,digest in m['code_sha256'].items():assert sha(ROOT/name)==digest
assert sha(ROOT/'runs/phase4_soh/soh_v2_ckpt.pt')==m['soh_sha256']
assert sha(ROOT/'runs/phase3_smolvla/spatial_init0_calib.npz')==m['calib_sha256']
rows=[];replans=0;off_exact=0;raw_checks=0;roundings=[]
for c in m['cases']:
 p=OUT/'pairs'/(c['id']+'.json');r=read(p);rows.append(r)
 assert r['case']==c and r['seed']==0 and r['weights_unchanged'] and r['paired_initial_pixels_and_rng']
 assert r['soh_sha256']==m['soh_sha256'] and r['calib_sha256']==m['calib_sha256'] and sha(p)==s['raw_sha256'][p.name]
 assert set(r['arms'])=={'frozen','soh_k1','soh_k3'}
 f=r['arms']['frozen']
 for name,a in r['arms'].items():
  assert a['start']==f['start'] and a['observed_start']==f['observed_start']
  assert a['arm']==name and a['policy_seed']==0 and a['finite_actions'] and 0<a['steps']<=220 and len(a['trace'])==a['steps']
  h=hashlib.sha256();streak=0;k=1 if name=='soh_k1' else 3
  for i,x in enumerate(a['trace']):
   act=np.asarray(x['action'],np.float32);assert x['step']==i and act.shape==(7,) and np.isfinite(act).all();h.update(act.tobytes());replans+=1
   if name!='frozen':
    g=x['gate'];exceeded=g['score']>g['threshold'];streak=streak+1 if exceeded else 0
    assert g['threshold']==m['protocol']['source_gate_table'][str(c['task_id'])]['threshold']
    assert g['raw_exceeded']==exceeded and g['exceedance_streak']==streak and g['confirmation_k']==k
    assert g['accepted']==(exceeded and streak>=k) and g['encoder_calls']==(4 if g['accepted'] else 2) and g['prefix_builds']==1 and g['ema_beta']==0
    assert g['decision_rule']=='source_consecutive';raw_checks+=1
  assert h.hexdigest()==a['action_sha256']
  for e in a['rounding_events']:assert e['pixels']<=64 and e['max_lsb']<=1;roundings.append(e)
  if name!='frozen':
   for x,y in zip(f['trace'],a['trace']):
    assert x['rng_before']==y['rng_before'] and x['rng_after']==y['rng_after']
    if x['snapshot']==y['snapshot'] and x['render_state']==y['render_state'] and not y['gate']['accepted']:
     assert np.array_equal(np.asarray(x['action'],np.float32),np.asarray(y['action'],np.float32));off_exact+=1
for comp,groups in s['tables'].items():
 a,b=comp.split('_vs_')
 for group in ('Clean','Lighting','Background','Sensor','Total50'):
  rr=[r for r in rows if group=='Total50' or r['case']['group']==group]
  f=np.array([r['arms'][b]['success'] for r in rr],bool);v=np.array([r['arms'][a]['success'] for r in rr],bool)
  res=int((~f&v).sum());harm=int((f&~v).sum());z=groups[group]
  assert z['reference_success']==int(f.sum()) and z['success']==int(v.sum()) and z['rescued']==res and z['harmed']==harm and z['net']==res-harm
  assert z['p']==(float(binomtest(res,res+harm,.5).pvalue) if res+harm else 1.)
result=dict(status='PASS',triplets=50,episodes=150,replans=replans,automaton_frame_checks=raw_checks,same_input_reject_exact_checks=off_exact,rounding_events=len(roundings),source_thresholds_unchanged=True,checkpoint_sha256=m['soh_sha256'])
(OUT/'independent_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
