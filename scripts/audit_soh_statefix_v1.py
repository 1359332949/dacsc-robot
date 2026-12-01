"""Read-only checks for corrected-training checkpoints and paired closed loop."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
ROOT=Path('/hy-tmp/patch-diag');OUT=ROOT/'runs/soh_statefix_v1'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
m=read(OUT/'manifest.json');s=read(OUT/'summary.json');t=read(OUT/'training_complete.json');cache=read(OUT/'source_cache_receipt.json')
assert cache['total']==214 and [r['n'] for r in cache['tasks']]==[15,19,32,15,22,32,22,19,17,21]
for r in cache['tasks']:
 assert r['init_index']==0 and r['cache_sha256']==sha(OUT/'source_cache'/f"task{r['task']}.pt")
 for c in r['native_checks']:assert c['images_exact'] and c['state_exact'] and c['language_exact'] and c['masks_exact']
assert sha(ROOT/'runs/phase4_soh/subspace_7dof_init0.npz')==m['subspace_sha256']==t['subspace_sha256']
assert sha(OUT/'soh_statefix.pt')==t['new_soh_sha256']
assert sha(ROOT/'runs/phase4_soh/soh_v2_ckpt.pt')==t['old_soh_sha256']==m['old_soh_sha256']
for f,h in m['code_sha256'].items():assert sha(ROOT/f)==h
assert read(OUT/'preflight.json')['status']=='PASS'
rows=[];replans=0
for c in m['cases']:
 p=OUT/'pairs'/(c['id']+'.json');r=read(p);rows.append(r)
 assert r['case']==c and r['seed']==0 and r['paired_initial_pixels_and_rng'] and sha(p)==s['raw_sha256'][p.name]
 assert r['checkpoints']==dict(old_soh=t['old_soh_sha256'],statefix_soh=t['new_soh_sha256'])
 a,b=r['arms']['old_soh'],r['arms']['statefix_soh'];assert a['start']==b['start'] and a['observed_start']==b['observed_start']
 for name,v in r['arms'].items():
  assert v['arm']==name and v['steps']==len(v['trace']) and 0<v['steps']<=220 and v['finite_actions']
  h=hashlib.sha256()
  for i,x in enumerate(v['trace']):
   act=np.asarray(x['action'],np.float32);assert x['step']==i and act.shape==(7,) and np.isfinite(act).all();h.update(act.tobytes());replans+=1
   g=x['gate'];assert g['ema_beta']==0 and g['accepted']==(g['score']>g['threshold']) and g['encoder_calls']==(4 if g['accepted'] else 2)
  assert h.hexdigest()==v['action_sha256']
  for e in v['rounding_events']:assert e['pixels']<=64 and e['max_lsb']<=1
 for x,y in zip(a['trace'],b['trace']):assert x['rng_before']==y['rng_before'] and x['rng_after']==y['rng_after']
assert len(rows)==50
for group in ('Total50','Clean','Lighting','Background','Sensor'):
 rr=[r for r in rows if group=='Total50' or r['case']['group']==group];a=np.array([r['arms']['old_soh']['success'] for r in rr],bool);b=np.array([r['arms']['statefix_soh']['success'] for r in rr],bool)
 res=int((~a&b).sum());harm=int((a&~b).sum());x=s['tables'][group]
 assert x['reference_success']==int(a.sum()) and x['success']==int(b.sum()) and x['rescued']==res and x['harmed']==harm and x['p']==(float(binomtest(res,res+harm,.5).pvalue) if res+harm else 1.)
v=dict(status='PASS',pairs=50,episodes=100,replans=replans,source_frames=214,native_input_checks=20,subspace_unchanged=True,historical_pixelwise_identity_proven=False)
(OUT/'independent_audit.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
