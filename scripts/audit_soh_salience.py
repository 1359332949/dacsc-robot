"""Recompute raw outcome counts and pairing contracts independently."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from scipy.stats import binomtest
ROOT=Path('/hy-tmp/patch-diag');OUT=ROOT/'runs/soh_salience_v1';ARMS=('frozen','statefix_soh','salience_soh')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
m=read(OUT/'manifest.json');s=read(OUT/'summary.json');d=read(OUT/'salience_diagnostics.json');tr=read(OUT/'training_complete.json')
assert s['pairs']==50 and s['episodes']==150 and tr['epochs']==30 and tr['updates']==6420
assert read(OUT/'preflight.json')['status']=='PASS' and read(OUT/'baseline_replay.json')['epoch1_state_dict_exact']
assert read(OUT/'uniform_weight_test.json')['status']=='PASS'
for f,h in m['code_sha256'].items():assert sha(ROOT/f)==h
for t,h in m['source_cache'].items():assert sha(ROOT/f'runs/soh_statefix_v1/source_cache/task{t}.pt')==h
assert sha(OUT/'salience_214.pt')==d['weights_sha256']
w=torch.load(OUT/'salience_214.pt',map_location='cpu',weights_only=False)['weights'];assert w.shape==(214,2,1024) and torch.isfinite(w).all() and (w>=0).all() and torch.allclose(w.mean(-1),torch.ones(214,2),atol=1e-6)
assert sha(OUT/'salience_soh.pt')==tr['checkpoint_sha256']
rows=[];replans=0
for c in m['cases']:
 p=OUT/'pairs'/(c['id']+'.json');v=read(p);rows.append(v)
 assert v['case']==c and v['seed']==0 and v['paired_initial_pixels_and_rng'] and sha(p)==s['raw_sha256'][p.name]
 assert v['checkpoints']=={'statefix_soh':m['old_sha256'],'salience_soh':tr['checkpoint_sha256']}
 a=v['arms']['frozen']
 for name,x in v['arms'].items():
  assert x['arm']==name and x['start']==a['start'] and x['observed_start']==a['observed_start'] and x['steps']==len(x['trace']) and 0<x['steps']<=220
  h=hashlib.sha256()
  for i,f in enumerate(x['trace']):
   act=np.asarray(f['action'],np.float32);assert f['step']==i and act.shape==(7,) and np.isfinite(act).all();h.update(act.tobytes());replans+=1
   g=f['gate']
   if name=='frozen':assert g is None
   else:assert g['ema_beta']==0 and g['accepted']==(g['score']>g['threshold']) and g['encoder_calls']==(4 if g['accepted'] else 2)
  assert h.hexdigest()==x['action_sha256']
  for e in x['rounding_events']:assert e['pixels']<=64 and e['max_lsb']<=1
  for xx,yy in zip(a['trace'],x['trace']):assert xx['rng_before']==yy['rng_before'] and xx['rng_after']==yy['rng_after']
for group,table in s['tables'].items():
 rr=[v for v in rows if group=='Total50' or v['case']['group']==group or v['case']['subgroup']==group]
 for key,result in table.items():
  an,bn=key.split('_vs_');a=np.asarray([v['arms'][an]['success'] for v in rr],bool);b=np.asarray([v['arms'][bn]['success'] for v in rr],bool)
  rescue=int((a&~b).sum());harm=int((~a&b).sum());p=float(binomtest(rescue,rescue+harm,.5).pvalue) if rescue+harm else 1.
  assert result['n']==len(rr) and result['success']==int(a.sum()) and result['reference_success']==int(b.sum()) and result['rescued']==rescue and result['harmed']==harm and result['p']==p
result=dict(status='PASS',pairs=50,episodes=150,replans=replans,source_maps=214,source_only=True,uniform_full_loss_and_gradient=True,baseline_epoch1_exact=True)
(OUT/'independent_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
