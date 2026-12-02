"""Independent evidence, training-stream, and four-arm raw rollout audit."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from scipy.stats import binomtest
ROOT=Path('/hy-tmp/patch-diag');OUT=ROOT/'runs/soh_salience_matched_v2'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
m=read(OUT/'manifest.json');s=read(OUT/'summary.json');initial=read(OUT/'initial_receipt.json')
assert sha(OUT/'initial.pt')==initial['sha256']
assert s['pairs']==50 and s['episodes']==200 and read(OUT/'training_pair_audit.json')['status']=='PASS'
assert read(OUT/'preflight.json')['status']=='PASS' and read(OUT/'uniform_weight_test.json')['status']=='PASS'
for f,h in m['code_sha256'].items():assert sha(ROOT/f)==h
for t,h in m['source_cache'].items():assert sha(ROOT/f'runs/soh_statefix_v1/source_cache/task{t}.pt')==h
mapfile=ROOT/'runs/soh_salience_v1/salience_214.pt';assert sha(mapfile)==m['map_sha256']
w=torch.load(mapfile,map_location='cpu',weights_only=False)['weights'];assert w.shape==(214,2,1024) and torch.isfinite(w).all() and (w>=0).all() and torch.allclose(w.mean(-1),torch.ones(214,2),atol=1e-6)
streams=[];checkpoints={'historical_statefix':m['historical_sha256']}
for arm in ('matched_unweighted','salience_soh'):
 tr=read(OUT/arm/'training_complete.json');assert tr['epochs']==30 and tr['updates']==6420 and tr['base_model_unchanged'] and tr['initial_sha256']==initial['learned_sha256']
 streams.append(read(OUT/arm/'training_stream.json'));assert len(streams[-1]['records'])==6420 and len(streams[-1]['epoch_shuffle_sha256'])==30
 assert sha(OUT/arm/'soh.pt')==tr['checkpoint_sha256'];checkpoints[arm]=tr['checkpoint_sha256']
 for epoch in range(1,31):
  receipt=read(OUT/arm/f'epoch{epoch}_stream.json');assert receipt['source_exposures']==epoch*214 and receipt['training_stream_sha256']==hashlib.sha256(json.dumps(streams[-1]['records'][:epoch*214],sort_keys=True).encode()).hexdigest()
assert streams[0]==streams[1]
rows=[]
for case in m['cases']:
 p=OUT/'pairs'/(case['id']+'.json');v=read(p);assert v['case']==case and v['seed']==0 and v['paired_initial_pixels_and_rng'] and v['checkpoints']==checkpoints and sha(p)==s['raw_sha256'][p.name]
 assert set(v['arms'])=={'frozen','matched_unweighted','salience_soh','historical_statefix'};rows.append(v)
replans=0;equal=0
for v in rows:
 f=v['arms']['frozen']
 for name,a in v['arms'].items():
  assert a['start']==f['start'] and a['observed_start']==f['observed_start'] and a['finite_actions']
  assert a['steps']==len(a['trace']) and 0<a['steps']<=220
  h=hashlib.sha256()
  for i,x in enumerate(a['trace']):
   action=np.asarray(x['action'],np.float32);assert x['step']==i and action.shape==(7,) and np.isfinite(action).all();h.update(action.tobytes());replans+=1
   if name=='frozen':assert x['gate'] is None
   else:
    g=x['gate'];assert g['ema_beta']==0 and g['encoder_calls']==(4 if g['accepted'] else 2) and g['accepted']==(g['score']>g['threshold'])
  assert h.hexdigest()==a['action_sha256']
  for e in a['rounding_events']:assert e['pixels']<=64 and e['max_lsb']<=1
  for x,y in zip(f['trace'],a['trace']):
   assert x['rng_before']==y['rng_before'] and x['rng_after']==y['rng_after']
   if name!='frozen' and x['snapshot']==y['snapshot'] and x['render_state']==y['render_state'] and not y['gate']['accepted']:
    assert np.array_equal(np.asarray(x['action'],np.float32),np.asarray(y['action'],np.float32));equal+=1
raw=dict(status='PASS',replans=replans,same_input_rejected_exact_checks=equal,parameter_versions='asserted inside code-hash-locked rollout and per-arm backbone hash checks')
for group,table in s['tables'].items():
 rr=[v for v in rows if group=='Total50' or v['case']['group']==group or v['case']['subgroup']==group]
 for key,result in table.items():
  an,bn=key.split('_vs_');a=np.asarray([v['arms'][an]['success'] for v in rr],bool);b=np.asarray([v['arms'][bn]['success'] for v in rr],bool)
  rescue=int((a&~b).sum());harm=int((~a&b).sum());p=float(binomtest(rescue,rescue+harm,.5).pvalue) if rescue+harm else 1.
  assert result['n']==len(rr) and result['success']==int(a.sum()) and result['reference_success']==int(b.sum()) and result['rescued']==rescue and result['harmed']==harm and result['p']==p
result=dict(status='PASS',pairs=50,episodes=200,source_frames=214,matched_training_updates_per_arm=6420,same_serialized_initial_weights=True,same_all_training_inputs=True,raw_audit=raw,historical_checkpoint_is_reference_only=True)
(OUT/'independent_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
