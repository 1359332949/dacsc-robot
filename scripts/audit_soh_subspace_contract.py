"""Independent paired-source, training-budget and raw paired-rollout audit."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from scipy.stats import binomtest
ROOT=Path('/hy-tmp/patch-diag');OUT=ROOT/'runs/soh_subspace_contract_v1';ARMS=('raw_basis','normalized_basis')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
m=read(OUT/'manifest.json');s=read(OUT/'summary.json');r=read(OUT/'bases_receipt.json')
assert s['pairs']==50 and s['episodes']==100 and r['source_frames']==214 and r['gradient_views_per_arm']==856 and r['paired_rng'] and r['all_native_no_fallback']
assert read(OUT/'input_preflight.json')['new_basis_input_matches_native'] and read(OUT/'preflight.json')['status']=='PASS'
for f,h in m['code_sha256'].items():assert sha(ROOT/f)==h
for t,h in m['source_cache'].items():assert sha(ROOT/f'runs/soh_statefix_v1/source_cache/task{t}.pt')==h
orders=[];initial=[];weights={}
for arm in ARMS:
 assert sha(OUT/(arm+'.npz'))==r['basis_sha256'][arm]
 meta=read(OUT/arm/'training_complete.json');assert meta['epochs']==30 and meta['updates']==6420 and meta['source_frames']==214
 weights[arm]=sha(OUT/arm/'soh.pt');assert weights[arm]==meta['checkpoint_sha256']
 orders.append(meta['epoch_shuffle_sha256']);initial.append(read(OUT/arm/'initial_parameters.json')['learned_parameters_sha256'])
 for c in meta['native_input_checks']:assert c['images_exact'] and c['state_exact'] and c['language_exact']
 z=torch.load(OUT/arm/'soh.pt',map_location='cpu',weights_only=False)
 with np.load(OUT/(arm+'.npz')) as b:
  assert torch.equal(z['v_basis'],torch.from_numpy(b['v_basis'])) and torch.equal(z['eigenvalues'],torch.from_numpy(b['eigenvalues']))
assert orders[0]==orders[1] and initial[0]==initial[1]
rows=[];replans=0
for c in m['cases']:
 p=OUT/'pairs'/(c['id']+'.json');v=read(p);rows.append(v)
 assert v['case']==c and v['seed']==0 and v['paired_initial_pixels_and_rng'] and v['checkpoints']==weights and sha(p)==s['raw_sha256'][p.name]
 a,b=[v['arms'][x] for x in ARMS];assert a['start']==b['start'] and a['observed_start']==b['observed_start']
 for name,x in v['arms'].items():
  assert x['arm']==name and x['steps']==len(x['trace']) and 0<x['steps']<=220
  h=hashlib.sha256()
  for i,f in enumerate(x['trace']):
   act=np.asarray(f['action'],np.float32);assert f['step']==i and act.shape==(7,) and np.isfinite(act).all();h.update(act.tobytes());replans+=1
   g=f['gate'];assert g['ema_beta']==0 and g['accepted']==(g['score']>g['threshold']) and g['encoder_calls']==(4 if g['accepted'] else 2)
  assert h.hexdigest()==x['action_sha256']
  for e in x['rounding_events']:assert e['pixels']<=64 and e['max_lsb']<=1
 for x,y in zip(a['trace'],b['trace']):assert x['rng_before']==y['rng_before'] and x['rng_after']==y['rng_after']
for group in ('Total50','Clean','Lighting','Background','Sensor'):
 rr=[v for v in rows if group=='Total50' or v['case']['group']==group];a=np.array([v['arms'][ARMS[0]]['success'] for v in rr],bool);b=np.array([v['arms'][ARMS[1]]['success'] for v in rr],bool)
 res=int((~a&b).sum());harm=int((a&~b).sum());x=s['tables'][group]
 assert x['reference_success']==int(a.sum()) and x['success']==int(b.sum()) and x['rescued']==res and x['harmed']==harm and x['p']==(float(binomtest(res,res+harm,.5).pvalue) if res+harm else 1.)
result=dict(status='PASS',source_frames=214,gradient_views_per_arm=856,paired_noise_and_probes=True,same_initial_learned_parameters=True,same_epoch_shuffles=True,updates_per_arm=6420,pairs=50,episodes=100,replans=replans)
(OUT/'independent_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
