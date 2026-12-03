"""Independent technical audit;historical-source qualification remains FAIL."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
ROOT=Path('/hy-tmp/patch-diag');OUT=ROOT/'runs/soh_spatial9_confirmation_v3';TASKS={0,1,2,4,5,6,7,8,9}
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
m=read(OUT/'manifest.json');pre=read(OUT/'preflight.json');assert pre['status']=='PASS' and pre['manifest_sha256']==sha(OUT/'manifest.json')
assert m['historical_qualification']['original_zero_exposure_audit_status']=='FAIL' and not m['historical_qualification']['zero_historical_exposure_claim']
assert m['protocol']['pairs']==135 and m['protocol']['episodes']==270 and m['protocol']['max_steps']==220 and m['protocol']['E']==1
for f,h in m['code_sha256'].items():assert sha(ROOT/f)==h,f
for a in m['assets'].values():assert sha(ROOT/a['path'])==a['sha256']==a['expected']
original=ROOT/'runs/soh_spatial9_heldout_v1/overlap_audit.json';assert sha(original)==m['historical_qualification']['original_audit_sha256'] and read(original)['status']=='FAIL'
for rr in pre['renderers']:assert rr['vendor']=='NVIDIA Corporation' and 'RTX 3090' in rr['renderer'] and rr['noise']==0
assert pre['CPU_numpy_pixel_scaling_verified'] and all(d['input_device'].startswith('cuda') and d['output_device'].startswith('cuda') for d in pre['state_normalization_devices'])
assert len(list((OUT/'pairs').glob('*.json')))==135
rows=[];replans=0;identities=0;native_calls=0;roundings=0
for idx,c in enumerate(m['cases']):
 assert c['task_id'] in TASKS and 10<=c['init_index']<=19
 path=OUT/'pairs'/(c['id']+'.json');r=read(path);rows.append(r)
 assert r['case']==c and r['seed']==0 and r['manifest_sha256']==sha(OUT/'manifest.json') and r['checkpoint_sha256']==m['assets']['soh']['sha256'] and not r['historical_zero_exposure_claim']
 assert r['base_model_sha256']==pre['base_model_sha256'] and r['soh_module_sha256']==pre['soh_module_sha256']
 assert r['order']==(['frozen','soh'] if idx%2==0 else ['soh','frozen'])
 f=r['arms']['frozen'];g=r['arms']['soh'];assert f['start']==g['start'] and f['observed_start']==g['observed_start'] and f['trace'][0]['render_state']==g['trace'][0]['render_state']
 for name,a in r['arms'].items():
  assert a['finite_actions'] and a['weights_frozen_and_versions_unchanged'] and 0<a['steps']<=220 and a['steps']==len(a['trace'])
  ren=a['renderer'];assert ren['vendor']=='NVIDIA Corporation' and 'RTX 3090' in ren['renderer'] and ren['noise']==0
  access=read(OUT/'access'/(c['id']+'_'+name+'.json'));assert access['policy_input_access_entered'] and access['case']==c and access['manifest_sha256']==sha(OUT/'manifest.json')
  h=hashlib.sha256()
  for i,x in enumerate(a['trace']):
   act=np.asarray(x['action'],np.float32);assert act.shape==(7,) and np.isfinite(act).all() and x['step']==i;h.update(act.tobytes());replans+=1
   if name=='frozen':assert x['gate'] is None;enc=2
   else:
    gate=x['gate'];assert gate['ema_beta']==0 and gate['accepted']==(gate['score']>gate['threshold']) and gate['encoder_calls']==(4 if gate['accepted'] else 2);enc=gate['encoder_calls']
   assert x['native_call_counts']==dict(encoder=enc,prefill=1,flow=10);native_calls+=1
  assert h.hexdigest()==a['action_sha256']
  for e in a['rounding_events']:assert e['pixels']<=64 and e['max_lsb']<=1;roundings+=1
 for x,y in zip(f['trace'],g['trace']):
  assert x['rng_before']==y['rng_before'] and x['rng_after']==y['rng_after']
  if x['snapshot']==y['snapshot'] and x['render_state']==y['render_state'] and not y['gate']['accepted']:
   assert np.array_equal(np.asarray(x['action'],np.float32),np.asarray(y['action'],np.float32));identities+=1
counts={};groups={'Total135':rows,'Clean45':[r for r in rows if r['case']['group']=='Clean'],'Sensor90':[r for r in rows if r['case']['group']=='Sensor']}
for family in ('motion_blur','gaussian_blur','zoom_blur','glass_blur','fog'):groups[family]=[r for r in rows if r['case']['subgroup']==family]
for group,rr in groups.items():
 f=np.asarray([r['arms']['frozen']['success'] for r in rr],bool);s=np.asarray([r['arms']['soh']['success'] for r in rr],bool);res=int((~f&s).sum());harm=int((f&~s).sum())
 counts[group]=dict(n=len(rr),frozen=int(f.sum()),soh=int(s.sum()),rescued=res,harmed=harm,p=float(binomtest(res,res+harm,.5).pvalue) if res+harm else 1.)
assert counts['Clean45']['n']==45 and counts['Sensor90']['n']==90 and all(counts[f]['n']==18 for f in ('motion_blur','gaussian_blur','zoom_blur','glass_blur','fog'))
result=dict(status='PASS',audit_scope='Technical raw execution,asset locks,and outcome counts;not historical-exposure qualification',historical_zero_exposure_audit_status='FAIL',zero_historical_exposure_claim=False,pairs=135,episodes=270,replans=replans,native_call_count_checks=native_calls,same_input_rejected_exact_checks=identities,pixel_rounding_events=roundings,independent_counts=counts,manifest_sha256=sha(OUT/'manifest.json'),raw_sha256={p.name:sha(p) for p in sorted((OUT/'pairs').glob('*.json'))})
if (OUT/'summary.json').exists():
 summary=read(OUT/'summary.json');assert summary['historical_zero_exposure_audit_status']=='FAIL' and not summary['zero_historical_exposure_claim']
 for group,c in counts.items():
  row=summary['tables'][group];assert row['n']==c['n'] and row['reference_success']==c['frozen'] and row['success']==c['soh'] and row['rescued']==c['rescued'] and row['harmed']==c['harmed'] and row['p']==c['p']
p=OUT/'independent_audit.json'
if p.exists():assert read(p)==result
else:p.write_text(json.dumps(result,indent=2)+'\n')
print('INDEPENDENT_TECHNICAL_AUDIT_PASS',json.dumps(dict(pairs=135,episodes=270,replans=replans,historical_qualification='FAIL/NOT_PROVEN')))
