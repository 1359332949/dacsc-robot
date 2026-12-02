"""Source-state normalization fix: frozen old-vs-new checkpoint comparison.

Historical214 inputs were not cached. Require original per-task frame counts,
retain regenerated inputs, and disclose lack of historical pixelwise proof.
Only _flow_velocity native preprocessing is changed; retain old spectral basis.
"""
import argparse,copy,hashlib,json,random,time,tarfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import phase4_soh_train as train
import phase4_soh_clean5_eval as source
import phase4_smolvla_actmad as runtime
from phase3_smolvla_common import load_actor,seed_torch,reference_for,sha
from dacsc.smolvla_soh import SmolVLASOHAdapter
ROOT=Path('/hy-tmp/patch-diag');OUT=ROOT/'runs/soh_statefix_v1';OLD=runtime.SOH;NEW=OUT/'soh_statefix.pt'
BASIS=ROOT/'runs/phase4_soh/subspace_7dof_init0.npz'
EXPECTED=[15,19,32,15,22,32,22,19,17,21];ARMS=('old_soh','statefix_soh')
def write(p,v):runtime.write(p,v)
def inventory():return source.manifest(('Clean','Lighting','Background','Sensor'))
def rng_save():return (random.getstate(),np.random.get_state(),torch.get_rng_state().clone(),torch.cuda.get_rng_state().clone())
def rng_restore(s):random.setstate(s[0]);np.random.set_state(s[1]);torch.set_rng_state(s[2]);torch.cuda.set_rng_state(s[3])
def framehash(b):
 h=hashlib.sha256()
 for k in sorted(b):
  h.update(k.encode());v=b[k]
  if torch.is_tensor(v):h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
  else:h.update(str(v).encode())
 return h.hexdigest()

def native_input_check(actor,batch):
 """Capture unmodified native select_action prefix inputs; compare corrected helper."""
 saved=rng_save();p=actor._model;queues=copy.deepcopy(p._queues);core=p.model;original=core.embed_prefix;captured={}
 class Captured(Exception):pass
 def capture(images,masks,lang_tokens,lang_masks,state=None):
  captured.update(images=[x.detach().clone() for x in images],masks=[x.detach().clone() for x in masks],lang=lang_tokens.detach().clone(),lang_mask=lang_masks.detach().clone(),state=state.detach().clone())
  raise Captured()
 try:
  p.reset()
  with patch.object(core,'embed_prefix',new=capture):
   try:p.select_action(dict(batch))
   except Captured:pass
  native={k:v for k,v in captured.items()};assert native
  captured={};noise=torch.zeros((1,50,32),device='cuda')
  with patch.object(core,'embed_prefix',new=capture):
   try:train._flow_velocity(actor,dict(batch),noise=noise,flow_time=.5)
   except Captured:pass
  assert len(captured['images'])==len(native['images'])==2
  for k in ('images','masks'):
   assert all(torch.equal(x,y) and x.dtype==y.dtype for x,y in zip(native[k],captured[k]))
  for k in ('state','lang','lang_mask'):assert torch.equal(native[k],captured[k]) and native[k].dtype==captured[k].dtype
  return dict(images_exact=True,state_exact=True,language_exact=True,masks_exact=True,batch_sha256=framehash(batch))
 finally:
  p._queues=queues;rng_restore(saved)

def prepare():
 assert sha(OLD)=='b4fe1ac8c4d206fa13f445c93b351682a488170de8ac117fb9c799d7145a8ceb'
 assert sha(BASIS)=='77cd50012ffe62a75cb990c96f790159c76e8e59e0ca9c49ce14813077392c34'
 m,cases=inventory();assert len(cases)==50
 files=['scripts/phase4_soh_train.py','scripts/phase4_soh_statefix.py','scripts/phase4_soh_subspace.py','dacsc/smolvla_soh.py','scripts/phase3_smolvla_common.py','scripts/phase4_smolvla_actmad.py']
 value=dict(arms=ARMS,cases=cases,old_soh_sha256=sha(OLD),subspace_sha256=sha(BASIS),calib_sha256=sha(source.CALIB),code_sha256={f:sha(ROOT/f) for f in files},
 protocol=dict(sole_method_change='Normalize raw batch through native policy._prepare_batch inside training _flow_velocity before prepare_state',
 frozen='same old subspace,refs,source gate,Layer3 SOHModuleV2,rank16,bases8,6perturbation modes',seed=0,epochs=30,updates_per_epoch=214,total_updates=6420,lr=1e-3,optimizer='AdamW native defaults',schedule='CosineAnnealingLR T_max30',act_weight=1.,id_weight=.5,
 source='Spatial10 tasks init0;original frames-per-task32 sampler;expect original per-task counts;regenerated images not historical pixelwise verified',expected_counts=EXPECTED,
 eval='50 existing Dev conditions,seed0,oldSOH vs correctedSOH,100episodes;no contemporary Frozen arm',H=50,E=1,Euler=10,max_steps=220,ema_beta=0.,K=1,
 unchanged_surrogate='random t U(.1,.9) fed initial Gaussian noise; no trajectory sampling fix;retain source subspace state preprocessing issue for isolation'))
 p=OUT/'manifest.json'
 if p.exists():assert json.loads(p.read_text())==json.loads(json.dumps(value))
 else:write(p,value)
 print('PREPARED',flush=True)

def training():
 prepare();original_collect=train.collect_frames;rows=[];out=OUT/'source_cache';out.mkdir(parents=True,exist_ok=True)
 def collect(actor,task,frames_per_task):
  # Avoid accidental different replay on resume. Training restarts must use the
  # exact cache plus RNG-after snapshot, not recollect silently.
  path=out/f'task{task}.pt'
  if path.exists():
   z=torch.load(path,map_location='cpu',weights_only=False)
   batches=[{k:v.cuda() if torch.is_tensor(v) else v for k,v in b.items()} for b in z['batches']]
   rng_restore(z['rng_after'])
  else:
   batches=original_collect(actor,task,frames_per_task);state=rng_save()
   z=dict(batches=[{k:v.detach().cpu().clone() if torch.is_tensor(v) else v for k,v in b.items()} for b in batches],rng_after=state)
   torch.save(z,path)
  hashes=[framehash(b) for b in batches]
  receipt=dict(task=task,n=len(batches),expected=EXPECTED[task],frame_sha256=hashes,cache_sha256=sha(path),init_index=0)
  write(out/f'task{task}.json',receipt)
  assert len(batches)==EXPECTED[task],f'Source count mismatch task{task}:actual{len(batches)} expected{EXPECTED[task]};stop before optimizer updates'
  checks=[native_input_check(actor,batches[0]),native_input_check(actor,batches[-1])]
  receipt['native_checks']=checks;write(out/f'task{task}.json',receipt);rows.append(receipt)
  if task==9:write(OUT/'source_cache_receipt.json',dict(total=sum(r['n'] for r in rows),tasks=rows,historical_pixelwise_identity_proven=False,limitation='Original training saved frame counts but no input hashes; matching counts is not proof of exact original frames.'))
  return batches
 train.collect_frames=collect
 args=argparse.Namespace(subspace=BASIS,calib=source.CALIB,out=NEW,tasks=10,frames_per_task=32,epochs=30,steps=0,rank=16,num_bases=8,v2=True,damping_beta=1.,num_perturb_modes=6,lr=1e-3,id_weight=.5,act_weight=1.,seed=0,checkpoint_every=1)
 try:train.main(args)
 finally:train.collect_frames=original_collect
 assert sha(BASIS)==json.loads((OUT/'manifest.json').read_text())['subspace_sha256']
 write(OUT/'training_complete.json',dict(new_soh_sha256=sha(NEW),old_soh_sha256=sha(OLD),subspace_sha256=sha(BASIS),source_cache=sha(OUT/'source_cache_receipt.json')))
 print('STATEFIX_TRAINING_COMPLETE',flush=True)

def preflight():
 prepare();assert NEW.exists();actor=load_actor();h0=runtime.param_hash(actor._model);m,cases=inventory();checks=[]
 for name,path in zip(ARMS,(OLD,NEW)):
  soh=source.load_soh(path).requires_grad_(False)
  for group in ('Clean','Sensor'):
   c=next(c for c in cases if c['group']==group);suite,_,raw=runtime.shift.setup(c)
   refs=reference_for(source.CALIB,c['task_id']);tau=m['protocol']['gate'][str(c['task_id'])]['threshold'];obs=runtime.shift.perturb(raw,c,0,runtime.funcs())
   try:
    native_input_check(actor,actor._build_observation(obs))
    actor.reset(0);seed_torch(0);f=actor.act(obs)
    for accept in (False,True):
     actor.reset(0);seed_torch(0);ad=SmolVLASOHAdapter(actor._model,refs,tau,soh,ema_beta=0.,decision_override=accept,audit_inputs=True)
     try:ad.begin();a=actor.act(obs);g=ad.end()
     finally:ad.close()
     assert np.isfinite(a).all() and g['encoder_calls']==(4 if accept else 2)
     if not accept:assert np.array_equal(a,f)
     checks.append(dict(arm=name,group=group,accept=accept,finite=True,reject_exact=not accept))
   finally:suite.close()
 assert h0==runtime.param_hash(actor._model)
 write(OUT/'preflight.json',dict(status='PASS',checks=checks,weights_unchanged=True,old_sha256=sha(OLD),new_sha256=sha(NEW)))
 print('PREFLIGHT_PASS',flush=True)

def worker(shard,workers):
 prepare();assert json.loads((OUT/'preflight.json').read_text())['status']=='PASS'
 m,cases=inventory();actor=load_actor();mods={a:source.load_soh(p).requires_grad_(False) for a,p in zip(ARMS,(OLD,NEW))};h0=runtime.param_hash(actor._model)
 dest=OUT/'pairs';dest.mkdir(parents=True,exist_ok=True)
 for idx,c in enumerate(cases):
  if idx%workers!=shard:continue
  p=dest/(c['id']+'.json')
  if p.exists():continue
  refs=reference_for(source.CALIB,c['task_id']);tau=m['protocol']['gate'][str(c['task_id'])]['threshold'];rows={};cache={};order=ARMS if idx%2==0 else ARMS[::-1]
  for arm in order:
   rows[arm]=runtime.rollout(actor,c,'soh',refs,tau,mods[arm],cache);rows[arm]['arm']=arm
   assert runtime.param_hash(actor._model)==h0
   print('ARM_DONE',c['id'],arm,rows[arm]['success'],rows[arm]['steps'],flush=True)
  f,a=[rows[x] for x in ARMS];assert f['start']==a['start'] and f['observed_start']==a['observed_start']
  for x,y in zip(f['trace'],a['trace']):assert x['rng_before']==y['rng_before'] and x['rng_after']==y['rng_after']
  write(p,dict(seed=0,case=c,arms=rows,paired_initial_pixels_and_rng=True,checkpoints={a:sha(p) for a,p in zip(ARMS,(OLD,NEW))}))
  print('PAIR_DONE',c['id'],flush=True)

def report():
 from analyze_phase4_closeout_campaign import calc
 rows=[json.loads(p.read_text()) for p in sorted((OUT/'pairs').glob('*.json'))];assert len(rows)==50
 groups={'Total50':rows,**{g:[r for r in rows if r['case']['group']==g] for g in ('Clean','Lighting','Background','Sensor')}}
 for g in sorted({r['case']['subgroup'] for r in rows if r['case']['group'] in ('Sensor','Background')}):groups[g]=[r for r in rows if r['case']['subgroup']==g]
 tables={g:calc(rr,'statefix_soh','old_soh') for g,rr in groups.items()}
 write(OUT/'summary.json',dict(pairs=50,episodes=100,tables=tables,protocol=json.loads((OUT/'manifest.json').read_text())['protocol'],source_cache=json.loads((OUT/'source_cache_receipt.json').read_text()),training=json.loads((OUT/'training_complete.json').read_text()),raw_sha256={p.name:sha(p) for p in (OUT/'pairs').glob('*.json')}))
 lines=['# SOH state-normalization repair: old versus corrected training','','Same old subspace;source214 recollection count checked but historical input pixels unavailable;single-seed Spatial Dev.','', '| group | old | corrected | rescue/harm | net | exact p | task-cluster95%CI pp |','|---|---:|---:|---:|---:|---:|---|']
 for g,r in tables.items():lines.append(f"| {g} | {r['reference_success']}/{r['n']} | {r['success']}/{r['n']} | {r['rescued']}/{r['harmed']} | {r['net']:+d} | {r['p']:.6g} | {r['task_cluster95_pp']} |")
 lines+=['','No new Frozen arm;do not substitute historical Frozen as a contemporary control. Historical source-pixel identity is unproven, so differences cannot be attributed exclusively to normalization without qualification.']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('REPORT_DONE',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=('training','preflight','worker','report'));p.add_argument('--shard',type=int,default=0);p.add_argument('--workers',type=int,default=4);a=p.parse_args();torch.set_num_threads(1)
 if a.mode=='worker':worker(a.shard,a.workers)
 else:globals()[a.mode]()
