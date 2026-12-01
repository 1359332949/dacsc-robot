"""Contemporary three-arm Sensor20 baseline experiment; explicit ActMAD-inspired port."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from scipy.stats import binomtest
import phase3_smolvla_deepgate_closedloop as paired
import phase3_smolvla_shift as shift
import phase4_soh_clean5_eval as source
from phase3_smolvla_common import load_actor,reference_for,seed_torch,sha
from dacsc.smolvla_actmad import SmolVLAActMAD
from dacsc.smolvla_soh import SmolVLASOHAdapter

ROOT=Path('/hy-tmp/patch-diag');OUT=ROOT/'runs/smolvla_actmad_v1'
SOH=ROOT/'runs/phase4_soh/soh_v2_ckpt.pt';ARMS=('frozen','actmad','soh');LR=1e-4

def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.pending');q.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');q.replace(p)
def inventory():return source.manifest(('Sensor',))
def funcs():return dict(shift.corruption_functions(),glass_blur=paired.glass_blur_exact)
def param_hash(policy):
 h=hashlib.sha256()
 for n,p in policy.named_parameters():h.update(n.encode());h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
 return h.hexdigest()
def prepare():
 m,cases=inventory();assert len(cases)==20 and all(c['init_index']==1 and c['severity']==3 for c in cases)
 assert sha(SOH)=='b4fe1ac8c4d206fa13f445c93b351682a488170de8ac117fb9c799d7145a8ceb'
 files=('dacsc/smolvla_actmad.py','scripts/phase4_smolvla_actmad.py','scripts/phase3_smolvla_deepgate_closedloop.py','scripts/phase3_smolvla_shift.py','scripts/phase3_smolvla_common.py')
 v=dict(arms=ARMS,cases=cases,code_sha256={f:sha(ROOT/f) for f in files},soh_sha256=sha(SOH),calib_sha256=sha(source.CALIB),
 protocol=dict(implementation=SmolVLAActMAD.implementation_id,optimizer='Adam',lr=LR,updates_per_replan=1,layers=[3,6,9,12],
 trainable='SigLIP LayerNorm affine only; native BF16 params with FP32 Adam masters',loss='view-isolated patch-pooled mean/std L1; average over four layers and two cameras',
 frames='current frame only; no sliding window',gate='none for ActMAD; unchanged source deep gate for SOH',
 max_steps=220,H=50,E=1,Euler=10,seed=0,severity=3,onset='step0 persistent bilateral',precision='native BF16 / CPU pixels',ema_beta=0.,
 calibration='Spatial init0 full trajectories task-LOTO; target task excluded from reference; no outcome tuning',
 limitation='ActMAD-inspired, not original ActMAD location-aware algorithm, not SALT all-layer whole-vision SGD eight-frame port; Spatial Dev not independent confirmation'))
 p=OUT/'manifest.json'
 if p.exists():assert json.loads(p.read_text())==json.loads(json.dumps(v))
 else:write(p,v)
 print('PREPARED',flush=True)

def single(actor,obs,arm,refs,tau,soh):
 ad=None;info=None
 try:
  if arm=='actmad':
   ad=SmolVLAActMAD(actor,refs,lr=LR);info=ad.update(obs)
  elif arm=='soh':ad=SmolVLASOHAdapter(actor._model,refs,tau,soh,ema_beta=0.);ad.begin()
  action=actor.act(obs)
  if arm=='soh':info=ad.end()
  assert np.isfinite(action).all()
  return action,info
 finally:
  if ad:ad.close()

def preflight():
 prepare();m,cases=inventory();c=cases[0];suite,_,raw=shift.setup(c)
 actor=load_actor();refs=reference_for(source.CALIB,c['task_id']);tau=m['protocol']['gate'][str(c['task_id'])]['threshold']
 obs=shift.perturb(raw,c,0,funcs());h0=param_hash(actor._model)
 try:
  actor.reset(0);seed_torch(0);f=actor.act(obs)
  ad=SmolVLAActMAD(actor,refs,lr=0.)
  try:
   actor.reset(0);seed_torch(0);ad.update(obs);zero=actor.act(obs);assert np.array_equal(f,zero)
  finally:ad.close()
  ad=SmolVLAActMAD(actor,refs,lr=LR)
  try:
   actor.reset(0);seed_torch(0);info=ad.update(obs);changed=actor.act(obs)
   delta=float(np.linalg.norm(changed-f));assert delta>0 and info['parameter_l2']>0
   trainable_names=[n for n,p in ad.named]
  finally:receipt=ad.close()
  actor.reset(0);seed_torch(0);restored=actor.act(obs)
  assert np.array_equal(restored,f) and param_hash(actor._model)==h0
  write(OUT/'preflight.json',dict(status='PASS',zero_lr_action_exact=True,post_close_action_exact=True,all_parameter_bytes_restored=True,
   full_parameter_sha256=h0,restoration=receipt,update=info,action_l2=delta,trainable_names=trainable_names,trainable_scalars=sum(p.numel() for _,p in ad.named),
   BF16_parameters_unchanged_dtype=True,view_calls={str(k):v for k,v in ad.counts.items()}))
  print('PREFLIGHT_PASS',delta,flush=True)
 finally:suite.close()

def latency():
 assert json.loads((OUT/'preflight.json').read_text())['status']=='PASS'
 m,cases=inventory();c=cases[0];suite,_,raw=shift.setup(c);obs=shift.perturb(raw,c,0,funcs());suite.close()
 actor=load_actor();soh=source.load_soh(SOH).requires_grad_(False);refs=reference_for(source.CALIB,c['task_id']);tau=m['protocol']['gate'][str(c['task_id'])]['threshold'];rows=[]
 for rnd in range(-1,5):
  order=ARMS[rnd%3:]+ARMS[:rnd%3]
  for arm in order:
   actor.reset(0);seed_torch(0);ad=SmolVLAActMAD(actor,refs,lr=LR) if arm=='actmad' else (SmolVLASOHAdapter(actor._model,refs,tau,soh,ema_beta=0.) if arm=='soh' else None)
   try:
    if arm=='soh':ad.begin()
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
    if arm=='actmad':info=ad.update(obs)
    action=actor.act(obs)
    if arm=='soh':info=ad.end()
    torch.cuda.synchronize();ms=1000*(time.perf_counter()-t)
    assert np.isfinite(action).all()
    if rnd>=0:rows.append(dict(round=rnd,arm=arm,ms=ms,peak_mib=torch.cuda.max_memory_allocated()/1024**2,gate_accepted=bool(info['accepted']) if arm=='soh' else None))
   finally:
    if ad:ad.close()
 summary={a:dict(median_ms=float(np.median([r['ms'] for r in rows if r['arm']==a])),peak_mib=max(r['peak_mib'] for r in rows if r['arm']==a)) for a in ARMS}
 for a in ARMS:summary[a]['relative']=summary[a]['median_ms']/summary['frozen']['median_ms']
 write(OUT/'latency.json',dict(rounds=5,rows=rows,summary=summary,scope='isolated 3090 CUDA-synchronized; update includes duplicate native image preprocessing + two vision forward/backward + Adam + normal actor.act; adapter construction/reset/restoration excluded; SOH contemporary measured, not copied historical1.044x'))
 print('LATENCY',json.dumps(summary),flush=True)

def rollout(actor,c,arm,refs,tau,soh,cache):
 suite,spec,raw=shift.setup(c);actor.reset(0);seed_torch(0);before=[p._version for p in actor._model.parameters()]
 ad=SmolVLAActMAD(actor,refs,lr=LR) if arm=='actmad' else (SmolVLASOHAdapter(actor._model,refs,tau,soh,ema_beta=0.) if arm=='soh' else None)
 traces=[];roundings=[];actionhash=hashlib.sha256();start=None;observed=None;success=False;t=time.monotonic();restoration=None
 try:
  for step in range(220):
   state=paired.base.snapshot(suite,raw);render=paired.render_state(suite)
   key=(step,*(state[k] for k in ('sim','eef','quat','gripper')),render)
   raw=paired.canonical_rgb(raw,key,cache,roundings);obs=shift.perturb(raw,c,step,funcs())
   if step==0:start=paired.base.snapshot(suite,raw);observed=paired.base.snapshot(suite,obs)
   frame=dict(step=step,snapshot=paired.base.snapshot(suite,obs),render_state=render,rng_before=paired.rng_hash())
   info=None
   if arm=='actmad':info=ad.update(obs)
   elif arm=='soh':ad.begin()
   action=actor.act(obs)
   if arm=='soh':info=ad.end()
   frame.update(rng_after=paired.rng_hash(),action=action.tolist(),adaptation=info if arm=='actmad' else None,gate=info if arm=='soh' else None)
   assert action.shape==(7,) and np.isfinite(action).all() and len(actor._model._queues['action'])==0
   actionhash.update(action.tobytes());traces.append(frame);result=suite.step(action);raw=result.obs;success=bool(result.success)
   if result.done or success:break
  if arm!='actmad':assert before==[p._version for p in actor._model.parameters()]
 finally:
  if ad:restoration=ad.close()
  suite.close()
 assert all(not p.requires_grad and p.grad is None for p in actor._model.parameters())
 return dict(case_id=c['id'],arm=arm,policy_seed=0,success=success,steps=len(traces),seconds=time.monotonic()-t,start=start,observed_start=observed,
 trace=traces,rounding_events=roundings,action_sha256=actionhash.hexdigest(),restoration=restoration,finite_actions=True)

def worker(shard,workers):
 prepare();assert json.loads((OUT/'preflight.json').read_text())['status']=='PASS'
 m,cases=inventory();actor=load_actor();soh=source.load_soh(SOH).requires_grad_(False);dest=OUT/'pairs';dest.mkdir(parents=True,exist_ok=True)
 initial_hash=param_hash(actor._model)
 for idx,c in enumerate(cases):
  if idx%workers!=shard:continue
  p=dest/(c['id']+'.json')
  if p.exists():continue
  refs=reference_for(source.CALIB,c['task_id']);tau=m['protocol']['gate'][str(c['task_id'])]['threshold'];k=idx%3;order=ARMS[k:]+ARMS[:k];rows={};cache={}
  for arm in order:
   rows[arm]=rollout(actor,c,arm,refs,tau,soh,cache)
   assert param_hash(actor._model)==initial_hash
   print('ARM_DONE',c['id'],arm,rows[arm]['success'],rows[arm]['steps'],flush=True)
  for arm in ARMS[1:]:
   f,a=rows['frozen'],rows[arm];assert f['start']==a['start'] and f['observed_start']==a['observed_start']
   for x,y in zip(f['trace'],a['trace']):assert x['rng_before']==y['rng_before'] and x['rng_after']==y['rng_after']
  write(p,dict(seed=0,case=c,arms=rows,order=order,all_episode_parameter_hash=initial_hash,paired_initial_pixels_and_rng=True))
  print('TRIPLET_DONE',c['id'],flush=True)

def report():
 from analyze_phase4_closeout_campaign import calc
 rows=[json.loads(p.read_text()) for p in sorted((OUT/'pairs').glob('*.json'))];assert len(rows)==20
 groups={'Sensor20':rows,**{g:[r for r in rows if r['case']['subgroup']==g] for g in sorted({r['case']['subgroup'] for r in rows})}}
 tables={}
 for a,b in (('actmad','frozen'),('soh','frozen'),('soh','actmad')):
  tables[a+'_vs_'+b]={}
  for g,rr in groups.items():
   # Existing helper expects gate diagnostics for the candidate arm. ActMAD has
   # no gate; use independent success statistics and task-cluster resampling.
   f=np.array([r['arms'][b]['success'] for r in rr],bool);v=np.array([r['arms'][a]['success'] for r in rr],bool)
   res=int((~f&v).sum());harm=int((f&~v).sum());tasks=sorted({r['case']['task_id'] for r in rr})
   ns=np.array([sum(int(r['arms'][a]['success'])-int(r['arms'][b]['success']) for r in rr if r['case']['task_id']==t) for t in tasks]);ds=np.array([sum(r['case']['task_id']==t for r in rr) for t in tasks])
   draw=np.random.default_rng(2026120109).integers(0,len(tasks),(10000,len(tasks)));ci=np.percentile(100*ns[draw].sum(1)/ds[draw].sum(1),[2.5,97.5]).tolist()
   tables[a+'_vs_'+b][g]=dict(n=len(rr),reference_success=int(f.sum()),success=int(v.sum()),rescued=res,harmed=harm,net=res-harm,p=float(binomtest(res,res+harm,.5).pvalue) if res+harm else 1.,task_cluster95_pp=ci)
 result=dict(protocol=json.loads((OUT/'manifest.json').read_text())['protocol'],pairs=20,episodes=60,tables=tables,latency=json.loads((OUT/'latency.json').read_text()),preflight=json.loads((OUT/'preflight.json').read_text()),raw_sha256={p.name:sha(p) for p in (OUT/'pairs').glob('*.json')})
 write(OUT/'summary.json',result)
 lines=['# SmolVLA ActMAD-inspired LN-only baseline','','Contemporary three-arm Spatial Dev Sensor20,seed0; not faithful ActMAD/SALT reproduction.','', '| comparison | reference | candidate | rescue/harm | net | p | task-cluster95%CI pp |','|---|---:|---:|---:|---:|---:|---|']
 for comp,gs in tables.items():
  r=gs['Sensor20'];lines.append(f"| {comp} | {r['reference_success']}/20 | {r['success']}/20 | {r['rescued']}/{r['harmed']} | {r['net']:+d} | {r['p']:.6g} | {r['task_cluster95_pp']} |")
 lines+=['','Latency is contemporary measured; excludes episode setup and restoration. No Clean/Lighting/Background baseline result in this run.','This adds a limited inspired external-method control; it does not establish direct comparability to SALT or publication readiness.']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('REPORT_DONE',json.dumps(tables),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=('preflight','latency','worker','report'));p.add_argument('--shard',type=int,default=0);p.add_argument('--workers',type=int,default=4);a=p.parse_args();torch.set_num_threads(1)
 if a.mode=='worker':worker(a.shard,a.workers)
 else:globals()[a.mode]()
