"""Lighting30 Frozen-only trajectory acquisition, two locked SHADOW gates.

No SOH hooks/weights, no adaptation/training, no blind access. Native Frozen
executes once per step. The two optical rules are evaluated observationally.
Old SOH trajectory15.13% is reported separately, never a matched denominator.
"""
import argparse,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
import torch
from roboeval.policies.smolvla import SmolVLAPolicy
import phase3_smolvla_unified_diag as diag
import phase3_smolvla_deepgate_closedloop as paired
from phase3_smolvla_common import load_actor,reference_for,seed_torch,rng_hash
from dacsc.smolvla_deepgate import _ScoreHook
from dacsc.optical_quality import optical_features,fit_loto_quality,deficiency
from dacsc.optical_weber import weber_features,optical_components
from dacsc.lighting_replay_guard import initial_replay_qualification

ROOT=Path('/hy-tmp/patch-diag');OUT=ROOT/'runs/soh_lighting_shadow30_v1'
SOURCE=ROOT/'runs/soh_statefix_v1/source_cache';RECEIPT=SOURCE.parent/'source_cache_receipt.json'
ABS=ROOT/'runs/soh_competence_audit_v1';DEV=ROOT/'runs/phase3_smolvla_unified_diag_v1'
OLD=ROOT/'runs/phase4_closeout_20261201/safety/pairs'
CALIB=ROOT/'runs/phase3_smolvla/spatial_init0_calib.npz'
BASE_HASH='2910e8f470bee65604f66083efb5425e0551cc4533ce57dbb15116db88bcca4b'
ASSETS={'runs/soh_statefix_v1/source_cache_receipt.json':'a30d47dc15ddc4a72a5ad59a8e6d561a7c1713bfb9ae5c34ebc1d82d8fb29222',
 'runs/soh_competence_audit_v1/source_fit.json':'7fbda88a92c8399b91097d12377384b1c6bc930cdb83fb53102c2bb774418418',
 'runs/phase3_smolvla_unified_diag_v1/manifest.json':'4004de56f94edae4e2db8468f5fc3d4d80feb5021ce29ce5664925382e896d5f',
 'runs/phase3_smolvla_unified_diag_v1/source_gate.json':'b046038cbbaee77fe23a4d20d639b5c54f8728b1ff27444aa0a57977737655c1',
 'runs/phase3_smolvla/spatial_init0_calib.npz':'e573729434d6cdba404d887dc3f685d33b6c67fd6901cd487c512a18fa0ef606',
 'runs/phase4_soh/soh_v2_ckpt.pt':'b4fe1ac8c4d206fa13f445c93b351682a488170de8ac117fb9c799d7145a8ceb'}
CODE=('scripts/audit_soh_lighting_trajectory.py','dacsc/lighting_replay_guard.py','dacsc/optical_weber.py','dacsc/optical_quality.py',
 'dacsc/smolvla_deepgate.py','dacsc/smolvla_v1_hook.py','scripts/phase3_smolvla_common.py',
 'scripts/phase3_smolvla_shift.py','scripts/phase3_smolvla_unified_diag.py','scripts/phase3_smolvla_deepgate_closedloop.py','dacsc/plus_glass_exact.py')
read=lambda p:json.loads(Path(p).read_text())
write=diag.write
sha=diag.base.sha


def model_hash(model):
 h=hashlib.sha256()
 for n,p in model.named_parameters():h.update(n.encode());h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
 return h.hexdigest()


def normalization_hash(policy):
 h=hashlib.sha256()
 for name in ('normalize_inputs','normalize_targets','unnormalize_outputs'):
  module=getattr(policy,name,None)
  if module is not None:
   for k,v in module.state_dict().items():
    h.update((name+'/'+k).encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode())
    h.update(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
 return h.hexdigest()


def framehash(b):
 h=hashlib.sha256()
 for k in sorted(b):
  h.update(k.encode());v=b[k]
  if torch.is_tensor(v):h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
  else:h.update(str(v).encode())
 return h.hexdigest()


def prepare():
 OUT.mkdir(parents=True,exist_ok=True)
 for p,h in ASSETS.items():assert sha(ROOT/p)==h,p
 submitted=read(OUT/'submitted_code_receipt.json');assert submitted['code_sha256']=={p:sha(ROOT/p) for p in CODE}
 cases=[c for c in read(DEV/'manifest.json')['cases'] if c['group']=='Lighting']
 assert len(cases)==10 and {c['task_id'] for c in cases}==set(range(10)) and all(c['init_index']==1 for c in cases)
 jobs=[dict(id=f's{s}_{c["id"]}',seed=s,case=c) for s in (0,1,2) for c in cases]
 history={};harmed=[];successes=0
 for j in jobs:
  p=OLD/(j['id']+'.json');r=read(p);assert r['seed']==j['seed'] and r['case']['id']==j['case']['id']
  history[j['id']]=sha(p);successes+=int(r['arms']['frozen']['success'])
  if r['arms']['frozen']['success'] and not r['arms']['soh']['success']:harmed.append(j['id'])
 assert successes==20 and len(harmed)==3
 m=dict(schema='lighting30_frozen_shadow_v1',git_commit=submitted['git_commit'],code_sha256=submitted['code_sha256'],assets=ASSETS,jobs=jobs,
  historical_raw_sha256=history,historical_harmed_episode_ids=harmed,historical_frozen_success=successes,
  candidates=['absolute_fe0ce6a','weber_literal_v1'],candidate_aliases=dict(absolute='absolute_fe0ce6a',weber='weber_literal_v1'),
  formulas=dict(absolute='fe0ce6a function AND source_fit copied bytewise,unchanged',
    weber='mu=mean(gray)+1e-4;log(max(var(Lap(gray))/(mu^2+1e-8),1e-12));log(max(localRMS/(mu+1e-4),1e-12))',
    references='unchanged median/IQR and nested source8-to9 joint95% algorithm;214 source init0 frames;target task excluded',
    deep='unchanged binocular mean normalized Layer12 score>old source threshold',
    joint='deep AND optical;shadow only,never affects executed action'),
  scope=dict(episodes=30,suite='libero_spatial',group='Lighting',init_index=1,policy_seeds=[0,1,2],workers=4,
    H=50,E=1,Euler=10,max_steps=220,warmup=10,precision='native BF16;CPU NumPy pixels;native CUDA state normalization',
    actor_reset_seed=0,torch_stream_seed='job.seed;matches historical reset0 then seed_torch(s)',
    renderer='NVIDIA RTX3090 EGL;env.noise=0',trained_parameters=0,SOH_installed=False,blind_access=False,
    observations='30 Frozen trajectories only;two observational gates on same pixels;no video;hash every frame and keep bounded keyframes',
    resume='skip only atomically completed episodes with matching manifest;partial failures retained;no outcome-driven reruns'),
  decision=dict(t0_sensor_recall_min=18,t0_background_false_release_max=2,Lighting_Frozen_pooled_joint_rate_max=.03,
    choice='If both qualify prefer original absolute;otherwise the single eligible candidate;neither=>stop gate engineering,no third candidate',
    later_gate_closed_loop_autostart=False,static_adapter_training_autostart=False),
  caveats=['epsilon means approximate scale invariance,not exact;near-black can break it materially',
   'uniform bright veil may reduce normalized quality;arbitrary spatial fog can increase it',
   'old15.13% comes from old SOH trajectories,new shadow rates come from Frozen trajectories;report separate denominators',
   'Native Frozen20/30 is a reproduction target to check,not a stopping condition/retry objective',
   'First-frame counts do not guarantee trajectory safety;shadow rates do not establish new policy success',
   'Three policy seeds over ten initial physical/task conditions;do not treat frames as IID'])
 if (OUT/'technical_revision.json').exists():
  revision=read(OUT/'technical_revision.json');m['technical_revision']=revision
  m['accepted_parent_manifest_sha256']=[revision['previous_manifest_sha256']]
 p=OUT/'manifest.json'
 if p.exists():assert read(p)==json.loads(json.dumps(m))
 else:write(p,m)
 print('PREREGISTERED',sha(p),flush=True)


def lock():
 m=read(OUT/'manifest.json')
 for p,h in m['code_sha256'].items():assert sha(ROOT/p)==h,p
 for p,h in m['assets'].items():assert sha(ROOT/p)==h,p
 for name,h in m['historical_raw_sha256'].items():assert sha(OLD/(name+'.json'))==h,name
 return m


def serialize_fits(fits):
 return {str(t):{k:v.tolist() if torch.is_tensor(v) else v for k,v in f.items()} for t,f in fits.items()}


def source_fit():
 lock();raw={};rows=[];drifts=[];old_features={(r['task'],r['frame']):r for r in read(ABS/'source_features.json')['rows']};max_abs=0.
 for r in read(RECEIPT)['tasks']:
  t=r['task'];p=SOURCE/f'task{t}.pt';assert r['init_index']==0 and sha(p)==r['cache_sha256']
  batches=torch.load(p,map_location='cpu',weights_only=False)['batches'];assert [framehash(b) for b in batches]==r['frame_sha256']
  features=[]
  for i,b in enumerate(batches):
   x=torch.cat([b[k].cpu() for k in ('observation.images.image','observation.images.image2')])
   absolute=optical_features(x);w=weber_features(x);_,_,mean=optical_components(x)
   max_abs=max(max_abs,float((absolute-torch.tensor(old_features[t,i]['features'])).abs().max()))
   drift=(weber_features(.4*x)-w).abs();drifts.extend(drift.flatten().tolist())
   rows.append(dict(task=t,frame=i,frame_sha256=r['frame_sha256'][i],mean_gray=mean.tolist(),absolute=absolute.tolist(),weber=w.tolist(),scale04_abs_log_drift=drift.tolist()))
   features.append(w)
  raw[t]=torch.stack(features)
 assert len(rows)==214 and max_abs<2e-6
 result=serialize_fits(fit_loto_quality(raw));write(OUT/'weber_source_fit.json',result)
 (OUT/'absolute_source_fit.json').write_bytes((ABS/'source_fit.json').read_bytes())
 assert sha(OUT/'absolute_source_fit.json')==ASSETS['runs/soh_competence_audit_v1/source_fit.json']
 write(OUT/'source_measurements.json',dict(total=214,rows=rows,absolute_recompute_max_error=max_abs,
    weber_scale04_log_drift=dict(median=float(np.median(drifts)),p95=float(np.percentile(drifts,95)),max=max(drifts)),
    note='Scaled source copies are symmetry diagnostics only;never included in source fits'))
 write(OUT/'fit_receipt.json',dict(manifest_sha256=sha(OUT/'manifest.json'),absolute_sha256=sha(OUT/'absolute_source_fit.json'),weber_sha256=sha(OUT/'weber_source_fit.json'),source_measurements_sha256=sha(OUT/'source_measurements.json')))
 print('SOURCE_FITS_READY',flush=True)


def fits_for(task):
 receipt=read(OUT/'fit_receipt.json')
 assert receipt['absolute_sha256']==sha(OUT/'absolute_source_fit.json') and receipt['weber_sha256']==sha(OUT/'weber_source_fit.json')
 fits={}
 for name,path in [('absolute','absolute_source_fit.json'),('weber','weber_source_fit.json')]:
  f=read(OUT/path)[str(task)];assert set(f['outer_tasks'])==set(range(10))-{task}
  fits[name]=(tuple(torch.tensor(f[k]) for k in ('median','scale')),float(f['threshold']))
 return fits


def pixels(obs):
 return torch.stack([torch.from_numpy(SmolVLAPolicy._prep_image(obs[k]).astype(np.float32)/255.0).permute(2,0,1) for k in diag.base.KEYS])


def measure(obs,fits):
 x=pixels(obs);a,w=optical_features(x),weber_features(x);_,_,mean=optical_components(x);out=dict(mean_gray=mean.tolist())
 for name,f in [('absolute',a),('weber',w)]:
  score,deficits=deficiency(f,fits[name][0]);threshold=fits[name][1]
  out[name]=dict(features=f.tolist(),deficits=deficits.tolist(),score=float(score),threshold=threshold,optical=bool(score>threshold))
 return out


class Calls:
 def __init__(self,policy):
  self.core=policy.model;self.expert=self.core.vlm_with_expert;self.vision=self.expert.vlm.model.vision_model
  self.forward=self.expert.forward;self.flow=self.core.denoise_step;self.n=dict(encoder=0,prefill=0,flow=0)
 def __enter__(self):
  def encoder(*a):self.n['encoder']+=1
  def forward(*a,**kw):
   if kw.get('fill_kv_cache'):self.n['prefill']+=1
   return self.forward(*a,**kw)
  def flow(*a,**kw):self.n['flow']+=1;return self.flow(*a,**kw)
  self.h=self.vision.encoder.register_forward_hook(encoder);self.expert.forward=forward;self.core.denoise_step=flow;return self
 def __exit__(self,*a):self.h.remove();self.expert.forward=self.forward;self.core.denoise_step=self.flow


def shadow_step(actor,obs,refs,threshold,fits):
 before=rng_hash();optics=measure(obs,fits);assert rng_hash()==before,'optics consumed policy RNG'
 hook=_ScoreHook(actor._model,refs,layers=(12,),active_layer=None)
 try:
  hook.begin()
  with Calls(actor._model) as calls:action=actor.act(obs)
  stats=hook.end()
 finally:hook.close()
 assert calls.n==dict(encoder=2,prefill=1,flow=10),calls.n
 r=[float(stats[12,v]['normalized_mean']) for v in (0,1)];g=float(np.mean(r));deep=g>threshold
 assert np.isfinite(action).all() and action.shape==(7,) and len(actor._model._queues['action'])==0
 for name in ('absolute','weber'):optics[name]['combined']=bool(deep and optics[name]['optical'])
 return action,dict(rng_before=before,rng_after=rng_hash(),native_calls=calls.n,R12_views=r,deep_score=g,deep_threshold=threshold,deep=deep,**optics)


def renderer(suite,obs):
 from OpenGL.GL import glGetString,GL_VENDOR,GL_RENDERER,GL_VERSION
 d=dict(vendor=glGetString(GL_VENDOR).decode(),renderer=glGetString(GL_RENDERER).decode(),version=glGetString(GL_VERSION).decode(),GPU=torch.cuda.get_device_name(0),noise=int(suite._env.noise))
 assert d['vendor']=='NVIDIA Corporation' and 'RTX 3090' in d['renderer'] and 'RTX 3090' in d['GPU'] and 'Mesa' not in d['version'] and d['noise']==0
 assert suite.max_steps==220 and all(obs[k].shape==(256,256,3) for k in diag.base.KEYS)
 return d


def preflight():
 lock();actor=load_actor();before=model_hash(actor._model);assert before==BASE_HASH
 versions=[p._version for p in actor._model.parameters()];nh=normalization_hash(actor._model);gates=read(DEV/'source_gate.json')['tasks'];checks=[]
 cases=[next(c for c in read(DEV/'manifest.json')['cases'] if c['task_id']==0 and c['group']==group) for group in ('Clean','Lighting','Sensor')]
 funcs=dict(diag.base.corruption_functions(),glass_blur=diag.glass_blur_exact)
 for c in cases:
  suite,_,raw=diag.base.setup(c)
  try:
   render=renderer(suite,raw);obs=diag.base.perturb(raw,c,0,funcs)
   historical=read(DEV/'cases'/(c['id']+'.json'));refs=reference_for(CALIB,c['task_id']);threshold=gates[str(c['task_id'])]['threshold']
   actor.reset(0);seed_torch(0);rb=rng_hash()
   with Calls(actor._model) as counts:baseline=actor.act(obs)
   ra=rng_hash();assert counts.n==dict(encoder=2,prefill=1,flow=10)
   assert np.array_equal(baseline,np.asarray(historical['frozen_action'],np.float32))
   actor.reset(0);seed_torch(0);actual,trace=shadow_step(actor,obs,refs,threshold,fits_for(c['task_id']))
   assert np.array_equal(baseline,actual) and rb==trace['rng_before'] and ra==trace['rng_after']
   assert trace['deep']==historical['gate']['accepted'] and abs(trace['deep_score']-historical['gate']['score'])<1e-7
   checks.append(dict(case=c['id'],native_action_bit_exact=True,RNG_bit_exact=True,native_calls=trace['native_calls'],renderer=render))
  finally:suite.close()
 assert before==model_hash(actor._model) and versions==[p._version for p in actor._model.parameters()] and nh==normalization_hash(actor._model)
 write(OUT/'preflight.json',dict(status='PASS',manifest_sha256=sha(OUT/'manifest.json'),checks=checks,parameter_sha256=before,normalization_sha256=nh,versions_unchanged=True,SOH_installed=False))
 print('NATIVE_SHADOW_PREFLIGHT_PASS',flush=True)


def t0_audit():
 m=lock();funcs=dict(diag.base.corruption_functions(),glass_blur=diag.glass_blur_exact)
 for i,c in enumerate(read(DEV/'manifest.json')['cases']):
  dest=OUT/'t0'/(c['id']+'.json')
  if dest.exists():continue
  assert c['init_index'] in (1,2)
  suite,_,raw=diag.base.setup(c)
  try:
   renderer(suite,raw);obs=diag.base.perturb(raw,c,0,funcs)
   oldroot=diag.SEV3 if c['group']=='Sensor' else diag.OLD
   old=read(oldroot/'pairs'/(c['id']+'_frozen.json'))
   assert diag.base.snapshot(suite,raw)==old['start'] and diag.base.snapshot(suite,obs)==old['observed_start']
   r=measure(obs,fits_for(c['task_id']));historical=read(DEV/'cases'/(c['id']+'.json'));deep=historical['gate']['accepted']
   for k in ('absolute','weber'):r[k]['combined']=deep and r[k]['optical']
   original=read(ABS/'cases'/(c['id']+'.json'))
   assert r['absolute']['combined']==original['combined'] and abs(r['absolute']['score']-original['score'])<2e-6
   write(dest,dict(case=c,deep=deep,historical_pixels_exact=True,**r))
   print('T0',i+1,c['id'],flush=True)
  finally:suite.close()
 write(OUT/'t0_COMPLETE.json',dict(cases=50,manifest_sha256=sha(OUT/'manifest.json'),no_policy_inference=True))


def keyframe(out,obs):
 payload={k:obs[k] for k in (*diag.base.KEYS,'robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos','language')}
 out.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(out,**payload)
 return sha(out)


def worker(shard,workers):
 m=lock();pre=read(OUT/'preflight.json');assert pre['status']=='PASS' and pre['manifest_sha256']==sha(OUT/'manifest.json')
 actor=load_actor();bh=model_hash(actor._model);assert bh==pre['parameter_sha256']==BASE_HASH
 versions=[p._version for p in actor._model.parameters()];nh=normalization_hash(actor._model);assert nh==pre['normalization_sha256']
 gates=read(DEV/'source_gate.json')['tasks']
 for idx,job in enumerate(m['jobs']):
  if idx%workers!=shard:continue
  out=OUT/'episodes'/(job['id']+'.json')
  if out.exists():
   saved=read(out);assert saved['manifest_sha256'] in [sha(OUT/'manifest.json'),*m.get('accepted_parent_manifest_sha256',[])] and saved['job']==job
   continue
  case,seed=job['case'],job['seed'];assert case['group']=='Lighting' and case['init_index']==1
  old=read(OLD/(job['id']+'.json'));oldf=old['arms']['frozen'];oldtrace=oldf['trace']
  refs=reference_for(CALIB,case['task_id']);threshold=gates[str(case['task_id'])]['threshold'];fits=fits_for(case['task_id'])
  suite,spec,obs=diag.base.setup(case);start_time=time.monotonic();trace=[];seen=set();h=hashlib.sha256();success=False;keyframes=[]
  progress=OUT/'progress'/(job['id']+'.jsonl');progress.parent.mkdir(parents=True,exist_ok=True)
  assert not progress.exists(),'Partial execution exists:retain and investigate,never silently rerun'
  try:
   render=renderer(suite,obs);initial=diag.base.snapshot(suite,obs)
   initial_qualification=initial_replay_qualification(initial,paired.render_state(suite),oldf)
   actor.reset(0);seed_torch(seed)
   with progress.open('x') as stream:
    for step in range(220):
     snapshot=diag.base.snapshot(suite,obs);rs=paired.render_state(suite)
     action,data=shadow_step(actor,obs,refs,threshold,fits)
     previous=oldtrace[step] if step<len(oldtrace) else None
     comparison=dict(available=previous is not None)
     if previous is not None:
      comparison.update(same_snapshot=snapshot==previous['snapshot'],same_render_state=rs==previous['render_state'],
       same_rng_before=data['rng_before']==previous['rng_before'],same_rng_after=data['rng_after']==previous['rng_after'],
       action_bit_exact=bool(np.array_equal(action,np.asarray(previous['action'],np.float32))))
      assert comparison['same_rng_before'] and comparison['same_rng_after'],('Frozen RNG stream drift',job['id'],step)
     frame=dict(step=step,snapshot=snapshot,render_state=rs,action=action.tolist(),historical_comparison=comparison,**data)
     flags={'initial':step==0,'first_deep':data['deep'],'first_abs':data['absolute']['combined'],
       'first_weber':data['weber']['combined'],'first_weber_blocks_deep':data['deep'] and not data['weber']['combined']}
     tags=[tag for tag,value in flags.items() if value and tag not in seen]
     if tags:
      path=OUT/'keyframes'/job['id']/f'step{step:03d}.npz';digest=keyframe(path,obs)
      keyframes.append(dict(step=step,tags=tags,path=str(path.relative_to(OUT)),sha256=digest,snapshot=snapshot));seen.update(tags)
     h.update(action.tobytes());trace.append(frame);stream.write(json.dumps(frame,allow_nan=False)+'\n');stream.flush()
     assert versions==[p._version for p in actor._model.parameters()]
     result=suite.step(action);obs=result.obs;success=bool(result.success)
     if step%40==0:
      write(OUT/'worker_status'/f'{shard}.json',dict(episode=job['id'],step=step+1,elapsed_seconds=time.monotonic()-start_time))
      print('STEP',job['id'],step+1,flush=True)
     if result.done or success:break
   assert bh==model_hash(actor._model) and nh==normalization_hash(actor._model) and all(not p.requires_grad and p.grad is None for p in actor._model.parameters())
   row=dict(job=job,manifest_sha256=sha(OUT/'manifest.json'),policy='native Frozen;shadow gates never executed',success=success,steps=len(trace),
    seconds=time.monotonic()-start_time,initial_snapshot=initial,initial_qualification=initial_qualification,renderer=render,model_parameter_sha256=bh,normalization_sha256=nh,versions_unchanged=True,
    action_sha256=h.hexdigest(),progress_sha256=sha(progress),trace=trace,keyframes=keyframes,
    historical_success=oldf['success'],historical_steps=oldf['steps'],historical_action_sha256=oldf['action_sha256'],
    full_historical_action_hash_equal=h.hexdigest()==oldf['action_sha256'],source_historical_sha256=sha(OLD/(job['id']+'.json')))
   write(out,row);print('EPISODE_COMPLETE',job['id'],success,len(trace),flush=True)
  except BaseException:
   write(OUT/'failures'/(job['id']+'.json'),dict(job=job,completed_steps=len(trace),traceback=traceback.format_exc(),no_silent_retry=True));raise
  finally:suite.close()


def series_stats(traces,key):
 all_steps=[v for trace in traces for v in trace];values=[bool(key(f)) for f in all_steps]
 per=[sum(bool(key(f)) for f in tr)/len(tr) for tr in traces]
 runs=[]
 for tr in traces:
  longest=current=0
  for f in tr:
   current=current+1 if key(f) else 0;longest=max(longest,current)
  runs.append(longest)
 return dict(replans=len(values),accepted=sum(values),pooled_rate=sum(values)/len(values),mean_episode_rate=float(np.mean(per)),
  median_episode_rate=float(np.median(per)),max_episode_rate=max(per),episodes_ever=sum(any(key(f) for f in tr) for tr in traces),
  first_accepted=sum(bool(key(tr[0])) for tr in traces),later_trigger_only=sum(not key(tr[0]) and any(key(f) for f in tr[1:]) for tr in traces),max_consecutive=max(runs))


def report():
 m=lock();t0_done=read(OUT/'t0_COMPLETE.json');assert t0_done['cases']==50 and t0_done['manifest_sha256'] in [sha(OUT/'manifest.json'),*m.get('accepted_parent_manifest_sha256',[])]
 rows=[read(OUT/'episodes'/(j['id']+'.json')) for j in m['jobs']];assert len(rows)==30
 counts={}
 t0=[read(OUT/'t0'/(c['id']+'.json')) for c in read(DEV/'manifest.json')['cases']]
 for name in ('absolute','weber'):
  groups={g:[r for r in t0 if r['case']['group']==g] for g in ('Clean','Lighting','Background','Sensor')}
  for family in diag.base.FAMILIES:groups[family]=[r for r in t0 if r['case']['subgroup']==family]
  counts[name]={g:dict(n=len(rr),optical=sum(r[name]['optical'] for r in rr),combined=sum(r[name]['combined'] for r in rr)) for g,rr in groups.items()}
 traces=[r['trace'] for r in rows];stats={'deep_Frozen':series_stats(traces,lambda f:f['deep'])}
 for name in ('absolute','weber'):stats[name]=series_stats(traces,lambda f,n=name:f[n]['combined'])
 legacy=[read(OLD/(j['id']+'.json'))['arms']['soh']['trace'] for j in m['jobs']]
 oldstats=series_stats(legacy,lambda f:f['gate']['accepted'])
 harmed={}
 for r in rows:
  jid=r['job']['id']
  if jid in m['historical_harmed_episode_ids']:
   harmed[jid]={k:series_stats([r['trace']],fn) for k,fn in [('deep',lambda f:f['deep']),('absolute',lambda f:f['absolute']['combined']),('weber',lambda f:f['weber']['combined'])]}
 qualified={name:bool(counts[name]['Sensor']['combined']>=18 and counts[name]['Background']['combined']<=2 and stats[name]['pooled_rate']<=.03) for name in ('absolute','weber')}
 chosen='absolute' if qualified['absolute'] else 'weber' if qualified['weber'] else None
 compact=[]
 for r in rows:
  comparison=[f['historical_comparison'] for f in r['trace'] if f['historical_comparison']['available']]
  compact.append({k:r[k] for k in ('job','success','steps','seconds','historical_success','historical_steps','full_historical_action_hash_equal','action_sha256','keyframes')} | dict(
   first_historical_divergence=next((f['step'] for f in r['trace'] if f['historical_comparison']['available'] and not all(f['historical_comparison'][k] for k in ('same_snapshot','same_render_state','action_bit_exact'))),None),
   same_rng_prefix=all(f['same_rng_before'] and f['same_rng_after'] for f in comparison)))
 audit=dict(status='PASS',episodes=30,steps=sum(r['steps'] for r in rows),SOH_installed=False,
  files={r['job']['id']:sha(OUT/'episodes'/(r['job']['id']+'.json')) for r in rows},all_model_parameters_frozen=True,
  all_native_calls_2_1_10=all(f['native_calls']==dict(encoder=2,prefill=1,flow=10) for r in rows for f in r['trace']),
  initial_qualifications={r['job']['id']:initial_replay_qualification(r['initial_snapshot'],r['trace'][0]['render_state'],read(OLD/(r['job']['id']+'.json'))['arms']['frozen']) for r in rows},
  scope='Native Frozen collection valid;historical path equality separately reported;not a new gated-policy success test')
 audit['all_initial_physical_and_render_exact']=all(q['physical_exact'] and q['render_exact'] for q in audit['initial_qualifications'].values())
 audit['initial_pixel_exact_episodes']=sum(q['pixels_exact'] for q in audit['initial_qualifications'].values())
 assert audit['all_native_calls_2_1_10'] and audit['all_initial_physical_and_render_exact']
 write(OUT/'raw_audit.json',audit);write(OUT/'episodes_compact.json',compact)
 summary=dict(schema='lighting30_shadow_report_v1',manifest_sha256=sha(OUT/'manifest.json'),audit_status='PASS',audit_sha256=sha(OUT/'raw_audit.json'),
  native_Frozen_success=sum(r['success'] for r in rows),native_Frozen_n=30,historical_Frozen_success=20,
  historical_full_action_hash_matches=sum(r['full_historical_action_hash_equal'] for r in rows),
  historical_outcome_matches=sum(r['success']==r['historical_success'] for r in rows),initial_pixel_exact_episodes=audit['initial_pixel_exact_episodes'],
  initial_legacy_native_only_episodes=[k for k,q in audit['initial_qualifications'].items() if not q['pixels_exact']],
  rates_on_new_Frozen_paths=stats,historical_SOH_paths_only=oldstats,t0=counts,historical_harmed_episodes_on_new_Frozen_paths=harmed,
  decision=dict(eligible_by_fixed_counts_and_Frozen_rate=qualified,candidate_for_later_validation=chosen,
    branch='A:eligible for later gated-policy validation' if chosen else 'B:stop these pixel-gate candidates',
    new_gated_policy_rollout_autostart=False,static_training_autostart=False),
  qualifications=['Frozen paths differ from adaptive policy paths;no gate-success inference','old15.13% uses old SOH denominator,not the new Frozen denominator',
    '20/30 reproduction is checked once,never forced with outcome retries','No third candidate or threshold search;both candidates retained','Dev only,not a blind claim'])
 write(OUT/'summary.json',summary)
 lines=['# Lighting30 native Frozen shadow audit','','Exactly30 Frozen episodes;two read-only candidate rules;no SOH application or training.',
  f"Native Frozen: {summary['native_Frozen_success']}/30; historical20/30. Full action-hash matches: {summary['historical_full_action_hash_matches']}/30.",
  '', '| Source/path | accepted / replans | pooled rate | episode mean | episodes ever | later-only | longest run |', '|---|---:|---:|---:|---:|---:|---:|']
 for name,d in dict(stats,old_SOH_history=oldstats).items():lines.append(f"| {name} | {d['accepted']}/{d['replans']} | {d['pooled_rate']:.4%} | {d['mean_episode_rate']:.4%} | {d['episodes_ever']} | {d['later_trigger_only']} | {d['max_consecutive']} |")
 lines+=['','The old SOH rate and new Frozen shadow rate have different trajectories/denominators. Compare candidate and deep rates on the same new Frozen paths.',
 '', '## t0 existing Dev50','', '| Candidate | Clean | Lighting | Background | Sensor |', '|---|---:|---:|---:|---:|']
 for name,g in counts.items():lines.append('| '+name+' | '+' | '.join(f"{g[k]['combined']}/{g[k]['n']}" for k in ('Clean','Lighting','Background','Sensor'))+' |')
 lines+=['','## Fixed decision','','```json',json.dumps(summary['decision'],indent=2),'```','',
 'No new success result for a gated policy. Selection eligibility does not imply action safety. Full per-episode differences and historical harmed cases retained in JSON.','']
 (OUT/'REPORT.md').write_text('\n'.join(lines));write(OUT/'COMPLETE.json',dict(summary_sha256=sha(OUT/'summary.json'),episodes=30,gate_updates=0))
 print('SHADOW30_COMPLETE',json.dumps(summary['decision']),flush=True)


def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','fit','preflight','t0','worker','report'));p.add_argument('--shard',type=int,default=0);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
 torch.set_num_threads(2)
 with torch.no_grad():
  if a.stage=='prepare':prepare()
  elif a.stage=='fit':source_fit()
  elif a.stage=='preflight':preflight()
  elif a.stage=='t0':t0_audit()
  elif a.stage=='worker':worker(a.shard,a.workers)
  else:report()
if __name__=='__main__':main()
