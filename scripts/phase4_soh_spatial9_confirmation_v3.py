"""Preregistered Spatial9 paired confirmation with disclosed legacy-source gap.

This does NOT repair or override the failed zero-exposure qualification. No
algorithm changes;one frozen b4fe SOH versus contemporary Frozen,135pairs.
"""
import argparse,datetime,hashlib,json,os,re
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import phase3_smolvla_shift as shift
import phase3_smolvla_deepgate_closedloop as paired
import phase4_soh_clean5_eval as source
import phase4_smolvla_actmad as runtime
from phase3_smolvla_common import load_actor,reference_for,seed_torch,sha
from dacsc.smolvla_soh import SmolVLASOHAdapter
ROOT=Path('/hy-tmp/patch-diag');OUT=ROOT/'runs/soh_spatial9_confirmation_v3';AUDIT=ROOT/'runs/soh_spatial9_heldout_v1';TASKS=(0,1,2,4,5,6,7,8,9);ARMS=('frozen','soh')
SOURCE_BINDINGS={'scripts/phase4_soh_clean5_eval.py':'scripts/runtime_snapshots/phase4_soh_clean5_eval_server_20261203.py'}
EXPECTED_BASE='2910e8f470bee65604f66083efb5425e0551cc4533ce57dbb15116db88bcca4b'
ASSETS={
 'soh':('runs/phase4_soh/soh_v2_ckpt.pt','b4fe1ac8c4d206fa13f445c93b351682a488170de8ac117fb9c799d7145a8ceb'),
 'calibration':('runs/phase3_smolvla/spatial_init0_calib.npz','e573729434d6cdba404d887dc3f685d33b6c67fd6901cd487c512a18fa0ef606'),
 'source_gate':('runs/phase3_smolvla_unified_diag_v1/source_gate.json','b046038cbbaee77fe23a4d20d639b5c54f8728b1ff27444aa0a57977737655c1'),
 'subspace':('runs/phase4_soh/subspace_7dof_init0.npz','77cd50012ffe62a75cb990c96f790159c76e8e59e0ca9c49ce14813077392c34')}
read=lambda p:json.loads(Path(p).read_text())
write=runtime.write
SOH=ROOT/ASSETS['soh'][0]
CODE=('scripts/runtime_snapshots/phase4_soh_clean5_eval_server_20261203.py','scripts/phase4_soh_spatial9_confirmation_v3.py','scripts/collect_soh_spatial9_confirmation_v3_once.py','scripts/collect_phase4_closeout_once.py','scripts/package_review_bundle.py','scripts/audit_soh_spatial9_confirmation_v3.py','scripts/run_soh_spatial9_confirmation_v3.sh','scripts/phase4_smolvla_actmad.py','scripts/phase4_soh_clean5_eval.py','scripts/phase3_smolvla_common.py','scripts/phase3_smolvla_shift.py','scripts/phase3_smolvla_deepgate_closedloop.py','scripts/analyze_phase4_closeout_campaign.py','dacsc/smolvla_soh.py','dacsc/smolvla_actmad.py','dacsc/smolvla_v1_hook.py','dacsc/plus_glass_exact.py','dacsc/static_visual_v2.py')
def module_hash(m):
 h=hashlib.sha256()
 for n,v in m.state_dict().items():h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
def versions(m,include_buffers=True):return [(n,p._version) for n,p in m.named_parameters()]+([(n,b._version) for n,b in m.named_buffers()] if include_buffers else [])
def prepare(commit):
 assert len(commit)==40 and all(c in '0123456789abcdef' for c in commit)
 failed=read(AUDIT/'overlap_audit.json');assert failed['status']=='FAIL' and failed['confirmed_or_possible_task_scope_overlaps']==0 and failed['blocked_fields']==failed['unresolved_source_fit_fields']
 cases=read(AUDIT/'candidate_conditions.json')['cases'];assert len(cases)==135 and {c['task_id'] for c in cases}==set(TASKS)
 assert sum(c['group']=='Clean' for c in cases)==45 and sum(c['group']=='Sensor' for c in cases)==90
 for f in ('motion_blur','gaussian_blur','zoom_blur','glass_blur','fog'):assert sum(c['subgroup']==f for c in cases)==18
 for t in TASKS:assert sorted(c['init_index'] for c in cases if c['task_id']==t and c['group']=='Sensor')==list(range(10,20))
 assets={k:dict(path=p,sha256=sha(ROOT/p),expected=h) for k,(p,h) in ASSETS.items()};assert all(a['sha256']==a['expected'] for a in assets.values())
 value=dict(schema='soh_spatial9_confirmation_v3',encoder_counter_scope='vision.encoder body;cached vision_model facade calls excluded',technical_revision=dict(counter_correction='Outer vision_model hooks count cached facade reads;hook the real encoder body instead. No inference operation changed.',prior_counter_attempt_manifest_sha256='2dda746a0a6447e902b9ef5f4598cd066bc7bdbc4efb450c721f7922bddb5710',prior_manifest_sha256='2ab1701d3a62cdb52fdcbbf9ff7733b01319c17a55f999d784fd038c03edd343',reason='Correct a harness-only CPU-device assertion:NumPy pixel scaling is CPU;native tensors/state normalization are CUDA. No native inference operation changed.',prior_target_policy_access=0),execution_source_bindings=SOURCE_BINDINGS,native_model_parameter_sha256=EXPECTED_BASE,native_revision='6721902bc4d61e50a3bfdb11dfb4cb626f05d102',corruption_source_sha256=sha(shift.PLUS/'libero/libero/envs/env_wrapper.py'),git_commit=commit,cases=cases,arms=ARMS,assets=assets,code_sha256={f:sha(ROOT/f) for f in CODE},state_fingerprints_sha256=sha(AUDIT/'initial_state_fingerprints.json'),case_table_sha256=sha(AUDIT/'candidate_conditions.json'),preregistration_date='2026-12-03',
 historical_qualification=dict(original_zero_exposure_audit_status='FAIL',original_audit_sha256=sha(AUDIT/'overlap_audit.json'),unresolved_source_fit_fields=failed['unresolved_source_fit_fields'],confirmed_target_execution_scope_overlap=0,zero_historical_exposure_claim=False,legacy_capture_manifest_missing='c78729ac5c2ed5bfbf75f361f9dade13558391678aa974a2835a18240f3a27f5',limitation='Legacy source-fit task identity is incomplete;this is not a100%unseen project-history blind test'),
 revision_basis=dict(user_direction='可能丢了，你自己决定吧',decision='Proceed with a preregistered paired confirmation and disclose historical source-provenance gap. Preserve failed admission audit;do not relabel it PASS.',method_unchanged=True,case_table_unchanged=True),
 protocol=dict(suite='libero_spatial',task_ids=list(TASKS),excluded_task=3,pairs=135,episodes=270,Clean45=45,Sensor90=90,Sensor_family_n=18,seed=0,H=50,E=1,Euler=10,max_steps=220,warmup=10,precision='native BF16;NumPy pixel scaling on CPU;observation tensors and state normalization on native CUDA',renderer='NVIDIA RTX3090EGL;reject Mesa',noise=0,K=1,ema_beta=0.,reference='original10task init0 LOTO references retained,including Task3as source;no refitting',gate='unmodified source deep score>threshold',order='Frozen/SOH if case_index%2==0,reverse if odd',workers=4,bootstrap='10000task-cluster draws,seed2026120101,nine task clusters',statistics='exact two-sided binomtest on paired discordances;no p-value target stopping',pixel_cache='existing same physical+render state only;<=64pixels/view,<=1uint8LSB;both cameras',preflight='unscored previously used Dev task0Clean init2 and Sensor init1;no target-outcome screening',claim_scope='Prespecified frozen-method paired confirmation with incomplete legacy source provenance;not untouched full benchmark or zero-exposure blindness'))
 OUT.mkdir(parents=True,exist_ok=True);submitted=read(OUT/'submitted_code_receipt.json');assert submitted['git_commit']==commit and submitted['code_sha256']==value['code_sha256'] and submitted['execution_source_bindings']==SOURCE_BINDINGS;value['submitted_code_receipt_sha256']=sha(OUT/'submitted_code_receipt.json');p=OUT/'manifest.json'
 if p.exists():assert read(p)==json.loads(json.dumps(value))
 else:write(p,value)
 print('PREREGISTERED',sha(p),flush=True)
def lock():
 m=read(OUT/'manifest.json');assert m['native_model_parameter_sha256']==EXPECTED_BASE and sha(shift.PLUS/'libero/libero/envs/env_wrapper.py')==m['corruption_source_sha256'];assert m['historical_qualification']['original_zero_exposure_audit_status']=='FAIL' and not m['historical_qualification']['zero_historical_exposure_claim']
 for r in m['assets'].values():assert sha(ROOT/r['path'])==r['sha256']==r['expected']
 for f,h in m['code_sha256'].items():assert sha(ROOT/f)==h,f
 for active,snapshot in SOURCE_BINDINGS.items():assert sha(ROOT/active)==sha(ROOT/snapshot)
 assert sha(OUT/'submitted_code_receipt.json')==m['submitted_code_receipt_sha256']
 assert sha(AUDIT/'initial_state_fingerprints.json')==m['state_fingerprints_sha256'] and sha(AUDIT/'candidate_conditions.json')==m['case_table_sha256']
 assert sha(AUDIT/'overlap_audit.json')==m['historical_qualification']['original_audit_sha256'];return m

def renderer(suite,obs):
 from OpenGL.GL import glGetString,GL_VENDOR,GL_RENDERER,GL_VERSION
 r=dict(vendor=glGetString(GL_VENDOR).decode(),renderer=glGetString(GL_RENDERER).decode(),gl_version=glGetString(GL_VERSION).decode(),gpu=torch.cuda.get_device_name(0),agent_shape=list(obs['agentview_image'].shape),wrist_shape=list(obs['robot0_eye_in_hand_image'].shape),noise=int(suite._env.noise))
 assert r['vendor']=='NVIDIA Corporation' and 'RTX 3090' in r['renderer'] and 'RTX 3090' in r['gpu'] and 'Mesa' not in r['gl_version'],r
 assert r['agent_shape']==r['wrist_shape']==[256,256,3] and r['noise']==0 and suite.max_steps==220;return r

class CallAudit:
 def __init__(self,actor):
  self.actor=actor;self.records=[];self.normalization_devices=[];self.context=None;core=actor._model.model;expert=core.vlm_with_expert;vision=expert.vlm.model.vision_model
  self.counts={};self.original_act=actor.act;self.original_forward=expert.forward;self.original_denoise=core.denoise_step;self.core=core;self.expert=expert
  def forward(*a,**kw):
   if kw.get('fill_kv_cache'):self.counts['prefill']+=1
   return self.original_forward(*a,**kw)
  def denoise(*a,**kw):self.counts['flow']+=1;return self.original_denoise(*a,**kw)
  def encoder(*a):self.counts['encoder']+=1
  def act(obs):
   self.counts=dict(encoder=0,prefill=0,flow=0)
   if self.context is not None:
    c=self.context['case'];p=OUT/'access'/(c['id']+'_'+self.context['arm']+'.json')
    if not p.exists():write(p,dict(case=c,arm=self.context['arm'],policy_input_access_entered=True,manifest_sha256=sha(OUT/'manifest.json'),time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
   pred=self.original_act(obs);assert self.counts['prefill']==1 and self.counts['flow']==10 and self.counts['encoder'] in (2,4),self.counts
   self.records.append(dict(self.counts));return pred
  def normalization(module,args,output):
   self.normalization_devices.append(dict(input_device=str(args[0]['observation.state'].device),output_device=str(output['observation.state'].device)))
  self.norm_handle=actor._model.normalize_inputs.register_forward_hook(normalization)
  self.handle=vision.encoder.register_forward_hook(encoder);self.expert.forward=forward;self.core.denoise_step=denoise;self.actor.act=act
 def close(self):self.norm_handle.remove();self.handle.remove();self.expert.forward=self.original_forward;self.core.denoise_step=self.original_denoise;self.actor.act=self.original_act

def preflight():
 m=lock();actor=load_actor();soh=source.load_soh(SOH).requires_grad_(False);bh=runtime.param_hash(actor._model);assert bh==EXPECTED_BASE;sh=module_hash(soh);bv=versions(actor._model,include_buffers=False);sv=versions(soh);checks=[];renderers=[];native=CallAudit(actor)
 old,cases=source.manifest(('Clean','Sensor'));cases=[next(c for c in cases if c['task_id']==0 and c['group']==group) for group in ('Clean','Sensor')]
 try:
  for c in cases:
   suite,_,raw=shift.setup(c)
   try:
    renderers.append(renderer(suite,raw));refs=reference_for(source.CALIB,c['task_id']);tau=read(ROOT/ASSETS['source_gate'][0])['tasks'][str(c['task_id'])]['threshold'];obs=shift.perturb(raw,c,0,runtime.funcs());batch=actor._build_observation(obs)
    batch_devices={k:str(batch[k].device) for k in ('observation.images.image','observation.images.image2','observation.state')}
    assert all(batch[k].device.type==torch.device(actor.device).type for k in batch_devices)
    for bkey,okey in (('observation.images.image','agentview_image'),('observation.images.image2','robot0_eye_in_hand_image')):
     expected=torch.from_numpy(np.ascontiguousarray(actor._prep_image(obs[okey]).astype(np.float32)/255.0)).permute(2,0,1).unsqueeze(0)
     assert torch.equal(batch[bkey].detach().cpu(),expected),'Native CPU NumPy pixel scaling contract differs'
    actor.reset(0);seed_torch(0);f=actor.act(obs);assert native.records[-1]==dict(encoder=2,prefill=1,flow=10)
    for accept in (False,True):
     actor.reset(0);seed_torch(0);ad=SmolVLASOHAdapter(actor._model,refs,tau,soh,ema_beta=0.,decision_override=accept)
     try:ad.begin();a=actor.act(obs);g=ad.end()
     finally:ad.close()
     assert np.isfinite(a).all() and native.records[-1]==dict(encoder=4 if accept else 2,prefill=1,flow=10) and g['encoder_calls']==native.records[-1]['encoder']
     if not accept:assert np.array_equal(f,a)
     checks.append(dict(case=c,forced_accept=accept,reject_exact=not accept,finite=True,native_calls=native.records[-1]))
   finally:suite.close()
  assert native.normalization_devices and all(d['input_device'].startswith('cuda') and d['output_device'].startswith('cuda') for d in native.normalization_devices)
  assert bh==runtime.param_hash(actor._model) and sh==module_hash(soh) and bv==versions(actor._model,include_buffers=False) and sv==versions(soh)
  assert all(not p.requires_grad and p.grad is None for p in actor._model.parameters()) and all(not p.requires_grad and p.grad is None for p in soh.parameters())
  write(OUT/'preflight.json',dict(status='PASS',scope='Technical inference checks on old Dev,not historical-blindness admission',manifest_sha256=sha(OUT/'manifest.json'),checks=checks,renderers=renderers,base_model_sha256=bh,soh_module_sha256=sh,parameter_versions_unchanged=True,CPU_numpy_pixel_scaling_verified=True,native_tensor_devices=batch_devices,state_normalization_devices=native.normalization_devices))
 finally:native.close()
 print('PREFLIGHT_PASS',flush=True)

def pair_check(row):
 f,s=row['arms']['frozen'],row['arms']['soh'];assert f['start']==s['start'] and f['observed_start']==s['observed_start'] and f['trace'][0]['render_state']==s['trace'][0]['render_state']
 for x,y in zip(f['trace'],s['trace']):assert x['rng_before']==y['rng_before'] and x['rng_after']==y['rng_after']
 for arm,a in row['arms'].items():
  assert a['finite_actions'] and a['weights_frozen_and_versions_unchanged'] and a['steps']==len(a['trace']) and 0<a['steps']<=220
  for frame in a['trace']:
   want=2 if arm=='frozen' or not frame['gate']['accepted'] else 4;assert frame['native_call_counts']==dict(encoder=want,prefill=1,flow=10)
 return dict(initial_physical_render_and_bilateral_pixels_equal=True,common_Torch_CPU_CUDA_RNG_prefix_equal=True,weights_unchanged=True)

def worker(shard,workers):
 m=lock();pre=read(OUT/'preflight.json');assert pre['status']=='PASS' and pre['manifest_sha256']==sha(OUT/'manifest.json');actor=load_actor();soh=source.load_soh(SOH).requires_grad_(False)
 bh=runtime.param_hash(actor._model);sh=module_hash(soh);assert bh==pre['base_model_sha256'] and sh==pre['soh_module_sha256'];bv=versions(actor._model,include_buffers=False);sv=versions(soh);native=CallAudit(actor)
 fps=read(AUDIT/'initial_state_fingerprints.json');states={(r['task_id'],r['init_index']):r for r in fps['states']};assets={r['task_id']:r for r in fps['assets']};gates=read(ROOT/ASSETS['source_gate'][0])['tasks'];original_setup=shift.setup;latest={}
 def setup(c):
  suite,spec,raw=original_setup(c)
  try:
   assert c['task_id'] in TASKS and 10<=c['init_index']<=19
   meta=suite._spec_index[spec.episode_id];assert sha(meta['bddl_file'])==assets[c['task_id']]['bddl_sha256'];assert meta['language']==c['language'] and not re.search(r'\d',meta['language'])
   v=meta['init_state'];a=np.ascontiguousarray(v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v));assert hashlib.sha256(a.tobytes()).hexdigest()==states[(c['task_id'],c['init_index'])]['native_sha256']
   latest['renderer']=renderer(suite,raw);return suite,spec,raw
  except BaseException:suite.close();raise
 dest=OUT/'pairs';dest.mkdir(exist_ok=True)
 try:
  with patch.object(shift,'setup',setup):
   for idx,c in enumerate(m['cases']):
    if idx%workers!=shard:continue
    p=dest/(c['id']+'.json')
    if p.exists():
     saved=read(p);assert saved['case']==c and saved['manifest_sha256']==sha(OUT/'manifest.json');pair_check(saved);continue
    rows={};cache={};order=ARMS if idx%2==0 else ARMS[::-1];refs=reference_for(source.CALIB,c['task_id']);tau=gates[str(c['task_id'])]['threshold']
    for arm in order:
     native.context=dict(case=c,arm=arm);before=len(native.records);row=runtime.rollout(actor,c,arm,refs,tau,soh,cache);calls=native.records[before:];assert len(calls)==row['steps']
     for frame,count in zip(row['trace'],calls):frame['native_call_counts']=count
     assert bh==runtime.param_hash(actor._model) and sh==module_hash(soh) and bv==versions(actor._model,include_buffers=False) and sv==versions(soh)
     row.update(renderer=dict(latest['renderer']),weights_frozen_and_versions_unchanged=True);rows[arm]=row;print('ARM_DONE',c['id'],arm,row['success'],row['steps'],flush=True)
    r=dict(seed=0,case=c,arms=rows,order=list(order),manifest_sha256=sha(OUT/'manifest.json'),checkpoint_sha256=m['assets']['soh']['sha256'],base_model_sha256=bh,soh_module_sha256=sh,historical_zero_exposure_claim=False)
    r['pairing']=pair_check(r);write(p,r);print('PAIR_DONE',c['id'],flush=True)
 finally:native.close()

def report():
 from analyze_phase4_closeout_campaign import calc
 m=lock();audit=read(OUT/'independent_audit.json');assert audit['status']=='PASS' and audit['pairs']==135 and audit['episodes']==270
 rows=[read(OUT/'pairs'/(c['id']+'.json')) for c in m['cases']];groups={'Total135':rows,'Clean45':[r for r in rows if r['case']['group']=='Clean'],'Sensor90':[r for r in rows if r['case']['group']=='Sensor']}
 for family in ('motion_blur','gaussian_blur','zoom_blur','glass_blur','fog'):groups[family]=[r for r in rows if r['case']['subgroup']==family]
 tables={g:calc(rr,'soh','frozen') for g,rr in groups.items()}
 result=dict(experiment_kind='preregistered_paired_confirmation_with_incomplete_legacy_source_provenance',audit_status='PASS',audit_scope='Raw paired execution and asset integrity only;not historical blindness',audit_sha256=sha(OUT/'independent_audit.json'),historical_zero_exposure_audit_status='FAIL',zero_historical_exposure_claim=False,historical_qualification=m['historical_qualification'],pairs=135,episodes=270,tables=tables,manifest_sha256=sha(OUT/'manifest.json'),protocol=m['protocol'],raw_sha256={p.name:sha(p) for p in sorted((OUT/'pairs').glob('*.json'))})
 write(OUT/'summary.json',result)
 lines=['# Spatial9预注册配对确认：历史来源缺口已披露','','历史零曝光资格：FAIL/未证明。技术执行审计：PASS。本轮不称100%未访问盲测。固定b4fe权重，9任务、135对/270局，未因结果调整方法。','', '| Group | Frozen | SOH | Rescue/harm | Delta pp | Exact p | Task95%CI pp | Gate rate |','|---|---:|---:|---:|---:|---:|---|---:|']
 for group,r in tables.items():lines.append(f"| {group} | {r['reference_success']}/{r['n']} | {r['success']}/{r['n']} | {r['rescued']}/{r['harmed']} | {r['delta_pp']:+.2f} | {r['p']:.6g} | {r['task_cluster95_pp']} | {r['gate']['rate']:.2%} |")
 lines+=['','九任务聚类，单策略种子，旧源拟合任务身份仍有不可核验记录。Task3不计分，原10任务LOTO参考不变。Clean零discordance不证明总体零误伤；不以p值或CI达标为继续/停止条件。全部访问和原始轨迹保留。']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('REPORT_COMPLETE',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=('prepare','preflight','worker','report'));p.add_argument('--git-commit');p.add_argument('--shard',type=int,default=0);p.add_argument('--workers',type=int,default=4);a=p.parse_args();torch.set_num_threads(1)
 if a.mode=='prepare':prepare(a.git_commit)
 elif a.mode=='worker':worker(a.shard,a.workers)
 else:globals()[a.mode]()
