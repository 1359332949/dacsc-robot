"""Matched-cache subspace normalization study; historical basis is reference only.

Both raw-state and normalized-state Gramians use the same214cache frames,
noise,projection probes,times and streaming estimator. Otherwise historical
4-frame/task versus new214-frame bases would confound normalization and data.
"""
import argparse,copy,hashlib,json,random,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import phase4_soh_subspace as basis
import phase4_soh_train as train
import phase4_soh_statefix as statefix
import phase4_soh_clean5_eval as source
import phase4_smolvla_actmad as runtime
from phase3_smolvla_common import load_actor,seed_torch,sha
from dacsc.smolvla_soh import SOHModuleV2
ROOT=Path('/hy-tmp/patch-diag');OUT=ROOT/'runs/soh_subspace_contract_v1'
CACHE=ROOT/'runs/soh_statefix_v1/source_cache';ARMS=('raw_basis','normalized_basis')
def write(p,v):runtime.write(p,v)
def read(p):return json.loads(Path(p).read_text())
def ckpt(arm):return OUT/arm/'soh.pt'
def basisfile(arm):return OUT/(arm+'.npz')
def params_hash(module):
 h=hashlib.sha256()
 for n,p in module.named_parameters():h.update(n.encode());h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
def batch(task,index=0):
 z=torch.load(CACHE/f'task{task}.pt',map_location='cpu',weights_only=False)
 b=z['batches'][index];return {k:v.cuda() if torch.is_tensor(v) else v for k,v in b.items()}
def prepare():
 receipts=[read(CACHE/f'task{t}.json') for t in range(10)]
 assert sum(r['n'] for r in receipts)==214
 for t,r in enumerate(receipts):assert sha(CACHE/f'task{t}.pt')==r['cache_sha256']
 m,cases=statefix.inventory();assert len(cases)==50
 files=('scripts/phase4_soh_subspace_contract.py','scripts/phase4_soh_subspace.py','scripts/phase4_soh_train.py','scripts/phase4_soh_statefix.py','scripts/phase4_smolvla_actmad.py','scripts/phase3_smolvla_common.py','dacsc/smolvla_soh.py')
 value=dict(arms=ARMS,cases=cases,source_cache={str(t):r['cache_sha256'] for t,r in enumerate(receipts)},code_sha256={f:sha(ROOT/f) for f in files},calib_sha256=sha(source.CALIB),gate_manifest_sha256=sha(source.DIAG/'manifest.json'),
 protocol=dict(sole_variable='Normalization in source action-Jacobian subspace estimation;paired old raw-state vs native normalized-state path',
 matched_control='Both bases re-estimated on exact same214cached frames. Historical old77cd basis used only as reference,not a causally matched control.',
 basis_estimator='all214 frames;times(.25,.75);same paired Gaussian noise and random7DOF probes;per-view G=gTg streaming mean;full768 eigendecomposition;beta1 spectral damping;no fallback',
 training='two fresh matched SOHModuleV2,rank16,bases8,seed0,6modes,30epochs,6420updates,AdamW1e-3,cosine30,act1,id.5;native-normalized training helper unchanged',
 fixed='same hashed214 inputs,initial learned parameters,epoch shuffle order,source stats,gate,K1,EMA0,Flow random-t initial-noise surrogate;no new source tasks or target labels',
 eval='50existing Spatial Dev conditions,seed0,two contemporaneous arms,100episodes;no new Frozen',H=50,E=1,Euler=10,max_steps=220,precision='native BF16/CPU pixels',renderer='NVIDIA EGL RTX3090',noise=0,source_frames=214))
 p=OUT/'manifest.json'
 if p.exists():assert read(p)==json.loads(json.dumps(value))
 else:write(p,value)

def preflight_inputs(actor):
 b=batch(0);p=actor._model;core=p.model;saved=statefix.rng_save();queues=copy.deepcopy(p._queues);seen={}
 class Captured(Exception):pass
 def capture(images,masks,lang,lang_mask,state=None):
  seen.update(images=[x.detach().clone() for x in images],state=state.detach().clone(),lang=lang.detach().clone(),lang_mask=lang_mask.detach().clone());raise Captured()
 try:
  p.reset()
  with patch.object(core,'embed_prefix',new=capture):
   try:p.select_action(dict(b))
   except Captured:pass
  native=dict(seen);seen.clear()
  with patch.object(core,'embed_prefix',new=capture):
   try:basis.flow_velocity_gradient(actor,dict(b),torch.Generator(device='cuda').manual_seed(0),.25)
   except Captured:pass
  assert all(torch.equal(x,y) for x,y in zip(seen['images'],native['images']))
  for k in ('state','lang','lang_mask'):assert torch.equal(seen[k],native[k])
  return dict(status='PASS',new_basis_input_matches_native=True,train_input=statefix.native_input_check(actor,b))
 finally:p._queues=queues;statefix.rng_restore(saved)

def bases():
 prepare();actor=load_actor();actor_hash=runtime.param_hash(actor._model);write(OUT/'input_preflight.json',preflight_inputs(actor))
 gen=torch.Generator(device='cuda').manual_seed(0);grams={a:torch.zeros(768,768,device='cuda') for a in ARMS};n=0;records=[]
 for task in range(10):
  z=torch.load(CACHE/f'task{task}.pt',map_location='cpu',weights_only=False)
  for idx,b0 in enumerate(z['batches']):
   b={k:v.cuda() if torch.is_tensor(v) else v for k,v in b0.items()}
   assert statefix.framehash(b)==read(CACHE/f'task{task}.json')['frame_sha256'][idx]
   for t in (.25,.75):
    before=gen.get_state();after=None
    for arm in ARMS:
     gen.set_state(before)
     if arm=='raw_basis':
      with patch.object(actor._model,'_prepare_batch',new=lambda x:x):g,_=basis.flow_velocity_gradient(actor,dict(b),gen,t)
     else:g,_=basis.flow_velocity_gradient(actor,dict(b),gen,t)
     if after is None:after=gen.get_state()
     else:assert torch.equal(gen.get_state(),after),'Noise/projection stream mismatch'
     for v in g:
      v=v[0].float();assert v.shape==(1024,768) and torch.isfinite(v).all();grams[arm].add_(v.T@v)
    n+=2
   if idx%8==0:print('BASIS_PROGRESS',task,idx,flush=True)
  records.append(dict(task=task,frames=len(z['batches']),cache_sha256=sha(CACHE/f'task{task}.pt')))
 assert n==856 and runtime.param_hash(actor._model)==actor_hash
 operators={};energy={}
 for arm in ARMS:
  gram=grams[arm]/n;values,vectors=torch.linalg.eigh(gram);order=torch.argsort(values,descending=True);values=values[order].clamp_min(0);vectors=vectors[:,order].contiguous()
  assert torch.allclose(vectors.T@vectors,torch.eye(768,device='cuda'),atol=1e-4)
  np.savez_compressed(basisfile(arm),eigenvalues=values.cpu().numpy(),v_basis=vectors.cpu().numpy(),u_geo=vectors[:,:256].cpu().numpy())
  d=1/(1+values/values.mean().clamp_min(1e-12));operators[arm]=(vectors*d[None])@vectors.T
  energy[arm]={str(k):float(values[:k].sum()/values.sum()) for k in (16,64,128,256,384,768)}
 write(OUT/'bases_receipt.json',dict(source_frames=214,gradient_views_per_arm=n,flow_times=[.25,.75],paired_rng=True,all_native_no_fallback=True,source=records,
 basis_sha256={a:sha(basisfile(a)) for a in ARMS},energy_prefix=energy,relative_damping_operator_difference=float((operators['normalized_basis']-operators['raw_basis']).norm()/operators['raw_basis'].norm()),
 historical_basis_sha256=sha(ROOT/'runs/phase4_soh/subspace_7dof_init0.npz'),historical_basis_not_overwritten=True))
 print('BASES_COMPLETE',flush=True)

def training(arm):
 prepare();assert read(OUT/'bases_receipt.json')['basis_sha256'][arm]==sha(basisfile(arm))
 d=OUT/arm;d.mkdir(exist_ok=True);checks=[];orders=[]
 cls=train.SOHModuleV2;old_collect=train.collect_frames;old_shuffle=random.shuffle
 class Recorded(cls):
  def __init__(self,*args,**kw):
   super().__init__(*args,**kw);write(d/'initial_parameters.json',dict(learned_parameters_sha256=params_hash(self),parameters=sum(p.numel() for p in self.parameters())))
   other=OUT/(ARMS[1] if arm==ARMS[0] else ARMS[0])/'initial_parameters.json';deadline=time.monotonic()+180
   while not other.exists():
    if time.monotonic()>deadline:raise RuntimeError('Other paired training did not initialize;halt')
    time.sleep(1)
   assert read(other)['learned_parameters_sha256']==params_hash(self),'Paired model initialization mismatch'
 def collect(actor,task,frames_per_task):
  p=CACHE/f'task{task}.pt';assert sha(p)==read(OUT/'manifest.json')['source_cache'][str(task)]
  z=torch.load(p,map_location='cpu',weights_only=False);batches=[{k:v.cuda() if torch.is_tensor(v) else v for k,v in b.items()} for b in z['batches']]
  assert [statefix.framehash(b) for b in batches]==read(CACHE/f'task{task}.json')['frame_sha256']
  statefix.rng_restore(z['rng_after']);checks.append(statefix.native_input_check(actor,batches[0]));checks.append(statefix.native_input_check(actor,batches[-1]));return batches
 def shuffle(order):
  old_shuffle(order);orders.append(hashlib.sha256(np.asarray(order,dtype=np.int64).tobytes()).hexdigest())
 train.SOHModuleV2=Recorded;train.collect_frames=collect;random.shuffle=shuffle
 args=argparse.Namespace(subspace=basisfile(arm),calib=source.CALIB,out=ckpt(arm),tasks=10,frames_per_task=32,epochs=30,steps=0,rank=16,num_bases=8,v2=True,damping_beta=1.,num_perturb_modes=6,lr=1e-3,id_weight=.5,act_weight=1.,seed=0,checkpoint_every=1)
 try:train.main(args)
 finally:train.SOHModuleV2=cls;train.collect_frames=old_collect;random.shuffle=old_shuffle
 assert len(orders)==30
 write(d/'training_complete.json',dict(checkpoint_sha256=sha(ckpt(arm)),basis_sha256=sha(basisfile(arm)),epoch_shuffle_sha256=orders,native_input_checks=checks,source_frames=214,epochs=30,updates=6420))
 print('TRAINING_COMPLETE',arm,flush=True)

def matched_training_check():
 a,b=[read(OUT/x/'training_complete.json') for x in ARMS]
 assert a['epoch_shuffle_sha256']==b['epoch_shuffle_sha256']
 assert read(OUT/ARMS[0]/'initial_parameters.json')['learned_parameters_sha256']==read(OUT/ARMS[1]/'initial_parameters.json')['learned_parameters_sha256']
 write(OUT/'training_pair_audit.json',dict(status='PASS',same_source_inputs=True,same_initial_learned_parameters=True,same30epoch_shuffles=True,updates_per_arm=6420))

def configure():
 statefix.OUT=OUT;statefix.OLD=ckpt(ARMS[0]);statefix.NEW=ckpt(ARMS[1]);statefix.ARMS=ARMS;statefix.prepare=prepare

def preflight():
 prepare();matched_training_check();configure();statefix.preflight()
def worker(shard,workers):configure();statefix.worker(shard,workers)
def report():
 from analyze_phase4_closeout_campaign import calc
 rows=[read(p) for p in sorted((OUT/'pairs').glob('*.json'))];assert len(rows)==50
 groups={'Total50':rows,**{g:[r for r in rows if r['case']['group']==g] for g in ('Clean','Lighting','Background','Sensor')}}
 for g in sorted({r['case']['subgroup'] for r in rows if r['case']['group'] in ('Sensor','Background')}):groups[g]=[r for r in rows if r['case']['subgroup']==g]
 tables={g:calc(rr,ARMS[1],ARMS[0]) for g,rr in groups.items()}
 write(OUT/'summary.json',dict(pairs=50,episodes=100,tables=tables,protocol=read(OUT/'manifest.json')['protocol'],bases=read(OUT/'bases_receipt.json'),training_pair=read(OUT/'training_pair_audit.json'),raw_sha256={p.name:sha(p) for p in (OUT/'pairs').glob('*.json')}))
 lines=['# Matched-cache SOH subspace state normalization','','Both bases re-estimated on same214inputs;both models freshly trained with identical initialization,order and budget. Historical77cd basis is reference only.','', '| group | raw-state basis | normalized-state basis | rescue/harm | net | exact p | task-cluster95%CI pp |','|---|---:|---:|---:|---:|---:|---|']
 for g,r in tables.items():lines.append(f"| {g} | {r['reference_success']}/{r['n']} | {r['success']}/{r['n']} | {r['rescued']}/{r['harmed']} | {r['net']:+d} | {r['p']:.6g} | {r['task_cluster95_pp']} |")
 lines+=['','Single-seed previously accessed Spatial Dev;no contemporary Frozen;no geometry safety guarantee. Flow state sampling and all other loss definitions unchanged.']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('REPORT_COMPLETE',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=('bases','training','preflight','worker','report'));p.add_argument('--arm',choices=ARMS);p.add_argument('--shard',type=int,default=0);p.add_argument('--workers',type=int,default=4);a=p.parse_args();torch.set_num_threads(1)
 if a.mode=='training':training(a.arm)
 elif a.mode=='worker':worker(a.shard,a.workers)
 else:globals()[a.mode]()
