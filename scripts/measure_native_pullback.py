"""Sealed214-frame descriptive native-output pullback census; no adapter."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from audit_smolvla_causal_source import (ROOT,SOURCE,RECEIPT,RECEIPT_HASH,BASE_HASH,load_actor,read,write,sha,
 framehash,batch_to_cuda,model_hash,buffers_hash,tensor_hash,rng_hash)
from preflight_native_pullback import OUT,forward_pair
from dacsc.native_action_tape import gram_pair

CUTS=('L0','L3','post');COMPONENTS=('xyz','rotation')
SCALE=np.array([.05,.05,.05,.5,.5,.5],dtype=np.float64)
CODE=('scripts/measure_native_pullback.py','scripts/preflight_native_pullback.py','dacsc/native_action_tape.py',
 'scripts/audit_smolvla_causal_source.py','scripts/phase3_smolvla_common.py','dacsc/smolvla_causal_probe.py','tests/test_native_action_tape.py')

def prepare():
 OUT.mkdir(parents=True,exist_ok=True);assert sha(RECEIPT)==RECEIPT_HASH
    pre=read(OUT/'preflight.json');assert pre['status']=='PASS' and all(r['all_six_cut_features_bit_exact'] for r in pre['records'])
    assert all(sha(ROOT/p)==h for p,h in pre['code_sha256'].items())
 receipt=read(OUT/'submitted_code_receipt.json');assert receipt['code_sha256']=={p:sha(ROOT/p) for p in CODE}
 from robosuite.controllers import load_controller_config
 controller=load_controller_config(default_controller='OSC_POSE')
 for key,val in [('input_min',-1),('input_max',1),('control_delta',True)]:assert controller[key]==val
 assert np.array_equal(np.array(controller['output_max']),SCALE) and np.array_equal(np.array(controller['output_min']),-SCALE)
 m=dict(schema='native_pullback_census_v1',source_commit=receipt['git_commit'],code_sha256=receipt['code_sha256'],
  source_receipt_sha256=RECEIPT_HASH,source=read(RECEIPT)['tasks'],parameter_sha256=BASE_HASH,preflight_sha256=sha(OUT/'preflight.json'),
  buffers_sha256=pre['buffers_sha256'],
  protocol=dict(scope='all214 existing SmolVLA source-init0 Clean frames;zero new environment steps/training/adapter;no Dev/Blind/P1',
   source_weighting='uniform frames;uniform tokens per cut;pool training9tasks excluding held task;report frame counts',
   noise='same private CPU-generator seed0 explicit Gaussian z0 for every frame;clone per sampler;one noise realization only',
   sampler='native H50/E1/Euler10;only out-of-place Euler and identical unnormalize body without no_grad;all forward values must match native exactly',
   checks='all214 unpadded50x7 actions,normalized50x32 actions,and all6cut feature tensors bit exact;encoder2/prefill1/Flow10;no gradient fallback',
   differentiation='six exact coordinate reverse-mode calls of first executed clipped action;no scalar random-projection approximation',
   components={'xyz':'3D clipped OSC command Jacobians scaled by.05m independently','rotation':'3D clipped rotation-vector command Jacobians scaled by.5rad independently'},
   no_unit_mixing=True,gripper_excluded=True,
   diagonal='sum_xyz_or_rot_axes J_i.T J_i averaged over N tokens then over frames',
   coherent='sum_xyz_or_rot_axes outer(mean_i J_i,mean_i J_i),then over frames;literal normalized definition;global-common-shift metric=N^2*Gcoh',
   covariance='float64 pooled raw moments,empirical covariance plus exact dense Ledoit-Wolf isotropic shrinkage;patches not claimed IID',
   folds='ten task-LOTO fits of Sigma and G;perview/percut/percomponent/aggregation;full spectra',
   stability='top10% and15% ranks predeclared;B=Sigma^.5 U;Euclidean QR in original feature coordinates;pairwise principal cosines;overlapping folds not independent',
   extra_check='held-task raw gradient energy capture of training-fold original-coordinate subspaces,compared descriptively to dimension/D',
   rank_warning='per-frame Gcoh rank<=3;fold rank<=min(D,3*training_frames);low-rank alone is not nuisance separation',
   interpretation='source local derivative geometry only;no task correctness,nuisance identification,finite shift safety or binary impossibility theorem',
   run='four independent batch1 workers by task%4;atomic per-task stats and append-only per-frame metadata;no result-driven parameter change'),
  controller={k:controller[k] for k in ('type','input_min','input_max','output_min','output_max','control_delta')})
 import inspect
 import lerobot.common.policies.smolvla.modeling_smolvla as native_model
 import lerobot.common.policies.smolvla.smolvlm_with_expert as native_expert
 import lerobot.common.policies.normalize as native_norm
 m['native_code_sha256']={module.__file__:sha(module.__file__) for module in (native_model,native_expert,native_norm)}
 m['runtime']=dict(torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda,GPU=torch.cuda.get_device_name(0))
 assert 'RTX 3090' in m['runtime']['GPU']
 assert sum(t['n'] for t in m['source'])==214
 p=OUT/'manifest.json'
 if p.exists():assert read(p)==m
 else:write(p,m)
 print('CENSUS_SEALED',sha(p),flush=True)

def lock():
 m=read(OUT/'manifest.json');assert sha(RECEIPT)==m['source_receipt_sha256']
 for p,h in m['code_sha256'].items():assert sha(ROOT/p)==h,p
 for p,h in m['native_code_sha256'].items():assert sha(p)==h,p
 return m

def accumulate_feature(stats,prefix,x):
 x=x[0].double();n,d=x.shape
 if prefix+'_sx' not in stats:
  for key,shape in [('sx',(d,)),('sxx',(d,d)),('srx',(d,)),('sr2',())]:stats[prefix+'_'+key]=torch.zeros(shape,device=x.device,dtype=torch.float64)
  stats[prefix+'_n']=0
 r=x.square().sum(1)
 stats[prefix+'_sx']+=x.sum(0);stats[prefix+'_sxx']+=x.T@x
 stats[prefix+'_srx']+=(r[:,None]*x).sum(0);stats[prefix+'_sr2']+=r.square().sum();stats[prefix+'_n']+=n

def worker(shard,workers):
 m=lock();actor=load_actor();policy=actor._model;assert model_hash(policy)==BASE_HASH
 buffer_hash=buffers_hash(policy);versions=[p._version for p in policy.parameters()]
 assert buffer_hash==m['buffers_sha256']
 gen=torch.Generator(device='cpu').manual_seed(0);noise=torch.randn((1,50,policy.config.max_action_dim),generator=gen).cuda();nh=tensor_hash(noise)
 for item in m['source']:
  task=item['task']
  if task%workers!=shard:continue
  path=OUT/'tasks'/f'task{task}.json'
  if path.exists():assert read(path)['manifest_sha256']==sha(OUT/'manifest.json');continue
  p=SOURCE/f'task{task}.pt';assert sha(p)==item['cache_sha256']
  frames=torch.load(p,map_location='cpu',weights_only=False)['batches'];assert len(frames)==item['n']
  progress=OUT/'progress'/f'task{task}.jsonl';progress.parent.mkdir(exist_ok=True)
  assert not progress.exists(),'retain partial evidence;explicit repair before retry'
  stats={};start=time.monotonic();rows=[]
  with progress.open('x') as stream:
   for index,raw in enumerate(frames):
    assert framehash(raw)==item['frame_sha256'][index]
    torch.cuda.reset_peak_memory_stats();before=rng_hash();t=time.monotonic()
    native,diff,tape,checks=forward_pair(actor,batch_to_cuda(raw),noise)
    leaves=[x for key in CUTS for x in tape.caps[key]]
    for cut in CUTS:
     for view,x in enumerate(tape.caps[cut]):accumulate_feature(stats,f'{cut}_v{view}',x.detach())
    with torch.enable_grad():executed=diff.clamp(-1,1)[0,0,:6]
    norms=[]
    for axis in range(6):
     grads=torch.autograd.grad(executed[axis],leaves,retain_graph=axis<5,allow_unused=False)
     assert all(torch.isfinite(g).all() for g in grads)
     norms.append([float(g.float().norm()) for g in grads])
     component=COMPONENTS[axis//3]
     for k,g in enumerate(grads):
      cut=CUTS[k//2];view=k%2
      d,c=gram_pair(g[0].detach().double()*SCALE[axis])
      for kind,value in [('diag',d),('coh',c)]:
       key=f'{cut}_v{view}_{component}_{kind}'
       if key not in stats:stats[key]=torch.zeros_like(value)
       stats[key]+=value
    assert rng_hash()==before and tensor_hash(noise)==nh
    assert all(p.grad is None for p in policy.parameters())
    assert versions==[p._version for p in policy.parameters()]
    row=dict(task=task,frame=index,source_hash=item['frame_sha256'][index],**checks,gradient_norms=norms,
      raw_first_action=native[0,0,:7].float().cpu().tolist(),executed_first_action=native[0,0,:7].clamp(-1,1).float().cpu().tolist(),
      near_clip_boundary=[bool(float(v.abs())==1) for v in native[0,0,:6]],noise_sha256=nh,
      rng_unchanged=True,seconds=time.monotonic()-t,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    rows.append(row);stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
    print(json.dumps(dict(shard=shard,task=task,frame=index+1,total=len(frames),seconds=round(row['seconds'],2))),flush=True)
    del native,diff,tape,leaves,executed,grads,d,c,value
  output={k:v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v) for k,v in stats.items()}
  output['frames']=np.asarray(len(frames));dest=OUT/'stats'/f'task{task}.npz';dest.parent.mkdir(exist_ok=True)
  temp=dest.with_suffix('.pending.npz');np.savez_compressed(temp,**output);temp.replace(dest)
  write(path,dict(task=task,frames=len(frames),manifest_sha256=sha(OUT/'manifest.json'),stats_sha256=sha(dest),
    progress_sha256=sha(progress),rows=rows,seconds=time.monotonic()-start))
  print('NATIVE_SPECTRUM_TASK_COMPLETE',task,flush=True)
 assert model_hash(policy)==BASE_HASH and buffers_hash(policy)==buffer_hash and versions==[p._version for p in policy.parameters()]
 write(OUT/f'worker{shard}.json',dict(status='PASS',manifest_sha256=sha(OUT/'manifest.json'),shard=shard,workers=workers,
  parameters_buffers_versions_unchanged=True,parameter_sha256=BASE_HASH,buffers_sha256=buffer_hash,noise_sha256=nh))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','worker'));p.add_argument('--shard',type=int,default=0);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
 (prepare if a.stage=='prepare' else lambda:worker(a.shard,a.workers))()
