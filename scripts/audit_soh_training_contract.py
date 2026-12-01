import json,hashlib,tarfile
from pathlib import Path
import torch
from phase3_smolvla_common import load_actor,setup_case,seed_torch
from phase4_soh_train import _flow_velocity
actor=load_actor();p=actor._model;suite,_,obs=setup_case(0,0)
try:
 b=actor._build_observation(obs);bn=p._prepare_batch(dict(b));raw=p.prepare_state(b);normal=p.prepare_state(bn)
 seed_torch(0);noise=torch.randn((1,50,32),device='cuda',dtype=torch.float32)
 velocity=[]
 for t in (1.,.5,.1):
  a=_flow_velocity(actor,b,noise=noise.clone(),flow_time=t);n=_flow_velocity(actor,bn,noise=noise.clone(),flow_time=t)
  velocity.append(dict(t=t,first10_real7_l2=float((a[:,:10,:7]-n[:,:10,:7]).norm()),normalized_velocity_l2=float(n[:,:10,:7].norm())))
 seen=[];core=p.model;original=core.denoise_step
 def capture(*args,**kw):
  x=args[2] if len(args)>2 else kw['x_t'];t=args[3] if len(args)>3 else kw['timestep']
  seen.append(dict(t=float(t[0]),distance_from_initial_noise=float((x-noise).norm())))
  return original(*args,**kw)
 core.denoise_step=capture
 try:
  images,masks=p.prepare_images(bn);lt,lm=p.prepare_language(bn)
  with torch.no_grad():core.sample_actions(images,masks,lt,lm,normal,noise=noise.clone())
 finally:core.denoise_step=original
 archive=Path('/hy-tmp/soh_v2.tar.gz')
 with tarfile.open(archive) as f:s=f.extractfile('scripts/phase4_soh_train.py').read().decode()
 start=s.index('def _flow_velocity');end=s.index('def collect_frames')
 result=dict(scope='one source task0 init0 Clean state; no adaptation/training or target evaluation',state_l2=float((raw-normal).norm()),state_max_abs=float((raw-normal).abs().max()),teacher_velocity_comparison=velocity,
 native_flow_steps=seen,archived_helper_has_prepare_batch='_prepare_batch' in s[start:end],archived_helper_sha256=hashlib.sha256(s[start:end].encode()).hexdigest(),
 findings=['Source auxiliary action loss feeds raw state to prepare_state, which only pads; native policy first normalizes state.',
 'Training passes initial Gaussian noise at every sampled t; native Euler updates x_t at each step. This is off-trajectory teacher consistency, not integrated-action matching.'],
 limitation='Mismatch confirmed; contribution to particular closed-loop harms or success-rate ceiling not measured. Existing closed-loop outcomes remain valid for the existing checkpoint.')
 out=Path('/hy-tmp/patch-diag/runs/soh_train_contract_audit_20261201.json');out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
finally:suite.close()
