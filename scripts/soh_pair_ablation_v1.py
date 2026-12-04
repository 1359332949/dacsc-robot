"""Source-only paired-frame training. No old trainer edits, no Dev/Blind access."""
import argparse,json,random,time,traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import phase4_soh_train as legacy
from phase4_soh_statefix import native_input_check
from phase3_smolvla_common import reference_for
from audit_smolvla_causal_source import (ROOT,SOURCE,RECEIPT,RECEIPT_HASH,BASE_HASH,read,write,sha,
 load_actor,model_hash,buffers_hash,tensor_hash,framehash,batch_to_cuda)
from dacsc.soh_pair_protocol import COUNTS,partner,PerturbSpec,sample_spec,apply_perturb,pair_loss,combine
from dacsc.smolvla_soh import SOHModuleV2,SOHModule,SmolVLASOHAdapter

OUT=ROOT/'runs/soh_pair_ablation_v1';BASIS=ROOT/'runs/phase4_soh/subspace_7dof_init0.npz';CALIB=ROOT/'runs/phase3_smolvla/spatial_init0_calib.npz'
BASIS_HASH='77cd50012ffe62a75cb990c96f790159c76e8e59e0ca9c49ce14813077392c34'
CALIB_HASH='e573729434d6cdba404d887dc3f685d33b6c67fd6901cd487c512a18fa0ef606'
ARMS=('control','treatment');WEIGHTS=dict(control=0.,treatment=.1)
CODE=('scripts/soh_pair_ablation_v1.py','dacsc/soh_pair_protocol.py','tests/test_soh_pair_protocol.py',
 'docs/SOH_PAIR_ABLATION_V1_PROTOCOL.md','scripts/phase4_soh_train.py','dacsc/smolvla_soh.py',
 'scripts/phase4_soh_statefix.py','scripts/phase3_smolvla_common.py','scripts/audit_smolvla_causal_source.py','dacsc/smolvla_v1_hook.py')


def paramhash(module):
 import hashlib
 h=hashlib.sha256()
 for name,p in module.named_parameters():h.update(name.encode());h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
 return h.hexdigest()


def atomic_save(value,path):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.pending');torch.save(value,tmp);tmp.replace(path)


def seal():
 OUT.mkdir(parents=True,exist_ok=True);submitted=read(OUT/'submitted_code_receipt.json')
 assert submitted['code_sha256']=={f:sha(ROOT/f) for f in CODE}
 assert sha(RECEIPT)==RECEIPT_HASH and sha(BASIS)==BASIS_HASH and sha(CALIB)==CALIB_HASH
 source=read(RECEIPT)['tasks'];assert [r['n'] for r in source]==list(COUNTS)
 for t,r in enumerate(source):assert sha(SOURCE/f'task{t}.pt')==r['cache_sha256']
 m=dict(schema='soh_pair_ablation_v1',source_commit=submitted['git_commit'],code_sha256=submitted['code_sha256'],source_receipt_sha256=RECEIPT_HASH,
  source=source,basis_sha256=BASIS_HASH,calibration_sha256=CALIB_HASH,base_parameter_sha256=BASE_HASH,
  initial_seed=0,epochs=30,updates=6420,source_frame_exposures_per_arm=12840,weights=WEIGHTS,
  geometry_parent_sha256=sha(ROOT/'runs/source_contraction_v1/evaluation.json'),
  oracle_parent_sha256=sha(ROOT/'runs/smolvla_source_oracle_v1/manifest.json'),
  scope='source training and offline native-action diagnostics only;no Dev/Blind/closed-loop;Flow surrogate retained')
 path=OUT/'manifest.json'
 if path.exists():assert read(path)==m
 else:write(path,m)
 print('PAIR_PROTOCOL_SEALED',sha(path),flush=True)


def lock():
 m=read(OUT/'manifest.json');assert sha(RECEIPT)==m['source_receipt_sha256'] and sha(BASIS)==m['basis_sha256'] and sha(CALIB)==m['calibration_sha256']
 for f,h in m['code_sha256'].items():assert sha(ROOT/f)==h,f
 return m


def load_frames():
 m=lock();frames=[]
 for t,row in enumerate(m['source']):
  path=SOURCE/f'task{t}.pt';assert sha(path)==row['cache_sha256']
  batches=torch.load(path,map_location='cpu',weights_only=False)['batches'];assert len(batches)==COUNTS[t]
  for i,b in enumerate(batches):assert framehash(b)==row['frame_sha256'][i]
  frames.append([batch_to_cuda(b) for b in batches])
 return frames


def new_soh():
 with np.load(BASIS) as z:
  return SOHModuleV2(v_basis=torch.as_tensor(z['v_basis'],device='cuda'),eigenvalues=torch.as_tensor(z['eigenvalues'],device='cuda'),rank=16,num_bases=8,damping_beta=1.).cuda()


def initialized_soh():
 r=read(OUT/'initial_receipt.json');assert sha(OUT/'init_ckpt.pt')==r['sha256']
 obj=torch.load(OUT/'init_ckpt.pt',map_location='cpu',weights_only=False);model=new_soh();model.load_state_dict(obj['state_dict'],strict=True)
 assert paramhash(model)==r['learned_parameters_sha256']
 return model


def initialize():
 lock();assert not (OUT/'init_ckpt.pt').exists()
 torch.manual_seed(0);torch.cuda.manual_seed_all(0);model=new_soh();assert torch.count_nonzero(model.b_basis)==0
 atomic_save(dict(state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}),OUT/'init_ckpt.pt')
 write(OUT/'initial_receipt.json',dict(sha256=sha(OUT/'init_ckpt.pt'),learned_parameters_sha256=paramhash(model),zero_basis=True,manifest_sha256=sha(OUT/'manifest.json')))
 print('PAIR_INITIAL_SAVED',flush=True)


def make_tapes():
 lock();dest=OUT/'tapes';dest.mkdir(exist_ok=True);rows=[]
 for epoch in range(30):
  path=dest/f'epoch{epoch+1}.pt'
  if path.exists():raise FileExistsError('Tape already exists;do not silently regenerate')
  order=[(t,i) for t,n in enumerate(COUNTS) for i in range(n)];random.Random(epoch).shuffle(order);records=[]
  for step,(t,i) in enumerate(order):
   gen=torch.Generator(device='cpu').manual_seed(1000*epoch+step)
   specs=[sample_spec(gen),sample_spec(gen)];noise=torch.randn((1,50,32),generator=gen)
   ft=float(torch.empty(1).uniform_(.1,.9,generator=gen));j=partner(i,COUNTS[t])
   records.append(dict(task=t,i=i,j=j,specs=specs,noise=noise,time=ft))
  atomic_save(records,path);rows.append(dict(epoch=epoch+1,sha256=sha(path),pairs=len(records)))
  print('PAIR_TAPE_SAVED',epoch+1,flush=True)
 write(OUT/'tape_receipt.json',dict(manifest_sha256=sha(OUT/'manifest.json'),epochs=rows,updates=6420,explicit_tensor_specs=True))


def tape(epoch):
 r=read(OUT/'tape_receipt.json');assert r['manifest_sha256']==sha(OUT/'manifest.json');path=OUT/'tapes'/f'epoch{epoch+1}.pt'
 assert sha(path)==r['epochs'][epoch]['sha256']
 return torch.load(path,map_location='cpu',weights_only=False)


def fingerprints(raw,refs):
 return [SOHModule.build_raw_fingerprint(raw['l3'][v],raw['l12'][v],(refs[3][0][v],refs[3][1][v]),(refs[12][0][v],refs[12][1][v])) for v in range(2)]


def frame_graph(actor,soh,batch,refs,specs,noise,ft,identity):
 p=actor._model;vision=p.model.vlm_with_expert.vlm.model.vision_model
 clean_images,_=p.prepare_images(p._prepare_batch(dict(batch)));_,clean=legacy._capture_vision(vision,clean_images)
 teacher=torch.cat([x.float() for x in clean['l12']],0)
 pert=dict(batch)
 for v,key in enumerate(('observation.images.image','observation.images.image2')):pert[key]=apply_perturb(batch[key],specs[v])
 images,_=p.prepare_images(p._prepare_batch(dict(pert)));_,raw=legacy._capture_vision(vision,images);fps=fingerprints(raw,refs)
 _,fixed=legacy._capture_vision(vision,images,soh=soh,fps=fps);pred=torch.cat([x.float() for x in fixed['l12']],0)
 feat=F.mse_loss(pred,teacher)/(teacher.var()+1e-6)+(1-F.cosine_similarity(pred.flatten(1),teacher.flatten(1),dim=1)).mean()
 y=legacy._flow_velocity(actor,dict(batch),noise=noise.clone(),flow_time=ft)[:,:10,:7].float().detach()
 a=legacy._flow_velocity(actor,pert,soh=soh,fps=fps,noise=noise.clone(),flow_time=ft)[:,:10,:7].float()
 act=F.mse_loss(a,y)/(y.var()+1e-6)
 if identity:
  clean_fps=fingerprints(clean,refs);_,clean_fixed=legacy._capture_vision(vision,clean_images,soh=soh,fps=clean_fps)
  ident=sum(F.mse_loss(a0.float(),b0.float()) for a0,b0 in zip(clean_fixed['l12'],clean['l12']))
 else:ident=feat.new_zeros(())
 audit=dict(source_sha256=framehash(batch),perturbed_sha256=[tensor_hash(pert[k]) for k in ('observation.images.image','observation.images.image2')],
  fingerprint_sha256=[tensor_hash(x) for x in fps],teacher_velocity_sha256=tensor_hash(y),fingerprint_recomputed_from_own_frame=True)
 return feat+act+.5*ident,a,y,audit,dict(feat=float(feat.detach()),act=float(act.detach()),identity=float(ident.detach()))


def step_graph(actor,soh,frames,refs,record,step):
 t=record['task'];i=record['i'];j=record['j'];assert j==partner(i,COUNTS[t]) and i!=j
 noise=record['noise'].cuda();nh=tensor_hash(noise);specs=record['specs'];specsha=[s.digest() for s in specs]
 base_i,a,y,ai,pi=frame_graph(actor,soh,frames[t][i],refs[t],specs,noise,record['time'],step%5==0)
 base_j,b,z,aj,pj=frame_graph(actor,soh,frames[t][j],refs[t],specs,noise,record['time'],step%5==0)
 assert tensor_hash(noise)==nh
 base=.5*(base_i+base_j);pair=pair_loss(a,b,y,z)
 assert torch.isfinite(base) and torch.isfinite(pair)
 proof=dict(task=t,i=i,j=j,spec_sha256=specsha,noise_sha256=nh,time=record['time'],frame_i=ai,frame_j=aj)
 return base,pair,proof,dict(base_i=pi,base_j=pj)


def grad_norm(grads):
 return float(torch.sqrt(sum(g.detach().double().square().sum() for g in grads if g is not None)))


def native_action(actor,batch,noise,soh=None,refs=None):
 actor.reset(0);adapter=None
 if soh is not None:
  adapter=SmolVLASOHAdapter(actor._model,refs,0.,soh,ema_beta=0.,decision_override=True,audit_inputs=True);adapter.begin()
 try:
  with torch.inference_mode():out=actor._model.predict_action_chunk(dict(batch),noise=noise.clone())[0,:,:7].clamp(-1,1).float().cpu().numpy()
  details=adapter.end() if adapter is not None else dict(accepted=False,encoder_calls=2)
 finally:
  if adapter is not None:adapter.close()
 assert np.isfinite(out).all() and out.shape==(50,7)
 if soh is not None:assert details['accepted'] and details['encoder_calls']==4
 return out,details


def preflight():
 m=lock();actor=load_actor();p=actor._model;assert model_hash(p)==BASE_HASH;bh=buffers_hash(p);versions=[x._version for x in p.parameters()]
 frames=load_frames();refs={t:reference_for(CALIB,t) for t in range(10)};prefix=[]
 for batches in frames:prefix.extend([native_input_check(actor,batches[0]),native_input_check(actor,batches[-1])])
 soh=initialized_soh();records=tape(0);noise=torch.randn((1,50,32),generator=torch.Generator().manual_seed(0)).cuda()
 frozen,_=native_action(actor,frames[0][0],noise);on,_=native_action(actor,frames[0][0],noise,soh,refs[0]);assert np.array_equal(frozen,on)
 parameters=list(soh.parameters());base,pair,proof,_=step_graph(actor,soh,frames,refs,records[0],0)
 gc=torch.autograd.grad(base,parameters,allow_unused=True,retain_graph=True)
 total=base+0.*pair;gt=torch.autograd.grad(total,parameters,allow_unused=True)
 maxerror=0.
 for a,b in zip(gc,gt):
  assert (a is None)==(b is None)
  if a is not None:
   torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5);maxerror=max(maxerror,float((a-b).abs().max()))
 assert float(base.detach())==float(total.detach())
 diagnostics=[]
 for step in range(5):
  base,pair,proof,_=step_graph(actor,soh,frames,refs,records[step],step)
  gb=torch.autograd.grad(base,parameters,allow_unused=True,retain_graph=True);gp=torch.autograd.grad(.1*pair,parameters,allow_unused=True)
  bn,pn=grad_norm(gb),grad_norm(gp);assert np.isfinite([bn,pn]).all() and bn>0
  record=records[step];batch=frames[record['task']][record['i']]
  for v,key in enumerate(('observation.images.image','observation.images.image2')):
   x=apply_perturb(batch[key],record['specs'][v]);assert torch.equal(x,apply_perturb(batch[key],record['specs'][v]))
  diagnostics.append(dict(step=step,base_grad_norm=bn,weighted_pair_grad_norm=pn,ratio=pn/bn,
   loss_base=float(base.detach()),loss_pair=float(pair.detach()),proof=proof))
  write(OUT/'preflight_progress.json',dict(rows=diagnostics));print('PAIR_PREFLIGHT_STEP',step,pn/bn,flush=True)
 ratios=[r['ratio'] for r in diagnostics];passed=np.median(ratios)>=1e-6 and max(ratios)<=10 and any(r>0 for r in ratios)
 assert model_hash(p)==BASE_HASH and buffers_hash(p)==bh and versions==[x._version for x in p.parameters()]
 result=dict(status='PASS' if passed else 'STOP_GRADIENT_SCALE',manifest_sha256=sha(OUT/'manifest.json'),initial_sha256=sha(OUT/'init_ckpt.pt'),
  native_input_checks=prefix,zero_init_full_native_action_bit_exact=True,lambda0_max_gradient_error=maxerror,rows=diagnostics,
  backbone_parameters_buffers_versions_unchanged=True,fingerprint_check='own input hashes and independent computation;equal values permitted')
 write(OUT/'preflight.json',result)
 if not passed:raise RuntimeError('Preflight gradient-scale gate failed;no training/no lambda retuning')
 print('PAIR_PREFLIGHT_PASS',flush=True)


def checkpoint(soh,opt,scheduler,epoch,stream):
 return dict(state_dict={k:v.detach().cpu().clone() for k,v in soh.state_dict().items()},optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch,
  stream=stream,initial_sha256=sha(OUT/'init_ckpt.pt'),manifest_sha256=sha(OUT/'manifest.json'),rank=16,num_bases=8,damping_beta=1.,arch='v2',schema='phase4_soh_ckpt_v1')


def training(arm):
 m=lock();assert arm in ARMS and read(OUT/'preflight.json')['status']=='PASS'
 actor=load_actor();p=actor._model;assert model_hash(p)==BASE_HASH;bh=buffers_hash(p);versions=[x._version for x in p.parameters()]
 frames=load_frames();refs={t:reference_for(CALIB,t) for t in range(10)};soh=initialized_soh();soh.train()
 opt=torch.optim.AdamW(soh.parameters(),lr=1e-3);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=30)
 dest=OUT/arm;dest.mkdir(exist_ok=True);assert not (dest/'training_complete.json').exists()
 start_epoch=0;stream=[]
 available=sorted(dest.glob('epoch*.pt'),key=lambda x:int(x.stem[5:]))
 if available:
  obj=torch.load(available[-1],map_location='cuda',weights_only=False);assert obj['manifest_sha256']==sha(OUT/'manifest.json') and obj['initial_sha256']==sha(OUT/'init_ckpt.pt')
  soh.load_state_dict(obj['state_dict']);opt.load_state_dict(obj['optimizer']);scheduler.load_state_dict(obj['scheduler']);start_epoch=obj['epoch'];stream=obj['stream']
 parameters=list(soh.parameters());overall=time.monotonic()
 for epoch in range(start_epoch,30):
  records=tape(epoch);metrics=[];proofs=[];began=time.monotonic()
  for step,record in enumerate(records):
   base,pair,proof,parts=step_graph(actor,soh,frames,refs,record,step);loss=base+WEIGHTS[arm]*pair
   opt.zero_grad(set_to_none=True);loss.backward();gn=torch.nn.utils.clip_grad_norm_(parameters,1.)
   assert torch.isfinite(gn) and all(x.grad is None or torch.isfinite(x.grad).all() for x in parameters)
   opt.step();metrics.append(dict(step=step,loss=float(loss.detach()),base=float(base.detach()),pair=float(pair.detach()),gradient_norm=float(gn),**parts));proofs.append(proof)
   if step%32==31:
    write(dest/'progress.json',dict(epoch=epoch+1,step=step+1,total_updates=epoch*214+step+1,elapsed_seconds=time.monotonic()-overall))
  scheduler.step();assert versions==[x._version for x in p.parameters()]
  import hashlib
  digest=hashlib.sha256(json.dumps(proofs,sort_keys=True).encode()).hexdigest();stream.append(dict(epoch=epoch+1,input_stream_sha256=digest,tape_sha256=read(OUT/'tape_receipt.json')['epochs'][epoch]['sha256']))
  write(dest/f'epoch{epoch+1}_stream.json',dict(rows=proofs,receipt=stream[-1]));write(dest/f'epoch{epoch+1}_loss.json',dict(rows=metrics,epoch_seconds=time.monotonic()-began))
  atomic_save(checkpoint(soh,opt,scheduler,epoch+1,stream),dest/f'epoch{epoch+1}.pt')
  write(dest/'progress.json',dict(epoch=epoch+1,step=214,total_updates=(epoch+1)*214,elapsed_seconds=time.monotonic()-overall))
  print('PAIR_TRAIN_EPOCH',arm,epoch+1,float(np.mean([r['loss'] for r in metrics])),time.monotonic()-began,flush=True)
 assert model_hash(p)==BASE_HASH and buffers_hash(p)==bh and versions==[x._version for x in p.parameters()] and all(x.grad is None for x in p.parameters())
 obj=checkpoint(soh,opt,scheduler,30,stream);obj.pop('optimizer');obj.pop('scheduler')
 with np.load(BASIS) as z:obj.update(v_basis=torch.as_tensor(z['v_basis']).float(),eigenvalues=torch.as_tensor(z['eigenvalues']).float())
 atomic_save(obj,dest/'soh.pt')
 write(dest/'training_complete.json',dict(status='PASS',arm=arm,weight=WEIGHTS[arm],epochs=30,updates=6420,source_frame_exposures=12840,
  checkpoint_sha256=sha(dest/'soh.pt'),initial_sha256=sha(OUT/'init_ckpt.pt'),manifest_sha256=sha(OUT/'manifest.json'),stream=stream,
  backbone_parameters_buffers_versions_unchanged=True,seconds=time.monotonic()-overall))
 print('PAIR_TRAINING_COMPLETE',arm,flush=True)


def matched():
 lock();a,b=[read(OUT/arm/'training_complete.json') for arm in ARMS]
 assert a['status']==b['status']=='PASS' and a['epochs']==b['epochs']==30 and a['updates']==b['updates']==6420
 assert a['initial_sha256']==b['initial_sha256'] and a['stream']==b['stream']
 for e in range(1,31):assert read(OUT/'control'/f'epoch{e}_stream.json')==read(OUT/'treatment'/f'epoch{e}_stream.json')
 write(OUT/'training_pair_audit.json',dict(status='PASS',manifest_sha256=sha(OUT/'manifest.json'),updates_each=6420,frames_each=12840,
  same_initial=True,same_actual_perturbed_images_fingerprints_teachers_noises_times=True,sole_training_change='lambda_pair0vs.1'))
 print('PAIR_MATCHED_TRAINING_AUDIT_PASS',flush=True)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('seal','initialize','tapes','preflight','train','matched'));parser.add_argument('--arm',choices=ARMS)
 args=parser.parse_args()
 try:
  dict(seal=seal,initialize=initialize,tapes=make_tapes,preflight=preflight,train=lambda:training(args.arm),matched=matched)[args.stage]()
 except BaseException as ex:
  if OUT.exists():write(OUT/f'failure_{args.stage}_{args.arm or "shared"}.json',dict(error=repr(ex),traceback=traceback.format_exc(),stage=args.stage,arm=args.arm))
  raise
