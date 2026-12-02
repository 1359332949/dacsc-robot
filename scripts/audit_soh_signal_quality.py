"""Read-only source diagnostics: no optimizer, no test labels, no checkpoint edits."""
import hashlib,json,random,time,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import phase4_soh_train as train
import phase4_soh_clean5_eval as source
from phase3_smolvla_common import load_actor,sha,reference_for
from phase4_smolvla_actmad import param_hash
from dacsc.smolvla_soh import SOHModule,spatial_hf_ratio
ROOT=Path('/hy-tmp/patch-diag');OUT=ROOT/'runs/soh_signal_quality_audit_v1'

def write(name,v):
 OUT.mkdir(parents=True,exist_ok=True);p=OUT/name;q=p.with_suffix('.pending');q.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');q.replace(p)
def cuda_batch(b):return {k:v.cuda() if torch.is_tensor(v) else v for k,v in b.items()}
def grads(loss,params):
 g=torch.autograd.grad(loss,params,allow_unused=True)
 return torch.cat([(torch.zeros_like(p) if x is None else x.detach()).flatten() for p,x in zip(params,g)]).float()
def norm(g):return float(g.norm())
def cosine(a,b):return float(F.cosine_similarity(a[None],b[None],eps=1e-12)[0])
def soh_hash(m):
 h=hashlib.sha256()
 for k,v in m.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
 return h.hexdigest()

def augmentation_check():
 from unittest.mock import patch
 x=torch.ones(1,3,256,256,device='cuda');kernel=train._gaussian_kernel(15,4.,x.device,x.dtype)[None,None]
 y=F.conv2d(x,kernel.expand(3,1,15,15),padding=7,groups=3)
 original_randint=torch.randint;original_randn=torch.randn;original_grid=F.grid_sample;calls=[]
 def force_mode(low,high,size,**kw):
  if low==0 and high==6 and size==(1,):return torch.tensor([4],device=kw.get('device'))
  return original_randint(low,high,size,**kw)
 def zero_displacement(*shape,**kw):return torch.zeros(*shape,device=kw.get('device'),dtype=kw.get('dtype'))
 def record_grid(*args,**kw):calls.append(dict(align_corners=kw.get('align_corners'),mode=kw.get('mode')));return original_grid(*args,**kw)
 gen=torch.Generator(device='cuda').manual_seed(0)
 with patch.object(torch,'randint',new=force_mode),patch.object(torch,'randn',new=zero_displacement),patch.object(F,'grid_sample',new=record_grid):
  production=train.generic_perturb(x,gen,6)
 assert len(calls)==1 and calls[0]['align_corners'] is True
 assert float((production-x).abs().max())<1e-5
 axis=torch.linspace(-1,1,256,device='cuda');yy,xx=torch.meshgrid(axis,axis,indexing='ij');grid=torch.stack([xx,yy],-1)[None]
 negative=original_grid(x,grid,align_corners=False,mode='bilinear')
 result=dict(gaussian_white_input=dict(center=float(y[0,0,128,128]),edge=float(y[0,0,0,128]),corner=float(y[0,0,0,0])),
 production_zero_displacement=dict(captured_calls=calls,max_abs_from_identity=float((production-x).abs().max()),corner=float(production[0,0,0,0]),no_grid_alignment_bug=True),
 negative_control_only=dict(align_corners=False,corner=float(negative[0,0,0,0]),not_production=True),
 correction='Previous manual audit incorrectly used align_corners=False;that production-bug claim is withdrawn. Production uses True and matching linspace grid.')
 write('augmentation_contract.json',result)
 if (OUT/'summary.json').exists():
  summary=json.loads((OUT/'summary.json').read_text());summary['augmentations']=result;write('summary.json',summary)
 print('PRODUCTION_AUGMENTATION_RECHECK',json.dumps(result),flush=True)

def main():
 began=time.monotonic();actor=load_actor();model=actor._model;vision=model.model.vlm_with_expert.vlm.model.vision_model;original_hash=param_hash(model)
 image_checks=[];hf_all=[];first_hf=[];selected={};counts=[]
 for task in range(10):
  z=torch.load(ROOT/f'runs/soh_statefix_v1/source_cache/task{task}.pt',map_location='cpu',weights_only=False);counts.append(len(z['batches']))
  if task in (0,2):selected[task]=z['batches'][-1]
  for idx,b in enumerate(z['batches']):
   b=cuda_batch(b)
   with torch.no_grad():
    raw,rm=model.prepare_images(dict(b));prepared,pm=model.prepare_images(model._prepare_batch(dict(b)))
    equal=all(torch.equal(a,v) for a,v in zip(raw,prepared));mask_equal=all(torch.equal(a,v) for a,v in zip(rm,pm));image_checks.append(dict(task=task,frame=idx,images_exact=equal,masks_exact=mask_equal))
    _,caps=train._capture_vision(vision,prepared)
    hf=torch.stack([spatial_hf_ratio(x.float(),x.float().std(1,unbiased=False))[0] for x in caps['l3']]).cpu()
    hf_all.append(hf)
    if idx==0:first_hf.append(hf)
  print('SOURCE_TASK_DONE',task,len(z['batches']),flush=True)
 assert len(image_checks)==214
 hf_all=torch.stack(hf_all);first_hf=torch.stack(first_hf);write('image_contract.json',dict(frames=214,all_images_exact=all(x['images_exact'] for x in image_checks),all_masks_exact=all(x['masks_exact'] for x in image_checks),normalization_mapping={str(k):str(v) for k,v in model.config.normalization_mapping.items()},checks=image_checks))
 # Read already-used Object init0 calibration observations; no action or reward.
 import phase4_object_transfer as obj
 object_hf=[]
 for task in range(10):
  suite=obj.LiberoObjectSuite(0);spec=list(suite.iter_episodes())[task];suite.close()
  c=dict(task_id=task,init_index=0,base_task=spec.task)
  suite,_,obs=obj.setup(c)
  try:
   b=actor._build_observation(obs);images,_=model.prepare_images(model._prepare_batch(dict(b)))
   with torch.no_grad():_,caps=train._capture_vision(vision,images)
   object_hf.append(torch.stack([spatial_hf_ratio(x.float(),x.float().std(1,unbiased=False))[0] for x in caps['l3']]).cpu())
  finally:suite.close()
 object_hf=torch.stack(object_hf);hf_summary=[]
 for v in range(2):
  src=first_hf[:,v];target=object_hf[:,v];center=src.mean(0)
  between=float((target.mean(0)-center).norm());within=float((src-center).square().sum(-1).mean().sqrt())
  full_center=hf_all[:,v].mean(0);full_within=float((hf_all[:,v]-full_center).square().sum(-1).mean().sqrt());full_between=float((target.mean(0)-full_center).norm())
  hf_summary.append(dict(view=v,spatial_initial_mean=float(src.mean()),object_initial_mean=float(target.mean()),source_within_rms_l2=within,between_suite_mean_l2=between,between_over_source_within=between/max(within,1e-12),spatial_full_trajectory_mean=float(hf_all[:,v].mean()),full_source_within_rms_l2=full_within,object_mean_to_full_source_mean_l2=full_between,object_shift_over_full_source_within=full_between/max(full_within,1e-12)))
 write('hf3_probe.json',dict(comparison='10Spatial init0 first cached frames vs10already-used Object init0 fresh initial observations;not new held-out evaluation',views=hf_summary,limitations=['No phase mismatch in initial-vs-initial comparison, but tasks/objects/scene differ together.','Magnitude shift does not establish intervention harm or benefit of source centering.','hf3 is already scaled by per-frame channel std; uncentered does not mean unnormalized.']))
 if '--hf-only' in sys.argv:
  result=json.loads((OUT/'summary.json').read_text());result['hf3']=json.loads((OUT/'hf3_probe.json').read_text());write('summary.json',result)
  assert param_hash(model)==original_hash
  print('HF_FULL_SOURCE_RECHECK_COMPLETE',json.dumps(hf_summary),flush=True);return
 augmentation_check()
 rows=[]
 for epoch in (1,15,30):
  path=ROOT/f'runs/soh_statefix_v1/soh_statefix_epoch{epoch}.pt';soh=source.load_soh(path).requires_grad_(True);params=list(soh.parameters());before=soh_hash(soh)
  for task,b0 in selected.items():
   b=cuda_batch(b0);refs=reference_for(source.CALIB,task);gen=torch.Generator(device='cuda').manual_seed(2026120200+task)
   clean_images,_=model.prepare_images(b);_,clean=train._capture_vision(vision,clean_images);teacher=torch.cat([t.float() for t in clean['l12']],0)
   pert=dict(b)
   for key in ('observation.images.image','observation.images.image2'):pert[key]=train.generic_perturb(b[key],gen,6)
   pert_images,_=model.prepare_images(pert);_,raw=train._capture_vision(vision,pert_images)
   fps=[SOHModule.build_raw_fingerprint(raw['l3'][v],raw['l12'][v],(refs[3][0][v],refs[3][1][v]),(refs[12][0][v],refs[12][1][v])) for v in range(2)]
   _,fixed=train._capture_vision(vision,pert_images,soh=soh,fps=fps);pred=torch.cat([t.float() for t in fixed['l12']],0)
   lf=F.mse_loss(pred,teacher)/(teacher.var()+1e-6)+(1-F.cosine_similarity(pred.flatten(1),teacher.flatten(1),dim=1)).mean();gf=grads(lf,params)
   noise=torch.randn((1,50,32),generator=gen,device='cuda');t=float(torch.empty(1,device='cuda').uniform_(.1,.9,generator=gen))
   vc=train._flow_velocity(actor,b,noise=noise,flow_time=t);vf=train._flow_velocity(actor,pert,soh=soh,fps=fps,noise=noise,flow_time=t)
   la=F.mse_loss(vf[:,:10,:7].float(),vc[:,:10,:7].float().detach())/(vc[:,:10,:7].float().var()+1e-6);ga=grads(la,params)
   cfps=[SOHModule.build_raw_fingerprint(clean['l3'][v],clean['l12'][v],(refs[3][0][v],refs[3][1][v]),(refs[12][0][v],refs[12][1][v])) for v in range(2)]
   _,cf=train._capture_vision(vision,clean_images,soh=soh,fps=cfps)
   li=sum(F.mse_loss(a.float(),v.float()) for a,v in zip(cf['l12'],clean['l12']));gi=grads(li,params)*.5
   total=gf+ga+gi;denom=norm(gf)+norm(ga)+norm(gi)
   rows.append(dict(epoch=epoch,task=task,source_frame='last cached frame',teacher_variance=float(teacher.var()),l_feat=float(lf.detach()),l_act=float(la.detach()),l_id=float(li.detach()),feature_grad_norm=norm(gf),action_grad_norm=norm(ga),weighted_identity_grad_norm=norm(gi),identity_norm_share=norm(gi)/max(denom,1e-12),identity_cosine_total=cosine(gi,total),identity_cosine_other_losses=cosine(gi,gf+ga)))
   assert all(p.grad is None for p in params);print('GRAD_PROBE',json.dumps(rows[-1]),flush=True)
  assert soh_hash(soh)==before
  del soh,params;torch.cuda.empty_cache()
 write('gradient_probe.json',dict(rows=rows,scope='six fixed source probes at end-of-epoch1/15/30;identity-active-step gradients before clipping;not historical exact step gradients or population averages',weight=.5,identity_schedule='step%5==0;43/214updates per epoch',metric='norm share is relative magnitude, not a causal percentage; gradient vectors may oppose each other',optimizer_steps=0))
 # Logged loss values cannot recover gradients.
 log=[]
 for line in Path('/tmp/soh_v2_train.log').read_text().splitlines():
  try:r=json.loads(line)
  except Exception:continue
  if 'epoch' in r and r['epoch'] in (0,14,29):log.append(dict(epoch=r['epoch'],loss=r['loss'],l_feat=r['l_feat'],l_act=r['l_act'],l_id=r['l_id'],weighted_identity_loss_share=.5*r['l_id']/r['loss']))
 meta=json.loads((ROOT/'runs/soh_statefix_v1/soh_statefix.json').read_text());losses=meta['losses_last_epoch']
 source_outcomes=[]
 for task in (2,5):
  r=json.loads((ROOT/f'runs/phase3_smolvla/source/task{task}.json').read_text());source_outcomes.append({k:r[k] for k in ('task_id','success','steps')})
 assert param_hash(model)==original_hash
 write('summary.json',dict(images=json.loads((OUT/'image_contract.json').read_text()),hf3=json.loads((OUT/'hf3_probe.json').read_text()),gradients=json.loads((OUT/'gradient_probe.json').read_text()),augmentations=json.loads((OUT/'augmentation_contract.json').read_text()),old_logged_scalar_losses=log,statefix_last_epoch_loss=dict(min=min(losses),max=max(losses),ratio=max(losses)/min(losses)),source_frame_weight=dict(task2_and5_frames=64,total=214,fraction=64/214,reference_uniform_task_fraction=.2,historical_calibration_outcomes=source_outcomes,limitation='Cached training trajectories do not preserve terminal outcome labels;failed final rollout does not make all earlier clean features erroneous.'),all_backbone_weights_unchanged=True,seconds=time.monotonic()-began))
 print('AUDIT_COMPLETE',round(time.monotonic()-began,1),flush=True)
if __name__=='__main__':
 torch.set_num_threads(1)
 if '--augmentation-only' in sys.argv:augmentation_check()
 else:main()
