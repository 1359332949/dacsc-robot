"""Known source-init0 texture interventions and privileged mediator swaps."""
import argparse,contextlib,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from phase3_smolvla_common import load_actor,setup_case,array_hash,snapshot,rng_hash
from audit_smolvla_causal_source import (SOURCE,RECEIPT,RECEIPT_HASH,BASE_HASH,prediction,measure,model_hash,buffers_hash,tensor_hash,read,write,sha)
from dacsc.smolvla_causal_probe import VisualCache,AttentionProbe
from dacsc.smolvla_oracle_probe import (FeatureCapture,FeatureSwap,TextureChange,render_pair_base,rendered_observation,occupancy,KEYS)

ROOT=Path('/hy-tmp/patch-diag');OUT=ROOT/'runs/smolvla_source_oracle_v1'
PARENT=ROOT/'runs/smolvla_causal_source_v1/manifest.json'
ASSET=Path('/hy-tmp/LIBERO-plus/libero/libero/assets/scenes/ph')
TABLE=ASSET/'CliffDesert006_AO_HIRES.png';SCENE=ASSET/'Bricks02_COL_VAR2_6K.png'
CODE=('scripts/audit_smolvla_source_oracle.py','dacsc/smolvla_oracle_probe.py','scripts/audit_smolvla_causal_source.py',
 'dacsc/smolvla_causal_probe.py','scripts/phase3_smolvla_common.py','tests/test_smolvla_oracle_probe.py')

def physical(suite):
 s=suite._env.sim;d,m=s.data,s.model
 values={'sim':s.get_state().flatten()}
 for owner,names in ((m,('body_pos','body_quat','geom_pos','geom_quat','geom_size','geom_rgba','body_mass','body_inertia','dof_damping',
                         'cam_pos','cam_quat','cam_fovy','light_pos','light_dir','light_diffuse','light_ambient','light_specular')),
                      (d,('geom_xpos','geom_xmat','cam_xpos','cam_xmat','light_xpos','light_xdir'))):
  for n in names:values[n]=np.asarray(getattr(owner,n))
 return {k:array_hash(np.asarray(v)) for k,v in values.items()}

def random_mask(mask,seed):
 gen=torch.Generator(device='cpu').manual_seed(seed)
 ids=torch.randperm(mask.shape[1],generator=gen).cuda()
 return mask[:,ids]

def prepare():
 OUT.mkdir(parents=True,exist_ok=True);r=read(OUT/'submitted_code_receipt.json')
 assert r['code_sha256']=={p:sha(ROOT/p) for p in CODE}
 assert sha(RECEIPT)==RECEIPT_HASH
 m=dict(schema='source_oracle_v1',source_commit=r['git_commit'],code_sha256=r['code_sha256'],parent_manifest_sha256=sha(PARENT),
  source_receipt_sha256=RECEIPT_HASH,assets={str(p):sha(p) for p in (TABLE,SCENE)},tasks=list(range(10)),init_index=0,
  protocol=dict(scope='same ten source initial physical states;known render-only style interventions;not Dev50,Blind or unseen-style proof',
   styles={'table':'table surface/legs textures only','scene':'table plus floor/wall textures'},
   style_detail='official image RGB resized into existing native texture allocation;UV/material/light/camera unchanged;not full official scene XML recreation',
   masks='MuJoCo GEOM ids;foreground=all non-arena geometry,including robot/objects/fixtures;not target-specific;majority>=0.5',
   changed_pixel_map='descriptive only;not semantic foreground',
   arms=['Shift','post_full','L0_full','L3_full','post_bg_swap','L0_bg_swap','L3_bg_swap',
         'post_random_swap','L0_random_swap','L3_random_swap','post_fg_swap','post_bg_drop','post_random_drop','post_wrong_task_full'],
   random='same per-view selected-token count;private generator seed20261204+task*17+view;source-derived masks only',
   positive='all same-state full replacements must reproduce clean first10 actions bit exactly',
   oracle_interpretation='privileged mediation controls,not deployable adaptation;negative partial hybrid does not disprove all routers',
   noise='private CPU seed0;same cloned z0 for every arm;native BF16 H50/E1/Euler10;no post-reset environment step',
   sequence='capture all source clean features first;wrong-task donor=(task+1)%10;no outcome-dependent selection'))
 if (OUT/'technical_revision.json').exists():m['technical_revision']=read(OUT/'technical_revision.json')
 p=OUT/'manifest.json'
 if p.exists():assert read(p)==m
 else:write(p,m)
 print('SEALED_SOURCE_ORACLE',sha(p),flush=True)

def lock():
 m=read(OUT/'manifest.json');assert sha(PARENT)==m['parent_manifest_sha256'] and sha(RECEIPT)==RECEIPT_HASH
 for p,h in m['code_sha256'].items():assert sha(ROOT/p)==h
 for p,h in m['assets'].items():assert sha(p)==h
 return m

def run():
 m=lock();actor=load_actor();policy=actor._model;expert=policy.model.vlm_with_expert;conn=expert.get_vlm_model().connector
 assert model_hash(policy)==BASE_HASH;bh=buffers_hash(policy);versions=[p._version for p in policy.parameters()]
 gen=torch.Generator(device='cpu').manual_seed(0);noise=torch.randn((1,50,policy.config.max_action_dim),generator=gen).cuda();nh=tensor_hash(noise)
 clean_donors={};overall=time.monotonic()
 # Source-only saved batches supply negative-control donors, never target frames.
 for task in range(10):
  entry=read(RECEIPT)['tasks'][task];p=SOURCE/f'task{task}.pt';assert sha(p)==entry['cache_sha256']
  b=torch.load(p,map_location='cpu',weights_only=False)['batches'][0]
  b={k:v.cuda() if torch.is_tensor(v) else v for k,v in b.items()}
  with VisualCache(policy) as h:prediction(actor,b,noise)
  clean_donors[task]=h.outputs
 for task in range(10):
  complete=OUT/'tasks'/f'task{task}.json'
  if complete.exists():assert read(complete)['manifest_sha256']==sha(OUT/'manifest.json');continue
  suite,spec,obs=setup_case(task,0)
  try:
   from OpenGL.GL import glGetString,GL_VENDOR,GL_RENDERER
   renderer=dict(vendor=glGetString(GL_VENDOR).decode(),renderer=glGetString(GL_RENDERER).decode())
   assert renderer['vendor']=='NVIDIA Corporation' and 'RTX 3090' in renderer['renderer']
   phys=physical(suite)
   reset_observation=snapshot(suite,obs)
   fresh=suite._env.env._get_observations(force_update=True)
   refreshed=dict(obs,**fresh)
   assert physical(suite)==phys,'sensor refresh changed physical state'
   refresh_delta={key:dict(max_channel_error=int(np.abs(refreshed[key].astype(int)-obs[key].astype(int)).max()),
                  differing_pixels=int(np.count_nonzero(np.any(refreshed[key]!=obs[key],axis=-1)))) for key in KEYS}
   obs=refreshed
   clean_obs,masks,orientation=render_pair_base(suite,obs)
   clean_batch=actor._build_observation(clean_obs)
   before=rng_hash()
   with VisualCache(policy) as capture,FeatureCapture(policy) as feats:
    clean=prediction(actor,clean_batch,noise)
   clean_post=capture.outputs;clean_feats=feats.values
   fine_fg=[];coarse_fg=[]
   for mask in masks:
    f,c=occupancy(mask,conn);fine_fg.append(f);coarse_fg.append(c)
   fine_bg=[~x for x in fine_fg];coarse_bg=[~x for x in coarse_fg]
   fine_random=[random_mask(x,20261204+task*17+v) for v,x in enumerate(fine_bg)]
   coarse_random=[random_mask(x,20261204+task*17+v) for v,x in enumerate(coarse_bg)]
   results={};rawdir=OUT/'raw';rawdir.mkdir(exist_ok=True)
   payload={k:clean_obs[k] for k in KEYS};payload.update({f'fg_view{v}':mask for v,mask in enumerate(masks)})
   for kind in ('table','scene'):
    with TextureChange(suite,kind,TABLE,SCENE) as tex:
     assert physical(suite)==phys
     shifted=rendered_observation(suite,clean_obs,orientation);batch=actor._build_observation(shifted)
     differences=[]
     for v,key in enumerate(KEYS):
      changed=np.any(shifted[key]!=clean_obs[key],axis=-1)
      fg_raw=masks[v][::-1,::-1]
      differences.append(dict(changed_fraction=float(changed.mean()),foreground_changed_fraction=float(changed[fg_raw].mean()),background_changed_fraction=float(changed[~fg_raw].mean())))
      payload[kind+'_'+key]=shifted[key]
     assert any(d['background_changed_fraction']>0 for d in differences),'texture change invisible'
     with VisualCache(policy) as shift_capture:base=prediction(actor,batch,noise)
     post_shift=shift_capture.outputs
     arms={'Shift':dict(action=base[0].tolist(),first10=base[:10].tolist(),error=measure(base,clean))}
     for arm in m['protocol']['arms'][1:]:
      with contextlib.ExitStack() as stack:
       if arm.startswith('post_') and arm not in ('post_bg_drop','post_random_drop'):
        if arm=='post_full':features=clean_post
        elif arm=='post_wrong_task_full':features=clean_donors[(task+1)%10]
        else:
         masks_used=coarse_fg if arm=='post_fg_swap' else coarse_random if arm=='post_random_swap' else coarse_bg
         features=[torch.where(mask[...,None],a,b) for mask,a,b in zip(masks_used,clean_post,post_shift)]
        h=stack.enter_context(VisualCache(policy,features))
       elif arm in ('post_bg_drop','post_random_drop'):
        h=stack.enter_context(VisualCache(policy,post_shift))
        masks_used=coarse_bg if arm=='post_bg_drop' else coarse_random
        deleted=[64*v+i for v,mask in enumerate(masks_used) for i in mask[0].nonzero().flatten().tolist()]
        stack.enter_context(AttentionProbe(policy,deleted=deleted))
       else:
        layer=arm.split('_')[0]
        mask_used=[torch.ones_like(x) for x in fine_bg] if arm.endswith('_full') else fine_random if arm.endswith('_random_swap') else fine_bg
        h=stack.enter_context(FeatureSwap(policy,layer,clean_feats[layer],mask_used))
       a=prediction(actor,batch,noise)
       assert h.calls==2
       if isinstance(h,VisualCache):assert h.encoder_calls==0
      if arm in ('post_full','L0_full','L3_full'):assert np.array_equal(a,clean),(task,kind,arm,'whole-clean positive failed')
      assert rng_hash()==before and tensor_hash(noise)==nh and physical(suite)==phys
      arms[arm]=dict(action=a[0].tolist(),first10=a[:10].tolist(),error=measure(a,clean))
     results[kind]=dict(arms=arms,texture_upload=tex.audit,pixel_change=differences,physical_camera_light_exact=True,full_clean_positive_bit_exact=True)
    assert physical(suite)==phys
    # Restored texture must restore rendered clean input, allowing only render1LSB.
    restored=rendered_observation(suite,clean_obs,orientation)
    assert all(np.abs(restored[k].astype(int)-clean_obs[k].astype(int)).max()<=1 for k in KEYS)
   np.savez_compressed(rawdir/f'task{task}.npz',**payload)
   assert versions==[p._version for p in policy.parameters()]
   write(complete,dict(task=task,init_index=0,manifest_sha256=sha(OUT/'manifest.json'),renderer=renderer,physics_sha256=phys,
    clean_action=clean[0].tolist(),clean_first10=clean[:10].tolist(),orientation=orientation,
    reset_observation_snapshot=reset_observation,force_refreshed_snapshot=snapshot(suite,clean_obs),sensor_refresh_delta=refresh_delta,physical_unchanged_by_refresh=True,
    foreground_count_fine=[int(x.sum()) for x in fine_fg],foreground_count_coarse=[int(x.sum()) for x in coarse_fg],
    fg_fine=[x[0].cpu().tolist() for x in fine_fg],fg_coarse=[x[0].cpu().tolist() for x in coarse_fg],
    results=results,raw_sha256=sha(rawdir/f'task{task}.npz'),noise_sha256=nh,no_post_reset_environment_step=True))
   print('SOURCE_ORACLE_TASK_COMPLETE',task,flush=True)
  finally:suite.close()
 assert model_hash(policy)==BASE_HASH and buffers_hash(policy)==bh
 write(OUT/'run_receipt.json',dict(manifest_sha256=sha(OUT/'manifest.json'),tasks=10,pairs=20,model_parameter_sha256=BASE_HASH,
  buffers_sha256=bh,unchanged_parameters_buffers=True,unchanged_versions=versions==[p._version for p in policy.parameters()],
  no_post_reset_environment_step=True,no_training=True,no_dev_or_blind=True,seconds=time.monotonic()-overall))
 print('SOURCE_ORACLE_COMPLETE',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','run'));a=p.parse_args();(prepare if a.stage=='prepare' else run)()
