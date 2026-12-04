"""Fixed privileged-mask/no-held-donor source RGB screen; not deployable TTA."""
import argparse,gzip,time
from pathlib import Path
import numpy as np
import torch
import cv2
from audit_smolvla_causal_source import (ROOT,BASE_HASH,read,write,sha,load_actor,model_hash,buffers_hash,
 prediction as native_prediction,rng_hash,tensor_hash)
from phase3_smolvla_common import setup_case,array_hash
from dacsc.smolvla_causal_probe import ScopedMethods
from dacsc.pixel_canon_probe import ARMS,CANDIDATES,KEYS,raw_foreground,calibrate,transform,distances

OUT=ROOT/'runs/pixel_canon_stage1_v1';ORACLE=ROOT/'runs/smolvla_source_oracle_v1'
POSITIVE='pixel_bg_oracle_same_state';SHIFT_ARMS=(*ARMS,POSITIVE)
CODE=('scripts/probe_pixel_canon_stage1.py','dacsc/pixel_canon_probe.py','tests/test_pixel_canon_probe.py',
 'docs/PIXEL_CANON_STAGE1_PROTOCOL.md','scripts/audit_smolvla_causal_source.py','scripts/audit_smolvla_source_oracle.py',
 'scripts/phase3_smolvla_common.py','dacsc/smolvla_causal_probe.py','dacsc/smolvla_oracle_probe.py','dacsc/smolvla_v1_hook.py')


def raw_data():
 result={}
 for t in range(10):
  with np.load(ORACLE/'raw'/f'task{t}.npz',allow_pickle=False) as z:result[t]={k:z[k].copy() for k in z.files}
 return result


def seal():
 OUT.mkdir(parents=True,exist_ok=True);receipt=read(OUT/'submitted_code_receipt.json')
 assert receipt['code_sha256']=={p:sha(ROOT/p) for p in CODE}
 m=dict(schema='pixel_canon_stage1_v1',source_commit=receipt['git_commit'],code_sha256=receipt['code_sha256'],
  parent_manifest_sha256=sha(ORACLE/'manifest.json'),parameter_sha256=BASE_HASH,
  raw_sha256={str(t):sha(ORACLE/'raw'/f'task{t}.npz') for t in range(10)},
  task_sha256={str(t):sha(ORACLE/'tasks'/f'task{t}.json') for t in range(10)},
  source_tasks=list(range(10)),init_index=0,shift_arms=list(SHIFT_ARMS),candidates=list(CANDIDATES),clean_stress_arms=list(ARMS),
  runtime=dict(numpy=np.__version__,torch=torch.__version__,opencv=cv2.__version__),
  scope='source known-style privileged-mask diagnostic;no held Clean donor except explicit positive control;not upper bound')
 path=OUT/'manifest.json'
 if path.exists():assert read(path)==m
 else:write(path,m)
 print('PIXEL_CANON_SEALED',sha(path),flush=True)


def lock():
 m=read(OUT/'manifest.json');assert sha(ORACLE/'manifest.json')==m['parent_manifest_sha256']
 for p,h in m['code_sha256'].items():assert sha(ROOT/p)==h,p
 for t in range(10):
  assert sha(ORACLE/'raw'/f'task{t}.npz')==m['raw_sha256'][str(t)]
  assert sha(ORACLE/'tasks'/f'task{t}.json')==m['task_sha256'][str(t)]
 return m


def predict(actor,batch,noise):
 before=rng_hash();nh=tensor_hash(noise);counts=dict(encoder=0,prefill=0,flow=0)
 p=actor._model;expert=p.model.vlm_with_expert;scope=ScopedMethods();original=expert.forward
 def forward(*a,**kw):
  counts['prefill' if kw.get('fill_kv_cache') else 'flow']+=1
  return original(*a,**kw)
 scope.replace(expert,'forward',forward)
 def encoder(*a):counts['encoder']+=1
 scope.handles.append(expert.get_vlm_model().vision_model.encoder.register_forward_hook(encoder))
 try:out=native_prediction(actor,batch,noise)
 finally:scope.__exit__()
 assert counts==dict(encoder=2,prefill=1,flow=10)
 assert rng_hash()==before and tensor_hash(noise)==nh and np.isfinite(out).all() and out.shape==(50,7)
 return out


def image_receipt(before,after,fg):
 assert np.array_equal(before[fg],after[fg])
 return dict(foreground_bit_exact=True,changed_background_fraction=float(np.any(before!=after,axis=-1)[~fg].mean()),
  foreground_fraction=float(fg.mean()),output_sha256=array_hash(after))


def run():
 m=lock();raws=raw_data();actor=load_actor();p=actor._model;assert model_hash(p)==BASE_HASH
 bh=buffers_hash(p);versions=[x._version for x in p.parameters()]
 noise=torch.randn((1,50,p.config.max_action_dim),generator=torch.Generator(device='cpu').manual_seed(0)).cuda();nh=tensor_hash(noise)
 from audit_smolvla_source_oracle import physical
 start=time.monotonic()
 for task in range(10):
  complete=OUT/'tasks'/f'task{task}.json'
  if complete.exists():assert read(complete)['manifest_sha256']==sha(OUT/'manifest.json');continue
  raw=raws[task];fits=calibrate(raws,task);record=read(ORACLE/'tasks'/f'task{task}.json')
  assert all(f['training_tasks']==[t for t in range(10) if t!=task] for f in fits)
  fitdir=OUT/'fits';fitdir.mkdir(exist_ok=True)
  fitpath=fitdir/f'task{task}.npz'
  np.savez_compressed(fitpath,**{f'v{v}_{k}':f[k] for v,f in enumerate(fits) for k in ('color','template','unsupported')})
  suite,spec,obs=setup_case(task,0)
  try:
   from OpenGL.GL import glGetString,GL_VENDOR,GL_RENDERER
   renderer=dict(vendor=glGetString(GL_VENDOR).decode(),renderer=glGetString(GL_RENDERER).decode())
   assert renderer['vendor']=='NVIDIA Corporation' and 'RTX 3090' in renderer['renderer']
   phys=physical(suite);assert phys==record['physics_sha256']
   refreshed=dict(obs,**suite._env.env._get_observations(force_update=True));assert physical(suite)==phys
   clean_obs=dict(refreshed,**{k:raw[k] for k in KEYS});clean_batch=actor._build_observation(clean_obs)
   clean=predict(actor,clean_batch,noise)
   assert np.array_equal(clean[:10],np.asarray(record['clean_first10'],dtype=np.float32))
   actions={'clean':clean};safety={};styles={};masks=[raw_foreground(raw,v) for v in range(2)]
   def transformed(observation,arm):
    changed=dict(observation);receipts=[]
    for v,key in enumerate(KEYS):
     y=transform(observation[key],masks[v],fits[v],arm,oracle=raw[key] if arm==POSITIVE else None)
     changed[key]=y;receipts.append(image_receipt(observation[key],y,masks[v]))
    b=actor._build_observation(changed)
    assert torch.equal(b['observation.state'],clean_batch['observation.state'])
    assert b['task']==clean_batch['task']
    return b,receipts,changed
   for arm in ARMS:
    b,receipts,changed=transformed(clean_obs,arm);a=predict(actor,b,noise);actions['clean_'+arm]=a
    safety[arm]=dict(error=distances(a,clean),full_chunk_bit_exact=bool(np.array_equal(a,clean)),pixels=receipts)
   for style in ('table','scene'):
    shifted=dict(clean_obs,**{key:raw[style+'_'+key] for key in KEYS});batch=actor._build_observation(shifted)
    native=predict(actor,batch,noise);actions[style+'_shift']=native
    assert np.array_equal(native[:10],np.asarray(record['results'][style]['arms']['Shift']['first10'],dtype=np.float32))
    entry=dict(native_replay_bit_exact=True,shift_error=distances(native,clean),arms={},
     original_foreground_changed_fraction=[float(np.any(shifted[key]!=clean_obs[key],axis=-1)[masks[v]].mean()) for v,key in enumerate(KEYS)])
    for arm in SHIFT_ARMS:
     b,receipts,changed=transformed(shifted,arm);a=predict(actor,b,noise);actions[style+'_'+arm]=a
     exact_pixels=all(np.array_equal(changed[key],clean_obs[key]) for key in KEYS)
     if arm==POSITIVE and exact_pixels:assert np.array_equal(a,clean)
     entry['arms'][arm]=dict(error=distances(a,clean),pixels=receipts,input_equals_clean=exact_pixels,full_chunk_equals_clean=bool(np.array_equal(a,clean)))
    styles[style]=entry
   assert physical(suite)==phys and versions==[x._version for x in p.parameters()]
   rawdir=OUT/'actions';rawdir.mkdir(exist_ok=True);actionpath=rawdir/f'task{task}.npz'
   np.savez_compressed(actionpath,**actions)
   write(complete,dict(task=task,init_index=0,manifest_sha256=sha(OUT/'manifest.json'),renderer=renderer,
    source_fit_tasks=[t for t in range(10) if t!=task],fit_sha256=sha(fitpath),
    fits=[dict(view=v,color=f['color'].tolist(),background_pixels=f['background_pixels'],
      unsupported_template_fraction=float(f['unsupported'].mean()),unsupported_target_background_fraction=float(f['unsupported'][~masks[v]].mean())) for v,f in enumerate(fits)],
    clean_native_replay_bit_exact=True,clean_safety=safety,styles=styles,action_sha256=sha(actionpath),
    action_tensor_sha256={k:array_hash(a) for k,a in actions.items()},noise_sha256=nh,physics_unchanged=True,parameter_versions_unchanged=True,
    first10_actions={k:a[:10].tolist() for k,a in actions.items()}))
   print('PIXEL_CANON_TASK_COMPLETE',task,flush=True)
  finally:suite.close()
 assert model_hash(p)==BASE_HASH and buffers_hash(p)==bh and versions==[x._version for x in p.parameters()]
 assert tensor_hash(noise)==nh and all(x.grad is None for x in p.parameters())
 write(OUT/'run_receipt.json',dict(status='COMPLETE',manifest_sha256=sha(OUT/'manifest.json'),tasks=10,style_pairs=20,
  predictions=170,parameter_sha256=BASE_HASH,buffers_sha256=bh,parameters_buffers_versions_unchanged=True,
  calls_per_prediction=dict(encoder=2,prefill=1,flow=10),per_prediction_noise_rng_unchanged=True,
  no_training_backward_or_dev=True,no_new_model_or_dependency_download=True,seconds=time.monotonic()-start))
 print('PIXEL_CANON_STAGE1_COMPLETE',flush=True)


def report():
 m=lock();receipt=read(OUT/'run_receipt.json');assert receipt['status']=='COMPLETE' and receipt['manifest_sha256']==sha(OUT/'manifest.json')
 rows=[];actionchecks=[]
 for task in range(10):
  row=read(OUT/'tasks'/f'task{task}.json');assert row['manifest_sha256']==sha(OUT/'manifest.json')
  assert row['source_fit_tasks']==[t for t in range(10) if t!=task]
  fitpath=OUT/'fits'/f'task{task}.npz';assert sha(fitpath)==row['fit_sha256']
  assert sha(OUT/'actions'/f'task{task}.npz')==row['action_sha256']
  original=read(ORACLE/'tasks'/f'task{task}.json')
  with np.load(OUT/'actions'/f'task{task}.npz') as z:
   actions={k:z[k].copy() for k in z.files}
   assert len(actions)==17
   for key,a in actions.items():
    assert a.shape==(50,7) and np.isfinite(a).all() and array_hash(a)==row['action_tensor_sha256'][key]
    assert np.array_equal(a[:10],np.array(row['first10_actions'][key],dtype=np.float32))
   clean=actions['clean'];assert np.array_equal(clean[:10],np.array(original['clean_first10'],dtype=np.float32))
   for arm in ARMS:assert distances(actions['clean_'+arm],clean)==row['clean_safety'][arm]['error']
   for style in ('table','scene'):
    assert np.array_equal(actions[style+'_shift'][:10],np.array(original['results'][style]['arms']['Shift']['first10'],dtype=np.float32))
    assert distances(actions[style+'_shift'],clean)==row['styles'][style]['shift_error']
    for arm in SHIFT_ARMS:
     assert distances(actions[style+'_'+arm],clean)==row['styles'][style]['arms'][arm]['error']
     assert all(p['foreground_bit_exact'] for p in row['styles'][style]['arms'][arm]['pixels'])
  rows.append(row);actionchecks.append(dict(task=task,action_sha256=row['action_sha256'],full_actions=17))
 ids=np.random.default_rng(20261204).integers(0,10,(10000,10));groups={}
 for group in ('table','scene','both'):
  selected=[(r,style,d) for r in rows for style,d in r['styles'].items() if group=='both' or style==group]
  arms={}
  for arm in (*SHIFT_ARMS,'historical_L0_bg_swap'):
   metrics={}
   for comp in ('xyz','rotation','action7'):
    base=[];err=[];black=[];rescue=harm=tie=0
    for task in range(10):
     data=[(r,style,d) for r,style,d in selected if r['task']==task];base.append(sum(d['shift_error'][comp] for r,style,d in data))
     errors=[]
     for r,style,d in data:
      if arm=='historical_L0_bg_swap':
       old=read(ORACLE/'tasks'/f'task{task}.json');a=np.array(old['results'][style]['arms']['L0_bg_swap']['first10']);b=np.array(old['clean_first10']);value=distances(a,b)[comp]
      else:value=d['arms'][arm]['error'][comp]
      errors.append(value);delta=value-d['shift_error'][comp]
      if abs(delta)<=1e-12:tie+=1
      elif delta<0:rescue+=1
      else:harm+=1
     err.append(sum(errors));black.append(sum(d['arms']['pixel_bg_black']['error'][comp] for r,style,d in data))
    base=np.array(base);err=np.array(err);black=np.array(black);den=base[ids].sum(1);assert base.sum()>1e-12 and (den>1e-12).all()
    boot=100*(1-err[ids].sum(1)/den);adv=100*(black[ids].sum(1)-err[ids].sum(1))/den
    metrics[comp]=dict(recovery_pct=float(100*(1-err.sum()/base.sum())),ci95_pct=np.quantile(boot,[.025,.975]).tolist(),
     error_sum=float(err.sum()),baseline_error_sum=float(base.sum()),advantage_over_black_pp=float(100*(black.sum()-err.sum())/base.sum()),
     advantage_over_black_ci95_pp=np.quantile(adv,[.025,.975]).tolist(),closer_pairs=rescue,farther_pairs=harm,tied_pairs=tie)
   arms[arm]=metrics
  groups[group]=arms
 clean={arm:dict(full_chunk_native_exact=sum(r['clean_safety'][arm]['full_chunk_bit_exact'] for r in rows),
  max_first_xyz_drift=max(r['clean_safety'][arm]['error']['xyz'] for r in rows),
  max_first_rotation_drift=max(r['clean_safety'][arm]['error']['rotation'] for r in rows),
  mean_first_xyz_drift=float(np.mean([r['clean_safety'][arm]['error']['xyz'] for r in rows]))) for arm in ARMS}
 screen={arm:dict(literal_screen_pass=groups['both'][arm]['xyz']['recovery_pct']>=50 and groups['both'][arm]['rotation']['recovery_pct']>0 and groups['both'][arm]['xyz']['advantage_over_black_pp']>0,
  rotation_ci_positive=groups['both'][arm]['rotation']['ci95_pct'][0]>0,black_advantage_ci_positive=groups['both'][arm]['xyz']['advantage_over_black_ci95_pp'][0]>0) for arm in CANDIDATES}
 audit=dict(status='PASS',manifest_sha256=sha(OUT/'manifest.json'),tasks=10,pairs=20,full_action_predictions=170,
  source_loto_exclusion=True,foreground_exact_all_arms=True,clean_shift_first10_bit_exact=True,
  distance_dtype='float64 for every reference and arm',action_checks=actionchecks,run_receipt_sha256=sha(OUT/'run_receipt.json'))
 write(OUT/'independent_audit.json',audit)
 result=dict(audit_status='PASS',audit_sha256=sha(OUT/'independent_audit.json'),manifest_sha256=sha(OUT/'manifest.json'),
  groups=groups,clean_stress=clean,screen=screen,any_literal_screen_pass=any(v['literal_screen_pass'] for v in screen.values()),
  scope='privileged-mask source-only known-style screen;not nonprivileged TTA,upper bound,task success or route validation')
 write(OUT/'summary.json',result)
 with gzip.open(OUT/'compact_tasks.json.gz','wt') as f:__import__('json').dump(rows,f,separators=(',',':'),allow_nan=False)
 plots(rows,result);print(__import__('json').dumps(result,indent=2),flush=True)


def plots(rows,result):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained');names=list(SHIFT_ARMS)+['historical_L0_bg_swap']
 labels=['flat','shadow .3','template','black','Clean bg oracle','L0 bg oracle']
 for i,comp in enumerate(('xyz','rotation')):
  means=[result['groups']['both'][a][comp]['recovery_pct'] for a in names]
  lo=[max(0,means[j]-result['groups']['both'][a][comp]['ci95_pct'][0]) for j,a in enumerate(names)]
  hi=[max(0,result['groups']['both'][a][comp]['ci95_pct'][1]-means[j]) for j,a in enumerate(names)]
  axes[i].bar(np.arange(len(names)),means,color=['#2769a5']*3+['#9e3030','#8f8f8f','#c1c1c1']);axes[i].errorbar(np.arange(len(names)),means,yerr=[lo,hi],fmt='none',color='black',capsize=3)
  axes[i].axhline(0,color='gray',linestyle=':');axes[i].set_xticks(np.arange(len(names)),labels,rotation=25,ha='right');axes[i].set_ylabel('Pooled first-action error recovery (%)');axes[i].set_title(comp+' | pointwise task-cluster95% CI')
 fig.suptitle('Source RGB screen | all arms use privileged foreground masks; action distance is not success');fig.savefig(OUT/'recovery.png',dpi=150);plt.close(fig)
 raws=raw_data();fig,axes=plt.subplots(4,7,figsize=(16,9),layout='constrained')
 for row,(task,view) in enumerate(((0,0),(0,1),(4,0),(4,1))):
  raw=raws[task];key=KEYS[view];f=calibrate(raws,task)[view];mask=raw_foreground(raw,view);image=raw['scene_'+key]
  images=[raw[key],image,*[transform(image,mask,f,a,oracle=raw[key] if a==POSITIVE else None) for a in SHIFT_ARMS]]
  for col,x in enumerate(images):
   axes[row,col].imshow(x[::-1,::-1]);axes[row,col].set_xticks([]);axes[row,col].set_yticks([])
  axes[row,0].set_ylabel(f'task{task} view{view}')
 for ax,title in zip(axes[0],('Clean','Scene','Flat','Shadow .3','Template','Black','Clean bg oracle')):ax.set_title(title)
 fig.suptitle('Actor180-degree orientation | true source masks; no held Clean donor in first three candidates');fig.savefig(OUT/'pixel_examples.png',dpi=140);plt.close(fig)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('seal','run','report'));args=parser.parse_args()
 dict(seal=seal,run=run,report=report)[args.stage]()
