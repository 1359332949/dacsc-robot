"""Locked source-only always-on native action evaluation; no closed-loop/Dev."""
import argparse,gzip,json,time
from pathlib import Path
import numpy as np
import torch
from soh_pair_ablation_v1 import (OUT,ROOT,CALIB,ARMS,BASE_HASH,lock,matched,read,write,sha,load_actor,
 load_frames,new_soh,reference_for,native_action,model_hash,buffers_hash,framehash,tensor_hash)
from dacsc.soh_pair_protocol import sample_spec,apply_perturb
from phase3_smolvla_common import setup_case
from dacsc.smolvla_oracle_probe import TextureChange,rendered_observation,render_pair_base,KEYS
from audit_smolvla_source_oracle import TABLE,SCENE,physical
from audit_smolvla_causal_source import rng_hash

DEST=OUT/'evaluation';ORACLE=ROOT/'runs/smolvla_source_oracle_v1';GEO=ROOT/'runs/source_contraction_v1/evaluation.json'
MODELS=('frozen','control','treatment')


def errors(a,b):
 a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64);diff=a-b
 return dict(xyz=float(np.linalg.norm(diff[0,:3])),rotation=float(np.linalg.norm(diff[0,3:6])),
  full50_xyz_mean=float(np.linalg.norm(diff[:,:3],axis=1).mean()),full50_rotation_mean=float(np.linalg.norm(diff[:,3:6],axis=1).mean()),
  full50_frobenius=float(np.linalg.norm(diff)),full50_bit_exact=bool(np.array_equal(a,b)))


def prepare():
 m=lock();matched();DEST.mkdir(exist_ok=True)
 geometry=read(GEO)['geometry'];valid=[r for r in geometry if r['status']=='VALID'];assert len(valid)==32 and len({r['task'] for r in valid})==9
 manifest=dict(schema='soh_pair_source_evaluation_v1',training_manifest_sha256=sha(OUT/'manifest.json'),
  training_audit_sha256=sha(OUT/'training_pair_audit.json'),checkpoint_sha256={arm:sha(OUT/arm/'soh.pt') for arm in ARMS},
  geometry_parent_sha256=sha(GEO),geometry=valid,source_styles={str(p):sha(p) for p in (TABLE,SCENE)},
  code_sha256=sha(__file__),source_oracle_manifest_sha256=sha(ORACLE/'manifest.json'),
  generic_seeds={str(t):{str(mode):90000000+100*t+mode for mode in range(5)} for t in range(10)},
  source_only=True,always_on=True,no_new_blind_or_closed_loop=True)
 path=DEST/'manifest.json'
 if path.exists():assert read(path)==manifest
 else:write(path,manifest)
 return manifest


def evaluate():
 m=prepare();actor=load_actor();p=actor._model;assert model_hash(p)==BASE_HASH;bh=buffers_hash(p);versions=[x._version for x in p.parameters()]
 frames=load_frames();refs={t:reference_for(CALIB,t) for t in range(10)};models={}
 for arm in ARMS:
  obj=torch.load(OUT/arm/'soh.pt',map_location='cpu',weights_only=False);mod=new_soh();mod.load_state_dict(obj['state_dict']);models[arm]=mod.eval().requires_grad_(False)
 model_guards={arm:(model_hash(mod),buffers_hash(mod),[x._version for x in mod.parameters()]) for arm,mod in models.items()}
 noise=torch.randn((1,50,32),generator=torch.Generator().manual_seed(0)).cuda();nh=tensor_hash(noise);start=time.monotonic();rows=[];index={}
 def sample(identifier,category,task,batch,extra=None):
  path=DEST/'samples'/f'{identifier}.json';input_hash=framehash(batch)
  if path.exists():
   row=read(path);assert row['input_sha256']==input_hash and row['manifest_sha256']==sha(DEST/'manifest.json')
   assert sha(DEST/'actions'/f'{identifier}.npz')==row['action_file_sha256']
   with np.load(DEST/'actions'/f'{identifier}.npz') as z:actions={k:z[k].copy() for k in z.files}
  else:
   before=rng_hash();actions={};details={};order=MODELS[len(rows)%3:]+MODELS[:len(rows)%3]
   for name in order:
    a,d=native_action(actor,batch,noise,None if name=='frozen' else models[name],refs[task]);actions[name]=a;details[name]=d
    assert rng_hash()==before and tensor_hash(noise)==nh
   assert framehash(batch)==input_hash and versions==[x._version for x in p.parameters()]
   dest=DEST/'actions';dest.mkdir(exist_ok=True);np.savez_compressed(dest/f'{identifier}.npz',**actions)
   idir=DEST/'inputs';idir.mkdir(exist_ok=True);input_path=idir/f'{identifier}.pt'
   torch.save({k:v.detach().cpu() if torch.is_tensor(v) else v for k,v in batch.items()},input_path)
   row=dict(id=identifier,category=category,task=task,input_sha256=input_hash,input_file_sha256=sha(input_path),
    manifest_sha256=sha(DEST/'manifest.json'),action_file_sha256=sha(dest/f'{identifier}.npz'),noise_sha256=nh,
    first_actions={k:a[0].tolist() for k,a in actions.items()},details=details,extra=extra or {},
    first10_actions={k:a[:10].tolist() for k,a in actions.items()})
   write(path,row)
  rows.append(row);index[identifier]=actions
  return actions
 for t,batches in enumerate(frames):
  native_rows=read(ROOT/'runs/native_pullback_v1/tasks'/f'task{t}.json')['rows']
  for i,b in enumerate(batches):
   a=sample(f'clean_t{t}_i{i}','clean',t,b,dict(frame=i))
   assert np.array_equal(a['frozen'][0],np.array(native_rows[i]['executed_first_action'],dtype=np.float32))
  for mode in range(5):
   gen=torch.Generator().manual_seed(m['generic_seeds'][str(t)][str(mode)]);specs=[sample_spec(gen,mode) for _ in range(2)];b=dict(batches[0])
   for v,key in enumerate(('observation.images.image','observation.images.image2')):b[key]=apply_perturb(b[key],specs[v])
   sd=DEST/'generic_specs';sd.mkdir(exist_ok=True);torch.save(specs,sd/f'task{t}_mode{mode}.pt')
   sample(f'generic_t{t}_m{mode}','generic',t,b,dict(mode=mode,seed=m['generic_seeds'][str(t)][str(mode)],spec_sha256=[s.digest() for s in specs]))
  print('PAIR_NATIVE_CLEAN_GENERIC_TASK',t,flush=True)
 for t in range(10):
  suite,_,obs=setup_case(t,0)
  try:
   from OpenGL.GL import glGetString,GL_VENDOR,GL_RENDERER
   assert glGetString(GL_VENDOR).decode()=='NVIDIA Corporation' and 'RTX 3090' in glGetString(GL_RENDERER).decode()
   record=read(ORACLE/'tasks'/f'task{t}.json');assert physical(suite)==record['physics_sha256']
   obs=dict(obs,**suite._env.env._get_observations(force_update=True))
   with np.load(ORACLE/'raw'/f'task{t}.npz') as z:raw={k:z[k].copy() for k in z.files}
   clean_obs=dict(obs,**{k:raw[k] for k in KEYS});baseline=sample(f'style_t{t}_clean','style_reference',t,actor._build_observation(clean_obs))
   assert np.array_equal(baseline['frozen'][:10],np.array(record['clean_first10'],dtype=np.float32))
   for style in ('table','scene'):
    shifted=dict(clean_obs,**{k:raw[style+'_'+k] for k in KEYS})
    a=sample(f'style_t{t}_{style}','style',t,actor._build_observation(shifted),dict(style=style))
    assert np.array_equal(a['frozen'][:10],np.array(record['results'][style]['arms']['Shift']['first10'],dtype=np.float32))
   valid=[r for r in m['geometry'] if r['task']==t]
   if not valid:continue
   sim=suite._env.sim;env=suite._env.env;model=sim.model;obj=env.objects_dict['akita_black_bowl_1'];body=model.body_name2id(obj.root_body)
   j0,j1=model.get_joint_qpos_addr(obj.joints[0]);assert j1-j0==7
   state=sim.get_state().flatten().copy();sim.forward();assert np.array_equal(state,sim.get_state().flatten())
   qbase=sim.data.qpos.copy();pos=sim.data.body_xpos[body].copy();fresh=dict(obs,**env._get_observations(force_update=True))
   original,_,orientation=render_pair_base(suite,fresh);basebatch=actor._build_observation(original)
   def contacts():
    ct={}
    for c in sim.data.contact[:sim.data.ncon]:
     i,j=int(c.geom1),int(c.geom2);bi,bj=model.geom_bodyid[[i,j]]
     if body not in (bi,bj):continue
     key=model.geom_id2name(j if bi==body else i) or str(j if bi==body else i)
     ct[key]=min(ct.get(key,1.),float(c.dist))
    return ct
   def each_style(label,current):
    current_phys=physical(suite)
    sample(f'geo_t{t}_{label}_clean','geometry',t,actor._build_observation(current),dict(pose=label,style='clean'))
    for style in ('table','scene'):
     with TextureChange(suite,style,TABLE,SCENE):
      assert physical(suite)==current_phys
      shifted=rendered_observation(suite,current,orientation)
      sample(f'geo_t{t}_{label}_{style}','geometry',t,actor._build_observation(shifted),dict(pose=label,style=style))
     assert physical(suite)==current_phys
   each_style('base',original)
   for g in valid:
    axis,offset=g['axis'],g['offset'];sim.set_state_from_flattened(state.copy());sim.data.qpos[j0+axis]+=offset;sim.forward()
    q=sim.data.qpos.copy();q[j0+axis]-=offset;assert np.allclose(q,qbase,atol=1e-12,rtol=0)
    assert np.array_equal(sim.get_state().flatten()[1+model.nq:],state[1+model.nq:])
    assert np.allclose(sim.data.body_xpos[body]-pos,np.eye(3)[axis]*offset,atol=1e-9,rtol=0)
    ct=contacts();assert set(ct)==set(g['contacts']) and all(abs(ct[k]-g['contacts'][k])<1e-12 for k in ct)
    current=dict(obs,**env._get_observations(force_update=True));assert torch.equal(actor._build_observation(current)['observation.state'],basebatch['observation.state'])
    label=f'a{axis}_{"neg" if offset<0 else "pos"}';each_style(label,current)
   sim.set_state_from_flattened(state);sim.forward()
  finally:suite.close()
  print('PAIR_NATIVE_STYLE_GEOMETRY_TASK',t,flush=True)
 assert len(rows)==417,(len(rows),'expected214+50+30+123')
 assert model_hash(p)==BASE_HASH and buffers_hash(p)==bh and versions==[x._version for x in p.parameters()]
 for arm,mod in models.items():assert model_guards[arm]==(model_hash(mod),buffers_hash(mod),[x._version for x in mod.parameters()])
 write(DEST/'run_receipt.json',dict(status='COMPLETE',manifest_sha256=sha(DEST/'manifest.json'),samples=len(rows),full_predictions=3*len(rows),
  backbone_parameters_buffers_versions_unchanged=True,always_on=True,seconds=time.monotonic()-start))
 print('PAIR_NATIVE_EVALUATION_COMPLETE',flush=True)


def stats(values):
 a=np.array(values,dtype=float);return dict(n=len(a),mean=float(a.mean()),p95=float(np.quantile(a,.95)),max=float(a.max()))


def response(a,base,reference,reference_base):
 delta=np.asarray(a,dtype=np.float64)[0,:3]-np.asarray(base,dtype=np.float64)[0,:3]
 target=np.asarray(reference,dtype=np.float64)[0,:3]-np.asarray(reference_base,dtype=np.float64)[0,:3]
 n=float(np.linalg.norm(target));v=float(np.linalg.norm(delta))
 if n<=1e-8:return dict(teacher_nonzero=False,adapted_nonzero=v>1e-8,cosine=None,amplitude=None,log_error=None)
 if v<=1e-8:return dict(teacher_nonzero=True,adapted_nonzero=False,cosine=-1.,amplitude=0.,log_error=None)
 ratio=v/n;return dict(teacher_nonzero=True,adapted_nonzero=True,cosine=float(np.clip(delta@target/(n*v),-1,1)),amplitude=ratio,log_error=float(abs(np.log(ratio))))


def response_stats(rows,arm):
 r=[x[arm] for x in rows];defined=all(x['teacher_nonzero'] for x in r)
 if not defined:return dict(n=len(r),teacher_undefined=sum(not x['teacher_nonzero'] for x in r),valid=False)
 logs=[x['log_error'] if x['log_error'] is not None else np.inf for x in r];median=float(np.median(logs))
 return dict(n=len(r),teacher_undefined=0,valid=True,adapted_zero=sum(not x['adapted_nonzero'] for x in r),
  median_cosine=float(np.median([x['cosine'] for x in r])),minimum_cosine=min(x['cosine'] for x in r),
  median_amplitude=float(np.median([x['amplitude'] for x in r])),minimum_amplitude=min(x['amplitude'] for x in r),
  median_log_error=median if np.isfinite(median) else None,median_log_error_finite=bool(np.isfinite(median)))


def report():
 m=prepare();receipt=read(DEST/'run_receipt.json');assert receipt['status']=='COMPLETE' and receipt['samples']==417
 rows=[read(p) for p in sorted((DEST/'samples').glob('*.json'))];assert len(rows)==417;lookup={r['id']:r for r in rows};actions={}
 for r in rows:
  assert r['manifest_sha256']==sha(DEST/'manifest.json');path=DEST/'actions'/f"{r['id']}.npz";assert sha(path)==r['action_file_sha256']
  inputpath=DEST/'inputs'/f"{r['id']}.pt";assert sha(inputpath)==r['input_file_sha256']
  assert framehash(torch.load(inputpath,map_location='cpu',weights_only=False))==r['input_sha256']
  with np.load(path) as z:actions[r['id']]={k:z[k].copy() for k in z.files}
  for arm in MODELS:
   assert np.array_equal(actions[r['id']][arm][:10],np.array(r['first10_actions'][arm],dtype=np.float32))
   if arm!='frozen':assert r['details'][arm]['accepted'] and r['details'][arm]['encoder_calls']==4
 clean={}
 for arm in ARMS:
  e=[errors(actions[r['id']][arm],actions[r['id']]['frozen']) for r in rows if r['category']=='clean']
  clean[arm]={k:stats([x[k] for x in e]) for k in ('xyz','rotation','full50_xyz_mean','full50_rotation_mean','full50_frobenius')}
  clean[arm]['full50_bit_exact']=sum(x['full50_bit_exact'] for x in e)
 ids=np.random.default_rng(20261204).integers(0,10,(10000,10));recovery={}
 for group in ('generic','style'):
  selected=[r for r in rows if r['category']==group];subgroups={'all':selected}
  if group=='generic':subgroups.update({str(mode):[r for r in selected if r['extra']['mode']==mode] for mode in range(5)})
  else:subgroups.update({style:[r for r in selected if r['extra']['style']==style] for style in ('table','scene')})
  recovery[group]={}
  for label,selected in subgroups.items():
   data={}
   for comp in ('xyz','rotation'):
    sums=np.zeros((10,3))
    for r in selected:
     t=r['task'];reference=actions[f'clean_t{t}_i0']['frozen'] if group=='generic' else actions[f'style_t{t}_clean']['frozen']
     for i,arm in enumerate(MODELS):sums[t,i]+=errors(actions[r['id']][arm],reference)[comp]
    baseline=sums[:,0].sum();assert baseline>1e-12
    boot=sums[ids].sum(1);den=boot[:,0];assert (den>1e-12).all()
    data[comp]={arm:dict(error_sum=float(sums[:,i].sum()),recovery_pct=float(100*(1-sums[:,i].sum()/baseline)),
      recovery_ci95_pct=np.quantile(100*(1-boot[:,i]/den),[.025,.975]).tolist()) for i,arm in enumerate(MODELS)}
    data[comp]['treatment_minus_control']=dict(advantage_pp=float(100*(sums[:,1].sum()-sums[:,2].sum())/baseline),
     ci95_pp=np.quantile(100*(boot[:,1]-boot[:,2])/den,[.025,.975]).tolist())
   recovery[group][label]=data
 geometry=[]
 for g in m['geometry']:
  t,axis,offset=g['task'],g['axis'],g['offset'];label=f'a{axis}_{"neg" if offset<0 else "pos"}'
  ref=actions[f'geo_t{t}_{label}_clean']['frozen'];refbase=actions[f'geo_t{t}_base_clean']['frozen']
  for style in ('clean','table','scene'):
   row=dict(task=t,axis=axis,offset=offset,style=style)
   for arm in MODELS:row[arm]=response(actions[f'geo_t{t}_{label}_{style}'][arm],actions[f'geo_t{t}_base_{style}'][arm],ref,refbase)
   geometry.append(row)
 geostats={label:{arm:response_stats([r for r in geometry if r['style'] in styles],arm) for arm in MODELS} for label,styles in
  [('clean',('clean',)),('shift',('table','scene')),('table',('table',)),('scene',('scene',))]}
 def fidelity(x):return x['median_log_error'] if x.get('median_log_error_finite') else np.inf
 def notworse(a,b):return a.get('valid') and b.get('valid') and a['median_cosine']+1e-12>=b['median_cosine'] and fidelity(a)<=fidelity(b)+1e-12
 tc,cc=geostats['clean']['treatment'],geostats['clean']['control'];ts=geostats['shift']['treatment']
 gates=dict(clean=clean['treatment']['xyz']['mean']<=.015 and clean['treatment']['xyz']['mean']<=1.1*clean['control']['xyz']['mean'],
  geometry_clean=bool(tc.get('valid') and tc['adapted_zero']==0 and tc['median_cosine']>=.99 and tc['minimum_cosine']>=.90 and .9<=tc['median_amplitude']<=1.1 and notworse(tc,cc)),
  geometry_shift=bool(ts.get('valid') and .75<=ts['median_amplitude']<=1.25 and notworse(ts,geostats['shift']['control']) and notworse(ts,geostats['shift']['frozen'])),
  generic=all(recovery['generic']['all'][comp]['treatment']['recovery_pct']>0 and recovery['generic']['all'][comp]['treatment']['error_sum']<=recovery['generic']['all'][comp]['control']['error_sum']+1e-12 for comp in ('xyz','rotation')),
  known_style=recovery['style']['all']['xyz']['treatment_minus_control']['ci95_pp'][0]>0 and recovery['style']['all']['rotation']['treatment']['error_sum']<=recovery['style']['all']['rotation']['control']['error_sum']+1e-12)
 audit=dict(status='PASS',evaluation_manifest_sha256=sha(DEST/'manifest.json'),samples=417,predictions=1251,
  input_hashes_checked=True,full_action_files_checked=True,always_on_accepted=True,geometry_pairs=96,geometry_tasks=9,
  training_audit_sha256=sha(OUT/'training_pair_audit.json'),run_receipt_sha256=sha(DEST/'run_receipt.json'))
 write(DEST/'independent_audit.json',audit)
 result=dict(audit_status='PASS',audit_sha256=sha(DEST/'independent_audit.json'),clean=clean,recovery=recovery,
  geometry=geostats,gates=gates,admitted=all(gates.values()),next_stage_requires_new_protocol=True,scope='source-only offline surrogate-training ablation;not closed-loop success or independent heldout proof')
 write(DEST/'summary.json',result);write(DEST/'geometry_responses.json',dict(rows=geometry))
 with gzip.open(DEST/'compact_samples.json.gz','wt') as f:json.dump(rows,f,separators=(',',':'),allow_nan=False)
 print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('prepare','evaluate','report'));args=parser.parse_args()
 dict(prepare=prepare,evaluate=evaluate,report=report)[args.stage]()
