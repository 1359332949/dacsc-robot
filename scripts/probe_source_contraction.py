"""Source-only forward finite diagnostic. Never imports a Dev manifest."""
import argparse,contextlib,time
from pathlib import Path
import numpy as np
import torch
from audit_smolvla_causal_source import (ROOT,SOURCE,RECEIPT,RECEIPT_HASH,BASE_HASH,read,write,sha,framehash,
 load_actor,batch_to_cuda,model_hash,buffers_hash,prediction as native_prediction,rng_hash,tensor_hash)
from phase3_smolvla_common import setup_case
from dacsc.smolvla_oracle_probe import KEYS
from dacsc.smolvla_causal_probe import ScopedMethods
from dacsc.source_contraction import fit,score,apply,localization
from dacsc.pullback_moments import merge_moments,covariance_from_moments

OUT=ROOT/'runs/source_contraction_v1';CENSUS=ROOT/'runs/native_pullback_v1';ORACLE=ROOT/'runs/smolvla_source_oracle_v1'
CODE=('scripts/probe_source_contraction.py','dacsc/source_contraction.py','docs/SOURCE_CONTRACTION_PROTOCOL.md',
 'dacsc/pullback_moments.py','scripts/audit_smolvla_causal_source.py','scripts/phase3_smolvla_common.py',
 'dacsc/smolvla_causal_probe.py','dacsc/smolvla_oracle_probe.py','tests/test_source_contraction.py')

def prediction(actor,batch,noise):
 before=rng_hash();nh=tensor_hash(noise)
 out=native_prediction(actor,batch,noise)
 assert rng_hash()==before and tensor_hash(noise)==nh
 return out

class Capture(ScopedMethods):
 def __init__(self,policy,fits=None,radii=None,control=False):
  super().__init__();self.policy=policy;self.fits=fits;self.radii=radii;self.control=control;self.features=[];self.rows=[]
 def __enter__(self):
  module=self.policy.model.vlm_with_expert.get_vlm_model().connector
  def hook(mod,args,x):
   assert x.shape==(1,64,960) and x.dtype==torch.bfloat16
   i=len(self.features);assert i<2
   self.features.append(x.detach().cpu().float().numpy()[0])
   if self.fits is None:return x
   y,r=apply(self.features[-1],self.fits[i],self.radii[i],self.control);self.rows.append(r)
   if r['passthrough']:return x
   return torch.as_tensor(y,device=x.device,dtype=x.dtype)[None]
  self.handles.append(module.register_forward_hook(hook));return self

def seal():
 OUT.mkdir(parents=True,exist_ok=True);r=read(OUT/'submitted_code_receipt.json')
 assert r['code_sha256']=={p:sha(ROOT/p) for p in CODE}
 assert sha(RECEIPT)==RECEIPT_HASH
 m=dict(schema='source_contraction_v1',source_commit=r['git_commit'],code_sha256=r['code_sha256'],
  source_receipt_sha256=RECEIPT_HASH,source=read(RECEIPT)['tasks'],census_manifest_sha256=sha(CENSUS/'manifest.json'),
  stats_sha256={str(t):sha(CENSUS/'stats'/f'task{t}.npz') for t in range(10)},
  oracle_manifest_sha256=sha(ORACLE/'manifest.json'),oracle_task_sha256={str(t):sha(ORACLE/'tasks'/f'task{t}.json') for t in range(10)},
  oracle_raw_sha256={str(t):sha(ORACLE/'raw'/f'task{t}.npz') for t in range(10)},
  protocol_sha256=sha(ROOT/'docs/SOURCE_CONTRACTION_PROTOCOL.md'),parameter_sha256=BASE_HASH)
 p=OUT/'manifest.json'
 if p.exists():assert read(p)==m
 else:write(p,m)
 print('SOURCE_CONTRACTION_SEALED',sha(p),flush=True)

def lock():
 m=read(OUT/'manifest.json')
 for p,h in m['code_sha256'].items():assert sha(ROOT/p)==h,p
 assert sha(RECEIPT)==m['source_receipt_sha256']
 for t in range(10):
  assert sha(CENSUS/'stats'/f'task{t}.npz')==m['stats_sha256'][str(t)]
  assert sha(ORACLE/'raw'/f'task{t}.npz')==m['oracle_raw_sha256'][str(t)]
  assert sha(ORACLE/'tasks'/f'task{t}.json')==m['oracle_task_sha256'][str(t)]
 return m

def capture():
 m=lock();actor=load_actor();p=actor._model;assert model_hash(p)==BASE_HASH
 bh=buffers_hash(p);versions=[x._version for x in p.parameters()];rng=rng_hash()
 gen=torch.Generator(device='cpu').manual_seed(0);noise=torch.randn((1,50,p.config.max_action_dim),generator=gen).cuda();nh=tensor_hash(noise)
 for item in m['source']:
  t=item['task'];path=SOURCE/f'task{t}.pt';assert sha(path)==item['cache_sha256']
  batches=torch.load(path,map_location='cpu',weights_only=False)['batches'];features=[];actions=[]
  for i,b in enumerate(batches):
   assert framehash(b)==item['frame_sha256'][i]
   with Capture(p) as h:a=prediction(actor,batch_to_cuda(b),noise)
   assert len(h.features)==2;features.append(np.stack(h.features));actions.append(a)
  dest=OUT/'capture';dest.mkdir(exist_ok=True)
  np.savez_compressed(dest/f'task{t}.npz',features=np.stack(features),actions=np.stack(actions))
  print('SOURCE_CAPTURE',t,len(features),flush=True)
 assert model_hash(p)==BASE_HASH and buffers_hash(p)==bh and versions==[x._version for x in p.parameters()]
 assert rng_hash()==rng and tensor_hash(noise)==nh
 write(OUT/'capture_receipt.json',dict(status='PASS',manifest_sha256=sha(OUT/'manifest.json'),
  files={str(t):sha(OUT/'capture'/f'task{t}.npz') for t in range(10)},parameters_buffers_versions_rng_unchanged=True))

def load_stats():
 return [{k:z[k].copy() for k in z.files} for z in [np.load(CENSUS/'stats'/f'task{t}.npz',allow_pickle=False) for t in range(10)]]

def calibrate():
 lock();r=read(OUT/'capture_receipt.json');assert r['status']=='PASS' and r['manifest_sha256']==sha(OUT/'manifest.json')
 features=[]
 for t in range(10):
  path=OUT/'capture'/f'task{t}.npz';assert sha(path)==r['files'][str(t)]
  with np.load(path) as z:features.append(z['features'].copy())
 stats=load_stats();radii=np.zeros((10,2));audit=[]
 # Each pair fit is shared only for computation: excludes both held tasks.
 for a in range(10):
  for b in range(a+1,10):
   tasks=[t for t in range(10) if t not in (a,b)]
   for v in range(2):
    p=f'post_v{v}';mom=merge_moments([{k:stats[t][p+'_'+k] for k in ('n','sx','sxx','srx','sr2')} for t in tasks])
    sigma,_=covariance_from_moments(mom);eig,u=np.linalg.eigh(sigma);assert eig.min()>0
    inner=dict(mu=mom['sx']/mom['n'],inv=(u/np.sqrt(eig))@u.T)
    for outer,held in ((a,b),(b,a)):
     scores=[score(x,inner) for x in features[held][:,v]];radii[outer,v]=max(radii[outer,v],max(scores))
     audit.append(dict(outer=outer,inner=held,view=v,fit_tasks=tasks,n=len(scores),maximum=max(scores)))
   print('NESTED_CALIBRATION',a,b,flush=True)
 fitsdir=OUT/'fits';fitsdir.mkdir(exist_ok=True);details=[]
 for held in range(10):
  for v in range(2):
   f=fit(stats,[t for t in range(10) if t!=held],v)
   # Exact identity, bounded whitened residual, and scalar unit invariance tests are separate tests too.
   assert np.isfinite(f['residual']).all()
   np.savez_compressed(fitsdir/f'task{held}_v{v}.npz',**f)
   details.append(dict(task=held,view=v,radius=float(radii[held,v]),component_traces=f['component_traces'],
    euclidean_residual_norm=f['euclidean_residual_norm'],
    euclidean_full_strength_map_norm=float(np.linalg.norm(np.eye(960)-.5*f['residual'],2))))
 write(OUT/'calibration.json',dict(status='PASS',manifest_sha256=sha(OUT/'manifest.json'),radii=radii.tolist(),inner_folds=audit,fits=details,
  fit_sha256={f'task{t}_v{v}':sha(fitsdir/f'task{t}_v{v}.npz') for t in range(10) for v in range(2)}))
 print('CALIBRATION_COMPLETE',flush=True)

def getfits(task,cal):
 fits=[]
 for v in range(2):
  path=OUT/'fits'/f'task{task}_v{v}.npz';assert sha(path)==cal['fit_sha256'][f'task{task}_v{v}']
  with np.load(path) as z:fits.append({k:z[k].copy() for k in z.files})
 return fits,cal['radii'][task]

def errors(a,b):return {k:float(np.linalg.norm(a[0,s]-b[0,s])) for k,s in [('xyz',slice(0,3)),('rotation',slice(3,6))]}

def arms(actor,b,noise,fits,radii):
 result={}
 for name,control in [('candidate',False),('control',True)]:
  with Capture(actor._model,fits,radii,control) as h:a=prediction(actor,b,noise)
  result[name]=dict(action=a.tolist(),gate=h.rows)
 return result

def evaluate():
 m=lock();cal=read(OUT/'calibration.json');assert cal['manifest_sha256']==sha(OUT/'manifest.json')
 actor=load_actor();p=actor._model;assert model_hash(p)==BASE_HASH
 bh=buffers_hash(p);versions=[x._version for x in p.parameters()];rng=rng_hash()
 gen=torch.Generator(device='cpu').manual_seed(0);noise=torch.randn((1,50,p.config.max_action_dim),generator=gen).cuda();nh=tensor_hash(noise)
 clean_rows=[];texture_rows=[];geometry=[]
 for item in m['source']:
  task=item['task'];fits,radii=getfits(task,cal)
  batches=torch.load(SOURCE/f'task{task}.pt',map_location='cpu',weights_only=False)['batches']
  with np.load(OUT/'capture'/f'task{task}.npz') as z:natives=z['actions'].copy()
  for i,b in enumerate(batches):
   assert framehash(b)==item['frame_sha256'][i]
   result=arms(actor,batch_to_cuda(b),noise,fits,radii)
   clean_rows.append(dict(task=task,frame=i,**{name:dict(error=errors(np.array(r['action']),natives[i]),
    native_bit_exact=np.array_equal(np.array(r['action'],dtype=np.float32),natives[i]),gate=r['gate']) for name,r in result.items()}))
  write(OUT/'clean_progress.json',dict(rows=clean_rows))
  suite,spec,obs=setup_case(task,0)
  try:
   from OpenGL.GL import glGetString,GL_VENDOR,GL_RENDERER
   assert glGetString(GL_VENDOR).decode()=='NVIDIA Corporation' and 'RTX 3090' in glGetString(GL_RENDERER).decode()
   fresh=dict(obs,**suite._env.env._get_observations(force_update=True))
   with np.load(ORACLE/'raw'/f'task{task}.npz') as z:raw={k:z[k].copy() for k in z.files}
   record=read(ORACLE/'tasks'/f'task{task}.json')
   # Use saved exact image pairs, but reconstruct current physical state/language.
   from audit_smolvla_source_oracle import physical
   assert physical(suite)==record['physics_sha256'],'source physical reconstruction mismatch'
   clean_obs=dict(fresh,**{k:raw[k] for k in KEYS});b=actor._build_observation(clean_obs)
   with Capture(p) as h:native_clean=prediction(actor,b,noise)
   assert np.array_equal(native_clean[:10],np.array(record['clean_first10'],dtype=np.float32)),'oracle clean replay mismatch'
   clean_features=h.features
   for style in ('table','scene'):
    shifted=dict(clean_obs,**{k:raw[style+'_'+k] for k in KEYS});b=actor._build_observation(shifted)
    with Capture(p) as h:native_shift=prediction(actor,b,noise)
    assert np.array_equal(native_shift[:10],np.array(record['results'][style]['arms']['Shift']['first10'],dtype=np.float32)),'oracle shift replay mismatch'
    result=arms(actor,b,noise,fits,radii)
    texture_rows.append(dict(task=task,style=style,oracle_action_replay_bit_exact=True,
     shift=errors(native_shift,native_clean),localization=[localization(x-y,f) for x,y,f in zip(h.features,clean_features,fits)],
     **{name:dict(error=errors(np.array(r['action']),native_clean),gate=r['gate']) for name,r in result.items()}))
   # Controlled free-joint source counterfactuals; no new initial states or sim steps.
   env=suite._env.env;sim=suite._env.sim;model=sim.model
   obj=env.objects_dict.get('akita_black_bowl_1')
   if obj is None:geometry.append(dict(task=task,status='EXCLUDED',reason='named bowl missing'));continue
   body=model.body_name2id(obj.root_body);start,end=model.get_joint_qpos_addr(obj.joints[0]);assert end-start==7
   original=sim.get_state().flatten().copy();qbase=sim.data.qpos.copy();pos=sim.data.body_xpos[body].copy()
   def contacts():
    found={}
    for c in sim.data.contact[:sim.data.ncon]:
     i,j=int(c.geom1),int(c.geom2);bi,bj=model.geom_bodyid[[i,j]]
     if body not in (bi,bj):continue
     key=model.geom_id2name(j if bi==body else i) or str(j if bi==body else i)
     found[key]=min(found.get(key,1.),float(c.dist))
    return found
   base_contacts=contacts();baseb=actor._build_observation(fresh)
   basen=prediction(actor,baseb,noise);basea=arms(actor,baseb,noise,fits,radii)
   for axis in (0,1):
    for offset in (-.01,.01):
     sim.set_state_from_flattened(original.copy());sim.data.qpos[start+axis]+=offset;sim.forward()
     q=sim.data.qpos.copy();q[start+axis]-=offset
     assert np.allclose(q,qbase,atol=1e-12,rtol=0)
     assert np.array_equal(sim.get_state().flatten()[1+model.nq:],original[1+model.nq:])
     expected=np.eye(3)[axis]*offset;assert np.allclose(sim.data.body_xpos[body]-pos,expected,atol=1e-9,rtol=0)
     ct=contacts();row=dict(task=task,axis=axis,offset=offset,contacts=ct)
     if set(ct)!=set(base_contacts) or any(ct[k]<base_contacts[k]-.001 for k in ct):
      geometry.append(dict(**row,status='EXCLUDED',reason='contact identity/penetration guard'));continue
     state=sim.get_state().flatten().copy();moved=dict(obs,**env._get_observations(force_update=True));assert np.array_equal(state,sim.get_state().flatten())
     moveb=actor._build_observation(moved)
     # Proprioception must remain fixed while only the external object moves.
     assert torch.equal(baseb['observation.state'],moveb['observation.state'])
     n=prediction(actor,moveb,noise);a=arms(actor,moveb,noise,fits,radii);responses={}
     for name in a:
      responses[name]={}
      for comp,sl in [('xyz',slice(0,3)),('rotation',slice(3,6))]:
       dn=n[0,sl]-basen[0,sl];da=np.array(a[name]['action'])[0,sl]-np.array(basea[name]['action'])[0,sl];norm=float(np.linalg.norm(dn));anorm=float(np.linalg.norm(da))
       responses[name][comp]=dict(native_norm=norm,cosine=float(dn@da/(norm*anorm)) if norm>1e-8 and anorm>1e-8 else None,amplitude=anorm/norm if norm>1e-8 else None)
     geometry.append(dict(**row,status='VALID',responses=responses))
   sim.set_state_from_flattened(original);sim.forward()
  finally:suite.close()
  write(OUT/'evaluation_progress.json',dict(clean=clean_rows,textures=texture_rows,geometry=geometry))
  print('FINITE_EVALUATION_TASK',task,flush=True)
 assert model_hash(p)==BASE_HASH and buffers_hash(p)==bh and versions==[x._version for x in p.parameters()]
 assert tensor_hash(noise)==nh
 write(OUT/'evaluation.json',dict(status='COMPLETE',manifest_sha256=sha(OUT/'manifest.json'),clean=clean_rows,textures=texture_rows,geometry=geometry,
  parameters_buffers_versions_rng_unchanged=True,no_backward=True,no_training=True,no_dev_blind=True))
 print('SOURCE_FINITE_COMPLETE',flush=True)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('seal','capture','calibrate','evaluate'));args=parser.parse_args()
 dict(seal=seal,capture=capture,calibrate=calibrate,evaluate=evaluate)[args.stage]()
