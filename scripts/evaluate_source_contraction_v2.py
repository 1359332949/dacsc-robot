"""Geometry-refresh technical revision; sealed original operator/calibration unchanged."""
from probe_source_contraction import *

def evaluate():
 m=lock();revision=read(OUT/'evaluation_revision.json');assert sha(__file__)==revision['evaluation_code_sha256'];assert read(OUT/'preflight.json')['status']=='PASS';cal=read(OUT/'calibration.json');assert cal['manifest_sha256']==sha(OUT/'manifest.json')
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
   # MuJoCo step leaves derived xpos at a different substep than qpos.
   # Refresh BOTH base and moved branches, without advancing simulator time.
   state_before_forward=sim.get_state().flatten().copy();position_before_forward=sim.data.body_xpos[body].copy()
   sim.forward();assert np.array_equal(state_before_forward,sim.get_state().flatten())
   fresh=dict(obs,**env._get_observations(force_update=True));assert np.array_equal(state_before_forward,sim.get_state().flatten())
   write(OUT/'geometry_refresh'/f'task{task}.json',dict(task=task,state_unchanged=True,
    position_cache_delta=(sim.data.body_xpos[body]-position_before_forward).tolist()))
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
  evaluation_revision_sha256=sha(OUT/'evaluation_revision.json'),preflight_sha256=sha(OUT/'preflight.json'),parameters_buffers_versions_rng_unchanged=True,no_backward=True,no_training=True,no_dev_blind=True))
 print('SOURCE_FINITE_COMPLETE',flush=True)


if __name__=='__main__':evaluate()
