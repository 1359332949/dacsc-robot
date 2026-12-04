"""Independent source-only gate activity replay; avoids vacuous safety claims."""
import numpy as np
import torch
from probe_source_contraction import (OUT,lock,load_actor,read,write,sha,getfits,Capture,prediction,setup_case,
 model_hash,buffers_hash,BASE_HASH)


def main():
 lock();cal=read(OUT/'calibration.json');actor=load_actor();p=actor._model
 assert model_hash(p)==BASE_HASH;bh=buffers_hash(p);versions=[x._version for x in p.parameters()]
 noise=torch.randn((1,50,p.config.max_action_dim),generator=torch.Generator(device='cpu').manual_seed(0)).cuda();rows=[]
 for task in range(10):
  fits,radii=getfits(task,cal);suite,_,obs=setup_case(task,0)
  try:
   sim=suite._env.sim;env=suite._env.env;obj=env.objects_dict['akita_black_bowl_1']
   body=sim.model.body_name2id(obj.root_body);start,end=sim.model.get_joint_qpos_addr(obj.joints[0]);assert end-start==7
   state=sim.get_state().flatten().copy();sim.forward();assert np.array_equal(state,sim.get_state().flatten())
   pos=sim.data.body_xpos[body].copy()
   def contacts():
    found={}
    for c in sim.data.contact[:sim.data.ncon]:
     i,j=int(c.geom1),int(c.geom2);bi,bj=sim.model.geom_bodyid[[i,j]]
     if body not in (bi,bj):continue
     key=sim.model.geom_id2name(j if bi==body else i) or str(j if bi==body else i)
     found[key]=min(found.get(key,1.),float(c.dist))
    return found
   base_contacts=contacts()
   for axis,offset in [(-1,0.)]+[(a,d) for a in (0,1) for d in (-.01,.01)]:
    sim.set_state_from_flattened(state.copy())
    if axis>=0:sim.data.qpos[start+axis]+=offset
    sim.forward();ct=contacts();row=dict(task=task,axis=axis,offset=offset,contacts=ct)
    if set(ct)!=set(base_contacts) or any(ct[k]<base_contacts[k]-.001 for k in ct):
     rows.append(dict(**row,status='EXCLUDED'));continue
    expected=np.zeros(3) if axis<0 else np.eye(3)[axis]*offset
    assert np.allclose(sim.data.body_xpos[body]-pos,expected,atol=1e-9,rtol=0)
    moved=dict(obs,**env._get_observations(force_update=True));b=actor._build_observation(moved)
    with Capture(p,fits,radii) as h:a=prediction(actor,b,noise)
    rows.append(dict(**row,status='VALID',gate=h.rows,first_action=a[0].tolist()))
  finally:suite.close()
  print('GEOMETRY_ACTIVITY_TASK',task,flush=True)
 assert model_hash(p)==BASE_HASH and buffers_hash(p)==bh and versions==[x._version for x in p.parameters()]
 write(OUT/'geometry_activity.json',dict(status='PASS',manifest_sha256=sha(OUT/'manifest.json'),rows=rows,
  code_sha256=sha(__file__),parameters_buffers_versions_unchanged=True,scope='independent source-init0 replay of gate activity;no new selection'))

if __name__=='__main__':main()
