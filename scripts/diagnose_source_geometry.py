"""Source task0 coordinate-cache failure diagnosis, no policy inference."""
import numpy as np
from phase3_smolvla_common import setup_case
from audit_smolvla_causal_source import ROOT,write

suite,_,obs=setup_case(0,0)
try:
 sim=suite._env.sim;env=suite._env.env;obj=env.objects_dict['akita_black_bowl_1']
 body=sim.model.body_name2id(obj.root_body);start,end=sim.model.get_joint_qpos_addr(obj.joints[0])
 state=sim.get_state().flatten().copy();q=sim.data.qpos.copy();old=sim.data.body_xpos[body].copy()
 sim.forward();base=sim.data.body_xpos[body].copy()
 assert np.array_equal(q,sim.data.qpos) and np.array_equal(state,sim.get_state().flatten())
 sim.data.qpos[start]-=.01;sim.forward();moved=sim.data.body_xpos[body].copy()
 expected=np.array([-.01,0,0]);error=moved-base-expected
 assert np.allclose(error,0,atol=1e-9,rtol=0)
 write(ROOT/'runs/source_contraction_v1/geometry_cache_diagnosis.json',dict(task=0,init_index=0,
  pre_forward_body_position=old.tolist(),refreshed_body_position=base.tolist(),baseline_cache_delta=(base-old).tolist(),
  actual_refreshed_displacement=(moved-base).tolist(),expected=expected.tolist(),error=error.tolist(),
  forward_preserves_full_sim_state=True,status='CONFIRMED_STALE_DERIVED_POSITION'))
 print('GEOMETRY_CACHE_DIAGNOSIS_PASS',base-old,error,flush=True)
finally:suite.close()
