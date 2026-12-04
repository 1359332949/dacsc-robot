"""Additional adversarial algebra tests; no candidate selection."""
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from dacsc.pullback_moments import raw_moments
from dacsc.source_contraction import fit

class PropertiesTest(unittest.TestCase):
 def stats(self,scale=1.):
  rng=np.random.default_rng(7);items=[]
  for t in range(3):
   z=raw_moments(rng.normal(size=(24,4)));s={'post_v0_'+k:v for k,v in z.items()};s['frames']=3
   for comp in ('xyz','rotation'):
    a=rng.normal(size=(4,4));s['post_v0_'+comp+'_coh']=a.T@a*(scale if comp=='xyz' else 1.)
   items.append(s)
  return items
 def test_component_unit_invariance(self):
  a=fit(self.stats(),[0,1],0);b=fit(self.stats(10000.),[0,1],0)
  np.testing.assert_allclose(a['residual'],b['residual'],atol=1e-12)
  self.assertAlmostEqual(a['eig'].sum(),2.,places=12)
 def test_zero_component_aborts(self):
  s=self.stats();s[0]['post_v0_xyz_coh']*=0;s[1]['post_v0_xyz_coh']*=0
  with self.assertRaises(ValueError):fit(s,[0,1],0)
 def test_native_bf16_hook_passthrough(self):
  from scripts.probe_source_contraction import Capture
  connector=torch.nn.Identity();expert=SimpleNamespace(get_vlm_model=lambda:SimpleNamespace(connector=connector))
  policy=SimpleNamespace(model=SimpleNamespace(vlm_with_expert=expert))
  f=dict(mu=np.zeros(960),inv=np.eye(960),residual=np.eye(960),control=np.eye(960))
  x=torch.ones((1,64,960),dtype=torch.bfloat16)
  with Capture(policy,[f,f],[1.,1.]) as h:
   y=connector(x);z=connector(x)
   self.assertIs(x,y);self.assertIs(x,z);self.assertEqual(len(h.rows),2)

if __name__=='__main__':unittest.main()
