import unittest
import numpy as np
from scripts.eval_soh_pair_ablation_v1 import errors,response,response_stats

class PairMetricsTest(unittest.TestCase):
 def arrays(self):
  base=np.zeros((1,7),dtype=np.float32);move=base.copy();move[0,0]=.25
  return base,move
 def test_identity_geometry(self):
  b,a=self.arrays();r=response(a,b,a,b)
  self.assertEqual(r['cosine'],1.);self.assertEqual(r['amplitude'],1.);self.assertEqual(r['log_error'],0.)
 def test_common_bias_requires_absolute_check(self):
  b,a=self.arrays();r=response(a+.125,b+.125,a,b)
  self.assertEqual(r['cosine'],1.);self.assertEqual(r['amplitude'],1.)
  self.assertGreater(errors(a+.125,a)['xyz'],0.)
 def test_collapsed_response_retained(self):
  b,a=self.arrays();r=response(b,b,a,b);s=response_stats([{'arm':r}],'arm')
  self.assertEqual(s['n'],1);self.assertEqual(s['adapted_zero'],1);self.assertEqual(s['median_cosine'],-1.)
  self.assertEqual(s['median_amplitude'],0.);self.assertFalse(s['median_log_error_finite'])
 def test_undefined_teacher_is_not_filtered(self):
  b,a=self.arrays();r=response(a,b,b,b);s=response_stats([{'arm':r}],'arm')
  self.assertFalse(s['valid']);self.assertEqual(s['teacher_undefined'],1);self.assertEqual(s['n'],1)
 def test_distance_double_both_sides(self):
  b,a=self.arrays();a[0,:3]=[.12345679,.23456789,.34567891]
  self.assertEqual(errors(a,b),errors(a.astype(np.float64),b.astype(np.float64)))

if __name__=='__main__':unittest.main()
