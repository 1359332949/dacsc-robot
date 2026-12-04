import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_ameb_spec import audit

class AMEBSpecTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.result=audit()
 def test_known_parameter_gaussian_and_exact_coordinate_change(self):
  for name in ('known_gaussian_posterior','exact_covariant_metric_spectrum_invariance','LedoitWolf_orthogonal_spectrum_invariance'):
   self.assertTrue(self.result['checks'][name]['claim_holds'])
 def test_literal_clean_and_low_rank_corner_cases_block(self):
  for name in ('literal_clean_exact_identity','median_normalization_finite_for_low_rank_metric','variance_uniquely_identifies_attenuation_noise'):
   self.assertFalse(self.result['checks'][name]['claim_holds'])
 def test_no_false_scientific_pass(self):
  self.assertEqual(self.result['gate'],'BLOCKED');self.assertEqual(self.result['implementation_validation'],'PASS')

if __name__=='__main__':unittest.main()
