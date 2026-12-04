import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_ameb_spec import ledoit_wolf
from dacsc.pullback_moments import raw_moments,merge_moments,covariance_from_moments,original_subspace,principal_cosines

class MomentTests(unittest.TestCase):
 def test_merged_source_moments_match_direct_covariance(self):
  rng=np.random.default_rng(241204);x=rng.normal(size=(79,8))*np.arange(1,9)+np.arange(8)*.3
  m=merge_moments([raw_moments(x[:17]),raw_moments(x[17:53]),raw_moments(x[53:])])
  sigma,meta=covariance_from_moments(m);expected,rho=ledoit_wolf(x)
  self.assertTrue(np.allclose(sigma,expected,atol=1e-10,rtol=1e-12));self.assertAlmostEqual(meta['shrinkage'],rho,places=12)
 def test_angles_ignore_sign_and_basis_rotation(self):
  q=np.eye(8)[:,:3];r=np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,-1.]])
  self.assertTrue(np.allclose(principal_cosines(q,q@r),np.ones(3)))
 def test_original_space_transport_is_not_whitened_U(self):
  root=np.diag([4.,1.,1.]);u=np.array([[1.,1.,0.],[1.,-1.,0.],[0.,0.,1.]])/np.array([np.sqrt(2),np.sqrt(2),1.])
  q=original_subspace(root,u,1)
  self.assertTrue(np.allclose(abs(q[:,0]),np.array([4.,1.,0.])/np.sqrt(17)))

if __name__=='__main__':unittest.main()
