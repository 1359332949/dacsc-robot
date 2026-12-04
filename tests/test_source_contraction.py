import unittest
import numpy as np
from dacsc.source_contraction import apply,score,localization

class ContractionTest(unittest.TestCase):
 def fixture(self):
  root=np.diag([1.,10.]);inv=np.diag([1.,.1]);u=np.array([[1.,-1.],[1.,1.]])/np.sqrt(2)
  eig=np.array([0.,2.]);w=eig.mean()/(eig+eig.mean())
  return dict(mu=np.array([2.,3.]),inv=inv,root=root,u=u,eig=eig,residual=inv@((u*w)@u.T)@root,control=np.eye(2)*.5)
 def test_exact_deadzone(self):
  f=self.fixture();x=np.array([[2.,3.]],dtype=np.float32);y,r=apply(x,f,1.)
  self.assertIs(x,y);self.assertTrue(r['passthrough'])
 def test_whitened_contraction_not_euclidean_guarantee(self):
  f=self.fixture();x=np.array([[5.,-17.],[8.,20.]]);s=score(x,f);y,r=apply(x,f,s/2)
  self.assertGreater(r['alpha'],0);self.assertLess(score(y,f),s)
  self.assertGreater(np.linalg.norm(np.eye(2)-.5*f['residual'],2),1.)
 def test_localization_energy(self):
  f=self.fixture();r=localization(np.eye(2),f)
  self.assertAlmostEqual(r['cumulative_high_to_low'][-1],1.)
 def test_boundary_and_zero(self):
  f=self.fixture();x=np.ones((3,2));s=score(x,f)
  self.assertIs(apply(x,f,s)[0],x)
  self.assertIsNone(localization(np.zeros((2,2)),f)['cumulative_high_to_low'])

if __name__=='__main__':unittest.main()
