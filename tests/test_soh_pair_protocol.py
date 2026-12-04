import io,unittest
import torch
from dacsc.soh_pair_protocol import COUNTS,partner,sample_spec,apply_perturb,pair_loss,combine

class PairTest(unittest.TestCase):
 def test_bijection(self):
  self.assertEqual(sum(COUNTS),214)
  for n in COUNTS:
   p=[partner(i,n) for i in range(n)];self.assertEqual(sorted(p),list(range(n)));self.assertTrue(all(i!=j for i,j in enumerate(p)))
 def test_spec_serialization_and_determinism(self):
  x=torch.rand(1,3,16,16);gen=torch.Generator().manual_seed(5)
  for mode in range(5):
   s=sample_spec(gen,mode,16,16);buffer=io.BytesIO();torch.save(s,buffer);buffer.seek(0);r=torch.load(buffer,weights_only=False)
   self.assertEqual(s.digest(),r.digest());self.assertTrue(torch.equal(apply_perturb(x,s),apply_perturb(x,r)))
 def test_common_error_is_invisible(self):
  y=torch.randn(1,10,7);z=torch.randn_like(y);c=torch.ones_like(y)*.125
  self.assertLess(float(pair_loss(y+c,z+c,y,z)),1e-12)
 def test_identical_pair_is_zero(self):
  a=torch.randn(1,10,7,requires_grad=True);y=torch.randn_like(a);l=pair_loss(a,a,y,y)
  self.assertEqual(float(l),0.);self.assertTrue(torch.equal(torch.autograd.grad(l,a)[0],torch.zeros_like(a)))
 def test_lambda0_gradient(self):
  p=torch.tensor(.4,requires_grad=True);a=(p-1).square();b=(p+1).square();pair=(p*3).square()
  c=.5*(a+b);t=combine(a,b,pair,0)
  self.assertEqual(float(c),float(t));self.assertEqual(float(torch.autograd.grad(c,p,retain_graph=True)[0]),float(torch.autograd.grad(t,p)[0]))
 def test_scale_and_detachment(self):
  y=torch.ones(1,10,7,requires_grad=True);z=y*2;a=torch.zeros_like(y,requires_grad=True);b=torch.ones_like(a)
  l=pair_loss(a,b,y,z);g=torch.autograd.grad(l,(a,y),allow_unused=True)
  self.assertTrue(torch.isfinite(l));self.assertIsNone(g[1]);self.assertTrue(torch.isfinite(g[0]).all())

if __name__=='__main__':unittest.main()
