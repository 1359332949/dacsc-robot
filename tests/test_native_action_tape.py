import unittest
import torch
from dacsc.native_action_tape import gram_pair,enable_module_grad
from dacsc.smolvla_causal_probe import ScopedMethods

class NativeTapeTests(unittest.TestCase):
 def test_coherent_cancellation(self):
  g=torch.tensor([[1.,0.],[-1.,0.]])
  diagonal,coherent=gram_pair(g)
  self.assertEqual(float(diagonal.trace()),1.)
  self.assertTrue(torch.equal(coherent,torch.zeros_like(coherent)))
 def test_common_shift_scale(self):
  g=torch.tensor([[1.,2.],[3.,4.],[5.,6.]])
  _,coherent=gram_pair(g);s=g.double().sum(0)
  self.assertTrue(torch.allclose(coherent*9,s[:,None]*s[None,:]))
 def test_unwrap_preserves_affine_primal_and_restores_scope(self):
  class Affine(torch.nn.Module):
   @torch.no_grad()
   def forward(self,x):return x*2+1
  module=Affine();x=torch.tensor([.25],requires_grad=True);native=module(x)
  scope=ScopedMethods();enable_module_grad(scope,module)
  try:
   y=module(x);self.assertTrue(torch.equal(y,native));self.assertEqual(float(torch.autograd.grad(y,x)[0]),2.)
  finally:scope.__exit__()
  self.assertFalse(module(x).requires_grad)

if __name__=='__main__':unittest.main()
