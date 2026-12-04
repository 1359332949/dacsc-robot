import unittest
from types import SimpleNamespace
import torch
from dacsc.smolvla_border_router import border_map, control_map, biased_attention


class BorderTests(unittest.TestCase):
 def test_constant_and_zero_are_inert(self):
  for x in (torch.zeros(1,1024,8),torch.ones(1,1024,8)):
   s,w=border_map(x)
   self.assertTrue(torch.isfinite(s).all())
   self.assertTrue(torch.equal(w,torch.zeros_like(w)))

 def test_controls_preserve_strength_and_rng(self):
  w=torch.linspace(0,1,64)[None];before=torch.get_rng_state().clone()
  shuffled=control_map(w,'permuted');uniform=control_map(w,'uniform')
  self.assertTrue(torch.equal(before,torch.get_rng_state()))
  self.assertTrue(torch.equal(shuffled.sort().values,w))
  self.assertAlmostEqual(float(uniform.mean()),float(w.mean()),places=6)
  self.assertFalse(torch.equal(shuffled,w))

 def test_927_not_deleted(self):
  x=torch.ones(1,1024,2);x[:,927]=torch.tensor([0.,1.])
  s,w=border_map(x)
  self.assertEqual(s.shape,(1,1024))
  self.assertEqual(w.shape,(1,1024))
  self.assertLess(float(s[0,927]),float(s[0,0]))

 def test_native_connector_order(self):
  from transformers.models.smolvlm.modeling_smolvlm import SmolVLMConnector
  connector=SmolVLMConnector.__new__(SmolVLMConnector)
  ids=torch.arange(1024).float().view(1,1024,1)
  grouped=connector.pixel_shuffle(ids,4).view(8,8,16)
  for row in range(8):
   for col in range(8):
    expected=ids.view(32,32)[row*4:row*4+4,col*4:col*4+4].flatten().sort().values
    self.assertTrue(torch.equal(grouped[row,col].sort().values,expected))

 def test_mask_padding_and_additive_key_semantics(self):
  e=SimpleNamespace(num_attention_heads=1,num_key_value_heads=1)
  q=torch.zeros(1,2,1,2);k=torch.zeros(1,3,1,2)
  v=torch.tensor([[[[1.,0.]],[[0.,1.]],[[1000.,1000.]]]])
  mask=torch.tensor([[[True,True,False],[False,True,False]]])
  bias=torch.tensor([[0.,-0.6931471805599453,0.]])
  out=biased_attention(e,mask,1,2,q,k,v,bias)
  self.assertTrue(torch.allclose(out[0,0],torch.tensor([2/3,1/3]),atol=1e-6))
  self.assertTrue(torch.equal(out[0,1],torch.tensor([0.,1.])))

if __name__=='__main__':unittest.main()
