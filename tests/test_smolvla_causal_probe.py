import unittest
from types import SimpleNamespace
import torch
from dacsc.smolvla_causal_probe import AttentionProbe,ScopedMethods

class CausalTests(unittest.TestCase):
 def probe(self,deleted=()):
  p=AttentionProbe.__new__(AttentionProbe);p.expert=SimpleNamespace(num_attention_heads=2,num_key_value_heads=1)
  p.deleted=deleted;p.record=False;p.phase='flow';p.counts={'attention_flow':0};return p
 def test_native_arithmetic(self):
  from lerobot.common.policies.smolvla.smolvlm_with_expert import SmolVLMWithExpertModel
  p=self.probe();q=torch.randn(1,3,2,4).bfloat16();k=torch.randn(1,8,1,4).bfloat16();v=torch.randn_like(k)
  mask=torch.ones(1,3,8,dtype=torch.bool);mask[:,:,7]=False
  expected=SmolVLMWithExpertModel.eager_attention_forward(p.expert,mask,1,4,q,k,v)
  self.assertTrue(torch.equal(expected,p.attention(mask,1,4,q,k,v)))
 def test_delete_key_not_query_and_no_mask_mutation(self):
  p=self.probe((0,));q=torch.zeros(1,2,2,2);k=torch.zeros(1,3,1,2)
  v=torch.tensor([[[[999.,999.]],[[1.,0.]],[[0.,1.]]]])
  mask=torch.ones(1,2,3,dtype=torch.bool);before=mask.clone()
  out=p.attention(mask,1,2,q,k,v)
  self.assertTrue(torch.equal(mask,before));self.assertTrue(torch.equal(out,torch.full((1,2,4),.5)))
 def test_scope_restores_on_exception(self):
  obj=SimpleNamespace(a=1);scope=ScopedMethods()
  try:
   scope.replace(obj,'a',3);scope.replace(obj,'new',4);raise ValueError('intentional')
  except ValueError:scope.__exit__()
  self.assertEqual(obj.a,1);self.assertFalse(hasattr(obj,'new'))

if __name__=='__main__':unittest.main()
