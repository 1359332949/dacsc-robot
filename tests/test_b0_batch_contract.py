import sys,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import benchmark_dacsc_b0_batches as b
from train_dacsc_b0_batched import make_groups


class BatchContractTests(unittest.TestCase):
    def test_collate_keeps_instruction_and_state_order(self):
        result=b.collate([{'task':'first','observation.state':torch.zeros(1,7)},
                          {'task':'second','observation.state':torch.ones(1,7)}])
        self.assertEqual(result['task'],['first','second'])
        self.assertTrue(torch.equal(result['observation.state'],torch.stack([torch.zeros(7),torch.ones(7)])))

    def test_each_frame_uses_its_own_variance_and_action_padding_is_ignored(self):
        teacher=torch.tensor([[[0.,2.],[2.,0.]],[[100.,104.],[104.,100.]]])
        pred=(teacher+.5).requires_grad_(True)
        normalized=torch.ones(2,50,32);normalized[:,:,7:]=1000.
        target=SimpleNamespace(features=[teacher,teacher],normalized=torch.zeros(2,50,32))
        with patch.object(b,'cached_native_action',return_value=(None,normalized,[pred,pred],{})):
            loss,feat,act,_=b.batch_terms(None,None,None,target,None,None)
        expected=sum((pred[i]-teacher[i]).square().mean()/(teacher[i].var(unbiased=False)+1e-6) for i in range(2))/2
        self.assertTrue(torch.allclose(feat,expected,atol=1e-7,rtol=0.))
        self.assertEqual(float(act),1.)
        grad=torch.autograd.grad(feat,pred,retain_graph=True)[0]
        ref=torch.autograd.grad(expected,pred)[0]
        self.assertTrue(torch.allclose(grad,ref,atol=1e-7,rtol=0.))

    def test_actual_epoch_groups_preserve_every_draw_and_epoch_tail(self):
        tape=[{'draw':i} for i in range(6420)]
        for size in (1,2,4,8):
            groups=make_groups(tape,size)
            self.assertEqual([r for _,g in groups for r in g],tape)
            self.assertEqual(len(groups),30*((214+size-1)//size))
            for epoch,g in groups:
                self.assertTrue(all(214*epoch<=r['draw']<214*(epoch+1) for r in g))


if __name__=='__main__':unittest.main()
