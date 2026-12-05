import unittest,copy
import torch
from dacsc.post_bridge import PostConnectorBridge
from dacsc.b0_gate_optimizer import make_optimizer


class GateOptimizerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(0)
        self.initial=PostConnectorBridge()

    def test_unit_multiplier_matches_original_adam_states_and_updates(self):
        a=copy.deepcopy(self.initial);b=copy.deepcopy(a)
        oa=torch.optim.AdamW(a.parameters(),lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=.01)
        ob=make_optimizer(b,1.)
        sa=torch.optim.lr_scheduler.CosineAnnealingLR(oa,T_max=810)
        sb=torch.optim.lr_scheduler.CosineAnnealingLR(ob,T_max=810)
        for step in range(3):
            for pa,pb in zip(a.parameters(),b.parameters()):
                grad=torch.full_like(pa,.01*(step+1));pa.grad=grad.clone();pb.grad=grad.clone()
            oa.step();ob.step();sa.step();sb.step()
            for pa,pb in zip(a.parameters(),b.parameters()):
                self.assertTrue(torch.equal(pa,pb))
                for key in ('step','exp_avg','exp_avg_sq'):self.assertTrue(torch.equal(oa.state[pa][key],ob.state[pb][key]))

    def test_reduced_lr_changes_only_token_gate_updates(self):
        a=copy.deepcopy(self.initial);b=copy.deepcopy(a);oa=make_optimizer(a,1.);ob=make_optimizer(b,.1)
        for pa,pb in zip(a.parameters(),b.parameters()):pa.grad=torch.ones_like(pa);pb.grad=torch.ones_like(pb)
        oa.step();ob.step()
        for (name,pa),pb in zip(a.named_parameters(),b.parameters()):
            self.assertEqual(torch.equal(pa,pb),not name.startswith('token_gate.'))

    def test_invalid_multiplier_rejected(self):
        for value in (0.,-1.,2.):
            with self.assertRaises(ValueError):make_optimizer(self.initial,value)


if __name__=='__main__':unittest.main()
