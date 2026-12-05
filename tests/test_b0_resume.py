import copy,io,unittest
import torch
from torch import nn
from dacsc.b0_gate_optimizer import make_optimizer
from dacsc.b0_resume import restore_training_state


class SmallModel(nn.Module):
    def __init__(self):
        super().__init__();self.body=nn.Linear(3,4);self.token_gate=nn.Linear(4,1)
    def forward(self,x):
        h=self.body(x);return h.sum(-1,keepdim=True)*self.token_gate(h).sigmoid()


class ResumeTests(unittest.TestCase):
    def test_serialized_resume_matches_uninterrupted_next_update(self):
        torch.manual_seed(6);a=SmallModel();b=copy.deepcopy(a)
        oa=make_optimizer(a,.1);sa=torch.optim.lr_scheduler.CosineAnnealingLR(oa,T_max=810)
        x=torch.tensor([[.1,.2,.3],[.2,-.1,.4]])
        def update(model,opt,sched):
            opt.zero_grad(set_to_none=True)
            # Explicit RNG restoration is exercised independently of this fixed source batch.
            loss=(model(x)-1).square().mean();loss.backward();opt.step();sched.step()
        for _ in range(2):update(a,oa,sa)
        stream=io.BytesIO();torch.save(dict(bridge=a.state_dict(),optimizer=oa.state_dict(),scheduler=sa.state_dict(),completed_updates=2,cpu_rng=torch.get_rng_state()),stream)
        expected_rand=torch.rand(4);update(a,oa,sa)
        torch.manual_seed(999);stream.seek(0);state=torch.load(stream,map_location='cpu',weights_only=False)
        ob=make_optimizer(b,.1);sb=torch.optim.lr_scheduler.CosineAnnealingLR(ob,T_max=810)
        restored=restore_training_state(b,ob,sb,state,2)
        self.assertTrue(restored['weights_optimizer_scheduler_rng_restored'])
        self.assertTrue(torch.equal(torch.rand(4),expected_rand));update(b,ob,sb)
        for pa,pb in zip(a.parameters(),b.parameters()):
            self.assertTrue(torch.equal(pa,pb))
            for key in ('step','exp_avg','exp_avg_sq'):self.assertTrue(torch.equal(oa.state[pa][key],ob.state[pb][key]))
        self.assertEqual(sa.get_last_lr(),sb.get_last_lr())

    def test_incorrect_scheduler_position_is_rejected(self):
        a=SmallModel();opt=make_optimizer(a,.1);s=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=810)
        state=dict(completed_updates=108,scheduler=s.state_dict())
        with self.assertRaises(AssertionError):restore_training_state(a,opt,s,state,108)


if __name__=='__main__':unittest.main()
