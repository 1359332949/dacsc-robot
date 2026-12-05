"""Counterexamples to unsafe general inferences; not tests of Flamingo/DiT implementations."""
import unittest
import torch


class GateMathTests(unittest.TestCase):
    def test_zero_tanh_times_zero_projection_has_no_learning_signal(self):
        h=torch.ones(2,4,dtype=torch.float64)
        w=torch.zeros(3,4,dtype=torch.float64,requires_grad=True)
        gate=torch.zeros((),dtype=torch.float64,requires_grad=True)
        out=torch.tanh(gate)*(h@w.T)
        loss=(out-1.).square().mean();gw,gg=torch.autograd.grad(loss,(w,gate))
        self.assertTrue(torch.equal(gw,torch.zeros_like(gw)))
        self.assertEqual(float(gg),0.)

    def test_zero_gate_with_nonzero_branch_can_start_learning(self):
        h=torch.ones(2,4,dtype=torch.float64)
        w=torch.ones(3,4,dtype=torch.float64,requires_grad=True)
        gate=torch.zeros((),dtype=torch.float64,requires_grad=True)
        out=torch.tanh(gate)*(h@w.T)
        gw,gg=torch.autograd.grad((out-1.).square().mean(),(w,gate))
        self.assertTrue(torch.equal(gw,torch.zeros_like(gw)))
        self.assertNotEqual(float(gg),0.)

    def test_large_constant_command_bias_can_preserve_small_pose_response(self):
        a=torch.tensor([.20,.10,.30],dtype=torch.float64)
        b=torch.tensor([.21,.10,.30],dtype=torch.float64)
        bias=torch.tensor([.05,.03,.01],dtype=torch.float64)
        before=b-a;after=(b+bias)-(a+bias)
        self.assertGreater(float(torch.linalg.vector_norm(bias)),float(torch.linalg.vector_norm(before)))
        self.assertTrue(torch.allclose(before,after,atol=1e-15,rtol=0.))
        self.assertAlmostEqual(float(torch.dot(before,after)/(before.norm()*after.norm())),1.,places=12)


if __name__=='__main__':unittest.main()
