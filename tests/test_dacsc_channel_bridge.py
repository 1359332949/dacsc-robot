import unittest
import torch
from dacsc.dacsc_channel_bridge import DACSCChannelBridge,ViewRoutedBridge


class ChannelBridgeTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(123);torch.set_num_threads(2)

    def test_zero_initialization_identity_both_gate_states_and_dtypes(self):
        model=DACSCChannelBridge()
        for dtype in (torch.float32,torch.bfloat16):
            for view in (0,1):
                for offset in (0.,8.):
                    x=(torch.randn(2,64,960)+offset).to(dtype)
                    self.assertTrue(torch.equal(model(x,view),x))
        self.assertEqual(model.up.bias,None)

    def test_nonzero_weights_deadzone_preserves_both_endpoints_exactly(self):
        model=DACSCChannelBridge()
        with torch.no_grad():
            model.w_align.normal_();model.up.weight.normal_(std=.1);model.tau_src.fill_(1e6)
        for dtype in (torch.float32,torch.bfloat16):
            x=torch.randn(1,64,960).to(dtype);y=x+torch.full_like(x,.01)
            for view in (0,1):
                self.assertTrue((model.score(x,view)<=model.tau_src[view]).all())
                self.assertTrue((model.score(y,view)<=model.tau_src[view]).all())
                self.assertTrue(torch.equal(model(x,view),x));self.assertTrue(torch.equal(model(y,view),y))
                self.assertTrue(torch.equal(model(y,view).float()-model(x,view).float(),y.float()-x.float()))
                model.zero_grad(set_to_none=True);model(x,view).square().mean().backward()
                for p in model.parameters():self.assertIsNotNone(p.grad);self.assertTrue(torch.isfinite(p.grad).all());self.assertEqual(float(p.grad.norm()),0.)

    def test_two_parallel_branches_start_then_all_groups_learn(self):
        model=DACSCChannelBridge();opt=torch.optim.AdamW(model.parameters(),lr=.001)
        x=torch.randn(2,64,960)+8;target=torch.randn_like(x)
        for step in (1,2):
            opt.zero_grad(set_to_none=True)
            loss=sum((model(x,v)-target).square().mean() for v in (0,1));loss.backward()
            for name,p in model.named_parameters():
                self.assertIsNotNone(p.grad,name);self.assertTrue(torch.isfinite(p.grad).all(),name)
                if step==2:self.assertGreater(float(p.grad.norm()),0.,name)
            self.assertGreater(float(model.w_align.grad.norm()),0.)
            self.assertGreater(float(model.up.weight.grad.norm()),0.)
            opt.step()

    def test_view_routing_is_explicit_and_stops_after_two(self):
        model=DACSCChannelBridge();route=ViewRoutedBridge(model);x=torch.randn(1,64,960)
        self.assertTrue(torch.equal(route(x),x));self.assertTrue(torch.equal(route(x),x))
        with self.assertRaises(RuntimeError):route(x)
        with self.assertRaises(ValueError):model(x,2)

    def test_no_target_mode_or_nonfinite_input_silently_allowed(self):
        model=DACSCChannelBridge();x=torch.randn(1,64,960)
        with torch.no_grad():model.calibrated_mode.fill_(True)
        with self.assertRaises(RuntimeError):model(x,0)
        with torch.no_grad():model.calibrated_mode.fill_(False)
        x[0,0,0]=float('nan')
        with self.assertRaises(ValueError):model(x,0)

if __name__=='__main__':unittest.main()
