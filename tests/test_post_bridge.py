import unittest
import torch
from dacsc.post_bridge import PostConnectorBridge


class PostBridgeTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(0)

    def test_zero_initialization_preserves_finite_native_values(self):
        model=PostConnectorBridge()
        for dtype in (torch.float32,torch.bfloat16):
            x=torch.randn(2,64,960).to(dtype)
            for train in (True,False):
                model.train(train);self.assertTrue(torch.equal(model(x),x))

    def test_zero_initialization_keeps_learning_gradient(self):
        model=PostConnectorBridge();x=torch.randn(2,64,960)
        y=model(x)
        (y*torch.randn_like(y)).sum().backward()
        self.assertTrue(torch.isfinite(model.up.weight.grad).all())
        self.assertGreater(float(model.up.weight.grad.norm()),0.)
        # Up=0 initially blocks interior gradients by design; this is not a dead up branch.

    def test_shared_views_do_not_exchange_camera_tokens(self):
        model=PostConnectorBridge()
        with torch.no_grad():model.up.weight.normal_(std=.001)
        a,b=torch.randn(1,64,960),torch.randn(1,64,960)
        a0=model(a);both=model(torch.cat([a,b]))
        torch.testing.assert_close(a0,both[:1],rtol=2e-5,atol=2e-6)
        swapped=model(torch.cat([b,a]))
        torch.testing.assert_close(both,swapped.flip(0),rtol=2e-5,atol=2e-6)

    def test_parameter_budget_and_shape_guard(self):
        model=PostConnectorBridge()
        n=sum(p.numel() for p in model.parameters())
        self.assertLess(n,1_200_000);self.assertGreater(n,1_000_000)
        with self.assertRaises(ValueError):model(torch.zeros(1,128,960))


if __name__=='__main__':unittest.main()
