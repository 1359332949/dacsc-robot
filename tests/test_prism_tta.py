"""Contract tests; no model weights, images, training or benchmark assets."""
import unittest
import torch
from dacsc.prism_tta import (ViewStats, bw_transport, covariance, dc_basis, gate,
                            matrix_power_spd, repair_l0, repair_l3, phase_gain)

class PrismTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(31)
        torch.set_num_threads(1)
        q = torch.eye(768)
        cls.s = ViewStats(q[:,:3],torch.zeros(768),q[:,3:99],torch.zeros(768),torch.tensor(2.),
                          q[:,3:67],torch.eye(64),q[:,3:67],torch.eye(64),
                          torch.tensor(1.),torch.ones(32,17,64))

    def test_zero_4d_hook_returns_original_bf16(self):
        x=torch.randn(1,768,32,32).bfloat16()
        y,_,_=repair_l0(x,self.s,gate(1.,.1,1.),background=True,sensor=True)
        self.assertIs(y,x)
        layer=torch.nn.Identity()
        h=layer.register_forward_hook(lambda m,a,o: repair_l0(o,self.s,gate(1.,.1,1.),background=True,sensor=True)[0])
        try: self.assertTrue(torch.equal(layer(x),x))
        finally: h.remove()

    def test_background_survives_zero_sensor_factor(self):
        g=gate(10.,1.,.5)
        self.assertEqual(g['alpha'],0.)
        p=torch.zeros(1024,768);p[:512,300]=5
        x=p.T.reshape(1,768,32,32).bfloat16()
        y,d,_=repair_l0(x,self.s,g,background=True,sensor=True)
        self.assertTrue(d['bg_applied']);self.assertFalse(d['sensor_l0_applied'])
        self.assertFalse(torch.equal(x,y))

    def test_sensor_ac_preserves_dc_and_mean(self):
        x=torch.randn(1,768,32,32)  # FP32 checks algebra separately from BF16 rounding
        p=x.flatten(2).transpose(1,2)[0]
        y,_,_=repair_l0(x,self.s,gate(1.,1.,.5),background=False,sensor=True)
        yp=y.flatten(2).transpose(1,2)[0]
        self.assertTrue(torch.allclose((yp-p)@self.s.dc,torch.zeros(1024,3),atol=1e-5))
        self.assertTrue(torch.allclose(yp.mean(0),p.mean(0),atol=1e-6))

    def test_bw_spd_map_and_zero_rank(self):
        z=torch.randn(2048,8);z=z-z.mean(0);c=covariance(z)
        y=bw_transport(z,c,delta=0)
        self.assertTrue(torch.allclose(y,z,atol=1e-5))
        source=torch.diag(torch.arange(1.,9.))
        y=bw_transport(z,source,delta=0)
        self.assertTrue(torch.allclose(covariance(y),source,atol=2e-4))
        self.assertTrue(torch.isfinite(bw_transport(torch.zeros(1024,8),source)).all())

    def test_l3_mean_zero_strength_and_phase(self):
        x=torch.randn(1,1024,768)
        self.assertIs(repair_l3(x,self.s,gate(1.,.1,1.),(torch.zeros(768),torch.ones(768),torch.ones(768))),x)
        y=repair_l3(x,self.s,gate(1.,1.,.5),(torch.zeros(768),torch.ones(768),torch.ones(768)))
        self.assertTrue(torch.allclose(x.mean(1),y.mean(1),atol=1e-6))
        z=torch.randn(1024,64)
        f=torch.fft.rfft2(z.reshape(32,32,64),dim=(0,1))
        a=f.abs()
        self.assertTrue(torch.allclose(phase_gain(z,a),z,atol=1e-6))
        yy=phase_gain(z,10*a);ff=torch.fft.rfft2(yy.reshape(32,32,64),dim=(0,1))
        self.assertTrue(torch.allclose(ff,2.2*f,atol=1e-4))

    def test_rank_aware_dc(self):
        w=torch.zeros(768,3,16,16);w[0]=1
        q=dc_basis(w);self.assertEqual(q.shape,(768,1))
        self.assertTrue(torch.allclose(q.T@q,torch.eye(1)))

if __name__=='__main__': unittest.main()
