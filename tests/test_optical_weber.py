import math,unittest
import torch
import torch.nn.functional as F
from dacsc.optical_quality import optical_features
from dacsc.optical_weber import weber_features,optical_components

class WeberTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2);torch.manual_seed(431)
    def test_absolute_formula_matches_frozen_implementation(self):
        x=torch.rand(2,3,32,32);v,c,_=optical_components(x)
        self.assertTrue(torch.equal(torch.stack((v,c),-1).clamp_min(1e-12).log(),optical_features(x)))
    def test_scale_is_approximate_with_epsilon_not_exact(self):
        x=.2+.6*torch.rand(2,3,32,32)
        delta=weber_features(.4*x)-weber_features(x)
        self.assertGreater(float(delta.abs().max()),1e-5)
        self.assertLess(float(delta.abs().max()),1e-3)
        expected=torch.tensor([2*math.log(.4),math.log(.4)])
        self.assertTrue(torch.allclose(optical_features(.4*x)-optical_features(x),expected.expand(2,2),atol=1e-5))
    def test_black_near_black_finite_and_near_black_not_invariant(self):
        self.assertTrue(torch.isfinite(weber_features(torch.zeros(2,3,32,32))).all())
        x=torch.rand(2,3,32,32)*1e-5
        self.assertTrue(torch.isfinite(weber_features(x)).all())
        self.assertGreater(float((weber_features(.4*x)-weber_features(x)).abs().max()),.1)
    def test_blur_and_uniform_bright_fog_direction(self):
        x=.2+.6*torch.rand(2,3,32,32)
        blur=F.avg_pool2d(F.pad(x,(2,2,2,2),mode='reflect'),5,stride=1)
        self.assertTrue((weber_features(blur)<weber_features(x)).all())
        values=[weber_features((1-a)*x+a*.9) for a in (0.,.1,.2,.4)]
        self.assertTrue(all((b<a).all() for a,b in zip(values,values[1:])))
    def test_spatially_structured_bright_fog_can_increase_metrics(self):
        yy,xx=torch.meshgrid(torch.arange(32),torch.arange(32),indexing='ij')
        scene=(.3+.02*torch.sin(xx.float()/8))[None,None].expand(2,3,-1,-1)
        fog=(.9+.1*((xx+yy)%2).float())[None,None].expand_as(scene)
        self.assertTrue((weber_features(.7*scene+.3*fog)>weber_features(scene)).all())
    def test_no_rng_draw(self):
        x=torch.rand(2,3,32,32);before=torch.get_rng_state().clone();weber_features(x)
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
if __name__=='__main__':unittest.main()
