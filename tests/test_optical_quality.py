import unittest
import torch
from dacsc.optical_quality import optical_features,fit_reference,deficiency,fit_loto_quality

class OpticalTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1);torch.manual_seed(75)
    def test_constant_has_no_artificial_border_and_is_finite(self):
        x=torch.ones(2,3,32,32)*.5
        a=optical_features(x)
        self.assertTrue(torch.isfinite(a).all())
        self.assertTrue(torch.allclose(a,torch.full_like(a,torch.tensor(1e-12).log())))
    def test_blur_and_uniform_contrast_attenuation_reduce_absolute_quality(self):
        x=torch.rand(2,3,32,32)
        y=torch.nn.functional.avg_pool2d(torch.nn.functional.pad(x,(2,2,2,2),mode='reflect'),5,stride=1)
        self.assertTrue((optical_features(y)<optical_features(x)).all())
        self.assertTrue((optical_features(.5*x+.25)<optical_features(x)).all())
    def test_camera_symmetry(self):
        x=torch.rand(2,3,32,32);f=optical_features(x)
        raw=torch.randn(24,2,2);r=fit_reference(raw)
        a,_=deficiency(f,r);b,_=deficiency(f.flip(0),tuple(z.flip(0) for z in r))
        self.assertEqual(float(a),float(b))
    def test_source_target_exclusion_by_poisoning(self):
        raw={t:torch.randn(4,2,2) for t in range(10)}
        before=fit_loto_quality(raw)[3]
        raw[3]=raw[3]+1e6
        after=fit_loto_quality(raw)[3]
        for key in ('median','scale','threshold','source_scores'):
            self.assertTrue(torch.equal(before[key],after[key]))
        for h,inner in after['inner_tasks'].items():
            self.assertNotIn(3,inner);self.assertNotIn(int(h),inner)
    def test_invalid_pixels_rejected(self):
        with self.assertRaises(ValueError):optical_features(torch.ones(2,3,16,16)*255)
if __name__=='__main__':unittest.main()
