import unittest
import numpy as np
from dacsc.procedural_background import TRAIN_FAMILIES,HELDOUT_FAMILIES,RECIPES,sample_spec,training_spec,apply_background


class BackgroundTests(unittest.TestCase):
    def setUp(self):
        y,x=np.mgrid[:64,:64]
        self.image=np.stack([x*3,y*3,(x+y)*2],-1).clip(0,255).astype(np.uint8)
        self.fg=np.zeros((64,64),bool);self.fg[15:45,19:41]=True

    def test_all_recipes_deterministic_and_fg_exact(self):
        original=self.image.copy()
        for family in TRAIN_FAMILIES+HELDOUT_FAMILIES:
            for recipe in RECIPES:
                spec=sample_spec(10,family,recipe)
                self.assertEqual(spec.digest(),sample_spec(10,family,recipe).digest())
                a,proof=apply_background(self.image,self.fg,spec);b,_=apply_background(self.image,self.fg,spec)
                np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(a[self.fg],self.image[self.fg])
                self.assertEqual(proof['alpha_foreground_max'],0.)
                self.assertGreater(proof['background_changed_fraction'],0.)
        np.testing.assert_array_equal(original,self.image)

    def test_zero_strength_and_full_fg_identity(self):
        spec=sample_spec(1,'wood','shade_mix');spec.strength=0
        y,_=apply_background(self.image,self.fg,spec);np.testing.assert_array_equal(y,self.image)
        spec.strength=1;y,_=apply_background(self.image,np.ones((64,64),bool),spec)
        np.testing.assert_array_equal(y,self.image)

    def test_all_bg_black_finite_and_constant_luma(self):
        for color in (0,128,255):
            x=np.full((64,64,3),color,np.uint8)
            y,proof=apply_background(x,np.zeros((64,64),bool),sample_spec(2,'fractal','shade_mix'))
            self.assertEqual(y.dtype,np.uint8);self.assertTrue(np.isfinite(y).all())
            if color:self.assertAlmostEqual(proof['shade_min'],1.,places=5)

    def test_training_twelve_case_block_balanced(self):
        specs=[training_spec(55,i) for i in range(12)]
        self.assertEqual({(s.family,s.recipe) for s in specs},{(f,r) for f in TRAIN_FAMILIES for r in RECIPES})
        self.assertFalse(set(TRAIN_FAMILIES)&set(HELDOUT_FAMILIES))
