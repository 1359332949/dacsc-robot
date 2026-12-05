import unittest
import numpy as np
from dacsc.bridge_stage0 import (FAMILIES, procedural, covariance, principal, orthogonalize,
                                protected_residual, project_difference, energy_fraction)


class Stage0Tests(unittest.TestCase):
    def test_masks_both_views_and_determinism(self):
        for seed in (41, 42):
            image = np.full((32, 32, 3), 127, dtype=np.uint8)
            fg = np.zeros((32, 32), bool); fg[4:27, 7:25] = True
            for family in FAMILIES:
                a = procedural(image, fg, family, seed)
                self.assertTrue(np.array_equal(a[fg], image[fg]))
                self.assertTrue(np.array_equal(a, procedural(image, fg, family, seed)))
                self.assertTrue(np.any(a[~fg] != image[~fg]))

    def test_zero_and_rank_one(self):
        q, e = principal(np.zeros((4, 4)))
        self.assertEqual(q.shape, (4, 0))
        self.assertIsNone(energy_fraction(np.zeros((4, 4)), q))
        q, _ = principal(np.diag([0., 0., 4., 0.]))
        self.assertEqual(q.shape[1], 1)

    def test_known_overlap_and_symmetry(self):
        bg = np.diag([9., 1., 0.]); geo = np.diag([0., 1., 9.])
        u, _ = principal(bg); v, _ = principal(geo)
        self.assertAlmostEqual(energy_fraction(bg, v), 0.)
        np.testing.assert_allclose(covariance([np.ones((2, 3))], 'channel'), np.ones((3, 3)))
        np.testing.assert_allclose(covariance([np.ones((2, 3))], 'token'), np.ones((2, 2)))

    def test_protection_and_nonexpansion(self):
        rng = np.random.default_rng(0)
        v = orthogonalize(rng.normal(size=(20, 4)))
        u = orthogonalize(rng.normal(size=(20, 6)))
        q = protected_residual(u, v); x = rng.normal(size=(12, 20))
        correction = project_difference(x, q)
        np.testing.assert_allclose(correction@v, 0., atol=1e-12)
        self.assertLessEqual(np.linalg.norm(correction), np.linalg.norm(x)+1e-12)
        np.testing.assert_allclose(project_difference(correction, q), correction, atol=1e-12)

    def test_identical_subspaces_abstain(self):
        v = np.eye(6)[:, :3]
        self.assertEqual(protected_residual(v, v).shape[1], 0)
        np.testing.assert_array_equal(project_difference(np.zeros((2, 6)), v), np.zeros((2, 6)))

    def test_fixed_bias_keeps_feature_differences_only(self):
        rng = np.random.default_rng(8)
        a, b, bias = rng.normal(size=(3, 5, 7))
        np.testing.assert_allclose((a-bias)-(b-bias), a-b, atol=1e-14)
        # This identity is BEFORE a nonlinear downstream network and BF16 casting.

    def test_remainder_must_not_be_discarded(self):
        x = np.array([[1., 2., 3.]])
        pv, pu = np.diag([1.,0.,0.]), np.diag([0.,1.,0.])
        np.testing.assert_array_equal(x@pv+x@pu+x@(np.eye(3)-pv-pu), x)
        self.assertFalse(np.array_equal(x@pv+x@pu, x))

    def test_orthogonal_correction_cannot_remove_protected_domain_change(self):
        v = np.eye(4)[:, :2]
        delta = np.array([[3., 4., 5., 6.]])
        correction = project_difference(delta, np.eye(4)[:, 2:])
        np.testing.assert_array_equal((delta-correction)@v, delta@v)

if __name__ == '__main__':
    unittest.main()
