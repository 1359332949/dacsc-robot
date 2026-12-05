import unittest
from dacsc.b0_training_plan import make_plan,validate_plan


class B0PlanTests(unittest.TestCase):
    def test_coverage_balance_and_private_sequences(self):
        rows=make_plan()
        self.assertTrue(validate_plan(rows))
        self.assertEqual(rows,make_plan())
        self.assertEqual(len({s for r in rows for s in r['spec_seeds']}),12840)
        self.assertEqual(len({r['noise_seed'] for r in rows}),6420)

    def test_modified_draw_rejected(self):
        rows=make_plan();rows[0]['frame']+=1
        with self.assertRaises(AssertionError):validate_plan(rows)


if __name__=='__main__':unittest.main()
