import unittest
from dacsc.smolvla_temporal_gate import ConsecutiveConfirmation

class TestConsecutiveConfirmation(unittest.TestCase):
    def test_k1_preserves_raw_decisions(self):
        raw=[False,True,True,False,True,False]
        gate=ConsecutiveConfirmation(1)
        self.assertEqual([gate.step(x) for x in raw],raw)
    def test_k3_confirms_third_and_closes_without_latch(self):
        gate=ConsecutiveConfirmation(3)
        raw=[True,True,False,True,True,True,True,False,True]
        expected=[False,False,False,False,False,True,True,False,False]
        self.assertEqual([gate.step(x) for x in raw],expected)
    def test_no_counter_leak_between_episodes(self):
        gate=ConsecutiveConfirmation(3)
        gate.step(True);gate.step(True);gate.reset()
        self.assertEqual([gate.step(True) for _ in range(3)],[False,False,True])
    def test_disallow_unregistered_k_and_non_boolean_scores(self):
        for k in (0,2,4):
            with self.assertRaises(ValueError):ConsecutiveConfirmation(k)
        with self.assertRaises(TypeError):ConsecutiveConfirmation(3).step(1)

if __name__=='__main__':unittest.main()
