import unittest
import numpy as np
from dacsc.smolvla_oracle_probe import is_arena,orient

class OracleTests(unittest.TestCase):
 def test_semantics_do_not_use_pixel_equality(self):
  for n in ('floor','wall_left_visual','table_visual','table_leg1_visual'):self.assertTrue(is_arena(n))
  for n in ('robot0_link1','cookies_1_g0','akita_black_bowl_1_g0','wooden_cabinet_1_g0','flat_stove_1_base'):self.assertFalse(is_arena(n))
 def test_orientation_roundtrip(self):
  x=np.arange(24).reshape(3,4,2)
  for mode in ('identity','vertical','horizontal','both'):self.assertTrue(np.array_equal(x,orient(orient(x,mode),mode)))

if __name__=='__main__':unittest.main()
