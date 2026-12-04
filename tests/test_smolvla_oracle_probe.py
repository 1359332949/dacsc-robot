import unittest
import numpy as np
from dacsc.smolvla_oracle_probe import is_arena,orient,TextureChange
from types import SimpleNamespace
from unittest.mock import Mock,patch

class OracleTests(unittest.TestCase):
 def test_semantics_do_not_use_pixel_equality(self):
  for n in ('floor','wall_left_visual','table_visual','table_leg1_visual'):self.assertTrue(is_arena(n))
  for n in ('robot0_link1','cookies_1_g0','akita_black_bowl_1_g0','wooden_cabinet_1_g0','flat_stove_1_base'):self.assertFalse(is_arena(n))
 def test_orientation_roundtrip(self):
  x=np.arange(24).reshape(3,4,2)
  for mode in ('identity','vertical','horizontal','both'):self.assertTrue(np.array_equal(x,orient(orient(x,mode),mode)))
 def test_upload_unwraps_native_model(self):
  native=object();context=SimpleNamespace(gl_ctx=SimpleNamespace(make_current=Mock()),con=object())
  change=TextureChange.__new__(TextureChange);change.sim=SimpleNamespace(model=SimpleNamespace(_model=native),_render_context_offscreen=context)
  with patch('mujoco.mjr_uploadTexture') as upload:
   change._upload(3);upload.assert_called_once_with(native,context.con,3)
  context.gl_ctx.make_current.assert_called_once()

if __name__=='__main__':unittest.main()
