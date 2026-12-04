import unittest
import numpy as np
from dacsc.pixel_canon_probe import raw_foreground,calibrate,transform,distances,ARMS

class PixelTest(unittest.TestCase):
 def raw(self,value):
  image=np.full((8,8,3),value,dtype=np.uint8);mask=np.zeros((8,8),dtype=bool);mask[:2,:2]=True
  return dict(agentview_image=image.copy(),robot0_eye_in_hand_image=image.copy(),fg_view0=mask.copy(),fg_view1=mask.copy())
 def test_orientation(self):
  r=self.raw(10);m=raw_foreground(r,0)
  self.assertTrue(m[-1,-1]);self.assertFalse(m[0,0])
 def test_loto_and_unsupported(self):
  raws={0:self.raw(5),1:self.raw(10),2:self.raw(20)};a=calibrate(raws,0)
  raws[0]=self.raw(255);b=calibrate(raws,0)
  for x,y in zip(a,b):
   np.testing.assert_array_equal(x['color'],[15,15,15]);np.testing.assert_array_equal(x['template'],y['template'])
   self.assertEqual(x['training_tasks'],[1,2]);self.assertTrue(x['unsupported'][-1,-1])
 def test_foreground_exact_all_arms(self):
  r={t:self.raw(10+t*30) for t in range(3)};f=calibrate(r,0)[0];x=np.arange(8*8*3,dtype=np.uint8).reshape(8,8,3);m=raw_foreground(r[0],0)
  for arm in (*ARMS,'pixel_bg_oracle_same_state'):
   y=transform(x,m,f,arm,oracle=x)
   self.assertTrue(np.array_equal(y[m],x[m]));self.assertEqual(y.dtype,np.uint8)
 def test_oracle_exact_when_foreground_equal(self):
  r={t:self.raw(t*10) for t in range(3)};f=calibrate(r,0)[0];x=r[0]['agentview_image'];m=raw_foreground(r[0],0)
  clean=x.copy();clean[~m]=230
  self.assertTrue(np.array_equal(transform(x,m,f,'pixel_bg_oracle_same_state',clean),clean))
 def test_distance_dtype_alignment(self):
  a=np.array([[.12345679,.23456789,.34567891,0,0,0,0]],dtype=np.float32);b=np.zeros_like(a)
  self.assertEqual(distances(a,b),distances(a.astype(float),b.astype(float)))

if __name__=='__main__':unittest.main()
