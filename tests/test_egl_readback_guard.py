import unittest
import numpy as np
from dacsc.egl_readback_guard import rgb_stats,visible_effect,check_clean


class ReadbackTests(unittest.TestCase):
    def setUp(self):self.x=np.zeros((256,256,3),np.uint8)
    def test_single_pixel_lsb_is_not_a_visible_material_effect(self):
        y=self.x.copy();y[3,7,1]=1
        self.assertTrue(rgb_stats(self.x,y)['accepted']);self.assertFalse(visible_effect(y,self.x))
        events=[];check_clean([self.x,self.x],[self.x,y],dict(task=5,frame=1),events)
        self.assertEqual(len(events),1);self.assertEqual(events[0]['pixels'],[dict(y=3,x=7,rgb_before=[0,0,0],rgb_after=[0,1,0])])
    def test_both_limits_inclusive_and_not_unsigned_wrap(self):
        y=self.x.copy();y[0,:16,0]=1;self.assertTrue(rgb_stats(self.x,y)['accepted'])
        y[0,16,0]=1;self.assertFalse(rgb_stats(self.x,y)['accepted']);self.assertTrue(visible_effect(y,self.x))
        y=self.x.copy();y[0,0,0]=2;self.assertFalse(rgb_stats(self.x,y)['accepted'])
        y[0,0,0]=255;self.assertEqual(rgb_stats(self.x,y)['max_abs_diff'],255)
    def test_exact_images_have_no_jitter_events_or_pixel_mutation(self):
        events=[];check_clean([self.x,self.x],[self.x.copy(),self.x.copy()],dict(task=0),events)
        self.assertEqual(events,[]);self.assertTrue(np.array_equal(self.x,np.zeros_like(self.x)))
    def test_excess_readback_is_a_hard_failure(self):
        y=self.x.copy();y[0,0,0]=2
        with self.assertRaises(RuntimeError):check_clean([self.x,self.x],[self.x,y],dict(task=0),[])

if __name__=='__main__':unittest.main()
