import unittest
from types import SimpleNamespace
import numpy as np
from dacsc.exposure_capture import NativeExposureCapture,foreground_from_segmentation


class FakeState:
    def flatten(self):return np.array([0.,1.])


class FakeSim:
    def __init__(self):
        self.data=SimpleNamespace(qpos=np.array([1.]),qvel=np.array([0.]))
        self.model=SimpleNamespace(ngeom=2,geom_id2name=lambda i:('table_a','robot_arm')[i])
        self._render_context_offscreen=SimpleNamespace(scn=SimpleNamespace(flags=np.zeros(3,dtype=int)))
        y,x=np.mgrid[:256,:256]
        self.rgb=np.stack([x%251,y%251,(x+y)%251],-1).astype(np.uint8)
        self.seg=np.zeros((256,256,2),dtype=int);self.seg[...,0]=5;self.seg[60:190,70:180,1]=1
        self.mutate=False;self.dirty_rgb=False
        self.rgb_calls=0
    def get_state(self):return FakeState()
    def render(self,width=None,height=None,*,camera_name=None,depth=False,mode='offscreen',device_id=-1,segmentation=False):
        if segmentation:
            if self.mutate:self.data.qpos[0]+=1
            if self.dirty_rgb:self.rgb[0,0,0]+=1
            return self.seg.copy()
        self.rgb_calls+=1
        return self.rgb


class FakeSegmenter:
    def __init__(self,sim):self.sim=sim
    def capture(self,sim,context):
        if sim.mutate:sim.data.qpos[0]+=1
        if sim.dirty_rgb:sim.rgb[0,0,0]+=1
        return sim.seg.copy()
    def close(self):pass


def capture_scope():return NativeExposureCapture(FakeSim,5,segmenter_factory=FakeSegmenter)


class ExposureTests(unittest.TestCase):
    def test_native_pixels_and_oriented_mask(self):
        sim=FakeSim();original=FakeSim.render
        with capture_scope() as cap:
            rgb=sim.render(width=256,height=256,camera_name='agentview')
            np.testing.assert_array_equal(rgb,sim.rgb)
            r,mode,mask=cap.match(sim,'agentview',rgb[::-1,::-1])
            self.assertEqual(mode,'both');np.testing.assert_array_equal(mask,sim.seg[::-1,::-1,1]==1)
            self.assertEqual(cap.calls,1)
            self.assertEqual(sim.rgb_calls,1) # never re-render native RGB for the sidecar
        self.assertIs(FakeSim.render,original)

    def test_state_mutation_stops_and_restores_patch(self):
        sim=FakeSim();sim.mutate=True;original=FakeSim.render
        with self.assertRaisesRegex(RuntimeError,'physics'):
            with capture_scope():sim.render(width=256,height=256,camera_name='agentview')
        self.assertIs(FakeSim.render,original)

    def test_rgb_change_stops(self):
        sim=FakeSim();sim.dirty_rgb=True
        with self.assertRaisesRegex(RuntimeError,'RGB'):
            with capture_scope():sim.render(width=256,height=256,camera_name='agentview')

    def test_missing_record_and_shape_rejected(self):
        sim=FakeSim()
        with capture_scope() as cap:
            with self.assertRaisesRegex(RuntimeError,'no exact'):cap.match(sim,'agentview',sim.rgb)
        with self.assertRaises(ValueError):foreground_from_segmentation(np.zeros((4,4)),['floor'],5)


if __name__=='__main__':unittest.main()
