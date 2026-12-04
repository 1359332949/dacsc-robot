import copy,unittest
from dacsc.lighting_replay_guard import initial_replay_qualification

class ReplayGuardTests(unittest.TestCase):
    def fixture(self):
        snap=dict(sim='S',eef='E',quat='Q',gripper='G',agent='CANON',wrist='W')
        hist=dict(start=dict(snap),observed_start=dict(snap),trace=[dict(render_state='R')],rounding_events=[dict(step=0,view='agentview_image',pixels=4,max_lsb=1,physical_hash='S',render_hash='R',native_sha256='NATIVE',canonical_sha256='CANON')])
        return snap,hist
    def test_exact(self):
        s,h=self.fixture();self.assertTrue(initial_replay_qualification(s,'R',h)['pixels_exact'])
    def test_legacy_proof_without_pixel_edit(self):
        s,h=self.fixture();s['agent']='NATIVE';before=copy.deepcopy((s,h))
        q=initial_replay_qualification(s,'R',h)
        self.assertFalse(q['pixels_exact']);self.assertTrue(q['native_pixels_unchanged']);self.assertEqual((s,h),before)
    def test_physical_and_render_are_never_relaxed(self):
        for field in ('sim','eef','quat','gripper'):
            s,h=self.fixture();s[field]='changed'
            with self.assertRaises(AssertionError):initial_replay_qualification(s,'R',h)
        s,h=self.fixture()
        with self.assertRaises(AssertionError):initial_replay_qualification(s,'other-render',h)
    def test_unknown_pixels_and_missing_camera_evidence_rejected(self):
        for field in ('agent','wrist'):
            s,h=self.fixture();s[field]='unknown'
            with self.assertRaises(AssertionError):initial_replay_qualification(s,'R',h)
    def test_bounds_and_hash_provenance_enforced(self):
        for key,value in [('pixels',65),('max_lsb',2),('physical_hash','bad'),('render_hash','bad'),('canonical_sha256','bad'),('step',1)]:
            s,h=self.fixture();s['agent']='NATIVE';h['rounding_events'][0][key]=value
            with self.assertRaises(AssertionError):initial_replay_qualification(s,'R',h)
if __name__=='__main__':unittest.main()
