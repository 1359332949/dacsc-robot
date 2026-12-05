import unittest
import torch
from dacsc.post_action_tape import NativePostCache,batch_digest,tensor_digest,cached_native_action


class NoForwardPolicy:
    def reset(self):raise RuntimeError('binding should reject before native forward')


class PostCacheBindingTests(unittest.TestCase):
    def setUp(self):
        self.batch={'observation.state':torch.zeros(1,8),'task':'source'}
        self.noise=torch.zeros(1,50,32)
        self.cache=NativePostCache(batch_digest(self.batch),tensor_digest(self.noise),[],[],self.noise,torch.zeros(1,50,7))

    def test_other_frame_rejected_before_forward(self):
        other=dict(self.batch);other['observation.state']=torch.ones(1,8)
        with self.assertRaisesRegex(AssertionError,'batch mismatch'):
            cached_native_action(NoForwardPolicy(),other,self.cache,self.noise)

    def test_other_noise_rejected_before_forward(self):
        with self.assertRaisesRegex(AssertionError,'noise mismatch'):
            cached_native_action(NoForwardPolicy(),self.batch,self.cache,self.noise+1)


if __name__=='__main__':unittest.main()
