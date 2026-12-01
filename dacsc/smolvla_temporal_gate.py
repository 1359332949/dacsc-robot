"""Source-only consecutive confirmation, no latch and no extra vision pass.

K1 exactly preserves the original SOH decision. K3 requires three consecutive
raw score exceedances; a single non-exceedance resets the counter and closes
immediately. This delays Sensor repair at step0 by two replans, by design.
"""
import numpy as np
from dacsc.smolvla_soh import SmolVLASOHAdapter

class ConsecutiveConfirmation:
    def __init__(self,k):
        if k not in (1,3):raise ValueError('Only preregistered K1/K3 allowed')
        self.k=k;self.streak=0
    def step(self,exceeded):
        if type(exceeded) is not bool:raise TypeError('raw decision must be bool')
        self.streak=self.streak+1 if exceeded else 0
        return exceeded and self.streak>=self.k
    def reset(self):self.streak=0

class SmolVLATemporalSOH(SmolVLASOHAdapter):
    implementation_id='soh_consecutive_confirmation_k1_k3_v1'
    def __init__(self,*args,k=1,**kwargs):
        if kwargs.get('decision_override') is not None:raise ValueError('No decision override in temporal gate')
        if kwargs.get('ema_beta',0.)!=0.:raise ValueError('Frozen no-EMA protocol required')
        kwargs['ema_beta']=0.
        self.confirmation=ConsecutiveConfirmation(k)
        self.raw_exceeded=None;self.confirmed=None
        super().__init__(*args,**kwargs)
    def reset_episode(self):
        super().reset_episode();self.confirmation.reset()
    def _pass1_probe(self,images):
        selected,raw=super()._pass1_probe(images)
        score=float(np.mean([float(raw[12,v]['normalized_mean']) for v in range(2)]))
        self.raw_exceeded=bool(score>self.threshold)
        self.confirmed=self.confirmation.step(self.raw_exceeded)
        # Keep K1's original source decision path unchanged. For K3 the native
        # bool override selects cached/raw versus repaired features, then end()
        # records that it was a source-derived temporal decision, not a force.
        self.decision_override=None if self.confirmation.k==1 else self.confirmed
        return selected,raw
    def end(self):
        row=super().end()
        assert row['accepted']==self.confirmed
        assert row['score']>row['threshold'] if self.raw_exceeded else row['score']<=row['threshold']
        row.update(decision_rule='source_consecutive',confirmation_k=self.confirmation.k,
                   raw_exceeded=self.raw_exceeded,exceedance_streak=self.confirmation.streak)
        return row
    def close(self):
        super().close();self.confirmation.reset()
