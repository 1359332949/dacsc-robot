# Statefix completed: staged evidence review — 2026-12-02

All50 paired conditions/100episodes completed at2026-12-02T14:56:31+08:00. No further training or target suite evaluation is launched by this review.

## 1. Was the authorized run completed and auditable?

Yes.30epochs,214cached source frames,6420updates,six perturbation modes,seed0;all30epoch snapshots and the final checkpoint retained. Independent audit PASS on50pairs/100episodes and16,292replans.20native prefix-input equality checks passed. All executed file hashes match the current run manifest. Old SOH and spectral basis bytes are unchanged.

## 2. Is the old checkpoint a stable contemporary control here?

Comparing this campaign's oldSOH to the preceding K1 campaign:50/50 initial snapshots and50/50 outcomes match. Entire action hashes match41/50. This supports outcome reproducibility for this particular control cohort,not bitwise whole-trajectory equality or universal repeatability.

## 3. Does statefix improve closed-loop performance?

Old26/50,new28/50,rescue5/harm3,net+2(+4pp).Exact pairedp0.7265625;task-cluster95%CI[-6,+12]pp. Lighting+2,Background+1,Clean0,Sensor-1. It does not establish a reliable overall improvement or solve Sensor. Individual changes in a small development cohort cannot identify their physical cause.

Input normalization should remain correct as a software contract. Promoting the retrained checkpoint as empirically superior is a separate decision requiring stronger evidence.

## 4. Is this a perfectly isolated causal test of normalization?

No. Old source input pixels were not archived. The new214-frame cache matches recorded per-task counts and now has hashes,but historical pixelwise identity is unproven. Small performance differences cannot be attributed exclusively to normalization. The run has no contemporary Frozen arm;historical Frozen numbers must not be used as a new controlled comparison.

For clean attribution,a legacy-loss control retrained from the exact same new214-frame cache and matched initialization/update budget would close this gap. This is a proposed future control,not an experiment started here. Adding more target trials alone does not remove this training-data uncertainty.

## 5. Are all training/deployment consistency issues resolved?

No. The source sensitivity subspace intentionally retained the old state-preprocessing path. The auxiliary Flow loss still evaluates initial Gaussian noise at random intermediate time rather than a teacher-integrated x_t. Both were deliberately held fixed for this test. The first10x7 velocity slice is a surrogate,not full220-step closed-loop supervision. Neither more layers nor explicit language conditioning has been demonstrated necessary by these results.

Before further algorithm changes,decide whether the next goal is causal attribution,repairing the remaining input contract,or measuring a trajectory-consistent objective. Each requires its own fixed comparison. Do not change source data,subspace and Flow sampling together,or call the whole system corrected merely because one input path now matches native inference.

## Decision boundary

Record this as a confirmed preprocessing repair with an inconclusive small positive overall performance signal and a Sensor trade-off. Keep both checkpoints and all negative results. Do not automatically expand to libero_10/Object or claim a performance breakthrough. The next study should be selected by the missing evidence,not by the smallest Dev subset that happens to improve.
