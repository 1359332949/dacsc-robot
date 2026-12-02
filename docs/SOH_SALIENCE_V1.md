# SOH salience Step1A: stopped at baseline replay guard

Status: NOT COMPLETE. No salience training beyond the unweighted replay probe; no closed-loop episodes and no new success-rate comparison.

The server stopped at2026-12-02T19:55:50+08:00. Archived epoch1 and replayed epoch1 differ in a_basis. The guard raised AssertionError rather than proceeding with an unproven single-variable comparison. The exact cause remains under investigation; this does not show that salience weighting works or fails.

Completed: all214source frames,2views,1024patches,4probes/frame. Salience weights are finite with per-view mean1. Min.05733,median.65345,p902.08627,max20.44538. Top103/1024patches carry35.35%mean weight and top205/1024carry52.13%. Concentration is not proof of foreground localization. Frozen backbone hash unchanged.

Uniform-weight check: complete feature loss difference0;input-gradient maximum absolute difference1.8189894035458565e-12.

The initially announced1.5–2.5hour completion estimate no longer applies. A diagnostic is comparing the original cached collector, including native-input checks, with the new replay wrapper. Do not bypass the guard or publish historical28/50as a contemporary matched baseline.

## Recovery

The completed original-collector diagnostic also failed exact historical epoch1 reproduction (all immutable subspace buffers match;learned tensors differ). Its first diagnostic-only reduction over an empty buffer was fixed. No evidence identifies a unique historical random-state or numerical cause. See SOH_SALIENCE_MATCHED_PROTOCOL_V2.md:the repaired study saves a shared initialization and verifies all fresh training streams;it retains historical871 as a fourth contemporary evaluation reference. Failed-v1 artifacts are preserved.
