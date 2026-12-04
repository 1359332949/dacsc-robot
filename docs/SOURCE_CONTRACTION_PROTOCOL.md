# Source finite intervention v1 (sealed before candidate outcomes)

Scope: source init0 only; no Dev50, init1/2, Blind, training or backward.
Existing 20 texture pairs are known-style source-state diagnostics. They are not
unseen-style evidence. Offline action retention is not correctness or success.

Corrections to expert interpretation: principal angles index whole subspace
angles, not individual eigenvectors. Small trace mass is not numerical zero.
Raw gradient capture after nonorthogonal transport does not locate residual
energy in low-covariance directions. Equal trace-normalized XYZ/rotation sum
is an explicit equal-component choice. Its tail is not certified nuisance.

Fixed candidate: post Connector only, 64x960 per view; both views identically
handled with separate source statistics. Use coherent G (normalized common
channel perturbations); equal sum of individually trace-normalized whitened
XYZ and rotation metrics. Nonpositive component trace aborts fit. Double
precision fit, smooth w=lambda_mean/(lambda+lambda_mean). No rank cutoff.
For row features y=x-mu, residual R=Sigma^-1/2 U diag(w) U^T Sigma^1/2.
Whole-frame score per view is RMS(y Sigma^-1/2). For held task t, all Sigma,
mu, G exclude t. Radius is maximum over every frame of each inner held task j,
scored with statistics excluding BOTH t and j. No outcome-fit radius.
If score<=radius return original BF16 tensor, without roundtrip/cast.
Otherwise alpha=.5*(1-radius/score), output x-alpha*yR rounded to native dtype.
Maximum strength .5; no sweep. This contracts centered Mahalanobis norm before
rounding, but does not guarantee Euclidean contraction or finite action safety.
Report Euclidean operator behavior. Global/frame gate is not per-token repair.

Fixed action-unaware control: identical outer covariance, mean, score/radius,
alpha, and output dtype; replace R with channel-diagonal shrink weights
median(diag Sigma)/(diag Sigma+median(diag Sigma)). This comparison changes
metric orientation and spectral gains jointly, not a pure causal G ablation.

Stage checks: (1) algebra, exact dead-zone identity, PSD and finite fits;
(2) all214 held-task source frames: native BF16 outputs and first-executed7D
XYZ/rotation drift; (3) existing20 known-style raw image pairs, reconstruct
native state/language using source init0 setup, demand bitwise original Clean
and Shift action replay before evaluation; no clean donor/mask in candidate;
report continuous high-to-low whitened shift energy (not nuisance labels);
(4) source init0 black bowl position offsets x/y +/-10mm, unchanged other
qpos/qvel/controller and refreshed sensor observations, no sim steps; reject
changes in contact identities or extra penetration>1mm before inference.
Compare candidate-vs-native displacement response cosine/amplitude, separately
XYZ and rotation, with zero native responses undefined, never counted as pass.
These are controlled counterfactuals, not fresh initial-state generalization.

Retention gate: all214 Clean native first actions exactly retained; every valid
nonzero XYZ geometry response cosine>0.99 and amplitude in[.99,1.01]. Known-style
gate: positive pooled XYZ error reduction against Shift and superior paired
mean reduction to control, with task-cluster 95% bootstrap CI lower bound>0
(10000 draws private seed20261204; both styles in same cluster). Also report
rotation and all negatives. Insufficient/undefined geometry cannot pass gate.
Any failure rejects only this candidate/protocol. No Dev/closed-loop launch.
