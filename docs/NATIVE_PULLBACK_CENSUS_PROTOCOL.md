# Native-action source pullback census: descriptive measurement only

2026-12-04. No AMEB filter, repair formula, calibration sweep or new policy.
All214 immutable SmolVLA Spatial init0 Clean cached frames, ten tasks, both
cameras. No new render, post-reset action, Dev50, P1 or Blind observation.

## Mandatory native-primal gate

Measure first executed clipped native action, H50/E1/Euler10, fixed explicit
private CPU-seed0 noise cloned on each call. Unpad and output-unnormalize through
the original policy. The differentiable sampler uses only out-of-place Euler
addition; the identical output-unnormalizer body runs without its no_grad
decorator. Otherwise the final executed output loses its gradient graph.
No Flow-velocity surrogate or feature fallback is allowed.

Preflight first and last source frame of task0; then repeat primal comparisons
on EVERY frame before recording gradients: unnormalized50×7 action sequence,
normalized50×32 latent output, and both cameras' feature tensors at L0/L3/post
must equal native bitwise. Count2encoders/1prefill/10Flow per sampler invocation
(native and differentiable passes are separate invocations). Parameters,
registered buffers, versions and global Torch/CUDA RNG stay unchanged.

L0 is the vision embedding sequence AFTER patch and position embedding, not
the4D patch-convolution tensor. L3 is encoder.layers[2] output. Post is the
connector output before native sqrt(width) prefix scaling. Discover shapes;
preserve every token and channel. Create gradient leaves at L0 only; L3 and
post remain connected intermediates, so all three cuts share one forward tape.

## Output and metric definitions

Differentiate six coordinate outputs separately with reverse-mode autograd,
not Hutchinson/random directions. Record all clipping boundary/saturation
information. XYZ command derivatives are scaled by0.05metres; rotation-vector
command derivatives by0.5radians, after verifying the native OSC_POSE config.
These are commanded deltas, not measured arm movement or SO(3) task accuracy.
No scalar weighting combines translation, rotation or gripper; gripper is
excluded. Gradients follow native BF16 backward arithmetic and are accumulated
in float64; finite perturbation safety is not implied.

For each cut/view/component, record BOTH literal definitions:

    Gdiag = mean_frames sum_axes mean_tokens outer(J_i,J_i)
    Gcoh  = mean_frames sum_axes outer(mean_tokens J_i,mean_tokens J_i)

Gcoh includes cross-token terms, scaled by1/N². The derivative of an actual
shared channel shift uses sum_i J_i and hence has Gram N² Gcoh. Report this
scale explicitly; do not compare absolute normalized coherent traces across
cuts with different N as though their intervention strengths were identical.
These remain per-camera blocks; cross-camera terms are not measured.

## Source statistics and ten task-LOTO analysis

Every frame has equal weight; tokens have equal weight within each cut.
Frame counts differ by task and are reported without outcome selection.
Save per-task/view raw first, second and fourth feature moments and component
gradient Gramians. Each target fold excludes that task from BOTH Sigma and G.
Compute empirical covariance plus the exact Ledoit-Wolf isotropic shrinkage
formula from aggregated moments. Its patch-IID optimality is not asserted for
correlated trajectory/image samples. Non-SPD/nonfinite cases fail explicitly;
no silent regularizer or eigenvalue floor is added to rescue a result.

For L0/L3/post, two views, XYZ/rotation, diagonal/coherent and ten folds,
report240 full spectra of Sigma^.5 G Sigma^.5. No adapter or rank is selected.
Also retain the raw G and Sigma spectra as descriptive baselines; concentration
of their product must not be attributed entirely to action-specific structure.
Top10% and15% ranks are predeclared descriptive summaries. Also report trace,
effective/numerical ranks, eigenvalue gaps and per-fold sample counts.
Numerical rank uses a float64 congruence-roundoff scale
eps64*D*max(max_abs_eigenvalue, ||Sigma||2*||G||F). Signed eigenvalues are saved;
only negatives within this bound contribute zero to descriptive energy sums.
No positive eigenvalue floor or model regularizer is introduced.

Transport a top subspace to the original feature coordinates with
B=Sigma^.5 U, then Euclidean QR before cross-fold principal-angle comparison.
Do not compare independently whitened U matrices directly. Pairwise fold
cosines are descriptive: fit pools overlap, so the45pairs are not independent
validation samples. Add held-task raw gradient-energy capture of each fitted
subspace, with dimension/D as a geometric random-subspace expectation only.
Retain the training-side capture in the same original-coordinate metric;
weighted training eigenvalue mass and unweighted held energy are different
quantities and cannot be subtracted to claim a generalization gap.

Per-frame coherent matrices have rank<=3. A fold therefore has structural
rank<=min(D,3*training_frames); shrinkage of Sigma does not remove this bound.
Low rank from finite frames is not evidence of causal/nuisance separation.
Small derivatives are local output sensitivities, not semantic nullspaces.
One fixed noise realization also does not estimate expectation over all z0.

## Execution and interpretation

Four independent batch1 workers, task_id%4, on the current RTX3090. No batched
sampling that could change native floating-point output. Atomic per-task
statistical archives, append-only frame checks, source/code/model hashes and
worker completion receipts. Preserve partial failures and never substitute
already available single-Flow historical bases.

The initial no_grad endpoint failure and its correction are archived as
preflight engineering evidence. A weak/unstable spectrum can reject support
for a particular fixed-subspace design; it cannot prove that every method
using source derivatives/covariance is impossible. A concentrated/stable
spectrum can reflect readout architecture or shared scenes, not nuisance
separation. No follow-up repair, full-success claim or blind test auto-starts.
