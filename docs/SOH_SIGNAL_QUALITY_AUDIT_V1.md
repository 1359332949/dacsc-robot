# Read-only source signal/gradient audit — 2026-12-02

No production training logic,model weights,calibration or closed-loop results were changed. The main audit took59.4seconds on the existing3090;an additional source-HF reference check compares initial observations and the complete214-frame source spread. Six fixed source gradient probes are diagnostics,not historical exact-step gradients or population estimates.

## Images/native preprocessing

All214cached Spatial source frames have bit-exact prepared images and masks with versus without `_prepare_batch`. Actual config:VISUAL=IDENTITY,STATE=MEAN_STD,ACTION=MEAN_STD. Image-path numerical divergence is absent for this pinned configuration. Centralizing preprocessing and guarding future configs remains sensible,with double normalization avoided. This must not be presented as another already-observed image corruption bug.

## Identity loss: scalar and gradient evidence

Old training log weighted identity scalar share of total epoch mean:epoch0=3.83%,epoch14=1.41%,epoch29=0.89%. Logs do not store gradients and cannot recover a gradient share.

Using statefix snapshots at end-of-epoch1/15/30 and two fixed last-source-frame probes,measure unmodified feature/action gradients and weighted0.5*identity gradients before clipping. No optimizer is instantiated or stepped. Backbone and repair weights remain unchanged.

| checkpoint | source task0 identity norm share | source task2 identity norm share |
|---|---:|---:|
| epoch1 |0.237%|82.27%|
| epoch15 |0.0275%|1.403%|
| epoch30 |0.108%|0.211%|

The denominator is the sum of the three gradient norms,not the norm of the summed update. Vector alignment is recorded separately;this is not a causal percentage. A large identity gradient can occur on an early probe,but it does not dominate uniformly. The two probes' clean-teacher feature variances are136.11 and149.55. Dividing the current summed identity loss by this variance and averaging two views would shrink its gradient by roughly272–299x at these observations. That is a material objective change,not a harmless formatting correction. The gradient audit does not prescribe whether stronger or weaker identity supervision improves rollout safety.

Clean identity currently supervises Layer12 features,not an additional direct unperturbed-Clean action identity term. The existing action loss nevertheless already uses Clean teacher velocities as targets for perturbed/repaired inputs. Distinguish missing explicit Clean-input action identity from no task supervision.

## hf3: measured shift and interpretation

hf3 is not source-centered,but is divided by per-frame channel std. It is therefore uncentered,not unnormalized. Train and inference use the same definition;the absence of centering alone is not a train/deploy contract violation. hf3 is an input to the repair hypernetwork,not the DeepGate mean/std score;gate acceptance rates alone cannot identify an hf3 effect. Earlier repairs can affect later observations,which is a different indirect feedback path.

Compare10cached Spatial init0 first frames against10already-used Object init0 freshly rendered initial observations,per camera. This is source calibration analysis,not a new target-score test. No actions,rewards or success labels are used for the HF comparison.

| view | Spatial initial scalar mean | Object initial scalar mean | mean-vector shift / initial-source within RMS | Object shift / full214-source within RMS |
|---|---:|---:|---:|---:|
| agentview |1.4729|1.5357|4.27|2.81|
| wrist |1.3980|1.4864|4.25|1.23|

These ratios compare768-dimensional mean-vector distances with within-source RMS distances. They are descriptive effect sizes,not p-values or individual-sample OOD probabilities. Comparing only first frames overstates the wrist shift relative to its normal full-trajectory variability. Natural scene/object/task differences are confounded;this does not establish that hf3 caused any specific harm or that source centering will help. A fixed centering constant can be absorbed into a learned affine layer's bias;per-view/task reference conditioning is a different hypothesis. Changing fingerprint semantics only at inference without compatible training would introduce a new mismatch.

## Synthetic augmentation contract checks

For a constant-white256x256image,Gaussian kernel15/sigma4 with zero padding produces center~1.000,edge~0.553,corner~0.306. The edge darkening is real;the output does not contain an entirely black7pixel-wide frame.

CORRECTION:the earlier manual audit incorrectly used `align_corners=False`;production actually uses `align_corners=True` with a matching linspace[-1,1] grid. The claim of a production coordinate-grid bug is withdrawn. A new test calls the production `generic_perturb` directly,forcing mode4 and zero displacement while recording the actual grid_sample kwargs. It confirms True and a white-input corner1. The corner0.25 result is retained only as an intentionally mismatched negative control. No production augmentation code was changed.

## Source weighting,perturbations and reproducibility

Task2/task5 contribute64/214=29.91% of cached frames versus20% under equal-task weighting. Separate historical source calibration records confirm both tasks failed at220steps. Cached training inputs do not retain terminal labels,so do not equate these historical trajectories pixelwise with the cache. Also,terminal failure does not invalidate every earlier clean visual feature. The sampler truncates to32frames,so32 alone does not prove failure;success after the32nd sampled frame is possible.

Two independently uniform six-mode draws have mismatch probability5/6. This is an expectation,not a logged83.3% empirical rate. Different modes do not establish that one camera is clean;whether heterogeneous modes weaken severe bilateral supervision remains an ablation question.

Statefix final214loss values span0.038932–1.414727,ratio36.34. Different source poses,corruptions,noise and times have different difficulty;this ratio alone does not prove unstable optimization. Gradient accumulation changes batch/update/exposure budgets and must not be added as a nominally neutral repair.

`seed_torch` does not seed Python random,but `setup_case` explicitly seeds it from the environment spec,and the source cache preserves/restores that RNG state. Thus shuffle depends implicitly on environment calls;it is not proven unseeded nondeterminism. Explicit RNG separation would improve the contract but alter the existing training sequence.

## Priority by evidence

1. Preserve corrected training state normalization. The retained subspace state path still bypasses it;repairing that path alone is a defensible next contract comparison,using the same saved214inputs and leaving Flow sampling unchanged.
2. Teacher-integrated x_t versus initial Gaussian at intermediate t is a separate surrogate-objective comparison. Do not combine it with subspace changes and call that one variable.
3. Gaussian zero-padding edge darkening is measured. The claimed mode4 grid bug was an audit error and is withdrawn;no grid correction is warranted in production.
4. hf3 centering,identity weighting/Clean action identity,task weighting,bilateral-mode scheduling and gradient accumulation remain design hypotheses. No automatic winner or promised success gain is inferred from this audit.

No new training or scored rollout was started.
