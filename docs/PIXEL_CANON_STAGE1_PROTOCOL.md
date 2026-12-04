# Pixel canonicalization source stage1: fixed diagnostic before model download

Scope: ten existing source task init0 refreshed image pairs, table/scene known
styles, both views, seed0 fixed native noise. No Dev50/init1/init2/Blind/P1,
no training/backward, no new model/dependency download. Frozen SmolVLA native
BF16 H50/E1/Euler10. New transforms act only on uint8 RGB before actor input.

This is PRIVILEGED-MASK / NO-HELD-CLEAN-DONOR evaluation, not a nonprivileged
method. MuJoCo foreground includes robots, objects and fixtures, not only target.
Finite candidate comparisons are not a mathematical upper bound or proof that
all latent/input-space methods fail. Preserving foreground pixels cannot
ensure preserved actions through a nonlinear global vision model.

Before outcome evaluation seal code, original Oracle manifest/task/raw hashes,
parameter hash and runtime versions. Native Clean and Shift first10 actions
must reproduce sealed Oracle bitwise, full sim/camera/light state hash identical.
Current raw sensor RGB is stale after reset: force-refresh native observations
for state/language, then use immutable exact saved uint8 images; no sim.forward
before the Oracle replay. Original mask is in actor-rotated180 coordinates;
flip it180 back to raw RGB coordinates before every pixel operation. Never
interpolate/rescale the mask. Assert both cameras' foreground pixels exact.

Source assets: first Clean images of the OTHER NINE TASKS only, separately per
view. Median RGB pools their background pixels uniformly (not equal-task area
weighting). Template is per-coordinate/channel median over only background
observations in the nine tasks. Where all nine are foreground, fill with the
same LOTO global median RGB; export unsupported coverage explicitly. This is
not a hidden held-task donor fallback. Fitted statistics may never use held
Clean pixels, masks or actions; held mask is privileged inference input only.

Four fixed pixel arms on each Shift:
1. pixel_bg_flat_loto: replace background with rounded/clipped LOTO median RGB.
2. pixel_bg_shadow_loto: gamma=.3; bilateralFilter(RGB,d17,sigmaColor32,
   sigmaSpace8), replacement=LOTO median+.3*(low-current_background_mean(low)).
   OpenCV handles RGB channel distances directly; no BGR color conversion.
3. pixel_bg_template_loto: LOTO masked coordinate median template.
4. pixel_bg_black: set background to zero; negative control, not a candidate.
No alpha sweep, branch by style, new dead-zone gate or fitted strength.

Run ALL FOUR identically on each of ten Clean images to expose forced-transform
side effects. This is unconditional safety stress, not proof a future gate can
identify Clean. No safety threshold is silently invented or tuned afterward.

Additional positive control pixel_bg_oracle_same_state: current-state Clean
background donor with the same privileged mask; NOT a candidate, never included
in model selection. If shifted foreground pixels equal Clean, full pixel and
action outputs must equal Clean exactly. Otherwise report residual foreground
pixel changes; do not demand an impossible exact positive from mixed edge pixels.

Record first10 and full50x7 outputs, transform hashes, per-view foreground
identity, pixel change fractions, all source fit tasks/coverage, parameter/buffer/
version and per-call global Torch/CUDA RNG/noise guards. Same mechanism both views.
Canonical action distances ALWAYS float64 on both arms. XYZ and rotation separate;
commands are not observed physical motions, action closeness is not task success.

Report ratio-of-summed first-action L2 errors: recovery=1-sum(arm_error)/sum(Shift_error).
10,000 task-cluster bootstrap private seed20261204; table+scene travel together.
Report each style and pooled, all per-pair gains/harms, Clean drift and exactness.
Recompute historical L0_bg_swap in float64 for comparable reference; original
~50.7% figure is a different privileged latent-donor control, not a required
ceiling or an identical intervention.

Literal exploratory screening line per candidate (three prespecified candidates):
pooled XYZ recovery>=50%, rotation recovery>0%, XYZ advantage over black>0pp.
Also report pointwise95% CIs for rotation/black advantage separately; do not
mislabel point estimates as significant or hide three-way selection. CIs are
conditional on fixed source assets, not refitting/generalization guarantees.
Passing the screen only motivates source-only mask feasibility work; it neither
validates G-Cano nor authorizes unseen evaluation. Failing all candidates stops
this stage without broader impossibility claims. No automatic model download
in this stage; all numbers and Clean effects are delivered first.

Deferred proposal premises remain unproven: depth is not guaranteed invariant
to RGB domain shifts; table and wall are not one 3D plane; moving wrist changes
scene geometry; masked spectra mix pose/occlusion/window edges with degradation;
zero-phase filtering can ring/change boundaries; Lab conversion/clipping need
not preserve color semantics; source dead zones do not guarantee all Clean
frames identity (see prior source contraction failure). 2-3ms and <5% latency
are measurements to establish, not accepted facts. No claims about SALT/WACO/
Homeward superiority or universal latent-space failure are made here.
