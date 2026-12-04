# Border routing: sealed first-frame development probe

2026-12-04. Hypothesis only: border-similar visual tokens may distract action
generation. Image borders can contain task objects; no foreground guarantee.

Scope: existing Spatial50 Dev first observations, unchanged physical/rendered
state and Flow RNG. No environment action, training, novel initial state,
Blind/P1 access, temporal weights or proprioceptive observer.

Five arms, one fixed strength: Frozen; zero-strength instrumentation; spatial;
same-view uniform attenuation; fixed spatial permutation. Strength = ln(2),
maximum visual-key attention multiplier reduction to one half before softmax.
This is not a hard token deletion. No sweep or best-arm selection.

For each view independently, normalize Layer12 patch vectors, average the full
one-patch perimeter then normalize the prototype. Exclude927 only from border
reference construction, not from image features or attention. Its register
status is unproven. Let c be cosine similarity, m the per-image median;
w=clip((c-m)/max(1-m,1e-6),0,1). Degenerate zero prototype gives zero weights.
Use native pixel shuffle to average constituent weights per connector token.
The connector has no attention; add -ln(2)*w to visual-key logits in native
eager VLM attention, both prefill and every Euler step. Preserve boolean
causal/padding masks, position indices, special/language/state tokens.

Controls: uniform uses the per-view mean weight; permutation uses a private
CPU generator seed20261204 and preserves its histogram. Both cameras use the
same mechanism. No task/domain label determines routing.

Before results: unit checks for degeneracy, native shuffle geometry, padding
and causal masks, control strength, RNG preservation. Every case must match
historical initial raw/observed hashes, Frozen action and initial RNG.
Zero strength bypasses attention replacement and must be action bit exact.
Native encoder2/prefill1/Flow10; both attention phases must be reached; model,
normalization and parameter versions remain unchanged. RTX3090 NVIDIA EGL.

Report all50 and four domains plus five Sensor families, pooled XYZ/rotation
distance to clean Frozen reference. Clean is reported as absolute action drift
because its denominator is zero. These are diagnostic errors, not success
rates. Fixed visual examples t00_table_texture_i1 and t04_scene_texture_i1,
both cameras, native180-degree image orientation, shared [0,1] weight scale.
No segmentation ground truth, so visual localization is qualitative only.
Latency: five interleaved CUDA synchronized end-to-end rounds on final case,
including route compute, medians/ratios/peak allocated memory; no preset20ms.

Precondition for pursuing this exact routing: spatial must outperform both
uniform and permuted controls on Background pooled XYZ and not increase Clean
drift beyond both controls. Failure ends this candidate without tuning it on
the same50. No closed-loop autostart regardless of probe result.

Literature boundaries: online evidence can be informative without guaranteeing
task correctness. Kinematic consistency can certify execution consistency,
not that the correct object was targeted. Border similarity is a new heuristic,
not a theorem inherited from pruning or test-time learning papers.
