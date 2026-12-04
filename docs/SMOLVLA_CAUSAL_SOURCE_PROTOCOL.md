# Source-only causal dependence and mediator audit

2026-12-04. Read-only frozen-model diagnosis, not an adaptation method.

## Fixed data and stopping discipline

Experiment1–2: first cached frame of each of ten Spatial init0 tasks, selected
by index before any new model output; existing214-frame cache/receipt hashes
are checked. No trajectory success/length selection, training, Dev50, Blind or
P1 observations. No learned statistic or threshold is fitted in this audit.
Any later fitted method must retain task-LOTO and a separate evaluation.

Both cameras are treated symmetrically:2×64 single-key deletions per frame,
1280 total. Frozen native BF16 H50/E1/Euler10. Same explicit private-generator
seed0 noise, cloned before every Euler integration. Cache only native visual
embeddings; every intervention recomputes full prefix and all Flow steps.
Native/cached/attention-instrumented actions must be bit exact, both visual
encoder calls occur only during capture, all intervention calls have0 vision
encoder calls and1prefill/10Flow. Parameters/buffers/versions stay unchanged.

## Dependence and language probes

Mask one visual KEY at all prefill and Flow attention calls, preserving query
length, positions, padding and all language/state tokens. Do not interpret a
hard internal deletion as natural image occlusion or as correctness ground
truth: it measures model dependence under this intervention.

Record native clipped first7D action change, XYZ/rotation separately; retain
first10 actions. Record all32 prefill language→visual probability maps and
all320 Flow first10-action-query→visual maps. Primary signals are means over
all layers/steps, plus their per-view normalized product. Report every layer
exploratorily without selecting a winner. Per-view Spearman/Top8 overlap,
task-balanced summaries and task-cluster uncertainty; no patch-IID inference.
Top8 chance overlap expectation is8/64. Ties need explicit deterministic
index ordering and constant-input correlation reported as undefined.

Keep the same image/state, change the first occurrence of 'black bowl' to
'object' and separately 'white plate'. Report action and attention changes.
This tests text sensitivity, not semantic understanding; text lengths and
prefix positions can change, so it cannot uniquely identify noun grounding.

## Privileged cross-layer source render pairs (Experiment3)

Separate sealed collection on the same ten source init0 physical states,
with two predeclared KNOWN render-only interventions: table texture, and
table+wall+floor textures. Reuse official asset images
scenes/ph/CliffDesert006_AO_HIRES.png and
scenes/ph/Bricks02_COL_VAR2_6K.png. Upload texture data in the SAME simulator,
with no physical step or model/lighting/camera change. These are known paired
style interventions, not unseen-target or source-free adaptation evidence.

Use actual MuJoCo geometry segmentation, aligned to RGB by a checked render
orientation. Foreground means all non-arena scene geometry (robot, objects,
fixtures), not the instruction's unique target. Arena geometry is floor,
wall_* and table_*; non-geometry pixels are background. Record pixel-equality
maps descriptively but NEVER use equality as semantic foreground truth.
Per-token foreground occupancy is averaged over verified32×32 patches and
native4×4 shuffle groups; majority occupancy>=0.5 is foreground.

Compare Shift with (a) full same-state Clean replacements at post-Connector,
L0 and L3 as exact positive controls; (b) background-only Clean replacement
at those layers; (c) equal-count fixed spatial random replacements at each
layer; (d) post foreground-only Clean replacement; (e) oracle-background key
deletion; (f) wrong-source-task full post replacement. Clean donors are
privileged offline mediator inputs, never a deployable online signal.

Whole-Clean replacements must reproduce Clean actions bit exactly. A partial
swap can create an out-of-distribution hybrid, so its failure does not prove
that all post-Connector routing is impossible. Success also does not prove
task success, target semantics, or a deployable method. Report all tasks and
both known styles without result-driven reruns or tuning. If segmentation,
render alignment or full-swap checks fail, stop that stage and retain evidence.

## Decision boundaries

Technical amendment before any Oracle result: the initial render-alignment
guard stopped at task0. A source-only investigation found that reset's cached
camera observations differed from a new render (main36pixels/max23, wrist2103/
max46); force-updating sensors produced bit-exact RGB alignment without any
physical-state change. Oracle capture therefore refreshes observations using
_get_observations(force_update=True), checks unchanged physics, and records
reset-to-refresh differences. No guard was relaxed, no old cached frame was
edited, and Experiments1–2 remain on their original hash-locked cached frames.
The stopped manifest/log and investigation are retained in the Oracle lineage.

No strong yes/no field-wide theorem is available from these ten frames.
Report dependence alignment, text sensitivity and selective-swap recovery as
separate measurements; do not merge them into a new algorithm's success.
No online weights, proprioceptive observer, gate policy trial or2×2 campaign
automatically follows. Rollback cannot undo already executed physical actions.

Primary-paper definitions were checked in SMOLVLA_BORDER_LITERATURE_NOTES.md:
DTP uses prompt relevance plus action attention; TauPrune updates its scale
online; neither paper establishes this probe's mask as a semantic oracle.
