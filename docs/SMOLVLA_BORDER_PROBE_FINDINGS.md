# Controlled border-routing first-frame probe: negative result

2026-12-04. **Completed50/50; independent numeric audit PASS. The preregistered spatial candidate fails its continuation condition.** No temporal learner or closed-loop experiment was started.

## What was compared

Native Frozen, zero-strength instrumentation, bounded spatial key bias, equal-mean per-view uniform bias, and a fixed spatial permutation. Same previously accessed Spatial50 Dev first frames and Flow RNG; both views use the same mechanism. No training, new initial states or blind data. See SMOLVLA_BORDER_PROBE_PROTOCOL.md for the sealed definition.

## Results

Positive values below mean lower pooled first-frame distance to the corresponding clean Frozen action. This is **not a success-rate experiment**. XYZ and rotation are separate native action-command components, not measured end-effector displacement.

| Domain | n | Spatial XYZ reduction | Uniform XYZ reduction | Permuted XYZ reduction | Spatial rotation reduction |
|---|---:|---:|---:|---:|---:|
| Lighting | 10 | +1.57% | +14.77% | +6.61% | +7.47% |
| Background | 10 | +1.65% | +5.51% | +7.11% | +4.69% |
| Sensor | 20 | +5.35% | +3.18% | +2.06% | -0.94% |

Clean10 has zero reference error, so percentages would be undefined. Mean XYZ drift from native Frozen:

| Spatial | Uniform | Permuted |
|---:|---:|---:|
| 0.027957 | 0.019316 | 0.022778 |

The spatial arm does not beat either control on Background pooled XYZ and has larger Clean drift than both. The condition fixed before evaluation therefore fails. A positive Sensor XYZ point estimate does not offset this failure; Sensor rotation worsens slightly.

| Subgroup | n | Spatial XYZ | Uniform XYZ | Permuted XYZ |
|---|---:|---:|---:|---:|
| Sensor/fog | 4 | +7.27% | +8.56% | +1.12% |
| Sensor/gaussian_blur | 4 | +8.13% | +3.79% | +0.95% |
| Sensor/glass_blur | 4 | +1.03% | +0.27% | -1.93% |
| Sensor/motion_blur | 4 | +11.56% | +6.62% | +10.35% |
| Sensor/zoom_blur | 4 | +2.52% | +1.63% | +1.44% |
| Background/table_texture | 5 | +14.42% | +18.31% | +14.23% |
| Background/scene_texture | 5 | -15.41% | -11.59% | -2.40% |

## What the two fixed heatmaps do and do not establish

![Both cameras, native image orientation](data/smolvla_border_probe_v1/border_examples.png)

All four views were visually inspected. Suppression is scattered and includes parts of task-object regions; there is no clear object/background boundary. This is qualitative inspection without segmentation labels, not foreground precision/recall. The original task00 table has small dark dots; the task04 scene contains the pebble pattern.

The four cosine medians are0.9851,0.9874,0.9862,0.9882. Large portions of the frame have very similar deep features to the border prototype. The 64-token suppression maxima are0.283,0.204,0.310,0.188. These observations are compatible with a weak/nonselective routing signal; they do not prove a unique causal explanation. Exact diagnostics are in map_diagnostics.json.

Task00 table is a local positive: XYZ distance0.123797→0.092924. Task04 scene changes only0.064398→0.063604. Selecting these examples alone would conceal the worse aggregate scene-texture result and Clean drift.

## Runtime and contracts

| Arm | Median ms | Ratio | Peak allocated MiB |
|---|---:|---:|---:|
| Frozen | 648.62 | 1.0000× | 1206.79 |
| spatial | 672.21 | 1.0364× | 1206.80 |
| uniform | 672.12 | 1.0362× | 1206.80 |
| permuted | 676.88 | 1.0436× | 1206.80 |

Five interleaved CUDA-synchronized rounds on the last fixed Dev scene, one process on native RTX3090 EGL. Includes route computation and diagnostic map transfer. Peak is allocator-tracked allocated tensor memory, not total GPU memory. This is a narrow runtime diagnostic, not a deployment-wide latency guarantee; spatial adds23.59ms here, so the proposed <20ms was not established.

All50 Frozen actions and observed initial snapshots exactly match historical records; all50 zero-strength actions equal native Frozen bitwise. All arms share before/after Flow RNG. Routed arms have encoder2/prefill1/Flow10, and32 prefill plus320 Flow attention calls. Actual visual spans are[0,64) and[64,128); example prefix length149 includes language/state. Native boolean causal/padding masks are retained. Zero strength bypasses the attention replacement.

Parameters, normalization buffers and parameter versions are unchanged. Five focused unit tests pass, including native pixel-shuffle index geometry and forbidden-key masking. Independent NumPy verification recomputes every raw action error and saved-map score/pooling; a separate native grouped-query-attention check is bit exact with zero additive bias. Audit limitations are explicit: this is not a second inference of all50 and provides no semantic ground truth.

## Preserved interruption

After13 completed cases, the strict raw-initial-image hash check stopped task02 Lighting before any arm. An independent fresh reconstruction matched the historical raw and observed snapshots exactly. Original code, manifest and strict checks were kept; only unfinished cases resumed, with no pixel replacement. The failed attempt log and investigation hashes are preserved in summary.json. Original failing pixels were not saved, so their actual difference cannot be reconstructed or called1LSB. All final50 records individually pass the exact historical checks.

## Decision and boundaries

Archive this fixed border-prototype/strength candidate as negative; do not tune it on the same50 or stack temporal/proprioceptive modules onto it. The experiment does not disprove every spatial approach: it tests one bounded heuristic at one sealed strength. It also does not authorize promoting the uniform/permuted controls into new selected policies.

The key missing evidence remains task relevance: looking like the edge does not show that a patch is irrelevant to the requested object. Correct arm kinematics is useful independent execution evidence but cannot prove target identity or task success. See SMOLVLA_BORDER_LITERATURE_NOTES.md for primary-paper corrections and staged questions.

Raw maps, selected images, attempt logs and50 atomic records remain under server runs/smolvla_border_probe_v1. Lightweight delivery includes numeric records, hashes, plots and independent audit; no model weights or raw image cache.

Pre-evaluation source commit: fe4eac6. Manifest SHA256: 6a878bfce49542b0127c3b03177a2f2997d0f5c452fb97c9c653dc922e73c821.
Independent audit SHA256: a63ca169977ffbc4c15956988e9c9fd5b72ae4218ccf09758fad481cc1747e87.
