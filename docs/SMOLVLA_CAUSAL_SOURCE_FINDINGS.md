# Source-state audit: dependence, language sensitivity and privileged recovery

2026-12-04. **Completed:10 source frames,1280 binocular single-key interventions,20 same-state known-style pairs,60 full-Clean positive controls. Both independent numeric audits PASS.** No training or new policy rollout. No Dev50 observations, Blind/P1 initial states or outcome-based selection were used.

## Main decision

The proposed binary diagnosis is not supported. Post-Connector visual information is recoverable under a privileged same-state donor; moderate attention/dependence association exists, but fixed-position preference prevents calling it an accurate semantic task map. Partial recovery and deployable relevance estimation remain different problems. No online weights, new router, gate-policy rollout or2×2 campaign was automatically started.

## Experiment1–2: native dependence and language

The first source-cache frame per task is hash-locked. Both views are measured equally,64 keys each. Every deletion masks that KEY in every prefix/Flow attention call without removing query positions. Visual encoding is cached only after an exact native pass; prefix and all10 Euler steps rerun for every intervention. A private CPU-seed0 z0 is cloned before every call, because native Euler integration mutates its input in place.

Primary means include all32 layers and all10 Flow steps; Flow queries cover the first10 predicted actions. The criterion is the clipped first executed native7D action, reported as XYZ/rotation/action7 command distance, not physical displacement or correctness.

| Signal | Task-balanced XYZ Spearman | Task-bootstrap95% interval | Top8 overlap | Random expectation |
|---|---:|---|---:|---:|
| action | 0.2673 | [0.2025,0.3242] | 44.38% |12.50% |
| language | 0.1505 | [0.0858,0.2125] | 26.25% |12.50% |
| intersection | 0.2395 | [0.1716,0.3036] | 36.25% |12.50% |

These are descriptive task-cluster intervals over10 source tasks, not1280 independent samples. No layer was selected as a winning method; all32 exploratory layer summaries and every per-view result are retained in summary.json.

Both action and language attention have their mean-map maximum at coarse token63 in20/20 views. This is a fixed bottom-right group containing16 fine patches, not proof of a register token. Mean within-view top1 mass is4.55% for action,12.07% for language and28.20% for their normalized product. Deletion XYZ dependence peaks at63 in only8/20 views. Thus attention contains partial dependence information but neither its maximum nor its product is a foreground-grounding certificate; multiplying signals amplifies their shared positional preference.

### Text intervention

| Text change | Mean XYZ change | Mean rotation change | Unchanged first actions | Same token count |
|---|---:|---:|---:|---:|
| black bowl → object | 0.156635 | 0.016227 | 0/10 | 0/10 |
| black bowl → white plate | 0.059471 | 0.008785 | 0/10 | 10/10 |

A posthoc tokenizer-only check used the same cached native processor/tokenizer; no additional model forward or target data. Erasure shortens every input by1 token and therefore has a position/length confound. Replacement preserves token count in all10 tasks and changes every first action, supporting sensitivity to text content under fixed image/state/z0. It does NOT establish correct object choice, satisfaction of the altered instruction or general language understanding.

![All10 main-view maps](data/smolvla_causal_source_v1/dependence_view0.png)

![All10 wrist-view maps](data/smolvla_causal_source_v1/dependence_view1.png)

Images and maps were visually inspected. Each map has its own color scale; brightness across panels must not be read as comparable absolute magnitude. The measured dependence is a hard internal-key intervention and can itself be out of distribution.

## Experiment3: source-state privileged oracle controls

Each of ten source init0 states is rendered with two known interventions: table textures, or table plus walls/floor. Official CliffDesert006_AO_HIRES and Bricks02_COL_VAR2_6K images are transplanted into existing texture allocations. This preserves geometry, physical state, cameras, lighting, materials and UV layout; it is **not** the complete official LIBERO-Plus scene protocol. Assets are known style inputs, so this is source-state paired mediation analysis, not clean-only/source-free/unseen-style evidence.

Foreground is determined from MuJoCo geometry IDs, not image equality: robot, objects and fixtures are protected; floor/wall/table geometry is arena background. It is a broad geometric mask, not an instruction-target oracle. Pixel-change maps are diagnostic only. Majority foreground occupancy>=0.5 defines each patch; coarse groups use verified native4×4 shuffle mapping.

All20 pairs pass physical/camera/light checks. All60 full same-state Clean replacements at post-Connector, L0 and L3 reproduce the full native clipped action sequence bit exactly. Wrong-task Clean full-post substitution worsens XYZ error by97.26% pooled, supporting dependence on matching visual content rather than an arbitrary clean-looking prefix.

Values below are pooled reduction of first-frame action error relative to the Shift branch, using the same-state Clean Frozen action as reference. Negative values mean more error.

| Intervention | Table XYZ recovery | Scene XYZ recovery | Both XYZ recovery | Both rotation recovery |
|---|---:|---:|---:|---:|
| post_full | +100.00% | +100.00% | +100.00% | +100.00% |
| L0_full | +100.00% | +100.00% | +100.00% | +100.00% |
| L3_full | +100.00% | +100.00% | +100.00% | +100.00% |
| post_bg_swap | +47.80% | +62.44% | +56.44% | +50.99% |
| post_random_swap | +31.60% | +53.74% | +44.67% | +56.47% |
| L0_bg_swap | +51.57% | +50.14% | +50.72% | +50.11% |
| L0_random_swap | +8.24% | +23.60% | +17.30% | +16.41% |
| L3_bg_swap | +49.45% | +41.51% | +44.76% | +58.60% |
| L3_random_swap | +40.62% | +61.16% | +52.75% | +28.39% |
| post_fg_swap | -7.61% | +6.95% | +0.98% | -5.24% |
| post_bg_drop | -137.65% | -73.57% | -99.82% | -215.66% |
| post_random_drop | -366.64% | -242.06% | -293.10% | -160.21% |
| post_wrong_task_full | -140.74% | -67.08% | -97.26% | -49.80% |

Random swaps preserve the number of replaced tokens within each camera and layer; their masks are fixed with a private RNG. They do not require a target outcome.

| Background swap versus matched-count random swap | Both XYZ advantage | Task-bootstrap95% interval |
|---|---:|---|
| post | +11.78pp | [-11.83,+32.97]pp |
| L0 | +33.42pp | [+12.32,+49.84]pp |
| L3 | -7.98pp | [-27.45,+6.14]pp |

Post background replacement recovers56.44% but its advantage over random replacement is uncertain. L0 has the clearer spatial-selectivity signal in these two known source styles; this is not proof it is the best architecture on unseen data. L3 is not consistently better than random. Hard post-background deletion approximately doubles XYZ error instead of restoring it; deletion is not equivalent to supplying corrected visual evidence.

![All source geometric masks and known scene intervention](data/smolvla_source_oracle_v1/oracle_geometry.png)

All10 paired mask rows were visually inspected; robot, bowls, plates, cookies and fixtures are retained in the segmentation. A partial deep-token swap can still import globally mixed information or create an unnatural hybrid. Therefore neither positive recovery nor negative deletion proves spatial semantic separability or an impossibility theorem for all DTP/TauPrune-style methods.

## Contracts, failures and what changed

Native/cached/attention-recorded action sequences are bit exact for all10 original source frames. Cache capture calls both vision encoders; each of1280 deletion runs calls0 vision encoders and1prefill/10Flow. All32prefill/320Flow attention evaluations are reached. Model parameters, all registered buffers and parameter versions remain unchanged. Original214 source frames and SOH weights are not modified.

Three Oracle engineering stops occurred before any completed pair; original manifests, receipts and logs remain under attempts/ and are indexed by hash:

1. Reset camera cache did not correspond exactly to a new render at the current state. Task0 differences were main36pixels/max23 and wrist2103/max46. Force-refreshing sensors produced exact render alignment with unchanged physical state. Oracle now records this refresh and every reset-to-refresh difference. Experiment1–2 keep their original cached frames.
2. The live MuJoCo RGB buffer is tex_data with explicit3-channel metadata, not legacy tex_rgb.
3. The robosuite upload helper passes a wrapper to native mjr_uploadTexture. The new helper explicitly unwraps mujoco.MjModel and makes the rendering context current. Unit and renderer-only upload/restore preflight pass. The trailing EGL teardown error in the stopped attempt was secondary to this type error, not an established GPU shortage.

No scientific threshold or intervention changed in response to these stops. Every final pair is freshly collected, textures restored on exit, no post-reset physical action executed. No completed result was overwritten or selected away.

Nine focused tests pass: attention arithmetic/deletion/scope cleanup3, segmentation/orientation/native upload3, association/ties/task bootstrap3; focused bundle selection is also checked. Independent reports recompute all1280 action changes, every Oracle arm error, source hashes and full-Clean controls. They audit saved numeric evidence, not a second execution of every forward or expert task labels.

## Practical conclusion

The evidence localizes the open problem to a deployable, task-discriminating and content-preserving intervention signal. A visual prefix can be corrected under privileged input, but current mean attention has a fixed-slot preference and generic deletion removes useful context. The audit does not justify another border heuristic, declaring all post-Connector methods impossible, or immediately attaching online/proprioceptive updates. Keep the source mechanism result separate from future policy-success validation.

DTP2601.16065 combines prompt–image relevance and action attention; this probe is not a full reproduction of its region construction or pruning algorithm. LIBERO-Plus2510.13626 motivates testing instruction robustness, but observations on other policies are not proof of this checkpoint being fully language-blind. Primary sources: https://arxiv.org/html/2601.16065 and https://arxiv.org/html/2510.13626 ; further definitions are in SMOLVLA_BORDER_LITERATURE_NOTES.md.

Raw per-layer attention, saved visual embeddings, source-render pairs and stopped logs remain on the server in runs/smolvla_causal_source_v1 and runs/smolvla_source_oracle_v1. Compact delivery contains numeric records, plots, hashes and audits, without model weights, raw image caches or trajectories.

Causal audit SHA256: e17a3f4ed8bf95b14441a2d2e20a2988d67e81ccfad17eacd41611748fbfd7db.
Oracle audit SHA256: 7f93778a29b3872c87618493987bb8e0eadb41745dd59ef79f5923534e5c7eb7.
