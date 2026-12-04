# PRISM Stage-1: falsifiable forward probe

Status: completed; independent raw audit PASS; diagnostic no-go. See PRISM_STAGE1_FINDINGS.md. The protocol below was committed before comparative Dev action evaluation.
Date: 2026-12-04. This supplements SOH-VLA; it does not replace its historical results.

## What is established, and what is proposed

Latest SOH aggregate report (08b8141) records Spatial9 Sensor270 43→117 successes over three policy seeds. The historical zero-exposure audit remains FAIL/not proven. That evidence does not establish Background robustness, nor does failure of a small ablation prove its component useless.

The expert's proposed three operators are hypotheses. Layerwise averages cannot establish that a particular image is 75% background/25% foreground, that a patch is an object, or that a gate opening caused a failed episode. Kappa is a normalized-score ratio, not a measurement of physical recovery. No new thresholds will be tuned after this probe.

Implement PRISM independently of `smolvla_soh.py`: source-only LOTO geometry; per-view continuous gate; L0 orthogonal residual removal; low-rank L0-AC/L3 covariance transport; optional phase-preserving FFT gain. Both cameras use the same mechanism. No group/domain labels enter the adapter. Kappa/psi multiply only the Sensor operator; background uses eta and source-residual occupancy.

## Locked scope and clarifications

- No training, backpropagation, closed-loop steps, or P1/init10..19 access. No new synthetic training data. Existing official Dev50 conditions may only be reconstructed at t=0 if old physical-state/pixel hashes, Frozen actions and RNG states reproduce exactly. Stop on mismatch rather than tolerating it.
- New geometric fits use the existing SHA-checked214 source frames, without the evaluated task. The unchanged mu/ss/tau and nested per-view thresholds use original init0 trajectory moments, consistent with the expert's explicit requirement to reuse fit_loto/source_gate. These are two disclosed source pools; never imply all legacy calibration came from214 frames.
- Gate+LightCheck and Sensor4a have identical formulas: compute once as `gate_l3` and disclose the aliases. Evaluate both `full_nofft` and `full_fft`; do not choose the larger as a prespecified Full score.
- Fixed delta=.1 is fixed covariance shrinkage, not a data-estimated Ledoit-Wolf coefficient. BW operates on eigenvalue-floored surrogate covariances; it does not promise covariance recovery of the original samples or deblurring of lost image information.
- L3 orthogonal complement: use the old active-channel bounded diagonal gain (alpha=.75, bounds[.5,2]), project its change onto the complement of Q3. No source-mean translation. Blend with eta*psi once. Thus mean is preserved in FP32; BF16 rounding is measured separately.
- L0 AC source basis is explicitly reprojected off the rank-aware DC span and reorthogonalized. Conv output must be[1,768,32,32], source weight[768,3,16,16]. Reject changed interfaces rather than guessing shapes.
- FFT reference and current tensor use identical per-frame centering, fixed source basis, `rfft2` axes and default normalization. Gain is real, one-sided and bounded[1,2.2]. This preserves phase, but is not an established Wiener inverse model of these corruptions.
- Two plots are the first table_texture and first scene_texture case in the sealed manifest. Shared omega color range[0,1]. They visualize a hypothesis, not segmentation ground truth.
- Archive B requires actual archived first-trigger pixels. Logs/actions cannot stand in for them; absence remains NA. Never generate a new trajectory to fill it.

## Stage questions and stop conditions

1. **Source/provenance:** Do all214 cache frame hashes match? Is the target absent from every geometric and nested gate fold? Are actual tensors, camera ordering and preprocessing native? Stop before Dev action evaluation if not.
2. **Algebra:** Does a zero-strength 4D hook return the original tensor and native vision output bitwise? Does low-kappa background still activate? Does AC repair avoid DC and preserve means? Are BW zero-rank inputs finite and SPD reference cases correct? Do FFT references preserve phase and identity? Unit tests plus native model checks required.
3. **Same ruler:** Are every Frozen/DeepGate action and Flow RNG reproduced bitwise? Is each view encoded only2+number_of_active_views overall, with one prefill and10 native Flow steps? Are parameters/versions unchanged and hooks removed? Stop on failure; no silent historical reference substitution.
4. **Benefit/boundary:** Report pooled action-error reductions (not average percentages), exact Clean drift, Lighting XYZ and rotation, background false activation on Sensor, and each fixed Sensor/Full variant. No proxy improvement becomes a success-rate or causal claim.

## Go/no-go wording

Clean requires exact action equality on10/10; displaying0.000000 is insufficient. Lighting requires mean alpha<.05 and both pooled XYZ/rotation errors no larger than Frozen. Background requires bg_l0 XYZ reduction>=20% and at most1/20 Sensor cases activating that operator. For each Sensor variant, >=28% is diagnostic green, <22% yellow, [22,28) inconclusive. FFT increment means a difference in pooled reduction percentage points; retain if>=3pp. A green result does **not** authorize or start a rollout. All variants and failures are retained.

## Primary-literature cross-check

The retrieval receipt is `docs/data/prism_stage1_v1/literature_receipt.json` (titles, source URLs, retrieval state, hashes). Sources were fetched directly after the web search interface returned no content.

- **CORAL**, *Return of Frustratingly Easy Domain Adaptation* (arXiv1511.05547): covariance alignment is a distributional objective, not an action-quality verifier. PRISM uses a different symmetric Gaussian transport, not a reproduction of CORAL.
- **Bhatia/Jain/Lim**, *On the Bures-Wasserstein distance between positive definite matrices* (arXiv1712.01504): supplies the SPD geometry underlying the covariance map. The empirical low-rank, shrinkage, flooring, mixture and background occupancy choices here are our unvalidated additions.
- **Covariance estimation documentation**, scikit-learn: distinguishes a specified shrinkage coefficient from Ledoit-Wolf estimation. Statistical regularization cannot recover image information or certify control safety.
- **SALT**, arXiv2610.07946v1: uses temporally overlapping unexecuted action chunks as self-supervision and a nominal-data-calibrated adaptation gate. Our pure t=0 map has no leftover-action evidence and cannot inherit SALT's closed-loop claims.
- **VANE**, arXiv2608.09448v1: isolates candidate updates and evaluates future visual evidence before committing. PRISM has no future evidence/rollback verifier; a low covariance error cannot be described as the equivalent safeguard.
- **FAVR**, arXiv2611.20971v1: action/flow-conditioned frozen-policy visual residual alignment with a temporal visual interface. It does not establish that shallow source-PCA residuals separate objects/background in this model.
- **Vision Transformers Need Registers**, arXiv2309.16588: describes background high-norm artifacts in studied ViTs; that does not identify SigLIP token927 as a register or explain our salience outcome causally.
- **ActMAD** CVPR2023 primary page was unavailable at retrieval time; do not treat the historical inspired baseline as a freshly verified exact implementation of that paper.

## Commands

Run unit tests in the server's existing PyTorch runtime, then submit code receipt and `python scripts/phase4_prism_stage1.py all`. Scripts seal hashes before comparative evaluation. Keep raw source features/weights off Git. Publish compact JSON/report/plots and review/reports ZIPs only.
