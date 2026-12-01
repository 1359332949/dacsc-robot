# SOH literature and training-contract audit — 2026-12-01

This is a read-only investigation; no checkpoint, training formula, deployment code or scored evaluation was changed. Prior reported closed-loop outcomes remain measurements of their exact checkpoints. Claims that training was entirely identical to the native inference contract require correction.

## Primary literature verification

Primary HTML was retrieved and retained outside Git under `remote_artifacts/strategy_review_20261201/papers/`. These comparisons are resource/protocol comparisons, not matched head-to-head experiments.

- FAVR, arXiv2611.20971v1: uses an external frozen video encoder, temporal linear-TTT state, action-conditioned readout and flow-dependent residual alignment near the frozen affine action head. Section experimental setup reports separate LIBERO and LIBERO-Plus adapters; the latter uses14,347 perturbed demonstrations. Training uses5,000 steps with effective batch32 on LIBERO/Plus. Evaluation executes10 of50 actions, with10-frame one-external-camera histories. Its72→82% shared-vs-flow-aware gating result is a controlled five-task RoboTwin ablation, not evidence that moving our Layer3 residual will add10pp. The trainable parameter count does not capture the external encoder and demonstration budget.
- VANE, arXiv2608.09448v1: routes latent prompts with vision-language context, proposes isolated shadow updates and validates focused/global future-representation predictive objectives on matched subsequent observations before committing prompt plus optimizer state. This is a predictive proxy, not direct success supervision or undoing physical actions. Live policy controls while candidate waits. It provides a useful model-selection mechanism with additional predictive machinery, not a free safety certificate for every current observation.
- SALT, arXiv2610.07946v1: leftover-plan self-supervision; its SmolVLA implementation usesH50/E8,not ourH50/E1. Plan consistency is endogenous prediction evidence, not measured task reward. Corruption onset and execution rate must match before any performance comparison.
- RoboAda, arXiv2611.30209: targets physical execution shifts such as payload,gain,lag and torque. It infers body hypotheses from proprioceptive hindsight and changes command realization without policy gradients. This is not a direct remedy for visual background corruption.
- Juno, arXiv2610.09940v1: embodiment-aligned JEPA pretraining,policy learning and dynamics-first deployment adaptation; includes world-model adaptation followed by LoRA/action-head realignment. It is not merely a1–2M offline adapter with all deployment weights frozen.

These papers do not establish that a single-frame frozen visual adapter is categorically invalid, that layer distance explains SOH failures, or that every TTA method must use policy gradients.

## Confirmed local implementation mismatch: state preprocessing

`phase4_soh_train.collect_frames` saves raw batches from `actor._build_observation`. `_flow_velocity` calls `policy.prepare_state(batch)` directly. Upstream `prepare_state` only pads; native `select_action` first calls `_prepare_batch`, which normalizes input state. Teacher and student training branches therefore agree with one another on a state convention different from deployed inference.

The archived training helper extracted from `/hy-tmp/soh_v2.tar.gz` also lacks `_prepare_batch`; this is not only a later-source observation. Archived helper SHA256 is recorded in the audit JSON.

Real frozen checkpoint, source task0/init0 Clean observation, same noise:

| item | measured |
|---|---:|
| raw-vs-native normalized state L2 |3.210394859|
| maximum absolute state difference |2.650918722|
| teacher velocity difference L2 at t1.0,first10 real7 |3.807490349|
| teacher velocity difference L2 at t0.5,first10 real7 |6.909101009|
| teacher velocity difference L2 at t0.1,first10 real7 |1.222153783|

These are dimensionless model-space differences, not physical EEF errors or success-rate changes. One source observation confirms the mismatch and its nonzero model effect; it does not quantify population impact or establish causation for any specific failure.

## Confirmed objective/deployment difference: action-state sampling

Training draws t in[0.1,0.9] and calls denoise_step with independent initial Gaussian noise. Deployment starts at t1 with noise, then evolves x_t after every Euler step. In the same source audit, native x_t differs from its initial noise by L2~21.42 at t~0.5. Thus the training loss enforces off-trajectory vector-field consistency, not agreement along the teacher's native inference trajectory. This can be an intentional surrogate, but its relevance must be measured; do not label it exact native trajectory matching.

A corrected consistency study can evaluate both branches on the same clean-teacher x_t obtained from native integration, while preserving paired noise/state/language. This requires a distinct experiment; no automatic retraining is performed here.

## Other evidence boundaries

The residual generator itself has no explicit language/proprioception input, but the frozen downstream VLA and the training Flow loss do use them. Therefore the entire method is not language-blind; direct conditioning versus indirect task supervision is the distinction.

The repair is x+delta,not destructive replacement by a16-dimensional code. Per-view fingerprints and reference rows remain separate despite shared network parameters. Token-wise amplitude modulation and Clean identity training already exist. Neither missing view_id nor softmax alone establishes a bug.

The214 base frames come from ten source trajectories and6,420 randomized training updates. Sampling more adjacent frames adds density,not necessarily new states. Visited states after an intervention may be outside those trajectories; this remains a plausible coverage limitation,not a proven explanation for every loss.

An OOD score does not estimate intervention benefit. K3 reduced Lighting trigger frequency without reducing its observed harms, weakening the simple flicker explanation. It neither resolves the full gating question nor establishes the physical cause of harm.

Observed Frozen seed0 Sensor counts varied3/20,4/20,5/20 across campaigns. Within-campaign pairing checks pass, but exact cross-run repeatability is not established. Small method differences require replication and contemporary baselines; they cannot be treated as deterministic architectural evidence.

## Recommended next discriminator

Before adding language/time conditioning or more layers, verify and repair the auxiliary training state-normalization path in a new version, with a paired native-input regression check. Compare an otherwise matched retraining to the frozen baseline; any action-state-sampling redesign is a separate variable. Preserve all old checkpoint results and report the issue explicitly. Do not promise that correcting this one mismatch will remove Lighting harm or solve Background.
