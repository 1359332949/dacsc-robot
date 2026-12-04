#214-frame native executed-action pullback census

2026-12-04. **Completed214/214 source frames; all four workers PASS. Ten task-LOTO fits yield240 generalized spectra,240 raw-Gram spectra and60 covariance spectra.** This is a descriptive census, with no repair operator, optimizer step, new environment action or Dev50/Blind/P1 observation.

## What the measurement answers

The spectra are not flat. Generalized top10% energy is high at every cut, and mean principal-angle agreement across overlapping LOTO fit pools is generally high. The data support structured local readout sensitivity, especially for coherent channel perturbations. They do not identify a semantic nuisance complement or validate a repair formula.

Concentration has several sources: natural covariance is already anisotropic, global-coherent metrics have finite-sample rank bounds, and fixed readout architecture can align derivatives. We report raw G and Sigma as baselines. Stable source subspaces and safe finite interventions remain separate questions. Neither an impossibility theorem nor a universally safe adapter follows.

## Native contract and mathematical definitions

All214 use the same immutable init0 cache and one explicit private CPU-seed0 z0. The same z0 is cloned for every native/differentiable call. It is not a replay of the old trajectory RNG stream. The measured action is the clipped first command that native E1 would execute at that observation and explicit noise; no command was sent to the simulator.

The forward replay integrates all10 Euler steps over the full50×32 latent actions. It changes Euler addition to out-of-place for autograd, and runs the IDENTICAL output-unnormalization body without its no_grad decorator. Input normalization, original state/language processing, action unpadding and clipping stay native.

For every frame, unnormalized50×7 outputs, normalized50×32 outputs, and both cameras at L0/L3/post match native bitwise. Per sampler invocation:encoder2,prefill1,Flow10. A native reference pass and a differentiable pass are separate invocations. Six coordinate reverse-mode calls per frame give1284 census calls, each returning gradients at all six cut/view tensors. Technical preflight repeats are not counted as additional source frames.

L0 is the post-position-embedding sequence; L3 is encoder.layers[2]; post is the connector output BEFORE native sqrt(width) prefix scaling. The measured shapes are1024×768 at L0/L3 and64×960 at post, per camera. Only L0 tensors are detached into leaves; L3 and post remain connected intermediate tensors.

XYZ derivatives are controller-scaled command derivatives in metres (.05scale per axis); rotation-vector command derivatives in radians (.5scale per axis). The native OSC_POSE configuration was checked and recorded. These are command coordinates, not measured motion or task accuracy. Gripper is excluded and no arbitrary7D translation/rotation mixture is formed. Native BF16 gradients are accumulated in float64; no finite-perturbation guarantee is asserted.

For each component and view:

    Gdiag = mean_frames sum_axes mean_tokens outer(J_i,J_i)
    Gcoh  = mean_frames sum_axes outer(mean_tokens J_i,mean_tokens J_i)

Gcoh contains cross-token terms divided by N². A literal shared channel shift has Gram N²Gcoh, also recorded through its trace. Do not compare normalized coherent absolute traces across1024-token and64-token cuts as equal-strength interventions. Cross-camera blocks are not estimated.

Sigma and G both exclude the held task in each fold. Frames have equal weight; the ten task counts are 15, 19, 32, 15, 22, 32, 22, 19, 17, 21. This preserves the requested214 frames but does not create equal task sampling. Sigma uses empirical moments plus isotropic Ledoit-Wolf shrinkage; optimal patch-IID statistical guarantees are not asserted for correlated patches and trajectories.

## Full descriptive comparison

Below each range spans the two cameras; its endpoints are per-group medians across ten folds. Mean-cosine values are medians over45overlapping fold pairs of the average principal cosine at the stated rank. They are not45independent validation trials or confidence intervals. Top10% rank is77 for768D cuts and96 for960D post; top15% is116 and144 respectively.

| Cut | Component | Aggregate | Raw G top10% | Generalized top10% | Generalized top15% | Mean principal cosine at10% |
|---|---|---|---:|---:|---:|---:|
| L0 | xyz | diag | 75.44–75.51% | 99.74–99.74% | 99.91–99.92% | 0.9951–0.9991 |
| L0 | xyz | coh | 91.55–92.25% | 99.94–99.96% | 99.98–99.99% | 0.9752–0.9838 |
| L0 | rotation | diag | 75.02–75.21% | 99.74–99.74% | 99.91–99.92% | 0.9986–0.9990 |
| L0 | rotation | coh | 82.94–88.45% | 99.89–99.93% | 99.96–99.98% | 0.9809–0.9906 |
| L3 | xyz | diag | 53.03–54.68% | 96.01–96.74% | 97.59–98.06% | 0.9963–0.9980 |
| L3 | xyz | coh | 94.34–94.82% | 98.57–99.03% | 99.44–99.66% | 0.9643–0.9680 |
| L3 | rotation | diag | 48.96–53.49% | 95.78–96.70% | 97.38–98.02% | 0.9947–0.9960 |
| L3 | rotation | coh | 88.12–90.98% | 97.12–98.05% | 98.80–99.25% | 0.9705–0.9715 |
| post | xyz | diag | 84.61–90.46% | 98.61–99.60% | 99.19–99.79% | 0.9730–0.9838 |
| post | xyz | coh | 98.26–98.85% | 99.85–99.97% | 99.94–99.99% | 0.9502–0.9572 |
| post | rotation | diag | 76.40–82.09% | 97.43–99.09% | 98.45–99.51% | 0.9752–0.9850 |
| post | rotation | coh | 97.46–98.23% | 99.70–99.92% | 99.87–99.97% | 0.9510–0.9532 |

In L3, the diagonal raw top10% mass is48.96–54.68%, while the coherent raw mass is88.12–94.82%. Thus the earlier historical~48% Flow-proxy statistic does not settle the new coherent question. Conversely, high generalized mass does not mean raw channel sensitivity is equally concentrated.

![All generalized source spectra](data/native_pullback_v1/spectrum_curves.png)

![Raw Gram and covariance baselines](data/native_pullback_v1/raw_gram_and_covariance.png)

Both figures were visually inspected. The generalized figure shades the minimum/maximum across folds. The raw baseline figure shows median curves. Full signed eigenvalues for all fits are included, not only the plotted medians.

## Natural covariance, rank and stability checks

| Cut | View | Sigma top10% mass, fold median | LW shrinkage, fold median |
|---|---:|---:|---:|
| L0 | 0 | 98.53% | 0.000740 |
| L0 | 1 | 98.25% | 0.000717 |
| L3 | 0 | 81.09% | 0.000200 |
| L3 | 1 | 80.48% | 0.000209 |
| post | 0 | 92.98% | 0.002941 |
| post | 1 | 88.93% | 0.003638 |

L0 covariance alone places about98% of mass in the first10% dimensions. L3 covariance is about80–81%, below its combined spectrum, so covariance is not the only contribution there. This decomposition is why generalized concentration must not be advertised as proof that action-causal versus nuisance directions have been isolated.

Every coherent per-frame component matrix has rank<=3. A training fold contains182–199frames, giving rank<=546–597, capped by D. The sampler uses one fixed noise realization. Numerical/effective ranks, structural bounds, gaps and positive-support counts are retained for all240 fits. Low rank is partly guaranteed by these constructions; the remaining concentration is a measured descriptive result.

Cross-fold subspaces are transported with B=Sigma^.5U into ORIGINAL feature coordinates and orthonormalized before principal-angle calculation. Mean similarity is high; individual weak directions are not uniformly stable. For example some10% subspaces contain a direction with principal cosine near0.001 or lower in at least one fold pair. These minima do not mean all dominant energy directions fail, but rule out calling the entire selected block perfectly fixed. Fit sets share8tasks, so pairwise stability is optimistic as evidence of novel-task transfer.

## Same-metric held-task check

The original-coordinate orthonormal subspace captures the fraction tr(Q^T G Q)/tr(G). This is NOT the covariance-weighted eigenvalue mass. Training and held-task captures are compared in this SAME metric, avoiding a false99%→30% generalization claim. A uniformly random rank-k subspace has geometric expectation k/D (~10%) for this trace fraction; that is not a measured deployed policy control.

| Cut | Training raw capture range | Held raw capture range | Held-minus-training, group median range |
|---|---:|---:|---:|
| L0 | 30.09–48.06% | 25.84–47.27% | -4.25–-0.18pp |
| L3 | 31.21–41.08% | 30.77–34.27% | -6.42–-0.45pp |
| post | 24.99–35.93% | 24.20–33.57% | -3.47–-0.82pp |

Ranges here span BOTH views, components and aggregation groups; their endpoints need not be the same group. Full per-fold paired values are supplied. Group-median gaps are modestly negative, not a catastrophic drop inferred from mixing metrics. This is source-task derivative transfer under fixed noise, not future policy success.

## Verification and engineering evidence

All four worker receipts verify parameter bytes, all registered buffers and parameter versions unchanged. No parameter gradient was accumulated. Global Torch/CUDA RNG and the master z0 hash remain unchanged. Per-frame source hashes and native-forward checks are retained. No independent initial-state claim or model-training novelty claim is made.

The first preflight stopped because Unnormalize.forward is decorated with no_grad. That was an inference-interface gradient barrier, not evidence that the frozen policy cannot be differentiated. The exact same body was unwrapped only within the temporary tape; identity and six-coordinate backward tests pass. The initial failure log remains in server attempts/. An indentation error in preparation was fixed before manifest sealing/launch; it did not produce any census result.

Six focused unit tests cover coherent cancellation/normalization, identical output-unnormalization values with restored scope, merged moment agreement with direct covariance, and original-coordinate principal angles. Independent audits check214record hashes/native equalities,240LOTO trace identities tr(Sigma G)=sum(lambda),120diagonal-versus-coherent trace inequalities, and exact reconstruction of every exported float and metadata field. They do not re-execute all1284backward calls or provide semantic correctness labels.

The source covariance/gradient matrices remain on the server under runs/native_pullback_v1/stats, indexed by task SHA256. Small delivery contains full spectra, angles, covariance spectra, all214frame checks, manifests, worker receipts and figures, without weights, feature caches or raw source images.

## Lossless data format

full_spectra_and_angles.json.gz remains on the server. For the small delivery, its624,720float64 values in2640arrays are stored losslessly as spectra_angles_f64.bin.gz plus spectra_angles_layout.json. Decode gzip, undo byte shuffle with uint8.reshape(8,-1).T.copy().tobytes(), then use each array's decoded byte offset/shape and little-endian float64 dtype. Replacing each {"__array__":name} entry in layout.records reconstructs the original JSON exactly; the independent audit verifies equality. No decimal rounding or float32 downcast is used. Full covariance eigenvalues are in full_covariance_spectra.json.gz.

## Decision

This census rejects the blanket premise that every native source spectrum is flat or that no cross-task local structure exists. It supports continuing a carefully scoped action-sensitive representation hypothesis. It does not identify domain sensitivity u, certify an action nullspace for finite perturbations, establish Clean identity or justify automatic gain>1. The previous AMEB formula remains unapproved.

No repair was designed or run here. A subsequent single residual candidate would still need an explicit identifiable correction signal, literal Clean identity, finite-perturbation geometry and source-only safety controls, before a new sealed evaluation. The completed census is a measurement asset, not a hidden new algorithm selection round.

Collection commit: 7184cfbc196980e78187117241bd64e9403410a8. Manifest SHA256: ba9d36d4eff7507cf31002e01f2920607a502373aed64c94257345f0001aa721.
Saved-record audit SHA256: 0618757fe053c1e3d64ac8cf5793a805c52b34bf11a6c58419a737c9d52d7904.

Primary technical references: https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad.html and https://scikit-learn.org/stable/modules/generated/sklearn.covariance.LedoitWolf.html .
