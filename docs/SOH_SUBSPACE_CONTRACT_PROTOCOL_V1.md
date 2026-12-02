# Fixed-cache subspace state-normalization comparison

The only changed basis-estimation input is native state preprocessing in `phase4_soh_subspace.flow_velocity_gradient`:raw actor batches now pass `_prepare_batch` before images/state/language preparation. Source Flow times(.25,.75),initial Gaussian states and first10x7velocity projections are unchanged. No gradient fallback is permitted.

## Why both bases are recomputed

Historical77cd subspace used a four-frames-per-task sampler,not the current214frame cache. Directly comparing that artifact against a normalized214frame estimate would confound preprocessing with estimation data. Both raw-state and normalized-state controls are therefore recomputed on the exact same saved214inputs,with matching noise and projection RNG. The historical basis is retained unchanged as reference only. The old raw-path arm uses the same new estimator while bypassing only `_prepare_batch` in a scoped patch;it is not claimed to reproduce the historical artifact bytewise.

Each basis uses214frames x2Flow times x2views=856gradient-view Gramians,streamed into a mean,followed by full768dim eigendecomposition and unchanged beta1spectral damping. Eigenvector signs are not compared as a performance criterion;the operator difference and energy prefixes are reported. This remains a source sensitivity estimate,not a geometry certificate.

## Matched training and evaluation

Two fresh SOHModuleV2 models:rank16,bases8,six modes,seed0,30epochs,6420updates,AdamW1e-3,cosine30,act1,id.5. Both retain corrected training `_flow_velocity` state normalization and existing random-t/initial-noise surrogate. Loss definitions,layer3 repair,calibration,source gate,K1/EMA0 and inference remain fixed. No hf3 centering,augmentation changes,loss scaling,batch accumulation,viewID or new source data.

Both training arms read the hashed214cache without recollection. Learnable initialization hashes must match before either starts updates. Per-epoch shuffle hashes must match after training. Source images/state/language inputs are checked against native inference. Source cache RNG-after snapshots are restored exactly. Two training processes run in parallel;each retains sequential optimizer updates and per-epoch snapshots.

After training and preflight,run the existing50Spatial Dev conditions x2contemporaneous arms=100episodes,seed0,max220,H50/E1/Euler10,nativeBF16/CPU pixels,NVIDIA EGL/noise0,4parallel evaluation workers. No new Frozen arm or untouched held-out suite. Arm order alternates,with exact paired initial snapshots and CPU/CUDA RNG prefixes. All five corruption types and true background subgroups are retained.

Report four domains,total50,subgroups,rescue/harm/net,exact two-sidedMcNemar,10000task-cluster bootstrap95%CI,gate diagnostics and raw audits. All outcomes retained. Compare only the freshly paired raw-basis and normalized-basis models;historical statefix performance is context,not the contemporary denominator.

## Audit correction

Production `generic_perturb` uses `grid_sample(...align_corners=True)`. The prior manual diagnostic usedFalse and falsely attributed corner0.25 to production. That claim is withdrawn. A direct production-function zero-displacement probe recordsTrue and corner1,max error0 on white input. TheFalse result is only a deliberately mismatched negative control. Production augmentation is unchanged.

The legacy subspace source was preserved in `runs/soh_subspace_contract_v1/legacy_sources/` and in the separate local artifact store before updating the live helper. Historical run code locks refer to that earlier version;do not judge them against the new working tree without restoring the pinned source.

No performance or timing advantage is assumed. The finite driver and collector stop after this comparison;results and small reports/code ZIP are published after full completion and independent audit.
