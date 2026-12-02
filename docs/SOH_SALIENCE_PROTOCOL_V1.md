# Source action-salience weighting: preregistered single-variable study

Run only Step1A; language conditioning is deferred. Preserve SOHModuleV2 and deployed adapter exactly. Use the214cached Spatial init0 frames from statefix871569bf and historical subspace77cd5001. Keep6perturbation modes,rank16,bases8,seed0,30epochs,AdamW1e-3,act1,id.5,K1,EMA0,and current random-time initial-noise Flow surrogate.

Offline native-normalized L12 gradients use4probes/frame at(.25,.25,.75,.75),both cameras,and first10x7real Flow velocities. Isotropic Gaussian projections and noise use fixed CUDA generator seed0. Per-view salience is mean channel gradient norm, normalized to mean1. Halt on degenerate/nonfinite maps. Report concentration; no foreground/segmentation guarantee.

Replace only feature weighting. MSE uses mean per-patch channel error. Cosine retains the original flattened whole-image definition by applying sqrt(weight) to both features. A per-patch cosine would additionally change the objective even under uniform weights, so it is not used. Require uniform-weight full-loss and input-gradient equivalence within1e-6. Mean-one weights preserve uniform scaling, not actual loss or gradient magnitude under nonuniform errors.

Before new training, replay the unweighted original epoch1 using the cached frames and archived RNG-after states. Require all state_dict tensors to equal the archived statefix epoch1. Record reconstructed initial parameter hash and first shuffle; require the salience run to match both. The original initial hash was not archived; this is replay evidence, not an invented historical receipt.

Three contemporary arms: Frozen,statefix871569bf,salience. Same50existing Spatial Dev conditions(seed0),150episodes,total. Four workers; rotate and reverse arm order across conditions. Native BF16/CPU pixels,H50/E1/Euler10,max220,NVIDIA3090EGL,env.noise0. Preserve audited paired pixels/RNG handling. Preflight checks forced reject exact Frozen,accept finite,encoder2/4,and unchanged backbone weights. Independently audit raw outcomes and provenance.

Report Clean,Lighting,Background(table/scene),Sensor5families,and Total50. For each SOH comparison compute rescue/harm,exact two-sided binomtest p,10000task-cluster bootstrap CI,and full-episode gate rates. Previously accessed single-seed Dev results are exploratory. Preserve negatives. No promised Background improvement or new measured latency. Deployment implementation unchanged.

Scripts: phase4_soh_salience.py, audit_soh_salience.py, run_soh_salience_v1.sh. Finite collector publishes only small code/report bundles. Full raw evidence stays on server; do not delete it or package the whole repository.
