# SOH cross-state teacher-difference ablation v1

Source-only two fresh arms: control(lambda0), treatment(lambda.1). Old scripts,
SOHModuleV2 and old checkpoints unchanged. This is a Flow-surrogate training
ablation, not independent geometric truth, expert imitation or closed-loop success.
No Dev50/init1/init2/Blind/P1/closed-loop access; no benchmark assets in training.

Source receipt a30d47dc15ddc4a72a5ad59a8e6d561a7c1713bfb9ae5c34ebc1d82d8fb29222;
counts15,19,32,15,22,32,22,19,17,21. Verify every file and frame hash.
Pair j=(idx+n//2)%n, same task/instruction, no cross-task fallback. Shuffle all214
anchors with private Python Random(epoch). Each frame occurs as i and j once.
30epochs,214updates/epoch =6420updates,12840frame exposures PER ARM.
Same serialized initial.pt;rank16,bases8,damping_beta1,b_basis0. AdamW lr1e-3
native defaults, cosine T_max30,clip1. Historical basis77cd50012ffe62a75cb990c96f790159c76e8e59e0ca9c49ce14813077392c34
and LOTO calibratione573729434d6cdba404d887dc3f685d33b6c67fd6901cd487c512a18fa0ef606 retained.
No basis normalization or on-trajectory sampling fix in this comparison.

Tape materializes all parameters in CPU PerturbSpec for BOTH views, every update,
including actual8x8noise,color matrix and smoothed displacement fields. Shared
spec_v across i,j; views use same mechanism and independently sampled specs.
Five mathematical modes retain old ranges,zero-padded Gaussian and local warp.
Private CPU generator seed1000epoch+step samples spec0,spec1,z0,time in that order.
Initial Gaussian is still used at t uniform(.1,.9); time/noise cloned into all4
Flow calls. This is NOT teacher-integrated x_t or an executed-action velocity.
Each sample builds its own raw and Clean fingerprint through native _prepare_batch.
Different frames can have equal fingerprints: assert provenance/recomputation,
not unconditional fps_i!=fps_j. No global RNG use in tape/application.

Base per frame retains original L12 relativeMSE+whole-image cosine, first10x7
Flow velocity relativeMSE, and Clean feature identity(sum over2views) every fifth
step;act1,id.5. Both arms use .5*(base_i+base_j). Pair term mean((ei-ej)^2)/
(.5*(mean(teacher_i^2)+mean(teacher_j^2))+1e-6),detached scale,fp32. Weight0/.1 only.
Same forward graph and tape in both arms; no two-frame exposure confound.
Parameter/buffer/hash/version guards on backbone,epoch checkpoints and input-stream
receipts. The auxiliary loss cannot detect common error ei=ej and may use state
shortcuts; geometry evaluation holds proprioception and instruction fixed.

PRECHECK before training:6algebra/spec tests; native prefix exact checks; initial
always-on native50x7 identical; lambda0 loss and every parameter gradient match
atol1e-6,rtol1e-5. Five source steps at init(no optimizer updates): all finite,
weighted-pair/base gradient ratio median>=1e-6,maximum<=10,at least1nonzero pair
gradient. These engineering bounds clarify nondegenerate/not-dominating. Failure
stops with evidence, no retuning lambda from appearance scores. Perturb repeats
bit exact; own-fingerprint recomputation and per-frame/input hashes verified.

After both30epoch runs and matched-stream audit PASS, evaluate Frozen/control/
treatment via native BF16 H50/E1/Euler10,master private seed0,always-on SOH,
EMA0,no external gate. Exact same cached pixels/state/instruction/noise per arm.
Distances and all response calculations fp64. Report full50-step errors too.

Acceptance (all must hold; source diagnostic only):
1.Clean214: treatment mean first XYZ drift<=.015 and<=1.1*control (if control0,
 treatment must0). Report mean,p95,max XYZ/rotation,full50 errors/exactness.
2.Geometry: reuse EXACT32 valid offsets in source_contraction_v1/evaluation.json,
9tasks(no task5),not a fresh heldout. Re-render with sim.forward baseline refresh,
unchanged otherqpos/qvel/state/language/contact guards. Need source textures on
actual moved states,not pasted old first-frame images. Clean32: all teacher and
adapted XYZ responses norm>1e-8;median cos>=.99,min cos>=.90,median amplitude
in[.90,1.10]. Also median cos>=control and median abs(log(amplitude))<=control.
Shift64(table+scene pooled):median amplitude in[.75,1.25],median cos and median
abs(log(amplitude)) no worse than BOTH control and FrozenShift. Invalid adapted
zero response gets cosine-1,amplitude0,error+infinity (finite representation in
JSON with validity flag),never removed. Report ALL zero/undefined and tail counts,
per-style tables. Median gate does not certify every case. Teacher-zero response
is undefined and prevents claiming complete coverage. Reference is Clean Frozen
COMMAND response,not correct physical hand motion. No candidate-based exclusions.
3.Generic50: ten source first frames x5forced modes. Private evaluation seeds
90000000+100task+mode,disjoint training seeds; each view separately sampled once.
Positive pooled XYZ AND rotation recovery vsFrozenShift and no net degradation
vscontrol (sum errors<=control for each component). Report all5families.
4.Known textures20: project-known,unused in training,not blind. Bootstrap task
clusters10000 draws seed20261204. Treatment-control normalized XYZ error recovery
advantage lower95%CI>0 AND rotation pooled error no worse than control. Report
both components/CIs,table/scene/all pairs. This defines 'clear net gain'.
No posthoc lambda/data/threshold change. Same source states are development assets,
not independent tasks/pretraining holdouts. Gates do not authorize new blind runs.
