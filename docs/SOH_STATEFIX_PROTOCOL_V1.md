# SOH auxiliary training state normalization correction

Authorized experiment: fix only native state preprocessing in training `_flow_velocity`,retain old spectral subspace and initial-Gaussian/random-t surrogate. No subspace recalculation,no new layers,no new task suites,no gate or threshold changes. Same SOHModuleV2,rank16,bases8,six synthetic modes,seed0,AdamW1e-3,30epochs,6420updates,feature/action/identity weights unchanged.

Semantic training change: invoke `policy._prepare_batch(dict(batch))` before `prepare_images/prepare_state`,matching native `select_action`. Raw batch input contract is explicit. Real-model checks capture images,state,language and masks at native `embed_prefix` versus corrected helper and require exact tensor/dtype equality. The helper still uses random t in[0.1,0.9] and initial Gaussian noise; that surrogate issue is a separate future variable.

Subspace SHA256 remains77cd50012ffe62a75cb990c96f790159c76e8e59e0ca9c49ce14813077392c34. Its own missing state normalization is deliberately retained to isolate this change. Old SOH SHA256 remainsb4fe1ac8c4d206fa13f445c93b351682a488170de8ac117fb9c799d7145a8ceb. New checkpoint has a separate path and never overwrites old weights.

## Source identity limitation

Historical source batches were not saved. Logs record214 base frames,per-task counts[15,19,32,15,22,32,22,19,17,21]. The unchanged sampler is replayed on Spatial init0,seed0,frames-per-task32. Every batch and per-task RNG-after state is cached for future exact reuse. Training aborts before optimizer updates if any task count differs. No arbitrary trimming,duplicating or selecting frames to force214 is allowed. Even matching counts cannot prove old pixelwise identity,so an old-checkpoint versus corrected-checkpoint result cannot be described as perfectly data-matched causal attribution. This limitation is retained in reports.

Input consistency assertions run on each task's first and last source batch. The assertion captures native inference without updating model parameters and restores Python/NumPy/Torch CPU/CUDA RNG and native queues afterward.

## Evaluation

User-specified100episodes=50existing Spatial Dev conditions x2arms:oldSOH versus correctedSOH,seed0. Clean10init2,Lighting10init1,Background10init1,Sensor20init1 severity3 bilateral. There is no new Frozen arm;do not substitute previous Frozen counts as a contemporary baseline. K1/EMA0,Layer3 repair,nativeBF16/CPU pixels,H50/E1/Euler10,max220,EGL/noise0.4parallel evaluation workers after training and preflight. Sequential training retains original update order semantics.

Reports:group/subgroup success,rescue/harm/net,exact two-sided McNemar,10000task-cluster bootstrap95%CI,gate rates. All negative outcomes retained. Raw audit checks source cache/hashes,input equality,checkpoint/subspace locks,paired initial pixels and CPU/CUDA RNG prefixes,finite actions and gate formulas. No Blind/Object samples entered training. Previous source-data/train-seed uncertainty must remain explicit.

A finite driver follows source collection/training then evaluation;no recurring automation. Small report package includes code diff,protocol,summary and audits;weights and raw trajectory/source batches remain in a separate evidence archive.

## Execution recovery,2026-12-02

Server training was restarted with per-epoch optimizer/scheduler snapshots (`checkpoint_every=1`);the only additional executed source changes are checkpoint I/O and the corresponding runner argument. Local published source is synchronized to the archived executed files. Current manifest hashes match every executed file. All30 snapshots plus the final checkpoint exist;final checkpoint SHA256871569bfd2e96522f47e5d18dcd9fb1a35354f6275b1ccfe2cdade5064b04044. The existing workers were manually launched; a finite finalizer now waits for those same workers,then runs report/audit. No workers or training are duplicated. Full evidence includes source caches and per-epoch snapshots,so transfer timeouts allow this larger archive;user delivery remains a small reports ZIP.
