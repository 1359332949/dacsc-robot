# Frozen SOH closeout campaign — 2026-12-01

Status: **COMPLETE — all three stages finished2026-12-01 at18:09:23+08:00; reports and evidence retained.**

## Authorized order

1. Spatial Clean10 + Lighting10, policy seeds0/1/2, Frozen/SOH:60 pairs,120 episodes. Merge with archived Sensor60 + Background30 into150 pairs/300 episodes. Previously accessed Dev, not independent confirmation.
2. Spatial Sensor20 seed0, Frozen/SOH beta1/separately trained beta0:20 matched triplets,60 episodes. This is not an inference-only beta toggle. Equal success does not establish temporal smoothness.
3. Object source init0 Clean10, max280 plus10 warmup; frozen Spatial SOH; new-suite task-LOTO Clean reference and deep gate. Before seeing outcomes, require at least7/10 source Clean successes to proceed to init1 Clean10 + bilateral severity3 Sensor20, Frozen/SOH,60 episodes. Otherwise retain and report weak baseline without tuning. Calibrated transfer, not fully zero-shot.

All inference uses native BF16/CPU pixels,H50/E1/Euler10,noise0,EGL,EMA0. Four workers inside each stage; stages sequential. Arms rotate in balanced order; per-pair or triplet initial state/pixels and CPU/CUDA RNG prefixes checked; bounded legacy one-LSB cache only at identical physical/render state. Atomic per-case writes and resume.

## Frozen assets

- SOH beta1 SHA256: `b4fe1ac8c4d206fa13f445c93b351682a488170de8ac117fb9c799d7145a8ceb`.
- SOH beta0 SHA256: `e409f6bad80083585821b5095dd4157b6d19931e4964a39dd70691be9689fa40`.
- Spatial calibration SHA256: `e573729434d6cdba404d887dc3f685d33b6c67fd6901cd487c512a18fa0ef606`.
- Beta0 checkpoint loader verified `damping_beta==0` and all damping entries exactly1. Both versions are separately trained30-epoch checkpoints.
- Legacy scoring/model files and checkpoints are unchanged; new wrappers only.

## Environment blocker and verified recovery

CUDA/nvidia-smi exposes assigned RTX3090 GPU UUID `GPU-76626fdf-4ab4-ceca-22b5-ca2b4cac31eb`, PCI `0000:1c:00.0`,minor0. CUDA tensor smoke passes.

The container device cgroup permits NVIDIA minor0 read/write, but graphics nodes only `226:3` and `226:130`, corresponding to host GPU minor2/PCI `0000:40:00.0`. NVIDIA minor2 is not readable/writable. Assigned GPU0 graphics nodes `226:1` and `226:128` are denied `EPERM`. Creating matching node names did not change device permissions. No cgroup bypass was attempted.

Default EGL device0 fails initialization. Device1 initializes **Mesa llvmpipe**, not NVIDIA. The initial preflight's reject identity/finite/encoder checks passed under Mesa, so they are retained as invalid-renderer diagnostics, not valid preflight for scored evaluation. NVIDIA-only vendor enumeration returns zero EGL devices. No scored experiment ran during the invalid-renderer diagnosis.

The platform control panel restart alone retained the mismatch. After backing up diagnostics locally, stopping and starting the same instance reassigned the RTX3090 to GPU UUID `GPU-108ca366-ea8d-9f51-9ba9-074ea964722a`, PCI `0000:40:00.0`, with consistent NVIDIA minor2 and DRM226:3/130 read/write permissions. NVIDIA-only enumeration now returns one usable device. The experiment uses the currently allocated card; returning to the old GPU is unnecessary.

Actual GL vendor is `NVIDIA Corporation`, renderer `NVIDIA GeForce RTX 3090/PCIe/SSE2`, version `4.6.0 NVIDIA 595.99.02`. Camera shapes256x256x3 and noise0 verified. CUDA/PyTorch remain2.10.0+cu128. Real NVIDIA safety preflight passed; beta0 damping verified exactly1. Four safety workers launched from the ordered driver. No method or frozen weight was changed. Runtime evidence is `runtime_render_receipt.json` and `recovery_receipt.json`.

New startup guard forces NVIDIA EGL vendor and requires GL vendor `NVIDIA Corporation` and RTX3090 renderer before any worker starts. Never use Mesa results to fill the NVIDIA main table.

## Prepared execution / reporting

Server root `/hy-tmp/patch-diag`; command after platform repair:

```sh
bash /hy-tmp/patch-diag/scripts/run_phase4_closeout_campaign_4workers.sh
```

Driver automatically rechecks NVIDIA rendering before preflight and starts4 workers. Main output `runs/phase4_closeout_20261201`; Object output `runs/phase4_object_transfer_20261201`.

Independent new raw analyzer reproduced archived90-pair outcomes exactly:Sensor12→26/60,rescue19/harm5,p0.006610751152038574;Background13→12/30,rescue3/harm4,p1. All90 archived pairs and33,309 replans pass action/RNG/gate invariants. Historical seed0 records missing outer seed metadata are interpreted from filename in memory only; original raw JSON is unchanged.

Reports include exact two-sided McNemar,10,000 task-cluster bootstrap draws,seed breakdown,subgroups,whole-episode gate acceptance and later-only activation. Zero-discordance intervals are not equivalence proofs. No scheduler or new automation was created.

## Concurrency adjustment

The initial8-worker attempt hit `CUBLAS_STATUS_NOT_SUPPORTED` during one BF16 matrix multiplication while device memory was near capacity. No complete scored pair was produced by that attempt. It was stopped; the immutable original driver remains retained and hashed. The separate `run_phase4_closeout_campaign_4workers.sh` resumes identical per-case work with4 workers, without changing the model, numerical path, references, thresholds or experimental conditions. Four-worker NVIDIA preflight passed.

## Completed results

Spatial combined150 pairs:Clean23→23/30 (0rescue/0harm);Lighting20→17/30 (0/3);Background13→12/30 (3/4);Sensor12→26/60 (19/5);total68→78/150 (22/12),exactp0.121449,task-cluster95%CI[-6.0,+19.33]pp. This combines historical Sensor/Background with the newly completed paired Clean/Lighting cohort, not a new simultaneous150-pair run.

Beta seed0 Sensor20 matched triplets:contemporary Frozen4/20,beta1=9/20,beta0=6/20. Beta1 vs beta0 rescue4/harm1,p0.375,task-clusterCI[-10,+40]pp. Historical seed0 Frozen was3/20;do not substitute that historical denominator into this new ablation. A one-case rerun difference is retained, not silently merged. Separate trained checkpoints do not establish a pure inference-time causal damping effect or temporal smoothness.

Object init0 source Clean10/10. Calibrated transfer init1 seed0:Clean10→9/10 (0rescue/1harm);Sensor3→7/20 (4rescue/0harm),exactp0.125,task-cluster95%CI[+5,+35]pp. Single-seed exploratory positive Sensor signal with Clean harm, not proof of broadly safe transfer or zero-shot performance. The two uncertainty procedures have different behavior at this small sample size; report both.

Object independent raw audit PASS:30pairs,13,576 replans,1,014 same-input rejected-gate exact-action checks,zero RGB cache rounding events;task/sourcefold and checkpoint hashes verified. The executed Object runner retained legacy filename `PHASE4_LIBERO10_TRANSFER.md`;its content and protocol explicitly say libero_object. Exported report is `docs/PHASE4_SOH_OBJECT_TRANSFER.md`. Collector mapping was corrected without changing any experiment code or result.
