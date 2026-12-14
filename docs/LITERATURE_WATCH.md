# Literature Watch — VLA Test-Time Adaptation

## 2026-11-24 — Weekly update

### Executive read

- No independently verified reproduction was found for SALT, Verify-Act-Distill (VAD), or COAST. In the sources checked, SALT and VAD remain arXiv v1 preprints; COAST is arXiv v1 with a NeurIPS 2026 submission noted by a secondary index, but no acceptance was verified. Do not count revisions as new papers.
- The clearest new item is HDH (10 Nov): a lightweight verifier trained on the frozen policy's own success/failure rollouts selects between two sampled chunks. Its project page reports 82.3% mean success on four LIBERO-10 tasks with 5.4% median query-latency overhead. This is outcome-supervised candidate selection, not target-unlabeled TTA.
- PAV (15 Oct) uses terminal-outcome supervision to decide how much of an action chunk to execute. It reinforces that action-prefix validity is different from generation stability, but it does not adapt policy weights.
- **No material evidence this week conflicts with our current conclusions**: interface novelty/statistics are not yet validated as harmful-shift detectors; Clean retention remains unresolved; and no low-rank interface adapter has shown closed-loop SR gains over matched candidate aggregation or SALT-like baselines.

### Paper ledger

#### 1. SALT — Self-supervised Adaptation from Leftover Trajectories

- **Title/authors:** Adapting Vision-Language-Action Models to Unknown Visual Disruptions During Execution — Ahin Lee, Jinwoo Seo, Youngsoo Jang, Taesik Gong.
- **Date/status/ID:** first posted 2026-10-06; arXiv:2610.07946v1, cs.RO; no later version or peer-reviewed venue verified.
- **Supervision:** target-unlabeled self-supervision from the unexecuted remainder of the previous action chunk; no target demos, expert actions, disruption labels, or reward. Gate calibrated on nominal trajectories.
- **Signal/location:** current predicted chunk is aligned against the previous chunk's leftover over the shared future interval; policy parameters are updated toward that leftover, then the chunk is regenerated.
- **Regime/timing/chunk:** online within an episode, with sequential correction propagation. The key transition condition is a shift after a nominal chunk has been generated, so its leftover may retain the pre-shift plan. A shift already present at the first replan removes this anchor and is reported as a weak/no-benefit condition. Exact action horizon and execution stride were not independently extracted from the appendix in this audit; do not assume they match our H/E.
- **Benchmark/results:** LIBERO-10, five persistent visual corruptions. Authors report mean SR 43.9→53.2% (SmolVLA), 58.7→66.0% (GR00T N1.7), and real-robot task progress 0.49→0.61 over digital/physical disruptions. Abstract gives no episode counts, CI, or significance tests.
- **Compute:** update plus policy regeneration at replanning; no verified wall-clock overhead.
- **Code/reproduction:** no official code link or independent reproduction confirmed.
- **Limitations/impact:** closest to our target-unlabeled constraint, but depends on a pre-shift leftover. Our E=H setting may leave no target; a faithful baseline needs an explicit overlap/execution stride and shift timestamp. Retain SALT as a required comparator, but do not infer general robustness from the reported aggregate results. Its nominal gate does not validate our gate.

#### 2. Verify, Act, Distill (VAD)

- **Title/authors:** Verify, Act, Distill: Turning Test-Time Compute into Test-Time Adaptation for Vision-Language-Action Models — Kaneyoshi Hiratsuka, Satoshi Yamamori, Jun Morimoto.
- **Date/status/ID:** first posted 2026-10-10; updated 2026-10-14 per arXiv metadata; arXiv:2610.14885v1, cs.RO. Listed as under review at ICLR 2027 by a secondary index; acceptance not verified.
- **Supervision:** fixed verifier scores candidates; weighted aggregate is executed; observations and aggregated chunks from successful adaptation episodes are distilled. Success/failure episode filtering means this is not strictly target-unlabeled. Verifier's training provenance should be checked before calling it source-only.
- **Signal/location:** aggregated chunk becomes a teacher; standard flow-matching loss updates LoRA parameters in the flow VLA.
- **Regime/timing/chunk:** adaptation from successful episodes, then updated policy is used at inference. Secondary technical summary reports planned chunk H1=50, verifier scores leading H2=10 and executes 10; verify against primary appendix before implementation. Abstract does not define shift timing.
- **Benchmark/results:** all 40 LIBERO tasks, SmolVLA 5k checkpoint. Authors report verifier-free single-candidate SR 54.1→70.6% after 10 episodes/task; applying eight-candidate aggregation to distilled policy gives 76.4→82.3%; LIBERO-Long 44.0→57.8%. Abstract says single-candidate also improves on LIBERO-Plus shifts but gives no Plus-specific numbers. No CI/tests exposed in abstract.
- **Compute:** LoRA training and verifier/candidate costs not quantified in accessible summary; single-candidate inference avoids repeated aggregation but adaptation is not free.
- **Code/reproduction:** no official repository or independent reproduction confirmed.
- **Limitations/impact:** evidence that verifier-generated candidate aggregates can be useful distillation targets, but relies on successful episodes and a verifier. It does not show an unlabeled DINO/interface adapter beats candidate aggregation. Use only as a privileged/success-supervised reference unless exact supervision assumptions can be matched.

#### 3. COAST — Contrastive Conceptor Activation Steering

- **Title/authors:** Contrastive Conceptor Activation Steering (COAST): Unlocking Vision-Language-Action Models through Hidden States — Miranda Muqing Miao, Subin Kim, Brandon Yang, Lyle Ungar.
- **Date/status/ID:** first posted 2026-05-16; arXiv:2605.17144v1 (cs.RO/cs.AI/cs.LG). Secondary index notes submission to NeurIPS 2026; acceptance not verified.
- **Supervision:** few target-task success and failure rollouts; target outcome-labelled, not target-unlabeled.
- **Signal/location:** contrastive conceptors identify success-critical activation subspaces; inference-time steering modifies the action expert's residual/hidden activations. No persistent policy parameter update.
- **Regime/timing/chunk:** per-inference activation steering; not continual mid-episode visual-shift adaptation. Action-chunk horizon/shift timing not specified in abstract.
- **Benchmark/results:** authors claim absolute mean success gains >20 percentage points in simulation and >40 points on real robots across flow VLA, autoregressive VLA, and Diffusion Policy. Abstract does not give sample sizes, task split, uncertainty, or tests. Secondary commentary reports 3 real tasks ×15 trials and early checkpoints on two simulation benchmarks; not verified against primary appendix here.
- **Compute:** conceptor fitting plus activation steering; no verified latency figure.
- **Code/reproduction:** no official code link or independent reproduction confirmed in this audit.
- **Limitations/impact:** supports the hypothesis that action-expert activations contain task-relevant directions, but target success/failure labels violate our core protocol. Treat as privileged diagnostic/oracle reference, not deployable TTA evidence.

#### 4. HDH — Learning Low-Latency Action Verification for Frozen VLAs

- **Title/authors:** Learning Low-Latency Action Verification for Frozen Vision-Language-Action Models — Wen-Han Hsieh, Ken Jiankun Zheng, Chia-Chien Chen, David M. Chan, Trevor Darrell.
- **Date/status/ID:** first posted 2026-11-10; arXiv:2611.14834v1, cs.RO; preprint, no venue verified.
- **Supervision:** offline compact verifier trained from the frozen policy's autonomous rollouts labelled by episode success/failure. Target-task outcome supervision, not unlabeled TTA.
- **Signal/location:** verifier scores two sampled action chunks; frozen VLA remains unchanged.
- **Regime/timing/chunk:** verifier trained offline, applied at each query; project page says execute 8 actions from the higher-scoring chunk. No mid-episode visual-shift experiment.
- **Benchmark/results:** four LIBERO-10 tasks; project page says 50 held-out states × 3 runs/task. Mean SR 78.8% baseline vs 82.3% HDH. Per-task HDH: 76.7±2.5, 97.3±2.5, 72.0±5.9, 83.3±5.0; baseline: 73.3±2.5, 96.0±0.0, 66.0±2.8, 80.0±4.3. ± is SD over three runs, not CI; no significance test shown.
- **Compute:** median/p95 query latency 718/796 ms vs 681/760 ms baseline (+5.4% median).
- **Code/reproduction:** official project page links simulation and real-robot code; author release, not independent reproduction.
- **Limitations/impact:** four tasks and three runs/task in the displayed table; verifier requires labelled rollouts and is not a shift-adaptation method. Add as candidate-verification reference; compare parameter updates against frozen verifier/aggregation controls.

#### 5. PAV — Policy-Aligned Predictive Verification

- **Title/authors:** Policy-Aligned Predictive Verification for Adaptive VLA Action-Chunk Execution — Minkyu Kim, Junhoo Lee, Seungyeon Kim, Suhyun Jeon, Baekseung Kim, Donghoon Han, Nojun Kwak.
- **Date/status/ID:** first posted 2026-10-15; arXiv:2610.21434v1, cs.RO/cs.LG; preprint, no venue acceptance verified.
- **Supervision:** trajectory-level survival labels from terminal task outcomes plus localization prior preserving useful prefixes in failed rollouts. Outcome-supervised verifier, not target-unlabeled.
- **Signal/location:** predicts whether a candidate prefix remains compatible with successful continuation in the VLA's task-conditioned representation; selects execution horizon. VLA weights unchanged.
- **Regime/timing/chunk:** offline verifier training, per-query adaptive execution. Secondary appendix extraction reports LIBERO chunk H=50, prediction stride 5, candidate execution horizons {5,10,...,50}; verify primary PDF before implementing. Not a shift-onset adaptation method.
- **Benchmark/results:** pi_0/pi_0.5 on LIBERO, RoboTwin 2.0 and real manipulation; abstract reports improved success-query trade-off but no numeric table, sample size, CI, or tests. A secondary extraction reports 6,000 LIBERO rollouts (4,200/840/960 split, one seed), not independently checked against primary PDF.
- **Compute:** designed to reduce policy queries via adaptive execution; no verified latency figure.
- **Code/reproduction:** no confirmed official code or independent reproduction found.
- **Limitations/impact:** action-prefix validity is not generation stability, but PAV needs terminal outcome supervision and does not adapt visual features. It makes H/E and execution horizon explicit requirements for any leftover-target experiment.

#### 6. TT-VLA — On-the-Fly VLA Adaptation via Test-Time Reinforcement Learning

- **Title/authors:** On-the-Fly VLA Adaptation via Test-Time Reinforcement Learning — Changyu Liu, Yiyang Liu, Taowen Wang, Qiao Zhuang, James Chenhao Liang, Wenhao Yang, Renjing Xu, Qifan Wang, Dongfang Liu, Cheng Han.
- **Date/status/ID:** first posted 2026-01-11; published ACL 2026, 2026.acl-long.1863.
- **Supervision:** dense step-by-step task-progress reward/weak labels at test time; not target-unlabeled.
- **Signal/location:** progress between adjacent observations drives a test-time RL objective that updates the VLA action policy while retaining pretrained SFT/RL priors.
- **Regime/timing/chunk:** online during deployment; chunk horizon and exact shift timing not stated in ACL abstract.
- **Benchmark/results:** simulated and real-world dynamic unseen scenarios claimed; abstract provides no numerical SR, sample size, or uncertainty.
- **Compute:** online policy optimization adds cost; abstract has no latency/compute accounting.
- **Code/reproduction:** GitHub search surfaced author repository https://github.com/ChangyuLiu2022/TT-VLA; current reproducibility was not audited; no independent reproduction confirmed.
- **Limitations/impact:** reward/progress availability separates it from our no-target-reward protocol. Keep as reward-assisted reference only; disclose whether progress is simulator-derived.

### Cross-paper assessment against project claims

| Question | Evidence this week | Not established |
|---|---|---|
| Do interface statistics identify harmful shifts? | No new paper validates a target-unlabeled interface-statistics gate with Clean false-update/skip accounting. SALT uses leftover/action discrepancy plus nominal calibration, a different signal. | Our residual novelty/channel statistics separate style from task content. |
| Can action-sensitive changes encode useful compensation? | VAD candidate distillation, COAST outcome-labelled activation subspaces, and HDH/PAV action verification show action-dependent signals can help. | An unlabeled shallow DINO/interface adapter infers useful compensation or improves closed-loop SR. |
| Do leftovers require pre-shift nominal chunks? | SALT explicitly relies on a leftover that can preserve a pre-shift plan; no independent reproduction found. | SALT works when shift exists at first observation/replan, or when E=H leaves no target. |
| Do Clean gates really skip updates? | SALT claims nominal-calibrated gating; no independent false-update audit located. | Our gate preserves Clean success. |
| Does low-rank adaptation beat candidate aggregation/SALT? | VAD reports LoRA distillation gains over single-candidate behavior and additional gains from re-aggregation. | Fair superiority over candidate aggregation/SALT under our CoRP location, target-unlabeled constraint, paired episodes and sealed LIBERO-Plus test. |

### Decision rule

Do not change the main experimental plan based on these papers alone. Before promoting a method to the main SR table require: (1) protocol-matched multi-domain LIBERO-Plus shifts and sealed target-test; (2) explicit H, E, overlap, and shift timestamp relative to chunk generation; (3) paired Clean episodes with update/skip rates and Clean SR non-inferiority; (4) frozen, candidate-only aggregation, SALT-like, and adapter comparisons on identical states/seeds; (5) initial-state-clustered uncertainty and update/inference overhead; and (6) an independent rerun or reproducible public implementation.

### Sources

- [SALT — arXiv:2610.07946](https://arxiv.org/abs/2610.07946)
- [Verify, Act, Distill — arXiv:2610.14885](https://arxiv.org/abs/2610.14885)
- [COAST — arXiv:2605.17144](https://arxiv.org/abs/2605.17144)
- [HDH — arXiv:2611.14834](https://arxiv.org/abs/2611.14834) · [project page / code links](https://wen-hanshieh.github.io/hdh/)
- [PAV — arXiv:2610.21434](https://arxiv.org/abs/2610.21434)
- [TT-VLA — ACL Anthology 2026.acl-long.1863](https://aclanthology.org/2026.acl-long.1863/) · [author repository](https://github.com/ChangyuLiu2022/TT-VLA)
- [VAD secondary chunk/setup summary](https://takahiromiki.com/arxiv-digest/paper.html?id=2610.14885)
- [PAV secondary appendix extraction; verify against primary PDF](https://www.paperpeel.com/paper/2610.21434)


## 2026-12-07 — Weekly update

### Executive read

- **Material new comparator: TTA-VLA (RA-L, accepted October 2026).** It is the closest new paper to the project's multi-domain visual TTA objective: a three-observation target trajectory supplies visual/action transition consistency, and a single update changes only the visual projector (<1% of parameters). Authors report mean LIBERO-Plus SR 45.1% → 56.6% across three VLA backbones and six shift types. This is promising evidence for a compact representation-level signal, but it is not independent reproduction and the paper's adaptation protocol is not directly transferable to frozen CoRP.
- **M²AdaptVLA (arXiv:2611.34560, 25 Nov) adds a distinct dynamics/contact result.** Measured wrench prediction error drives a low-rank update through the final denoising step; reported real-world contact-shift improvement is 85.0% → 97.5% on whiteboard wiping, at 159.5 ms/update on RTX 5090. This supports sensor-prediction self-supervision in a force-equipped setting, not visual interface statistics.
- **VAD's full paper materially sharpens the earlier abstract-level read:** it explicitly separates generation horizon H1=50 from execution horizon H2=10; the policy is updated once after K=10 adaptation episodes/task, with no updates during held-out evaluation. Clean LIBERO has 50 held-out episodes/task and 500/suite. Its strongest evidence is therefore episodic, outcome-filtered distillation—not continual unlabeled TTA.
- SALT (2610.07946), COAST (2605.17144), and VAD (2610.14885) show no verified new arXiv version, venue acceptance, official implementation, or independent reproduction in this week's source check. Revisions are not counted as new papers.
- **No material evidence this week overturns the project's current conclusions.** TTA-VLA is a serious new representation-alignment comparator, but does not establish that our interface statistics are a harmful-shift detector, that our Clean gate safely skips updates, or that a low-rank CoRP adapter beats candidate-only aggregation/SALT on matched LIBERO-Plus episodes.

### New and materially clarified papers

#### 1. TTA-VLA — Can Vision-Language-Action Models Adapt to Visual Perturbations Using a Test-Time Trajectory?

- **Authors:** Jiho Lee, Heayoun Choi, Eunwoo Kim.
- **Date/status/URL:** RA-L preprint marked “accepted October 2026”; lab publication list currently lists RA-L 2027. No arXiv identifier surfaced in this audit. [Paper PDF](https://tta-vla2.github.io/assets/tta-vla_paper.pdf) · [lab publication record](https://airlab.cau.ac.kr/publications/international-publications).
- **Supervision:** target-unlabeled trajectory self-supervision; no expert actions/labels for the adaptation objective. It uses the task-language instruction as a semantic anchor. Adaptation trajectory can be random-action, policy-generated, or replayed demonstration; the method's trajectory-source ablation reports similar results.
- **Signal/location:** align temporal changes in visual-projector features and action/LLM features, anchored by task-language embedding. Only the visual projector is updated; all other VLA components remain frozen. One batch-size-1 update step after three sequential observations; projector is reported as <1% of model parameters.
- **Regime/timing/chunk:** one-shot calibration/update from a short test-time trajectory, then evaluate the adapted policy; not demonstrated as continual per-replan adaptation. Three observations are sampled sequentially. The paper does not specify an action-chunk generation/execution horizon or a mid-chunk shift timestamp; the random trajectory is collected in valid action bounds.
- **Benchmark/results:** LIBERO-Plus, six visual shift axes (background, camera, lighting, robot initial state, sensor noise, object layout), approximately 353 tasks on average across Object/Spatial/Goal variants. Table I reports OpenVLA 19.2→30.1%, OpenVLA-OFT 70.9→77.5%, π0 45.2→62.1%; pooled reported mean 45.1→56.6%. Simulation table gives rates averaged across variants but does not state episode n/CI/tests in the accessible report. Real-world four tabletop tasks; OpenVLA 51→83%, π0 61→76% under shifts; five evaluation trials under perturbation settings, standard errors reported. π0 excludes Pull and camera perturbations.
- **Compute:** one gradient update with batch size 1; no wall-clock latency or GPU overhead quantified. Claims “without extensive computational overhead” but this is not a measured latency result.
- **Code/reproduction:** paper/project page and PDF available; no public code link found in the paper or project-page checks. No independent reproduction found.
- **Limitations/impact:** This is the strongest new conceptual comparator for our visual route: it tests temporal cross-modal alignment rather than image-statistic novelty. But it updates a projector in OpenVLA/OpenVLA-OFT/π0, uses three observations and one update, and does not establish a continual Clean-safe gate. Its relatively small gains on some shifts (e.g. OpenVLA camera 1.2→2.7%, robot initial state 3.7→11.3%) also show that adaptation does not remove severe failure. Reproduce only as a clearly labelled comparator after mapping accessible CoRP features and preserving our no-target-outcome protocol.

#### 2. M²AdaptVLA — Multimodal Memory-Augmented Vision-Language-Action Model with Predictive Test-Time Adaptation

- **Authors:** Liufan Tan, Tong Wang, Yuehao Yin, Jian Chen, Yihang Yin, Ying Qu, Wenyu Li, Ruyi Gan, Hao Wang.
- **Date/status/URL:** first posted 2026-11-25; arXiv:2611.34560v1, cs.RO; preprint, no venue acceptance verified. [arXiv](https://arxiv.org/abs/2611.34560) · [project page](https://tlf-tlf.github.io/M2AdaptVLAPage/).
- **Supervision:** online measured wrench targets provide self-supervision for contact/dynamics prediction; not purely visual and not available in our current CoRP protocol unless wrench sensing is explicitly part of the deployment observation. The overall model also uses task demonstrations for training/memory.
- **Signal/location:** auxiliary future-wrench prediction error; low-rank policy adapters are updated by backpropagating only through the final denoising step. Separate visual TTT memory and wrench-history context gate are architectural components, not the same adaptation signal.
- **Regime/timing/chunk:** continual/online memory over sequential observations; predictive adapter updates at test time. Action chunk horizon/execution stride and visual-shift timestamp are not specified in the accessible abstract/project summary.
- **Benchmark/results:** eight real bimanual tasks; authors report 82.71% mean SR and +31.46 points over strongest baseline, with 5,953 demonstrations. On contact-shifted whiteboard wiping, TTA improves 85.0→97.5%; all 24 layers adapted gives 87.5%. Each task reportedly has 20–30 trials; no CI/SE is surfaced in the summary. These are author-reported, not independently reproduced.
- **Compute:** 159.5 ms per update on RTX 5090; maintaining both visual and wrench memories increases inference latency.
- **Code/reproduction:** project page available; no public code/data release confirmed in this check; no independent reproduction found.
- **Limitations/impact:** useful evidence that an auxiliary sensor prediction residual can support a small online adapter and that restricting update depth matters. It does not show visual DINO/interface residuals identify harmful shifts; force signals are physically grounded targets and the evaluated shift family is narrow. Treat as a dynamics-assisted comparator, not evidence for our present visual-only method.

#### 3. VAD — Verify, Act, Distill: newly checked full-protocol details

- **Authors/date/status/URL:** Kaneyoshi Hiratsuka, Satoshi Yamamori, Jun Morimoto; first posted 2026-10-10, arXiv:2610.14885v1, cs.RO; paper labels itself preprint under review at ICLR 2027, not accepted. [arXiv](https://arxiv.org/abs/2610.14885) · [full-text mirror used to inspect appendix](https://borowiecki.dev/pdf/2610.14885).
- **Supervision/signal/location:** fixed verifier is source/offline supervised to rank candidate chunks using RMSE to recorded action steps; at adaptation, weighted candidate aggregate is executed and only successful episodes' observations/aggregated chunks are distilled with flow-matching loss into action-expert LoRA. Thus the update buffer is target-success filtered, not target-unlabeled. Offline verifier training uses official LIBERO demonstrations plus newly collected successful rollouts; this is not source-clean-only evidence.
- **Regime/chunks/timing:** episodic per task. SmolVLA generates H1=50 steps, scores/executes H2=10, then replans. K=10 adaptation episodes/task; LoRA/buffer reset per task; update once after collection; no updates during held-out evaluation. No controlled mid-episode visual-shift onset experiment.
- **Benchmark/results:** Clean LIBERO 40 tasks; evaluation seeds 10–59, 50 episodes/task, 500/suite. SmolVLA 5k average SR: Base 54.1%, Agg-8 76.4%, Distill single candidate 70.6%, Distill+Agg-8 82.3%. On LIBERO-Plus, 105 tasks/suite with seeds 10–19 for Base/Agg-8 (n=1,050/suite); distilled model only first 35 tasks/suite (n=350/suite), not guaranteed category-balanced. On common subset, single-candidate distillation gain +3.9±1.4 points (SEM over tasks; 43/74/23 positive/zero/negative); aggregation gain over original Agg-8 only +0.6±1.2 (34/76/30). This is an important correction to reading the abstract as a large robust plus-shift gain.
- **Compute/code/reproduction:** offline verifier trained 60k steps in one reported setup; online adaptation adds 10 episodes/task and LoRA optimization, while single-candidate deployment removes repeated verifier/aggregation overhead. No official repository or independent reproduction found.
- **Impact:** VAD now gives a strong explicit candidate-only baseline and clean horizon accounting. It also shows success filtering and TTC aggregation explain much of the reported benefit: self-imitation without verifier reaches 63.7% vs 70.6% VAD, and common-subset LIBERO-Plus aggregated gain is small. It is not a valid target-unlabeled competitor, but any CoRP adapter claim must beat candidate-only aggregation under matched states/seeds and report target outcome use.

### Followed papers: status check

- **SALT, arXiv:2610.07946:** still v1 (first posted 2026-10-06); no verified code release or independent reproduction found. Core requirements unchanged: overlap between generation and execution horizons, a previous chunk with leftover actions, and shift onset after a nominal chunk was formed. No new Clean false-update/skip audit.
- **COAST, arXiv:2605.17144:** still v1 (first posted 2026-05-16); no verified code release/reproduction or venue acceptance. Still uses target success/failure rollouts to form conceptors and is outside the target-unlabeled protocol.
- **VAD, arXiv:2610.14885:** still v1; full appendix now confirms H1=50/H2=10 and episodic K=10 update, plus the nontrivial LIBERO-Plus common-subset result above. No official code or independent reproduction located.

### Impact on our claims and experiments

| Project question | New evidence | What remains unproven |
|---|---|---|
| Do interface statistics identify harmful shifts? | TTA-VLA finds a temporal visual/action transition consistency signal across six visual shift families. | That raw DINO patch/interface statistics distinguish harmful shift from task-state variation, or provide a Clean-safe trigger. |
| Can action-sensitive changes encode useful compensation? | TTA-VLA aligns visual/action transitions; M²AdaptVLA uses measured wrench prediction error; VAD turns selected action chunks into LoRA teachers. | That our CoRP action sensitivity identifies a stable, unlabeled, geometry-preserving correction direction. |
| Are leftovers dependent on pre-shift nominal chunks? | SALT's transition-anchoring assumption remains unchanged; VAD instead has H1/H2 overlap but uses verifier/success labels. | SALT validity at first-observation shift or E=H; no new independent test. |
| Do Clean gates actually skip updates safely? | TTA-VLA uses one short calibration update; VAD is episodic and evaluates a frozen adapted checkpoint; M²AdaptVLA uses sensor prediction. | None supplies our required per-episode Clean false-update/skip accounting and paired Clean non-inferiority. |
| Does low-rank interface adaptation add value beyond candidate aggregation/SALT? | VAD reports candidate aggregation 76.4% and distillation 70.6% (single candidate), 82.3% with re-aggregation on clean LIBERO; common-subset plus aggregate delta only +0.6±1.2. | No matched CoRP/LIBERO-Plus experiment compares candidate-only, SALT-like leftover, and low-rank interface adapter under identical seeds and supervision. |

**Decision:** no main-plan change. TTA-VLA merits a paper-level comparator/protocol audit, not immediate implementation as a new main method. Preserve the existing requirement: same multi-domain LIBERO-Plus states/seeds, explicit H/E/overlap/shift timestamp, sealed target-test, paired Clean update/skip and SR accounting, Frozen vs candidate-only vs SALT-like vs adapter, cluster-aware uncertainty, and measured update/inference overhead. A paper's reported aggregate gain is not sufficient to relax these gates.

### Sources checked this week

- [TTA-VLA full RA-L preprint PDF](https://tta-vla2.github.io/assets/tta-vla_paper.pdf) · [lab publication listing](https://airlab.cau.ac.kr/publications/international-publications)
- [M²AdaptVLA arXiv:2611.34560](https://arxiv.org/abs/2611.34560) · [project page](https://tlf-tlf.github.io/M2AdaptVLAPage/)
- [VAD arXiv:2610.14885](https://arxiv.org/abs/2610.14885) · [full-text appendix mirror](https://borowiecki.dev/pdf/2610.14885)
- [SALT arXiv:2610.07946](https://arxiv.org/abs/2610.07946)
- [COAST arXiv:2605.17144](https://arxiv.org/abs/2605.17144)
- [R2-VLA arXiv:2611.26438](https://arxiv.org/abs/2611.26438) — expert-correction/retrieval regime; excluded from the core ledger because it requires expert demonstrations/corrections and does not address target-unlabeled visual adaptation.


## 2026-12-14 — Weekly update

### Executive read

- **Material new signal: TRACE (4 Dec, arXiv:2612.06941).** Action-to-action attention maps inside each chunk, and their evolution across replans, predict rollout failure. This is the closest new evidence that structured action-sensitive internal changes contain useful execution information. However, TRACE is trained with rollout success/failure labels and predicts failure; it does not identify visual domain shift or adapt the policy.
- **Materially updated: CheckVLA v2 (7 Dec, arXiv:2607.26789v2), accepted to AAAI 2027 per arXiv comments.** It combines action-conditioned world-model prediction, episode-level conformal calibration, and in-chunk suffix repair. Its controlled RoboCasa365 study reports +8.5 points over invocation-matched periodic replanning, with paired tests and explicit clean false-intervention accounting. This is stronger evidence for action-conditioned risk monitoring and safe intervention calibration, but it is a large, separately trained verifier/world-model system using training-side outcome/perturbation labels—not unlabeled interface TTA.
- **CoRGI (4 Dec, arXiv:2612.06850) adds a tail-conditioned continuation mechanism** after collision-aware action correction. It is relevant to leftover/chunk continuity, but the tail is used for latent initialization, not as a self-supervised adaptation target.
- **No material evidence this week conflicts with the project's current conclusions.** No new result validates a target-unlabeled DINO/interface-statistics gate, proves Clean-safe parameter adaptation, or shows a low-rank interface adapter beating candidate-only aggregation/SALT under matched CoRP/LIBERO-Plus conditions.
- SALT (2610.07946), VAD (2610.14885), and COAST (2605.17144) remain arXiv v1 in the source checks; no confirmed official code release or independent reproduction was located. No revision is counted as a new paper.

### New or materially updated work

#### 1. TRACE — Tracking Intra- and Inter-Chunk Evolution via Action-to-Action Attention for VLA Failure Detection

- **Authors/date/status/URL:** Mingxiang Shen, Tianhao Lyu, Yutong Fu, Yuting Chen, Qingchen Li, Guanglei Ding, Jiajia Chen, Yijia Zhang, Guanghui He, Ningyi Xu. First posted 2026-12-04; arXiv:2612.06941v1, cs.RO; preprint, no venue acceptance stated. [arXiv](https://arxiv.org/abs/2612.06941).
- **Supervision regime:** source/offline supervised failure detector trained with rollout-level success/failure outcomes; successful episodes are negatives and failed episodes positives. Progress head also uses normalized time on successful rollouts. These are task-outcome labels, not target-unlabeled adaptation; simulator labels appear to supply the simulation outcomes. The paper also evaluates real-robot trajectories.
- **Adaptation signal/location:** no policy adaptation. Reads action-to-action self-attention maps from a selected action-expert layer, averaged over denoising steps. A small CNN encodes intra-chunk relations; a causal Transformer tracks their evolution across replanning steps and predicts failure risk/progress. Authors report replacing attention maps with pooled hidden states reduces detection performance.
- **Regime/chunk/shift timing:** continual online monitoring at each replan, but detector weights are trained offline and frozen at deployment. Policy chunk length is H; the controller executes the first Δr actions before replanning (five actions/replan in the deployment-efficiency experiment). No visual-shift onset intervention is studied; the target is impending task failure, not domain-shift detection.
- **Benchmark/results:** LIBERO-10 seen/unseen split holds out tasks {0,3,9}; also cross-suite Goal/Object/Spatial and RhinoVLA. On π0, AUC/bACC/TWA are .992/.965/.821 seen and .975/.904/.674 unseen. On π0.5: .990/.934/.699 seen and .964/.864/.616 unseen. Cross-suite unseen AUC: LIBERO-10 .987, Goal .825, Object .938, Spatial 1.000 (three seeds). Paired comparison against Robometer uses 200 LIBERO-10 rollouts: AUC .982 vs .968, bACC .935 vs .895, TWA .705 vs .651. Operating-point audit on 500 rollouts (413 successes, 87 failures) shows 93.1% recall at 1.9% FPR for a conservative threshold; alternative point yields 98.9% recall at 12.1% FPR. Real robot: 30 held-out AgiBot trajectories, AUC .995, bACC .988, TWA .688. Three-seed unseen test group contains 315 rollouts but only 33 failures; authors note an additional 100-rollout online spot check has only four unseen failures.
- **Compute:** 542,562 detector parameters, +0.015% relative to policy and 21 MiB GPU memory; 0.28 ms/replan on RTX 5090. Throughput 25.1 Hz with TRACE vs 25.2 Hz policy-only. No extra policy queries.
- **Code/reproduction:** no official repository link was found in the arXiv paper or project search; CatalyzeX lists “request code,” not a public release. The paper reports reproduced baselines and multiple seeds, but no independent external reproduction was found.
- **Limitations/impact:** strongest new evidence that action-expert internal structure can reveal execution health, and that full attention-map relations outperform pooled hidden-state statistics for this supervised detection task. It does not show that attention drift is caused by visual shift, nor that a target-unlabeled statistic can tell harmful visual shift from normal phase/state changes. The need for episode outcomes is a protocol mismatch. Treat as a diagnostic upper-bound/reference, not deployable TP-TVA.

#### 2. CheckVLA — Execution-Time Verification with Action-Conditioned World Model for Long-Horizon Mobile Manipulation (v2)

- **Authors/date/status/URL:** Yushan Liu, Peibo Sun, Xintao Chao, Zhenyang Yang, Yifan Xie, Lingfeng Zhang, Shoujie Li, Chenyu Tang, Fang Chen, Xiao-Ping Zhang, Wenbo Ding. First posted 2026-07-29; v2 revised 2026-12-07; arXiv:2607.26789v2, cs.RO. arXiv comments state accepted to AAAI 2027. [arXiv v2](https://arxiv.org/abs/2607.26789) · [HTML full text](https://arxiv.org/html/2607.26789v2).
- **Version change:** this week's material event is v2 plus stated AAAI 2027 acceptance. Do not count it as a new paper. v2 gives substantially more protocol, false-alarm, perturbation-phase, repair, latency, and ablation detail than the earlier abstract-level record.
- **Supervision regime:** the risk head is trained offline using nominal-success episodes, natural failures, and onset-annotated physical perturbations; success and benign deviations are negatives, with supervision restricted to pre-failure evidence. The action policy uses Human300 demonstrations; verifier auxiliary rollouts are from training-side tasks/scenes. This is source/training-side outcome and perturbation supervision, not target-unlabeled TTA. Conformal calibration uses 400 nominal-success episodes disjoint from the risk-statistics fit.
- **Adaptation signal/location:** frozen V-JEPA 2-AC encoder plus action-conditioned latent prediction compares expected consequences of the committed action chunk with observed feature evolution. A causal risk head triggers repair. The π0.5 policy is extended with a gated episodic keyframe bank and rewrites only the executable suffix; the underlying policy is not online fine-tuned. Adaptive reference retention uses the old chunk and calibrated risk exceedance.
- **Regime/chunk/shift timing:** continual within-episode execution monitoring and repeated suffix repair; no cross-episode policy-weight adaptation. π0.5 chunk H=50, 10 Hz execution, nominal latency d_lat=3 control steps. Illustrative perturbation occurs at step 15 inside a chunk; trigger at step 20, suffix deployment at step 23 after latency. The controlled perturbation study spans navigation, pre-contact alignment, post-grasp transport, and appliance interaction.
- **Benchmark/results:** RoboCasa365, 365 tasks/2,500 kitchens; policy tested on 18 Atomic-Seen, 16 Composite-Seen, 16 Composite-Unseen tasks, with task-scene-initialization grouped splits. Controlled build-up uses 1,500 paired episodes (3 seeds × 50 tasks × 10). Invocation-matched periodic replanning: 27.6%; full CheckVLA: 36.1% (+8.5 pp; exact McNemar p=7×10^-19). Reported 95% intervals include exact binomial for FWER and hierarchical paired bootstrap for repair/horizon effects. At target 5% episode FWER, full action-conditioned verifier has 77.9% timely recall vs 48.6% observation-only and 37.9% action-shuffled; perturbed success 47.6% vs 35.2% and 31.0%. In 1,800 nominal episodes, empirical FWER is 4.8% for full method; 4.8% of clean episodes receive intervention and reported harm is 2.1%. On held-out natural executions success rises 61.4→68.9% with 2.7% harm.
- **Compute:** monitor is 88.4M trainable parameters, 16.9 GFLOPs/step, 16.4 ms p95; total wall-clock 1.18× open-loop. GPU contention changes policy-call p50 from 276 to 286 ms. Adaptive suffix guidance adds 2.1 ms/call; RTC-style prefix inpainting is reported at roughly 2.5× per flow integration step. Thus safety calibration is explicit but not computationally free.
- **Code/reproduction:** arXiv v2 full text and author material are public; no official source-code repository link or independent reproduction confirmed in this check. Internal controlled paired experiments are detailed, but are still author-reported.
- **Limitations/impact:** most directly relevant to the question “does action-conditioned evidence beat observation novelty?” Its matched controls support that claim in RoboCasa365 and show an episode-level first-intervention guarantee under exchangeability with nominal calibration. But that guarantee explicitly does not cover shifted distributions, failure recall, post-repair safety, or repeated interventions. Clean episodes still have 4.8% first interventions and 2.1% harm. It is not evidence for an unlabeled CoRP feature gate: it uses a separately trained world model, labelled rollouts, auxiliary perturbations, and a much larger monitor. Useful as a high-cost supervised upper-bound for action-conditioned risk and as a model for reporting false-intervention/harm separately.

#### 3. CoRGI — Collision-Aware VLA Replanning via Adaptive Guidance and Tail-to-Latent Initialization

- **Authors/date/status/URL:** Jumin Lee, Taeyeon Kim, Sebin Lee, Taegeun Yang, Youngju Na, Sung-eui Yoon. First posted 2026-12-04; arXiv:2612.06850v1, cs.RO/cs.CV; preprint. [arXiv](https://arxiv.org/abs/2612.06850) · [project page](https://sglab.kaist.ac.kr/CoRGI/).
- **Supervision regime:** trained policy demonstrations plus collision geometry/robot–obstacle clearance for adaptive collision guidance. The method relies on geometric distance information; this is not target-unlabeled visual TTA and may be privileged relative to an RGB-only deployment.
- **Adaptation signal/location:** Adaptive Collision Guidance (ACG) adjusts correction strength from predicted robot–obstacle surface clearance during action generation. Tail-to-Latent Initialization (TLI) predicts the next flow sampler's initial latent from the unexecuted tail and current VLM features. The VLA weights remain frozen.
- **Regime/chunk/shift timing:** per-replan inference-time correction; tail is carried after partial chunk execution and reused at the next replan. This is a mid-execution obstacle-introduction setting, but exact H, execution stride, and onset-relative-to-chunk schedule were not confirmed in the accessible paper/project material.
- **Benchmark/results:** SafeLIBERO (Spatial/Object/Goal/Long, two obstacle levels), LIBERO-Safety, and real PiPER. Project page shows qualitative rollout comparisons; a secondary paper summary reports SafeLIBERO π0.5 mean task SR 72.25% and safe SR 65.62%, vs baseline safe SR 11.88%; LIBERO-Safety safe SR 64.4% vs 61.6%; real robot examples show task-specific safe-SR gains (e.g. 4→64% button pressing, 0→72% cube placement under box obstacle). Sample sizes and uncertainty were not confirmed from primary accessible material; treat numeric details as secondary-source extraction, not independently verified evidence.
- **Compute:** adds collision-guidance and latent-initialization operations; no measured wall-clock overhead found in accessible sources.
- **Code/reproduction:** public project page with paper and demonstrations; no public code link or independent reproduction confirmed.
- **Limitations/impact:** relevant to chunk continuity and task-preserving correction, but its tail is an initialization prior—not a self-supervised target used to update policy weights. Geometric clearance is a stronger physical signal than our RGB-only interface statistics. It does not validate SALT's leftover-supervision assumption or our TTA gate.

#### 4. Scaling Gain Estimator (SGE) — Learning to Allocate Test-Time Compute Dynamically for Vision-Language-Action Models

- **Authors/date/status/URL:** Yangchenchen Jin, Yuning Han, Yudong Liu, Yunze Man, Lin Duan, Tamer Kahveci, Hongxu Yin, Jingwei Sun. First posted 2026-12-02; arXiv:2612.02941v1, cs.RO/cs.AI/cs.CV; preprint. [arXiv](https://arxiv.org/abs/2612.02941) · [project page/code and demos](https://yangchenchen-jin.github.io/SGE-page/).
- **Evidence level:** abstract/project-page level in this pass; detailed paper tables and sample counts were not independently extracted.
- **Supervision/signal/location:** a lightweight linear estimator on frozen VLA representations predicts whether candidate sampling/selection (test-time scaling) will improve success at the current step. Trained from binary success/failure feedback on TTS rollouts; no demonstrations or state resets claimed. This is target-outcome feedback, not target-unlabeled adaptation. VLA parameters remain frozen.
- **Regime/chunk/timing:** per-step adaptive allocation of extra candidate compute; not a policy-weight update. Action chunk horizon and shift timing not specified in the abstract.
- **Benchmark/results/compute:** authors report improved success and execution efficiency over always-on TTS in simulation and real-world settings, but exact SR, n, uncertainty, and latency values were not verified in this pass. The stated goal is to apply TTS selectively rather than at every step.
- **Code/reproduction/limitations:** project page says code and demo videos are available; independent reproduction not found. Keep as an important candidate-only/compute-allocation comparator, but do not treat its success-feedback-trained gate as a Clean-safe unsupervised TTA signal.

### Additional abstract-level watchlist (not promoted to full evidence)

- **WAIT — Introspective Features for Failure Prediction in Vision-Language-Action Models**, Ziyao Shangguan, Ann Song, Tesca Fitzgerald; 2026-12-03; [arXiv:2612.06308](https://arxiv.org/abs/2612.06308). Proposes World Sensitivity, Attention-Attribution Agreement, Internal Coordination, and Temporal Consistency features with episode-outcome labels. Three policy families/two LIBERO-based settings claimed. Full sample sizes, SR-independent detector metrics, latency, and code were not verified here. It overlaps conceptually with TRACE; do not count it as evidence of target-unlabeled visual-shift detection.
- **How Far Next: Interaction-Guided Adaptive Action Chunking for Vision-Language-Action Policies**, Ruoyu Wang et al.; first posted 2026-12-11; [arXiv:2612.16123](https://arxiv.org/abs/2612.16123). Abstract proposes an initial execution horizon from candidate disagreement and a hidden semi-Markov model driven by gripper feedback and wrist images. This is a chunk-scheduling paper, not parameter TTA. Abstract says code will be released upon acceptance; no quantitative protocol details were verified in this pass.

### Followed-paper status: SALT, VAD, COAST

- **SALT — arXiv:2610.07946:** no new arXiv version, official code release, or independent reproduction confirmed this week. The required pre-shift leftover/overlap condition remains unchanged; no new test of first-observation shift or E=H/no-leftover operation. No independent Clean false-update/skip audit found.
- **Verify, Act, Distill — arXiv:2610.14885:** still v1; no verified official code or independent reproduction. Prior full-protocol findings remain: H1=50/H2=10, 10 successful adaptation episodes/task and success-filtered LoRA distillation; this remains outside strict target-unlabeled TTA.
- **COAST — arXiv:2605.17144:** still v1; no verified official implementation or independent reproduction, and no acceptance status confirmed. Target success/failure rollouts remain necessary for conceptor construction; retain as privileged diagnostic only.

### Impact on our claims/experiments

| Project question | This week's evidence | What it does not establish |
|---|---|---|
| Can internal statistics identify harmful shift? | TRACE shows temporal action-attention structure carries failure-predictive information; CheckVLA shows action-conditioned predicted-vs-observed consequences outperform observation-only novelty at matched episode FWER in RoboCasa365. | Neither establishes that DINO patch/interface statistics identify visual shift, separate it from task-state change, or trigger a safe unlabeled update. |
| Can action-sensitive changes encode useful compensation? | TRACE and CheckVLA show action-conditioned internal/causal signals can support failure monitoring and intervention. CoRGI shows a previous chunk tail can help initialize continuation after correction. | No paper proves that our CoRP action-sensitive deltas yield a stable geometry-preserving compensation direction without outcome labels or privileged geometry. |
| Must leftover targets come from pre-shift nominal chunks? | CoRGI uses the tail as a next-chunk latent prior; SALT uses it as the self-supervised target. These are distinct mechanisms. | CoRGI does not test SALT's transition-anchoring claim. No new result establishes SALT without a pre-shift chunk/overlap or at first-observation shift. |
| Do Clean gates really skip updates? | CheckVLA gives explicit nominal first-intervention calibration and reports 4.8% Clean interventions/2.1% harm, with 4.8% episode FWER on 1,800 nominal episodes. | Its guarantee is limited to nominal-success exchangeability and first intervention; it is supervised and does not establish our Clean-safe target-unlabeled gate. |
| Does low-rank interface adaptation beat candidate aggregation/SALT? | SGE adds a success-feedback-trained estimator for when candidate aggregation is useful; VAD remains the success-filtered distillation reference. | No matched CoRP experiment compares Frozen, candidate-only/SGE-style selection, SALT-like overlap, and low-rank interface adaptation under identical multi-domain LIBERO-Plus states/seeds. |

**Decision:** no main-plan change. The highest-value use of TRACE/CheckVLA is to sharpen a separate *risk-signal audit*: distinguish task-failure prediction from visual-shift detection, use action-conditioned controls against observation-only statistics, and report false interventions and harm on paired Clean episodes. Keep this diagnostic separate from the primary TP-TVA claim. Any method promotion still requires multi-domain LIBERO-Plus, sealed target-test, explicit H/E/overlap/shift timestamp, identical paired states/seeds, Frozen/candidate-only/SALT-like/adapter comparisons, cluster-aware uncertainty, Clean update/skip accounting, and measured overhead.

### Sources checked this week

- [TRACE — arXiv:2612.06941](https://arxiv.org/abs/2612.06941)
- [CheckVLA v2 — arXiv:2607.26789](https://arxiv.org/abs/2607.26789) · [full text](https://arxiv.org/html/2607.26789v2)
- [CoRGI — arXiv:2612.06850](https://arxiv.org/abs/2612.06850) · [project page](https://sglab.kaist.ac.kr/CoRGI/)
- [Scaling Gain Estimator — arXiv:2612.02941](https://arxiv.org/abs/2612.02941) · [project page](https://yangchenchen-jin.github.io/SGE-page/)
- [WAIT — arXiv:2612.06308](https://arxiv.org/abs/2612.06308)
- [How Far Next / IGAC — arXiv:2612.16123](https://arxiv.org/abs/2612.16123)
- [SALT — arXiv:2610.07946](https://arxiv.org/abs/2610.07946)
- [VAD — arXiv:2610.14885](https://arxiv.org/abs/2610.14885)
- [COAST — arXiv:2605.17144](https://arxiv.org/abs/2605.17144)
