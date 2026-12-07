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
