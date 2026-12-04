# Literature and identifiable evidence, 2026-12-04

Primary HTML inspected directly; identifiers, fetch hashes and exact titles are
in data/smolvla_border_probe_v1/literature_receipt.json. These are research
comparisons, not claims of a complete2026 survey or proof that all TTA fails.

| Work | What the primary paper actually contributes | What does not follow |
|---|---|---|
| DTP,2601.16065, *DTP:A Simple yet Effective Distracting Token Pruning Framework for Vision-Language Action Models* | Prompt–image relevance constructs important regions; action attention identifies over-attended distractors; pruning uses their intersection. Method3.1–3.3. | Border similarity is not the same as instruction relevance; its success does not certify our mask or all blur failures. |
| TauPrune,2611.31954, *Perception Is Enough, at the Right Scale: Scale-Adaptive Token Pruning for Vision-Language-Action Models* | Perceptual scale is controlled by a temperature updated online; robot-state changes and action magnitude regulate the adjustment; asynchronous reuse reduces cost. Method3.3–3.5. | This is not a purely static routing method, and its speed/retention results do not establish background robustness for our mechanism. |
| T³VF,2605.08215, *Test-Time Training for Visual Foresight Vision-Language-Action Models* | Predicted–attained visual correspondence supplies online supervision; adaptive update filtering explicitly addresses visual-prediction versus action-error ambiguity. Method3.2–3.3. | Corrupted observations can limit the proxy, but that is not proof the method must drift under every persistent corruption. |
| VANE,2608.09448, *VANE: Reliable Test-Time Training for Vision-Language-Action Models via Future Visual Representation Prediction* | Future visual evidence helps validate proposed prompt updates. | Parameter rollback cannot undo an already executed physical action; a verification proxy is not guaranteed task success. |
| SALT,2610.07946, *Adapting Vision-Language-Action Models to Unknown Visual Disruptions During Execution* | Uses overlapping action predictions over replans as adaptation signal. | Overlap depends on H−E: SmolVLA H50/E1 has49; CoRP H=E12 has0. Cold-start limitations do not establish universal failure of every online method. |
| Dune,2611.25400, *Dune: A Zeroth-Order Optimizer with Time-Conditioned Historical Error Regression for VLA Test-Time Adaptation* | A zeroth-order optimizer combines activation perturbation estimation and time-conditioned historical error regression. Method4.1–4.3. | It should not be reduced to a generic two-frame visual-difference loss. |

Primary sources: https://arxiv.org/html/2601.16065 ;
https://arxiv.org/html/2611.31954 ; https://arxiv.org/html/2605.08215 ;
https://arxiv.org/html/2608.09448 ; https://arxiv.org/html/2610.07946 ;
https://arxiv.org/html/2611.25400 .

## Questions that must be answered in stages

1. Does a spatial heuristic identify task-irrelevant information, or merely
   smooth/attenuate all visual conditioning? This probe compares matched-mean
   uniform and histogram-preserving permutation controls. A heatmap is not
   segmentation ground truth. Deep token semantics are contextualized.
2. Can the intervention preserve task geometry? Measure XYZ and rotation
   separately and absolute Clean drift. Neither first-frame closeness nor an
   attractive heatmap is a closed-loop success result.
3. Is the interface the actual one? Native SmolVLA pixel-shuffle/MLP connector
   is not an attention module. The bias must reach cached-prefix reads during
   Flow as well as prefix prefill, without changing causal/padding structure.
4. Can a future proprioceptive observer identify the correct target? Not by
   itself. Two different visual target interpretations can produce trajectories
   that both accurately obey the arm's kinematics. Joint sensing is useful
   independent evidence about execution, not an absolute label for object
   identity, contact success or task completion. Real sensors also have noise,
   calibration and timing errors. Avoid observer leakage from proprioceptive
   input to its own prediction target.
5. Does a rejected update leave the robot safe? Parameter rollback only resets
   computation. Physical actions already executed remain irreversible. Any
   later commit rule needs pre-action constraints, separate calibration and
   failure evidence, not just retrospective consistency.
6. Has the candidate earned a larger experiment? No temporal learner or new
   held-out data is accessed in this probe; its fixed comparison can reject
   the spatial premise before a compound architecture is built.

Our inference: space, time and independent sensing are useful design axes.
They are not a uniqueness/originality proof, and combining them is not itself
evidence of improvement. An empirical negative is allowed to terminate a
specific implementation without declaring an entire research direction dead.
