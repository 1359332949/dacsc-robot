# Layer-12 action-sensitivity visual diagnostic

This is a CPU-only inspection of the immutable source-cache maps used by the completed salience experiment. No model forward,gradient calculation,training,held-out access,or closed-loop evaluation was added.

## Selection and geometry

The four source frames were selected before inspecting rendered overlays:the frame containing the global maximum,task0 first frame,task3 middle cached frame,and task9 last frame. Both cameras are shown for every frame. A cached frame index is not an environment step.

Map SHA256:18c40b0a8dedeead3fad83dc5a43bf2115f9674e620ac7cabaf240d88b8c1ad3. Every selected task-cache file and frame was checked against its receipt. The native configuration uses VISUAL=IDENTITY and resizes256x256to512x512 without a crop or aspect-ratio padding for these square images. The1024token grid is reshaped32x32 in row-major order. A source-grid cell corresponds to8x8raw pixels. This is the input patch anchor of a deep output token,not a localized input-pixel gradient.

All panels share the same absolute logarithmic scale,min0.05733to max20.44538,without per-panel normalization. Overlays use nearest-neighbor cells and alpha0.60. Outlined cells are each view's maximum. Standalone maps in the enlarged figure show the exact32x32values without image blending.

## What the images show

The global maximum occurs at global cached frame149,task6 local cached frame14,wrist view,token710:(column6,row22),zero-based. Weight20.44538;raw-pixel center(52,180). On the input image this patch anchor is inside the bowl,not on the wall or tabletop. The task instruction is 'pick up the black bowl next to the cookie box and place it on the plate'. This image therefore does not substantiate the specific claim that the global20.45peak is a background patch.

In the same frame,the agent-camera maximum13.8554projects to the upper wall. Other fixed controls show maxima at the right image boundary. These mixed locations are inconsistent with simply reading these maps as ground-truth foreground masks. Deep-token semantics cannot be inferred from the anchor's visible RGB contents alone.

## All214source-frame positional counts

| Camera | Most common maximum location | Frames with maximum there | Outer1-cell-border weight mass | Border patch fraction |
|---|---|---:|---:|---:|
| Agent | token927:(column31,row28) | 92/214 | 15.37% | 12.11% |
| Wrist | token927:(column31,row28) | 131/214 | 17.63% | 12.11% |

The repeated maximum at a fixed right-edge token is a concrete positional-concentration observation. Frames are correlated within ten source trajectories,so these counts are descriptive,not an independent-sample significance test. They do not establish register-token behavior,high activation norms,causal degradation,or a bug in the gradient computation. The token927is not an explicitly added register token identified by this audit.

The top103/1024patches carry35.35%of weight on average over all source views. Mean-one weights do not preserve the actual feature-loss magnitude under a nonuniform error distribution,and concentration alone is not evidence of harm.

## Closed-loop context and limits

The completed matched experiment remains27/50fresh-unweighted versus23/50salience,rescue3/harm7,exact two-sided p0.34375,task-cluster95%CI[-20,+6]pp. This visualization does not newly identify the cause. Causal claims about salience weighting should retain the single-seed,previously accessed Dev limitation.

The two final training losses optimize different weighted objectives:their numerical ordering cannot establish a better repair or convergence. Passing known implementation and pairing checks supports execution according to design;it is not an exhaustive proof that no possible implementation problem exists.

## Artifacts

- [Four frames,both cameras:PNG](figures/soh_salience_visual_v1/salience_four_frames.png)
- [Four frames,both cameras:PDF](figures/soh_salience_visual_v1/salience_four_frames.pdf)
- [Global peak:source,map,and overlay:PNG](figures/soh_salience_visual_v1/salience_global_peak.png)
- [Global peak:PDF](figures/soh_salience_visual_v1/salience_global_peak.pdf)
- Data/provenance:docs/data/soh_salience_visual_v1/diagnostic.json and artifact_receipt.json.
- Reproduction:scripts/visualize_soh_salience.py;CPU-only from original server caches. Selected source-data NPZ stays on the server.

Suggested figure caption:Frozen-policy Layer-12 action sensitivity on source Clean frames. All overlays use the same mean-one absolute log scale. The global maximum projects inside the task bowl,while other maxima occur on walls or image boundaries. Fixed-position maxima recur across source frames. These maps visualize deep-token sensitivity and are not foreground masks or causal explanations for closed-loop performance.
