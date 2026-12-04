# Source-only optical gate: read-only separability audit

No policy inference/training/rollout;50 existing Dev images only. A candidate optical classifier is not a validated competence oracle.
Native256RGB, symmetric cameras, log Laplacian variance and9x9 local RMS contrast; source median/IQR; source nested8/9 joint95th percentile threshold.

| Group | n | Old deep gate | Optical alone | Combined |
|---|---:|---:|---:|---:|
| Clean | 10 | 0 | 0 | 0 |
| Lighting | 10 | 0 | 10 | 0 |
| Background | 10 | 9 | 2 | 2 |
| Sensor | 20 | 20 | 20 | 20 |
| motion_blur | 4 | 4 | 4 | 4 |
| gaussian_blur | 4 | 4 | 4 | 4 |
| zoom_blur | 4 | 4 | 4 | 4 |
| fog | 4 | 4 | 4 | 4 |
| glass_blur | 4 | 4 | 4 | 4 |

## Locked count checks

```json
{
  "sensor_at_least18": true,
  "background_at_most2": true,
  "Lighting_full_trajectory": "NOT_EVALUABLE",
  "closed_loop_success_change": "NOT_EVALUABLE",
  "gate_installation_authorized": false
}
```

Lighting t0 already has0/10 old deep acceptance; rejecting these does not demonstrate improved full-trajectory safety.
Full Lighting frames absent. No new success rate can be inferred. Source-crossfit quantiles are empirical,not a target false-alarm guarantee.
AUC is diagnostic only; no threshold/metric is selected from target labels. All five families are retained,even if aggregate recall conceals failures.

## Offline reuse of archived actions

| Group | Old SOH XYZ / Rot reduction | Candidate XYZ / Rot reduction |
|---|---:|---:|
| Clean | NA / NA | NA / NA |
| Lighting | +0.00 / +0.00 | +0.00 / +0.00 |
| Background | -5.27 / +14.45 | -0.04 / +2.64 |
| Sensor | +52.02 / +27.68 | +52.02 / +27.68 |
| motion_blur | +52.94 / +7.47 | +52.94 / +7.47 |
| gaussian_blur | +43.15 / +42.65 | +43.15 / +42.65 |
| zoom_blur | +47.81 / +9.35 | +47.81 / +9.35 |
| fog | +5.27 / -4.09 | +5.27 / -4.09 |
| glass_blur | +71.73 / +50.32 | +71.73 / +50.32 |

These are t0 command-component distances from archived native actions. Not new forward validation,not SO(3) geodesic/physical rotation,not closed-loop success.

## Diagnostic ranking AUC

```json
{
  "Sensor": 1.0,
  "motion_blur": 1.0,
  "gaussian_blur": 1.0,
  "zoom_blur": 1.0,
  "fog": 1.0,
  "glass_blur": 1.0
}
```
