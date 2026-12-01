# SOH frozen closeout: beta

Native BF16 / CPU pixels / H50 E1 Euler10 / max220 / EGL / noise0 / EMA0.

| comparison/group | Frozen or reference | SOH or candidate | rescue/harm | delta pp | exact p | task-cluster 95% CI pp | gate rate |
|---|---:|---:|---:|---:|---:|---|---:|
| soh_vs_frozen/all | 4/20 | 9/20 | 8/3 | +25.00 | 0.226562 | [-15.0, 60.0] | 98.26% |
| soh_vs_frozen/Sensor | 4/20 | 9/20 | 8/3 | +25.00 | 0.226562 | [-15.0, 60.0] | 98.26% |
| soh_vs_frozen/seed0_Sensor | 4/20 | 9/20 | 8/3 | +25.00 | 0.226562 | [-15.0, 60.0] | 98.26% |
| soh_vs_frozen/subgroup_fog | 2/4 | 3/4 | 2/1 | +25.00 | 1 | [-50.0, 100.0] | 96.61% |
| soh_vs_frozen/subgroup_gaussian_blur | 1/4 | 1/4 | 1/1 | +0.00 | 1 | [-75.0, 75.0] | 100.00% |
| soh_vs_frozen/subgroup_glass_blur | 0/4 | 1/4 | 1/0 | +25.00 | 1 | [0.0, 75.0] | 100.00% |
| soh_vs_frozen/subgroup_motion_blur | 0/4 | 3/4 | 3/0 | +75.00 | 0.25 | [25.0, 100.0] | 93.05% |
| soh_vs_frozen/subgroup_zoom_blur | 1/4 | 1/4 | 1/1 | +0.00 | 1 | [-75.0, 75.0] | 100.00% |
| beta0_vs_frozen/all | 4/20 | 6/20 | 4/2 | +10.00 | 0.6875 | [-15.0, 30.0] | 98.92% |
| beta0_vs_frozen/Sensor | 4/20 | 6/20 | 4/2 | +10.00 | 0.6875 | [-15.0, 30.0] | 98.92% |
| beta0_vs_frozen/seed0_Sensor | 4/20 | 6/20 | 4/2 | +10.00 | 0.6875 | [-15.0, 30.0] | 98.92% |
| beta0_vs_frozen/subgroup_fog | 2/4 | 3/4 | 1/0 | +25.00 | 1 | [0.0, 75.0] | 99.27% |
| beta0_vs_frozen/subgroup_gaussian_blur | 1/4 | 1/4 | 1/1 | +0.00 | 1 | [-75.0, 75.0] | 100.00% |
| beta0_vs_frozen/subgroup_glass_blur | 0/4 | 0/4 | 0/0 | +0.00 | 1 | [0.0, 0.0] | 100.00% |
| beta0_vs_frozen/subgroup_motion_blur | 0/4 | 2/4 | 2/0 | +50.00 | 0.5 | [0.0, 100.0] | 94.73% |
| beta0_vs_frozen/subgroup_zoom_blur | 1/4 | 0/4 | 0/1 | -25.00 | 1 | [-75.0, 0.0] | 100.00% |
| soh_vs_beta0/all | 6/20 | 9/20 | 4/1 | +15.00 | 0.375 | [-10.0, 40.0] | 98.26% |
| soh_vs_beta0/Sensor | 6/20 | 9/20 | 4/1 | +15.00 | 0.375 | [-10.0, 40.0] | 98.26% |
| soh_vs_beta0/seed0_Sensor | 6/20 | 9/20 | 4/1 | +15.00 | 0.375 | [-10.0, 40.0] | 98.26% |
| soh_vs_beta0/subgroup_fog | 3/4 | 3/4 | 1/1 | +0.00 | 1 | [-75.0, 75.0] | 96.61% |
| soh_vs_beta0/subgroup_gaussian_blur | 1/4 | 1/4 | 0/0 | +0.00 | 1 | [0.0, 0.0] | 100.00% |
| soh_vs_beta0/subgroup_glass_blur | 0/4 | 1/4 | 1/0 | +25.00 | 1 | [0.0, 75.0] | 100.00% |
| soh_vs_beta0/subgroup_motion_blur | 2/4 | 3/4 | 1/0 | +25.00 | 1 | [0.0, 75.0] | 93.05% |
| soh_vs_beta0/subgroup_zoom_blur | 0/4 | 1/4 | 1/0 | +25.00 | 1 | [0.0, 75.0] | 100.00% |

Previously accessed Spatial Dev; no independent confirmation.
Pointwise gate quantile is not an episode safety guarantee.
Beta checkpoints separately trained; no temporal smoothness claim from success rates.
Zero-discordance bootstrap is not equivalence proof.
