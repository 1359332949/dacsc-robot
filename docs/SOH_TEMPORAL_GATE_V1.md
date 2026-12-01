# Frozen SOH consecutive-confirmation gate:K1 versus K3

Previously accessed Spatial Dev;seed0;no training,no new thresholds,no layer/source-data changes.

| group | Frozen | K1 | K3 | K3 vs K1 rescue/harm | net | exact p | task-cluster95%CI pp |
|---|---:|---:|---:|---:|---:|---:|---|
| Total50 | 23/50 | 26/50 | 25/50 | 3/4 | -1 | 1 | [-12.0, 10.0] |
| Clean | 8/10 | 8/10 | 8/10 | 0/0 | +0 | 1 | [0.0, 0.0] |
| Lighting | 8/10 | 6/10 | 6/10 | 0/0 | +0 | 1 | [0.0, 0.0] |
| Background | 4/10 | 3/10 | 3/10 | 0/0 | +0 | 1 | [0.0, 0.0] |
| Sensor | 3/20 | 9/20 | 8/20 | 3/4 | -1 | 1 | [-30.0, 25.0] |
| fog | 2/4 | 3/4 | 4/4 | 1/0 | +1 | 1 | [0.0, 75.0] |
| gaussian_blur | 1/4 | 1/4 | 0/4 | 0/1 | -1 | 1 | [-75.0, 0.0] |
| glass_blur | 0/4 | 1/4 | 1/4 | 0/0 | +0 | 1 | [0.0, 0.0] |
| motion_blur | 0/4 | 3/4 | 1/4 | 1/3 | -2 | 0.625 | [-100.0, 50.0] |
| scene_texture | 3/5 | 2/5 | 2/5 | 0/0 | +0 | 1 | [0.0, 0.0] |
| table_texture | 1/5 | 1/5 | 1/5 | 0/0 | +0 | 1 | [0.0, 0.0] |
| zoom_blur | 0/4 | 1/4 | 2/4 | 1/0 | +1 | 1 | [0.0, 75.0] |

K3 confirmation is not a latched hysteresis gate. It delays step0 repair by two exceeding replans and resets immediately on a non-exceedance.
This is a single-seed exploratory mechanism test, not independent confirmation. Zero-discordance bootstrap intervals are not equivalence proofs.
