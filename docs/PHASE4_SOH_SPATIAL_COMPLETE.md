# SOH frozen closeout: safety

Native BF16 / CPU pixels / H50 E1 Euler10 / max220 / EGL / noise0 / EMA0.

| comparison/group | Frozen or reference | SOH or candidate | rescue/harm | delta pp | exact p | task-cluster 95% CI pp | gate rate |
|---|---:|---:|---:|---:|---:|---|---:|
| combined150/Clean | 23/30 | 23/30 | 0/0 | +0.00 | 1 | [0.0, 0.0] | 0.63% |
| combined150/Lighting | 20/30 | 17/30 | 0/3 | -10.00 | 0.25 | [-20.0, 0.0] | 15.13% |
| combined150/Background | 13/30 | 12/30 | 3/4 | -3.33 | 1 | [-26.666666666666668, 16.666666666666668] | 87.59% |
| combined150/Sensor | 12/60 | 26/60 | 19/5 | +23.33 | 0.00661075 | [-3.3333333333333335, 46.666666666666664] | 98.76% |
| combined150/Total | 68/150 | 78/150 | 22/12 | +6.67 | 0.121449 | [-6.0, 19.333333333333332] | 64.89% |

Previously accessed Spatial Dev; no independent confirmation.
Pointwise gate quantile is not an episode safety guarantee.
Beta checkpoints separately trained; no temporal smoothness claim from success rates.
Zero-discordance bootstrap is not equivalence proof.
