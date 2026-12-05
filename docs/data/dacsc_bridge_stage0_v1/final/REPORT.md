# DACSC-Bridge Stage0 source-only results

Decision: **FINITE_PROBE_NO_GO_NOT_IMPOSSIBILITY**

Audit PASS means evidence checks passed, not that calibration works. No training/Dev/Blind/closed-loop.

| Cut | Arm | XYZ recovery % | rotation recovery % | shift geometry median cos |
|---|---|---:|---:|---:|
| L3 | fixed_bias_oracle | 0.000 | 0.000 | 0.3046 |
| L3 | loto_mean | 0.000 | 0.000 | 0.3046 |
| post | fixed_bias_oracle | 7.205 | 1.976 | 0.7829 |
| post | loto_mean | 1.613 | -2.043 | 0.5981 |

The fixed-bias oracle uses a privileged held-state Clean reference; its Clean identity is structural.
loto_mean uses one shifted first frame and other-task source means; it is not K10–20 deployment validation.
Subspaces fitted LOTO; 32 controlled displacement pairs from9tasks. No result proves LoRA is necessary.
All subgroups, Clean tails, uncertainty intervals, ranks and energy maps retained in JSON/figures.
