# SOH paired-state ablation result

Verdict: NO_GO_SOURCE_SCREEN. Data audits PASS is not method acceptance.

Both arms:30epochs,6420updates,12840source-frame exposures,same serialized initialization and exact recorded source streams.
Frozen BF16 backbone unchanged;only lambda_pair0vs.1 differs. No Dev/Blind/closed-loop result.

| Group | Control XYZ recovery% | Treatment XYZ recovery% | T-C pp [task95%CI] | Control rotation% | Treatment rotation% |
|---|---:|---:|---|---:|---:|
| generic | 19.1713 | 19.1233 | -0.0481 [-5.897009371766347, 4.495556952212739] | 18.0948 | 14.1578 |
| style | -13.3877 | -16.5258 | -3.1380 [-33.3922359418737, 17.059190084474] | -17.8001 | -33.9834 |

Clean mean firstXYZ drift: {'control': 0.006480574410280931, 'treatment': 0.006683591903775544}
Gates: {'clean': True, 'geometry_clean': False, 'geometry_shift': False, 'generic': False, 'known_style': False}

Source geometry9tasks/32positions:Clean32 and table/scene64;all invalid/zero responses retained.
Known source styles,training-source Clean and heldout perturbation seeds are not fresh physical states or independent blind evidence.
Flow loss remains off-trajectory velocity surrogate;Frozen reference responses are not expert correctness.
No lambda tuning or checkpoint selection from evaluation. Final epoch30 weights only.
