# Spatial9 3-seed preregistered paired confirmation

Historical zero-exposure: FAIL/not proven. Technical execution audit: PASS. Fixed b4fe weight; 9 tasks; 405 pairs/810 episodes; Frozen vs SOH.

| Group | Frozen | SOH | Rescue/harm | Delta pp | Exact p | Task95%CI pp | Gate rate |
|---|---:|---:|---:|---:|---:|---|---:|
| Total405 | 142/405 | 218/405 | 94/18 | +18.77 | 1.34325e-13 | [11.358024691358025, 27.160493827160494] | 71.52% |
| Clean135 | 99/135 | 101/135 | 3/1 | +1.48 | 0.625 | [0.0, 3.7037037037037037] | 1.36% |
| Sensor270 | 43/270 | 117/270 | 91/17 | +27.41 | 2.07537e-13 | [15.925925925925926, 40.370370370370374] | 98.87% |
| motion_blur | 6/54 | 28/54 | 23/1 | +40.74 | 2.98023e-06 | [20.37037037037037, 61.111111111111114] | 94.98% |
| gaussian_blur | 9/54 | 23/54 | 17/3 | +25.93 | 0.00257683 | [11.11111111111111, 42.592592592592595] | 100.00% |
| zoom_blur | 2/54 | 8/54 | 8/2 | +11.11 | 0.109375 | [-1.8518518518518519, 22.22222222222222] | 100.00% |
| glass_blur | 2/54 | 24/54 | 24/2 | +40.74 | 1.04904e-05 | [12.962962962962964, 68.51851851851852] | 100.00% |
| fog | 24/54 | 34/54 | 19/9 | +18.52 | 0.0871586 | [-11.11111111111111, 44.44444444444444] | 99.00% |

Per seed:

| Seed | Total135 | Clean45 | Sensor90 |
|---|---:|---:|---:|
| 0 | 48/135 -> 79/135 | 35/45 -> 37/45 | 13/90 -> 42/90 |
| 1 | 48/135 -> 71/135 | 34/45 -> 33/45 | 14/90 -> 38/90 |
| 2 | 46/135 -> 68/135 | 30/45 -> 31/45 | 16/90 -> 37/90 |

Task3 excluded; historical source-fit provenance incomplete; three policy seeds (0,1,2) over one pre-registered condition table. Do not call this zero-exposure or full 10-task Spatial.
