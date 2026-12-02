# SOH salience: explicitly matched fresh controls

Historical initialization could not be verified. Primary single-variable comparison uses fresh shared initialization and identical recorded training streams. Historical871 is an additional contemporary evaluation reference.

| Group | Frozen | Fresh unweighted | Salience | Historical871 | Rescue/harm vs fresh | Exact p | Task95%CI pp |
|---|---:|---:|---:|---:|---:|---:|---|
| Total50 | 24/50 | 27/50 | 23/50 | 28/50 | 3/7 | 0.34375 | [-20.0, 6.0] |
| Clean | 8/10 | 8/10 | 8/10 | 8/10 | 0/0 | 1 | [0.0, 0.0] |
| Lighting | 8/10 | 6/10 | 6/10 | 8/10 | 1/1 | 1 | [-30.0, 30.0] |
| Background | 4/10 | 5/10 | 3/10 | 4/10 | 0/2 | 0.5 | [-50.0, 0.0] |
| Sensor | 4/20 | 8/20 | 6/20 | 8/20 | 2/4 | 0.6875 | [-30.0, 10.0] |
| fog | 3/4 | 3/4 | 3/4 | 4/4 | 1/1 | 1 | [-75.0, 75.0] |
| gaussian_blur | 1/4 | 1/4 | 0/4 | 1/4 | 0/1 | 1 | [-75.0, 0.0] |
| glass_blur | 0/4 | 1/4 | 1/4 | 1/4 | 1/1 | 1 | [-75.0, 75.0] |
| motion_blur | 0/4 | 3/4 | 2/4 | 2/4 | 0/1 | 1 | [-75.0, 0.0] |
| scene_texture | 3/5 | 3/5 | 2/5 | 2/5 | 0/1 | 1 | [-60.0, 0.0] |
| table_texture | 1/5 | 2/5 | 1/5 | 2/5 | 0/1 | 1 | [-60.0, 0.0] |
| zoom_blur | 0/4 | 0/4 | 0/4 | 0/4 | 0/0 | 1 | [0.0, 0.0] |

Single-seed,previously accessed Spatial Dev. No foreground truth or guaranteed benefit. No inference changes or newly measured latency. Failed historical replay retained separately;does not establish a historical result invalid.
