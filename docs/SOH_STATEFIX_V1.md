# SOH state-normalization repair: old versus corrected training

Same old subspace;source214 recollection count checked but historical input pixels unavailable;single-seed Spatial Dev.

| group | old | corrected | rescue/harm | net | exact p | task-cluster95%CI pp |
|---|---:|---:|---:|---:|---:|---|
| Total50 | 26/50 | 28/50 | 5/3 | +2 | 0.726562 | [-6.0, 12.0] |
| Clean | 8/10 | 8/10 | 0/0 | +0 | 1 | [0.0, 0.0] |
| Lighting | 6/10 | 8/10 | 2/0 | +2 | 0.5 | [0.0, 50.0] |
| Background | 3/10 | 4/10 | 1/0 | +1 | 1 | [0.0, 30.0] |
| Sensor | 9/20 | 8/20 | 2/3 | -1 | 1 | [-25.0, 15.0] |
| fog | 3/4 | 4/4 | 1/0 | +1 | 1 | [0.0, 75.0] |
| gaussian_blur | 1/4 | 1/4 | 0/0 | +0 | 1 | [0.0, 0.0] |
| glass_blur | 1/4 | 0/4 | 0/1 | -1 | 1 | [-75.0, 0.0] |
| motion_blur | 3/4 | 3/4 | 1/1 | +0 | 1 | [-75.0, 75.0] |
| scene_texture | 2/5 | 2/5 | 0/0 | +0 | 1 | [0.0, 0.0] |
| table_texture | 1/5 | 2/5 | 1/0 | +1 | 1 | [0.0, 60.0] |
| zoom_blur | 1/4 | 0/4 | 0/1 | -1 | 1 | [-75.0, 0.0] |

No new Frozen arm;do not substitute historical Frozen as a contemporary control. Historical source-pixel identity is unproven, so differences cannot be attributed exclusively to normalization without qualification.
