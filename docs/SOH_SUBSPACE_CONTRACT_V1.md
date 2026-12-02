# Matched-cache SOH subspace state normalization

Both bases re-estimated on same214inputs;both models freshly trained with identical initialization,order and budget. Historical77cd basis is reference only.

| group | raw-state basis | normalized-state basis | rescue/harm | net | exact p | task-cluster95%CI pp |
|---|---:|---:|---:|---:|---:|---|
| Total50 | 26/50 | 26/50 | 4/4 | +0 | 1 | [-8.0, 8.0] |
| Clean | 8/10 | 8/10 | 0/0 | +0 | 1 | [0.0, 0.0] |
| Lighting | 6/10 | 7/10 | 1/0 | +1 | 1 | [0.0, 30.0] |
| Background | 3/10 | 5/10 | 2/0 | +2 | 0.5 | [0.0, 50.0] |
| Sensor | 9/20 | 6/20 | 1/4 | -3 | 0.375 | [-35.0, 5.0] |
| fog | 2/4 | 2/4 | 1/1 | +0 | 1 | [-75.0, 75.0] |
| gaussian_blur | 1/4 | 1/4 | 0/0 | +0 | 1 | [0.0, 0.0] |
| glass_blur | 2/4 | 0/4 | 0/2 | -2 | 0.5 | [-100.0, 0.0] |
| motion_blur | 4/4 | 3/4 | 0/1 | -1 | 1 | [-75.0, 0.0] |
| scene_texture | 2/5 | 2/5 | 0/0 | +0 | 1 | [0.0, 0.0] |
| table_texture | 1/5 | 3/5 | 2/0 | +2 | 0.5 | [0.0, 80.0] |
| zoom_blur | 0/4 | 0/4 | 0/0 | +0 | 1 | [0.0, 0.0] |

Single-seed previously accessed Spatial Dev;no contemporary Frozen;no geometry safety guarantee. Flow state sampling and all other loss definitions unchanged.
