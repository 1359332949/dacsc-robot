# SmolVLA ActMAD-inspired LN-only baseline

Contemporary three-arm Spatial Dev Sensor20,seed0; not faithful ActMAD/SALT reproduction.

| comparison | reference | candidate | rescue/harm | net | p | task-cluster95%CI pp |
|---|---:|---:|---:|---:|---:|---|
| actmad_vs_frozen | 5/20 | 6/20 | 2/1 | +1 | 1 | [-10.0, 20.0] |
| soh_vs_frozen | 5/20 | 9/20 | 7/3 | +4 | 0.34375 | [-20.0, 55.0] |
| soh_vs_actmad | 6/20 | 9/20 | 6/3 | +3 | 0.507812 | [-20.0, 45.0] |

Latency is contemporary measured; excludes episode setup and restoration. No Clean/Lighting/Background baseline result in this run.
This adds a limited inspired external-method control; it does not establish direct comparability to SALT or publication readiness.

| arm | median replan ms | relative | peak allocated MiB |
|---|---:|---:|---:|
| frozen | 776.386 | 1.0000 | 1223.619 |
| actmad | 869.721 | 1.1202 | 1613.368 |
| soh | 801.566 | 1.0324 | 1241.254 |

Raw audit: {"status": "PASS", "triplets": 20, "episodes": 60, "replans": 11282, "online_updates": 3781, "soh_same_input_off_checks": 0, "exact_full_parameter_restore_each_episode": true, "paired_rng_prefix": true, "code_files_verified": 5}

The contemporary Frozen denominator is5/20; previous separate runs had3/20 or4/20. Historical denominators must not replace the current paired baseline. This small development-only cohort does not establish significant superiority; SOH vs ActMAD-inspired exactp0.5078125,task-cluster95%CI[-20,+45]pp.
