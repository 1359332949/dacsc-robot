# Lighting30 native Frozen shadow audit

Exactly30 Frozen episodes;two read-only candidate rules;no SOH application or training.
Native Frozen: 21/30; historical20/30. Full action-hash matches: 21/30.

| Source/path | accepted / replans | pooled rate | episode mean | episodes ever | later-only | longest run |
|---|---:|---:|---:|---:|---:|---:|
| deep_Frozen | 707/4215 | 16.7734% | 13.3412% | 25 | 25 | 82 |
| absolute | 700/4215 | 16.6074% | 13.1348% | 24 | 24 | 82 |
| weber | 0/4215 | 0.0000% | 0.0000% | 0 | 0 | 0 |
| old_SOH_history | 694/4586 | 15.1330% | 12.6628% | 26 | 26 | 70 |

The old SOH rate and new Frozen shadow rate have different trajectories/denominators. Compare candidate and deep rates on the same new Frozen paths.

## t0 existing Dev50

| Candidate | Clean | Lighting | Background | Sensor |
|---|---:|---:|---:|---:|
| absolute | 0/10 | 0/10 | 2/10 | 20/20 |
| weber | 0/10 | 0/10 | 0/10 | 20/20 |

## Fixed decision

```json
{
  "eligible_by_fixed_counts_and_Frozen_rate": {
    "absolute": false,
    "weber": true
  },
  "candidate_for_later_validation": "weber",
  "branch": "A:eligible for later gated-policy validation",
  "new_gated_policy_rollout_autostart": false,
  "static_training_autostart": false
}
```

No new success result for a gated policy. Selection eligibility does not imply action safety. Full per-episode differences and historical harmed cases retained in JSON.
