#!/usr/bin/env bash
# Finish the already-running manually launched workers. Never relaunch training.
set -euo pipefail
source /hy-tmp/libero10_env.sh
cd /hy-tmp/patch-diag
OUT=runs/soh_statefix_v1
PY=/hy-tmp/smolvla_venv/bin/python
trap 'date -Iseconds > "$OUT/FINALIZE_FAILED"' ERR
while pgrep -f '^/hy-tmp/smolvla_venv/bin/python -u scripts/phase4_soh_statefix.py worker' >/dev/null; do
 sleep 10
done
count=$(find "$OUT/pairs" -maxdepth 1 -type f -name '*.json' | wc -l)
[[ "$count" -eq 50 ]]
"$PY" -u scripts/phase4_soh_statefix.py report > "$OUT/logs/report.log" 2>&1
"$PY" -u scripts/audit_soh_statefix_v1.py > "$OUT/logs/independent_audit.log" 2>&1
date -Iseconds > "$OUT/COMPLETE"
echo COMPLETE
