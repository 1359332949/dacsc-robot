#!/usr/bin/env bash
set -euo pipefail
source /hy-tmp/libero10_env.sh
export MUJOCO_EGL_DEVICE_ID=0
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
cd /hy-tmp/patch-diag
OUT=runs/soh_statefix_v1
PY=/hy-tmp/smolvla_venv/bin/python
trap 'date -Iseconds > "$OUT/FAILED"' ERR
# One finite driver follows the already started source collection/training.
while [[ ! -f "$OUT/training_complete.json" ]]; do
 if ! pgrep -f '^/hy-tmp/smolvla_venv/bin/python -u scripts/phase4_soh_statefix.py training' >/dev/null; then
  [[ -f "$OUT/training_complete.json" ]] || { echo 'TRAINING_STOPPED: inspect logs; no automatic data/count changes'; exit 1; }
 fi
 sleep 10
done
"$PY" -u scripts/phase4_soh_statefix.py preflight > "$OUT/logs/preflight.log" 2>&1
pids=()
for k in 0 1 2 3; do
 "$PY" -u scripts/phase4_soh_statefix.py worker --shard "$k" --workers 4 > "$OUT/logs/worker_$k.log" 2>&1 &
 pids+=("$!")
done
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
[[ "$fail" == 0 ]]
"$PY" -u scripts/phase4_soh_statefix.py report > "$OUT/logs/report.log" 2>&1
"$PY" -u scripts/audit_soh_statefix_v1.py > "$OUT/logs/independent_audit.log" 2>&1
date -Iseconds > "$OUT/COMPLETE"
echo COMPLETE
