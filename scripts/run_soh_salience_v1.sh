#!/usr/bin/env bash
set -euo pipefail
source /hy-tmp/libero10_env.sh
export MUJOCO_EGL_DEVICE_ID=0
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
cd /hy-tmp/patch-diag
OUT=runs/soh_salience_v1
PY=/hy-tmp/smolvla_venv/bin/python
mkdir -p "$OUT/logs"
trap 'date -Iseconds > "$OUT/FAILED"' ERR
# Maps are run by the initial foreground SSH session; stop on failure or timeout.
for ((i=0;i<180;i++)); do
 [[ -f "$OUT/salience_diagnostics.json" ]] && break
 pgrep -f '^/hy-tmp/smolvla_venv/bin/python -u scripts/phase4_soh_salience.py maps' >/dev/null
 sleep 10
done
[[ -f "$OUT/salience_diagnostics.json" ]]
"$PY" -u scripts/phase4_soh_salience.py replay > "$OUT/logs/replay.log" 2>&1
"$PY" -u scripts/phase4_soh_salience.py training > "$OUT/logs/training.log" 2>&1
"$PY" -u scripts/phase4_soh_salience.py preflight > "$OUT/logs/preflight.log" 2>&1
pids=()
for k in 0 1 2 3; do
 "$PY" -u scripts/phase4_soh_salience.py worker --shard "$k" --workers 4 > "$OUT/logs/worker_$k.log" 2>&1 &
 pids+=("$!")
done
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
[[ "$fail" == 0 ]]
"$PY" -u scripts/phase4_soh_salience.py report > "$OUT/logs/report.log" 2>&1
"$PY" -u scripts/audit_soh_salience.py > "$OUT/logs/independent_audit.log" 2>&1
date -Iseconds > "$OUT/COMPLETE"
echo COMPLETE
