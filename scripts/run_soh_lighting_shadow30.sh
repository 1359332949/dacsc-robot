#!/usr/bin/env bash
set -euo pipefail
source /hy-tmp/libero10_env.sh
export MUJOCO_EGL_DEVICE_ID=0
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
cd /hy-tmp/patch-diag
PY=/hy-tmp/smolvla_venv/bin/python
OUT=runs/soh_lighting_shadow30_v1
mkdir -p "$OUT/logs"
trap 'date -Iseconds > "$OUT/FAILED"' ERR
"$PY" -u scripts/audit_soh_lighting_trajectory.py prepare > "$OUT/logs/prepare.log" 2>&1
"$PY" -u scripts/audit_soh_lighting_trajectory.py fit > "$OUT/logs/fit.log" 2>&1
"$PY" -u scripts/audit_soh_lighting_trajectory.py preflight > "$OUT/logs/preflight.log" 2>&1
pids=()
for shard in 0 1 2 3; do
  "$PY" -u scripts/audit_soh_lighting_trajectory.py worker --shard "$shard" --workers 4 > "$OUT/logs/worker_$shard.log" 2>&1 &
  pids+=("$!")
done
"$PY" -u scripts/audit_soh_lighting_trajectory.py t0 > "$OUT/logs/t0.log" 2>&1 &
pids+=("$!")
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
[[ "$fail" == 0 ]]
"$PY" -u scripts/audit_soh_lighting_trajectory.py report > "$OUT/logs/report.log" 2>&1
printf '%s\n' 'FROZEN_SHADOW30_FINISHED_NO_TRAINING_NO_GATED_POLICY_AUTOSTART'
