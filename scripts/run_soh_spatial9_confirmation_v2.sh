#!/usr/bin/env bash
set -euo pipefail
source /hy-tmp/libero10_env.sh
export MUJOCO_EGL_DEVICE_ID=0
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
cd /hy-tmp/patch-diag
OUT=runs/soh_spatial9_confirmation_v2
PY=/hy-tmp/smolvla_venv/bin/python
mkdir -p "$OUT/logs"
trap 'date -Iseconds > "$OUT/FAILED"' ERR
[[ -f "$OUT/manifest.json" ]]
if [[ ! -f "$OUT/preflight.json" ]]; then
 "$PY" -u scripts/phase4_soh_spatial9_confirmation_v2.py preflight > "$OUT/logs/preflight.log" 2>&1
fi
pids=()
for k in 0 1 2 3; do
 "$PY" -u scripts/phase4_soh_spatial9_confirmation_v2.py worker --shard "$k" --workers 4 > "$OUT/logs/worker_$k.log" 2>&1 &
 pids+=("$!")
done
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
[[ "$fail" == 0 ]]
"$PY" -u scripts/audit_soh_spatial9_confirmation_v2.py > "$OUT/logs/independent_audit.log" 2>&1
"$PY" -u scripts/phase4_soh_spatial9_confirmation_v2.py report > "$OUT/logs/report.log" 2>&1
"$PY" -u scripts/audit_soh_spatial9_confirmation_v2.py > "$OUT/logs/final_audit.log" 2>&1
date -Iseconds > "$OUT/COMPLETE"
echo COMPLETE
