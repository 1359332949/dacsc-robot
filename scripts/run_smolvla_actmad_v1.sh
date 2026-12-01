#!/usr/bin/env bash
set -euo pipefail
source /hy-tmp/libero10_env.sh
export MUJOCO_EGL_DEVICE_ID=0
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
cd /hy-tmp/patch-diag
OUT=runs/smolvla_actmad_v1
PY=/hy-tmp/smolvla_venv/bin/python
mkdir -p "$OUT/logs"
trap 'date -Iseconds > "$OUT/FAILED"' ERR
"$PY" -u scripts/phase4_smolvla_actmad.py preflight > "$OUT/logs/preflight_driver.log" 2>&1
"$PY" -u scripts/phase4_smolvla_actmad.py latency > "$OUT/logs/latency.log" 2>&1
workers=$("$PY" -c 'import json; x=json.load(open("runs/smolvla_actmad_v1/latency.json")); print(4 if x["summary"]["actmad"]["peak_mib"]<5000 else 2)')
echo "WORKERS $workers"
pids=()
for ((k=0;k<workers;k++)); do
 "$PY" -u scripts/phase4_smolvla_actmad.py worker --shard "$k" --workers "$workers" > "$OUT/logs/worker_$k.log" 2>&1 &
 pids+=("$!")
done
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
[[ "$fail" == 0 ]]
"$PY" -u scripts/phase4_smolvla_actmad.py report > "$OUT/logs/report.log" 2>&1
date -Iseconds > "$OUT/COMPLETE"
echo COMPLETE
