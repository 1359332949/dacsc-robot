#!/usr/bin/env bash
set -euo pipefail
source /hy-tmp/libero10_env.sh
export MUJOCO_EGL_DEVICE_ID=0
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
cd /hy-tmp/patch-diag
OUT=runs/phase4_closeout_20261201
PY=/hy-tmp/smolvla_venv/bin/python
mkdir -p "$OUT/logs"
trap 'date -Iseconds > "$OUT/FAILED"' ERR
printf '%s\n' "MUJOCO_EGL_DEVICE_ID=$MUJOCO_EGL_DEVICE_ID" > "$OUT/egl_device.txt"
"$PY" -u scripts/check_phase4_nvidia_renderer.py > "$OUT/logs/renderer_check.log" 2>&1
for stage in safety beta; do
  if [[ ! -f "$OUT/$stage/COMPLETE" ]]; then
    "$PY" -u scripts/phase4_closeout_campaign.py preflight --stage "$stage" > "$OUT/logs/${stage}_preflight_driver.log" 2>&1
    pids=()
    for k in 0 1 2 3 4 5 6 7; do
      "$PY" -u scripts/phase4_closeout_campaign.py worker --stage "$stage" --shard "$k" --workers 8 > "$OUT/logs/${stage}_worker_$k.log" 2>&1 &
      pids+=("$!")
    done
    fail=0
    for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
    [[ "$fail" == 0 ]]
    "$PY" -u scripts/analyze_phase4_closeout_campaign.py --stage "$stage" > "$OUT/logs/${stage}_report.log" 2>&1
    date -Iseconds > "$OUT/$stage/COMPLETE"
  fi
  echo "STAGE_COMPLETE $stage $(date -Iseconds)"
done
OBJ=runs/phase4_object_transfer_20261201
mkdir -p "$OBJ/logs"
"$PY" -u scripts/phase4_object_transfer.py prepare > "$OBJ/logs/prepare.log" 2>&1
pids=()
for k in 0 1 2 3 4 5 6 7; do
  "$PY" -u scripts/phase4_object_transfer.py source --shard "$k" --workers 8 > "$OBJ/logs/source_$k.log" 2>&1 &
  pids+=("$!")
done
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
[[ "$fail" == 0 ]]
"$PY" - <<'PY'
import json
from pathlib import Path
p=Path('runs/phase4_object_transfer_20261201');rows=[json.loads((p/'source'/f'task{t}.json').read_text()) for t in range(10)]
n=sum(r['success'] for r in rows)
r=dict(source_clean=n,n=10,min_success_to_evaluate=7,proceed=n>=7,rule='fixed before Object source results; weak baseline stops downstream evaluation, no parameter tuning')
(p/'baseline_gate.json').write_text(json.dumps(r,indent=2)+'\n')
print('OBJECT_SOURCE_CLEAN',n,'/10',flush=True)
PY
if "$PY" -c 'import json; assert json.load(open("runs/phase4_object_transfer_20261201/baseline_gate.json"))["proceed"]'; then
  "$PY" -u scripts/phase4_object_transfer.py fit > "$OBJ/logs/fit.log" 2>&1
  "$PY" -u scripts/phase4_object_transfer.py preflight > "$OBJ/logs/preflight.log" 2>&1
  pids=()
  for k in 0 1 2 3 4 5 6 7; do
    "$PY" -u scripts/phase4_object_transfer.py worker --shard "$k" --workers 8 > "$OBJ/logs/worker_$k.log" 2>&1 &
    pids+=("$!")
  done
  fail=0
  for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
  [[ "$fail" == 0 ]]
  "$PY" -u scripts/phase4_object_transfer.py report > "$OBJ/logs/report.log" 2>&1
  date -Iseconds > "$OBJ/COMPLETE"
else
  date -Iseconds > "$OBJ/STOPPED_WEAK_BASELINE"
  echo 'Object baseline gate failed; preserve calibration source, no shift runs'
fi
date -Iseconds > "$OUT/COMPLETE"
echo CAMPAIGN_COMPLETE
