#!/usr/bin/env bash
set -euo pipefail
source /hy-tmp/libero10_env.sh
cd /hy-tmp/patch-diag
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
/hy-tmp/smolvla_venv/bin/python - <<'PY'
import json
from pathlib import Path
p=Path('runs/soh_pair_ablation_v1')
for name in ('preflight.json','fingerprint_independence_audit.json'):
    assert json.loads((p/name).read_text())['status']=='PASS',name
PY
for arm in control treatment; do
  folder="runs/soh_pair_ablation_v1/$arm"
  mkdir -p "$folder"
  if test -f "$folder/pid"; then
    previous_pid=$(cat "$folder/pid")
    if kill -0 "$previous_pid" 2>/dev/null; then
      echo "Refusing duplicate live process for $arm: $previous_pid" >&2
      exit 1
    fi
  fi
  if test -f "$folder/training_complete.json"; then
    echo "Already complete: $arm"
    continue
  fi
  nohup /hy-tmp/smolvla_venv/bin/python scripts/soh_pair_ablation_v1.py train --arm "$arm" > "$folder/train.log" 2>&1 < /dev/null &
  run_pid=$!
  printf '%s\n' "$run_pid" > "$folder/pid"
  echo "Started $arm pid=$run_pid"
done
