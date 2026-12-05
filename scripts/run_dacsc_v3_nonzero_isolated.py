"""Bounded per-process GL replay; no policies or training are started."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from preflight_dacsc_v3_c0 import ROOT,sha,write

OUT=ROOT/'runs/dacsc_v3_nonzero_v2_isolated'
CHILD=ROOT/'scripts/preflight_dacsc_v3_nonzero.py'


def one(task):
    folder=OUT/f'task{task}';summary=folder/'summary.json'
    if summary.exists():
        m=json.loads((folder/'manifest.json').read_text());assert m['script_sha256']==sha(CHILD)
        for name,h in json.loads((folder/'artifact_sha256.json').read_text()).items():assert sha(folder/name)==h,name
        return dict(task=task,returncode=0,reused_completed=True,summary=json.loads(summary.read_text()))
    assert not folder.exists(),'keep failed partial evidence; do not silently restart'
    env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
    with (OUT/f'task{task}.log').open('w') as log:
        result=subprocess.run([sys.executable,str(CHILD),'--task',str(task)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    return dict(task=task,returncode=result.returncode,reused_completed=False,
                summary=json.loads(summary.read_text()) if summary.exists() else None)


def main():
    OUT.mkdir(parents=True,exist_ok=True);assert not (OUT/'run_manifest.json').exists()
    write(OUT/'run_manifest.json',dict(script_sha256=sha(__file__),child_sha256=sha(CHILD),workers=4,
        process_isolation=True,reason='initial shared-process replay failed repeat-clean guard; retain failure, do not relax guard',
        no_policy_outputs=True))
    with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(one,range(10)))
    passed=all(r['returncode']==0 and r['summary'] and r['summary']['status']=='PASS_SOURCE_INIT0_NONZERO_ONLY' for r in rows)
    result=dict(status='PASS_SOURCE_INIT0_NONZERO_ONLY' if passed else 'FAIL',tasks=rows,
        source_states=sum(r['summary']['sampled_states'] for r in rows if r['summary']),
        view_restore_checks=sum(r['summary']['view_restore_checks'] for r in rows if r['summary']),
        source_pixel_orientation_checks=sum(r['summary']['source_pixel_orientation_checks'] for r in rows if r['summary']),
        old_rgb_equal=sum(r['summary']['legacy_rgb_equal'] for r in rows if r['summary']),
        no_policy_outputs=True,automatic_training_admitted=False,
        does_not_resolve_failed_C0_state_distance_gate=True)
    write(OUT/'aggregate.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
