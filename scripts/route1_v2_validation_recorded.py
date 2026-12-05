"""Read-only geometry observer around sealed v2 renderer; no source-file mutation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from preflight_dacsc_v3_c0 import ROOT,sha,write,ah
from dacsc.route1_rendering_v2 import SurfaceRenderer
from route1_3d_v2_render import worker as render_worker,lock,OUT,OLD


def worker(task):
    seal=json.loads((OUT/'validation_seal.json').read_text());choice=next(s['chosen'] for s in seal['selections'] if s['task']==task)
    proof=OLD/'c0'/f'task{task}'/'receipt.json';receipt=json.loads(proof.read_text())
    name=f"candidate{choice['init']}.npz";assert sha(proof.parent/name)==receipt['files'][name]
    expected={choice['state_sha256']:dict(pose='base',target_position=choice['target_position'])}
    for g in seal['valid']:
        if g['task']==task:expected[g['state_sha256']]=dict(pose=f"a{g['axis']}_{'pos' if g['offset_m']>0 else 'neg'}",target_position=g['target_position'])
    records=[];original=SurfaceRenderer.anchor
    def observed_anchor(self):
        h=ah(self.sim.get_state().flatten());assert h in expected,'validation endpoint differs from sealed C0 state'
        actual=self.sim.data.body_xpos[self.m.body_name2id('akita_black_bowl_1_main')]
        np.testing.assert_allclose(actual,expected[h]['target_position'],atol=1e-9,rtol=0)
        records.append(dict(pose=expected[h]['pose'],integration_state_sha256=h,target_position=actual.tolist()))
        return original(self)
    SurfaceRenderer.anchor=observed_anchor
    try:render_worker(task,'validation')
    finally:SurfaceRenderer.anchor=original
    folder=OUT/'validation'/f'task{task}';clean=[r for r in json.loads((folder/'inputs.json').read_text())['rows'] if r['family']=='clean']
    assert len(records)==len(expected)==len(clean) and [r['pose'] for r in records]==[r['pose'] for r in clean]
    write(folder/'geometry_state_proof.json',dict(status='PASS_SEALED_ENDPOINTS',records=records,observer_sha256=sha(__file__),
        candidate_file_sha256=sha(proof.parent/name),v1_candidate_receipt_sha256=sha(proof)))


def main():
    lock();assert json.loads((OUT/'render_summary.json').read_text())['status']=='PASS_BOUNDED_RENDER_ONLY'
    folder=OUT/'validation';assert not folder.exists();folder.mkdir()
    def one(task):
        with (folder/f'task{task}.log').open('w') as log:
            env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
            p=subprocess.run([sys.executable,__file__,'--task',str(task)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        return dict(task=task,returncode=p.returncode)
    with ThreadPoolExecutor(4) as pool:jobs=list(pool.map(one,range(10)))
    rs=[json.loads((folder/f'task{t}'/'receipt.json').read_text()) for t in range(10) if (folder/f'task{t}'/'receipt.json').exists()]
    passed=all(j['returncode']==0 for j in jobs) and len(rs)==10 and sum(r['inputs'] for r in rs)==337
    write(OUT/'validation_render_summary.json',dict(status='PASS_BOUNDED_RENDER_ONLY' if passed else 'STOP_VALIDATION_RENDER_GUARD',jobs=jobs,
        inputs=sum(r['inputs'] for r in rs),observer_sha256=sha(__file__),
        receipts_sha256={str(t):sha(folder/f'task{t}'/'receipt.json') for t in range(10) if (folder/f'task{t}'/'receipt.json').exists()},
        geometry_proof_sha256={str(t):sha(folder/f'task{t}'/'geometry_state_proof.json') for t in range(10) if (folder/f'task{t}'/'geometry_state_proof.json').exists()},
        rgb_bit_exact_not_claimed=True,training_admitted=False))
    all_events=[]
    for sub in ('rgb','validation'):
        for p in sorted((OUT/sub).glob('task*/egl_1lsb_jitter_events.json')):all_events+=json.loads(p.read_text())['events']
    write(OUT/'egl_1lsb_jitter_events.json',dict(events=all_events,definition=dict(max_abs_diff=1,changed_pixels=16),no_pixel_substitution=True))
    print((OUT/'validation_render_summary.json').read_text(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task',type=int,choices=range(10));a=p.parse_args();worker(a.task) if a.task is not None else main()
