"""Route1 C0: choose source validation by physics/XY only, before any VLA."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from preflight_dacsc_v3_c0 import ah,contacts,classify,sha,write
from dacsc.exposure_capture import snapshot,same_snapshot

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/dacsc_route1_3d_v1'
SRC=ROOT/'runs/dacsc_bridge_source_v2'


def worker(task):
    from phase3_smolvla_common import setup_case
    from capture_bridge_source_v2 import renderer_guard
    from audit_smolvla_source_oracle import physical
    td=SRC/'tasks'/f'task{task}';dest=OUT/'c0'/f'task{task}'
    assert not dest.exists(),'retain partial attempt'
    dest.mkdir(parents=True)
    source_meta=json.loads((td/'frames.json').read_text())['rows'][:12]
    receipt=json.loads((td/'receipt.json').read_text())
    assert len(source_meta)==12
    for name in ('frames.json','model_static.npz'):assert sha(td/name)==receipt['file_sha256'][name]
    suite,_,_=setup_case(task,0)
    try:
        renderer=renderer_guard();sim=suite._env.sim;m=sim.model;obj=suite._env.env.objects_dict['akita_black_bowl_1']
        body=m.body_name2id(obj.root_body)
        with np.load(td/'model_static.npz') as static:
            for key in static.files:
                if key in ('geom_names','geom_object_type'):continue
                np.testing.assert_array_equal(getattr(m,key),static[key])
        train=[];train_hashes=[]
        for frame in source_meta:
            p=td/frame['sidecar_path'];assert sha(p)==frame['sidecar_sha256']
            with np.load(p) as z:
                s=[]
                for v in range(2):
                    prefix=f'exposure_v{v}_';s.append({k[len(prefix):]:z[k].copy() for k in z.files if k.startswith(prefix)})
                assert same_snapshot(*s)
                train.append(s[0]['body_xpos'][body,:2].copy());train_hashes.append(ah(s[0]['integration_state']))
        train=np.asarray(train)
        oracle=json.loads((ROOT/'runs/smolvla_source_oracle_v1/tasks'/f'task{task}.json').read_text())
        original_verified=physical(suite)==oracle['physics_sha256']
        assert original_verified,'old32 source physics cannot be certified'
        sim.forward();base0=sim.data.body_xpos[body].copy()
        old_meta=json.loads((ROOT/'runs/soh_pair_ablation_v1/evaluation/manifest.json').read_text())
        old=[]
        for g in old_meta['geometry']:
            if g['task']==task:old.append(base0[:2]+np.eye(2)[int(g['axis'])]*float(g['offset']))
        write(dest/'source_reference.json',dict(task=task,train_xy=train.tolist(),train_state_sha256=train_hashes,
            old32_xy=[p.tolist() for p in old],old32_source_physics_verified=original_verified,
            source_receipt_sha256=sha(td/'receipt.json'),old32_metadata_sha256=sha(ROOT/'runs/soh_pair_ablation_v1/evaluation/manifest.json')))
    finally:suite.close()
    candidates=[]
    for init in range(1,20):
        suite,_,_=setup_case(task,init)
        try:
            renderer_guard();sim=suite._env.sim;m=sim.model;obj=suite._env.env.objects_dict['akita_black_bowl_1'];body=m.body_name2id(obj.root_body)
            saved=sim.get_state().flatten().copy();sim.forward();np.testing.assert_array_equal(saved,sim.get_state().flatten())
            pos=sim.data.body_xpos[body].copy();ct,sp=contacts(sim,body);distance=float(np.linalg.norm(train-pos[:2],axis=1).min())
            reasons=[]
            if ah(saved) in train_hashes:reasons.append('duplicate_training_integration_state')
            if not sp:reasons.append('no_upward_support')
            if any(v<-.0001 for v in ct.values()):reasons.append('penetration_gt_0.1mm')
            if distance<.005:reasons.append('distance_to_train_lt_5mm')
            row=dict(task=task,init=init,status='QUALIFIED' if not reasons else 'EXCLUDED',reasons=reasons,
                     distance_to_train_m=distance,target_position=pos.tolist(),state_sha256=ah(saved),contacts=ct,supports=sp)
            candidates.append(row)
            np.savez_compressed(dest/f'candidate{init}.npz',integration_state=saved,target_position=pos,body_xpos=sim.data.body_xpos.copy())
        finally:suite.close()
        write(dest/'candidates.json',dict(rows=candidates));print('ROUTE1_CANDIDATE',task,init,flush=True)
    qualified=[r for r in candidates if r['status']=='QUALIFIED']
    if not qualified:
        write(dest/'selection.json',dict(status='NO_DISJOINT_VAL_INIT',task=task));return
    choice=sorted(qualified,key=lambda r:(-r['distance_to_train_m'],r['init']))[0]
    # The chosen init never depends on number of valid geometry pairs.
    write(dest/'selection.json',dict(status='SELECTED',task=task,chosen=choice,rule='max minimum TrainXY distance; exact ties lower init'))
    suite,_,_=setup_case(task,choice['init'])
    try:
        sim=suite._env.sim;m=sim.model;obj=suite._env.env.objects_dict['akita_black_bowl_1'];body=m.body_name2id(obj.root_body)
        begin,end=m.get_joint_qpos_addr(obj.joints[0]);assert end-begin==7
        with np.load(dest/f"candidate{choice['init']}.npz") as z:
            saved=z['integration_state'];sim.set_state_from_flattened(saved);sim.forward();np.testing.assert_array_equal(sim.data.body_xpos,z['body_xpos'])
        pos=sim.data.body_xpos[body].copy();qbase=sim.data.qpos.copy();base,bs=contacts(sim,body);geos=[]
        for axis in (0,1):
            for delta in (-.015,.015):
                sim.set_state_from_flattened(saved);sim.data.qpos[begin+axis]+=delta;sim.forward()
                q=sim.data.qpos.copy();q[begin+axis]-=delta;np.testing.assert_allclose(q,qbase,atol=1e-12,rtol=0)
                np.testing.assert_array_equal(sim.get_state().flatten()[1+m.nq:],saved[1+m.nq:])
                displacement=np.zeros(3);displacement[axis]=delta
                np.testing.assert_allclose(sim.data.body_xpos[body]-pos,displacement,atol=1e-9,rtol=0)
                current=sim.data.body_xpos[body].copy();ct,sp=contacts(sim,body);reasons=classify(base,bs,ct,sp)
                dtrain=float(np.linalg.norm(train-current[:2],axis=1).min())
                dold=min(float(np.linalg.norm(p-current[:2])) for p in old) if old else None
                if dtrain<.005:reasons.append('endpoint_to_train_lt_5mm')
                if dold is not None and dold<.002:reasons.append('endpoint_to_old32_lt_2mm')
                geos.append(dict(task=task,init=choice['init'],axis=axis,offset_m=delta,status='VALID' if not reasons else 'EXCLUDED',reasons=reasons,
                    distance_train_m=dtrain,distance_old32_m=dold,contacts=ct,supports=sp,base_contacts=base,base_supports=bs,
                    target_position=current.tolist(),state_sha256=ah(sim.get_state().flatten())))
        write(dest/'geometry.json',dict(rows=geos,selected_before_geometry=True,no_policy_outputs=True))
    finally:suite.close()
    write(dest/'receipt.json',dict(status='COMPLETE',task=task,no_policy_outputs=True,renderer=renderer,
        files={p.name:sha(p) for p in sorted(dest.iterdir()) if p.is_file()}))


def run():
    assert not OUT.exists(),'new experiment only'
    (OUT/'c0').mkdir(parents=True)
    protocol=ROOT/'docs/DACSC_ROUTE1_3D_V1_PROTOCOL.md'
    write(OUT/'protocol_seal.json',dict(status='C0_RUNNING_BEFORE_VLA',protocol_sha256=sha(protocol),script_sha256=sha(__file__),
        source_manifest_sha256=sha(SRC/'manifest.json'),new_candidate_range=[1,19],train_init=0,train_frames=list(range(12)),
        no_target_pixels_actions_results=True,no_policy_outputs=True))
    def one(t):
        env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
        with (OUT/'c0'/f'task{t}.log').open('w') as log:
            p=subprocess.run([sys.executable,__file__,'--task',str(t)],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        return dict(task=t,returncode=p.returncode)
    started=time.monotonic()
    with ThreadPoolExecutor(4) as pool:jobs=list(pool.map(one,range(10)))
    if any(j['returncode'] for j in jobs):
        write(OUT/'c0_summary.json',dict(status='C0_EXECUTION_ERROR',jobs=jobs));return
    selections=[json.loads((OUT/'c0'/f'task{t}'/'selection.json').read_text()) for t in range(10)]
    geos=[r for t in range(10) if (OUT/'c0'/f'task{t}'/'geometry.json').exists() for r in json.loads((OUT/'c0'/f'task{t}'/'geometry.json').read_text())['rows']]
    valid=[r for r in geos if r['status']=='VALID'];tasks=sorted({r['task'] for r in valid})
    counts={f'{a}_{s}':sum(r['axis']==a and (1 if r['offset_m']>0 else -1)==s for r in valid) for a in (0,1) for s in (-1,1)}
    checks=dict(selected_tasks=sum(r['status']=='SELECTED' for r in selections)>=8,valid_pairs=len(valid)>=24,geometry_tasks=len(tasks)>=8,each_axis_sign=min(counts.values())>=4)
    write(OUT/'validation_seal.json',dict(selections=selections,geometry=geos,valid=valid,axis_sign_counts=counts,
        no_policy_outputs=True,selected_before_geometry=True))
    write(OUT/'c0_summary.json',dict(status='PASS_C0_PHYSICS_ONLY' if all(checks.values()) else 'STOP_C0',checks=checks,
        selected_tasks=sum(r['status']=='SELECTED' for r in selections),valid_pairs=len(valid),valid_tasks=tasks,axis_sign_counts=counts,
        no_policy_outputs=True,training_updates=0,seconds=time.monotonic()-started,jobs=jobs,
        validation_seal_sha256=sha(OUT/'validation_seal.json'),full_training_admitted=False))
    print((OUT/'c0_summary.json').read_text(),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--task',type=int,choices=range(10));args=parser.parse_args()
    worker(args.task) if args.task is not None else run()
