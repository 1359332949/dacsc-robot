"""V2 symmetric bounded readback for fixed train and sealed validation pools."""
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
import torch
from preflight_dacsc_v3_c0 import ROOT,sha,write
from preflight_dacsc_v3_nonzero import restore_exposure
from capture_bridge_source_v2 import renderer_guard
from dacsc.exposure_capture import snapshot,same_snapshot
from dacsc.route1_rendering_v2 import SurfaceRenderer
from dacsc.procedural_background import TRAIN_FAMILIES,HELDOUT_FAMILIES
from route1_3d_plan import seed_for

OUT=ROOT/'runs/dacsc_route1_3d_v2';OLD=ROOT/'runs/dacsc_route1_3d_v1';SRC=ROOT/'runs/dacsc_bridge_source_v2'


def lock():
    s=json.loads((OUT/'inheritance_seal.json').read_text())
    for p,h in s['code_sha256'].items():assert sha(ROOT/p)==h,p
    assert sha(OUT/'validation_seal.json')==s['validation_sha256'] and sha(OUT/'planned_draws.json')==s['draw_sha256']
    return s


def val_seed(task,init,family,surface):
    key=f'dacsc-route1-3d-v2-validation|20261206|{task}|{init}|{family}|{surface}'
    return max(1,int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'big')&((1<<63)-1))


def batch_from_rgb(actor,template,rgb):
    result=dict(template)
    for v,key in enumerate(('observation.images.image','observation.images.image2')):
        image=actor._prep_image(rgb[v]).astype(np.float32)/255
        result[key]=torch.from_numpy(image).permute(2,0,1)[None]
    return result


def worker(task,role):
    from phase3_smolvla_common import setup_case
    from roboeval.policies.smolvla import SmolVLAPolicy
    lock();dest=OUT/('rgb' if role=='train' else 'validation')/f'task{task}';assert not dest.exists();dest.mkdir(parents=True)
    actor=SmolVLAPolicy(device='cpu');actor._torch=torch;assert getattr(actor,'_model',None) is None
    validation=json.loads((OUT/'validation_seal.json').read_text());selection=next(s for s in validation['selections'] if s['task']==task)
    init=0 if role=='train' else selection['chosen']['init']
    suite,_,reset_obs=setup_case(task,init);renderer=None;rows=[];bases=[];started=time.monotonic()
    try:
        device=renderer_guard();sim=suite._env.sim;renderer=SurfaceRenderer(sim)
        if role=='train':
            td=SRC/'tasks'/f'task{task}';receipt=json.loads((td/'receipt.json').read_text())
            for name in ('batches.pt','frames.json','model_static.npz'):assert sha(td/name)==receipt['file_sha256'][name]
            batches=torch.load(td/'batches.pt',map_location='cpu',weights_only=False)['batches'][:12]
            torch.save(dict(batches=batches),dest/'archived_batches.pt');metas=json.loads((td/'frames.json').read_text())['rows'][:12]
            with np.load(td/'model_static.npz') as static:
                for k in static.files:
                    if k not in ('geom_names','geom_object_type'):np.testing.assert_array_equal(getattr(sim.model,k),static[k])
            cases=[dict(pose=f'f{f}',frame=f,source_path=td/m['sidecar_path'],source_sha256=m['sidecar_sha256']) for f,m in enumerate(metas)]
        else:
            initfile=OLD/'c0'/f'task{task}'/f'candidate{init}.npz'
            with np.load(initfile) as z:saved=z['integration_state'].copy();expected_body=z['body_xpos'].copy()
            obj=suite._env.env.objects_dict['akita_black_bowl_1'];body=sim.model.body_name2id(obj.root_body);qstart,qend=sim.model.get_joint_qpos_addr(obj.joints[0]);assert qend-qstart==7
            cases=[dict(pose='base',frame=0,axis=None,offset_m=0.)]+[dict(pose=f"a{g['axis']}_{'pos' if g['offset_m']>0 else 'neg'}",frame=0,axis=g['axis'],offset_m=g['offset_m']) for g in validation['valid'] if g['task']==task]
            batches=[]
        for case in cases:
            frame=case['frame'];pose=case['pose']
            if role=='train':
                assert sha(case['source_path'])==case['source_sha256']
                with np.load(case['source_path']) as z:
                    restore_exposure(sim,z)
                    obs=dict(agentview_image=z['rgb_view0'],robot0_eye_in_hand_image=z['rgb_view1'],robot0_eef_pos=np.zeros(3),robot0_eef_quat=np.array([0,0,0,1.]),robot0_gripper_qpos=np.zeros(2))
                    actual=actor._build_observation(obs)
                    for key in ('observation.images.image','observation.images.image2'):assert torch.equal(actual[key],batches[frame][key])
                template=batches[frame]
            else:
                sim.set_state_from_flattened(saved)
                if case['axis'] is not None:sim.data.qpos[qstart+case['axis']]+=case['offset_m']
                sim.forward()
                if case['axis'] is None:np.testing.assert_array_equal(sim.data.body_xpos,expected_body)
                before=snapshot(sim);obs=dict(reset_obs,**suite._env.env._get_observations(force_update=True));assert same_snapshot(before,snapshot(sim))
                template=actor._build_observation(obs)
                if pose!='base':assert torch.equal(template['observation.state'],batches[0]['observation.state'])
                else:batches.append(template)
            clean=renderer.anchor();name=f'{pose}_clean.npz';np.savez_compressed(dest/name,rgb=np.asarray(clean))
            if role=='validation':
                template=batch_from_rgb(actor,template,clean)
                torch.save(dict(batch=template,pose=pose),dest/f'{pose}_batch.pt')
            rows.append(dict(task=task,frame=frame,pose=pose,init=init,family='clean',scope='clean',path=name,sha256=sha(dest/name),visible_effect=[False,False],role=role))
            families=TRAIN_FAMILIES if role=='train' else (TRAIN_FAMILIES+HELDOUT_FAMILIES if pose=='base' else ('wood',))
            scopes=('table-only','wall-only','table+wall') if role=='train' or pose=='base' else ('table-only','table+wall')
            for family in families:
                seeds={s:(seed_for(task,frame,family,s) if role=='train' else val_seed(task,init,family,s)) for s in ('table','wall')}
                prepared=renderer.prepared(family,seeds)
                for scope in scopes:
                    meta=dict(task=task,frame=frame,pose=pose,init=init,family=family,scope=scope,role=role)
                    try:changed,proof=renderer.perturb(prepared,scope,meta)
                    except Exception as exc:
                        write(dest/'failure.json',dict(**meta,error=repr(exc)));raise
                    filename=f'{pose}_{family}_{scope}.npz';np.savez_compressed(dest/filename,rgb=np.asarray(changed))
                    rows.append(dict(**meta,path=filename,sha256=sha(dest/filename),surface_seeds=seeds,**proof))
            write(dest/'egl_1lsb_jitter_events.json',dict(events=renderer.events))
            write(dest/'progress.json',dict(task=task,role=role,completed_cases=sum(r['family']=='clean' for r in rows),inputs=len(rows),jitter_events=len(renderer.events)))
            print('V2_RENDER_CASE',role,task,pose,len(rows),flush=True)
        write(dest/'inputs.json',dict(rows=rows));write(dest/'egl_1lsb_jitter_events.json',dict(events=renderer.events))
        write(dest/'receipt.json',dict(status='PASS_BOUNDED_RENDER_ONLY',task=task,role=role,init=init,inputs=len(rows),renderer=device,
            jitter_events=len(renderer.events),strict_non_rgb_guards=True,rgb_is_bounded_not_claimed_bit_exact=True,
            seconds=time.monotonic()-started,script_sha256=sha(__file__),
            files={p.name:sha(p) for p in sorted(dest.iterdir()) if p.is_file() and p.name not in ('receipt.json','progress.json')}))
    finally:
        if renderer is not None:renderer.close()
        suite.close()


def run(role):
    lock();folder=OUT/('rgb' if role=='train' else 'validation');assert not folder.exists();folder.mkdir()
    def one(t):
        with (folder/f'task{t}.log').open('w') as log:
            env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
            p=subprocess.run([sys.executable,__file__,'--role',role,'--task',str(t)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        return dict(task=t,returncode=p.returncode)
    with ThreadPoolExecutor(4) as pool:jobs=list(pool.map(one,range(10)))
    receipts=[];events=[]
    for t in range(10):
        td=folder/f'task{t}'
        if (td/'receipt.json').exists():receipts.append(json.loads((td/'receipt.json').read_text()))
        if (td/'egl_1lsb_jitter_events.json').exists():events+=json.loads((td/'egl_1lsb_jitter_events.json').read_text())['events']
    expected=2280 if role=='train' else 337
    passed=all(j['returncode']==0 for j in jobs) and len(receipts)==10 and sum(r['inputs'] for r in receipts)==expected
    name='render_summary.json' if role=='train' else 'validation_render_summary.json'
    write(OUT/name,dict(status='PASS_BOUNDED_RENDER_ONLY' if passed else 'STOP_RENDER_GUARD',role=role,jobs=jobs,
        inputs=sum(r['inputs'] for r in receipts),jitter_events=len(events),rgb_bit_exact_not_claimed=True,
        receipts_sha256={str(t):sha(folder/f'task{t}'/'receipt.json') for t in range(10) if (folder/f'task{t}'/'receipt.json').exists()},training_admitted=False))
    # Merge events across both roles without touching old runs.
    all_events=[]
    for sub in ('rgb','validation'):
        for p in sorted((OUT/sub).glob('task*/egl_1lsb_jitter_events.json')):all_events+=json.loads(p.read_text())['events']
    write(OUT/'egl_1lsb_jitter_events.json',dict(events=all_events,definition=dict(max_abs_diff=1,changed_pixels=16),no_pixel_substitution=True))
    print((OUT/name).read_text(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--role',choices=('train','validation'),required=True);p.add_argument('--task',type=int,choices=range(10));a=p.parse_args()
    worker(a.task,a.role) if a.task is not None else run(a.role)
