"""Offline fixed 3D source pool; no model weights, no target files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from preflight_dacsc_v3_c0 import ROOT,sha,write,ah
from preflight_dacsc_v3_nonzero import restore_exposure,surface_ids
from audit_dacsc_v3_feasibility import render_pair
from dacsc.isolated_segmentation import IsolatedSegmentation
from dacsc.procedural_background import sample_spec,texture,TRAIN_FAMILIES
from route1_3d_plan import seed_for,SCOPES

OUT=ROOT/'runs/route1_render_guard_diagnostic2'
SRC=ROOT/'runs/dacsc_bridge_source_v2'


def worker(task):
    from phase3_smolvla_common import setup_case
    from capture_bridge_source_v2 import renderer_guard
    from roboeval.policies.smolvla import SmolVLAPolicy
    dest=OUT/'rgb'/f'task{task}';assert not dest.exists();dest.mkdir(parents=True)
    td=SRC/'tasks'/f'task{task}';receipt=json.loads((td/'receipt.json').read_text())
    for name in ('batches.pt','frames.json','model_static.npz'):assert sha(td/name)==receipt['file_sha256'][name]
    batches=torch.load(td/'batches.pt',map_location='cpu',weights_only=False)['batches'][:12]
    metas=json.loads((td/'frames.json').read_text())['rows'][:12]
    actor=SmolVLAPolicy(device='cpu');actor._torch=torch
    assert getattr(actor,'_model',None) is None
    torch.save(dict(batches=batches),dest/'archived_batches.pt')
    suite,_,_=setup_case(task,0);segger=None;rows=[];started=time.monotonic()
    try:
        renderer=renderer_guard();sim=suite._env.sim;m=sim.model;ctx=sim._render_context_offscreen
        names,ids=surface_ids(m);segger=IsolatedSegmentation(sim)
        with np.load(td/'model_static.npz') as static:
            for key in static.files:
                if key not in ('geom_names','geom_object_type'):np.testing.assert_array_equal(getattr(m,key),static[key])
        texfield='tex_data' if hasattr(m,'tex_data') else 'tex_rgb';tex=getattr(m,texfield)
        materials={s:sorted({int(m.geom_matid[i]) for i in gi}) for s,gi in ids.items()}
        for surface,mats in materials.items():
            assert -1 not in mats
            for mat in mats:
                assert set(np.flatnonzero(m.geom_matid==mat))<=set(ids[surface])
                tids=[int(x) for x in m.mat_texid[mat] if x>=0];assert tids
                for tid in tids:assert set(np.flatnonzero(np.any(m.mat_texid==tid,axis=1)))<=set(mats)
        for frame,meta in enumerate(metas):
            assert sha(td/meta['sidecar_path'])==meta['sidecar_sha256']
            with np.load(td/meta['sidecar_path']) as z:
                restore_exposure(sim,z);clean,base_seg=render_pair(sim,segger)
                original=dict(agentview_image=z['rgb_view0'],robot0_eye_in_hand_image=z['rgb_view1'],robot0_eef_pos=np.zeros(3),robot0_eef_quat=np.array([0,0,0,1.]),robot0_gripper_qpos=np.zeros(2))
                native=actor._build_observation(original)
                for v,key in enumerate(('observation.images.image','observation.images.image2')):assert torch.equal(native[key],batches[frame][key])
                filename=f'f{frame}_clean.npz';np.savez_compressed(dest/filename,rgb=np.asarray(clean))
                rows.append(dict(task=task,frame=frame,family='clean',scope='clean',path=filename,sha256=sha(dest/filename),visible_effect=[False,False],
                    legacy_rgb_equal=[bool(np.array_equal(clean[v],z[f'rgb_view{v}'])) for v in range(2)]))
                for family in TRAIN_FAMILIES:
                    specs={s:sample_spec(seed_for(task,frame,family,s),family,'hard') for s in ids}
                    prepared={}
                    for surface,mats in materials.items():
                        for mat in mats:
                            for tid in (int(x) for x in m.mat_texid[mat] if x>=0):
                                h,w=int(m.tex_height[tid]),int(m.tex_width[tid]);n=int(m.tex_nchannel[tid]) if hasattr(m,'tex_nchannel') else 3;assert n==3
                                prepared[surface,tid]=np.rint(texture(specs[surface],h,w)*255).astype(np.uint8).reshape(-1)
                    for scope,surfaces in (('table-only',('table',)),('wall-only',('wall',)),('table+wall',('table','wall'))):
                        cb,sg=render_pair(sim,segger)
                        if not all(np.array_equal(a,b) for a,b in zip(clean,cb)):
                            repeats=[render_pair(sim,segger)[0] for _ in range(3)]
                            np.savez_compressed(dest/'failure_pixels.npz',initial=np.asarray(clean),repeat=np.asarray(cb),later=np.asarray(repeats))
                            def diff(a,b):return [dict(pixels=int(np.any(x!=y,axis=-1).sum()),max_abs=int(np.abs(x.astype(np.int16)-y.astype(np.int16)).max())) for x,y in zip(a,b)]
                            # Test a canonical reupload of original bytes, without any material change.
                            import mujoco
                            for surface,mats in materials.items():
                                for mat in mats:
                                    for tid in (int(x) for x in m.mat_texid[mat] if x>=0):
                                        ctx.gl_ctx.make_current();mujoco.mjr_uploadTexture(m._model,ctx.con,tid)
                            canonical=render_pair(sim,segger)[0]
                            write(dest/'failure_diagnostic.json',dict(task=task,frame=frame,family=family,scope=scope,
                                first_difference=diff(clean,cb),later_difference=[diff(cb,r) for r in repeats],canonical_reupload_difference=diff(cb,canonical)))
                            raise RuntimeError('diagnostic repeat clean mismatch; evidence retained')
                        backup={};binding=(ah(m.mat_texid),ah(m.mat_rgba),ah(m.mat_texrepeat))
                        try:
                            for (surface,tid),value in prepared.items():
                                if surface not in surfaces:continue
                                adr=int(m.tex_adr[tid]);backup[tid]=(adr,tex[adr:adr+len(value)].copy());tex[adr:adr+len(value)]=value
                                ctx.gl_ctx.make_current()
                                import mujoco
                                mujoco.mjr_uploadTexture(m._model,ctx.con,tid)
                            changed,cs=render_pair(sim,segger)
                        finally:
                            for tid,(adr,value) in backup.items():
                                tex[adr:adr+len(value)]=value;ctx.gl_ctx.make_current();mujoco.mjr_uploadTexture(m._model,ctx.con,tid)
                        after,afterseg=render_pair(sim,segger)
                        if not all(np.array_equal(a,b) for a,b in zip(cb,after)):
                            repeats=[render_pair(sim,segger)[0] for _ in range(3)]
                            np.savez_compressed(dest/'failure_restore_pixels.npz',before=np.asarray(cb),after=np.asarray(after),shift=np.asarray(changed),later=np.asarray(repeats))
                            def restore_diff(a,b):return [dict(pixels=int(np.any(x!=y,axis=-1).sum()),max_abs=int(np.abs(x.astype(np.int16)-y.astype(np.int16)).max())) for x,y in zip(a,b)]
                            write(dest/'failure_restore.json',dict(task=task,frame=frame,family=family,scope=scope,
                                difference=restore_diff(cb,after),later_vs_after=[restore_diff(after,r) for r in repeats],
                                cpu_texture_restored=all(np.array_equal(tex[adr:adr+len(value)],value) for adr,value in backup.values())))
                            raise RuntimeError('restore mismatch; raw evidence saved')
                        assert all(np.array_equal(a,b) for a,b in zip(sg,cs)) and all(np.array_equal(a,b) for a,b in zip(sg,afterseg))
                        assert binding==(ah(m.mat_texid),ah(m.mat_rgba),ah(m.mat_texrepeat))
                        for tid,(adr,value) in backup.items():np.testing.assert_array_equal(tex[adr:adr+len(value)],value)
                        name=f'f{frame}_{family}_{scope}.npz';np.savez_compressed(dest/name,rgb=np.asarray(changed))
                        rows.append(dict(task=task,frame=frame,family=family,scope=scope,path=name,sha256=sha(dest/name),
                            visible_effect=[bool(np.any(changed[v]!=cb[v])) for v in range(2)],
                            surface_seeds={s:seed_for(task,frame,family,s) for s in surfaces},restored=[True,True]))
            write(dest/'progress.json',dict(task=task,frames=frame+1,inputs=len(rows)));print('ROUTE1_RENDER_FRAME',task,frame,flush=True)
        write(dest/'inputs.json',dict(rows=rows))
        write(dest/'receipt.json',dict(status='PASS_RENDER_ONLY',task=task,source_states=12,inputs=len(rows),renderer=renderer,
            no_policy_outputs=True,seconds=time.monotonic()-started,script_sha256=sha(__file__),
            files={p.name:sha(p) for p in sorted(dest.iterdir()) if p.is_file() and p.name not in ('receipt.json','progress.json')}))
    finally:
        if segger is not None:segger.close()
        suite.close()


def run():
    c0=json.loads((OUT/'c0_summary.json').read_text());assert c0['status']=='PASS_C0_PHYSICS_ONLY'
    assert sha(OUT/'validation_seal.json')==c0['validation_seal_sha256']
    (OUT/'rgb').mkdir(exist_ok=True)
    write(OUT/'render_seal.json',dict(script_sha256=sha(__file__),validation_seal_sha256=c0['validation_seal_sha256'],
        channel_module_sha256=sha(ROOT/'dacsc/dacsc_channel_bridge.py'),source_prior_code_sha256=sha(ROOT/'dacsc/route1_priors.py'),
        expected_inputs=2280,expected_source_states=120,model_weights_loaded=False))
    def one(t):
        with (OUT/'rgb'/f'task{t}.log').open('w') as log:
            env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
            p=subprocess.run([sys.executable,__file__,'--task',str(t)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        return dict(task=t,returncode=p.returncode)
    with ThreadPoolExecutor(4) as pool:rows=list(pool.map(one,range(10)))
    receipts=[]
    for row in rows:
        path=OUT/'rgb'/f"task{row['task']}"/'receipt.json'
        if path.exists():receipts.append(json.loads(path.read_text()))
    passed=all(r['returncode']==0 for r in rows) and len(receipts)==10 and sum(r['inputs'] for r in receipts)==2280
    write(OUT/'render_summary.json',dict(status='PASS_RENDER_ONLY' if passed else 'STOP_RENDER_GUARD',jobs=rows,
        inputs=sum(r['inputs'] for r in receipts),source_states=sum(r['source_states'] for r in receipts),no_policy_outputs=True,
        training_admitted=False,receipts_sha256={str(t):sha(OUT/'rgb'/f'task{t}'/'receipt.json') for t in range(10) if (OUT/'rgb'/f'task{t}'/'receipt.json').exists()}))
    print((OUT/'render_summary.json').read_text(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task',type=int,choices=range(10));a=p.parse_args();worker(a.task) if a.task is not None else run()
