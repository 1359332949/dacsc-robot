"""C0 archived nonzero-exposure replay; no policy weights or action outputs."""
import inspect
import json
from pathlib import Path
import time
import numpy as np
import torch
from preflight_dacsc_v3_c0 import ROOT,sha,write,ah
from seal_dacsc_v3_source_plan_v2 import material_seed
from dacsc.exposure_capture import snapshot,same_snapshot,rng_digest,CAMERAS
from dacsc.isolated_segmentation import IsolatedSegmentation
from dacsc.procedural_background import sample_spec,texture
from audit_dacsc_v3_feasibility import render_pair

OUT=ROOT/'runs/dacsc_v3_nonzero_v2'
SOURCE=ROOT/'runs/dacsc_bridge_source_v2'


def restore_exposure(sim,z):
    states=[]
    for v in range(2):
        prefix=f'exposure_v{v}_';states.append({k[len(prefix):]:z[k].copy() for k in z.files if k.startswith(prefix)})
    assert same_snapshot(*states),'dual camera exposure mismatch; cannot share v0'
    sim.set_state_from_flattened(states[0]['integration_state'])
    for key,value in states[0].items():
        if key!='integration_state':getattr(sim.data,key)[:]=value
    assert same_snapshot(snapshot(sim),states[0]),'incomplete cached exposure restore'
    return states[0]


def surface_ids(m):
    names=[m.geom_id2name(i) or '' for i in range(m.ngeom)]
    return names,dict(table=[i for i,n in enumerate(names) if n=='table_visual'],wall=[i for i,n in enumerate(names) if n.startswith('wall_')])


def metric(x):
    l=x.astype(np.float64)@np.array([.2126,.7152,.0722])/255
    return dict(luma_mean=float(l.mean()),luma_std=float(l.std()),neighbor_difference=float((np.abs(np.diff(l,axis=0)).mean()+np.abs(np.diff(l,axis=1)).mean())/2))


def main(task=None):
    global OUT
    if task is not None:OUT=ROOT/'runs/dacsc_v3_nonzero_v2_isolated'/f'task{task}'
    from phase3_smolvla_common import setup_case
    from capture_bridge_source_v2 import renderer_guard
    from roboeval.policies.smolvla import SmolVLAPolicy
    import mujoco
    from PIL import Image,ImageDraw
    assert not OUT.exists(),'preserve previous replay'
    OUT.mkdir(parents=True)
    actor=SmolVLAPolicy(device='cpu');actor._torch=torch
    assert getattr(actor,'_model',None) is None
    actor_code=Path(inspect.getsourcefile(SmolVLAPolicy))
    write(OUT/'manifest.json',dict(script_sha256=sha(__file__),actor_source_sha256=sha(actor_code),
        frame_indices=[1,11],steps=[6,66],tasks=list(range(10)),family='stripes',no_policy_weights_loaded=True,
        orientation_scope='real _build_observation image path; synthetic proprio only for image test; original batch preserved',
        dependencies={p:sha(ROOT/p) for p in ('dacsc/exposure_capture.py','dacsc/isolated_segmentation.py','dacsc/procedural_background.py',
            'scripts/audit_dacsc_v3_feasibility.py','scripts/seal_dacsc_v3_source_plan_v2.py','scripts/phase3_smolvla_common.py')}))
    rows=[];start=time.monotonic()
    for task in (range(10) if task is None else (task,)):
        td=SOURCE/'tasks'/f'task{task}';receipt=json.loads((td/'receipt.json').read_text())
        for name in ('batches.pt','frames.json','model_static.npz'):assert sha(td/name)==receipt['file_sha256'][name]
        batches=torch.load(td/'batches.pt',map_location='cpu',weights_only=False)['batches']
        frame_meta=json.loads((td/'frames.json').read_text())['rows']
        suite,_,_=setup_case(task,0)
        segger=None
        try:
            renderer=renderer_guard();sim=suite._env.sim;m=sim.model;ctx=sim._render_context_offscreen
            names,ids=surface_ids(m)
            with np.load(td/'model_static.npz') as st:
                for k in st.files:
                    if k not in ('geom_names','geom_object_type'):np.testing.assert_array_equal(getattr(m,k),st[k],err_msg=k)
            segger=IsolatedSegmentation(sim);tiles=[]
            for frame in (1,11):
                meta=frame_meta[frame];assert meta['step']==frame*6
                path=td/meta['sidecar_path'];assert sha(path)==meta['sidecar_sha256']
                with np.load(path) as z:
                    state=restore_exposure(sim,z);clean,base_seg=render_pair(sim,segger)
                    assert same_snapshot(state,snapshot(sim))
                    # Actual actor image path, without loading a network. Proprio is not being validated here.
                    obs=dict(agentview_image=z['rgb_view0'],robot0_eye_in_hand_image=z['rgb_view1'],
                             robot0_eef_pos=np.zeros(3),robot0_eef_quat=np.array([0.,0.,0.,1.]),robot0_gripper_qpos=np.zeros(2))
                    rebuilt=actor._build_observation(obs)
                    imagekeys=('observation.images.image','observation.images.image2')
                    assert all(torch.equal(rebuilt[key],batches[frame][key]) for key in imagekeys)
                    specs={s:sample_spec(material_seed(task,0,frame,'stripes',s),'stripes','hard') for s in ids}
                    mats={s:sorted({int(m.geom_matid[i]) for i in gi}) for s,gi in ids.items()}
                    texfield='tex_data' if hasattr(m,'tex_data') else 'tex_rgb';data=getattr(m,texfield)
                    prepared={};mapping=[]
                    for surface,ms in mats.items():
                        assert -1 not in ms
                        for mid in ms:
                            assert set(np.flatnonzero(m.geom_matid==mid))<=set(ids[surface]),'non-target material sharing'
                            tids=[int(x) for x in np.asarray(m.mat_texid[mid]).reshape(-1) if x>=0];assert tids
                            mapping.append(dict(surface=surface,material=mid,texrepeat=np.asarray(m.mat_texrepeat[mid]).tolist(),rgba=np.asarray(m.mat_rgba[mid]).tolist(),textures=tids))
                            for tid in tids:
                                refs=np.flatnonzero(np.any(m.mat_texid==tid,axis=1))
                                assert set(refs)<=set(ms),'non-target texture sharing'
                                h,w=int(m.tex_height[tid]),int(m.tex_width[tid]);n=int(m.tex_nchannel[tid]) if hasattr(m,'tex_nchannel') else 3
                                assert n==3
                                prepared[(surface,tid)]=np.rint(texture(specs[surface],h,w)*255).astype(np.uint8).reshape(-1)
                    for scope,surfaces in (('table-only',('table',)),('wall-only',('wall',)),('table+wall',('table','wall'))):
                        cb,sg=render_pair(sim,segger)
                        if not all(np.array_equal(a,b) for a,b in zip(clean,cb)):
                            np.savez_compressed(OUT/'failure_repeat_clean.npz',initial=np.asarray(clean),repeat=np.asarray(cb))
                            write(OUT/'failure.json',dict(task=task,frame=frame,scope=scope,reason='repeat_clean_not_bit_exact',
                                changed_pixels=[int(np.any(a!=b,axis=-1).sum()) for a,b in zip(clean,cb)]))
                            raise RuntimeError('repeat_clean_not_bit_exact')
                        backup={};binding_hash=ah(m.mat_texid);rgba_hash=ah(m.mat_rgba);repeat_hash=ah(m.mat_texrepeat)
                        try:
                            for surface in surfaces:
                                for (s,tid),value in prepared.items():
                                    if s!=surface:continue
                                    adr=int(m.tex_adr[tid]);backup[tid]=(adr,data[adr:adr+len(value)].copy())
                                    data[adr:adr+len(value)]=value;ctx.gl_ctx.make_current();mujoco.mjr_uploadTexture(m._model,ctx.con,tid)
                            shifted,shiftseg=render_pair(sim,segger)
                        finally:
                            for tid,(adr,value) in backup.items():
                                data[adr:adr+len(value)]=value;ctx.gl_ctx.make_current();mujoco.mjr_uploadTexture(m._model,ctx.con,tid)
                        ca,afterseg=render_pair(sim,segger)
                        assert all(np.array_equal(a,b) for a,b in zip(cb,ca))
                        assert all(np.array_equal(a,b) for a,b in zip(sg,shiftseg))
                        assert all(np.array_equal(a,b) for a,b in zip(sg,afterseg))
                        assert same_snapshot(state,snapshot(sim))
                        assert binding_hash==ah(m.mat_texid) and rgba_hash==ah(m.mat_rgba) and repeat_hash==ah(m.mat_texrepeat)
                        for tid,(adr,value) in backup.items():np.testing.assert_array_equal(data[adr:adr+len(value)],value)
                        image2d=[];viewrows=[]
                        for v in range(2):
                            image=cb[v].copy();visible=np.zeros((256,256),bool)
                            for surface in surfaces:
                                mask=(sg[v][...,0]==int(mujoco.mjtObj.mjOBJ_GEOM))&np.isin(sg[v][...,1],ids[surface])
                                target=np.rint(texture(specs[surface],256,256)*255).astype(np.uint8);image[mask]=target[mask];visible|=mask
                            if not visible.any():assert np.array_equal(image,cb[v]),'empty surface must pass through'
                            image2d.append(image)
                            # Same real preprocessing path applied to new Teacher image.
                            checkobs=dict(obs,agentview_image=cb[0],robot0_eye_in_hand_image=cb[1])
                            check=actor._build_observation(checkobs)[imagekeys[v]]
                            manual=torch.from_numpy(np.ascontiguousarray(cb[v][::-1,::-1])).permute(2,0,1)[None].float()/255
                            assert torch.equal(check,manual)
                            viewrows.append(dict(view=v,restored=True,visible_target_pixels=int(visible.sum()),
                                two_d_changed=int(np.any(image!=cb[v],axis=-1).sum()),three_d_changed=int(np.any(shifted[v]!=cb[v],axis=-1).sum()),
                                two_d_no_effect=bool(np.array_equal(image,cb[v])),three_d_no_effect=bool(np.array_equal(shifted[v],cb[v])),
                                clean_metric=metric(cb[v]),two_d_metric=metric(image),three_d_metric=metric(shifted[v]),
                                archived_rgb_equal=bool(np.array_equal(cb[v],z[f'rgb_view{v}'])),actor_orientation_pass=True))
                        rows.append(dict(task=task,frame=frame,step=frame*6,scope=scope,views=viewrows,materials=mapping,
                            camera_exposures_equal=True,integration_and_derived_restore=True,
                            material_seeds={s:material_seed(task,0,frame,'stripes',s) for s in surfaces}))
                        if task in (0,5,9) and frame==11:
                            for v in range(2):tiles.append((scope+f' v{v}',cb[v],image2d[v],shifted[v],ca[v]))
            if tiles:
                sheet=Image.new('RGB',(1024,280*len(tiles)),'white');draw=ImageDraw.Draw(sheet)
                for r,(label,*imgs) in enumerate(tiles):
                    draw.text((3,r*280+3),label+' step66: Clean / 2D / 3D / Restored',fill='black')
                    for j,img in enumerate(imgs):sheet.paste(Image.fromarray(img[::-1]),(256*j,280*r+24))
                sheet.save(OUT/f'task{task}_step66_contact.png')
        finally:
            if segger is not None:segger.close()
            suite.close()
        write(OUT/f'task{task}.json',dict(rows=[r for r in rows if r['task']==task]))
        print('C0_NONZERO_SOURCE_COMPLETE',task,flush=True)
    summary=dict(status='PASS_SOURCE_INIT0_NONZERO_ONLY',sampled_states=len(rows)//3,view_restore_checks=len(rows)*2,
        source_pixel_orientation_checks=len(rows)//3*2,legacy_rgb_equal=sum(v['archived_rgb_equal'] for r in rows if r['scope']=='table-only' for v in r['views']),
        empty_surface_view_cases=sum(v['visible_target_pixels']==0 for r in rows for v in r['views']),
        no_policy_weights_loaded=True,no_policy_outputs=True,seconds=time.monotonic()-start,
        scope='init0 cached steps6/66; does not prove new init1/2/3 trajectories reach66 or native action cache equivalence')
    write(OUT/'summary.json',summary)
    write(OUT/'artifact_sha256.json',{p.name:sha(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name!='artifact_sha256.json'})
    print(json.dumps(summary),flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--task',type=int,choices=range(10));args=parser.parse_args();main(args.task)
