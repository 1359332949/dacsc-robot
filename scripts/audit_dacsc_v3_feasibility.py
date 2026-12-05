"""Source-only v3 A/B audit. No policy, optimizer, rollout or target assets."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'runs/dacsc_bridge_source_v2'
OUT = ROOT / 'runs/dacsc_v3_feasibility_v1'
LIFT_M = .005  # initial-height proxy, not contact or grasp supervision
TABLE_BAND_M = .003
CAMERAS = ('agentview', 'robot0_eye_in_hand')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.pending')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def digest_arrays(values):
    h = hashlib.sha256()
    for k, a in sorted(values.items()):
        a = np.ascontiguousarray(a)
        h.update(k.encode()); h.update(str(a.shape).encode()); h.update(str(a.dtype).encode()); h.update(a.tobytes())
    return h.hexdigest()


def get_goals(suite):
    env = suite._env
    chain = []
    for _ in range(5):
        chain.append(type(env).__name__)
        parsed = getattr(env, 'parsed_problem', None)
        if isinstance(parsed, dict):
            return parsed.get('goal_state', parsed.get('goal')), chain
        inner = getattr(env, 'env', None)
        if inner is None or inner is env: break
        env = inner
    return None, chain


def span(x):
    if len(x) == 0: return None
    return dict(n=len(x), xyz_min=np.min(x, axis=0).tolist(), xyz_max=np.max(x, axis=0).tolist(),
                xy_span_m=np.ptp(x[:, :2], axis=0).tolist())


def audit_a(task, suite, frames, static):
    td = SOURCE / 'tasks' / f'task{task}'
    m = suite._env.sim.model
    goals, chain = get_goals(suite)
    bodies = [(i, m.body_id2name(i)) for i in range(m.nbody)
              if 'akita_black_bowl' in (m.body_id2name(i) or '') and (m.body_id2name(i) or '').endswith('_main')]
    target_candidates = [name for _, name in bodies if name.removesuffix('_main') in json.dumps(goals)]
    rows = []; per_body = {name: [] for _, name in bodies}
    for frame in frames:
        path = td / frame['sidecar_path']; assert sha(path) == frame['sidecar_sha256']
        with np.load(path) as z:
            r = dict(index=frame['index'], step=frame['step'], views=[], sampling_body_positions={})
            for v in range(2):
                r['views'].append({name:z[f'exposure_v{v}_body_xpos'][i].tolist() for i, name in bodies})
            for i, name in bodies:
                per_body[name].append(z['exposure_v0_body_xpos'][i].copy())
                r['sampling_body_positions'][name] = z['sampling_body_xpos'][i].tolist()
            r['exposure_views_body_equal'] = bool(np.array_equal(z['exposure_v0_body_xpos'], z['exposure_v1_body_xpos']))
            r['sampling_equals_view0_body'] = bool(np.array_equal(z['sampling_body_xpos'], z['exposure_v0_body_xpos']))
        rows.append(r)
    results = []
    for _, name in bodies:
        x = np.asarray(per_body[name]); z0 = x[0, 2]
        lifted = np.flatnonzero(x[:, 2] - z0 > LIFT_M)
        end = int(lifted[0]) if len(lifted) else len(x)
        mask = (np.arange(len(x)) < end) & (np.abs(x[:, 2] - z0) <= TABLE_BAND_M)
        results.append(dict(body=name, target_by_goal=name in target_candidates,
            first_sampled_lift_index=int(lifted[0]) if len(lifted) else None,
            full=span(x), pre_sampled_lift_near_initial_height=span(x[mask]),
            included_frame_indices=np.flatnonzero(mask).tolist()))
    return dict(task=task, instruction=str(suite._env.language_instruction), goal=goals, unwrap_chain=chain,
                target_candidates=target_candidates, contact_or_grasp_labels='UNAVAILABLE',
                rollout_success='UNKNOWN_NOT_RECONSTRUCTED', bodies=results, frames=rows)


def texture_slots(m, names):
    bindings=[]
    for i, name in enumerate(names):
        mat = int(m.geom_matid[i])
        slots = np.asarray(m.mat_texid[mat]).reshape(-1).tolist() if mat >= 0 else []
        bindings.append(dict(geom=i, name=name, material=mat, texture_slots=slots))
    return bindings


def render_pair(sim, segmenter):
    from dacsc.exposure_capture import snapshot, rng_digest, same_snapshot
    before=snapshot(sim); rng=rng_digest(); flags=sim._render_context_offscreen.scn.flags.copy()
    rgbs=[]; segs=[]
    for camera in CAMERAS:
        rgbs.append(np.asarray(sim.render(256,256,camera_name=camera)).copy())
        segs.append(segmenter.capture(sim,sim._render_context_offscreen).copy())
    assert same_snapshot(before,snapshot(sim)), 'render changed physics/derived state'
    assert rng == rng_digest(), 'render changed RNG'
    assert np.array_equal(flags,sim._render_context_offscreen.scn.flags), 'render changed flags'
    return rgbs,segs


def change_stats(clean, shifted, seg, names, geom_type):
    from scipy.ndimage import binary_erosion, distance_transform_edt
    fg=(seg[...,0] == geom_type) & np.isin(seg[...,1], [i for i,n in enumerate(names)
        if not (n=='floor' or n.startswith(('wall_','table_')))])
    diff=np.abs(shifted.astype(np.int16)-clean.astype(np.int16)); changed=np.any(diff!=0,axis=-1)
    boundary=fg & ~binary_erosion(fg)
    distance=distance_transform_edt(~boundary)
    def metric(mask):
        n=int(mask.sum())
        return dict(pixels=n, changed=int(changed[mask].sum()), fraction=float(changed[mask].mean()) if n else None,
                    mae=float(diff[mask].mean()) if n else None, max=int(diff[mask].max()) if n else None)
    return dict(all=metric(np.ones_like(fg)),foreground=metric(fg),foreground_0_2px=metric(fg&(distance<=2)),
                foreground_2_4px=metric(fg&(distance>2)&(distance<=4)),foreground_gt4px=metric(fg&(distance>4)))


def procedural_bytes(m, tid):
    # One deterministic multi-frequency texture; pilot tests transport, not coverage.
    h,w=int(m.tex_height[tid]),int(m.tex_width[tid]); c=int(m.tex_nchannel[tid]) if hasattr(m,'tex_nchannel') else 3
    y=np.arange(h,dtype=np.float32)[:,None]/max(1,h-1); x=np.arange(w,dtype=np.float32)[None,:]/max(1,w-1)
    a=np.sin(2*np.pi*(7*x+3*y)); b=np.cos(2*np.pi*(17*x-11*y))
    out=np.empty((h,w,c),np.uint8)
    for k in range(c):out[...,k]=np.clip(125+65*np.sin(a+b+k*1.7),0,255).astype(np.uint8) if k<3 else 255
    return out.reshape(-1)


def audit_b(task, suite, names, payload):
    import mujoco
    from PIL import Image, ImageDraw
    from dacsc.exposure_capture import snapshot, same_snapshot
    from dacsc.isolated_segmentation import IsolatedSegmentation
    sim=suite._env.sim; m=sim.model; raw=m._model; context=sim._render_context_offscreen
    # Use one archived exposure for BOTH cameras. Never mix old RGB with new Teacher.
    for k in payload.files:
        if k.startswith('exposure_v0_'):
            key=k[len('exposure_v0_'):]
            if key=='integration_state':continue
            if hasattr(sim.data,key):getattr(sim.data,key)[:]=payload[k]
    sim.data.time=float(payload['exposure_v0_integration_state'][0])
    for key in snapshot(sim):
        if key!='integration_state': np.testing.assert_array_equal(getattr(sim.data,key),payload['exposure_v0_'+key])
    state=snapshot(sim)
    bindings=texture_slots(m,names)
    arrays={k:np.asarray(getattr(m,k)).copy() for k in ('geom_matid','mat_texid','mat_rgba','mat_texrepeat','mat_texuniform','mat_texrole') if hasattr(m,k)}
    texture_name='tex_data' if hasattr(m,'tex_data') else 'tex_rgb'; tex=getattr(m,texture_name)
    original_texture_hash=digest_arrays({texture_name:tex})
    target_sets={'table-only':[i for i,n in enumerate(names) if n=='table_visual'],
                 'wall-only':[i for i,n in enumerate(names) if n.startswith('wall_')]}
    target_sets['table+wall']=target_sets['table-only']+target_sets['wall-only']
    segmenter=IsolatedSegmentation(sim); variants=[]; tiles=[]
    try:
        for variant,ids in target_sets.items():
            row=dict(variant=variant,target_geom_ids=ids)
            mats={int(m.geom_matid[i]) for i in ids}; tids=set(); reason=[]
            if not ids or -1 in mats:reason.append('missing material')
            for mat in mats-{-1}:
                refs=np.flatnonzero(m.geom_matid==mat).tolist()
                if not set(refs)<=set(ids):reason.append(f'shared material {mat} with non-target geometry')
                slots=np.asarray(m.mat_texid[mat]).reshape(-1)
                active=[int(t) for t in slots if t>=0]
                if not active:reason.append(f'untextured material {mat}')
                tids.update(active)
            for tid in tids:
                refm=np.flatnonzero(np.any(np.asarray(m.mat_texid)==tid,axis=1)).tolist()
                if not set(refm)<=mats:reason.append(f'shared texture {tid} with non-target material')
            row.update(materials=sorted(mats),texture_ids=sorted(tids))
            if reason:
                row.update(status='BLOCKED',reasons=reason);variants.append(row);continue
            clean,seg=render_pair(sim,segmenter)
            backup={}; specs=[]
            try:
                for tid in sorted(tids):
                    a=int(m.tex_adr[tid]);value=procedural_bytes(m,tid);backup[tid]=(a,tex[a:a+len(value)].copy())
                    tex[a:a+len(value)]=value
                    context.gl_ctx.make_current();mujoco.mjr_uploadTexture(raw,context.con,tid)
                    specs.append(dict(texture=tid,height=int(m.tex_height[tid]),width=int(m.tex_width[tid]),
                                      procedural_sha256=hashlib.sha256(value.tobytes()).hexdigest()))
                shifted,shiftseg=render_pair(sim,segmenter)
                assert all(np.array_equal(a,b) for a,b in zip(seg,shiftseg)), 'segmentation projection changed'
            finally:
                for tid,(a,value) in backup.items():
                    tex[a:a+len(value)]=value
                    context.gl_ctx.make_current();mujoco.mjr_uploadTexture(raw,context.con,tid)
            after,afterseg=render_pair(sim,segmenter)
            equal=[bool(np.array_equal(a,b)) for a,b in zip(clean,after)]
            assert all(equal),'clean-after RGB differs'
            assert all(np.array_equal(a,b) for a,b in zip(seg,afterseg))
            assert same_snapshot(state,snapshot(sim))
            assert all(np.array_equal(getattr(m,k),v) for k,v in arrays.items())
            assert digest_arrays({texture_name:tex})==original_texture_hash
            stats=[change_stats(c,s,g,names,int(mujoco.mjtObj.mjOBJ_GEOM)) for c,s,g in zip(clean,shifted,seg)]
            visible=[s['all']['changed']>0 for s in stats]
            row.update(status='PASS' if any(visible) else 'NO_VISIBLE_EFFECT',clean_restored=equal,
                       segmentation_equal=True,state_unchanged=True,texture_and_material_restored=True,
                       texture_specs=specs,views=stats,visible_effect=visible,
                       legacy_exposure_rgb_equal=[bool(np.array_equal(clean[v],payload[f'rgb_view{v}'])) for v in range(2)])
            np.savez_compressed(OUT/f'task{task}_{variant}.npz',clean=np.asarray(clean),shift=np.asarray(shifted),after=np.asarray(after),seg=np.asarray(seg))
            for v in range(2):
                tiles.append((variant+f' v{v}',clean[v],shifted[v],after[v]))
            variants.append(row)
    finally:segmenter.close()
    if tiles:
        sheet=Image.new('RGB',(3*256,len(tiles)*280),'white');draw=ImageDraw.Draw(sheet)
        for i,(label,*imgs) in enumerate(tiles):
            draw.text((3,i*280+3),f'{label}: Clean / 3D / Restored',fill='black')
            for j,img in enumerate(imgs):sheet.paste(Image.fromarray(img[::-1]),(j*256,i*280+24))
        sheet.save(OUT/f'task{task}_contact.png')
    return dict(task=task,bindings=bindings,texture_field=texture_name,variants=variants)


def main():
    import mujoco
    from phase3_smolvla_common import setup_case
    from capture_bridge_source_v2 import renderer_guard
    assert not OUT.exists(), 'preserve existing run; do not overwrite'
    OUT.mkdir(parents=True)
    manifest=dict(schema='dacsc_v3_feasibility_v1',script_sha256=sha(__file__),protocol_sha256=sha(ROOT/'docs/DACSC_V3_FEASIBILITY_PLAN.md'),
        source_manifest_sha256=sha(SOURCE/'manifest.json'),mujoco_version=mujoco.__version__,tasks=list(range(10)),init_index=0,
        dependencies_sha256={name:sha(ROOT/name) for name in ('dacsc/exposure_capture.py','dacsc/isolated_segmentation.py','scripts/phase3_smolvla_common.py','scripts/capture_bridge_source_v2.py')},
        lift_threshold_m=LIFT_M,near_initial_height_band_m=TABLE_BAND_M,variants=['table-only','wall-only','table+wall'],
        no_policy_no_training_no_target_evaluation=True,teacher='same-path fresh clean-before',
        scope='archived source states; environment reset only; no policy actions or new rollouts',
        input_receipts={str(t):sha(SOURCE/'tasks'/f'task{t}'/'receipt.json') for t in range(10)})
    write(OUT/'manifest.json',manifest); arows=[];brows=[];start=time.monotonic()
    for task in range(10):
        td=SOURCE/'tasks'/f'task{task}';receipt=json.loads((td/'receipt.json').read_text())
        for name in ('model_static.npz','frames.json'):assert sha(td/name)==receipt['file_sha256'][name]
        frames=json.loads((td/'frames.json').read_text())['rows']
        suite,_,_=setup_case(task,0)
        try:
            renderer=renderer_guard()
            with np.load(td/'model_static.npz') as st:
                names=st['geom_names'].tolist();assert names==[suite._env.sim.model.geom_id2name(i) or '' for i in range(suite._env.sim.model.ngeom)]
                for key in st.files:
                    if key in ('geom_names','geom_object_type'):continue
                    np.testing.assert_array_equal(np.asarray(getattr(suite._env.sim.model,key)),st[key],err_msg=key)
                a=audit_a(task,suite,frames,st)
            write(OUT/f'a_task{task}.json',a);arows.append(a)
            with np.load(td/frames[0]['sidecar_path']) as payload:b=audit_b(task,suite,names,payload)
            write(OUT/f'b_task{task}.json',b);brows.append(b)
        except Exception as exc:
            write(OUT/f'failure_task{task}.json',dict(error=repr(exc),task=task));raise
        finally:suite.close()
        print('V3_TASK_COMPLETE',task,flush=True)
    restore=sum(sum(v.get('clean_restored',[])) for b in brows for v in b['variants'])
    statuses=[v['status'] for b in brows for v in b['variants']]
    summary=dict(status='PASS' if statuses==['PASS']*30 and restore==60 else 'NOT_ALL_VARIANTS_PASSED',
        completed_tasks=len(brows),planned_restore_checks=60,passed_restore_checks=restore,
        variant_statuses=statuses,seconds=time.monotonic()-start,source_frames=sum(len(a['frames']) for a in arows),
        no_training_no_new_rollouts=True)
    write(OUT/'summary.json',summary)
    write(OUT/'artifact_sha256.json',{str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='artifact_sha256.json'})
    print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
