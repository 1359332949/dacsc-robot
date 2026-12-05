"""Collect source-only native exposure sidecars; no adaptation/training/target evaluation."""
import argparse
import contextlib
import time
from pathlib import Path
import numpy as np
import torch
from audit_smolvla_causal_source import (ROOT,SOURCE,RECEIPT,RECEIPT_HASH,BASE_HASH,
    read,write,sha,framehash,load_actor,model_hash,buffers_hash)
from phase3_smolvla_common import setup_case,seed_torch
from dacsc.exposure_capture import NativeExposureCapture,CAMERAS,orient,snapshot,array_digest,rng_digest

OUT=ROOT/'runs/dacsc_bridge_source_v2'
KEYS=('agentview_image','robot0_eye_in_hand_image')
INPUT_KEYS=('observation.images.image','observation.images.image2')
CODE=('dacsc/exposure_capture.py','dacsc/isolated_segmentation.py','tests/test_exposure_capture.py','scripts/capture_bridge_source_v2.py',
      'docs/DACSC_SOURCE_V2_PROTOCOL.md','scripts/phase3_smolvla_common.py','scripts/audit_smolvla_causal_source.py')


def state_digest(state):
    import hashlib
    h=hashlib.sha256()
    for key,value in sorted(state.items()):h.update(key.encode());h.update(array_digest(value).encode())
    return h.hexdigest()


def save_npz(path,**values):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.pending.npz');np.savez_compressed(temp,**values);temp.replace(path)


def prepare():
    OUT.mkdir(parents=True,exist_ok=True);r=read(OUT/'submitted_code_receipt.json')
    assert r['code_sha256']=={p:sha(ROOT/p) for p in CODE}
    assert sha(RECEIPT)==RECEIPT_HASH
    from robosuite.utils import binding_utils
    from robosuite.environments import robot_env
    import inspect,mujoco
    renderer_file=Path(inspect.getsourcefile(mujoco.Renderer))
    m=dict(schema='native_source_exposure_v2',source_commit=r['git_commit'],code_sha256=r['code_sha256'],
        source_tasks=list(range(10)),init_index=0,seed=0,stride=6,max_steps=220,max_frames_per_task=32,
        base_parameter_sha256=BASE_HASH,legacy_receipt_sha256=RECEIPT_HASH,
        native_libraries={**{module.__file__:sha(module.__file__) for module in (binding_utils,robot_env)},str(renderer_file):sha(renderer_file)},
        legacy_caches={str(t['task']):t['cache_sha256'] for t in read(RECEIPT)['tasks']},
        scope='native source RGB/seg/state capture;no optimizer,target trials,Dev50 or Blind;not success evaluation')
    path=OUT/'manifest.json'
    if path.exists():assert read(path)==m
    else:write(path,m)
    print('SOURCE_V2_SEALED',sha(path),flush=True)


def lock():
    m=read(OUT/'manifest.json');assert sha(RECEIPT)==m['legacy_receipt_sha256']
    for name,h in m['code_sha256'].items():assert sha(ROOT/name)==h,name
    for name,h in m['native_libraries'].items():assert sha(name)==h,name
    return m


def renderer_guard():
    from OpenGL.GL import glGetString,GL_VENDOR,GL_RENDERER
    r=dict(vendor=glGetString(GL_VENDOR).decode(),renderer=glGetString(GL_RENDERER).decode())
    assert r['vendor']=='NVIDIA Corporation' and 'RTX 3090' in r['renderer']
    return r


def cpu_batch(batch):return {k:v.detach().cpu().clone() if torch.is_tensor(v) else v for k,v in batch.items()}


def matched_exposures(capture,suite,obs,batch):
    payload={};metadata=[]
    for v,(camera,key,ik) in enumerate(zip(CAMERAS,KEYS,INPUT_KEYS)):
        record,mode,fg=capture.match(suite._env.sim,camera,obs[key])
        actor_rgb=np.ascontiguousarray(obs[key][::-1,::-1])
        rebuilt=torch.from_numpy(actor_rgb.copy()).permute(2,0,1)[None].float()/255
        assert torch.equal(rebuilt,batch[ik].detach().cpu()),'actor RGB rotation/value mismatch'
        payload[f'rgb_view{v}']=np.asarray(obs[key]).copy()
        payload[f'seg_view{v}']=np.ascontiguousarray(orient(record['seg'],mode))
        payload[f'fg_observation_view{v}']=fg
        payload[f'fg_actor_view{v}']=np.ascontiguousarray(fg[::-1,::-1])
        payload.update({f'exposure_v{v}_{k}':a for k,a in record['state'].items()})
        metadata.append(dict(view=v,camera=camera,exposure_event=record['index'],orientation=mode,
            exposure_raw_rgb_sha256=record['rgb_sha256'],exposure_raw_seg_sha256=record['seg_sha256'],observation_rgb_sha256=array_digest(obs[key]),
            foreground_actor_sha256=array_digest(payload[f'fg_actor_view{v}']),
            exposure_state_sha256=state_digest(record['state']),
            exposure_sim_time=float(record['state']['integration_state'][0]),foreground_fraction=float(fg.mean())))
    payload.update({f'sampling_{k}':a for k,a in snapshot(suite._env.sim).items()})
    return payload,metadata


def pilot():
    m=lock();actor=load_actor();p=actor._model;assert model_hash(p)==BASE_HASH
    before=(buffers_hash(p),[v._version for v in p.parameters()]);runs={}
    for task,hooked in ((0,False),(0,True),(7,False),(7,True)):
        context=NativeExposureCapture() if hooked else contextlib.nullcontext(None)
        rows=[]
        with context as cap:
            suite,_,obs=setup_case(task,0)
            try:
                renderer=renderer_guard();actor.reset(0);seed_torch(0)
                for step in range(7):
                    batch=actor._build_observation(obs)
                    row=dict(step=step,input_sha256=framehash(batch),sampling_state_sha256=state_digest(snapshot(suite._env.sim)),
                        rgb_sha256=[array_digest(obs[k]) for k in KEYS],rng_before=rng_digest())
                    if hooked:
                        _,meta=matched_exposures(cap,suite,obs,batch);row['exposures']=meta
                    if step<6:
                        action=actor.act(obs);row['action']=np.asarray(action).tolist();row['rng_after']=rng_digest()
                        result=suite.step(action);assert not result.done and not result.success,'unexpected source-prefix termination'
                        obs=result.obs
                    rows.append(row)
            finally:
                try:
                    if cap is not None:cap.release_sim(suite._env.sim)
                finally:suite.close()
        runs[f'task{task}_'+('hooked' if hooked else 'native')]=dict(rows=rows,sidecar_calls=cap.calls if hooked else 0)
    for task in (0,7):
        native,hooked=runs[f'task{task}_native']['rows'],runs[f'task{task}_hooked']['rows']
        for a,b in zip(native,hooked):
            for key in ('step','input_sha256','sampling_state_sha256','rgb_sha256','rng_before','action','rng_after'):
                assert a.get(key)==b.get(key),('native exposure changed pilot',task,a['step'],key)
        assert len(native)==len(hooked)==7
    assert model_hash(p)==BASE_HASH and before==(buffers_hash(p),[v._version for v in p.parameters()])
    write(OUT/'pilot.json',dict(status='PASS',manifest_sha256=sha(OUT/'manifest.json'),runs=runs,
        compared_source_steps=14,explicit_steps_per_arm=6,renderer=renderer,parameters_buffers_versions_unchanged=True,
        no_training_no_dev_no_blind=True,scope='source task0/task7 prefixes;per-exposure exact guards remain mandatory in full capture'))
    print('SOURCE_V2_PILOT_PASS',flush=True)


def static_snapshot(sim):
    result={}
    for name in ('body_pos','body_quat','geom_pos','geom_quat','geom_size','geom_rgba','geom_matid',
                 'body_mass','body_inertia','dof_damping','cam_pos','cam_quat','cam_fovy',
                 'light_pos','light_dir','light_diffuse','light_ambient','light_specular','mat_rgba','mat_texid'):
        if hasattr(sim.model,name):result[name]=np.asarray(getattr(sim.model,name)).copy()
    texture='tex_data' if hasattr(sim.model,'tex_data') else 'tex_rgb'
    result[texture]=np.asarray(getattr(sim.model,texture)).copy()
    result['geom_names']=np.asarray([sim.model.geom_id2name(i) or '' for i in range(sim.model.ngeom)])
    import mujoco
    result['geom_object_type']=np.asarray(int(mujoco.mjtObj.mjOBJ_GEOM))
    return result


def worker(shard,workers):
    m=lock();pilot_record=read(OUT/'pilot.json')
    assert pilot_record['status']=='PASS' and pilot_record['manifest_sha256']==sha(OUT/'manifest.json')
    actor=load_actor();p=actor._model;assert model_hash(p)==BASE_HASH
    before=(buffers_hash(p),[v._version for v in p.parameters()]);worker_start=time.monotonic()
    for task in m['source_tasks']:
        if task%workers!=shard:continue
        td=OUT/'tasks'/f'task{task}';receipt_path=td/'receipt.json'
        if receipt_path.exists():
            r=read(receipt_path);assert r['manifest_sha256']==sha(OUT/'manifest.json')
            assert all(sha(td/name)==h for name,h in r['file_sha256'].items());continue
        assert not td.exists() or not any(td.iterdir()),'partial source capture: retain evidence and repair explicitly'
        td.mkdir(parents=True,exist_ok=True);batches=[];frames=[];trace=[];start=time.monotonic()
        legacy_file=SOURCE/f'task{task}.pt';assert sha(legacy_file)==m['legacy_caches'][str(task)]
        legacy=torch.load(legacy_file,map_location='cpu',weights_only=False)['batches']
        with NativeExposureCapture() as cap:
            suite,_,obs=setup_case(task,0)
            try:
                renderer=renderer_guard();actor.reset(0);seed_torch(0)
                save_npz(td/'model_static.npz',**static_snapshot(suite._env.sim))
                for step in range(m['max_steps']):
                    if step%m['stride']==0 and len(batches)<m['max_frames_per_task']:
                        batch=actor._build_observation(obs);index=len(batches)
                        payload,meta=matched_exposures(cap,suite,obs,batch)
                        path=td/'frames'/f'frame{index}.npz';save_npz(path,**payload)
                        batches.append(cpu_batch(batch))
                        frames.append(dict(index=index,step=step,input_sha256=framehash(batch),
                            sidecar_path=str(path.relative_to(td)),sidecar_sha256=sha(path),exposures=meta,
                            legacy_observation_equal=index<len(legacy) and framehash(batch)==framehash(legacy[index])))
                        write(td/'progress.json',dict(task=task,frames=len(frames),last_step=step))
                    before_rng=rng_digest();action=actor.act(obs)
                    trace.append(dict(step=step,rng_before=before_rng,rng_after=rng_digest(),action=np.asarray(action).tolist()))
                    result=suite.step(action);obs=result.obs
                    if result.done or result.success:break
            finally:
                try:cap.release_sim(suite._env.sim)
                finally:suite.close()
        tmp=td/'batches.pending.pt';torch.save(dict(schema='native_source_exposure_v2',batches=batches),tmp);tmp.replace(td/'batches.pt')
        write(td/'frames.json',dict(rows=frames));write(td/'trace.json',dict(rows=trace))
        assert model_hash(p)==BASE_HASH and before==(buffers_hash(p),[v._version for v in p.parameters()])
        assert sha(legacy_file)==m['legacy_caches'][str(task)]
        files={str(path.relative_to(td)):sha(path) for path in sorted(td.rglob('*')) if path.is_file() and path.name not in ('receipt.json','progress.json')}
        write(receipt_path,dict(status='COMPLETE',task=task,init_index=0,source_frames=len(frames),source_steps=len(trace),
            file_sha256=files,manifest_sha256=sha(OUT/'manifest.json'),legacy_input_equal=sum(r['legacy_observation_equal'] for r in frames),
            sidecar_calls=cap.calls,sidecar_verified=cap.verified,renderer=renderer,seconds=time.monotonic()-start,
            parameters_buffers_versions_unchanged=True,legacy_cache_unchanged=True,
            no_training_no_target_evaluation=True))
        print('SOURCE_V2_TASK_COMPLETE',task,len(frames),len(trace),flush=True)
    write(OUT/f'worker{shard}.json',dict(status='PASS',manifest_sha256=sha(OUT/'manifest.json'),shard=shard,
        seconds=time.monotonic()-worker_start,parameters_buffers_versions_unchanged=True))


def audit():
    m=lock();rows=[];all_steps=[]
    for task in m['source_tasks']:
        td=OUT/'tasks'/f'task{task}';r=read(td/'receipt.json')
        assert r['status']=='COMPLETE' and r['manifest_sha256']==sha(OUT/'manifest.json')
        for name,h in r['file_sha256'].items():assert sha(td/name)==h,name
        assert r['sidecar_calls']==r['sidecar_verified'] and r['parameters_buffers_versions_unchanged'] and r['legacy_cache_unchanged']
        assert sha(SOURCE/f'task{task}.pt')==m['legacy_caches'][str(task)]
        batches=torch.load(td/'batches.pt',map_location='cpu',weights_only=False)['batches']
        frames=read(td/'frames.json')['rows'];assert len(frames)==len(batches)==r['source_frames']
        with np.load(td/'model_static.npz',allow_pickle=False) as model_data:
            names=model_data['geom_names'].tolist();geom_type=int(model_data['geom_object_type'])
        protected=[i for i,name in enumerate(names) if not (name=='floor' or name.startswith(('wall_','table_')))]
        for i,(frame,batch) in enumerate(zip(frames,batches)):
            assert frame['index']==i and frame['step']==i*m['stride'] and framehash(batch)==frame['input_sha256']
            with np.load(td/frame['sidecar_path'],allow_pickle=False) as z:
                for v,key in enumerate(INPUT_KEYS):
                    fg=z[f'fg_observation_view{v}'];assert fg.dtype==np.bool_ and fg.shape==(256,256)
                    seg=z[f'seg_view{v}'];assert seg.shape==(256,256,2)
                    np.testing.assert_array_equal(fg,(seg[...,0]==geom_type)&np.isin(seg[...,1],protected))
                    np.testing.assert_array_equal(z[f'fg_actor_view{v}'],fg[::-1,::-1])
                    raw=np.ascontiguousarray(z[f'rgb_view{v}'][::-1,::-1])
                    rebuilt=torch.from_numpy(raw).permute(2,0,1)[None].float()/255
                    assert torch.equal(rebuilt,batch[key])
                    assert array_digest(z[f'fg_actor_view{v}'])==frame['exposures'][v]['foreground_actor_sha256']
                    meta=frame['exposures'][v]
                    assert array_digest(z[f'rgb_view{v}'])==meta['observation_rgb_sha256']
                    assert array_digest(orient(z[f'rgb_view{v}'],meta['orientation']))==meta['exposure_raw_rgb_sha256']
                    assert array_digest(orient(seg,meta['orientation']))==meta['exposure_raw_seg_sha256']
                    prefix=f'exposure_v{v}_'
                    state={k[len(prefix):]:z[k] for k in z.files if k.startswith(prefix)}
                    assert state_digest(state)==meta['exposure_state_sha256']
            all_steps.append(dict(task=task,index=i,step=frame['step'],input_sha256=frame['input_sha256']))
        rows.append(r)
    total=sum(r['source_frames'] for r in rows)
    result=dict(status='DATA_READY',manifest_sha256=sha(OUT/'manifest.json'),source_tasks=10,source_init_indices=[0],
        source_frames=total,task_counts=[r['source_frames'] for r in rows],source_steps=sum(r['source_steps'] for r in rows),
        legacy_inputs_equal=sum(r['legacy_input_equal'] for r in rows),
        receipt_sha256={str(t):sha(OUT/'tasks'/f'task{t}'/'receipt.json') for t in m['source_tasks']},
        pilot_sha256=sha(OUT/'pilot.json'),no_training_no_dev_no_blind=True,
        note='Exposure-aligned source v2;not historical full-physics recovery or new success evaluation. Unequal per-task source counts retained.')
    write(OUT/'data_audit.json',result);write(OUT/'frame_index.json',dict(rows=all_steps))
    print('SOURCE_V2_DATA_READY',total,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','pilot','worker','audit'))
    p.add_argument('--shard',type=int,default=0);p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    (lambda:worker(args.shard,args.workers))() if args.stage=='worker' else globals()[args.stage]()
