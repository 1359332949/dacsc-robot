"""One visited source reset, no policy or explicit environment step; synchronized capture demo."""
import numpy as np
from phase3_smolvla_common import setup_case,array_hash
from audit_smolvla_causal_source import ROOT,SOURCE,read,write,sha
from dacsc.smolvla_oracle_probe import CAMERAS,KEYS,orient,render_pair_base

OUT=ROOT/'runs/dacsc_bridge_stage1_design_v1'


def differences(a,b):
    d=np.abs(a.astype(int)-b.astype(int))
    return dict(max_channel_delta=int(d.max()),differing_pixels=int(np.any(d,axis=-1).sum()),mean_abs=float(d.mean()))


def main():
    cache=SOURCE/'task0.pt';before_hash=sha(cache)
    suite,_,obs=setup_case(0,0);report={}
    try:
        from OpenGL.GL import glGetString,GL_VENDOR,GL_RENDERER
        renderer=dict(vendor=glGetString(GL_VENDOR).decode(),renderer=glGetString(GL_RENDERER).decode())
        assert renderer['vendor']=='NVIDIA Corporation' and 'RTX 3090' in renderer['renderer']
        sim=suite._env.sim;initial=sim.get_state().flatten().copy()
        derived_before={k:np.array(getattr(sim.data,k)).copy() for k in ('geom_xpos','geom_xmat','cam_xpos','cam_xmat')}
        modes=[];rows=[]
        for camera,key in zip(CAMERAS,KEYS):
            rgb=sim.render(width=256,height=256,camera_name=camera)
            choices={m:differences(orient(rgb,m),obs[key]) for m in ('identity','vertical','horizontal','both')}
            mode=min(choices,key=lambda m:choices[m]['mean_abs']);modes.append(mode)
            rows.append(dict(camera=camera,orientation=mode,before_forward_vs_reset_observation=choices[mode]))
        sim.forward()
        assert np.array_equal(initial,sim.get_state().flatten()),'forward changed physical integration state'
        changed={k:float(np.max(np.abs(np.asarray(getattr(sim.data,k))-v))) for k,v in derived_before.items()}
        refreshed=dict(obs,**suite._env.env._get_observations(force_update=True))
        for row,camera,key,mode in zip(rows,CAMERAS,KEYS,modes):
            rgb=orient(sim.render(width=256,height=256,camera_name=camera),mode)
            row['after_forward_vs_reset_observation']=differences(rgb,obs[key])
            row['after_forward_vs_refreshed_observation']=differences(rgb,refreshed[key])
            row['refreshed_vs_reset_observation']=differences(refreshed[key],obs[key])
        synchronized,masks,mask_audit=render_pair_base(suite,refreshed)
        assert np.array_equal(initial,sim.get_state().flatten())
        dest=OUT/'synchronized_new_example';dest.mkdir(parents=True,exist_ok=True)
        path=dest/'task0_init0.npz'
        payload={k:synchronized[k] for k in KEYS}
        payload.update(sim_state=initial,fg_view0=masks[0],fg_view1=masks[1],
                       fg_observation_view0=np.ascontiguousarray(masks[0][::-1,::-1]),
                       fg_observation_view1=np.ascontiguousarray(masks[1][::-1,::-1]))
        for k in ('robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos'):
            payload[k]=np.asarray(synchronized[k]).copy()
        np.savez_compressed(path,**payload)
        report=dict(status='SYNCHRONIZED_NEW_EXAMPLE_ONLY_NOT_OLD_CACHE_RECOVERY',source_task=0,init_index=0,
            renderer=renderer,comparisons=rows,derived_pose_changes_from_forward=changed,
            explicit_environment_steps=0,no_policy_no_training_no_dev=True,old_cache_sha256=before_hash,
            state_sha256=array_hash(initial),new_example_sha256=sha(path),mask_render_audit=mask_audit,
            coordinates=dict(rgb='native observation orientation',fg_view='actor180degree-rotated orientation',
                fg_observation_view='native observation orientation;pixel-aligned with stored RGB'),
            note='One separately versioned new RGB/state/mask example. Does not replace or prove exact recovery of the old214 frames.',
            code_sha256={name:sha(ROOT/name) for name in ('scripts/diagnose_bridge_source_sync.py','scripts/phase3_smolvla_common.py','dacsc/smolvla_oracle_probe.py')})
    finally:suite.close()
    assert sha(cache)==before_hash
    write(OUT/'source_sync_diagnosis.json',report)
    print('SOURCE_SYNC_DIAGNOSIS',report['status'],flush=True)


if __name__=='__main__':main()
