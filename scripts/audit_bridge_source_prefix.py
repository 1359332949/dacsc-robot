"""At most six steps of an already visited source init0; stop on first mismatch.

This is mask-data reconstruction feasibility, never a target success evaluation.
Existing214 source caches remain read-only. No tolerant match is called exact.
"""
import random
import time
import numpy as np
import torch
from audit_smolvla_causal_source import (ROOT,SOURCE,RECEIPT,RECEIPT_HASH,BASE_HASH,
    read,write,sha,framehash,load_actor,model_hash,buffers_hash)
from phase3_smolvla_common import setup_case,seed_torch,array_hash
from dacsc.smolvla_oracle_probe import render_pair_base

OUT=ROOT/'runs/dacsc_bridge_stage1_design_v1'


def main():
    assert sha(RECEIPT)==RECEIPT_HASH
    item=read(RECEIPT)['tasks'][0];assert item['task']==0
    path=SOURCE/'task0.pt';assert sha(path)==item['cache_sha256']
    frames=torch.load(path,map_location='cpu',weights_only=False)['batches']
    actor=load_actor();p=actor._model;assert model_hash(p)==BASE_HASH
    bh=buffers_hash(p);versions=[v._version for v in p.parameters()]
    suite,_,obs=setup_case(0,0);rows=[];steps=0;status='PREFIX_NOT_COMPLETED';start=time.monotonic()
    try:
        from OpenGL.GL import glGetString,GL_VENDOR,GL_RENDERER
        renderer=dict(vendor=glGetString(GL_VENDOR).decode(),renderer=glGetString(GL_RENDERER).decode())
        assert renderer['vendor']=='NVIDIA Corporation' and 'RTX 3090' in renderer['renderer']
        actor.reset(0);seed_torch(0)
        # Same sampler as original collect_frames: 220//32 ==6. Only frame0 and frame1.
        for step in range(7):
            if step in (0,6):
                i=step//6;batch=actor._build_observation(obs);expected=frames[i]
                assert framehash(expected)==item['frame_sha256'][i]
                exact=framehash(batch)==item['frame_sha256'][i]
                comparisons={}
                for key in expected:
                    if torch.is_tensor(expected[key]):
                        a,b=batch[key].detach().cpu(),expected[key]
                        comparisons[key]=dict(exact=bool(torch.equal(a,b)),max_abs=float((a-b).abs().max()),
                            nonmatching_elements=int((a!=b).sum()))
                    else:comparisons[key]=dict(exact=batch[key]==expected[key])
                row=dict(source_task=0,init_index=0,source_frame=i,step=step,
                    expected_frame_sha256=item['frame_sha256'][i],observed_frame_sha256=framehash(batch),
                    cached_batch_exact=exact,comparisons=comparisons)
                rows.append(row)
                if not exact:
                    status='STOPPED_SOURCE_BATCH_MISMATCH';break
                state=suite._env.sim.get_state().flatten().copy()
                saved=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state())
                try:rendered,masks,audit=render_pair_base(suite,obs)
                except AssertionError as exc:
                    row['render_error']=str(exc);status='STOPPED_RENDER_ALIGNMENT_MISMATCH';break
                finally:
                    random.setstate(saved[0]);np.random.set_state(saved[1]);torch.set_rng_state(saved[2]);torch.cuda.set_rng_state(saved[3])
                assert np.array_equal(state,suite._env.sim.get_state().flatten())
                row['render_audit']=audit
                rendered_batch=actor._build_observation(rendered)
                row['fresh_render_matches_cached_batch']=framehash(rendered_batch)==item['frame_sha256'][i]
                if not row['fresh_render_matches_cached_batch']:
                    status='STOPPED_FRESH_RENDER_NOT_BIT_EXACT';break
                dest=OUT/'prefix_alignment_only';dest.mkdir(parents=True,exist_ok=True)
                artifact=dest/f'task0_frame{i}.npz'
                np.savez_compressed(artifact,sim_state=state,fg_view0=masks[0],fg_view1=masks[1])
                row.update(mask_asset_sha256=sha(artifact),physical_state_sha256=array_hash(state),
                           note='Aligned prefix sample only;not214-frame dataset completion')
                if step==6:
                    status='PREFIX_TWO_FRAMES_EXACT_NOT_FULL214';break
            action=actor.act(obs);result=suite.step(action);steps+=1;obs=result.obs
            if result.done or result.success:
                status='STOPPED_SOURCE_TERMINATED_BEFORE_SECOND_SAMPLE';break
    finally:suite.close()
    assert model_hash(p)==BASE_HASH and buffers_hash(p)==bh and versions==[v._version for v in p.parameters()]
    assert sha(path)==item['cache_sha256']
    report=dict(status=status,source_receipt_sha256=RECEIPT_HASH,source_task=0,init_index=0,
        reconstructed_samples=sum('mask_asset_sha256' in r for r in rows),source_environment_steps=steps,
        rows=rows,renderer=renderer,source_cache_unchanged=True,parameters_buffers_versions_unchanged=True,
        no_training_no_dev_no_blind=True,not_a_closed_loop_success_result=True,
        all214_masks_ready=False,seconds=time.monotonic()-start,
        code_sha256={name:sha(ROOT/name) for name in ('scripts/audit_bridge_source_prefix.py',
            'scripts/phase4_soh_train.py','scripts/phase3_smolvla_common.py','dacsc/smolvla_oracle_probe.py')})
    write(OUT/'source_prefix_audit.json',report)
    print('SOURCE_PREFIX_AUDIT',status,'samples',report['reconstructed_samples'],'steps',steps,flush=True)


if __name__=='__main__':main()
