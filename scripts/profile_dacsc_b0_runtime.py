"""Read-only source-draw profiler, independent of the sealed live B0 process."""
import dataclasses,json,time
from pathlib import Path
import numpy as np
import torch
from train_dacsc_b0 import (OUT,DATA,source_frames,batch_to_cuda,altered,gpu_cache,terms,
    load_actor,model_hash,buffers_hash,PostConnectorBridge,sha)

DEST=OUT.parent/'dacsc_b0_perf_v1'


def main():
    DEST.mkdir(exist_ok=True)
    assert not (DEST/'summary.json').exists()
    frames=source_frames()
    row=torch.load(OUT/'random_tape.pt',map_location='cpu',weights_only=False)[0]
    obj=torch.load(OUT/'cache/draw00000.pt',map_location='cpu',weights_only=False)
    actor=load_actor();policy=actor._model
    bridge=PostConnectorBridge().cuda().train()
    checkpoint=OUT/'checkpoints/epoch01.pt'
    bridge.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['bridge'])
    before=(model_hash(policy),buffers_hash(policy),model_hash(bridge))
    batch,masks,_=frames[row['task'],row['frame']]
    cc=torch.load(OUT/f"cache/clean_t{row['task']}_f{row['frame']}.pt",map_location='cpu',weights_only=False)['cache']
    clean=batch_to_cuda(batch);bg=batch_to_cuda(altered(batch,masks,row['specs']));noise=row['noise'].cuda()
    target=dataclasses.replace(gpu_cache(cc),noise_sha256=obj['noise_sha256'],
        normalized=obj['teacher_normalized'].cuda(),actions=obj['teacher_actions'].cuda())
    bgc=gpu_cache(obj['bg_cache'])
    params=list(bridge.parameters())
    def step():
        bridge.zero_grad(set_to_none=True)
        with torch.profiler.record_function('B0_BG_FORWARD'):
            loss,f,a=terms(policy,bg,bgc,target,noise,bridge)
        with torch.profiler.record_function('B0_BG_BACKWARD'):loss.backward()
        del loss,f,a
        with torch.profiler.record_function('B0_CLEAN_FORWARD'):
            loss,f,a=terms(policy,clean,target,target,noise,bridge)
        with torch.profiler.record_function('B0_CLEAN_BACKWARD'):loss.backward()
        del loss,f,a
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
    step();torch.cuda.synchronize()
    times=[]
    for _ in range(3):
        start=time.perf_counter();step();torch.cuda.synchronize();times.append(time.perf_counter()-start)
    print('B0_PROFILE_TIMINGS',times,flush=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False,profile_memory=False,with_stack=False) as prof:step();torch.cuda.synchronize()
    events=[]
    for e in prof.key_averages():
        events.append(dict(key=e.key,count=e.count,self_cpu_us=e.self_cpu_time_total,cpu_total_us=e.cpu_time_total,
            self_device_us=getattr(e,'self_device_time_total',0.),device_total_us=getattr(e,'device_time_total',0.)))
    result=dict(status='READ_ONLY_SOURCE_PROFILE_NO_UPDATES',torch_version=torch.__version__,torch_threads=torch.get_num_threads(),
        torch_interop_threads=torch.get_num_interop_threads(),source_draw=0,checkpoint_sha256=sha(checkpoint),
        live_training_unmodified=True,concurrent_live_training=True,seconds=times,
        top_self_cpu=sorted(events,key=lambda e:e['self_cpu_us'],reverse=True)[:35],
        top_self_device=sorted(events,key=lambda e:e['self_device_us'],reverse=True)[:25],
        phases=[e for e in events if e['key'].startswith('B0_')],
        sum_self_cpu_us=sum(e['self_cpu_us'] for e in events),sum_self_device_us=sum(e['self_device_us'] for e in events))
    assert before==(model_hash(policy),buffers_hash(policy),model_hash(bridge))
    (DEST/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
