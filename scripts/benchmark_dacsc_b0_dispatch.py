"""Isolated eager-dispatch candidate; never updates or replaces the live B0 job."""
import dataclasses,json,time,traceback
from pathlib import Path
import numpy as np
import torch
from train_dacsc_b0 import (OUT,source_frames,batch_to_cuda,altered,gpu_cache,terms,
    load_actor,model_hash,buffers_hash,PostConnectorBridge,sha)
from dacsc.post_action_tape import tensor_digest

DEST=OUT.parent/'dacsc_b0_dispatch_bench_v1'


def main():
    DEST.mkdir(exist_ok=True)
    assert not (DEST/'summary.json').exists()
    result=dict(status='RUNNING_ISOLATED_ONLY',no_live_updates=True,no_live_code_changes=True,
        backend='eager',compile_mode='dynamic=False, fullgraph=False',source_tasks=[0,4,9],concurrent_live_training=True)
    try:
        frames=source_frames();tape=torch.load(OUT/'random_tape.pt',map_location='cpu',weights_only=False)
        rows=[next(r for r in tape if r['task']==t) for t in (0,4,9)]
        actor=load_actor();policy=actor._model;expert=policy.model.vlm_with_expert
        bridge=PostConnectorBridge().cuda().train();checkpoint=OUT/'checkpoints/epoch01.pt'
        bridge.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['bridge'])
        result['checkpoint_sha256']=sha(checkpoint)
        before=(model_hash(policy),buffers_hash(policy),model_hash(bridge))
        original=expert.forward
        compiled=torch.compile(original,backend='eager',dynamic=False,fullgraph=False)
        cases=[]
        for row in rows:
            batch,masks,_=frames[row['task'],row['frame']]
            obj=torch.load(OUT/f"cache/draw{row['draw']:05d}.pt",map_location='cpu',weights_only=False)
            cc=torch.load(OUT/f"cache/clean_t{row['task']}_f{row['frame']}.pt",map_location='cpu',weights_only=False)['cache']
            noise=row['noise'].cuda();clean=batch_to_cuda(batch);bg=batch_to_cuda(altered(batch,masks,row['specs']))
            target=dataclasses.replace(gpu_cache(cc),noise_sha256=obj['noise_sha256'],
                normalized=obj['teacher_normalized'].cuda(),actions=obj['teacher_actions'].cuda())
            bgc=gpu_cache(obj['bg_cache'])
            def one(forward,collect):
                expert.forward=forward;bridge.zero_grad(set_to_none=True);torch.cuda.synchronize();start=time.perf_counter()
                vals=[]
                for batch_,cache_ in ((bg,bgc),(clean,target)):
                    loss,f,a=terms(policy,batch_,cache_,target,noise,bridge)
                    vals.extend([f.detach(),a.detach()]);loss.backward()
                    del loss,f,a
                torch.cuda.synchronize();seconds=time.perf_counter()-start
                v=torch.stack(vals).detach().cpu()
                grads={k:p.grad.detach().cpu().clone() for k,p in bridge.named_parameters()} if collect else {}
                return seconds,v,grads
            one(original,False)
            a,va,ga=one(original,True)
            t=time.perf_counter();one(compiled,False);compile_seconds=time.perf_counter()-t
            b,vb,gb=one(compiled,True)
            exact=torch.equal(va,vb) and all(torch.equal(ga[k],gb[k]) for k in ga)
            c=dict(task=row['task'],draw=row['draw'],baseline_seconds=a,candidate_seconds=b,
                first_compile_warmup_seconds=compile_seconds,losses_bit_exact=torch.equal(va,vb),all_gradients_bit_exact=exact,
                max_gradient_difference=max(float((ga[k]-gb[k]).abs().max()) for k in ga),speedup=a/b)
            cases.append(c);print('DISPATCH_CASE',json.dumps(c),flush=True)
            if not exact:break
        expert.forward=original
        assert before==(model_hash(policy),buffers_hash(policy),model_hash(bridge))
        result.update(status='BENCHMARK_COMPLETE_NOT_ADOPTED',cases=cases,parameters_buffers_unchanged=True)
    except Exception:
        result.update(status='CANDIDATE_FAILED_NOT_ADOPTED',error=traceback.format_exc())
        print(result['error'],flush=True)
    finally:
        (DEST/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
