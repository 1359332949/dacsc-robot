"""True source minibatch benchmarks on a private copy; no live optimizer updates."""
import dataclasses,json,time,traceback
from pathlib import Path
import numpy as np
import torch
from train_dacsc_b0 import (OUT,source_frames,batch_to_cuda,altered,gpu_cache,load_actor,
    model_hash,buffers_hash,PostConnectorBridge,sha,LAMBDA_ACTION)
from dacsc.post_action_tape import NativePostCache,batch_digest,tensor_digest,cached_native_action

DEST=OUT.parent/'dacsc_b0_batch_bench_v1'


def collate(batches):
    assert all(set(b)==set(batches[0]) for b in batches)
    result={}
    for key in batches[0]:
        values=[b[key] for b in batches]
        if torch.is_tensor(values[0]):result[key]=torch.cat(values,dim=0)
        elif key=='task':result[key]=values
        else:
            assert all(x==values[0] for x in values)
            result[key]=values[0]
    return result


def make_cache(policy,batch,caches,noise):
    # Pinned native preprocessing; queues only insert a length-one observation axis.
    prepared=policy._prepare_batch(dict(batch));images,_=policy.prepare_images(prepared)
    assert len(images)==2
    return NativePostCache(batch_digest(batch),tensor_digest(noise),[tensor_digest(im) for im in images],
        [torch.cat([c.features[v] for c in caches],dim=0) for v in range(2)],
        torch.cat([c.normalized for c in caches],dim=0),torch.cat([c.actions for c in caches],dim=0))


def batch_terms(policy,batch,cache,target,noise,bridge):
    _,normalized,fixed,counts=cached_native_action(policy,batch,cache,noise,bridge)
    # Average frame-wise losses; never replace each teacher variance by batch variance.
    feature=sum(((a.float()-b.float()).square().mean(dim=(1,2))/(b.float().var(dim=(1,2),unbiased=False)+1e-6)).mean()
        for a,b in zip(fixed,target.features))/2
    action=(normalized[:,:,:7]-target.normalized[:,:,:7]).square().mean()
    return feature+LAMBDA_ACTION*action,feature,action,normalized


def load_cases(policy,n=8):
    frames=source_frames();tape=torch.load(OUT/'random_tape.pt',map_location='cpu',weights_only=False)[:n]
    cases=[]
    for row in tape:
        batch,masks,_=frames[row['task'],row['frame']]
        obj=torch.load(OUT/f"cache/draw{row['draw']:05d}.pt",map_location='cpu',weights_only=False)
        cc=torch.load(OUT/f"cache/clean_t{row['task']}_f{row['frame']}.pt",map_location='cpu',weights_only=False)['cache']
        clean=batch_to_cuda(batch);bg=batch_to_cuda(altered(batch,masks,row['specs']));noise=row['noise'].cuda()
        target=dataclasses.replace(gpu_cache(cc),noise_sha256=obj['noise_sha256'],
            normalized=obj['teacher_normalized'].cuda(),actions=obj['teacher_actions'].cuda())
        cases.append(dict(clean=clean,bg=bg,noise=noise,target=target,bg_cache=gpu_cache(obj['bg_cache'])))
    return cases


def run_backward(policy,bridge,case,scale=1.):
    values=[];predictions=[]
    for b,c in ((case['bg'],case['bg_cache']),(case['clean'],case['target'])):
        loss,f,a,n=batch_terms(policy,b,c,case['target'],case['noise'],bridge)
        values.extend([float(f.detach()),float(a.detach())]);predictions.append(n.detach().cpu())
        assert torch.isfinite(loss);(loss*scale).backward()
    return values,predictions


def combine(policy,cases):
    clean=collate([c['clean'] for c in cases]);bg=collate([c['bg'] for c in cases]);noise=torch.cat([c['noise'] for c in cases])
    target=make_cache(policy,clean,[c['target'] for c in cases],noise)
    bc=make_cache(policy,bg,[c['bg_cache'] for c in cases],noise)
    return dict(clean=clean,bg=bg,noise=noise,target=target,bg_cache=bc)


def main():
    DEST.mkdir(exist_ok=True);assert not (DEST/'summary.json').exists()
    result=dict(status='RUNNING',sizes=[1,2,4,8],source_draws=list(range(8)),repeats=3,warmups=1,
        concurrent_original_training=True,live_updates=0,changed_live_job=False,
        interpretation='Batch changes optimizer grouping; numerical comparison is against mean single-example gradients, not sequential SGD trajectory.')
    results=[]
    try:
        actor=load_actor();policy=actor._model;bridge=PostConnectorBridge().cuda().train()
        ckpt=OUT/'checkpoints/epoch01.pt';bridge.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=False)['bridge'])
        before=(model_hash(policy),buffers_hash(policy),model_hash(bridge));cases=load_cases(policy)
        for size in result['sizes']:
            print('BATCH_START',size,flush=True)
            selected=cases[:size];merged=combine(policy,selected)
            bridge.zero_grad(set_to_none=True);refvalues=[];refpred=[]
            for c in selected:
                v,p=run_backward(policy,bridge,c,1./size);refvalues.append(v);refpred.append(p)
            refgrad=torch.cat([p.grad.detach().float().cpu().flatten() for p in bridge.parameters()])
            bridge.zero_grad(set_to_none=True);values,pred=run_backward(policy,bridge,merged)
            grad=torch.cat([p.grad.detach().float().cpu().flatten() for p in bridge.parameters()])
            assert torch.isfinite(grad).all()
            row=dict(batch_size=size,loss_components=values,mean_single_components=np.mean(refvalues,axis=0).tolist(),
                gradient_bit_exact=torch.equal(refgrad,grad),gradient_max_abs=float((refgrad-grad).abs().max()),
                gradient_relative_l2=float(torch.linalg.vector_norm(grad-refgrad)/torch.linalg.vector_norm(refgrad).clamp_min(1e-20)),
                gradient_cosine=float(torch.nn.functional.cosine_similarity(grad,refgrad,dim=0)),
                normalized_action_max_abs=max(float((pred[k]-torch.cat([p[k] for p in refpred])).abs().max()) for k in range(2)))
            bridge.zero_grad(set_to_none=True);run_backward(policy,bridge,merged);torch.cuda.synchronize()
            times=[];torch.cuda.reset_peak_memory_stats()
            for repeat in range(3):
                bridge.zero_grad(set_to_none=True);torch.cuda.synchronize();start=time.perf_counter()
                run_backward(policy,bridge,merged);torch.cuda.synchronize();times.append(time.perf_counter()-start)
            row.update(seconds=times,median_seconds=float(np.median(times)),source_samples_per_second=size/float(np.median(times)),
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
            results.append(row);result['results']=results
            (DEST/'progress.json').write_text(json.dumps(result,indent=2)+'\n')
            print('BATCH_RESULT',json.dumps(row),flush=True)
            del merged,refgrad,grad
            bridge.zero_grad(set_to_none=True);torch.cuda.empty_cache()
        assert before==(model_hash(policy),buffers_hash(policy),model_hash(bridge))
        result.update(status='BENCHMARK_COMPLETE',parameters_buffers_unchanged=True)
    except Exception:
        result.update(status='BENCHMARK_ERROR',error=traceback.format_exc(),results=results)
        print(result['error'],flush=True)
    finally:
        result['code_sha256']=sha(Path(__file__))
        (DEST/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
        print('BATCH_BENCH_FINAL',result['status'],flush=True)


if __name__=='__main__':main()
