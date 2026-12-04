"""Source-frame preflight only; stop on any native/differentiable discrepancy."""
import argparse,time
from pathlib import Path
import numpy as np
import torch
from audit_smolvla_causal_source import (load_actor,SOURCE,RECEIPT,RECEIPT_HASH,BASE_HASH,sha,read,write,framehash,
 model_hash,buffers_hash,batch_to_cuda,tensor_hash,rng_hash)
from dacsc.native_action_tape import NativeActionTape
from dacsc.smolvla_causal_probe import ScopedMethods

OUT=Path('/hy-tmp/patch-diag/runs/native_pullback_v1')

def forward_pair(actor,batch,noise):
    policy=actor._model;core=policy.model;raw=[];features={k:[] for k in ('L0','L3','post')}
    original=core.sample_actions
    def capture(*a,**kw):
        out=original(*a,**kw);raw.append(out.detach().clone());return out
    scope=ScopedMethods();scope.replace(core,'sample_actions',capture)
    vision=core.vlm_with_expert.get_vlm_model().vision_model
    for name,module in [('L0',vision.embeddings),('L3',vision.encoder.layers[2]),('post',core.vlm_with_expert.get_vlm_model().connector)]:
        def hook(mod,args,output,key=name):
            x=output[0] if isinstance(output,tuple) else output
            features[key].append(x.detach().clone())
        scope.handles.append(module.register_forward_hook(hook))
    try:
        actor.reset(0)
        with torch.inference_mode():native=policy.predict_action_chunk(dict(batch),noise=noise.clone())
    finally:scope.__exit__()
    actor.reset(0)
    with torch.enable_grad(),NativeActionTape(policy) as tape:
        differentiable=policy.predict_action_chunk(dict(batch),noise=noise.clone())
        normalized=tape.normalized_actions
    native_exact=torch.equal(native,differentiable.detach());full_exact=torch.equal(raw[0],normalized.detach())
    feature_exact=all(len(features[k])==2 and len(tape.caps[k])==2 and all(torch.equal(a,b.detach()) for a,b in zip(features[k],tape.caps[k])) for k in features)
    diagnostics=dict(native_output_bit_exact=native_exact,normalized_full32_bit_exact=full_exact,
        native_max_abs_diff=float((native-differentiable.detach()).abs().max()),
        full32_max_abs_diff=float((raw[0]-normalized.detach()).abs().max()),calls=tape.counts,
        all_six_cut_features_bit_exact=feature_exact,
        shapes={k:[list(x.shape) for x in xs] for k,xs in tape.caps.items()})
    if not native_exact or not full_exact or not feature_exact:raise RuntimeError('primal mismatch: '+str(diagnostics))
    assert tape.counts==dict(encoder=2,prefill=1,flow=10)
    assert all(len(xs)==2 for xs in tape.caps.values())
    return native,differentiable,tape,diagnostics

def main(args):
    OUT.mkdir(parents=True,exist_ok=True);assert sha(RECEIPT)==RECEIPT_HASH
    actor=load_actor();model=actor._model;assert model_hash(model)==BASE_HASH
    before_buffers=buffers_hash(model);versions=[p._version for p in model.parameters()]
    gen=torch.Generator(device='cpu').manual_seed(0)
    noise=torch.randn((1,50,model.config.max_action_dim),generator=gen).cuda();nh=tensor_hash(noise)
    records=[]
    for task in range(args.tasks):
        receipt=read(RECEIPT)['tasks'][task];p=SOURCE/f'task{task}.pt';assert sha(p)==receipt['cache_sha256']
        frames=torch.load(p,map_location='cpu',weights_only=False)['batches']
        for index in ((0,len(frames)-1) if args.endpoints else (0,)):
            batch=frames[index];assert framehash(batch)==receipt['frame_sha256'][index]
            torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter();rng=rng_hash()
            native,diff,tape,diagnostics=forward_pair(actor,batch_to_cuda(batch),noise)
            leaves=[x for key in ('L0','L3','post') for x in tape.caps[key]]
            gradients=[]
            with torch.enable_grad():executed=diff.clamp(-1,1)[0,0,:6]
            assert executed.requires_grad,'executed action lost gradient graph'
            for axis in range(6):
                grads=torch.autograd.grad(executed[axis],leaves,retain_graph=axis<5,allow_unused=False)
                assert all(torch.isfinite(g).all() for g in grads)
                gradients.append([dict(norm=float(g.float().norm()),dtype=str(g.dtype),shape=list(g.shape)) for g in grads])
            torch.cuda.synchronize()
            assert tensor_hash(noise)==nh and rng_hash()==rng
            assert all(p.grad is None for p in model.parameters())
            row=dict(task=task,frame=index,source_hash=receipt['frame_sha256'][index],**diagnostics,
              gradients=gradients,seconds=time.perf_counter()-start,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
              native_first_action=native[0,0,:7].float().cpu().tolist())
            records.append(row);write(OUT/'preflight_progress.json',dict(records=records,status='RUNNING'))
            print('NATIVE_GRAD_PASS',task,index,row['seconds'],row['peak_allocated_mib'],flush=True)
            del native,diff,tape,leaves,grads,executed
    assert model_hash(model)==BASE_HASH and buffers_hash(model)==before_buffers and versions==[p._version for p in model.parameters()]
    result=dict(status='PASS',records=records,noise_sha256=nh,parameter_sha256=BASE_HASH,buffers_sha256=before_buffers,
        unchanged_parameters_buffers_versions=True,source_only=True,no_adapter=True,no_environment_actions=True,
        code_sha256={p:sha(Path('/hy-tmp/patch-diag')/p) for p in ('scripts/preflight_native_pullback.py','dacsc/native_action_tape.py')})
    write(OUT/'preflight.json',result);print('NATIVE_PULLBACK_PREFLIGHT_PASS',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--tasks',type=int,default=1);p.add_argument('--endpoints',action='store_true');main(p.parse_args())
