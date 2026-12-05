"""One cached source input, zero optimizer steps; bridge native value/gradient gate."""
import time
import numpy as np
import torch
from audit_smolvla_causal_source import (ROOT,SOURCE,RECEIPT,RECEIPT_HASH,BASE_HASH,
    sha,read,write,load_actor,batch_to_cuda,framehash,model_hash,buffers_hash,rng_hash,tensor_hash)
from preflight_native_pullback import forward_pair
from dacsc.post_bridge import PostConnectorBridge

OUT=ROOT/'runs/dacsc_bridge_stage1_design_v1'


def main():
    assert sha(RECEIPT)==RECEIPT_HASH
    source=read(RECEIPT)['tasks'][0];assert source['task']==0
    path=SOURCE/'task0.pt';assert sha(path)==source['cache_sha256']
    batch=torch.load(path,map_location='cpu',weights_only=False)['batches'][0]
    assert framehash(batch)==source['frame_sha256'][0]
    actor=load_actor();p=actor._model;assert model_hash(p)==BASE_HASH
    bh=buffers_hash(p);versions=[v._version for v in p.parameters()]
    # Isolate initialization from native policy/global RNG.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(20261205);bridge=PostConnectorBridge().cuda().train()
    bridge_hash=model_hash(bridge)
    noise=torch.randn((1,50,p.config.max_action_dim),generator=torch.Generator().manual_seed(0)).cuda()
    nh=tensor_hash(noise);rng=rng_hash();start=time.monotonic();batch=batch_to_cuda(batch)
    actor.reset(0)
    with torch.inference_mode():frozen=p.predict_action_chunk(dict(batch),noise=noise.clone()).clone()
    module=p.model.vlm_with_expert.get_vlm_model().connector
    calls=[]
    def hook(mod,args,output):
        assert tuple(output.shape)==(1,64,960)
        result=bridge(output);calls.append(dict(shape=list(result.shape),dtype=str(result.dtype)))
        return result
    handle=module.register_forward_hook(hook)
    try:
        native,differentiable,tape,checks=forward_pair(actor,batch,noise)
        assert torch.equal(native,frozen),'zero bridge changed full native unpadded actions'
        # A scalar native command probe is a derivative smoke test, NOT a training target.
        probe=(differentiable[0,0,:6]*torch.arange(1,7,device=noise.device)).sum()
        grad,=torch.autograd.grad(probe,bridge.up.weight,allow_unused=False)
        assert torch.isfinite(grad).all() and grad.float().norm()>0
    finally:handle.remove()
    assert len(calls)==4 # native and differentiable passes, both cameras.
    assert model_hash(p)==BASE_HASH and buffers_hash(p)==bh and versions==[v._version for v in p.parameters()]
    assert model_hash(bridge)==bridge_hash and all(v.grad is None for v in p.parameters())
    assert tensor_hash(noise)==nh and rng_hash()==rng
    result=dict(status='PREFLIGHT_PASS_NOT_TRAINED',source_task=0,source_frame=0,
        source_cache_sha256=source['cache_sha256'],source_frame_sha256=source['frame_sha256'][0],
        parameters=sum(v.numel() for v in bridge.parameters()),
        all_checks=checks,zero_bridge_full50_equal_frozen=True,native_up_projection_gradient_norm=float(grad.float().norm()),
        bridge_and_backbone_parameters_unchanged=True,backbone_buffers_versions_unchanged=True,
        optimizer_steps=0,no_environment_no_dev_no_blind=True,
        note='Reuses the census tape for smoke testing only; a training tape must detach frozen vision and start autograd at the bridge,not keep L0 leaves.',
        seconds=time.monotonic()-start,code_sha256={name:sha(ROOT/name) for name in (
            'dacsc/post_bridge.py','scripts/preflight_post_bridge.py','tests/test_post_bridge.py',
            'scripts/preflight_native_pullback.py','dacsc/native_action_tape.py')})
    write(OUT/'bridge_preflight.json',result)
    print('POST_BRIDGE_PREFLIGHT_PASS',result['parameters'],result['native_up_projection_gradient_norm'],flush=True)


if __name__=='__main__':main()
