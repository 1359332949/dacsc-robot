"""Native Euler autograd from detached post features only; no visual leaf graph."""
from dataclasses import dataclass
import hashlib
import torch
from dacsc.smolvla_causal_probe import ScopedMethods
from dacsc.native_action_tape import enable_module_grad


def tensor_digest(x):
    a=x.detach().contiguous().cpu()
    return hashlib.sha256(str(a.dtype).encode()+str(tuple(a.shape)).encode()+a.view(torch.uint8).numpy().tobytes()).hexdigest()


def batch_digest(batch):
    h=hashlib.sha256()
    for key,value in sorted(batch.items()):
        h.update(key.encode())
        h.update(tensor_digest(value).encode() if torch.is_tensor(value) else str(value).encode())
    return h.hexdigest()


@dataclass
class NativePostCache:
    input_sha256:str
    noise_sha256:str
    image_hashes:list
    features:list
    normalized:torch.Tensor
    actions:torch.Tensor


def capture_native_post(policy,batch,noise):
    """One original native call, retaining raw post tensors before prefix scaling."""
    core=policy.model;expert=core.vlm_with_expert;scope=ScopedMethods()
    original_embed=expert.embed_image;original_sample=core.sample_actions
    features=[];image_hashes=[];normalized=[];before=batch_digest(batch);nh=tensor_digest(noise)
    def embed(image):
        image_hashes.append(tensor_digest(image));out=original_embed(image)
        assert tuple(out.shape)==(1,64,960)
        features.append(out.detach().clone());return out
    def sample(*a,**kw):
        out=original_sample(*a,**kw);normalized.append(out.detach().clone());return out
    scope.replace(expert,'embed_image',embed);scope.replace(core,'sample_actions',sample)
    try:
        policy.reset()
        with torch.no_grad():actions=policy.predict_action_chunk(dict(batch),noise=noise.clone())
    finally:scope.__exit__()
    assert len(features)==len(image_hashes)==2 and len(normalized)==1
    assert tuple(normalized[0].shape)==(1,50,32) and tuple(actions.shape)==(1,50,7)
    assert batch_digest(batch)==before and tensor_digest(noise)==nh
    # Outside inference_mode: constants must be legal inputs to trainable linears.
    copied=[z.detach().clone() for z in features]
    assert all(not z.requires_grad and not torch.is_inference(z) for z in copied)
    return NativePostCache(before,nh,image_hashes,copied,normalized[0].detach().clone(),actions.detach().clone())


class PostActionTape(ScopedMethods):
    def __init__(self,policy,cache,bridge=None):
        super().__init__();self.policy=policy;self.core=policy.model;self.cache=cache;self.bridge=bridge
        self.counts=dict(encoder=0,connector=0,cached_embed=0,prefill=0,flow=0)
        self.normalized_actions=None;self.repaired_features=[]

    def __enter__(self):
        from lerobot.common.policies.smolvla.modeling_smolvla import make_att_2d_masks
        enable_module_grad(self,self.policy.unnormalize_outputs)
        expert=self.core.vlm_with_expert;vlm=expert.get_vlm_model()
        def encoder(*args):self.counts['encoder']+=1
        def connector(*args):self.counts['connector']+=1
        self.handles.append(vlm.vision_model.encoder.register_forward_hook(encoder))
        self.handles.append(vlm.connector.register_forward_hook(connector))
        def embed(image):
            view=self.counts['cached_embed'];assert view<2
            assert tensor_digest(image)==self.cache.image_hashes[view],'post cache/image mismatch'
            self.counts['cached_embed']+=1
            constant=self.cache.features[view]
            assert not constant.requires_grad and not torch.is_inference(constant)
            x=constant.clone() # native prefix can scale its return in-place
            fixed=x if self.bridge is None else self.bridge(x)
            self.repaired_features.append(fixed)
            return fixed.clone()
        self.replace(expert,'embed_image',embed)
        original_forward=expert.forward
        def forward(*a,**kw):
            if kw.get('fill_kv_cache'):self.counts['prefill']+=1
            return original_forward(*a,**kw)
        self.replace(expert,'forward',forward)
        original_denoise=self.core.denoise_step
        def denoise(*a,**kw):
            self.counts['flow']+=1;return original_denoise(*a,**kw)
        self.replace(self.core,'denoise_step',denoise)
        # Same pinned sampler body verified by the census; only out-of-place Euler.
        def sample(images,img_masks,lang_tokens,lang_masks,state,noise=None):
            assert noise is not None
            prefix,pad,att=self.core.embed_prefix(images,img_masks,lang_tokens,lang_masks,state=state)
            mask=make_att_2d_masks(pad,att);positions=torch.cumsum(pad,dim=1)-1
            _,past=expert.forward(attention_mask=mask,position_ids=positions,past_key_values=None,
                inputs_embeds=[prefix,None],use_cache=self.core.config.use_cache,fill_kv_cache=True)
            dt=torch.tensor(-1./self.core.config.num_steps,dtype=torch.float32,device=state.device)
            x=noise;time=torch.tensor(1.,dtype=torch.float32,device=state.device)
            while time>=-dt/2:
                velocity=self.core.denoise_step(pad,past,x,time.expand(state.shape[0]))
                x=x+dt*velocity;time=time+dt
            self.normalized_actions=x
            return x
        self.replace(self.core,'sample_actions',sample)
        return self


def cached_native_action(policy,batch,cache,noise,bridge=None):
    assert batch_digest(batch)==cache.input_sha256,'post cache/batch mismatch'
    assert tensor_digest(noise)==cache.noise_sha256,'teacher/noise mismatch'
    policy.reset()
    with PostActionTape(policy,cache,bridge) as tape:
        actions=policy.predict_action_chunk(dict(batch),noise=noise.clone())
    assert tape.counts==dict(encoder=0,connector=0,cached_embed=2,prefill=1,flow=10),tape.counts
    assert len(tape.repaired_features)==2
    return actions,tape.normalized_actions,tape.repaired_features,dict(tape.counts)
