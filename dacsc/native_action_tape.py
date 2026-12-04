"""Differentiate the complete native sampler, preserving its forward values.

The sampler change is out-of-place Euler addition, required for autograd.
The output unnormalizer's identical body runs without its no_grad decorator.
No Flow-velocity/feature proxy, checkpoint selection, adapter or parameter update.
"""
import torch
from dacsc.smolvla_causal_probe import ScopedMethods


def enable_module_grad(scope,module):
    body=getattr(module.forward,'__wrapped__',None)
    if body is None:raise RuntimeError('expected pinned no_grad wrapper')
    def forward(*args,**kw):return body(module,*args,**kw)
    scope.replace(module,'forward',forward)


class NativeActionTape(ScopedMethods):
    def __init__(self,policy):
        super().__init__();self.policy=policy;self.core=policy.model
        self.vision=self.core.vlm_with_expert.get_vlm_model().vision_model
        self.connector=self.core.vlm_with_expert.get_vlm_model().connector
        self.caps={k:[] for k in ('L0','L3','post')}
        self.counts=dict(encoder=0,prefill=0,flow=0)
        self.normalized_actions=None

    def __enter__(self):
        from lerobot.common.policies.smolvla.modeling_smolvla import make_att_2d_masks
        enable_module_grad(self,self.policy.unnormalize_outputs)
        for cut,module in [('L0',self.vision.embeddings),('L3',self.vision.encoder.layers[2]),('post',self.connector)]:
            def hook(mod,args,output,key=cut):
                x=output[0] if isinstance(output,tuple) else output
                if key=='L0':x=x.detach().requires_grad_(True)
                assert x.requires_grad and x.ndim==3
                self.caps[key].append(x)
                return (x,*output[1:]) if isinstance(output,tuple) else x
            self.handles.append(module.register_forward_hook(hook))
        def encoder(*args):self.counts['encoder']+=1
        self.handles.append(self.vision.encoder.register_forward_hook(encoder))
        original_forward=self.core.vlm_with_expert.forward
        def forward(*args,**kw):
            if kw.get('fill_kv_cache'):self.counts['prefill']+=1
            return original_forward(*args,**kw)
        self.replace(self.core.vlm_with_expert,'forward',forward)
        original_denoise=self.core.denoise_step
        def denoise(*args,**kw):self.counts['flow']+=1;return original_denoise(*args,**kw)
        self.replace(self.core,'denoise_step',denoise)
        def sample(images,img_masks,lang_tokens,lang_masks,state,noise=None):
            assert noise is not None,'explicit locked noise required'
            prefix,pad,att=self.core.embed_prefix(images,img_masks,lang_tokens,lang_masks,state=state)
            mask=make_att_2d_masks(pad,att);positions=torch.cumsum(pad,dim=1)-1
            _,past=self.core.vlm_with_expert.forward(attention_mask=mask,position_ids=positions,past_key_values=None,
                inputs_embeds=[prefix,None],use_cache=self.core.config.use_cache,fill_kv_cache=True)
            dt=torch.tensor(-1.0/self.core.config.num_steps,dtype=torch.float32,device=state.device)
            x=noise;time=torch.tensor(1.,dtype=torch.float32,device=state.device)
            while time>=-dt/2:
                velocity=self.core.denoise_step(pad,past,x,time.expand(state.shape[0]))
                x=x+dt*velocity
                time=time+dt
            self.normalized_actions=x
            return x
        self.replace(self.core,'sample_actions',sample)
        return self


def gram_pair(gradient):
    """One scalar output derivative [N,D], with the proposal's literal means."""
    g=gradient.double();n=g.shape[0]
    diagonal=g.T@g/n;mean=g.mean(0)
    coherent=mean[:,None]*mean[None,:]
    return diagonal,coherent
