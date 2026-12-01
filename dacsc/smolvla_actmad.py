"""Explicit LN-only ActMAD-inspired VLA port; not original ActMAD or SALT's port.

Current-frame, per-view pooled patch mean/std L1 at SigLIP layers3/6/9/12;
one Adam1e-4 update per replan; FP32 optimizer masters, native BF16 forward.
No gate, target labels, success feedback, sliding window, or test hyperparameter
search. Everything is reset per episode. PyTorch LN version counters increase
on updates/restoration; exact restoration concerns values and grad flags.
"""
from __future__ import annotations
import torch
from torch import nn

LAYERS=(3,6,9,12)

class SmolVLAActMAD:
    implementation_id='actmad_inspired_ln_l1_adam_v1'
    def __init__(self, actor, references, lr=1e-4):
        self.actor=actor;self.policy=actor._model
        self.vision=self.policy.model.vlm_with_expert.vlm.model.vision_model
        self.refs=references;self.lr=float(lr);self.closed=False;self.capturing=False
        assert list(self.policy.config.image_features)==['observation.images.image','observation.images.image2']
        assert not self.policy.training and all(not p.requires_grad for p in self.policy.parameters())
        selected={id(p) for m in self.vision.modules() if isinstance(m,nn.LayerNorm) for p in m.parameters(recurse=False)}
        self.named=[(n,p) for n,p in self.policy.named_parameters() if id(p) in selected]
        assert self.named and len(self.vision.encoder.layers)==12
        self.initial=[p.detach().clone() for _,p in self.named]
        self.masters=[nn.Parameter(p.detach().float().clone(),requires_grad=True) for _,p in self.named]
        self.non_ln=[p for p in self.policy.parameters() if id(p) not in selected]
        self.non_ln_versions=[p._version for p in self.non_ln]
        self.opt=torch.optim.Adam(self.masters,lr=self.lr)
        self.handles=[self.vision.encoder.layers[l-1].register_forward_hook(self._hook(l)) for l in LAYERS]
        self.steps=0;self.last={};self.restore_receipt=None

    def _hook(self,layer):
        def hook(_module,_args,out):
            if not self.capturing:return None
            view=self.counts[layer];self.counts[layer]+=1
            assert view in (0,1)
            x=out[0] if isinstance(out,tuple) else out
            assert tuple(x.shape)==(1,1024,768) and x.dtype==torch.bfloat16
            m=x.float().mean(1)[0];sd=x.float().std(1,unbiased=False)[0]
            mu,ss,_=self.refs[layer]
            assert mu.shape==ss.shape==(2,768)
            loss=(m-mu[view]).abs().mean()+(sd-ss[view]).abs().mean()
            self.losses.append(loss)
            self.stats.append(dict(layer=layer,view=view,mean_abs_error=float((m-mu[view]).abs().mean().detach()),std_abs_error=float((sd-ss[view]).abs().mean().detach())))
            return None
        return hook

    def update(self,obs):
        assert not self.closed and not self.capturing
        if self.lr==0:
            self.last=dict(updated=False,steps=self.steps,lr=0.,native_bf16=True,parameter_l2=0.)
            return self.last
        cpu_rng=torch.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state().clone()
        self.counts={l:0 for l in LAYERS};self.losses=[];self.stats=[]
        with torch.inference_mode(False),torch.enable_grad():
            # Same upstream CPU normalization, image rotation and native resize.
            batch=self.actor._build_observation(obs)
            batch=self.policy._prepare_batch(batch)
            images,masks=self.policy.prepare_images(batch)
            assert len(images)==2 and all(bool(x.all()) for x in masks)
            for _,p in self.named:p.requires_grad_(True);p.grad=None
            before=[p.detach().float().clone() for _,p in self.named]
            try:
                self.capturing=True
                for image in images:
                    self.vision(pixel_values=image.to(dtype=self.vision.dtype),patch_attention_mask=None)
                self.capturing=False
                assert all(v==2 for v in self.counts.values()) and len(self.losses)==8
                loss=torch.stack(self.losses).mean()
                assert torch.isfinite(loss)
                self.opt.zero_grad(set_to_none=True);loss.backward()
                grad_sq=0.;nonzero=0
                for (_name,p),master in zip(self.named,self.masters):
                    if p.grad is None:master.grad=None;continue
                    assert torch.isfinite(p.grad).all()
                    master.grad=p.grad.detach().float().clone();grad_sq+=float(master.grad.square().sum());nonzero+=int(bool((master.grad!=0).any()))
                assert nonzero>0,'No gradient reached any LayerNorm'
                self.opt.step();self.opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for (_,p),master in zip(self.named,self.masters):p.copy_(master.to(dtype=p.dtype))
                delta=float(sum((p.detach().float()-b).square().sum() for (_,p),b in zip(self.named,before)).sqrt())
                assert delta>0 and all(torch.isfinite(p).all() for _,p in self.named)
                self.steps+=1
                self.last=dict(updated=True,steps=self.steps,lr=self.lr,loss=float(loss.detach()),parameter_l2=delta,
                    grad_l2=grad_sq**.5,nonzero_grad_tensors=nonzero,vision_update_calls=2,native_bf16=True,view_stats=self.stats)
            finally:
                self.capturing=False
                for _,p in self.named:p.grad=None;p.requires_grad_(False)
                self.losses=[]
        assert torch.equal(cpu_rng,torch.get_rng_state()) and torch.equal(cuda_rng,torch.cuda.get_rng_state()),'Adaptation consumed policy RNG'
        assert self.non_ln_versions==[p._version for p in self.non_ln]
        assert all(p.grad is None and not p.requires_grad for p in self.policy.parameters())
        return self.last

    def close(self):
        if self.closed:return self.restore_receipt
        self.capturing=False
        for h in self.handles:h.remove()
        with torch.no_grad():
            for (_,p),initial in zip(self.named,self.initial):p.copy_(initial)
        for _,p in self.named:p.requires_grad_(False);p.grad=None
        self.opt.zero_grad(set_to_none=True);self.opt.state.clear()
        assert all(torch.equal(p,initial) for (_,p),initial in zip(self.named,self.initial))
        assert self.non_ln_versions==[p._version for p in self.non_ln]
        assert all(not p.requires_grad and p.grad is None for p in self.policy.parameters())
        self.closed=True
        self.restore_receipt=dict(layernorm_values_exact=True,non_layernorm_versions_unchanged=True,
            all_requires_grad_false=True,all_grad_none=True,optimizer_state_cleared=True,updates=self.steps,
            note='LN version counters monotonically increase, not reset')
        return self.restore_receipt
