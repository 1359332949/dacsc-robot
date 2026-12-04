"""Offline source-only interventions; key deletion is dependence, not task truth."""
from __future__ import annotations
import torch
import torch.nn.functional as F


class ScopedMethods:
    def __init__(self):self.saved=[];self.handles=[]
    def replace(self,obj,name,value):
        self.saved.append((obj,name,obj.__dict__.get(name),name in obj.__dict__))
        setattr(obj,name,value)
    def __exit__(self,*exc):
        for h in self.handles:h.remove()
        for obj,name,old,existed in reversed(self.saved):
            if existed:setattr(obj,name,old)
            else:delattr(obj,name)


class VisualCache(ScopedMethods):
    """Cache only native embed_image results; retain full prefix/Flow execution."""
    def __init__(self,policy,cached=None):
        super().__init__();self.expert=policy.model.vlm_with_expert
        self.cached=cached;self.outputs=[];self.calls=0;self.encoder_calls=0
    def __enter__(self):
        original=self.expert.embed_image
        def embed(image):
            index=self.calls;self.calls+=1
            if self.cached is None:
                result=original(image);self.outputs.append(result.detach().clone());return result
            assert index<2 and self.cached[index].shape[1]==64
            return self.cached[index].clone()
        def encoder(*args):self.encoder_calls+=1
        self.handles.append(self.expert.get_vlm_model().vision_model.encoder.register_forward_hook(encoder))
        self.replace(self.expert,'embed_image',embed)
        return self


class AttentionProbe(ScopedMethods):
    def __init__(self,policy,deleted=(),record=False):
        super().__init__();self.core=policy.model;self.expert=self.core.vlm_with_expert
        self.deleted=tuple(int(i) for i in deleted);self.record=record
        if any(i<0 or i>=128 for i in self.deleted):raise ValueError('visual keys only')
        self.counts=dict(prefill=0,flow=0,attention_prefill=0,attention_flow=0)
        self.language=[];self.action=[];self.language_indices=None
    def __enter__(self):
        prefix_original=self.core.embed_prefix
        def prefix(images,img_masks,lang_tokens,lang_masks,state=None):
            assert len(images)==2 and not self.core.add_image_special_tokens
            result=prefix_original(images,img_masks,lang_tokens,lang_masks,state=state)
            self.language_indices=128+lang_masks[0].nonzero().flatten()
            assert result[0].shape[1]>=128+lang_masks.shape[1]+1
            return result
        self.replace(self.core,'embed_prefix',prefix)
        forward_original=self.expert.forward
        def forward(*args,**kw):
            self.phase='prefill' if kw.get('fill_kv_cache') else 'flow'
            self.counts[self.phase]+=1
            return forward_original(*args,**kw)
        self.replace(self.expert,'forward',forward)
        def interface():return self.attention
        self.replace(self.expert,'get_attention_interface',interface)
        return self
    def attention(self,mask,batch,head_dim,q,k,v):
        assert mask.dtype==torch.bool and batch==1
        self.counts['attention_'+self.phase]+=1
        heads=self.expert.num_attention_heads;kv=self.expert.num_key_value_heads;groups=heads//kv;n=k.shape[1]
        k=k[:,:,:,None,:].expand(batch,n,kv,groups,head_dim).reshape(batch,n,heads,head_dim)
        v=v[:,:,:,None,:].expand(batch,n,kv,groups,head_dim).reshape(batch,n,heads,head_dim)
        scores=torch.matmul(q.float().transpose(1,2),k.float().transpose(1,2).transpose(2,3))
        scores*=head_dim**-0.5;scores=scores.to(torch.float32)
        if self.deleted:
            mask=mask.clone();mask[:,:,list(self.deleted)]=False
        scores=torch.where(mask[:,None,:,:],scores,torch.finfo(scores.dtype).min)
        probs=F.softmax(scores,dim=-1)
        if self.record:
            if self.phase=='prefill':
                self.language.append(probs[:,:,self.language_indices,:128].mean((0,1,2)).detach())
            else:
                self.action.append(probs[:,:,:min(10,q.shape[1]),:128].mean((0,1,2)).detach())
        probs=probs.to(v.dtype)
        out=torch.matmul(probs,v.permute(0,2,1,3))
        return out.permute(0,2,1,3).reshape(batch,-1,heads*head_dim)
    def data(self):
        result=dict(counts=self.counts,deleted_keys=list(self.deleted))
        if self.record:
            language=torch.stack(self.language);action=torch.stack(self.action)
            assert language.shape==(32,128) and action.shape==(320,128)
            result.update(language_layers=language.cpu().tolist(),action_steps_layers=action.cpu().tolist(),
                          language_mean=language.mean(0).cpu().tolist(),action_mean=action.mean(0).cpu().tolist())
        return result
