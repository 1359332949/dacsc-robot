"""Development-only border-similarity attention probe; no learned parameters.

Similarity is a heuristic, not a segmentation or safety certificate. Token927
is excluded only as a border reference, never removed from visual evidence.
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F


def border_map(features, grid=32):
    if features.ndim != 3 or features.shape[1] != grid * grid:
        raise ValueError('expected [B,grid*grid,C]')
    x = F.normalize(features.float(), dim=-1)
    ids = torch.arange(grid * grid, device=x.device)
    edge = ((ids // grid == 0) | (ids // grid == grid-1) |
            (ids % grid == 0) | (ids % grid == grid-1)) & (ids != 927)
    p = x[:, edge].mean(1)
    valid = p.norm(dim=-1, keepdim=True) > 1e-8
    p = F.normalize(p, dim=-1)
    sim = (x * p[:, None]).sum(-1).clamp(-1, 1)
    med = sim.median(dim=1, keepdim=True).values
    weight = ((sim-med)/(1-med).clamp_min(1e-6)).clamp(0, 1)
    weight = torch.where(valid, weight, torch.zeros_like(weight))
    if not torch.isfinite(weight).all():
        raise ValueError('nonfinite routing weights')
    return sim, weight


def control_map(coarse, arm):
    if arm == 'spatial':
        return coarse
    if arm == 'uniform':
        return coarse.mean(-1, keepdim=True).expand_as(coarse)
    if arm == 'permuted':
        # Local CPU generator: preserves global Torch/CUDA/Flow streams.
        gen = torch.Generator(device='cpu').manual_seed(20261204)
        order = torch.randperm(coarse.shape[-1], generator=gen).to(coarse.device)
        return coarse[:, order]
    raise ValueError(arm)


def biased_attention(expert, mask, batch, head_dim, q, k, v, bias):
    """Native eager arithmetic, with one additive key bias before native masking."""
    groups = expert.num_attention_heads // expert.num_key_value_heads
    n = k.shape[1]
    k = k[:, :, :, None, :].expand(batch, n, expert.num_key_value_heads, groups, head_dim)
    k = k.reshape(batch, n, expert.num_key_value_heads*groups, head_dim)
    v = v[:, :, :, None, :].expand(batch, n, expert.num_key_value_heads, groups, head_dim)
    v = v.reshape(batch, n, expert.num_key_value_heads*groups, head_dim)
    scores = torch.matmul(q.float().transpose(1, 2), k.float().transpose(1, 2).transpose(2, 3))
    scores *= head_dim**-0.5
    scores = scores.to(torch.float32)
    scores = scores + bias[:, None, None, :n]
    scores = torch.where(mask[:, None, :, :], scores, torch.finfo(scores.dtype).min)
    probs = F.softmax(scores, dim=-1).to(v.dtype)
    out = torch.matmul(probs, v.permute(0, 2, 1, 3))
    return out.permute(0, 2, 1, 3).reshape(batch, -1, expert.num_attention_heads*head_dim)


class BorderRouter:
    def __init__(self, policy, arm='spatial', strength=math.log(2)):
        self.core = policy.model
        self.expert = self.core.vlm_with_expert
        self.connector = self.expert.get_vlm_model().connector
        self.vision = self.expert.get_vlm_model().vision_model
        self.arm, self.strength = arm, float(strength)
        if not 0 <= self.strength <= math.log(2):
            raise ValueError('locked bounded strength')
        self.maps, self.coarse, self.spans = [], [], []
        self.counts = dict(encoder=0, prefill=0, flow=0, attention_prefill=0, attention_flow=0)
        self.saved = []
        self.bias = None

    def _replace(self, obj, name, fn):
        self.saved.append((obj, name, obj.__dict__.get(name), name in obj.__dict__))
        setattr(obj, name, fn)

    def __enter__(self):
        def layer(module, args, output):
            x = output[0] if isinstance(output, tuple) else output
            sim, w = border_map(x)
            # Use actual native shuffle: no guessed flatten/channel ordering.
            c = self.connector.pixel_shuffle(w[..., None], self.connector.scale_factor).mean(-1)
            self.maps.append((sim.detach(), w.detach()))
            self.coarse.append(c.detach())
        self.layer_hook = self.vision.encoder.layers[11].register_forward_hook(layer)
        def encoder(*args):
            self.counts['encoder'] += 1
        self.encoder_hook = self.vision.encoder.register_forward_hook(encoder)
        original_image = self.expert.embed_image
        def embed_image(image):
            result = original_image(image)
            assert result.shape[1] == self.coarse[-1].shape[1]
            self.lengths.append(result.shape[1])
            return result
        self._replace(self.expert, 'embed_image', embed_image)
        original_prefix = self.core.embed_prefix
        def prefix(*args, **kw):
            self.maps, self.coarse, self.lengths, self.spans = [], [], [], []
            result = original_prefix(*args, **kw)
            assert len(self.coarse) == 2
            emb = result[0]
            self.bias = torch.zeros(emb.shape[:2], dtype=torch.float32, device=emb.device)
            offset = 0
            for c, n in zip(self.coarse, self.lengths):
                if self.core.add_image_special_tokens:
                    offset += self.core.global_image_start_token.numel()
                self.spans.append((offset, offset+n))
                self.bias[:, offset:offset+n] = -self.strength * control_map(c, self.arm)
                offset += n
                if self.core.add_image_special_tokens:
                    offset += self.core.image_end_token.numel()
            self.prefix_len = emb.shape[1]
            return result
        self._replace(self.core, 'embed_prefix', prefix)
        original_forward = self.expert.forward
        def forward(*args, **kw):
            self.phase = 'prefill' if kw.get('fill_kv_cache') else 'flow'
            self.counts[self.phase] += 1
            return original_forward(*args, **kw)
        self._replace(self.expert, 'forward', forward)
        original_interface = self.expert.get_attention_interface
        def interface():
            if self.strength == 0:
                return original_interface()
            def attention(mask, b, d, q, k, v):
                assert mask.dtype == torch.bool
                self.counts['attention_'+self.phase] += 1
                bias = self.bias
                if k.shape[1] > bias.shape[1]:
                    bias = F.pad(bias, (0, k.shape[1]-bias.shape[1]))
                return biased_attention(self.expert, mask, b, d, q, k, v, bias)
            return attention
        self._replace(self.expert, 'get_attention_interface', interface)
        return self

    def __exit__(self, *exc):
        self.layer_hook.remove()
        self.encoder_hook.remove()
        for obj, name, old, existed in reversed(self.saved):
            if existed:
                setattr(obj, name, old)
            else:
                delattr(obj, name)
        self.saved.clear()
