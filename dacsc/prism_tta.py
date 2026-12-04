"""PRISM Stage-1 forward-only hypothesis, not a validated action safety filter.

No labels, learning, RNG draws or target fitting. All tensors are per-view.
The background branch deliberately does not use kappa/psi. Fixed shrinkage is
not a fitted Ledoit-Wolf estimator. Helpers use FP32 except source accumulation.
"""
from __future__ import annotations
from dataclasses import dataclass
from unittest.mock import patch
import math
import torch
from dacsc.smolvla_soh import spatial_hf_ratio

VARIANTS = {
    'gate_l3': (False, False, True, False),
    'bg_l0': (True, False, False, False),
    'sensor_l0_l3': (False, True, True, False),
    'sensor_l0_l3_fft': (False, True, True, True),
    'full_nofft': (True, True, True, False),
    'full_fft': (True, True, True, True),
}


def finite(x):
    if not torch.isfinite(x).all():
        raise ValueError('nonfinite PRISM tensor')
    return x


def residual(x, q):
    return x - (x @ q) @ q.T


def matrix_power_spd(c, exponent):
    c = finite(c.float())
    ev, vec = torch.linalg.eigh((c + c.T) * .5)
    return (vec * ev.clamp_min(1e-6).pow(exponent)) @ vec.T


def covariance(z):
    z = z.float() - z.float().mean(0)
    if z.shape[0] < 2:
        raise ValueError('covariance needs at least two tokens')
    return z.T @ z / (z.shape[0] - 1)


def bw_transport(z, source_cov, delta=.1):
    """Centered row-vector transport; exact only for the floored surrogate SPD.

    With zero empirical covariance the regularized map stays finite but cannot
    create missing information. No source mean is added.
    """
    z = finite(z.float())
    if z.ndim != 2 or not 0 <= delta <= 1:
        raise ValueError('BW shape/delta')
    ct = covariance(z)
    eye = torch.eye(ct.shape[0], device=ct.device)
    ct = (1-delta)*ct + delta*ct.trace()/ct.shape[0]*eye
    root, inv = matrix_power_spd(ct, .5), matrix_power_spd(ct, -.5)
    middle = matrix_power_spd(root @ source_cov.float() @ root, .5)
    transform = inv @ middle @ inv
    return finite(z @ ((transform + transform.T)*.5))


def dc_basis(weight):
    if weight.ndim != 4 or weight.shape[1] != 3:
        raise ValueError('expected RGB convolution [out,3,kH,kW]')
    # SVD is rank-aware; QR alone manufactures DC directions if rank deficient.
    c = weight.float().sum((-2, -1))
    u, s, _ = torch.linalg.svd(c, full_matrices=False)
    tol = max(c.shape)*torch.finfo(c.dtype).eps*s.max()
    return u[:, s > tol]


@dataclass
class ViewStats:
    dc: torch.Tensor
    mu0: torch.Tensor
    u0: torch.Tensor
    bg0: torch.Tensor
    q0: torch.Tensor
    qac: torch.Tensor
    cov0: torch.Tensor
    q3: torch.Tensor
    cov3: torch.Tensor
    hf3: torch.Tensor
    amp3: torch.Tensor

    def to(self, device):
        return ViewStats(**{k: v.to(device) for k,v in vars(self).items()})


def gate(r3, r12, theta):
    if theta <= 0 or not all(math.isfinite(v) for v in (r3,r12,theta)):
        raise ValueError('invalid gate reference')
    eta = max(0., min(1., (r12-theta)/theta))
    kappa = r12/max(r3, 1e-4)
    psi = max(0., min(1., (kappa-.16)/(.30-.16)))
    return dict(R3=r3, R12=r12, theta=theta, eta=eta, kappa=kappa,
                psi=psi, alpha=eta*psi)


def background_diagnostics(e0, stats):
    p = e0.float()
    shift = ((p-stats.mu0) @ stats.dc).median(0).values
    corrected = p - shift @ stats.dc.T
    energy = residual(corrected-stats.mu0, stats.u0).square().sum(-1)/stats.q0.clamp_min(1e-6)
    omega = (1-1.5/energy.clamp_min(1.5)).clamp(0,1)
    ood, fg = float((energy > 1.5).float().mean()), float((energy <= 1.).float().mean())
    return omega, dict(pi_ood=ood, pi_fg=fg, occupancy_pass=ood >= .15 and fg >= .08)


def repair_l0(out, stats, gates, *, background, sensor):
    if out.ndim != 4 or tuple(out.shape) != (1,768,32,32):
        raise ValueError(f'patch_embedding contract changed: {tuple(out.shape)}')
    p = out.float().flatten(2).transpose(1,2)[0]
    omega, diag = background_diagnostics(p, stats)
    bg_on = background and gates['eta'] > 0 and diag['occupancy_pass']
    sensor_on = sensor and gates['alpha'] > 0
    diag.update(bg_applied=bool(bg_on), sensor_l0_applied=bool(sensor_on))
    if not bg_on and not sensor_on:
        return out, diag, omega  # exact object/dtype, no zero arithmetic
    y = p
    if bg_on:
        y = y - gates['eta']*omega[:,None]*residual(y-stats.bg0, stats.u0)
    if sensor_on:
        centered = y-y.mean(0)
        z = residual(centered, stats.dc) @ stats.qac
        y = y + gates['alpha']*(bw_transport(z, stats.cov0)-z) @ stats.qac.T
    return finite(y).T.reshape_as(out).to(out.dtype), diag, omega


def phase_gain(z, amp):
    grid = z.reshape(32,32,-1)
    spectrum = torch.fft.rfft2(grid, dim=(0,1))
    gain = (amp/(spectrum.abs().square()+.05*amp.square()).clamp_min(1e-12).sqrt()).clamp(1.,2.2)
    return torch.fft.irfft2(spectrum*gain, s=(32,32), dim=(0,1)).reshape_as(z)


def repair_l3(x, stats, gates, reference, fft=False):
    alpha = gates['alpha']
    if alpha == 0:
        return x
    p = x.float()[0]
    m, sd = p.mean(0), p.std(0, unbiased=False)
    centered = p-m
    z = centered @ stats.q3
    if fft and spatial_hf_ratio(p[None], sd[None]).mean() < stats.hf3:
        z = phase_gain(z, stats.amp3)
    transported = bw_transport(z, stats.cov3)
    # Old alpha=.75 bounded diagonal *scale*, in the orthogonal complement.
    # Source-mean translation deliberately excluded; per-frame mean is preserved.
    mu, ss, tau = (v.float() for v in reference)
    d2 = ((m-mu).square()+(sd-ss).square())/(ss.square()+1e-6)
    gain = ((.25*sd+.75*ss)/(sd.square()+1e-6).sqrt()).clamp(.5,2.)
    diag_delta = centered * torch.where(d2 > tau, gain-1, 0.)
    delta = (transported-centered@stats.q3) @ stats.q3.T + residual(diag_delta, stats.q3)
    return finite(p+alpha*delta)[None].to(x.dtype)


class PRISMAdapter:
    """Two-view probe → optional per-view re-encode → one native prefix/Flow.

    Used only for single-step diagnostics. Not a rollout API. Hooks always
    removed on errors. No call takes a domain/group label.
    """
    def __init__(self, policy, references, stats, theta, variant, *, force_zero=False):
        self.policy, self.core = policy, policy.model
        self.vision = self.core.vlm_with_expert.vlm.model.vision_model
        self.refs, self.stats, self.theta = references, stats, theta
        self.flags = VARIANTS[variant]
        self.force_zero = force_zero
        self.original = self.core.embed_prefix
        self.calls, self.last, self.maps = 0, None, []
        self.context = patch.object(self.core, 'embed_prefix', new=self._prefix)
        self.context.start()

    def _prefix(self, images, img_masks, lang_tokens, lang_masks, state=None):
        if self.calls or len(images) != 2:
            raise RuntimeError('PRISM supports exactly one bilateral prefix')
        self.calls += 1
        selected, captures = [], []
        for image in images:
            captured = {}
            def l0(m,a,o):
                if tuple(o.shape) != (1,768,32,32) or o.dtype != torch.bfloat16:
                    raise ValueError('native L0 shape/dtype changed')
                captured[0] = o.detach()
            def capture(layer):
                def hook(m,a,o): captured[layer] = (o[0] if isinstance(o,tuple) else o).detach()
                return hook
            handles = [self.vision.embeddings.patch_embedding.register_forward_hook(l0),
                       self.vision.encoder.layers[2].register_forward_hook(capture(3)),
                       self.vision.encoder.layers[11].register_forward_hook(capture(12))]
            try:
                selected.append(self.vision(pixel_values=image.to(self.vision.dtype), patch_attention_mask=None))
            finally:
                for h in handles: h.remove()
            captures.append(captured)
        bg, sensor0, sensor3, fft = self.flags
        diagnostics = []
        for view in range(2):
            scores = []
            for layer in (3,12):
                p = captures[view][layer].float()[0]
                mu,ss,tau = (v[view] for v in self.refs[layer])
                d2 = ((p.mean(0)-mu).square()+(p.std(0,unbiased=False)-ss).square())/(ss.square()+1e-6)
                scores.append(float((d2/tau.clamp_min(1e-6)).mean()))
            g = gate(*scores, float(self.theta[view]))
            if self.force_zero: g.update(eta=0.,alpha=0.)
            p0 = captures[view][0].float().flatten(2).transpose(1,2)[0]
            omega, d = background_diagnostics(p0, self.stats[view])
            d.update(bg_applied=bool(bg and g['eta']>0 and d['occupancy_pass']),
                     sensor_l0_applied=bool(sensor0 and g['alpha']>0))
            self.maps.append(omega.detach().cpu())
            active = d['bg_applied'] or d['sensor_l0_applied'] or (sensor3 and g['alpha']>0)
            if active:
                def l0(m,a,o):
                    return repair_l0(o,self.stats[view],g,background=bg,sensor=sensor0)[0]
                def l3(m,a,o):
                    x = o[0] if isinstance(o,tuple) else o
                    y = repair_l3(x,self.stats[view],g,tuple(v[view] for v in self.refs[3]),fft) if sensor3 else x
                    return (y,*o[1:]) if isinstance(o,tuple) else y
                handles = [self.vision.embeddings.patch_embedding.register_forward_hook(l0),
                           self.vision.encoder.layers[2].register_forward_hook(l3)]
                try:
                    selected[view] = self.vision(pixel_values=images[view].to(self.vision.dtype), patch_attention_mask=None)
                finally:
                    for h in handles: h.remove()
            diagnostics.append(dict(**g,**d,rerun=bool(active)))
        cursor = 0
        def cached(pixel_values, patch_attention_mask=None, **kwargs):
            nonlocal cursor
            if cursor>=2 or patch_attention_mask is not None or kwargs:
                raise RuntimeError('native camera interface changed')
            if not torch.equal(pixel_values, images[cursor].to(self.vision.dtype)):
                raise AssertionError('cached camera pixels/order changed')
            result = selected[cursor]; cursor += 1
            return result
        with patch.object(self.vision, 'forward', new=cached):
            output = self.original(images,img_masks,lang_tokens,lang_masks,state=state)
        if cursor != 2: raise RuntimeError('camera cache not consumed')
        self.last = dict(views=diagnostics,encoder_calls=2+sum(v['rerun'] for v in diagnostics))
        return output

    def close(self):
        self.context.stop()
