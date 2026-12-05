"""Route-1 source-trained channel bridge. No unconditional geometry guarantee."""
import torch
from torch import nn


class DACSCChannelBridge(nn.Module):
    def __init__(self, priors=None, dim=960, hidden=256):
        super().__init__()
        self.dim=dim
        defaults=dict(mu_src=torch.zeros(2,dim),std_src=torch.ones(2,dim),omega_src=torch.ones(2,dim),
                      pi_prior=torch.full((2,dim),.5),u_prob=torch.full((2,dim),1./dim),
                      tau_src=torch.ones(2),kappa_src=torch.ones(2))
        if priors is not None:
            if set(priors)!=set(defaults):raise ValueError('complete, explicit source priors required')
            defaults={k:torch.as_tensor(v,dtype=torch.float32).detach().clone() for k,v in priors.items()}
        for key,value in defaults.items():
            expected=(2,) if key in ('tau_src','kappa_src') else (2,dim)
            if tuple(value.shape)!=expected or not torch.isfinite(value).all():raise ValueError(key)
            self.register_buffer(key,value)
        if not (self.std_src>0).all() or not (self.omega_src>0).all() or not (self.kappa_src>0).all():raise ValueError('positive scales required')
        if not ((self.pi_prior>0)&(self.pi_prior<1)).all():raise ValueError('pi outside (0,1)')
        if not (self.u_prob>0).all() or not torch.allclose(self.u_prob.sum(-1),torch.ones(2)):raise ValueError('invalid channel weights')
        self.register_buffer('target_mu',self.mu_src.clone());self.register_buffer('target_std',self.std_src.clone())
        self.register_buffer('calibrated_mode',torch.tensor(False))
        self.w_align=nn.Parameter(torch.zeros(2,dim))
        self.input_norm=nn.LayerNorm(dim);self.down=nn.Linear(dim,hidden)
        self.mlp_norm=nn.LayerNorm(hidden)
        self.mlp=nn.Sequential(nn.Linear(hidden,2*hidden),nn.GELU(),nn.Linear(2*hidden,hidden))
        self.token_gate=nn.Linear(hidden,1);self.channel_gate=nn.Linear(hidden,hidden)
        self.up=nn.Linear(hidden,dim,bias=False);nn.init.zeros_(self.up.weight)

    @staticmethod
    def moments(x):
        p=x.float();return p.mean(1),torch.sqrt(p.var(1,unbiased=False)+1e-6)

    def score(self,x,view):
        if view not in (0,1):raise ValueError('explicit camera view 0/1 required')
        m,s=self.moments(x)
        z2=((m-self.mu_src[view]).square()+(s-self.std_src[view]).square())/self.omega_src[view].square()
        return (z2*self.u_prob[view]).sum(-1)

    def forward(self,x,view):
        if x.ndim!=3 or tuple(x.shape[1:])!=(64,self.dim):raise ValueError('expected Bx64x960 post-Connector features')
        if bool(self.calibrated_mode):raise RuntimeError('target calibration forbidden in route1_3d_v1')
        if not torch.isfinite(x).all():raise ValueError('finite native features required')
        p=x.float();m,s=self.moments(p);score=self.score(p,view)
        g=torch.tanh(torch.relu(score-self.tau_src[view])/self.kappa_src[view])[:,None,None]
        gamma=(self.std_src[view]/s).clamp(.5,2.)
        aligned=gamma[:,None,:]*(p-m[:,None,:])+self.mu_src[view][None,None,:]
        delta=self.pi_prior[view][None,None,:]*(aligned-p)
        h=self.down(self.input_norm(p+delta));h=h+self.mlp(self.mlp_norm(h))
        gated=h*torch.sigmoid(self.token_gate(h))*torch.sigmoid(self.channel_gate(h))
        rest=(.5+.5*self.pi_prior[view])[None,None,:]*self.up(gated)
        residual=self.w_align[view][None,None,:]*delta+rest
        return (p+g*residual).to(x.dtype)


class ViewRoutedBridge(nn.Module):
    """Fresh per-native-call adapter; old sealed PostActionTape stays unchanged."""
    def __init__(self,bridge):super().__init__();self.bridge=bridge;self.calls=0
    def forward(self,x):
        view=self.calls;self.calls+=1
        if view not in (0,1):raise RuntimeError('unexpected third image view')
        return self.bridge(x,view) if isinstance(self.bridge,DACSCChannelBridge) else self.bridge(x)
