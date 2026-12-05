"""Untrained, input-conditioned post-Connector prototype; no safety guarantee."""
import math
import torch
from torch import nn


class PostConnectorBridge(nn.Module):
    """Shared per-view 64x960 residual bridge; attention runs in a256D bottleneck.

    The final up projection alone is zero initialized. Do not bypass its training
    forward at zero: that would remove the gradient needed to start learning.
    Native vision features remain frozen. No old geometry projector is imposed.
    """

    def __init__(self, dim=960, hidden=256, heads=4, expansion=2):
        super().__init__()
        if hidden%heads or hidden%4:raise ValueError('hidden must divide heads and four spatial groups')
        self.dim,self.hidden,self.heads=dim,hidden,heads
        self.input_norm=nn.LayerNorm(dim)
        self.down=nn.Linear(dim,hidden)
        self.attn_norm=nn.LayerNorm(hidden)
        self.qkv=nn.Linear(hidden,3*hidden)
        self.attn_out=nn.Linear(hidden,hidden)
        self.ffn_norm=nn.LayerNorm(hidden)
        self.ffn=nn.Sequential(nn.Linear(hidden,expansion*hidden),nn.GELU(),nn.Linear(expansion*hidden,hidden))
        self.token_gate=nn.Linear(hidden,1)
        self.channel_gate=nn.Linear(hidden,hidden)
        self.up=nn.Linear(hidden,dim)
        nn.init.zeros_(self.up.weight);nn.init.zeros_(self.up.bias)
        axis=torch.arange(8,dtype=torch.float32)
        yy,xx=torch.meshgrid(axis,axis,indexing='ij')
        freq=torch.exp(-math.log(10000)*torch.arange(hidden//4,dtype=torch.float32)/(hidden//4))
        position=torch.cat([(xx.reshape(-1,1)*freq).sin(),(xx.reshape(-1,1)*freq).cos(),
                            (yy.reshape(-1,1)*freq).sin(),(yy.reshape(-1,1)*freq).cos()],dim=-1)
        self.register_buffer('position',position[None])

    def forward(self,x):
        if x.ndim!=3 or tuple(x.shape[1:])!=(64,self.dim):
            raise ValueError('expected batch x64x960 native per-view connector features')
        h=self.down(self.input_norm(x.float()))+self.position
        batch,n,_=h.shape
        q,k,v=self.qkv(self.attn_norm(h)).reshape(batch,n,3,self.heads,self.hidden//self.heads).permute(2,0,3,1,4)
        attention=torch.softmax((q@k.transpose(-1,-2))/math.sqrt(self.hidden//self.heads),dim=-1)
        mixed=(attention@v).transpose(1,2).reshape(batch,n,self.hidden)
        h=h+self.attn_out(mixed)
        h=h+self.ffn(self.ffn_norm(h))
        gated=h*torch.sigmoid(self.token_gate(h))*torch.sigmoid(self.channel_gate(h))
        residual=self.up(gated)
        return x+residual.to(x.dtype)
