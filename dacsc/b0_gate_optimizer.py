"""Two explicit AdamW parameter groups for the source-only gate-LR experiment."""
import torch


def make_optimizer(bridge,gate_multiplier=1.):
    if not 0<gate_multiplier<=1:raise ValueError('gate multiplier must be in (0,1]')
    body=[];gate=[]
    for name,param in bridge.named_parameters():
        (gate if name.startswith('token_gate.') else body).append(param)
    assert len(gate)==2 and len({id(p) for p in body+gate})==sum(1 for _ in bridge.parameters())
    return torch.optim.AdamW([dict(params=body,lr=.001,name='body'),dict(params=gate,lr=.001*gate_multiplier,name='token_gate')],
        lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=.01)
