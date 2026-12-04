"""One fixed illumination-normalized control; not a safety/competence oracle.

Implements the attachment literally: mu=E[y]+1e-4, denominators mu^2+1e-8
and mu+1e-4. Epsilon breaks exact scale invariance, especially near black.
Absolute fe0ce6a features remain in optical_quality.py unchanged.
"""
import torch
import torch.nn.functional as F


def optical_components(images):
    if images.ndim!=4 or images.shape[1]!=3 or min(images.shape[-2:])<9:
        raise ValueError('expected RGB image batch with sides>=9')
    x=images.float()
    if not torch.isfinite(x).all() or x.min()<0 or x.max()>1:
        raise ValueError('finite native [0,1] pixels required')
    y=(x*x.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
    k=x.new_tensor([[0,1,0],[1,-4,1],[0,1,0]])[None,None]
    lap=F.conv2d(F.pad(y,(1,1,1,1),mode='reflect'),k)
    variance=lap.flatten(1).var(1,unbiased=False)
    smooth=F.avg_pool2d(F.pad(y,(4,4,4,4),mode='reflect'),9,stride=1)
    contrast=(y-smooth).square().mean((1,2,3)).sqrt()
    return variance,contrast,y.mean((1,2,3))


def weber_features(images):
    variance,contrast,mean=optical_components(images)
    mu=mean+1e-4
    ratio=torch.stack((variance/(mu.square()+1e-8),contrast/(mu+1e-4)),-1)
    out=ratio.clamp_min(1e-12).log()
    if not torch.isfinite(out).all():raise ValueError('nonfinite Weber features')
    return out
