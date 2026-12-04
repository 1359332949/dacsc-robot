"""Read-only optical deficiency candidate, not a competence/safety certificate.

Symmetric camera treatment. References fit source frames only. No labels,
network inference, learning, perturbation generation or RNG use.
"""
import torch
import torch.nn.functional as F

FEATURES=('log_laplacian_variance','log_local_contrast_rms')

def optical_features(images):
    """[views,3,H,W] native RGB floats[0,1] -> [views,2].

    Reflect boundaries avoid artificial black-edge defects. Contrast is the
    RMS9x9 local-mean residual, not semantic visibility or blur ground truth.
    """
    if images.ndim!=4 or images.shape[1]!=3 or min(images.shape[-2:])<9:
        raise ValueError('expected RGB image batch with sides>=9')
    x=images.float()
    if not torch.isfinite(x).all() or x.min()<0 or x.max()>1:
        raise ValueError('expected finite native [0,1] pixels')
    coefficients=x.new_tensor([.299,.587,.114])[None,:,None,None]
    y=(x*coefficients).sum(1,keepdim=True)
    kernel=x.new_tensor([[0,1,0],[1,-4,1],[0,1,0]])[None,None]
    lap=F.conv2d(F.pad(y,(1,1,1,1),mode='reflect'),kernel)
    variance=lap.flatten(1).var(1,unbiased=False)
    smooth=F.avg_pool2d(F.pad(y,(4,4,4,4),mode='reflect'),9,stride=1)
    contrast=(y-smooth).square().mean((1,2,3)).sqrt()
    return torch.stack([variance,contrast],-1).clamp_min(1e-12).log()


def fit_reference(frames):
    if frames.ndim!=3 or frames.shape[1:]!=(2,2) or not torch.isfinite(frames).all():
        raise ValueError('expected finite [frames,2views,2features]')
    median=frames.quantile(.5,dim=0)
    scale=(frames.quantile(.75,dim=0)-frames.quantile(.25,dim=0)).clamp_min(1e-6)
    return median,scale


def deficiency(features,reference):
    median,scale=reference
    deficits=((median-features)/scale).clamp_min(0)
    # OR across physical quality measures, symmetric mean across cameras;
    # source-crossfit calibrates the composite jointly, no independence claim.
    return deficits.max(-1).values.mean(-1), deficits


def fit_loto_quality(raw):
    if set(raw)!=set(range(10)):
        raise ValueError('require ten source tasks')
    output={}
    for target in range(10):
        outer=[t for t in range(10) if t!=target]
        calibration=[];folds={}
        for hold in outer:
            inner=[t for t in outer if t!=hold]
            refs=fit_reference(torch.cat([raw[t] for t in inner]))
            scores,_=deficiency(raw[hold],refs)
            calibration.append(scores);folds[str(hold)]=inner
        scores=torch.cat(calibration)
        med,scale=fit_reference(torch.cat([raw[t] for t in outer]))
        output[target]=dict(median=med,scale=scale,threshold=scores.quantile(.95),
                            outer_tasks=outer,inner_tasks=folds,source_scores=scores)
    return output
