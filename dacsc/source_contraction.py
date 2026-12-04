"""One preregistered finite source diagnostic, not a certified safe adapter."""
import numpy as np
from dacsc.pullback_moments import covariance_from_moments,merge_moments


def fit(stats,tasks,view):
    p=f'post_v{view}'
    moments=[{k:s[p+'_'+k] for k in ('n','sx','sxx','srx','sr2')} for s in [stats[t] for t in tasks]]
    pooled=merge_moments(moments);sigma,_=covariance_from_moments(pooled)
    mu=pooled['sx']/pooled['n'];c,v=np.linalg.eigh(sigma)
    if c.min()<=0:raise ValueError('non-SPD covariance')
    root=(v*np.sqrt(c))@v.T;inv=(v/np.sqrt(c))@v.T
    m=np.zeros_like(sigma);traces=[]
    for component in ('xyz','rotation'):
        g=sum(stats[t][p+'_'+component+'_coh'] for t in tasks)/sum(int(stats[t]['frames']) for t in tasks)
        part=root@g@root;tr=float(np.trace(part));traces.append(tr)
        if not np.isfinite(tr) or tr<=np.finfo(float).tiny:raise ValueError('zero/nonfinite component trace: abstain whole fit')
        m+=part/tr
    eig,u=np.linalg.eigh((m+m.T)/2);tol=np.finfo(float).eps*len(mu)*max(1.,np.linalg.norm(m,2))
    if eig.min() < -tol:raise ValueError('non-PSD combined action metric')
    eig=np.maximum(eig,0);mean=eig.mean();w=mean/(eig+mean)
    # Row-vector convention: x -> whiten -> shrink -> unwhiten.
    residual=inv@((u*w)@u.T)@root
    diagonal=np.diag(sigma);scale=np.median(diagonal)
    control=np.diag(scale/(diagonal+scale))
    return dict(mu=mu,inv=inv,root=root,eig=eig,u=u,residual=residual,control=control,
                component_traces=traces,euclidean_residual_norm=float(np.linalg.norm(residual,2)))


def score(x,fit):
    z=(np.asarray(x,dtype=np.float64)-fit['mu'])@fit['inv']
    return float(np.sqrt(np.mean(z*z)))


def apply(x,fit,radius,control=False):
    s=score(x,fit)
    if s<=radius:return x,dict(score=s,alpha=0.,passthrough=True)
    alpha=.5*(1-radius/s)
    y=np.asarray(x,dtype=np.float64)-alpha*((np.asarray(x,dtype=np.float64)-fit['mu'])@fit['control' if control else 'residual'])
    if not np.isfinite(y).all():raise ValueError('nonfinite contraction')
    return y,dict(score=s,alpha=alpha,passthrough=False)


def localization(delta,fit):
    z=np.asarray(delta,dtype=np.float64)@fit['inv'];e=np.sum((z@fit['u'])**2,axis=0)[::-1]
    total=float(e.sum())
    return dict(whitened_energy=total,cumulative_high_to_low=(np.cumsum(e)/total).tolist() if total>0 else None)
