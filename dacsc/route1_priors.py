"""Source-only route1 moments and LOTO threshold; no validation inputs."""
import torch


def fit_source(clean_m,clean_s,bg_energy_sum,bg_visible_count,jacobian_channel_energy):
    arrays=[x.double() for x in (clean_m,clean_s,bg_energy_sum,bg_visible_count,jacobian_channel_energy)]
    m,s,energy,count,jac=arrays
    if m.ndim!=3 or m.shape[1:]!=(2,960) or any(x.shape!=m.shape for x in (s,energy,jac)) or count.shape!=m.shape[:2]:raise ValueError('source moment shapes')
    if not all(torch.isfinite(x).all() for x in arrays):raise ValueError('nonfinite source statistics')
    if (count.sum(0)<=0).any():raise ValueError('no effective source corruption in a view')
    if (jac<0).any() or (energy<0).any() or (s<=0).any() or (count<0).any():raise ValueError('invalid source energies')
    mu=m.mean(0);std=s.mean(0)
    omega=torch.sqrt(m.var(0,unbiased=False)+s.var(0,unbiased=False)+(.05*std).square()+1e-6)
    u=energy.sum(0)/count.sum(0)[:,None]/(std.square()+1e-6)
    imp=std.square()*jac.mean(0)
    uh=u/(u.mean(-1,keepdim=True)+1e-8);vh=imp/(imp.mean(-1,keepdim=True)+1e-8)
    pi=(uh+.1)/(uh+vh+.2);p=torch.log((uh+.1)/(vh+.1)).clamp(-3.,3.)
    return {k:v.float() for k,v in dict(mu_src=mu,std_src=std,omega_src=omega,pi_prior=pi,u_prob=torch.softmax(p,-1)).items()},dict(u=u,importance=imp)


def scores(m,s,priors):
    m,s=m.float(),s.float()
    z2=((m-priors['mu_src']).square()+(s-priors['std_src']).square())/priors['omega_src'].square()
    return (z2*priors['u_prob']).sum(-1)


def loto_priors(frame_tasks,clean_m,clean_s,bg_energy_sum,bg_visible_count,jacobian_channel_energy):
    tasks=frame_tasks.long()
    if len(tasks)!=120 or set(tasks.tolist())!=set(range(10)) or any(int((tasks==t).sum())!=12 for t in range(10)):raise ValueError('exactly twelve init0 source frames per task required')
    allarrays=(clean_m,clean_s,bg_energy_sum,bg_visible_count,jacobian_channel_energy)
    oof=torch.empty((120,2),dtype=torch.float32,device=clean_m.device);folds=[]
    for held in range(10):
        mask=tasks!=held;p,raw=fit_source(*(x[mask] for x in allarrays))
        oof[~mask]=scores(clean_m[~mask],clean_s[~mask],p)
        folds.append(dict(held_task=held,fit_tasks=sorted(set(tasks[mask].tolist())),fit_frames=int(mask.sum()),priors=p,raw=raw))
    tau=torch.quantile(oof,.99,dim=0,interpolation='linear')
    globalp,raw=fit_source(*allarrays)
    globalp.update(tau_src=tau,kappa_src=tau.clamp_min(.001))
    return globalp,dict(oof_clean_scores=oof,folds=folds,global_raw=raw,quantile_method='linear')
