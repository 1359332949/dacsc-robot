"""Independent sufficient-statistic and actual CUDA bridge-score audit. No VLA outputs."""
import json
from pathlib import Path
import numpy as np
import torch
from preflight_dacsc_v3_c0 import ROOT,sha,write
from dacsc.dacsc_channel_bridge import DACSCChannelBridge

OUT=ROOT/'runs/dacsc_route1_3d_v2'


def numpy_reference(m,s,energy,count,jac):
    m,s,energy,count,jac=[np.asarray(x,np.float64) for x in (m,s,energy,count,jac)]
    mu=m.mean(0);std=s.mean(0);omega=np.sqrt(m.var(0)+s.var(0)+(.05*std)**2+1e-6)
    u=energy.sum(0)/count.sum(0)[:,None]/(std**2+1e-6);v=std**2*jac.mean(0)
    uh=u/(u.mean(-1,keepdims=True)+1e-8);vh=v/(v.mean(-1,keepdims=True)+1e-8)
    pi=(uh+.1)/(uh+vh+.2);p=np.clip(np.log((uh+.1)/(vh+.1)),-3,3);prob=np.exp(p-p.max(-1,keepdims=True));prob/=prob.sum(-1,keepdims=True)
    return dict(mu_src=mu,std_src=std,omega_src=omega,pi_prior=pi,u_prob=prob)


def main():
    summary=json.loads((OUT/'prior_summary.json').read_text());assert sha(OUT/'source_priors.pt')==summary['source_prior_sha256']
    obj=torch.load(OUT/'source_priors.pt',map_location='cpu',weights_only=False);p=obj['priors']
    keys=('clean_m','clean_s','bg_energy_sum','bg_visible_count','jacobian_channel_energy');arrays=[obj[k].numpy() for k in keys]
    reference=numpy_reference(*arrays)
    for name,value in reference.items():np.testing.assert_allclose(p[name].numpy(),value,rtol=5e-6,atol=2e-7,err_msg=name)
    oof=np.empty((120,2),np.float32);task=np.arange(120)//12
    for held in range(10):
        mask=task!=held;ref=numpy_reference(*(x[mask] for x in arrays))
        mu,std,omega,prob=[torch.tensor(ref[k],dtype=torch.float32) for k in ('mu_src','std_src','omega_src','u_prob')]
        m=obj['clean_m'][~torch.from_numpy(mask)].float();s=obj['clean_s'][~torch.from_numpy(mask)].float()
        oof[~mask]=((((m-mu)**2+(s-std)**2)/omega.square())*prob).sum(-1).numpy()
    np.testing.assert_allclose(oof,obj['diagnostic']['oof_clean_scores'].numpy(),rtol=1e-5,atol=1e-6)
    tau=np.quantile(oof,.99,axis=0,method='linear');np.testing.assert_allclose(tau,p['tau_src'].numpy(),rtol=1e-5,atol=1e-6)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0);bridge=DACSCChannelBridge(p).cuda().eval().requires_grad_(False)
    rows=json.loads((OUT/'feature_inputs.json').read_text())['rows'];bg=[r for r in rows if r['family']!='clean'];clean=[r for r in rows if r['family']=='clean']
    assert len(bg)==2160 and len(clean)==120 and all(r['role']=='train' and r['init']==0 for r in rows)
    total=np.zeros(2,np.int64);on=np.zeros(2,np.int64);clean_closed=np.zeros(2,np.int64);grouped={};score_rows=[]
    for r in rows:
        path=OUT/'features'/r['feature_path'];assert sha(path)==r['feature_sha256']
        raw=torch.load(path,map_location='cpu',weights_only=False)
        with torch.no_grad():scores=[float(bridge.score(raw['features'][v].cuda(),v)[0]) for v in range(2)]
        if r['family']=='clean':clean_closed+=np.asarray(scores)<=p['tau_src'].numpy();continue
        active=np.asarray(scores)>p['tau_src'].numpy();visible=np.asarray(r['visible_effect'],bool);total+=visible;on+=(active&visible)
        score_rows.append(dict(task=r['task'],frame=r['frame'],family=r['family'],scope=r['scope'],score=scores,visible=visible.tolist(),active=active.tolist()))
        for label in ('all','family:'+r['family'],'scope:'+r['scope'],'task:'+str(r['task'])):
            group=grouped.setdefault(label,dict(total=np.zeros(2,np.int64),on=np.zeros(2,np.int64),scores=[[],[]]))
            group['total']+=visible;group['on']+=active&visible
            for v in range(2):
                if visible[v]:group['scores'][v].append(scores[v])
    cpu_counts=np.asarray(summary['activated']);assert np.array_equal(total,summary['visible'])
    assert np.array_equal(on,cpu_counts),'CPU/CUDA activation mismatch; retain and report, do not tune'
    groups={}
    for name,g in grouped.items():
        groups[name]=dict(visible=g['total'].tolist(),activated=g['on'].tolist(),rate=[float(g['on'][v]/g['total'][v]) if g['total'][v] else None for v in range(2)],
            score_quantiles=[np.quantile(g['scores'][v],[0,.1,.5,.9,1]).tolist() if g['scores'][v] else None for v in range(2)])
    expected='PASS_SOURCE_ACTIVATION_PREFLIGHT' if (on/total>=.8).all() else 'STOP_SOURCE_ACTIVATION_LT80'
    assert expected==summary['status'];assert np.array_equal(clean_closed,[120,120])
    write(OUT/'prior_independent_audit.json',dict(status='AUDIT_PASS_'+expected,numpy_priors_and_loto_recomputed=True,
        cpu_cuda_bridge_score_counts_identical=True,visible=total.tolist(),activated=on.tolist(),activation_rate=(on/total).tolist(),
        source_clean_closed=clean_closed.tolist(),source_prior_sha256=sha(OUT/'source_priors.pt'),summary_sha256=sha(OUT/'prior_summary.json'),
        audit_script_sha256=sha(__file__),no_vla_or_validation_outputs=True,formal_training_updates=0))
    write(OUT/'source_gate_diagnostics.json',dict(tau=p['tau_src'].tolist(),groups=groups,scope='training-source activation diagnostics; not validation performance or proof that every gated-off sample harms actions'))
    print((OUT/'prior_independent_audit.json').read_text(),flush=True)

if __name__=='__main__':main()
