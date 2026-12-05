"""Source-only diagnostic CDF. Does not change priors, thresholds, or outcomes."""
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from preflight_dacsc_v3_c0 import ROOT

OUT=ROOT/'runs/dacsc_route1_3d_v2'
obj=torch.load(OUT/'source_priors.pt',map_location='cpu',weights_only=False);p=obj['priors']
m,s=obj['clean_m'].float(),obj['clean_s'].float()
full=((((m-p['mu_src'])**2+(s-p['std_src'])**2)/p['omega_src'].square())*p['u_prob']).sum(-1).numpy()
oof=obj['diagnostic']['oof_clean_scores'].numpy();rows=json.loads((OUT/'activation_rows.json').read_text())['rows']
summary=json.loads((OUT/'prior_summary.json').read_text());fig,axes=plt.subplots(1,2,figsize=(11.5,4.4),sharey=True)
for v,ax in enumerate(axes):
    bg=np.array([r['score'][v] for r in rows if r['visible_effect'][v]],np.float64)
    for values,label,color in ((full[:,v],'Full-source Clean (fit reference)','#277da8'),(oof[:,v],'LOTO Clean (fold references)','#777777'),(bg,'Visible source perturbations','#e57b25')):
        a=np.sort(values);ax.step(np.maximum(a,1e-8),np.arange(1,len(a)+1)/len(a),where='post',label=label,color=color,lw=1.8)
    ax.axvline(summary['tau'][v],color='black',ls='--',lw=1,label='Frozen per-view tau')
    ax.axhline(.2,color='#ad2535',ls=':',lw=1,label='80% activation requires CDF <= 0.20')
    ax.set_xscale('log');ax.set_xlabel('Moment shift score S (log scale)');ax.set_ylim(0,1.02);ax.grid(alpha=.2)
    ax.set_title(('Main' if v==0 else 'Wrist')+f": activation {100*summary['activation_rate'][v]:.2f}%\ntau = {summary['tau'][v]:.4f}")
axes[0].set_ylabel('Fraction of samples with score <= S');axes[1].legend(loc='lower right',fontsize=7.5)
fig.suptitle('Source gate preflight: fixed thresholds, no optimizer updates',fontsize=12)
fig.text(.5,.01,'LOTO and full-source scores use different fitted references. Visibility is a pixel-bound criterion, not an action-error label.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.04,1,.93));fig.savefig(OUT/'source_gate_cdf.png',dpi=160);print(OUT/'source_gate_cdf.png')
