"""Direct covariance-eigenbasis localization; no off-manifold interpretation."""
import numpy as np
from probe_source_contraction import OUT,lock,load_stats,getfits
from audit_smolvla_causal_source import read,write,sha


def main():
 lock();cal=read(OUT/'calibration.json');stats=load_stats();rows=[]
 for t in range(10):
  fits,_=getfits(t,cal);tasks=[j for j in range(10) if j!=t]
  for v,f in enumerate(fits):
   # root SPD has same ascending eigenvectors as Sigma.
   root_eig,u=np.linalg.eigh(f['root']);cv=root_eig**2
   for comp in ('xyz','rotation'):
    g=sum(stats[j][f'post_v{v}_{comp}_coh'] for j in tasks)/sum(int(stats[j]['frames']) for j in tasks)
    energy=np.sum(u*(g@u),axis=0);tol=np.finfo(float).eps*960*max(float(np.trace(g)),1e-300)
    assert energy.min()>=-tol;energy=np.maximum(energy,0);total=float(energy.sum());assert total>0
    fractions=energy/total;cdf=np.cumsum(cv)/cv.sum();k=int(np.searchsorted(cdf,.1,side='right'))
    rows.append(dict(held_task=t,view=v,component=comp,
     low_half_dimensions_raw_gradient_fraction=float(fractions[:480].sum()),
     lowest_covariance_at_most10percent_mass_dimensions=k,
     lowest_covariance_at_most10percent_mass_raw_gradient_fraction=float(fractions[:k].sum()),
     covariance_cumulative_ascending=cdf.tolist(),raw_gradient_cumulative_in_covariance_basis=np.cumsum(fractions).tolist()))
 summary=[]
 for v in range(2):
  for comp in ('xyz','rotation'):
   r=[r for r in rows if r['view']==v and r['component']==comp]
   summary.append(dict(view=v,component=comp,low_half_dimensions_median=float(np.median([x['low_half_dimensions_raw_gradient_fraction'] for x in r])),
    lowest_covariance_10percent_mass_gradient_median=float(np.median([x['lowest_covariance_at_most10percent_mass_raw_gradient_fraction'] for x in r]))))
 write(OUT/'direct_covariance_overlap.json',dict(manifest_sha256=sha(OUT/'manifest.json'),rows=rows,summary=summary,
  scope='direct source coherent-G localization in covariance eigenbasis;low variance is not off-manifold or certified nuisance'))
 print(summary,flush=True)

if __name__=='__main__':main()
