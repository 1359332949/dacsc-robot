"""Float64 raw-moment reconstruction for the descriptive source census."""
import numpy as np

def raw_moments(x):
 x=np.asarray(x,dtype=np.float64);r=np.sum(x*x,axis=1)
 return dict(n=len(x),sx=x.sum(0),sxx=x.T@x,srx=np.sum(r[:,None]*x,axis=0),sr2=np.sum(r*r))

def merge_moments(items):
 return {key:sum(item[key] for item in items) for key in ('n','sx','sxx','srx','sr2')}

def covariance_from_moments(m):
 n=float(m['n']);mu=m['sx']/n;raw=m['sxx']/n
 empirical=raw-mu[:,None]*mu[None,:];empirical=(empirical+empirical.T)/2
 d=len(mu);target=float(np.trace(empirical)/d);mu2=float(mu@mu)
 fourth=float(m['sr2']/n+4*(mu@raw@mu)-4*(mu@(m['srx']/n))+2*mu2*np.trace(raw)-3*mu2*mu2)
 if fourth<0:raise ValueError('negative centered fourth moment;inspect precision')
 delta=float(np.sum((empirical-target*np.eye(d))**2)/d)
 beta=float((fourth-np.sum(empirical*empirical))/(d*n))
 rho=float(np.clip(beta/delta,0,1)) if delta>0 else 0.
 sigma=(1-rho)*empirical+rho*target*np.eye(d)
 return sigma,dict(n_rows=int(n),dimension=d,shrinkage=rho,trace=float(np.trace(sigma)),
    centered_fourth=fourth,empirical_trace=float(np.trace(empirical)))

def original_subspace(root,eigenvectors,rank):
 return np.linalg.qr(root@eigenvectors[:,:rank],mode='reduced')[0]

def principal_cosines(q1,q2):
 return np.linalg.svd(q1.T@q2,compute_uv=False).clip(0,1)
