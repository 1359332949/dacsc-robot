"""Pre-model mathematical gate for the literal AMEB proposal.

Toy constructions are theorem counterexamples, not VLA evaluation data.
No model, source trajectory, Dev or held-out observation is loaded.
"""
import argparse,hashlib,json,platform
from pathlib import Path
import numpy as np

def ledoit_wolf(x):
 """Dense small-matrix Ledoit-Wolf formula; no optional sklearn dependency.

 Isotropic target trace(S)/d * I; beta estimates mean squared covariance
 noise. Input rows are independent only for this mathematical construction,
 not a claim that patches in robot trajectories are independent samples.
 """
 x=x-x.mean(0);n,d=x.shape;s=x.T@x/n;mu=np.trace(s)/d
 delta=float(np.sum((s-mu*np.eye(d))**2)/d)
 beta=float((np.mean(np.sum(x*x,axis=1)**2)-np.sum(s*s))/(d*n))
 rho=float(np.clip(beta/delta,0,1)) if delta>0 else 0.
 return (1-rho)*s+rho*mu*np.eye(d),rho

def symmetric_power(x,power):
 values,vectors=np.linalg.eigh((x+x.T)/2)
 if values.min()<=0:raise ValueError('strict SPD required')
 return (vectors*values**power)@vectors.T

def metric_spectrum(cov,metric):
 root=symmetric_power(cov,.5)
 return np.linalg.eigvalsh(root@metric@root)[::-1]

def audit():
 rng=np.random.default_rng(20261204);checks={}
 def add(name,holds,details):checks[name]=dict(claim_holds=bool(holds),details=details)
 # Correct conditional formula, with known parameters: independent validation.
 a=.5;v=.2;z=rng.normal(size=400000);y=a*z+rng.normal(scale=np.sqrt(v),size=len(z))
 analytic=a/(a*a+v);empirical=float(np.cov(z,y,bias=True)[0,1]/np.var(y))
 add('known_gaussian_posterior',abs(analytic-empirical)<.01,dict(a=a,noise_variance=v,analytic_gain=analytic,empirical_regression_gain=empirical))
 # Literal proposal, pi=1, clean and no excess residual. epsilon0 is irrelevant.
 vmin=.0625;gain=1/(1+vmin)
 add('literal_clean_exact_identity',gain==1,dict(pi=1,a=1,b=0,excess=0,noise_variance=vmin,gain=gain,relative_feature_drift=1-gain))
 # Same full Gaussian observation distribution; distinct conditional posteriors.
 total=.5;pairs=[(np.sqrt(total-vmin),vmin),(.5,.25)]
 add('variance_uniquely_identifies_attenuation_noise',False,dict(observed_variance=total,
  admissible=[dict(a=float(a),v=float(v),observed_variance=float(a*a+v),posterior_gain=float(a/(a*a+v))) for a,v in pairs]))
 ahat=np.sqrt(total)
 add('literal_noise_floor_preserves_moment_equation',abs(ahat*ahat+vmin-total)<1e-12,
     dict(measured_variance=total,estimated_a_squared=float(ahat*ahat),estimated_noise=vmin,predicted_variance=float(ahat*ahat+vmin)))
 # Exact tensor congruence is a valid result; refitted isotropic shrinkage is not.
 x=rng.normal(size=(64,8))*np.geomspace(.2,4,8)
 x-=x.mean(0);c=x.T@x/len(x);s,shrinkage=ledoit_wolf(x)
 b=rng.normal(size=(8,8));g=b.T@b
 q,_=np.linalg.qr(rng.normal(size=(8,8)));transform=q@np.diag(np.geomspace(.25,4,8))
 inv=np.linalg.inv(transform);gp=inv.T@g@inv
 exact=metric_spectrum(c,g);changed=metric_spectrum(transform@c@transform.T,gp)
 exact_error=float(np.max(np.abs(changed-exact))/np.max(np.abs(exact)))
 add('exact_covariant_metric_spectrum_invariance',exact_error<1e-10,dict(relative_max_error=exact_error))
 sp,_=ledoit_wolf(x@transform.T)
 first=metric_spectrum(s,g);second=metric_spectrum(sp,gp)
 shrink_error=float(np.linalg.norm(second-first)/np.linalg.norm(first))
 add('refitted_LedoitWolf_general_affine_spectrum_invariance',shrink_error<1e-10,
     dict(relative_spectrum_error=shrink_error,original_shrinkage=shrinkage))
 cq,_=ledoit_wolf(x@q.T);gq=q@g@q.T
 orth_error=float(np.linalg.norm(metric_spectrum(cq,gq)-first)/np.linalg.norm(first))
 add('LedoitWolf_orthogonal_spectrum_invariance',orth_error<1e-10,dict(relative_spectrum_error=orth_error))
 white=symmetric_power(s,-.5);white_cov=white@c@white.T
 err=float(np.linalg.norm(white_cov-np.eye(8),ord=2))
 add('LedoitWolf_whitens_empirical_covariance_exactly',err<1e-10,
     dict(empirical_whitened_covariance_eigenvalues=np.linalg.eigvalsh(white_cov).tolist(),spectral_error_from_identity=err,
          fitted_covariance_whitened_error=float(np.linalg.norm(white@s@white.T-np.eye(8),ord=2))))
 lam=np.array([10.,1.,0.,0.,0.,0.,0.,0.]);median=float(np.median(lam))
 with np.errstate(divide='ignore',invalid='ignore'):pi=lam/(lam+median)
 add('median_normalization_finite_for_low_rank_metric',np.isfinite(pi).all(),
     dict(eigenvalues=lam.tolist(),median=median,nonfinite_pi_count=int((~np.isfinite(pi)).sum())))
 # Seven outputs impose no rank7 bound on the channel-aggregated Gram.
 jac=np.zeros((8,7,8))
 for token in range(8):jac[token,0,token]=1
 channel_gram=np.einsum('tad,tae->de',jac,jac)
 flat_jac=jac.transpose(1,0,2).reshape(7,-1)
 add('seven_outputs_force_low_rank_channel_metric',np.linalg.matrix_rank(channel_gram)<=7,
     dict(outputs=7,tokens=8,channels=8,channel_metric_rank=int(np.linalg.matrix_rank(channel_gram)),full_spatial_pullback_rank=int(np.linalg.matrix_rank(flat_jac))))
 # Different spatial patterns with identical local channel magnitudes.
 add('local_zero_gradient_is_global_action_nullspace',False,
     dict(function='f(x)=x^2',source_point=0,source_derivative=0,finite_intervention=1,action_change=1))
 a=.1;eps0=.01;g=a/(a*a+eps0)
 add('gain_at_most_two_without_epsilon0_constraint',g<=2,
     dict(pi=0,epsilon0=eps0,epsilon_min=vmin,a=a,gain=g,required_condition='all effective noise variances >=1/16'))
 attenuation=[.01,.99];gains=[a/(a*a+vmin) for a in attenuation]
 add('every_attenuation_below_one_amplifies_action_directions',all(g>1 for g in gains),dict(a=attenuation,noise_variance=vmin,gain=gains))
 # Passive image dimming need not reduce nonlinear hidden-feature variance.
 pixels=np.linspace(.9,1,101);phi=lambda p:1/(1+np.exp(-20*(p-.5)))
 ratio=float(np.std(phi(.6*pixels))/np.std(phi(pixels)))
 add('passive_optics_implies_hidden_feature_attenuation',ratio<=1,
     dict(encoder='sigmoid(20*(pixel-.5))',image_gain=.6,hidden_std_ratio=ratio))
 expected_true={'known_gaussian_posterior','exact_covariant_metric_spectrum_invariance','LedoitWolf_orthogonal_spectrum_invariance'}
 assert {k for k,v in checks.items() if v['claim_holds']}==expected_true,'audit construction or numeric tolerance changed'
 return dict(schema='ameb_spec_gate_v1',gate='BLOCKED',implementation_validation='PASS',checks=checks,
   claim_count=len(checks),supported_claims=len(expected_true),counterexample_count=len(checks)-len(expected_true),
   scope='fixed CPU mathematical constructions only;not VLA experiments;no source/Dev/Blind access;no model or hyperparameter change',
   versions=dict(python=platform.python_version(),numpy=np.__version__),covariance_implementation='dense NumPy Ledoit-Wolf formula in this script',seed=20261204)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();result=audit()
 result['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 print(json.dumps(result,indent=2,allow_nan=False))
