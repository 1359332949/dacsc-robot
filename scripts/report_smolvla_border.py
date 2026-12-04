"""Independent numeric audit and plots of the sealed first-frame probe.

Recomputes scores from saved cosine maps and action errors from raw actions.
Does not claim a second model execution or semantic segmentation ground truth.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')

def report(root):
 import torch
 from types import SimpleNamespace
 from lerobot.common.policies.smolvla.smolvlm_with_expert import SmolVLMWithExpertModel
 from dacsc.smolvla_border_router import biased_attention
 e=SimpleNamespace(num_attention_heads=4,num_key_value_heads=2)
 with torch.random.fork_rng(devices=[]):
  torch.manual_seed(991)
  q=torch.randn(2,4,4,8).bfloat16();k=torch.randn(2,7,2,8).bfloat16();v=torch.randn_like(k)
  mask=torch.ones(2,4,7,dtype=torch.bool);mask[:,:,5:]=False
  native=SmolVLMWithExpertModel.eager_attention_forward(e,mask,2,8,q,k,v)
  zero=biased_attention(e,mask,2,8,q,k,v,torch.zeros(2,7))
  assert torch.equal(native,zero),'native GQA arithmetic mismatch'
 m=read(root/'manifest.json');receipt=read(root/'run_receipt.json');mh=sha(root/'manifest.json')
 repo=root.parents[1]
 for p,h in m['code_sha256'].items():assert sha(repo/p)==h,p
 assert receipt['cases']==50 and receipt['manifest_sha256']==mh and receipt['environment_steps']==0
 assert receipt['unchanged_parameters'] and receipt['unchanged_versions']
 rows=[];max_formula=0.;max_error=0.;filehash={}
 for c in m['cases']:
  p=root/'cases'/(c['id']+'.json');r=read(p);filehash[c['id']]=sha(p)
  assert r['case']==c and r['manifest_sha256']==mh
  assert r['environment_steps']==0 and r['zero_bit_exact'] and r['historical_frozen_exact'] and r['parameter_versions_unchanged']
  assert r['actions']['zero']==r['actions']['Frozen']
  original=root.parent/'phase3_smolvla_unified_diag_v1/cases'/(c['id']+'.json')
  assert sha(original)==m['native_frozen_records'][c['id']]
  old=read(original)
  assert r['actions']['Frozen']==old['frozen_action'] and r['clean_action']==old['clean_frozen_action']
  history=root.parent/('phase3_smolvla_sev3' if c['group']=='Sensor' else 'phase3_smolvla_shift')/'pairs'/(c['id']+'_frozen.json')
  historical=read(history)
  assert r['snapshot']==historical['observed_start']
  assert r['rng']['Frozen'][0]==historical['rng_before_replans'][0]
  assert len(set(tuple(v) for v in r['rng'].values()))==1
  assert r['renderer']['vendor']=='NVIDIA Corporation' and '3090' in r['renderer']['renderer']
  for arm,a in r['actions'].items():
   a=np.asarray(a,dtype=np.float32);clean=np.asarray(r['clean_action'],dtype=np.float32)
   for key,sl in [('xyz',slice(0,3)),('rotation',slice(3,6)),('action7',slice(0,7))]:
    max_error=max(max_error,abs(float(np.linalg.norm(a[sl]-clean[sl]))-r['errors'][arm][key]))
   if arm!='Frozen':
    d=r['diagnostics'][arm];n=d['counts']
    assert (n['encoder'],n['prefill'],n['flow'])==(2,1,10)
    assert len(d['spans'])==2 and all(b-a==64 for a,b in d['spans'])
    if arm!='zero':assert n['attention_prefill']>0 and n['attention_flow']>0
  mp=root/'maps'/(c['id']+'.npz');assert sha(mp)==r['map_sha256']
  with np.load(mp) as z:
   s=z['similarity'];w=z['weights'];coarse=z['coarse']
   assert s.shape==w.shape==(2,1,1024) and coarse.shape==(2,1,64)
   assert np.isfinite(s).all() and np.isfinite(w).all() and np.min(w)>=0 and np.max(w)<=1
   # Torch median uses lower middle element, not NumPy's midpoint median.
   med=np.sort(s,axis=-1)[...,511:512]
   expected=np.clip((s-med)/np.maximum(1-med,1e-6),0,1)
   max_formula=max(max_formula,float(np.max(np.abs(expected-w))))
   expected_coarse=w.reshape(2,1,8,4,8,4).mean(axis=(3,5)).reshape(2,1,64)
   assert np.max(np.abs(expected_coarse-coarse))<1e-6
  rows.append(r)
 assert max_formula<2e-6 and max_error<1e-7
 groups={}
 selections={g:[r for r in rows if r['case']['group']==g] for g in ('Clean','Lighting','Background','Sensor')}
 selections.update({'Sensor/'+s:[r for r in rows if r['case']['group']=='Sensor' and r['case']['subgroup']==s] for s in sorted({r['case']['subgroup'] for r in rows if r['case']['group']=='Sensor'})})
 selections.update({'Background/'+s:[r for r in rows if r['case']['group']=='Background' and r['case']['subgroup']==s] for s in ('table_texture','scene_texture')})
 selections['Total50']=rows
 for g,rs in selections.items():
  arms={}
  for arm in ('Frozen','spatial','uniform','permuted'):
   arms[arm]={}
   for metric,sl in [('xyz',slice(0,3)),('rotation',slice(3,6))]:
    error=sum(r['errors'][arm][metric] for r in rs)
    base=sum(r['errors']['Frozen'][metric] for r in rs)
    drift=np.mean([np.linalg.norm((np.asarray(r['actions'][arm])-np.asarray(r['actions']['Frozen']))[sl]) for r in rs])
    arms[arm][metric]=dict(mean_error=error/len(rs),pooled_reduction_pct=100*(1-error/base) if base>1e-12 else None,mean_drift_from_Frozen=float(drift))
   arms[arm]['cases_xyz_better_vs_Frozen']=sum(r['errors'][arm]['xyz']<r['errors']['Frozen']['xyz'] for r in rs)
  groups[g]=dict(n=len(rs),arms=arms)
 latency=read(root/'latency.json');medians={}
 for arm in ('Frozen','spatial','uniform','permuted'):
  a=[r for r in latency['rows'] if r['arm']==arm];assert len(a)==5
  medians[arm]=dict(median_ms=float(np.median([r['ms'] for r in a])),peak_mib=max(r['peak_mib'] for r in a))
 for d in medians.values():d['ratio_to_Frozen']=d['median_ms']/medians['Frozen']['median_ms']
 b=groups['Background']['arms'];cl=groups['Clean']['arms']
 spatial_pass=all(b['spatial']['xyz']['mean_error']<b[a]['xyz']['mean_error'] for a in ('uniform','permuted')) and all(cl['spatial']['xyz']['mean_drift_from_Frozen']<=cl[a]['xyz']['mean_drift_from_Frozen'] for a in ('uniform','permuted'))
 audit=dict(status='PASS',manifest_sha256=mh,raw_case_sha256=filehash,all50_verified=True,formula_max_error=max_formula,action_error_recompute_max_error=max_error,native_grouped_query_zero_bias_bit_exact=True,
  scope='independent NumPy action/error/map/geometry/RNG/count/provenance verification;not a second inference or foreground ground truth')
 write(root/'independent_audit.json',audit)
 summary=dict(schema=m['schema'],groups=groups,latency=medians,latency_case=latency['case'],audit_status='PASS',audit_sha256=sha(root/'independent_audit.json'),
  spatial_precondition_pass=bool(spatial_pass),scope='same50 Dev first frames only;not closed-loop success;no training;no blind access;no parameter selection',
  interruption=dict(completed_before_stop=13,case='t02_light_asset_i1',reason='strict initial raw snapshot mismatch before any arm',
   preserved_log_sha256=sha(root/'attempts/strict_initial_guard/run.log'),investigation_sha256=sha(root/'snapshot_investigation.json'),
   recovery='independent resnapshot exactly matched;unchanged code/manifest/guards resumed only unfinished cases;no pixel replacement',
   limitation='original failing pixels not saved;its actual difference cannot be reconstructed or declared1LSB'))
 write(root/'summary.json',summary)
 print(json.dumps(summary,indent=2))
 return m,summary

def plots(root,m):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(4,4,figsize=(14,14),layout='constrained')
 for ci,name in enumerate(m['protocol']['selected_visuals']):
  z=np.load(root/'maps'/(name+'.npz'));images=np.load(root/'maps'/(name+'_images.npz'))
  for v,key in enumerate(('agentview_image','robot0_eye_in_hand_image')):
   row=ci*2+v;im=images[key][::-1,::-1]
   sim=z['similarity'][v,0].reshape(32,32);w=z['weights'][v,0].reshape(32,32);coarse=z['coarse'][v,0].reshape(8,8)
   axes[row,0].imshow(im);axes[row,0].set_title(name+'\n'+('main' if v==0 else 'wrist'))
   axes[row,1].imshow(sim,cmap='viridis',vmin=-1,vmax=1);axes[row,1].set_title('L12 cosine [-1,1]')
   axes[row,2].imshow(im);axes[row,2].imshow(w,cmap='magma',vmin=0,vmax=1,alpha=.55,extent=(0,im.shape[1],im.shape[0],0));axes[row,2].set_title('Fine suppression [0,1]')
   axes[row,3].imshow(coarse,cmap='magma',vmin=0,vmax=1);axes[row,3].set_title('64-token suppression [0,1]')
   for ax in axes[row]:ax.set_xticks([]);ax.set_yticks([])
 fig.suptitle('Border similarity is a heuristic; no foreground ground truth. Brighter = more suppression.',fontsize=14)
 fig.savefig(root/'border_examples.png',dpi=150);plt.close(fig)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/hy-tmp/patch-diag/runs/smolvla_border_probe_v1'));a=p.parse_args()
 m,s=report(a.root);plots(a.root,m)
