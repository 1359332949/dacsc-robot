"""Independent action/association audit; no target data, no fitted router."""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from collections import Counter

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def association(x,y):
 x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
 rx,ry=rankdata(x),rankdata(y)
 rho=float(np.corrcoef(rx,ry)[0,1]) if rx.std()>0 and ry.std()>0 else None
 a=set(np.argsort(-x,kind='stable')[:8]);b=set(np.argsort(-y,kind='stable')[:8])
 return dict(spearman=rho,top8_overlap=len(a&b)/8,score_argmax=int(np.argmax(x)),dependence_argmax=int(np.argmax(y)),
  top1_mass=float(x.max()/x.sum()) if x.sum()>0 else None)

def interval(taskvalues):
 a=np.array(taskvalues,dtype=float);a=a[np.isfinite(a)]
 if not len(a):return dict(n_tasks=0,mean=None,task_bootstrap95=None)
 rng=np.random.default_rng(20261204);bs=a[rng.integers(0,len(a),(10000,len(a)))].mean(1)
 return dict(n_tasks=len(a),mean=float(a.mean()),task_bootstrap95=np.quantile(bs,[.025,.975]).tolist())

def token_audit(root,rows):
 from transformers import AutoProcessor
 name='HuggingFaceTB/SmolVLM2-500M-Instruct'
 tok=AutoProcessor.from_pretrained(name,local_files_only=True).tokenizer
 tokenizer_hash=hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest()
 assert tokenizer_hash=='703e8af35b41d5cc63243761d2ec4b6742fc01c6efe06b7d6c8054d9cb5cd547'
 output=[]
 for row in rows:
  texts=dict(true=row['instruction'],**{k:v['instruction'] for k,v in row['language_variants'].items()})
  tokens={k:tok([v+'\n' if not v.endswith('\n') else v],padding=False)['input_ids'][0] for k,v in texts.items()}
  output.append(dict(task=row['task'],counts={k:len(v) for k,v in tokens.items()},
   erased_same_length=len(tokens['true'])==len(tokens['erased']),replaced_same_length=len(tokens['true'])==len(tokens['replaced'])))
 result=dict(processor_name=name,tokenizer_sha256=tokenizer_hash,rows=output,
  same_length_counts={v:sum(r[v+'_same_length'] for r in output) for v in ('erased','replaced')},
  scope='tokenization-only posthoc confound check;no new model forward or data')
 write(root/'language_token_audit.json',result)

def causal(root):
 m=read(root/'manifest.json');r=read(root/'run_receipt.json');mh=sha(root/'manifest.json')
 assert r['manifest_sha256']==mh and r['tasks']==10 and r['interventions']==1280
 assert r['unchanged_parameters_buffers'] and r['unchanged_versions']
 rows=[];allmetrics=[];hashes={};maxerror=0.;layerrows=[];language=[];compact=[]
 for item in m['selected']:
  p=root/'tasks'/f'task{item["task"]}.json';row=read(p);hashes[p.name]=sha(p)
  assert row['manifest_sha256']==mh and row['source_frame_sha256']==item['frame_sha256']
  assert row['preflight']['native_cached_recorded_bit_exact'] and row['preflight']['encoder_cached']==0
  assert row['Flow_RNG_unchanged'] and row['parameter_versions_unchanged']
  assert len(row['interventions'])==128
  assert {(a['view'],a['token']) for a in row['interventions']}=={(v,i) for v in range(2) for i in range(64)}
  native=np.array(row['native_action'],dtype=np.float32)
  dep=np.zeros((2,64,3))
  for a in row['interventions']:
   action=np.array(a['action'],dtype=np.float32)
   for z,(name,sl) in enumerate((('xyz',slice(0,3)),('rotation',slice(3,6)),('action7',slice(0,7)))):
    value=float(np.linalg.norm(action[sl]-native[sl]));maxerror=max(maxerror,abs(value-a['delta'][name]));dep[a['view'],a['token'],z]=value
  flow=np.asarray(row['signals']['action_steps_layers']).reshape(10,32,128)
  lang=np.asarray(row['signals']['language_layers'])
  assert np.allclose(flow.mean((0,1)),row['signals']['action_mean'],atol=1e-8)
  assert np.allclose(lang.mean(0),row['signals']['language_mean'],atol=1e-8)
  for v in range(2):
   a=flow.mean((0,1))[v*64:(v+1)*64];l=lang.mean(0)[v*64:(v+1)*64]
   product=(a/max(a.sum(),1e-20))*(l/max(l.sum(),1e-20))
   for signal,score in [('action',a),('language',l),('intersection',product)]:
    for z,name in enumerate(('xyz','rotation','action7')):
     allmetrics.append(dict(task=row['task'],view=v,signal=signal,metric=name,**association(score,dep[v,:,z])))
   for layer in range(32):
    for signal,score in [('action',flow.mean(0)[layer,v*64:(v+1)*64]),('language',lang[layer,v*64:(v+1)*64])]:
     layerrows.append(dict(task=row['task'],view=v,layer=layer+1,signal=signal,**association(score,dep[v,:,0])))
  for name,d in row['language_variants'].items():
   action=np.asarray(d['action'],dtype=np.float32)
   values={}
   for metric,sl in [('xyz',slice(0,3)),('rotation',slice(3,6)),('action7',slice(0,7))]:
    value=float(np.linalg.norm(action[sl]-native[sl]));assert abs(value-d['delta'][metric])<1e-7;values[metric]=value
   values.update(task=row['task'],variant=name,action_bit_exact=bool(np.array_equal(action,native)),
     mean_abs_language_attention_change=float(np.abs(np.asarray(d['attention']['language_mean'])-lang.mean(0)).mean()))
   language.append(values)
  co=dict(row);co['signals']={k:row['signals'][k] for k in ('counts','language_mean','action_mean')}
  for name in co['language_variants']:
   d=dict(co['language_variants'][name]);d['attention']={k:d['attention'][k] for k in ('counts','language_mean','action_mean')};co['language_variants'][name]=d
  compact.append(co);rows.append(row)
 assert maxerror<1e-7
 summary={}
 for signal in ('action','language','intersection'):
  summary[signal]={}
  for metric in ('xyz','rotation','action7'):
   subset=[r for r in allmetrics if r['signal']==signal and r['metric']==metric]
   summary[signal][metric]={}
   for key in ('spearman','top8_overlap'):
    vals=[]
    for t in range(10):
     a=[r[key] for r in subset if r['task']==t and r[key] is not None]
     if a:vals.append(float(np.mean(a)))
    summary[signal][metric][key]=interval(vals)
   summary[signal][metric]['undefined_spearman_views']=sum(r['spearman'] is None for r in subset)
 layer_summary={signal:[dict(layer=i,**interval([np.mean([r['spearman'] for r in layerrows if r['signal']==signal and r['layer']==i and r['task']==t and r['spearman'] is not None]) for t in range(10)])) for i in range(1,33)] for signal in ('action','language')}
 language_summary={name:{metric:interval([r[metric] for r in language if r['variant']==name]) for metric in ('xyz','rotation','action7')} for name in ('erased','replaced')}
 for name,d in language_summary.items():d['unchanged_first_action_count']=sum(r['action_bit_exact'] for r in language if r['variant']==name)
 concentration={}
 for signal in ('action','language','intersection'):
  a=[r for r in allmetrics if r['signal']==signal and r['metric']=='xyz']
  concentration[signal]=dict(argmax_token_histogram=dict(Counter(str(r['score_argmax']) for r in a)),
   mean_top1_within_view_mass=float(np.mean([r['top1_mass'] for r in a if r['top1_mass'] is not None])),
   boundary_argmax_count=sum((r['score_argmax']//8 in (0,7)) or (r['score_argmax']%8 in (0,7)) for r in a),views=20)
 concentration['deletion_xyz']=dict(argmax_token_histogram=dict(Counter(str(r['dependence_argmax']) for r in allmetrics if r['signal']=='action' and r['metric']=='xyz')))
 audit=dict(status='PASS',manifest_sha256=mh,task_sha256=hashes,action_recompute_max_error=maxerror,all1280_verified=True,
  source_only=True,interpretation='numeric/provenance/action/aggregation audit,not a second model execution or semantic correctness verification')
 write(root/'independent_audit.json',audit)
 result=dict(schema=m['schema'],scope='source10 init0 cached first frames;internal key-deletion dependence,not task correctness',
  association=summary,layer_analysis_exploratory=layer_summary,language=language_summary,concentration=concentration,top8_chance_overlap=.125,
  view_results=allmetrics,language_rows=language,audit_status='PASS',audit_sha256=sha(root/'independent_audit.json'))
 write(root/'summary.json',result)
 with gzip.open(root/'compact_tasks.json.gz','wt') as f:json.dump(compact,f,separators=(',',':'))
 return rows,result

def oracle(root):
 m=read(root/'manifest.json');receipt=read(root/'run_receipt.json');mh=sha(root/'manifest.json')
 assert receipt['manifest_sha256']==mh and receipt['tasks']==10 and receipt['pairs']==20
 assert receipt['unchanged_parameters_buffers'] and receipt['unchanged_versions']
 rows=[];maxerror=0.;hashes={}
 for t in range(10):
  p=root/'tasks'/f'task{t}.json';r=read(p);hashes[p.name]=sha(p);assert r['manifest_sha256']==mh
  assert r['no_post_reset_environment_step']
  clean=np.asarray(r['clean_action'],dtype=np.float32)
  for style,s in r['results'].items():
   assert s['physical_camera_light_exact'] and s['full_clean_positive_bit_exact']
   assert set(s['arms'])==set(m['protocol']['arms'])
   for arm,d in s['arms'].items():
    a=np.asarray(d['action'],dtype=np.float32)
    for metric,sl in [('xyz',slice(0,3)),('rotation',slice(3,6)),('action7',slice(0,7))]:
     maxerror=max(maxerror,abs(float(np.linalg.norm(a[sl]-clean[sl]))-d['error'][metric]))
    if arm in ('post_full','L0_full','L3_full'):assert d['first10']==r['clean_first10']
  assert sha(root/'raw'/f'task{t}.npz')==r['raw_sha256'];rows.append(r)
 assert maxerror<1e-7
 groups={}
 for style in ('table','scene','both'):
  data=[(r,sty,s) for r in rows for sty,s in r['results'].items() if style=='both' or sty==style]
  groups[style]={}
  for arm in m['protocol']['arms']:
   entry={}
   for metric in ('xyz','rotation','action7'):
    total=sum(s['arms'][arm]['error'][metric] for r,sty,s in data)
    base=sum(s['arms']['Shift']['error'][metric] for r,sty,s in data)
    err_task=np.array([sum(s['arms'][arm]['error'][metric] for r,sty,s in data if r['task']==t) for t in range(10)])
    base_task=np.array([sum(s['arms']['Shift']['error'][metric] for r,sty,s in data if r['task']==t) for t in range(10)])
    ids=np.random.default_rng(20261204).integers(0,10,(10000,10));den=base_task[ids].sum(1);valid=den>1e-12
    boot=100*(1-err_task[ids].sum(1)[valid]/den[valid])
    entry[metric]=dict(mean_error=total/len(data),pooled_recovery_pct=100*(1-total/base) if base>1e-12 else None,
     task_bootstrap95_pct=np.quantile(boot,[.025,.975]).tolist() if len(boot) else None)
   groups[style][arm]=entry
  selective={}
  for layer in ('post','L0','L3'):
   a=layer+'_bg_swap';b=layer+'_random_swap'
   delta=np.array([sum(s['arms'][b]['error']['xyz']-s['arms'][a]['error']['xyz'] for r,sty,s in data if r['task']==t) for t in range(10)])
   base_task=np.array([sum(s['arms']['Shift']['error']['xyz'] for r,sty,s in data if r['task']==t) for t in range(10)])
   ids=np.random.default_rng(20261204).integers(0,10,(10000,10));den=base_task[ids].sum(1);valid=den>1e-12
   boot=100*delta[ids].sum(1)[valid]/den[valid]
   selective[layer]=dict(pooled_xyz_recovery_advantage_pp=float(100*delta.sum()/base_task.sum()) if base_task.sum()>1e-12 else None,
    task_bootstrap95_pp=np.quantile(boot,[.025,.975]).tolist() if len(boot) else None)
  groups[style]['selective_advantage_vs_random']=selective
 audit=dict(status='PASS',manifest_sha256=mh,task_sha256=hashes,raw_pairs=20,whole_clean_positives_exact=60,action_error_recompute_max_error=maxerror)
 write(root/'independent_audit.json',audit)
 result=dict(schema=m['schema'],groups=groups,audit_status='PASS',audit_sha256=sha(root/'independent_audit.json'),
  caveat='privileged known source styles and broad arena-vs-geometry mask;not deployable,not universal spatial impossibility,not task success')
 write(root/'summary.json',result)
 with gzip.open(root/'compact_tasks.json.gz','wt') as f:json.dump(rows,f,separators=(',',':'))
 return rows,result

def plots_causal(root,rows):
 import torch
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 source=Path('/hy-tmp/patch-diag/runs/soh_statefix_v1/source_cache')
 for view in range(2):
  fig,axes=plt.subplots(10,4,figsize=(9,20),layout='constrained')
  for t,row in enumerate(rows):
   batch=torch.load(source/f'task{t}.pt',map_location='cpu',weights_only=False)['batches'][0]
   key=('observation.images.image','observation.images.image2')[view]
   axes[t,0].imshow(batch[key][0].permute(1,2,0).numpy());axes[t,0].set_ylabel(f'task{t}')
   dep=np.array([r['delta']['xyz'] for r in sorted(row['interventions'],key=lambda x:(x['view'],x['token']))]).reshape(2,64)[view]
   maps=[dep,np.array(row['signals']['action_mean']).reshape(2,64)[view],np.array(row['signals']['language_mean']).reshape(2,64)[view]]
   for col,arr in enumerate(maps,1):axes[t,col].imshow(arr.reshape(8,8),cmap='magma')
   for ax in axes[t]:ax.set_xticks([]);ax.set_yticks([])
  for ax,name in zip(axes[0],('Source Clean','Deletion XYZ effect','Action attention','Language attention')):ax.set_title(name)
  fig.suptitle(('Main' if view==0 else 'Wrist')+' | color scale per map; dependence is not semantic truth')
  fig.savefig(root/f'dependence_view{view}.png',dpi=130);plt.close(fig)

def plots_oracle(root,rows):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(10,4,figsize=(10,22),layout='constrained')
 for t,row in enumerate(rows):
  z=np.load(root/'raw'/f'task{t}.npz')
  for v,key in enumerate(('agentview_image','robot0_eye_in_hand_image')):
   axes[t,v*2].imshow(z['scene_'+key][::-1,::-1]);axes[t,v*2].set_ylabel(f'task{t}')
   axes[t,v*2+1].imshow(z[key][::-1,::-1]);axes[t,v*2+1].imshow(z[f'fg_view{v}'],alpha=.4,cmap='Reds',vmin=0,vmax=1)
  for ax in axes[t]:ax.set_xticks([]);ax.set_yticks([])
 for ax,title in zip(axes[0],('Main known scene style','Main all non-arena geometry','Wrist known scene style','Wrist all non-arena geometry')):ax.set_title(title,fontsize=9)
 fig.suptitle('Source same-state oracle; red includes robot, objects and fixtures, not just task target')
 fig.savefig(root/'oracle_geometry.png',dpi=120);plt.close(fig)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('causal','oracle'));a=p.parse_args()
 root=Path('/hy-tmp/patch-diag/runs')/('smolvla_causal_source_v1' if a.stage=='causal' else 'smolvla_source_oracle_v1')
 rows,result=(causal if a.stage=='causal' else oracle)(root)
 if a.stage=='causal':token_audit(root,rows)
 (plots_causal if a.stage=='causal' else plots_oracle)(root,rows)
 print(json.dumps({k:v for k,v in result.items() if k not in ('view_results','language_rows','layer_analysis_exploratory')},indent=2))
