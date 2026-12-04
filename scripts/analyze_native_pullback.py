"""Ten task-LOTO descriptive covariance/pullback spectra; no filter selection."""
import argparse,gzip,itertools,json,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from audit_smolvla_causal_source import read,write,sha
from preflight_native_pullback import OUT
from dacsc.pullback_moments import merge_moments,covariance_from_moments,original_subspace,principal_cosines

CUTS=('L0','L3','post');COMPONENTS=('xyz','rotation');KINDS=('diag','coh')

def distribution(values):
 a=np.asarray(values,dtype=float)
 return dict(n=len(a),min=float(a.min()),median=float(np.median(a)),max=float(a.max()),mean=float(a.mean())) if len(a) else dict(n=0)

def group(cut,view,manifest):
 prefix=f'{cut}_v{view}';moments=[];grams=[];frames=[]
 for task in range(10):
  with np.load(OUT/'stats'/f'task{task}.npz',allow_pickle=False) as z:
   moments.append({key:(int(z[prefix+'_n']) if key=='n' else z[prefix+'_'+key].copy()) for key in ('n','sx','sxx','srx','sr2')})
   grams.append({(component,kind):z[f'{prefix}_{component}_{kind}'].copy() for component in COMPONENTS for kind in KINDS})
   frames.append(int(z['frames']))
 d=len(moments[0]['sx']);n_tokens=moments[0]['n']//frames[0]
 assert all(m['n']==f*n_tokens for m,f in zip(moments,frames))
 by_metric={(component,kind):dict(folds=[],spaces={'.10':{},'.15':{}}) for component in COMPONENTS for kind in KINDS}
 covariances=[];covariance_details=[]
 for held in range(10):
  training=[t for t in range(10) if t!=held];total_frames=sum(frames[t] for t in training)
  sigma,cm=covariance_from_moments(merge_moments([moments[t] for t in training]))
  cv,cu=np.linalg.eigh(sigma);assert np.isfinite(cv).all() and cv.min()>0,(cut,view,held,'non-SPD covariance')
  root=(cu*np.sqrt(cv))@cu.T
  cm.update(held_task=held,training_tasks=training,training_frames=total_frames,
   eigen_min=float(cv.min()),eigen_max=float(cv.max()),condition=float(cv.max()/cv.min()),
   energy_top10=float(cv[::-1][:int(np.ceil(.1*d))].sum()/cv.sum()),energy_top15=float(cv[::-1][:int(np.ceil(.15*d))].sum()/cv.sum()))
  covariances.append(cm);covariance_details.append(dict(**cm,spectrum=cv[::-1].tolist()))
  for component,kind in by_metric:
   g=sum(grams[t][component,kind] for t in training)/total_frames;g=(g+g.T)/2
   raw_signed=np.linalg.eigvalsh(g)[::-1];raw_values=np.maximum(raw_signed,0);raw_total=float(raw_values.sum())
   matrix=root@g@root;matrix=(matrix+matrix.T)/2
   eig,u=np.linalg.eigh(matrix);eig=eig[::-1];u=u[:,::-1]
   # Congruence multiplication can amplify Gram roundoff by ||Sigma||.
   # Use its norm upper bound, rather than only the final largest eigenvalue.
   tolerance=np.finfo(np.float64).eps*d*max(float(np.max(np.abs(eig))),float(cv.max()*np.linalg.norm(g,'fro')),np.finfo(np.float64).tiny)
   assert eig.min()>=-tolerance,(cut,view,held,component,kind,'negative eigenvalue beyond roundoff',float(eig.min()),tolerance)
   values=np.maximum(eig,0);trace=float(values.sum());positive=values>tolerance;rank=int(positive.sum())
   rank_bound=min(d,3*total_frames) if kind=='coh' else d
   assert rank<=rank_bound,(cut,view,component,kind,rank,rank_bound)
   held_g=grams[held][component,kind]/frames[held];held_trace=float(np.trace(held_g))
   fractions=values/trace if trace>0 else np.zeros_like(values)
   entropy=-np.sum(fractions[fractions>0]*np.log(fractions[fractions>0]))
   record=dict(held_task=held,training_tasks=training,training_frames=total_frames,dimension=d,n_tokens=n_tokens,
    trace=trace,global_common_shift_trace=trace*n_tokens*n_tokens if kind=='coh' else None,
    numerical_rank=rank,structural_rank_bound=rank_bound,tolerance=tolerance,minimum_signed_eigenvalue=float(eig.min()),
    negative_roundoff_eigenvalues=int((eig<0).sum()),effective_rank=float(np.exp(entropy)) if trace else 0,
    participation_rank=float(1/np.sum(fractions*fractions)) if trace else 0,
    spectrum_signed=eig.tolist(),raw_gram_spectrum_signed=raw_signed.tolist(),summary_ranks={})
   for label,fraction in [('.10',.10),('.15',.15)]:
    k=int(np.ceil(d*fraction));info=dict(k=k,energy_fraction=float(fractions[:k].sum()) if trace else None,
     raw_gram_energy_fraction=float(raw_values[:k].sum()/raw_total) if raw_total>0 else None,
     rank_uniform_lower_bound=min(1.,k/rank_bound),eigengap_relative_to_peak=float((values[k-1]-values[k])/values[0]) if values[0]>0 and k<d else None)
    if trace and k<=rank:
     q=original_subspace(root,u,k);by_metric[component,kind]['spaces'][label][held]=q
     capture=float(np.sum(q*(held_g@q))/held_trace) if held_trace>0 else None
     training_capture=float(np.sum(q*(g@q))/np.trace(g)) if np.trace(g)>0 else None
     assert capture is None or -1e-10<=capture<=1+1e-10
     info.update(held_raw_gradient_energy_fraction=capture,training_raw_gradient_energy_fraction=training_capture,
       held_minus_training_raw_fraction=capture-training_capture if capture is not None and training_capture is not None else None,
       random_subspace_expectation=k/d,subspace_defined=True)
    else:info.update(subspace_defined=False,reason='zero trace or requested rank exceeds numerical rank')
    record['summary_ranks'][label]=info
   by_metric[component,kind]['folds'].append(record)
 summaries=[];details=[]
 for (component,kind),data in by_metric.items():
  item=dict(cut=cut,view=view,component=component,aggregation=kind,dimension=d,n_tokens=n_tokens,
   trace=distribution([f['trace'] for f in data['folds']]),numerical_rank=distribution([f['numerical_rank'] for f in data['folds']]),
   effective_rank=distribution([f['effective_rank'] for f in data['folds']]),ranks={})
  comparisons={}
  for label in ('.10','.15'):
   pairs=[]
   for a,b in itertools.combinations(sorted(data['spaces'][label]),2):
    cos=principal_cosines(data['spaces'][label][a],data['spaces'][label][b])
    pairs.append(dict(fold_a=a,fold_b=b,principal_cosines=cos.tolist(),mean=float(cos.mean()),minimum=float(cos.min())))
   info=[f['summary_ranks'][label] for f in data['folds']]
   item['ranks'][label]=dict(k=info[0]['k'],energy_fraction=distribution([v['energy_fraction'] for v in info if v['energy_fraction'] is not None]),
    raw_gram_energy_fraction=distribution([v['raw_gram_energy_fraction'] for v in info if v['raw_gram_energy_fraction'] is not None]),
    pairwise_mean_principal_cosine=distribution([p['mean'] for p in pairs]),pairwise_worst_principal_cosine=distribution([p['minimum'] for p in pairs]),
    held_gradient_energy_fraction=distribution([v['held_raw_gradient_energy_fraction'] for v in info if v.get('held_raw_gradient_energy_fraction') is not None]),
    training_gradient_energy_fraction=distribution([v['training_raw_gradient_energy_fraction'] for v in info if v.get('training_raw_gradient_energy_fraction') is not None]),
    held_minus_training_raw_fraction=distribution([v['held_minus_training_raw_fraction'] for v in info if v.get('held_minus_training_raw_fraction') is not None]),
    random_subspace_expectation=info[0]['k']/d,defined_fold_count=sum(v['subspace_defined'] for v in info))
   comparisons[label]=pairs
  summaries.append(item);details.append(dict(cut=cut,view=view,component=component,aggregation=kind,folds=data['folds'],subspace_pairs=comparisons))
 return dict(cut=cut,view=view,covariances=covariances,covariance_details=covariance_details,summaries=summaries,details=details)

def audit(manifest):
 mh=sha(OUT/'manifest.json');rows=[];sources={t['task']:t for t in manifest['source']};filehash={}
 root=OUT.parents[1]
 for p,h in manifest['code_sha256'].items():assert sha(root/p)==h,p
 for p,h in manifest['native_code_sha256'].items():assert sha(p)==h,p
 for worker in range(4):
  r=read(OUT/f'worker{worker}.json');assert r['status']=='PASS' and r['manifest_sha256']==mh and r['parameters_buffers_versions_unchanged']
  assert r['parameter_sha256']==manifest['parameter_sha256'] and r['buffers_sha256']==manifest['buffers_sha256']
 for task in range(10):
  path=OUT/'tasks'/f'task{task}.json';r=read(path);filehash[path.name]=sha(path)
  assert r['task']==task and r['manifest_sha256']==mh and r['frames']==sources[task]['n']
  assert sha(OUT/'stats'/f'task{task}.npz')==r['stats_sha256']
  assert sha(OUT/'progress'/f'task{task}.jsonl')==r['progress_sha256']
  assert len(r['rows'])==r['frames']
  for index,frame in enumerate(r['rows']):
   assert frame['source_hash']==sources[task]['frame_sha256'][index] and frame['task']==task and frame['frame']==index
   assert frame['native_output_bit_exact'] and frame['normalized_full32_bit_exact'] and frame['all_six_cut_features_bit_exact']
   assert frame['native_max_abs_diff']==frame['full32_max_abs_diff']==0
   assert frame['calls']==dict(encoder=2,prefill=1,flow=10) and frame['rng_unchanged']
   assert np.isfinite(frame['gradient_norms']).all();rows.append(frame)
 assert len(rows)==214
 result=dict(status='PASS',manifest_sha256=mh,frames=214,reverse_mode_coordinate_calls=1284,gradient_cuts=6,task_sha256=filehash,
  per_frame_native_primal_and_all_six_cuts_bit_exact=True,all_worker_parameters_buffers_versions_unchanged=True,
  sampler_calls_per_invocation=dict(encoder=2,prefill=1,flow=10),scope='independent saved-provenance/numeric audit,not a second backward execution')
 write(OUT/'independent_audit.json',result)
 return rows

def plots(details,groups):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(3,2,figsize=(11,12),layout='constrained')
 colors={('diag',0):'#2456a6',('diag',1):'#15a0a0',('coh',0):'#ba4b26',('coh',1):'#cb9b28'}
 for row,cut in enumerate(CUTS):
  for col,component in enumerate(COMPONENTS):
   ax=axes[row,col]
   for item in details:
    if item['cut']!=cut or item['component']!=component:continue
    curves=[]
    for fold in item['folds']:
     e=np.maximum(fold['spectrum_signed'],0);curves.append(np.cumsum(e)/e.sum() if e.sum() else np.zeros_like(e))
    curves=np.stack(curves);x=np.arange(1,curves.shape[1]+1)/curves.shape[1]
    c=colors[item['aggregation'],item['view']];label=f'{item["aggregation"]} view{item["view"]}'
    ax.plot(x,np.median(curves,0),color=c,label=label);ax.fill_between(x,curves.min(0),curves.max(0),color=c,alpha=.12)
   ax.plot([0,1],[0,1],color='gray',linestyle=':',label='flat full-rank reference')
   ax.axvline(.1,color='gray',alpha=.3);ax.axvline(.15,color='gray',alpha=.3)
   ax.set_title(cut+' | '+component);ax.set_xlabel('Fraction of feature dimensions');ax.set_ylabel('Cumulative eigenvalue fraction');ax.set_ylim(0,1.01);ax.grid(alpha=.15)
 axes[0,0].legend(fontsize=8)
 fig.suptitle('Native executed-action source spectra | median + fold range; concentration is not nuisance separation')
 fig.savefig(OUT/'spectrum_curves.png',dpi=150);plt.close(fig)
 fig,axes=plt.subplots(3,2,figsize=(11,12),layout='constrained')
 for row,cut in enumerate(CUTS):
  for col,component in enumerate(COMPONENTS):
   ax=axes[row,col]
   for item in details:
    if item['cut']!=cut or item['component']!=component:continue
    curves=[]
    for fold in item['folds']:
     e=np.maximum(fold['raw_gram_spectrum_signed'],0);curves.append(np.cumsum(e)/e.sum() if e.sum() else np.zeros_like(e))
    curves=np.stack(curves);x=np.arange(1,curves.shape[1]+1)/curves.shape[1]
    c=colors[item['aggregation'],item['view']]
    ax.plot(x,np.median(curves,0),color=c,label=f'raw {item["aggregation"]} view{item["view"]}')
   for group_data in groups:
    if group_data['cut']!=cut:continue
    curves=[]
    for fold in group_data['covariance_details']:
     e=np.array(fold['spectrum']);curves.append(np.cumsum(e)/e.sum())
    curves=np.stack(curves);x=np.arange(1,curves.shape[1]+1)/curves.shape[1]
    ax.plot(x,np.median(curves,0),color='black' if group_data['view']==0 else 'gray',linestyle='--',label=f'Sigma view{group_data["view"]}')
   ax.plot([0,1],[0,1],color='gray',linestyle=':');ax.set_title(cut+' | '+component);ax.set_ylim(0,1.01)
   ax.set_xlabel('Fraction of feature dimensions');ax.set_ylabel('Cumulative eigenvalue fraction');ax.grid(alpha=.15)
 axes[0,0].legend(fontsize=7);fig.suptitle('Raw Gram and covariance baselines | medians over ten LOTO fits; no filter fitting')
 fig.savefig(OUT/'raw_gram_and_covariance.png',dpi=150);plt.close(fig)

def export_lossless():
 """Lossless float64 transport, avoiding a large decimal JSON archive."""
 with gzip.open(OUT/'full_spectra_and_angles.json.gz','rt') as f:data=json.load(f)
 arrays={};chunks=[];offset=0
 def pack(value,name):
  nonlocal offset
  a=np.asarray(value,dtype='<f8');raw=a.tobytes(order='C')
  arrays[name]=dict(offset_bytes=offset,shape=list(a.shape),count=int(a.size),dtype='<f8')
  chunks.append(raw);offset+=len(raw);return {'__array__':name}
 for gi,g in enumerate(data):
  for fi,fold in enumerate(g['folds']):
   for key in ('spectrum_signed','raw_gram_spectrum_signed'):fold[key]=pack(fold[key],f'g{gi}_f{fi}_{key}')
  for rank,pairs in g['subspace_pairs'].items():
   for pi,pair in enumerate(pairs):pair['principal_cosines']=pack(pair['principal_cosines'],f'g{gi}_r{rank}_p{pi}')
 blob=b''.join(chunks)
 shuffled=np.frombuffer(blob,dtype=np.uint8).reshape(-1,8).T.copy().tobytes()
 with (OUT/'spectra_angles_f64.bin.gz').open('wb') as destination:
  with gzip.GzipFile(fileobj=destination,mode='wb',mtime=0) as f:f.write(shuffled)
 write(OUT/'spectra_angles_layout.json',dict(schema='lossless_f64_spectra_angles_v1',dtype='<f8',uncompressed_bytes=len(blob),arrays=arrays,records=data,
  encoding='gzip then undo byte shuffle: np.frombuffer(payload,uint8).reshape(8,-1).T.copy().tobytes();offsets refer to decoded bytes',
  original_json_gz_sha256=sha(OUT/'full_spectra_and_angles.json.gz'),binary_sha256=sha(OUT/'spectra_angles_f64.bin.gz')))
 # Check every float64 element after compression and layout reconstruction.
 with gzip.open(OUT/'spectra_angles_f64.bin.gz','rb') as f:payload=f.read()
 restored=np.frombuffer(payload,dtype=np.uint8).reshape(8,-1).T.copy().tobytes()
 assert restored==blob
 for name,info in arrays.items():
  a=np.frombuffer(restored,dtype='<f8',count=info['count'],offset=info['offset_bytes']).reshape(info['shape'])
  assert a.tobytes()==blob[info['offset_bytes']:info['offset_bytes']+info['count']*8]
 print('LOSSLESS_EXPORT_PASS',len(blob),len(arrays),flush=True)

def main(args):
 manifest=read(OUT/'manifest.json');start=time.monotonic();rows=audit(manifest)
 with ThreadPoolExecutor(max_workers=args.workers) as pool:groups=list(pool.map(lambda pair:group(*pair,manifest),itertools.product(CUTS,range(2))))
 summaries=[s for g in groups for s in g['summaries']];details=[s for g in groups for s in g['details']]
 assert len(summaries)==24 and sum(len(d['folds']) for d in details)==240
 result=dict(schema=manifest['schema'],audit_status='PASS',audit_sha256=sha(OUT/'independent_audit.json'),manifest_sha256=sha(OUT/'manifest.json'),
  source_frames=214,folds=10,groups=24,spectra=240,components_separate=True,summaries=summaries,
  covariance_folds=[dict(cut=g['cut'],view=g['view'],folds=g['covariances']) for g in groups],analysis_seconds=time.monotonic()-start,
  backward_dtype='native BF16 autograd;float64 accumulated statistics',
  scope='source-only local first-action sensitivity and covariance;not a repair policy,task correctness or nuisance-identification test')
 write(OUT/'summary.json',result)
 with gzip.open(OUT/'full_spectra_and_angles.json.gz','wt') as f:json.dump(details,f,separators=(',',':'),allow_nan=False)
 with gzip.open(OUT/'frame_checks.json.gz','wt') as f:json.dump(rows,f,separators=(',',':'),allow_nan=False)
 with gzip.open(OUT/'full_covariance_spectra.json.gz','wt') as f:json.dump([dict(cut=g['cut'],view=g['view'],folds=g['covariance_details']) for g in groups],f,separators=(',',':'),allow_nan=False)
 plots(details,groups);export_lossless();print('NATIVE_PULLBACK_ANALYSIS_COMPLETE',result['analysis_seconds'],flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--export-only',action='store_true');args=p.parse_args()
 (export_lossless if args.export_only else lambda:main(args))()
