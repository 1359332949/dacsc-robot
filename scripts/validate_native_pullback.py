"""Independent LOTO trace identities and lossless-data reconstruction audit."""
import gzip,json
from pathlib import Path
import numpy as np
from audit_smolvla_causal_source import read,write,sha
from preflight_native_pullback import OUT
from dacsc.pullback_moments import merge_moments,covariance_from_moments

def main():
 layout=read(OUT/'spectra_angles_layout.json')
 assert sha(OUT/'spectra_angles_f64.bin.gz')==layout['binary_sha256']
 with gzip.open(OUT/'spectra_angles_f64.bin.gz','rb') as f:payload=f.read()
 blob=np.frombuffer(payload,dtype=np.uint8).reshape(8,-1).T.copy().tobytes()
 assert len(blob)==layout['uncompressed_bytes']
 def resolve(value):
  if isinstance(value,dict) and set(value)=={'__array__'}:
   item=layout['arrays'][value['__array__']]
   return np.frombuffer(blob,dtype='<f8',count=item['count'],offset=item['offset_bytes']).reshape(item['shape']).tolist()
  if isinstance(value,dict):return {k:resolve(v) for k,v in value.items()}
  if isinstance(value,list):return [resolve(v) for v in value]
  return value
 restored=resolve(layout['records'])
 with gzip.open(OUT/'full_spectra_and_angles.json.gz','rt') as f:original=json.load(f)
 assert restored==original
 max_error=0.;checked=0;inequalities=0
 for cut in ('L0','L3','post'):
  for view in range(2):
   prefix=f'{cut}_v{view}';moments=[];grams=[];frames=[]
   for task in range(10):
    with np.load(OUT/'stats'/f'task{task}.npz',allow_pickle=False) as z:
     moments.append({k:(int(z[prefix+'_n']) if k=='n' else z[prefix+'_'+k].copy()) for k in ('n','sx','sxx','srx','sr2')})
     frames.append(int(z['frames']));grams.append({(c,a):z[f'{prefix}_{c}_{a}'].copy() for c in ('xyz','rotation') for a in ('diag','coh')})
     for component in ('xyz','rotation'):
      diag=float(np.trace(grams[-1][component,'diag']));coh=float(np.trace(grams[-1][component,'coh']))
      assert coh<=diag+abs(diag)*1e-12;inequalities+=1
   groups=[g for g in restored if g['cut']==cut and g['view']==view]
   for held in range(10):
    train=[t for t in range(10) if t!=held];sigma,meta=covariance_from_moments(merge_moments([moments[t] for t in train]))
    nf=sum(frames[t] for t in train)
    for group in groups:
     record=next(f for f in group['folds'] if f['held_task']==held)
     assert record['training_tasks']==train and record['training_frames']==nf
     g=sum(grams[t][group['component'],group['aggregation']] for t in train)/nf
     expected=float(np.sum(sigma*g.T));observed=float(np.sum(record['spectrum_signed']))
     error=abs(observed-expected)/max(abs(expected),np.finfo(np.float64).tiny)
     max_error=max(max_error,error);assert error<1e-10;checked+=1
 assert checked==240 and inequalities==120
 result=dict(status='PASS',LOTO_trace_identity_checks=checked,max_relative_trace_error=max_error,
  diagonal_coherent_trace_inequalities=inequalities,lossless_full_JSON_restored_exactly=True,arrays=len(layout['arrays']),
  float64_values=len(blob)//8,binary_sha256=layout['binary_sha256'],layout_sha256=sha(OUT/'spectra_angles_layout.json'),
  scope='independent statistic assembly/trace/LOTO/binary audit;no second Jacobian execution or semantic labels')
 write(OUT/'external_audit.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
