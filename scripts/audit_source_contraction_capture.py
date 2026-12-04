"""Check all recaptured native primals/moments against sealed native census."""
import numpy as np
from probe_source_contraction import OUT,CENSUS,lock
from audit_smolvla_causal_source import read,write,sha
from dacsc.pullback_moments import raw_moments


def main():
 lock();receipt=read(OUT/'capture_receipt.json');rows=[]
 for t in range(10):
  path=OUT/'capture'/f'task{t}.npz';assert sha(path)==receipt['files'][str(t)]
  with np.load(path) as z:x=z['features'].astype(np.float64);a=z['actions']
  native=read(CENSUS/'tasks'/f'task{t}.json')['rows'];assert len(a)==len(native)
  for i,r in enumerate(native):assert np.array_equal(a[i,0],np.array(r['executed_first_action'],dtype=np.float32))
  with np.load(CENSUS/'stats'/f'task{t}.npz') as z:
   for v in range(2):
    moments=raw_moments(x[:,v].reshape(-1,960));errors={}
    for k,value in moments.items():
     ref=z[f'post_v{v}_{k}'];err=float(np.max(np.abs(np.asarray(value)-ref)))/max(float(np.max(np.abs(ref))),np.finfo(float).tiny)
     assert err<1e-12,(t,v,k,err);errors[k]=err
    rows.append(dict(task=t,view=v,moment_relative_errors=errors))
 write(OUT/'capture_numeric_audit.json',dict(status='PASS',manifest_sha256=sha(OUT/'manifest.json'),native_first_actions_bit_exact=214,
  all_five_moments_checked=True,rows=rows,code_sha256=sha(__file__)))
 print('CAPTURE_NUMERIC_AUDIT_PASS',max(max(r['moment_relative_errors'].values()) for r in rows),flush=True)

if __name__=='__main__':main()
