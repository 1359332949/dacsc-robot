"""Compare the audit's NumPy LW formula to the official pinned1.5.2 function.

Only the public mathematical shrinkage function is extracted. Array validation
is supplied for these fixed finite2D fixtures; no sklearn installation/model.
"""
import argparse,ast,hashlib,json,warnings
from pathlib import Path
from urllib.request import Request,urlopen
import numpy as np
from audit_ameb_spec import ledoit_wolf

URL='https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.5.2/sklearn/covariance/_shrunk_covariance.py'

def validate(source_file=None):
 data=Path(source_file).read_bytes() if source_file else urlopen(Request(URL,headers={'User-Agent':'source-only-math-audit'}),timeout=30).read()
 tree=ast.parse(data.decode());function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='ledoit_wolf_shrinkage')
 function.decorator_list=[]
 namespace=dict(np=np,warnings=warnings,check_array=lambda x:np.asarray(x))
 exec(compile(ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[])),URL,'exec'),namespace)
 rng=np.random.default_rng(241204);base=rng.normal(size=(64,8))*np.geomspace(.2,4,8)
 q,_=np.linalg.qr(rng.normal(size=(8,8)));rows=[]
 for name,x in [('original',base),('orthogonal',base@q.T),('nonorthogonal',base@(q@np.diag(np.geomspace(.25,4,8))).T)]:
  ours,rho=ledoit_wolf(x);reference=namespace['ledoit_wolf_shrinkage'](x)
  centered=x-x.mean(0);emp=centered.T@centered/len(x)
  expected=(1-reference)*emp+reference*np.trace(emp)/8*np.eye(8)
  error=float(np.max(np.abs(ours-expected)));assert error<1e-10 and abs(rho-reference)<1e-12
  rows.append(dict(case=name,our_shrinkage=rho,reference_shrinkage=float(reference),covariance_max_abs_error=error))
 return dict(status='PASS',source_url=URL,source_sha256=hashlib.sha256(data).hexdigest(),reference_release='1.5.2',rows=rows,
  scope='upstream scalar shrinkage function only;no model data;no dependency installed')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--source-file',type=Path);a=p.parse_args();result=validate(a.source_file)
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
