"""Recover legacy suite selectors from immutable Git source;never execute them."""
import ast,hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'docs/data/soh_object_heldout_v1/legacy_runner_registry.json';SOURCE='scripts/closed_loop_tta_pilot.py'
def git(*a):return subprocess.check_output(['git',*a],cwd=ROOT)
def selector(src):
 tree=ast.parse(src);main=next(n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name=='main')
 found=[]
 for n in ast.walk(main):
  if not isinstance(n,ast.Assign) or not any(isinstance(t,ast.Name) and t.id=='task' for t in n.targets):continue
  val=n.value
  if not isinstance(val,ast.Call) or not isinstance(val.func,ast.Name) or val.func.id!='next' or not val.args or not isinstance(val.args[0],ast.GeneratorExp):continue
  ge=val.args[0]
  for gen in ge.generators:
   for pred in gen.ifs:
    if not isinstance(pred,ast.Compare) or len(pred.ops)!=1 or not isinstance(pred.ops[0],ast.Eq) or not isinstance(pred.left,ast.Subscript) or not isinstance(pred.left.slice,ast.Constant) or pred.left.slice.value!='suite':continue
    rhs=pred.comparators[0]
    if isinstance(rhs,ast.Constant) and isinstance(rhs.value,str):found.append(dict(kind='constant_suite',suite=rhs.value,line=n.lineno,code=ast.get_source_segment(src,n)))
    elif isinstance(rhs,ast.Attribute) and isinstance(rhs.value,ast.Name) and rhs.value.id=='args' and rhs.attr=='suite':found.append(dict(kind='argument_suite',argument='suite',line=n.lineno,code=ast.get_source_segment(src,n)))
 assert len(found)==1,found
 return found[0]
needed=set()
for p in (ROOT/'docs/data').glob('*.json'):
 try:x=json.loads(p.read_text())
 except (UnicodeDecodeError,json.JSONDecodeError):continue
 if isinstance(x,dict) and isinstance(x.get('script_sha256'),str):needed.add(x['script_sha256'])
registry={}
for commit in git('log','--all','--format=%H','--',SOURCE).decode().split():
 try:raw=git('show',commit+':'+SOURCE)
 except subprocess.CalledProcessError:continue
 digest=hashlib.sha256(raw).hexdigest()
 if digest not in needed or digest in registry:continue
 src=raw.decode();registry[digest]=dict(source_commit=commit,source_path=SOURCE,source_code_sha256=digest,git_blob=git('rev-parse',commit+':'+SOURCE).decode().strip(),selector=selector(src),source_code=src)
assert '7ff5f3bf9fe96620d03471e8cba97eb51c8fc192df27c5be429188e90ac53669' in registry
assert registry['7ff5f3bf9fe96620d03471e8cba97eb51c8fc192df27c5be429188e90ac53669']['selector']['suite']=='libero_object'
assert not OUT.exists();OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(dict(entries=registry,unmatched_recorded_script_hashes=sorted(needed-set(registry)),builder_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),note='Exact recorded script hashes joined to immutable source and AST suite selectors;source is data,not executed.'),indent=2)+'\n')
print(json.dumps(dict(matched=len(registry),selectors={h[:8]:r['selector'] for h,r in registry.items()}),indent=2))
