"""Join recorded runner SHA -> immutable source selector -> matrix -> Object task.

Supplement the first stage0 scan without rewriting it. Legacy source is parsed,
never executed. A recorded script hash is stronger than a filename/default guess.
"""
import ast,hashlib,json
from pathlib import Path
ROOT=Path('/hy-tmp/patch-diag');OUT=ROOT/'runs/soh_object_heldout_v1';REG=ROOT/'docs/data/soh_object_heldout_v1/legacy_runner_registry.json'
MATRIX=Path('/hy-tmp/validation/multidomain_matrix.json');MATRIX_SHA='d51806a933d82ac5d78e7e9ab310cbe7a888fa6ef49ceace0438df95052db205'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):assert not p.exists();p.write_text(json.dumps(v,indent=2)+'\n')
def constant_selector(source):
 tree=ast.parse(source);main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main');found=[]
 for n in ast.walk(main):
  if not isinstance(n,ast.Assign) or not any(isinstance(t,ast.Name) and t.id=='task' for t in n.targets):continue
  val=n.value
  if not isinstance(val,ast.Call) or not isinstance(val.func,ast.Name) or val.func.id!='next' or not val.args or not isinstance(val.args[0],ast.GeneratorExp):continue
  for g in val.args[0].generators:
   for p in g.ifs:
    if isinstance(p,ast.Compare) and len(p.ops)==1 and isinstance(p.ops[0],ast.Eq) and isinstance(p.left,ast.Subscript) and isinstance(p.left.slice,ast.Constant) and p.left.slice.value=='suite' and len(p.comparators)==1 and isinstance(p.comparators[0],ast.Constant):found.append((p.comparators[0].value,n.lineno))
 return found
reg=read(REG);base=read(OUT/'overlap_audit.json');inv=read(OUT/'history_inventory.json');evidence=read(OUT/'history_init_evidence.json')['records'];fp=read(OUT/'initial_state_fingerprints.json');assert sha(MATRIX)==MATRIX_SHA
matrix=read(MATRIX);obj=next(r for r in matrix['base_tasks'] if r['suite']=='libero_object');native=next(r for r in fp['assets'] if r['task_id']==0)
assert obj['base_task']==native['base_task'] and obj['state_split']['source_sha256']==native['init_file_sha256']==sha(native['init_file'])
assert Path(obj['state_split']['source_file']).name==Path(native['init_file']).name
fixed={}
for h,entry in reg['entries'].items():
 assert hashlib.sha256(entry['source_code'].encode()).hexdigest()==h==entry['source_code_sha256']
 if entry['selector']['kind']=='constant_suite' and entry['selector']['suite']=='libero_object':
  selected=constant_selector(entry['source_code']);assert selected==[('libero_object',entry['selector']['line'])];fixed[h]=entry
bindings=[];witnesses=[];fitrows=[]
for item in inv['files']:
 p=ROOT/item['file'];assert sha(p)==item['sha256'];data=read(p)
 if not isinstance(data,dict):continue
 h=data.get('script_sha256')
 if h not in fixed or data.get('matrix_sha256')!=MATRIX_SHA:continue
 binding=dict(file=item['file'],file_sha256=item['sha256'],recorded_script_sha256=h,source_commit=fixed[h]['source_commit'],selector_line=fixed[h]['selector']['line'],matrix_sha256=MATRIX_SHA,suite='libero_object',task_id=0,base_task=obj['base_task'],init_file_sha256=native['init_file_sha256'])
 bindings.append(binding)
 for i,r in enumerate(data.get('records',[])):
  if isinstance(r,dict) and type(r.get('init_index')) is int and r.get('steps',0)>0 and isinstance(r.get('action_sha256'),str):
   if 10<=r['init_index']<=19:witnesses.append(dict(binding,json_pointer=f'/records/{i}/init_index',init_index=r['init_index'],usage='executed_record'))
 for i in data.get('fit_ids',[]):
  if type(i) is int and 10<=i<=19:fitrows.append(dict(file=item['file'],init_index=i,usage='legacy_runner_source_fit_field',caveat='Source capture hash retained in original result;capture contents not recovered here. Not needed for the executed-state rejection witness.'))
resolvedfiles={r['file'] for r in bindings};oldunknown=[r for r in evidence if r['scope']=='unknown' and 10<=r['init_index']<=19];remain=[r for r in oldunknown if r['file'] not in resolvedfiles]
assert witnesses and set(r['init_index'] for r in witnesses)>={11,12,15,16,19}
result=dict(status='FAIL',admitted_for_preflight=False,reason='Confirmed Object task0 historical episode overlap recovered via exact runner and matrix hashes',base_stage0_audit_sha256=sha(OUT/'overlap_audit.json'),registry_sha256=sha(REG),matrix_sha256=MATRIX_SHA,bindings=bindings,executed_overlap_indices=sorted({r['init_index'] for r in witnesses}),executed_overlap_witnesses=witnesses,source_fit_fields=fitrows,previous_unresolved_target_records=len(oldunknown),resolved_target_records=len(oldunknown)-len(remain),remaining_unresolved_target_records=len(remain),remaining_unresolved_files=sorted({r['file'] for r in remain}),new_closed_loop_episodes=0,new_policy_forwards=0,new_rendered_observations=0,code_sha256=sha(__file__))
write(OUT/'legacy_resolution.json',result)
write(OUT/'stage0_summary.json',dict(experiment_status='BLOCKED_BEFORE_PREFLIGHT',admission_status='FAIL',audit_status='FAIL',audit_sha256=sha(OUT/'legacy_resolution.json'),base_audit_sha256=sha(OUT/'overlap_audit.json'),planned_pairs=150,planned_episodes=300,completed_pairs=0,completed_episodes=0,confirmed_task_id=0,executed_overlap_indices=result['executed_overlap_indices'],note='Object initial states are not unvisited project holdout;no automatic switch or relabeling'))
print(json.dumps({k:result[k] for k in ('status','executed_overlap_indices','previous_unresolved_target_records','resolved_target_records','remaining_unresolved_target_records','new_closed_loop_episodes')},indent=2))
