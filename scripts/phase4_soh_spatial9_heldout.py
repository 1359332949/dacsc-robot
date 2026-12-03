"""Spatial9 admission: distinguish target execution scope from source-fit scope.

Task3 is excluded before outcomes. Recorded runner+matrix hashes can bound a
legacy target,but cannot recover the identity of a separate missing capture.
No policy,environment,rendering,or adaptation is invoked in this stage.
"""
import argparse,ast,collections,datetime,hashlib,json,re
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/hy-tmp/patch-diag');OUT=ROOT/'runs/soh_spatial9_heldout_v1';TASKS=(0,1,2,4,5,6,7,8,9);TARGET=set(range(10,20));PAIR_SCOPE={('libero_spatial',t) for t in TASKS}
ASSETS={
 'soh':('runs/phase4_soh/soh_v2_ckpt.pt','b4fe1ac8c4d206fa13f445c93b351682a488170de8ac117fb9c799d7145a8ceb'),
 'calibration':('runs/phase3_smolvla/spatial_init0_calib.npz','e573729434d6cdba404d887dc3f685d33b6c67fd6901cd487c512a18fa0ef606'),
 'source_gate':('runs/phase3_smolvla_unified_diag_v1/source_gate.json','b046038cbbaee77fe23a4d20d639b5c54f8728b1ff27444aa0a57977737655c1'),
 'subspace':('runs/phase4_soh/subspace_7dof_init0.npz','77cd50012ffe62a75cb990c96f790159c76e8e59e0ca9c49ce14813077392c34')}
INDEX_KEYS={'init_index','init_indices','init_state_index','init_state_indices','initial_state_index','initial_state_indices','target_init_index','source_init_index'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
 assert not p.exists(),p;p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.pending');q.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');q.replace(p)
def normalized(x):return str(x).replace(' ','_').lower().removesuffix('.bddl').removesuffix('.pruned_init')
def norm_suite(x):
 x=str(x).lower().replace('-','_').removeprefix('vanilla_')
 if x in ('spatial','object','goal'):x='libero_'+x
 return x if x in ('libero_spatial','libero_object','libero_goal','libero_10') else None

def stage0(commit):
 assert re.fullmatch(r'[0-9a-f]{40}',commit);assert not (OUT/'overlap_audit.json').exists();OUT.mkdir(parents=True,exist_ok=True)
 assets={k:dict(path=p,sha256=sha(ROOT/p),expected=h) for k,(p,h) in ASSETS.items()};assert all(r['sha256']==r['expected'] for r in assets.values())
 write(OUT/'asset_lock.json',dict(git_commit=commit,assets=assets,code_sha256={'scripts/phase4_soh_spatial9_heldout.py':sha(__file__)}))
 from libero.libero import benchmark,get_libero_path
 rows=[];names=collections.defaultdict(set);assetmap=collections.defaultdict(set)
 for s in ('libero_spatial','libero_object','libero_goal','libero_10'):
  b=benchmark.get_benchmark_dict()[s]()
  for t in range(10):
   q=b.get_task(t);bd=Path(get_libero_path('bddl_files'))/q.problem_folder/q.bddl_file;ip=Path(get_libero_path('init_states'))/q.problem_folder/q.init_states_file
   row=dict(suite=s,task_id=t,base_task=q.name,language=q.language,bddl=str(bd),bddl_sha256=sha(bd),init_file=str(ip),init_file_sha256=sha(ip));rows.append(row);pair=(s,t);names[normalized(q.name)].add(pair)
   for h in (row['bddl_sha256'],row['init_file_sha256']):assetmap[h].add(pair)
 selected=[r for r in rows if (r['suite'],r['task_id']) in PAIR_SCOPE]
 with np.load(ROOT/ASSETS['calibration'][0],allow_pickle=False) as z:assert [r['base_task'] for r in selected]==[str(z['task_names'][t]) for t in TASKS]
 def identity(d):
  found=set()
  if not isinstance(d,dict):return found
  for node in (d,d.get('provenance',{})):
   if not isinstance(node,dict):continue
   for k,v in node.items():
    if not isinstance(v,str):continue
    if k in ('task','base_task','task_name','clean_task_name','source_task','source_base_task','bddl','base_bddl','bddl_file','init_file','clean_init_file'):
     found.update(names.get(normalized(Path(v).name),set()))
    if v in assetmap and any(t in k.lower() for t in ('bddl','init','state_file')):found.update(assetmap[v])
  return found
 # Freeze a fresh historical inventory;all heldout audit outputs/plans are excluded.
 contents={};inventory=[];parse_errors=[];skipped=0
 for base in (ROOT/'runs',ROOT/'docs/data'):
  for p in sorted(base.rglob('*.json')):
   if any(part.startswith(('soh_spatial_heldout','soh_spatial9_heldout','soh_object_heldout')) for part in p.relative_to(ROOT).parts):continue
   if p.name.startswith('._'):skipped+=1;continue
   data=p.read_bytes();row=dict(file=str(p.relative_to(ROOT)),sha256=hashlib.sha256(data).hexdigest(),bytes=len(data));inventory.append(row)
   try:contents[row['file']]=json.loads(data)
   except (UnicodeDecodeError,json.JSONDecodeError) as exc:parse_errors.append(dict(file=row['file'],error=type(exc).__name__))
 write(OUT/'history_inventory.json',dict(files=inventory,parse_errors=parse_errors,appledouble_skipped=skipped))
 bysha=collections.defaultdict(list)
 for r in inventory:bysha[r['sha256']].append(r['file'])
 registry_path=ROOT/'docs/data/soh_object_heldout_v1/legacy_runner_registry.json';registry=read(registry_path)['entries']
 for h,e in registry.items():assert hashlib.sha256(e['source_code'].encode()).hexdigest()==h
 matrix_path=Path('/hy-tmp/validation/multidomain_matrix.json');matrix_sha=sha(matrix_path);matrix=read(matrix_path)
 matrix_pairs={(t['suite'],next(r['task_id'] for r in rows if r['suite']==t['suite'] and r['base_task']==t['base_task'])) for t in matrix['base_tasks']}
 # Immutable files co-introduced with the earliest Object-only runner.
 creation={'docs/data/closed_loop_clean5.json':'ed00229309087be36a841f3029b1e822e29dbb6fdf29e18d309a58a362db960c','docs/data/closed_loop_shift_pilot.json':'915af920cf7d64e33ac4708b305f27edba7f27220012c6d08f4a9667ead18407','docs/data/closed_loop_smoke2.json':'e0a6894c430705fef6eb586dfc991464ef4e53d57ec9242a3fab94606f4a4ba1'}
 def execution_bound(file,d):
  r=registry.get(d.get('script_sha256')) if isinstance(d.get('script_sha256'),str) else None
  if r and d.get('matrix_sha256')==matrix_sha:
   selector=r['selector'];candidates=matrix_pairs if selector['kind']=='argument_suite' else {p for p in matrix_pairs if p[0]==selector['suite']}
   return candidates,'recorded_runner_and_matrix_SHA'
  if file in creation and sha(ROOT/file)==creation[file]:return {('libero_object',0)},'immutable_creation_commit_Object_only_runner;target_bound_only'
  return set(),'unresolved_target_scope'
 records=[];source_capture_status={}
 def source_identity(file,d):
  h=d.get('capture_manifest_sha256');matched=bysha.get(h,[]) if isinstance(h,str) else []
  candidates=set()
  for path in matched:candidates.update(identity(contents[path]))
  if candidates:
   source_capture_status[file]=dict(hash=h,recovered=True,matched_files=matched,task_candidates=sorted(candidates));return candidates,'capture_manifest_SHA_and_task_asset_identity'
  # Explicit source_task/source_suite fields may identify source without a capture.
  explicit={k:v for k,v in d.items() if k in ('source_task','source_base_task')};candidates=identity(explicit)
  if candidates:return candidates,'explicit_source_task_identity'
  source_capture_status[file]=dict(hash=h,recovered=False,matched_files=matched,task_candidates=[])
  return set(),'unresolved_source_capture_task;target_runner_not_source_identity'
 def walk(x,file,path='',parent=set(),why='unresolved',schema=None,root=None,root_bound=set(),bound_reason=''):
  if isinstance(x,dict):
   schema=x.get('schema',schema);own=identity(x);candidates=own or parent;reason='explicit_task_or_asset_identity' if own else why
   proto=x.get('protocol',{});s=norm_suite(x.get('suite',x.get('task_suite',proto.get('suite') if isinstance(proto,dict) else None)))
   if not own and s:candidates={(s,x['task_id'])} if type(x.get('task_id')) is int and 0<=x['task_id']<10 else {(r['suite'],r['task_id']) for r in rows if r['suite']==s};reason='explicit_suite/task'
   if not candidates and root_bound:candidates=root_bound;reason=bound_reason
   for key,value in x.items():
    aliases=INDEX_KEYS|({'fit_ids','source_validation_state_ids'} if schema in ('closed_loop_tta_pilot_v1','closed_loop_tta_pilot_v2') else set())
    if key in aliases:
     for idx in value if isinstance(value,list) else [value]:
      if type(idx) is not int or idx not in TARGET:continue
      c=candidates;explanation=reason;kind='target_execution' if 'action_sha256' in x or 'trace' in x or (type(x.get('steps')) is int and x['steps']>0) else 'historical_declaration'
      if key=='fit_ids':c,explanation=source_identity(file,root);kind='source_fit'
      elif key=='source_validation_state_ids':kind='source_role_declaration'
      overlap=bool(c&PAIR_SCOPE);unknown=not c
      records.append(dict(file=file,json_pointer=path+'/'+key,index=idx,kind=kind,task_candidates=sorted(c),scope_evidence=explanation,confirmed_or_possible_candidate_overlap=overlap,unresolved_scope=unknown,blocker=overlap or unknown))
    if isinstance(value,(dict,list)):
     child=candidates;childwhy=reason
     if normalized(key) in names:child=names[normalized(key)];childwhy='task_dictionary_key'
     walk(value,file,path+'/'+str(key).replace('~','~0').replace('/','~1'),child,childwhy,schema,root,root_bound,bound_reason)
  elif isinstance(x,list):
   for i,v in enumerate(x):walk(v,file,path+'/'+str(i),parent,why,schema,root,root_bound,bound_reason)
 for file,data in contents.items():
  root=data if isinstance(data,dict) else {};bound,reason=execution_bound(file,root);walk(data,file,root=root,root_bound=bound,bound_reason=reason)
 write(OUT/'history_scope_evidence.json',dict(records=records,capture_provenance=source_capture_status,registry_sha256=sha(registry_path),matrix_sha256=matrix_sha,matrix_task_bounds=sorted(matrix_pairs),note='Execution scope and source-fit scope are separate;source role declarations are conservative reservations,not proof of execution'))
 fingerprints=[]
 for r in selected:
  states=torch.load(r['init_file'],map_location='cpu',weights_only=False)
  for idx in sorted(TARGET):
   v=states[idx];a=np.ascontiguousarray(v.numpy() if torch.is_tensor(v) else np.asarray(v));assert a.ndim==1 and np.isfinite(a).all()
   fingerprints.append(dict(task_id=r['task_id'],base_task=r['base_task'],init_index=idx,init_file_sha256=r['init_file_sha256'],shape=list(a.shape),dtype=str(a.dtype),native_sha256=hashlib.sha256(a.tobytes()).hexdigest(),canonical_float64_sha256=hashlib.sha256(np.ascontiguousarray(a,dtype='<f8').tobytes()).hexdigest()))
 assert len(fingerprints)==90;write(OUT/'initial_state_fingerprints.json',dict(count=90,states=fingerprints,assets=selected,scope='Official state-vector hashing only;no rendering/forward'))
 cases=[];families=('motion_blur','gaussian_blur','zoom_blur','glass_blur','fog')
 for r in selected:
  t=r['task_id'];base=dict(task_id=t,base_task=r['base_task'],language=r['language'],policy_seed=0)
  for idx in range(10,15):cases.append(dict(base,id=f't{t:02d}_clean_i{idx}',group='Clean',subgroup='Clean',init_index=idx))
  for f,family in enumerate(families):
   for j in range(2):
    idx=10+(t+2*f+j)%10;cases.append(dict(base,id=f't{t:02d}_{family}_i{idx}',group='Sensor',subgroup=family,severity=3,init_index=idx))
 assert len(cases)==135 and sum(c['group']=='Clean' for c in cases)==45
 for family in families:assert sum(c['subgroup']==family for c in cases)==18
 for t in TASKS:assert sorted(c['init_index'] for c in cases if c['task_id']==t and c['group']=='Sensor')==list(range(10,20))
 blockers=[r for r in records if r['blocker']];sourceblocks=[r for r in blockers if r['kind']=='source_fit'];admit=not blockers and not parse_errors
 write(OUT/'candidate_conditions.json',dict(executable=False,cases=cases,protocol=dict(task_ids=list(TASKS),pairs=135,episodes=270,Clean=45,Sensor=90,max_steps=220,H=50,E=1,Euler=10,seed=0,K=1,ema_beta=0.,workers=4),note='A candidate table;no runtime manifest until admission PASS'))
 result=dict(status='PASS' if admit else 'FAIL',admitted_for_preflight=admit,git_commit=commit,task_ids=list(TASKS),history_json_files=len(inventory),parse_errors=parse_errors,range_fields_examined=len(records),blocked_fields=len(blockers),unresolved_source_fit_fields=len(sourceblocks),blocker_examples=sourceblocks[:12] if sourceblocks else blockers[:12],confirmed_or_possible_task_scope_overlaps=sum(bool(r['confirmed_or_possible_candidate_overlap']) for r in blockers),history_inventory_sha256=sha(OUT/'history_inventory.json'),history_scope_evidence_sha256=sha(OUT/'history_scope_evidence.json'),fingerprints_sha256=sha(OUT/'initial_state_fingerprints.json'),assets_all_pass=True,completed_pairs=0,completed_episodes=0,new_policy_forwards=0,new_rendered_observations=0,decision='ADMIT' if admit else 'STOP;source-capture task identity still unresolved;do not weaken the zero-fit-overlap requirement',scope='Project-history admission only;unresolved source-fit is not proof of actual contamination in the nine tasks')
 write(OUT/'overlap_audit.json',result);write(OUT/'stage0_summary.json',dict(experiment_status='ADMISSION_READY' if admit else 'BLOCKED_BEFORE_PREFLIGHT',audit_status=result['status'],audit_sha256=sha(OUT/'overlap_audit.json'),planned_pairs=135,planned_episodes=270,completed_pairs=0,completed_episodes=0,reason=result['decision']))
 print(json.dumps({k:result[k] for k in ('status','history_json_files','blocked_fields','unresolved_source_fit_fields','confirmed_or_possible_task_scope_overlaps','completed_episodes')},indent=2))
 if not admit:raise SystemExit('SPATIAL9_STAGE0_BLOCKED;no preflight or closed loop launched')
 print('SPATIAL9_STAGE0_PASS',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=('stage0',));p.add_argument('--git-commit',required=True);a=p.parse_args();torch.set_num_threads(1);stage0(a.git_commit)
