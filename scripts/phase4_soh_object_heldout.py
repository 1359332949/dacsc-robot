"""Object init10..19 stage0 admission; metadata/hash-only,no policy or env.

Foreign suites are resolved by exact task/asset identity. Unattributed target
indices remain blockers,including retired legacy heldout records. No fallback
suite,checkpoint,initialization,or relaxed admission is selected automatically.
"""
import argparse,collections,datetime,hashlib,json,re
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/hy-tmp/patch-diag');OUT=ROOT/'runs/soh_object_heldout_v1';SUITE='libero_object';TARGET=set(range(10,20))
ASSETS={
 'soh':('runs/phase4_soh/soh_v2_ckpt.pt','b4fe1ac8c4d206fa13f445c93b351682a488170de8ac117fb9c799d7145a8ceb'),
 'calibration':('runs/phase4_object_transfer_20261201/object_init0_calib.npz','ebc105cb83129783eb5f81babb05659b98da468a350d610a2d92df342f546d55'),
 'source_gate':('runs/phase4_object_transfer_20261201/object_source_gate.json','7581fee558fe092796206d60dc221449f5b9884618f3d5f2fda559c5c38bab60'),
 'subspace':('runs/phase4_soh/subspace_7dof_init0.npz','77cd50012ffe62a75cb990c96f790159c76e8e59e0ca9c49ce14813077392c34')}
INDEX_KEYS={'init_index','init_indices','initial_state_index','initial_state_indices','init_state_index','init_state_indices','init_idx','init_state_idx','source_init_index','target_init_index'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists(),p
 q=p.with_suffix('.pending');q.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');q.replace(p)
def normalize(s):return str(s).replace(' ','_').lower()
def canonical_suite(s):
 s=str(s).lower().replace('-','_').removeprefix('vanilla_')
 if s in ('spatial','object','goal'):s='libero_'+s
 return s if s in ('libero_spatial','libero_object','libero_goal','libero_10') else None

def registries():
 from libero.libero import benchmark,get_libero_path
 rows=[]
 for suite_name in ('libero_spatial','libero_object','libero_goal','libero_10'):
  b=benchmark.get_benchmark_dict()[suite_name]()
  for tid in range(10):
   t=b.get_task(tid);bd=Path(get_libero_path('bddl_files'))/t.problem_folder/t.bddl_file;ip=Path(get_libero_path('init_states'))/t.problem_folder/t.init_states_file
   rows.append(dict(suite=suite_name,task_id=tid,base_task=t.name,language=t.language,bddl=str(bd),bddl_sha256=sha(bd),init_file=str(ip),init_file_sha256=sha(ip)))
 target=[r for r in rows if r['suite']==SUITE]
 with np.load(ROOT/ASSETS['calibration'][0],allow_pickle=False) as z:assert [r['base_task'] for r in target]==[str(t) for t in z['task_names']]
 return rows,target

def scan(rows):
 names=collections.defaultdict(set);assetids=collections.defaultdict(set)
 for r in rows:
  key=(r['suite'],r['task_id']);names[normalize(r['base_task'])].add(key)
  for k in ('bddl_sha256','init_file_sha256'):assetids[r[k]].add(key)
 evidence=[];inventory=[];skipped=[];errors=[];references=[]
 def scope(d,parent):
  suites,ids,reason=parent;found=set();why=[]
  for k in ('base_task','task','task_name','bddl','base_bddl','bddl_file','init_file','init_state_file'):
   v=d.get(k)
   if isinstance(v,str):
    name=normalize(Path(v).name.removesuffix('.bddl').removesuffix('.pruned_init'))
    if name in names:found.update(names[name]);why.append('task_or_asset_name:'+k)
  for node in (d,d.get('provenance',{})):
   if isinstance(node,dict):
    for k,v in node.items():
     if isinstance(v,str) and v in assetids and any(t in k.lower() for t in ('bddl','init','state_file')):found.update(assetids[v]);why.append('asset_sha256:'+k)
  protocol=d.get('protocol',{})
  explicit=d.get('suite',d.get('task_suite',d.get('suite_name',d.get('benchmark',protocol.get('suite') if isinstance(protocol,dict) else None))))
  cs=canonical_suite(explicit)
  if cs:suites={cs};ids={(cs,d['task_id'])} if type(d.get('task_id')) is int and 0<=d['task_id']<10 else set();reason='explicit_suite'
  if found:suites={s for s,t in found};ids=found;reason=','.join(sorted(set(why)))
  elif len(suites)==1 and type(d.get('task_id')) is int and 0<=d['task_id']<10:ids={(next(iter(suites)),d['task_id'])}
  return suites,ids,reason
 def walk(x,p,pointer='',parent=(set(),set(),'unresolved'),schema=None):
  if isinstance(x,dict):
   suites,ids,reason=scope(x,parent);schema=x.get('schema',schema)
   for k,v in x.items():
    aliases=INDEX_KEYS|({'fit_ids','source_validation_state_ids'} if schema=='closed_loop_tta_pilot_v2' else set())
    if k in aliases:
     for i in (v if isinstance(v,list) else [v]):
      if type(i) is int and i>=0:
       kind='target' if suites=={SUITE} else 'foreign' if suites and SUITE not in suites else 'unknown'
       usage='executed_record' if 'action_sha256' in x or 'trace' in x or (type(x.get('steps')) is int and x['steps']>0) else 'source_fit' if k=='fit_ids' else 'source_role_declaration' if k=='source_validation_state_ids' else 'historical_declaration'
       evidence.append(dict(file=str(p.relative_to(ROOT)),json_pointer=pointer+'/'+k,field=k,init_index=i,scope=kind,suite_candidates=sorted(suites),task_ids=sorted(t for s,t in ids if s==SUITE),scope_evidence=reason,usage=usage))
    if k in ('capture_manifest_sha256','matrix_sha256','split_sha256') and isinstance(v,str):references.append(dict(file=str(p.relative_to(ROOT)),field=k,sha256=v))
    if isinstance(v,(dict,list)):
     child=(suites,ids,reason)
     if normalize(k) in names:
      own=names[normalize(k)];child=({s for s,t in own},own,'task_dictionary_key')
     walk(v,p,pointer+'/'+str(k).replace('~','~0').replace('/','~1'),child,schema)
  elif isinstance(x,list):
   for i,v in enumerate(x):walk(v,p,pointer+'/'+str(i),parent,schema)
 for base in (ROOT/'runs',ROOT/'docs/data'):
  for p in sorted(base.rglob('*.json')):
   if any(part.startswith(('soh_spatial_heldout','soh_object_heldout')) for part in p.relative_to(ROOT).parts):continue
   if p.name.startswith('._'):skipped.append(str(p.relative_to(ROOT)));continue
   raw=p.read_bytes();inventory.append(dict(file=str(p.relative_to(ROOT)),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
   try:x=json.loads(raw)
   except (UnicodeDecodeError,json.JSONDecodeError) as exc:errors.append(dict(file=str(p.relative_to(ROOT)),error=type(exc).__name__));continue
   # No filename-only inference can turn unresolved records into foreign-suite exclusions.
   walk(x,p)
 write(OUT/'history_inventory.json',dict(files=inventory,appledouble_sidecars=skipped,errors=errors))
 write(OUT/'history_init_evidence.json',dict(records=evidence))
 byhash=collections.defaultdict(list)
 for row in inventory:byhash[row['sha256']].append(row['file'])
 unknownfiles={r['file'] for r in evidence if r['scope']=='unknown' and r['init_index'] in TARGET}
 refs=[]
 for r in references:
  if r['file'] in unknownfiles:refs.append(dict(r,matches_in_scanned_history=byhash[r['sha256']]))
 write(OUT/'unresolved_reference_index.json',dict(files=sorted(unknownfiles),references=refs,note='A missing referenced artifact is not evidence that a run was foreign or unused. A multi-suite matrix alone does not identify which suite a legacy command selected.'))
 return evidence,inventory,skipped,errors

def audit(commit):
 assert re.fullmatch(r'[0-9a-f]{40}',commit);assert not (OUT/'overlap_audit.json').exists();OUT.mkdir(parents=True,exist_ok=True)
 locked={}
 for name,(p,want) in ASSETS.items():
  got=sha(ROOT/p);locked[name]=dict(path=p,sha256=got,expected=want,status='PASS' if got==want else 'FAIL')
 write(OUT/'asset_lock.json',dict(git_commit=commit,code_sha256={'scripts/phase4_soh_object_heldout.py':sha(__file__)},assets=locked))
 assert all(r['status']=='PASS' for r in locked.values()),'ASSET_HASH_MISMATCH'
 allrows,tasks=registries();evidence,inventory,skipped,errors=scan(allrows)
 target_hits=[r for r in evidence if r['scope']=='target'];overlap=[r for r in target_hits if r['init_index'] in TARGET];unknown=[r for r in evidence if r['scope']=='unknown' and r['init_index'] in TARGET]
 prior={r['task_id']:set() for r in tasks}
 for r in target_hits:
  for t in r['task_ids'] or range(10):prior[t].add(r['init_index'])
 states=[];collisions=[]
 for task in tasks:
  z=torch.load(task['init_file'],map_location='cpu',weights_only=False);assert len(z)>=50
  def vector(i):return np.ascontiguousarray(z[i].detach().cpu().numpy() if torch.is_tensor(z[i]) else np.asarray(z[i]))
  def hashes(a):return dict(shape=list(a.shape),native_dtype=str(a.dtype),native_sha256=hashlib.sha256(a.tobytes()).hexdigest(),typed_sha256=hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest(),canonical_float64_sha256=hashlib.sha256(np.ascontiguousarray(a,dtype='<f8').tobytes()).hexdigest())
  for i in sorted(TARGET):
   v=vector(i);assert v.ndim==1 and np.isfinite(v).all();h=hashes(v);states.append(dict(task_id=task['task_id'],base_task=task['base_task'],init_index=i,**h))
   for old in sorted(prior[task['task_id']]-TARGET):
    if old<len(z) and h['canonical_float64_sha256']==hashes(vector(old))['canonical_float64_sha256']:collisions.append(dict(task_id=task['task_id'],target_init=i,historical_init=old))
 write(OUT/'initial_state_fingerprints.json',dict(count=len(states),states=states,assets=tasks,note='CPU official state vectors only;no environment,rendering,or policy invocation'))
 cases=[];families=('motion_blur','gaussian_blur','zoom_blur','glass_blur','fog')
 for task in tasks:
  t=task['task_id'];base=dict(task_id=t,base_task=task['base_task'],language=task['language'],policy_seed=0)
  for i in range(10,15):cases.append(dict(base,id=f'obj_t{t:02d}_clean_i{i}',init_index=i,group='Clean',subgroup='Clean'))
  for f,family in enumerate(families):
   for j in range(2):
    i=10+(t+2*f+j)%10;cases.append(dict(base,id=f'obj_t{t:02d}_{family}_i{i}',init_index=i,group='Sensor',subgroup=family,severity=3))
 assert len(cases)==150 and len({c['id'] for c in cases})==150 and sum(c['group']=='Clean' for c in cases)==50
 for family in families:
  assert sum(c['subgroup']==family for c in cases)==20
  for i in TARGET:assert sum(c['subgroup']==family and c['init_index']==i for c in cases)==2
 for t in range(10):assert sorted(c['init_index'] for c in cases if c['task_id']==t and c['group']=='Sensor')==list(range(10,20))
 protocol_doc=ROOT/'docs/EVALUATION_PROTOCOL.md';split=ROOT/'docs/data/tta_split_libero_spatial.json'
 legacy=dict(protocol_doc=str(protocol_doc.relative_to(ROOT)),protocol_sha256=sha(protocol_doc),declares_retired_object_heldout='The retired `libero_object` heldout set is development-only.' in protocol_doc.read_text(),split_path=str(split.relative_to(ROOT)),split_sha256=sha(split),retirement_declared_in_split='libero_object_heldout_20' in json.loads(split.read_text()).get('retired_splits',[]))
 compact={}
 for r in overlap:compact.setdefault((r['file'],tuple(r['task_ids']),r['init_index']),r)
 admitted=not overlap and not unknown and not errors and not collisions
 result=dict(schema='soh_object_heldout_stage0_v1',status='PASS' if admitted else 'FAIL',admitted_for_preflight=admitted,git_commit=commit,target_suite=SUITE,planned_init_indices=sorted(TARGET),historical_target_indices=sorted({r['init_index'] for r in target_hits}),confirmed_overlap_indices=sorted({r['init_index'] for r in overlap}),confirmed_overlap_evidence=list(compact.values()),unresolved_target_range_records=len(unknown),unresolved_files=sorted({r['file'] for r in unknown}),unresolved_examples=unknown[:12],parse_errors=errors,state_vector_collisions=collisions,history_json_files=len(inventory),appledouble_sidecars_skipped=len(skipped),history_inventory_sha256=sha(OUT/'history_inventory.json'),history_evidence_sha256=sha(OUT/'history_init_evidence.json'),fingerprints_sha256=sha(OUT/'initial_state_fingerprints.json'),legacy_context=legacy,assets_all_pass=True,new_policy_forwards=0,new_closed_loop_episodes=0,new_rendered_observations=0,claim_scope='跨套件、新初态的预注册确认；Object套件已有开发结果且允许已有init0 Clean校准，不称完全未访问套件或零目标数据',decision='ADMIT' if admitted else 'STOP;unresolved provenance is not zero-overlap evidence;do not switch automatically')
 write(OUT/'overlap_audit.json',result)
 write(OUT/'candidate_conditions.json',dict(executable=False,admission_status=result['status'],cases=cases,protocol=dict(suite=SUITE,max_steps=280,H=50,E=1,Euler=10,seed=0,BF16=True,CPU_normalization=True,noise=0,K=1,ema_beta=0.,workers=4,pairs=150,episodes=300),note='No runtime manifest until Stage0 PASS;object-native max_steps280 retained;no target-data selection'))
 print(json.dumps({k:result[k] for k in ('status','historical_target_indices','confirmed_overlap_indices','unresolved_target_range_records','history_json_files','legacy_context','new_closed_loop_episodes')},indent=2),flush=True)
 if not admitted:raise SystemExit('OBJECT_STAGE0_BLOCKED:do not launch preflight or rollouts')
 print('OBJECT_STAGE0_PASS;runtime manifest/code must be locked before evaluation',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=('stage0',));p.add_argument('--git-commit',required=True);a=p.parse_args();torch.set_num_threads(1);audit(a.git_commit)
