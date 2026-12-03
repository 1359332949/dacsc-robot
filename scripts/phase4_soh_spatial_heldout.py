"""Stage0 admission for fixed Spatial init10..19; no rollout code is enabled.

Audit history by task names AND BDDL/init-file hashes:older records omit suite.
Fail closed on any prior use,unresolved target-range evidence,or parse errors.
Only benchmark metadata/state vectors are read;no environment or policy is made.
"""
import argparse,collections,datetime,hashlib,json,re
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/hy-tmp/patch-diag');OUT=ROOT/'runs/soh_spatial_heldout_v1'
TARGET=set(range(10,20))
ASSETS={
 'soh':('runs/phase4_soh/soh_v2_ckpt.pt','b4fe1ac8c4d206fa13f445c93b351682a488170de8ac117fb9c799d7145a8ceb'),
 'calibration':('runs/phase3_smolvla/spatial_init0_calib.npz','e573729434d6cdba404d887dc3f685d33b6c67fd6901cd487c512a18fa0ef606'),
 'source_gate':('runs/phase3_smolvla_unified_diag_v1/source_gate.json','b046038cbbaee77fe23a4d20d639b5c54f8728b1ff27444aa0a57977737655c1'),
 'subspace':('runs/phase4_soh/subspace_7dof_init0.npz','77cd50012ffe62a75cb990c96f790159c76e8e59e0ca9c49ce14813077392c34')}
INDEX_KEYS={'init_index','init_indices','initial_state_index','initial_state_indices','init_state_index','init_state_indices','init_idx','init_state_idx','source_init_index','target_init_index','episode_index'}
RAW_STATE_HASH_KEYS={'raw_init_hash','raw_init_sha256','physical_init_hash','init_state_digest','initial_physical_state_sha256'}
def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def sha(p):return sha_bytes(Path(p).read_bytes())
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 assert not p.exists(),f'Refuse overwrite:{p}'
 temp=p.with_suffix('.pending');temp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');temp.replace(p)
def normalize(s):return str(s).replace(' ','_').removesuffix('.bddl').lower()
def registry():
 from libero.libero import benchmark,get_libero_path
 suite=benchmark.get_benchmark_dict()['libero_spatial']();rows=[]
 for tid in range(10):
  t=suite.get_task(tid);bddl=Path(get_libero_path('bddl_files'))/t.problem_folder/t.bddl_file;init=Path(get_libero_path('init_states'))/t.problem_folder/t.init_states_file
  states=torch.load(init,map_location='cpu',weights_only=False);assert len(states)>=50
  vectors={}
  for i in range(len(states)):
   state=states[i].detach().cpu().numpy() if torch.is_tensor(states[i]) else np.asarray(states[i]);state=np.ascontiguousarray(state)
   assert state.ndim==1 and np.isfinite(state).all()
   typed=sha_bytes(str(state.dtype).encode()+str(state.shape).encode()+state.tobytes());canonical=np.ascontiguousarray(state,dtype='<f8')
   vectors[i]=dict(native_dtype=str(state.dtype),shape=list(state.shape),native_bytes_sha256=sha_bytes(state.tobytes()),typed_sha256=typed,canonical_float64_sha256=sha_bytes(canonical.tobytes()))
  rows.append(dict(task_id=tid,base_task=t.name,language=t.language,bddl=str(bddl),bddl_sha256=sha(bddl),init_file=str(init),init_file_sha256=sha(init),vectors=vectors))
 with np.load(ROOT/ASSETS['calibration'][0],allow_pickle=False) as z:assert [r['base_task'] for r in rows]==[str(t) for t in z['task_names']]
 return rows

def scan_history(taskrows,out):
 names={normalize(r['base_task']):r['task_id'] for r in taskrows};assetids=collections.defaultdict(set)
 for r in taskrows:
  for k in ('bddl_sha256','init_file_sha256'):assetids[r[k]].add(r['task_id'])
 hits=[];hashhits=[];inventory=[];skipped=[];errors=[];numeric_key_counts=collections.Counter()
 def own_scope(d,parent,path):
  kind,ids,why=parent;found=set();foundwhy=[]
  for k in ('task','base_task','task_name','bddl','base_bddl','bddl_file','init_file','init_state_file'):
   v=d.get(k)
   if isinstance(v,str):
    norm=normalize(Path(v).name)
    if norm in names:found.add(names[norm]);foundwhy.append('task_name:'+k)
    for name,tid in names.items():
     if v.endswith(name+'.bddl') or v.endswith(name+'.pruned_init'):found.add(tid);foundwhy.append('asset_path:'+k)
  # A root provenance object often binds the task even when records lack suite.
  for item in (d,d.get('provenance',{})):
   if isinstance(item,dict):
    for k,v in item.items():
     if isinstance(v,str) and v in assetids and any(s in k.lower() for s in ('bddl','init','state_file')):found.update(assetids[v]);foundwhy.append('asset_sha256:'+k)
  explicit=d.get('suite',d.get('suite_name',d.get('benchmark')))
  if isinstance(explicit,str):
   e=explicit.lower()
   if e in ('spatial','libero_spatial'):kind='spatial';why='explicit_suite'
   elif any(s in e for s in ('object','libero_10','libero10','goal')):kind='other';ids=set();why='explicit_other_suite'
  if found:kind='spatial';ids=found;why=','.join(sorted(set(foundwhy)))
  if kind=='spatial' and not found and type(d.get('task_id')) is int and 0<=d['task_id']<10:ids={d['task_id']}
  return kind,ids,why
 def walk(x,p,pointer='',scope=('unknown',set(),'unresolved'),schema=None):
  if isinstance(x,dict):
   scope=own_scope(x,scope,pointer);schema=x.get('schema',schema);kind,ids,why=scope
   keys=set(INDEX_KEYS)
   if schema=='closed_loop_tta_pilot_v2':keys|={'fit_ids','source_validation_state_ids'}
   for k,v in x.items():
    if k in keys:
     vals=v if isinstance(v,list) else [v]
     for i in vals:
      if type(i) is int and i>=0:
       numeric_key_counts[k]+=1
       executed=('action_sha256' in x or 'trace' in x or (type(x.get('steps')) is int and x['steps']>0))
       evidence='executed_record' if executed else 'source_use' if k in ('fit_ids','source_validation_state_ids') else 'historical_declaration'
       hits.append(dict(file=str(p.relative_to(ROOT)),json_pointer=pointer+'/'+k,field=k,init_index=i,scope=kind,task_ids=sorted(ids),scope_evidence=why,usage=evidence))
    if k in RAW_STATE_HASH_KEYS and isinstance(v,str):hashhits.append(dict(file=str(p.relative_to(ROOT)),json_pointer=pointer+'/'+k,scope=kind,task_ids=sorted(ids),hash=v))
    if isinstance(v,(dict,list)):
     childscope=scope
     if normalize(k) in names:childscope=('spatial',{names[normalize(k)]},'task_dictionary_key')
     walk(v,p,pointer+'/'+str(k).replace('~','~0').replace('/','~1'),childscope,schema)
  elif isinstance(x,list):
   for i,v in enumerate(x):walk(v,p,pointer+'/'+str(i),scope,schema)
 paths=sorted(set(p for base in (ROOT/'runs',ROOT/'docs/data') for p in base.rglob('*.json')))
 for p in paths:
  if p.is_relative_to(out) or p.is_relative_to(ROOT/'docs/data/soh_spatial_heldout_v1'):continue
  if p.name.startswith('._'):skipped.append(dict(file=str(p.relative_to(ROOT)),reason='AppleDouble metadata sidecar;not JSON content'));continue
  raw=p.read_bytes();row=dict(file=str(p.relative_to(ROOT)),sha256=sha_bytes(raw),bytes=len(raw));inventory.append(row)
  try:data=json.loads(raw)
  except (UnicodeDecodeError,json.JSONDecodeError) as exc:errors.append(dict(file=row['file'],error=type(exc).__name__));continue
  # Filename hints are a documented fallback,not stronger than asset bindings.
  text=row['file'].lower();scope=('spatial',set(),'filename_spatial_hint') if 'spatial' in p.name.lower() else ('other',set(),'filename_other_suite') if any(t in text for t in ('libero10','libero_10')) else ('unknown',set(),'unresolved')
  walk(data,p,scope=scope)
 write(out/'history_inventory.json',dict(files=inventory,skipped=skipped,parse_errors=errors))
 write(out/'history_init_evidence.json',dict(init_fields=hits,physical_hash_fields=hashhits))
 return inventory,skipped,errors,hits,hashhits,numeric_key_counts

def audit(commit):
 assert re.fullmatch(r'[0-9a-f]{40}',commit);assert not (OUT/'overlap_audit.json').exists(),'Audit already exists;do not rewrite history'
 OUT.mkdir(parents=True,exist_ok=True);started=datetime.datetime.now(datetime.timezone.utc).isoformat();assets={}
 for name,(file,expected) in ASSETS.items():
  actual=sha(ROOT/file);assets[name]=dict(path=file,sha256=actual,expected_sha256=expected,status='PASS' if actual==expected else 'FAIL')
 write(OUT/'asset_lock.json',dict(git_commit=commit,code_sha256={'scripts/phase4_soh_spatial_heldout.py':sha(__file__)},assets=assets,scope='Stage0 only;runtime/preflight/rollout admission not issued'))
 if any(x['status']!='PASS' for x in assets.values()):raise RuntimeError('STAGE0_ASSET_HASH_MISMATCH;no environment or policy created')
 taskrows=registry();inventory,skipped,errors,hits,hashhits,keycounts=scan_history(taskrows,OUT)
 observed=sorted({r['init_index'] for r in hits if r['scope']=='spatial'});overlaps=[r for r in hits if r['scope']=='spatial' and r['init_index'] in TARGET]
 unresolved=[r for r in hits if r['scope']=='unknown' and r['init_index'] in TARGET];executed=[r for r in overlaps if r['usage']=='executed_record']
 # Deduplicate compact evidence,prefer concrete executed records over summary arrays.
 compact={}
 for r in sorted(overlaps,key=lambda r:r['usage']!='executed_record'):
  compact.setdefault((r['file'],tuple(r['task_ids']),r['init_index']),r)
 physical_collisions=[];target_vectors=[];history_by_task=collections.defaultdict(set)
 for r in hits:
  if r['scope']=='spatial':
   for task in r['task_ids'] or range(10):history_by_task[task].add(r['init_index'])
 for task in taskrows:
  tid=task['task_id'];vectors=task['vectors']
  for i in sorted(TARGET):
   vector=vectors[i];target_vectors.append(dict(task_id=tid,base_task=task['base_task'],init_index=i,init_file_sha256=task['init_file_sha256'],**vector))
   for old in sorted(history_by_task[tid]-TARGET):
    if old in vectors and vector['canonical_float64_sha256']==vectors[old]['canonical_float64_sha256']:physical_collisions.append(dict(task_id=tid,target_init=i,historical_init=old,reason='identical canonical state vector'))
   known={vector['native_bytes_sha256'],vector['typed_sha256'],vector['canonical_float64_sha256']}
   for h in hashhits:
    if h['scope']=='spatial' and (not h['task_ids'] or tid in h['task_ids']) and h['hash'] in known:physical_collisions.append(dict(task_id=tid,target_init=i,file=h['file'],json_pointer=h['json_pointer'],reason='historical physical state hash match'))
 write(OUT/'initial_state_fingerprints.json',dict(count=len(target_vectors),states=target_vectors,assets=[{k:v for k,v in t.items() if k!='vectors'} for t in taskrows],note='Official initial physical state vectors hashed on CPU;not rendered or rolled out;pair-start after native settling is a separate future check'))
 assert len(target_vectors)==100
 cases=[];families=('motion_blur','gaussian_blur','zoom_blur','glass_blur','fog')
 for t in taskrows:
  base=dict(task_id=t['task_id'],base_task=t['base_task'],language=t['language'],policy_seed=0)
  for i in range(10,15):cases.append(dict(base,id=f"t{t['task_id']:02d}_clean_i{i}",init_index=i,group='Clean',subgroup='Clean'))
  for fi,f in enumerate(families):
   for j in range(2):
    i=10+(t['task_id']+2*fi+j)%10;cases.append(dict(base,id=f"t{t['task_id']:02d}_{f}_i{i}",init_index=i,group='Sensor',subgroup=f,severity=3))
 assert len(cases)==150 and len({c['id'] for c in cases})==150
 assert sum(c['group']=='Clean' for c in cases)==50
 for f in families:assert sum(c['subgroup']==f for c in cases)==20
 for t in range(10):assert sorted(c['init_index'] for c in cases if c['task_id']==t and c['group']=='Sensor')==list(range(10,20))
 for f in families:
  for i in TARGET:assert sum(c['subgroup']==f and c['init_index']==i for c in cases)==2
 admitted=not overlaps and not unresolved and not errors and not physical_collisions
 result=dict(schema='soh_spatial_heldout_stage0_v1',status='PASS' if admitted else 'FAIL',admitted_for_preflight=admitted,started_utc=started,git_commit=commit,planned_init_indices=sorted(TARGET),historical_spatial_init_indices=observed,overlap_indices=sorted({r['init_index'] for r in overlaps}),executed_overlap_indices=sorted({r['init_index'] for r in executed}),overlap_evidence_count=len(overlaps),executed_overlap_evidence_count=len(executed),compact_overlap_evidence=list(compact.values()),unresolved_target_range_count=len(unresolved),unresolved_examples=unresolved[:20],parse_errors=errors,physical_state_collisions=physical_collisions,historical_json_files=len(inventory),appledouble_sidecars_skipped=len(skipped),numeric_index_field_counts=dict(keycounts),history_inventory_sha256=sha(OUT/'history_inventory.json'),full_init_evidence_sha256=sha(OUT/'history_init_evidence.json'),initial_state_fingerprints_sha256=sha(OUT/'initial_state_fingerprints.json'),assets_all_pass=True,new_closed_loop_episodes=0,new_policy_forwards=0,new_rendered_observations=0,claim_scope='本项目开发过程留出的初态；不宣称底座预训练未见',decision='ADMITTED' if admitted else 'STOP;do not change indices or relabel as unseen without a revised protocol')
 write(OUT/'overlap_audit.json',result)
 write(OUT/'candidate_conditions.json',dict(admission_status=result['status'],executable=False,cases=cases,allocation='init=10+(task+2*family_index+j)%10;families ordered motion,gaussian,zoom,glass,fog;Clean10..14',protocol=dict(seed=0,H=50,E=1,Euler=10,max_steps=220,BF16=True,CPU_normalization=True,K=1,ema_beta=0.,workers=4,pairs=150,episodes=300),note='Candidate table only;no executable preregistration manifest issued until stage0 PASS'))
 print(json.dumps({k:result[k] for k in ('status','historical_json_files','historical_spatial_init_indices','overlap_indices','executed_overlap_indices','unresolved_target_range_count','new_closed_loop_episodes')},indent=2),flush=True)
 if not admitted:raise SystemExit('STAGE0_BLOCKED:historical overlap or unresolved provenance;no preflight or closed-loop launched')
 assert not set(observed)&TARGET and not physical_collisions
 print('STAGE0_PASS;runtime stages still require separately implemented and locked code',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=('stage0',));p.add_argument('--git-commit',required=True);args=p.parse_args();torch.set_num_threads(1);audit(args.git_commit)
