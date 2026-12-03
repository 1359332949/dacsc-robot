"""Independent check of Object admission failure and exact legacy runner witness."""
import ast,hashlib,json
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/hy-tmp/patch-diag');OUT=ROOT/'runs/soh_object_heldout_v1'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ptr(x,path):
 for part in path.lstrip('/').split('/'):
  key=part.replace('~1','/').replace('~0','~');x=x[int(key)] if isinstance(x,list) else x[key]
 return x
base=read(OUT/'overlap_audit.json');res=read(OUT/'legacy_resolution.json');summary=read(OUT/'stage0_summary.json');lock=read(OUT/'asset_lock.json');fp=read(OUT/'initial_state_fingerprints.json');plan=read(OUT/'candidate_conditions.json');inv=read(OUT/'history_inventory.json');reg=read(ROOT/'docs/data/soh_object_heldout_v1/legacy_runner_registry.json')
assert base['status']==res['status']==summary['admission_status']=='FAIL' and not res['admitted_for_preflight']
assert summary['completed_episodes']==0 and not (OUT/'pairs').exists() and not (OUT/'preflight.json').exists() and not (OUT/'manifest.json').exists()
for path,h in lock['code_sha256'].items():assert sha(ROOT/path)==h
for a in lock['assets'].values():assert a['status']=='PASS' and sha(ROOT/a['path'])==a['sha256']==a['expected']
assert read(ROOT/'runs/phase4_object_transfer_20261201/calibration_audit.json')['calib_sha256']==lock['assets']['calibration']['sha256']
for row in inv['files']:assert sha(ROOT/row['file'])==row['sha256']
assert sha(OUT/'history_inventory.json')==base['history_inventory_sha256'] and sha(OUT/'history_init_evidence.json')==base['history_evidence_sha256']
assert sha(OUT/'initial_state_fingerprints.json')==base['fingerprints_sha256'] and sha(OUT/'legacy_resolution.json')==summary['audit_sha256']
assert sha(ROOT/'docs/data/soh_object_heldout_v1/legacy_runner_registry.json')==res['registry_sha256']
loaded={}
for r in fp['assets']:
 assert sha(r['init_file'])==r['init_file_sha256'] and sha(r['bddl'])==r['bddl_sha256'];loaded[r['task_id']]=torch.load(r['init_file'],map_location='cpu',weights_only=False)
assert len(fp['states'])==100 and {(r['task_id'],r['init_index']) for r in fp['states']}=={(t,i) for t in range(10) for i in range(10,20)}
for r in fp['states']:
 a=loaded[r['task_id']][r['init_index']];a=np.ascontiguousarray(a.numpy() if torch.is_tensor(a) else np.asarray(a));assert hashlib.sha256(a.tobytes()).hexdigest()==r['native_sha256'] and hashlib.sha256(np.ascontiguousarray(a,dtype='<f8').tobytes()).hexdigest()==r['canonical_float64_sha256']
# Recorded code hash,not source filename or a default flag,binds this witness.
wpath=ROOT/'docs/data/salt20_clean.json';w=read(wpath);h=w['script_sha256'];entry=reg['entries'][h]
assert h=='7ff5f3bf9fe96620d03471e8cba97eb51c8fc192df27c5be429188e90ac53669' and hashlib.sha256(entry['source_code'].encode()).hexdigest()==h
node=next(n for n in ast.walk(ast.parse(entry['source_code'])) if isinstance(n,ast.Assign) and n.lineno==entry['selector']['line'])
assert any(isinstance(n,ast.Compare) and isinstance(n.left,ast.Subscript) and isinstance(n.left.slice,ast.Constant) and n.left.slice.value=='suite' and len(n.comparators)==1 and isinstance(n.comparators[0],ast.Constant) and n.comparators[0].value=='libero_object' for n in ast.walk(node))
matrixpath=Path('/hy-tmp/validation/multidomain_matrix.json');assert sha(matrixpath)==w['matrix_sha256']==res['matrix_sha256']
t=next(t for t in read(matrixpath)['base_tasks'] if t['suite']=='libero_object');native=next(t for t in fp['assets'] if t['task_id']==0)
assert t['base_task']==native['base_task'] and t['state_split']['source_sha256']==native['init_file_sha256']
used=sorted({r['init_index'] for r in w['records'] if type(r.get('init_index')) is int and r.get('steps',0)>0 and isinstance(r.get('action_sha256'),str) and 10<=r['init_index']<=19});assert used==[11,12,15,16,19]
for r in res['executed_overlap_witnesses']:
 x=read(ROOT/r['file']);assert sha(ROOT/r['file'])==r['file_sha256'] and x['script_sha256']==r['recorded_script_sha256'] and x['matrix_sha256']==r['matrix_sha256'];assert ptr(x,r['json_pointer'])==r['init_index']
cs=plan['cases'];assert not plan['executable'] and len(cs)==150 and sum(c['group']=='Clean' for c in cs)==50 and sum(c['group']=='Sensor' for c in cs)==100 and plan['protocol']['max_steps']==280
for f in ('motion_blur','gaussian_blur','zoom_blur','glass_blur','fog'):assert sum(c['subgroup']==f for c in cs)==20
result=dict(status='PASS',admission_status='FAIL',stop_verified=True,history_files_rehashed=len(inv['files']),initial_state_vectors_rehashed=100,base_audit_sha256=sha(OUT/'overlap_audit.json'),final_audit_sha256=sha(OUT/'legacy_resolution.json'),witness=dict(file=str(wpath.relative_to(ROOT)),file_sha256=sha(wpath),runner_sha256=h,runner_git_commit=entry['source_commit'],runner_git_blob=entry['git_blob'],selector_line=entry['selector']['line'],selected_suite='libero_object',task_id=0,base_task=native['base_task'],matrix_sha256=w['matrix_sha256'],init_file_sha256=native['init_file_sha256'],executed_overlap_indices=used),new_closed_loop_episodes=0,new_policy_forwards=0,new_rendered_observations=0,verification_code_sha256=sha(__file__))
assert not (OUT/'independent_audit.json').exists();(OUT/'independent_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
