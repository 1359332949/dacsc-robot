"""Independently verify the stage0 stop,including an asset-bound executed witness."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/hy-tmp/patch-diag');OUT=ROOT/'runs/soh_spatial_heldout_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def pointer(x,path):
 for part in path.lstrip('/').split('/'):
  key=part.replace('~1','/').replace('~0','~');x=x[int(key)] if isinstance(x,list) else x[key]
 return x
m=read(OUT/'overlap_audit.json');lock=read(OUT/'asset_lock.json');inventory=read(OUT/'history_inventory.json');fp=read(OUT/'initial_state_fingerprints.json');plan=read(OUT/'candidate_conditions.json')
assert m['status']=='FAIL' and not m['admitted_for_preflight'] and m['new_closed_loop_episodes']==m['new_policy_forwards']==m['new_rendered_observations']==0
assert not (OUT/'pairs').exists() and not (OUT/'preflight.json').exists() and not (OUT/'manifest.json').exists()
for f,h in lock['code_sha256'].items():assert sha(ROOT/f)==h
for asset in lock['assets'].values():assert asset['status']=='PASS' and sha(ROOT/asset['path'])==asset['sha256']==asset['expected_sha256']
assert sha(OUT/'history_inventory.json')==m['history_inventory_sha256'] and sha(OUT/'history_init_evidence.json')==m['full_init_evidence_sha256'] and sha(OUT/'initial_state_fingerprints.json')==m['initial_state_fingerprints_sha256']
for row in inventory['files']:assert sha(ROOT/row['file'])==row['sha256']
assert not inventory['parse_errors'] and len(inventory['files'])==m['historical_json_files']
for evidence in m['compact_overlap_evidence']:
 value=pointer(read(ROOT/evidence['file']),evidence['json_pointer'])
 assert evidence['init_index'] in value if isinstance(value,list) else value==evidence['init_index']
assets={r['task_id']:r for r in fp['assets']};loaded={}
for task,asset in assets.items():
 assert sha(asset['bddl'])==asset['bddl_sha256'] and sha(asset['init_file'])==asset['init_file_sha256'];loaded[task]=torch.load(asset['init_file'],map_location='cpu',weights_only=False)
assert len(fp['states'])==100 and {(r['task_id'],r['init_index']) for r in fp['states']}=={(t,i) for t in range(10) for i in range(10,20)}
for row in fp['states']:
 state=loaded[row['task_id']][row['init_index']];state=state.numpy() if torch.is_tensor(state) else np.asarray(state);state=np.ascontiguousarray(state)
 assert list(state.shape)==row['shape'] and str(state.dtype)==row['native_dtype']
 assert hashlib.sha256(state.tobytes()).hexdigest()==row['native_bytes_sha256']
 assert hashlib.sha256(str(state.dtype).encode()+str(state.shape).encode()+state.tobytes()).hexdigest()==row['typed_sha256']
 assert hashlib.sha256(np.ascontiguousarray(state,dtype='<f8').tobytes()).hexdigest()==row['canonical_float64_sha256']
# A strong witness does not depend on filenames or on assuming an unknown suite.
witness_path=ROOT/'docs/data/perturb_test_clean.json';w=read(witness_path);task=assets[3]
assert w['provenance']['bddl_sha256']==task['bddl_sha256'] and w['provenance']['initial_state_file_sha256']==task['init_file_sha256']
used=sorted({r['init_index'] for r in w['records'] if type(r.get('init_index')) is int and r.get('steps',0)>0 and isinstance(r.get('action_sha256'),str)})
strong_overlap=sorted(set(used)&set(range(10,20)));assert strong_overlap==[11,12,15,16,19]
assert set(strong_overlap)<=set(m['executed_overlap_indices'])
cs=plan['cases'];assert not plan['executable'] and plan['admission_status']=='FAIL' and len(cs)==150 and len({c['id'] for c in cs})==150
assert sum(c['group']=='Clean' for c in cs)==50 and sum(c['group']=='Sensor' for c in cs)==100
for family in ('motion_blur','gaussian_blur','zoom_blur','glass_blur','fog'):assert sum(c['subgroup']==family for c in cs)==20
result=dict(status='PASS',admission_status='FAIL',stop_verified=True,stage0_audit_sha256=sha(OUT/'overlap_audit.json'),history_files_rehashed=len(inventory['files']),initial_vectors_rehashed=100,strong_asset_bound_witness=dict(file=str(witness_path.relative_to(ROOT)),sha256=sha(witness_path),task_id=3,base_task=task['base_task'],bddl_sha256=task['bddl_sha256'],init_file_sha256=task['init_file_sha256'],executed_overlap_indices=strong_overlap),new_closed_loop_episodes=0,verification_code_sha256=sha(__file__))
assert not (OUT/'stage0_verification.json').exists();(OUT/'stage0_verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
summary=dict(experiment_status='BLOCKED_BEFORE_PREFLIGHT',audit_status='FAIL',audit_sha256=sha(OUT/'overlap_audit.json'),stage0_verification_status='PASS',stage0_verification_sha256=sha(OUT/'stage0_verification.json'),planned_pairs=150,planned_episodes=300,completed_pairs=0,completed_episodes=0,reason='Prior project use of proposed held-out initial states;no new selection or replacement authorized')
(OUT/'stage0_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
