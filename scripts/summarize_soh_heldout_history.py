"""Separate executed records,source fit IDs,and role declarations after stage0."""
import hashlib,json
from pathlib import Path
ROOT=Path('/hy-tmp/patch-diag');OUT=ROOT/'runs/soh_spatial_heldout_v1'
items=json.loads((OUT/'history_init_evidence.json').read_text())['init_fields']
filters={
 'executed_records':lambda r:r['usage']=='executed_record',
 'source_fit_fields':lambda r:r['field']=='fit_ids',
 'source_validation_role_declarations':lambda r:r['field']=='source_validation_state_ids',
 'other_historical_declarations':lambda r:r['usage']=='historical_declaration'}
result={}
for label,select in filters.items():
 rows=[r for r in items if r['scope']=='spatial' and select(r)]
 result[label]=dict(indices=sorted({r['init_index'] for r in rows}),record_count=len(rows),by_explicit_task={str(t):sorted({r['init_index'] for r in rows if t in r['task_ids']}) for t in range(10)})
result['note']='Role declarations do not prove access. Raw audit source_use is a conservative category including both fit_ids and source_validation_state_ids;use this split summary for interpretation. Counts include repeated fields/methods,not independent episodes. Do not claim all0..49were executed from the union of historical fields.'
result['input_sha256']=hashlib.sha256((OUT/'history_init_evidence.json').read_bytes()).hexdigest();result['code_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
p=OUT/'history_field_summary.json';assert not p.exists();p.write_text(json.dumps(result,indent=2)+'\n');print('HISTORY_FIELDS_SEPARATED')
