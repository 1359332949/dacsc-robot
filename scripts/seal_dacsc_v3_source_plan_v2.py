"""Fixed material pool revision; preserves the sealed v1 and all old draws."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'docs/data/dacsc_v3_source_plan_v1'
OUT=ROOT/'docs/data/dacsc_v3_source_plan_v2'
FAMILIES=('fourier','stripes','checker','gradient','fractal','wood')
SCOPES=('table-only','wall-only','table+wall')
STEPS=tuple(range(0,67,6))


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,x):path.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def material_seed(task,init,frame,family,surface):
    if surface not in ('table','wall') or family not in FAMILIES:raise ValueError('unknown material key')
    key=f'dacsc-v3-material-v2|20261205|{task}|{init}|{frame}|{family}|{surface}'
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'big') & ((1<<63)-1)


def revised_rows():
    old=json.loads((OLD/'planned_draws.json').read_text()); rows=[]
    for before in old:
        r={k:v for k,v in before.items() if k!='material_spec_seed'}
        for mode,init in (('single',r['single_init']),('multi',r['multi_init'])):
            r[mode+'_material_seeds']={surface:material_seed(r['task'],init,r['frame'],r['family'],surface)
                                      for surface in ('table','wall')}
        rows.append(r)
    return rows


def cache_key(row,arm):
    mode='multi' if arm=='A11' else 'single';init=row[mode+'_init']
    return row['task'],init,row['frame'],row['family'],row['scope'],'2d' if arm=='A00' else '3d'


def audit(rows):
    assert len(rows)==6420
    old=json.loads((OLD/'planned_draws.json').read_text())
    assert [r['noise_seed'] for r in rows]==[r['noise_seed'] for r in old]
    keys={cache_key(r,a) for r in rows for a in ('A00','A10','A11')}
    material_count=Counter();consistent={}
    for r in rows:
        for mode in ('single','multi'):
            for surface in ('table','wall'):
                k=(r['task'],r[mode+'_init'],r['frame'],r['family'],surface)
                v=r[mode+'_material_seeds'][surface]
                if k in consistent:assert consistent[k]==v
                consistent[k]=v;material_count[k]+=1
        if r['single_init']==r['multi_init']:assert r['single_material_seeds']==r['multi_material_seeds']
    assert max(material_count.values())>1
    # Combined scope cannot silently introduce a new table material.
    assert material_seed(0,0,0,'wood','table')!=material_seed(0,0,0,'wood','wall')
    allpool={(t,i,f,fam,scope,mode) for t in range(10) for i in range(3) for f in range(12)
             for fam in FAMILIES for scope in SCOPES for mode in ('2d','3d')}
    assert keys<=allpool
    assert len(allpool)+360==13320 and len(keys)+360<=9000
    counts=Counter(k[-1] for k in keys)
    return dict(status='PASS',draws=len(rows),distinct_requested_shift_inputs=len(keys),
        requested_2d=counts['2d'],requested_3d=counts['3d'],clean_source_upper_bound=360,
        requested_input_upper_bound=len(keys)+360,complete_grid_input_upper_bound=13320,
        material_keys=len(consistent),repeated_material_keys=sum(n>1 for n in material_count.values()),
        material_seeds_reused_per_state_family_surface=True,noise_prefix_v1_preserved=True,
        per_surface_seeds_distinct=True,same_surface_shared_across_scopes=True,
        features_grid_bytes_upper_bound=13320*2*64*960*2)


def main(verify=False):
    if not verify:
        assert not OUT.exists(),'never overwrite a sealed revision'
        OUT.mkdir(parents=True)
        rows=revised_rows();write(OUT/'planned_draws.json',rows);write(OUT/'fixed_pool_audit.json',audit(rows))
        config=dict(status='DESIGN_SEALED_PENDING_C0',parent_seal_sha256=sha(OLD/'protocol_seal.json'),
          candidate_train_inits=[0,1,2],candidate_source_validation_init=3,tasks=list(range(10)),sample_steps=list(STEPS),
          geometry=dict(offset_m=.015,penetration_tolerance_m=.0001,rule='physics-only before any VLA outputs',
            minimum_valid_pairs=24,minimum_tasks=8,minimum_per_axis_sign=4,
            invalid_rows_retained=True,denominator='sealed physical VALID subset, never reselected by action response'),
          planned_draws_sha256=sha(OUT/'planned_draws.json'),pool_audit_sha256=sha(OUT/'fixed_pool_audit.json'),
          code_sha256={name:sha(ROOT/name) for name in ('scripts/seal_dacsc_v3_source_plan_v2.py','docs/DACSC_V3_SOURCE_PROTOCOL_V2.md')},
          no_training_until_all_c0_pass=True)
        write(OUT/'protocol_seal.json',config)
    seal=json.loads((OUT/'protocol_seal.json').read_text())
    assert sha(OLD/'protocol_seal.json')==seal['parent_seal_sha256']
    for p,h in seal['code_sha256'].items():assert sha(ROOT/p)==h,p
    assert sha(OUT/'planned_draws.json')==seal['planned_draws_sha256']
    assert sha(OUT/'fixed_pool_audit.json')==seal['pool_audit_sha256']
    rows=json.loads((OUT/'planned_draws.json').read_text());assert rows==revised_rows()
    result=audit(rows);assert result==json.loads((OUT/'fixed_pool_audit.json').read_text())
    print(json.dumps(dict(**result,seal_sha256=sha(OUT/'protocol_seal.json')),ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');a=p.parse_args();main(a.verify)
