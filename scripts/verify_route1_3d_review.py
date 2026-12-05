"""Independent metadata audit; never promotes render failure to experimental PASS."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'docs/data/dacsc_route1_3d_v1'
REVIEW=DATA/'review'


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def distance(a,b):return math.hypot(a[0]-b[0],a[1]-b[1])


def main():
    expected=read(REVIEW/'review_sha256.json')
    for name,h in expected.items():assert sha(REVIEW/name)==h,name
    render=read(REVIEW/'render_seal.json');fenced=read(REVIEW/'render_seal_fenced.json')
    assert sha(ROOT/'dacsc/dacsc_channel_bridge.py')==render['channel_module_sha256']
    assert sha(ROOT/'dacsc/route1_priors.py')==render['source_prior_code_sha256']
    assert sha(ROOT/'scripts/route1_3d_render.py')==render['script_sha256']
    assert sha(ROOT/'scripts/route1_3d_render_fenced.py')==fenced['script_sha256']
    protocol=read(REVIEW/'protocol_seal.json')
    assert sha(ROOT/'docs/DACSC_ROUTE1_3D_V1_PROTOCOL.md')==protocol['protocol_sha256']
    assert sha(ROOT/'scripts/route1_3d_c0.py')==protocol['script_sha256']
    allgeo=[];selections=[]
    for task in range(10):
        p=REVIEW/'c0'/f'task{task}';ref=read(p/'source_reference.json');rows=read(p/'candidates.json')['rows']
        assert len(ref['train_xy'])==12 and len(rows)==19 and {r['init'] for r in rows}==set(range(1,20))
        assert ref['old32_source_physics_verified']
        for row in rows:
            d=min(distance(row['target_position'],x) for x in ref['train_xy'])
            assert abs(d-row['distance_to_train_m'])<1e-12
            reasons=[]
            if row['state_sha256'] in ref['train_state_sha256']:reasons.append('duplicate_training_integration_state')
            if not row['supports']:reasons.append('no_upward_support')
            if any(x<-.0001 for x in row['contacts'].values()):reasons.append('penetration_gt_0.1mm')
            if d<.005:reasons.append('distance_to_train_lt_5mm')
            assert reasons==row['reasons'] and row['status']==('QUALIFIED' if not reasons else 'EXCLUDED')
        eligible=[r for r in rows if r['status']=='QUALIFIED'];choice=sorted(eligible,key=lambda r:(-r['distance_to_train_m'],r['init']))[0]
        selected=read(p/'selection.json');assert selected['chosen']==choice;selections.append((task,choice['init']))
        for row in read(p/'geometry.json')['rows']:
            assert row['init']==choice['init'];expectedpos=choice['target_position'].copy();expectedpos[row['axis']]+=row['offset_m']
            assert all(abs(a-b)<1e-9 for a,b in zip(expectedpos,row['target_position']))
            base=row['base_contacts'];ct=row['contacts'];bs=row['base_supports'];sp=row['supports'];reasons=[]
            if not bs or not sp:reasons.append('no_upward_support_contact')
            if bs!=sp:reasons.append('support_identity_changed')
            if set(base)!=set(ct):reasons.append('contact_identity_changed')
            if any(v<-.0001 for v in ct.values()):reasons.append('absolute_penetration_gt_0.1mm')
            if any(ct[k]<base[k]-.0001 for k in set(ct)&set(base)):reasons.append('penetration_worsened_gt_0.1mm')
            d=min(distance(row['target_position'],x) for x in ref['train_xy']);assert abs(d-row['distance_train_m'])<1e-12
            old=min(distance(row['target_position'],x) for x in ref['old32_xy']) if ref['old32_xy'] else None
            assert old==row['distance_old32_m'] or (old is not None and abs(old-row['distance_old32_m'])<1e-12)
            if d<.005:reasons.append('endpoint_to_train_lt_5mm')
            if old is not None and old<.002:reasons.append('endpoint_to_old32_lt_2mm')
            assert reasons==row['reasons'] and row['status']==('EXCLUDED' if reasons else 'VALID')
            allgeo.append(row)
    valid=[r for r in allgeo if r['status']=='VALID'];tasks=sorted({r['task'] for r in valid})
    assert len(allgeo)==40 and len(valid)==29 and tasks==[1,2,3,4,6,7,8,9]
    rows=read(DATA/'planned_draws.json');assert len(rows)==6420
    assert set(Counter(r['family'] for r in rows).values())=={1070}
    assert set(Counter(r['scope'] for r in rows).values())=={2140}
    assert set(Counter(r['task'] for r in rows).values())=={642}
    assert set(Counter((r['task'],r['frame']) for r in rows).values())=={53,54}
    old=read(ROOT/'docs/data/dacsc_v3_source_plan_v1/planned_draws.json')
    assert [r['noise_seed'] for r in rows]==[r['noise_seed'] for r in old]
    for r in rows:assert r['material_seeds']['table']!=r['material_seeds']['wall']
    stopped=read(REVIEW/'render_stop_receipt.json');assert stopped['status']=='STOP_RENDER_GUARD'
    assert stopped['training_updates']==0 and not stopped['model_weights_loaded'] and not stopped['source_priors_fitted']
    pixels=read(REVIEW/'pixel_failures.json');assert {(p['task'],p['frame']) for p in pixels}=={(2,3),(7,5)}
    assert len(pixels)==6 and max(abs(a-b) for p in pixels for a,b in zip(p['rgb_before'],p['rgb_after']))==1
    channel=(REVIEW/'route1_channel_unit.log').read_text();prior=(REVIEW/'route1_prior_unit.log').read_text()
    assert 'Ran 5 tests' in channel and '\nOK' in channel and 'Ran 3 tests' in prior and '\nOK' in prior
    result=dict(status='AUDIT_PASS_EXPERIMENT_STOP_RENDER_GUARD',scope='delivered hashes and numerical metadata; not independent GL replay',
        source_tasks_scanned=10,candidate_initial_states=190,selected_inits=selections,valid_pairs=len(valid),valid_tasks=tasks,
        material_pool_upper_bound=2280,planned_draws=6420,planned_updates=810,noise_sequence_preserved=True,
        channel_unit_tests=5,prior_unit_tests=3,math_tests_use_synthetic_priors_not_fitted_source_priors=True,
        fenced_failure_pixels=6,maximum_rgb_difference=1,model_weights_loaded=False,source_priors_fitted=False,
        training_updates=0,action_evaluations=0,audit_script_sha256=sha(Path(__file__)))
    (DATA/'independent_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':main()
