"""Independent stdlib-only evidence/count checks; STOP entries remain STOP."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'docs/data'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def distance(a,b):return math.hypot(a[0]-b[0],a[1]-b[1])


def hashes(folder):
    expected=read(folder/'artifact_sha256.json');checked=0;remote_only=[]
    for name,h in expected.items():
        p=folder/name
        if p.exists():assert sha(p)==h,(name,'hash mismatch');checked+=1
        else:remote_only.append(name)
    return dict(checked=checked,remote_only=remote_only)


def contacts_from_details(details):
    contacts={};supports=set()
    for r in details:
        k=r['other_geom'];contacts[k]=min(contacts.get(k,1.),r['distance_m'])
        if r['normal_toward_target'][2]>.5:supports.add(k)
    return contacts,sorted(supports)


def classify(row):
    base,bs=contacts_from_details(row['base_contact_details']);now,ns=contacts_from_details(row['contact_details'])
    assert base==row['base_contacts'] and bs==row['base_supports']
    assert now==row['contacts'] and ns==row['supports']
    reasons=[]
    if not bs or not ns:reasons.append('no_upward_support_contact')
    if bs!=ns:reasons.append('support_identity_changed')
    if set(base)!=set(now):reasons.append('contact_identity_changed')
    if any(x<-.0001 for x in now.values()):reasons.append('absolute_penetration_gt_0.1mm')
    if any(now[k]<base[k]-.0001 for k in set(now)&set(base)):reasons.append('penetration_worsened_gt_0.1mm')
    assert reasons==row['reasons']
    assert row['status']==('EXCLUDED' if reasons else 'VALID')


def main():
    old=DATA/'dacsc_v3_c0_v2';fixed=DATA/'dacsc_v3_c0_v2_support_repair';iso=DATA/'dacsc_v3_nonzero_v2_isolated'
    hchecks=dict(initial=hashes(old),support_repair=hashes(fixed))
    assert sha(old/'attempt_initial_code.py')==read(old/'manifest.json')['script_sha256']
    m=read(fixed/'manifest.json')
    assert sha(ROOT/'scripts/repair_dacsc_v3_c0_support.py')==m['script_sha256']
    assert sha(ROOT/'scripts/preflight_dacsc_v3_c0.py')==m['corrected_c0_script_sha256']
    assert sha(old/'source_catalog.json')==m['parent_catalog_sha256']
    assert sha(old/'manifest.json')==m['parent_manifest_sha256']
    geo=read(fixed/'geometry_subset.json');assert len(geo['rows'])==40
    for r in geo['rows']:classify(r)
    valid=[r for r in geo['rows'] if r['status']=='VALID'];assert len(valid)==geo['valid']==29
    assert len({r['task'] for r in valid})==9 and 5 not in {r['task'] for r in valid}
    catalog=read(old/'source_catalog.json')['rows'];assert len(catalog)==40
    initial_fail=[]
    for task in range(10):
        rr=[r for r in catalog if r['task']==task];val=next(r for r in rr if r['init_index']==3)
        for train in [r for r in rr if r['init_index']<3]:
            d=distance(val['target_position'],train['target_position'])
            if d<.005:initial_fail.append(dict(task=task,train_init=train['init_index'],distance_m=d))
    assert {(r['task'],r['train_init']) for r in initial_fail}=={(2,2),(8,1)}
    da=read(fixed/'distance_audit.json');endpoint_fail=[];old_fail=[]
    oldgeo=read(DATA/'soh_pair_ablation_v1/final/evaluation/manifest.json')['geometry']
    for r in da['geometry_endpoints']:
        g=next(g for g in valid if (g['task'],g['axis'],g['offset_m'])==(r['task'],r['axis'],r['offset_m']))
        fits=[x for x in catalog if x['task']==r['task'] and x['init_index']<3]
        d=min(distance(g['target_position'],x['target_position']) for x in fits)
        assert abs(d-r['minimum_train_initial_xy_m'])<1e-12
        if d<.005:endpoint_fail.append(r)
        base=next(x for x in fits if x['init_index']==0)['target_position']
        candidates=[]
        for item in oldgeo:
            if item['task']!=r['task']:continue
            position=base.copy();position[item['axis']]+=item['offset'];candidates.append(distance(g['target_position'],position))
        if candidates:
            od=min(candidates);assert abs(od-r['minimum_old32_reconstructed_xy_m'])<1e-12
            if od<.002:old_fail.append(r)
    assert len(endpoint_fail)==4 and len(old_fail)==1
    aggregate=read(iso/'aggregate.json');assert aggregate['status']=='PASS_SOURCE_INIT0_NONZERO_ONLY'
    restore=0;orient=0;noops=0
    for task in range(10):
        folder=iso/f'task{task}';hashes(folder)
        manifest=read(folder/'manifest.json');assert sha(ROOT/'scripts/preflight_dacsc_v3_nonzero.py')==manifest['script_sha256']
        for name,h in manifest['dependencies'].items():assert sha(ROOT/name)==h,name
        rows=read(folder/f'task{task}.json')['rows'];assert len(rows)==6
        for r in rows:
            assert r['frame'] in (1,11) and r['step']==r['frame']*6
            assert r['camera_exposures_equal'] and r['integration_and_derived_restore']
            for v in r['views']:
                assert v['restored'] and v['actor_orientation_pass'];restore+=1
                if r['scope']=='table-only':orient+=1
                if v['visible_target_pixels']==0:
                    assert v['two_d_no_effect'] and v['two_d_changed']==0;noops+=1
    assert restore==aggregate['view_restore_checks']==120 and orient==aggregate['source_pixel_orientation_checks']==40
    plan=DATA/'dacsc_v3_source_plan_v2';pool=read(plan/'fixed_pool_audit.json');draws=read(plan/'planned_draws.json')
    key_values={};allvalues=set()
    for r in draws:
        for mode in ('single','multi'):
            assert r[mode+'_material_seeds']['table']!=r[mode+'_material_seeds']['wall']
            for surface,v in r[mode+'_material_seeds'].items():
                key=(r['task'],r[mode+'_init'],r['frame'],r['family'],surface)
                if key in key_values:assert key_values[key]==v
                key_values[key]=v;allvalues.add(v)
    assert len(allvalues)==len(key_values)==pool['material_keys']
    summary=read(fixed/'summary.json');assert summary['status']=='STOP_C0' and not summary['automatic_training_admitted']
    result=dict(status='AUDIT_PASS_EXPERIMENT_STOP_C0',scope='local delivered hashes; raw contact records and geometry/distance statistics; not independent simulator replay',
        initial_failed_attempt_preserved=True,source_initial_states=40,physical_candidates=40,valid_geometry_pairs=29,
        initial_distance_failures=initial_fail,geometry_endpoint_distance_failures=endpoint_fail,
        old32_reconstructed_proximity_failures=old_fail,nonzero_restore_checks=restore,pixel_orientation_checks=orient,
        empty_surface_noop_view_cases=noops,fixed_pool_input_upper_bound=pool['requested_input_upper_bound'],
        policy_outputs=0,training_updates=0,automatic_training_admitted=False,
        audit_script_sha256=sha(__file__),hash_checks=hchecks,
        authoritative_geometry_sha256=sha(fixed/'geometry_subset.json'),authoritative_summary_sha256=sha(fixed/'summary.json'))
    out=DATA/'dacsc_v3_c0_final_v2';out.mkdir(exist_ok=True)
    (out/'independent_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('hash_checks','geometry_endpoint_distance_failures','old32_reconstructed_proximity_failures')}))

if __name__=='__main__':main()
