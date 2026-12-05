"""Replay only the misclassified support check; retain the initial C0 attempt."""
import json
from pathlib import Path
import time
import numpy as np
import preflight_dacsc_v3_c0 as c0

ROOT=c0.ROOT
PARENT=ROOT/'runs/dacsc_v3_c0_v2'
OUT=ROOT/'runs/dacsc_v3_c0_v2_support_repair'


def detailed_contacts(sim,body):
    rows=[];m=sim.model
    for contact in sim.data.contact[:sim.data.ncon]:
        i,j=int(contact.geom1),int(contact.geom2);bi,bj=int(m.geom_bodyid[i]),int(m.geom_bodyid[j])
        if body not in (bi,bj):continue
        other=j if bi==body else i
        toward=np.asarray(contact.frame[:3])*(-1 if bi==body else 1)
        rows.append(dict(other_geom=m.geom_id2name(other) or str(other),distance_m=float(contact.dist),
            normal_toward_target=toward.tolist(),contact_position=np.asarray(contact.pos).tolist()))
    return rows


def main():
    from phase3_smolvla_common import setup_case
    from capture_bridge_source_v2 import renderer_guard
    assert not OUT.exists(),'preserve repair evidence'
    OUT.mkdir(parents=True);start_time=time.monotonic()
    previous=json.loads((PARENT/'manifest.json').read_text())
    assert c0.sha(PARENT/'attempt_initial_code.py')==previous['script_sha256']
    for name,h in json.loads((PARENT/'artifact_sha256.json').read_text()).items():assert c0.sha(PARENT/name)==h,name
    catalog=json.loads((PARENT/'source_catalog.json').read_text())['rows'];assert len(catalog)==40
    c0.write(OUT/'manifest.json',dict(script_sha256=c0.sha(__file__),corrected_c0_script_sha256=c0.sha(ROOT/'scripts/preflight_dacsc_v3_c0.py'),
        parent_manifest_sha256=c0.sha(PARENT/'manifest.json'),parent_catalog_sha256=c0.sha(PARENT/'source_catalog.json'),
        thresholds_unchanged=True,repair='remove invalid assumption that target body origin must be above support contacts',
        no_policy_outputs=True,no_new_rollouts=True))
    candidates=[]
    for task in range(10):
        suite,_,_=setup_case(task,3)
        try:
            renderer_guard();sim=suite._env.sim;m=sim.model;obj=suite._env.env.objects_dict['akita_black_bowl_1']
            body=m.body_name2id(obj.root_body);qstart,qend=m.get_joint_qpos_addr(obj.joints[0]);assert qend-qstart==7
            with np.load(PARENT/f'task{task}_init3_physical.npz') as original:
                saved=original['integration_state'];sim.set_state_from_flattened(saved);sim.forward()
                np.testing.assert_array_equal(sim.get_state().flatten(),saved)
                np.testing.assert_array_equal(sim.data.body_xpos,original['body_xpos'])
                pos=sim.data.body_xpos[body].copy();qbase=sim.data.qpos.copy()
            base,bs=c0.contacts(sim,body);base_details=detailed_contacts(sim,body)
            for axis in (0,1):
                for offset in (-.015,.015):
                    sim.set_state_from_flattened(saved);sim.data.qpos[qstart+axis]+=offset;sim.forward()
                    q=sim.data.qpos.copy();q[qstart+axis]-=offset
                    np.testing.assert_allclose(q,qbase,atol=1e-12,rtol=0)
                    np.testing.assert_array_equal(sim.get_state().flatten()[1+m.nq:],saved[1+m.nq:])
                    expected=np.zeros(3);expected[axis]=offset
                    np.testing.assert_allclose(sim.data.body_xpos[body]-pos,expected,atol=1e-9,rtol=0)
                    ct,cs=c0.contacts(sim,body);reasons=c0.classify(base,bs,ct,cs)
                    row=dict(task=task,axis=axis,offset_m=offset,status='VALID' if not reasons else 'EXCLUDED',reasons=reasons,
                        base_contacts=base,base_supports=bs,base_contact_details=base_details,contacts=ct,supports=cs,
                        contact_details=detailed_contacts(sim,body),target_position=sim.data.body_xpos[body].tolist(),
                        target_body_origin=sim.data.body_xpos[body].tolist(),target_com=sim.data.xipos[body].tolist(),
                        state_sha256=c0.ah(sim.get_state().flatten()))
                    candidates.append(row)
        finally:suite.close()
        c0.write(OUT/'geometry_partial.json',dict(rows=candidates));print('C0_SUPPORT_REPLAY_COMPLETE',task,flush=True)
    valid=[r for r in candidates if r['status']=='VALID'];tasks=sorted({r['task'] for r in valid})
    counts={f'{a}_{s}':sum(r['axis']==a and (1 if r['offset_m']>0 else -1)==s for r in valid) for a in (0,1) for s in (-1,1)}
    geom_pass=len(valid)>=24 and len(tasks)>=8 and min(counts.values())>=4
    c0.write(OUT/'geometry_subset.json',dict(status='PASS' if geom_pass else 'FAIL_PHYSICAL_COVERAGE',planned=40,valid=len(valid),
        excluded=40-len(valid),valid_tasks=tasks,axis_sign_counts=counts,rows=candidates,
        subset_decided_without_policy_outputs=True,thresholds_unchanged=True))
    distances=json.loads((PARENT/'distance_audit.json').read_text())
    initial_pass=all(r['pass_initial_xy'] for r in distances['rows'])
    oldmeta=json.loads((ROOT/'runs/soh_pair_ablation_v1/evaluation/manifest.json').read_text())
    endpoint_distances=[]
    for g in valid:
        t=g['task'];fit=[r for r in catalog if r['task']==t and r['init_index']<3]
        ds=[float(np.linalg.norm(np.array(g['target_position'][:2])-np.array(r['target_position'][:2]))) for r in fit]
        base0=np.array(next(r for r in fit if r['init_index']==0)['target_position'])
        oldpositions=[base0+np.eye(3)[int(x['axis'])]*float(x['offset']) for x in oldmeta['geometry'] if int(x['task'])==t]
        oldds=[float(np.linalg.norm(np.array(g['target_position'][:2])-p[:2])) for p in oldpositions]
        endpoint_distances.append(dict(task=t,axis=g['axis'],offset_m=g['offset_m'],minimum_train_initial_xy_m=min(ds),
            minimum_old32_reconstructed_xy_m=min(oldds) if oldds else None))
    endpoint_pass=all(x['minimum_train_initial_xy_m']>=.005 for x in endpoint_distances)
    old_pass=all(x['minimum_old32_reconstructed_xy_m'] is None or x['minimum_old32_reconstructed_xy_m']>=.002 for x in endpoint_distances)
    c0.write(OUT/'distance_audit.json',dict(status='PASS' if initial_pass and endpoint_pass and old_pass else 'FAIL_DISTANCE',
        initial_validation_rows=distances['rows'],geometry_endpoints=endpoint_distances,
        old32_positions_reconstructed_not_archived_proof=True,global_history_independence_not_certified=True))
    checks=dict(physical_geometry_subset=geom_pass,initial_validation_xy=initial_pass,geometry_endpoint_vs_train_initial=endpoint_pass,
                old32_reconstructed_endpoints=old_pass)
    c0.write(OUT/'summary.json',dict(status='PASS_PHASE1_ONLY' if all(checks.values()) else 'STOP_C0',checks=checks,
        physical_candidates=40,valid_geometry_pairs=len(valid),valid_tasks=tasks,source_initial_states=40,
        no_policy_outputs=True,training_updates=0,new_rollouts=0,automatic_training_admitted=False,
        seconds=time.monotonic()-start_time,further_gates_pending=['nonzero-frame orientation/restoration','source trajectory length','native cache preflight']))
    c0.write(OUT/'artifact_sha256.json',{p.name:c0.sha(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name!='artifact_sha256.json'})
    print((OUT/'summary.json').read_text(),flush=True)

if __name__=='__main__':main()
