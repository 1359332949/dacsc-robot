"""C0 phase 1: physics-only source catalog. Never loads or calls a VLA."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/dacsc_v3_c0_v2'
PLAN=ROOT/'docs/data/dacsc_v3_source_plan_v2'


def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for v in iter(lambda:f.read(1024*1024),b''):h.update(v)
    return h.hexdigest()

def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.pending')
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def ah(x):
    a=np.ascontiguousarray(x);return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def contacts(sim,body):
    m=sim.model;result={};supports=set()
    for c in sim.data.contact[:sim.data.ncon]:
        g1,g2=int(c.geom1),int(c.geom2);b1,b2=int(m.geom_bodyid[g1]),int(m.geom_bodyid[g2])
        if body not in (b1,b2):continue
        other=g2 if b1==body else g1;name=m.geom_id2name(other) or str(other)
        result[name]=min(result.get(name,1.),float(c.dist))
        normal=np.asarray(c.frame[:3])*(-1 if b1==body else 1)
        # Body origins need not be centers or lie above contact points.
        if normal[2]>.5:supports.add(name)
    return result,sorted(supports)


def classify(base,bs,now,ns):
    reasons=[]
    if not bs or not ns:reasons.append('no_upward_support_contact')
    if bs!=ns:reasons.append('support_identity_changed')
    if set(base)!=set(now):reasons.append('contact_identity_changed')
    if any(v<-.0001 for v in now.values()):reasons.append('absolute_penetration_gt_0.1mm')
    if any(now[k]<base[k]-.0001 for k in set(now)&set(base)):reasons.append('penetration_worsened_gt_0.1mm')
    return reasons


def main():
    from phase3_smolvla_common import setup_case
    from capture_bridge_source_v2 import renderer_guard
    import mujoco
    assert not OUT.exists(),'preserve previous run'
    OUT.mkdir(parents=True)
    seal=json.loads((PLAN/'protocol_seal.json').read_text())
    assert sha(PLAN/'planned_draws.json')==seal['planned_draws_sha256']
    for p,h in seal['code_sha256'].items():assert sha(ROOT/p)==h,p
    write(OUT/'manifest.json',dict(script_sha256=sha(__file__),plan_seal_sha256=sha(PLAN/'protocol_seal.json'),
        stage='PHYSICS_BEFORE_VLA',mujoco_version=mujoco.__version__,tasks=list(range(10)),init_indices=[0,1,2,3],
        no_policy_loaded=True,no_policy_outputs=True,old32_reference='reconstructed canonical init0 + archived offsets; not archived full-state proof',
        threshold_source_xy_m=.005,offset_m=.015,penetration_tolerance_m=.0001))
    oldmeta=json.loads((ROOT/'runs/soh_pair_ablation_v1/evaluation/manifest.json').read_text())
    geometry_keys={(int(g['task']),int(g['axis']),float(g['offset'])) for g in oldmeta['geometry']}
    assert len(geometry_keys)==32
    catalog=[];geos=[];start_time=time.monotonic()
    for task in range(10):
        for init in range(4):
            suite,_,_=setup_case(task,init)
            try:
                renderer=renderer_guard();sim=suite._env.sim;m=sim.model;env=suite._env.env
                obj=env.objects_dict['akita_black_bowl_1'];body=m.body_name2id(obj.root_body)
                qstart,qend=m.get_joint_qpos_addr(obj.joints[0]);assert qend-qstart==7
                saved=sim.get_state().flatten().copy();exposure_position=sim.data.body_xpos[body].copy()
                sim.forward();assert np.array_equal(saved,sim.get_state().flatten())
                pos=sim.data.body_xpos[body].copy();base,bs=contacts(sim,body)
                mat=[]
                for i in range(m.ngeom):
                    name=m.geom_id2name(i) or ''
                    if name=='table_visual' or name.startswith('wall_'):
                        mid=int(m.geom_matid[i]);mat.append(dict(name=name,material=mid,texture_slots=np.asarray(m.mat_texid[mid]).tolist() if mid>=0 else [],
                            rgba=np.asarray(m.mat_rgba[mid]).tolist() if mid>=0 else None,texrepeat=np.asarray(m.mat_texrepeat[mid]).tolist() if mid>=0 else None))
                row=dict(task=task,init_index=init,source_role='fit' if init<3 else 'validation_relative_to_this_run',
                    initial_state_sha256=ah(saved),canonical_qpos_sha256=ah(sim.data.qpos),
                    target_position=pos.tolist(),native_cached_target_position=exposure_position.tolist(),
                    contacts=base,supports=bs,renderer=renderer,materials=mat)
                catalog.append(row)
                np.savez_compressed(OUT/f'task{task}_init{init}_physical.npz',integration_state=saved,
                    target_position=pos,qpos=sim.data.qpos.copy(),body_xpos=sim.data.body_xpos.copy(),body_xquat=sim.data.body_xquat.copy())
                if init==3:
                    qbase=sim.data.qpos.copy()
                    for axis in (0,1):
                        for offset in (-.015,.015):
                            sim.set_state_from_flattened(saved);sim.data.qpos[qstart+axis]+=offset;sim.forward()
                            q=sim.data.qpos.copy();q[qstart+axis]-=offset
                            np.testing.assert_allclose(q,qbase,atol=1e-12,rtol=0)
                            np.testing.assert_array_equal(sim.data.qvel,saved[1+m.nq:])
                            expected=np.zeros(3);expected[axis]=offset
                            np.testing.assert_allclose(sim.data.body_xpos[body]-pos,expected,atol=1e-9,rtol=0)
                            ct,cs=contacts(sim,body);reasons=classify(base,bs,ct,cs)
                            gr=dict(task=task,axis=axis,offset_m=offset,status='VALID' if not reasons else 'EXCLUDED',reasons=reasons,
                                base_supports=bs,supports=cs,base_contacts=base,contacts=ct,
                                target_position=sim.data.body_xpos[body].tolist(),state_sha256=ah(sim.get_state().flatten()))
                            geos.append(gr)
                    sim.set_state_from_flattened(saved);sim.forward()
            finally:suite.close()
            write(OUT/'catalog_partial.json',dict(rows=catalog));write(OUT/'geometry_partial.json',dict(rows=geos))
            print('C0_PHYSICS_SOURCE_COMPLETE',task,init,flush=True)
    write(OUT/'source_catalog.json',dict(rows=catalog))
    valid=[r for r in geos if r['status']=='VALID'];tasks=sorted({r['task'] for r in valid})
    signs={(axis,sign):int(sum(r['axis']==axis and np.sign(r['offset_m'])==sign for r in valid)) for axis in (0,1) for sign in (-1,1)}
    geom_pass=len(valid)>=24 and len(tasks)>=8 and min(signs.values())>=4
    write(OUT/'geometry_subset.json',dict(status='PASS' if geom_pass else 'FAIL_PHYSICAL_COVERAGE',planned=40,valid=len(valid),
        excluded=40-len(valid),valid_tasks=tasks,axis_sign_counts={f'{a}_{s}':n for (a,s),n in signs.items()},rows=geos,
        subset_decided_without_policy_outputs=True))
    distance_rows=[]
    for task in range(10):
        r=[r for r in catalog if r['task']==task];val=next(x for x in r if x['init_index']==3)
        ds=[dict(train_init=x['init_index'],distance_m=float(np.linalg.norm(np.array(x['target_position'][:2])-np.array(val['target_position'][:2]))),
            full_state_duplicate=x['initial_state_sha256']==val['initial_state_sha256']) for x in r if x['init_index']<3]
        base0=np.array(next(x for x in r if x['init_index']==0)['target_position'])
        old=[base0+np.eye(3)[axis]*offset for t,axis,offset in geometry_keys if t==task]
        geodist=[dict(axis=g['axis'],offset_m=g['offset_m'],minimum_old32_reconstructed_xy_m=min(
            float(np.linalg.norm(np.array(g['target_position'][:2])-x[:2])) for x in old) if old else None)
            for g in valid if g['task']==task]
        distance_rows.append(dict(task=task,validation_vs_train=ds,valid_geometry_vs_old32=geodist,
            pass_initial_xy=all(d['distance_m']>=.005 and not d['full_state_duplicate'] for d in ds)))
    dist_pass=all(r['pass_initial_xy'] for r in distance_rows)
    old_pass=all(g['minimum_old32_reconstructed_xy_m'] is None or g['minimum_old32_reconstructed_xy_m']>=.002 for r in distance_rows for g in r['valid_geometry_vs_old32'])
    # Geometry endpoints must also clear training initial target positions.
    endpoint_rows=[]
    for g in valid:
        ds=[float(np.linalg.norm(np.array(g['target_position'][:2])-np.array(r['target_position'][:2]))) for r in catalog if r['task']==g['task'] and r['init_index']<3]
        endpoint_rows.append(dict(task=g['task'],axis=g['axis'],offset_m=g['offset_m'],minimum_train_initial_xy_m=min(ds)))
    endpoint_pass=all(r['minimum_train_initial_xy_m']>=.005 for r in endpoint_rows)
    write(OUT/'distance_audit.json',dict(status='PASS' if dist_pass and old_pass and endpoint_pass else 'FAIL_DISTANCE',rows=distance_rows,
        geometry_vs_train_initial=endpoint_rows,initial_validation_pass=dist_pass,old32_reconstructed_endpoint_pass=old_pass,
        geometry_endpoint_vs_train_initial_pass=endpoint_pass,
        full_trajectory_distance_not_yet_audited=True,global_blind_state_independence_not_claimed=True))
    checks=dict(physical_geometry_subset=geom_pass,initial_validation_xy=dist_pass,
                old32_reconstructed_endpoints=old_pass,geometry_endpoint_vs_train_initial=endpoint_pass)
    write(OUT/'phase1_summary.json',dict(status='PASS_PHASE1_ONLY' if all(checks.values()) else 'STOP_C0',checks=checks,
        valid_geometry_pairs=len(valid),valid_tasks=tasks,seconds=time.monotonic()-start_time,
        no_policy_loaded=True,no_policy_outputs=True,new_rollouts=0,training_updates=0,
        further_gates_pending=['nonzero-frame orientation/restoration','source trajectory length','full trajectory state exclusion','native cache preflight'],
        automatic_training_admitted=False))
    write(OUT/'artifact_sha256.json',{p.name:sha(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name!='artifact_sha256.json'})
    print((OUT/'phase1_summary.json').read_text(),flush=True)

if __name__=='__main__':main()
