"""P1: add policy seeds 1 and 2 to the frozen Spatial9 confirmation.

Reuses the sealed v3 manifest and preflight; no retraining, refitting, or
condition changes.  Each (seed, case) is a paired Frozen/SOH episode.
"""
from __future__ import annotations
import argparse, hashlib, json, shutil
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import phase4_soh_spatial9_confirmation_v3 as v3
import phase4_smolvla_actmad as runtime
from phase3_smolvla_common import load_actor, reference_for, sha

ROOT=Path('/hy-tmp/patch-diag'); OUT=ROOT/'runs/soh_spatial9_multiseed_v1'; BASE=v3.OUT
SEEDS=(1,2); SEED0=0
read=v3.read; write=v3.write

def setup_out():
    OUT.mkdir(parents=True,exist_ok=True)
    v3.OUT=OUT
    for name in ('manifest.json','submitted_code_receipt.json','preflight.json'):
        src=BASE/name; dst=OUT/name
        if not dst.exists():
            assert src.exists(),src; shutil.copy2(src,dst)

def lock():
    setup_out(); return v3.lock()

def preflight():
    setup_out(); m=lock()
    assert m['protocol']['pairs']==135 and m['protocol']['excluded_task']==3
    assert m['historical_qualification']['zero_historical_exposure_claim'] is False
    v3.preflight()
    p=read(OUT/'preflight.json'); assert p['status']=='PASS'
    write(OUT/'multiseed_preflight.json',dict(status='PASS',seeds=[0,1,2],new_seeds=[1,2],
        manifest_sha256=sha(OUT/'manifest.json'),base_preflight_sha256=sha(OUT/'preflight.json'),
        scope='Reuses v3 sealed target-independent preflight; seeds only change policy RNG.'))

def worker(shard,workers,seed):
    assert seed in SEEDS
    setup_out(); m=lock(); pre=read(OUT/'preflight.json'); assert pre['status']=='PASS'
    actor=load_actor(); soh=v3.source.load_soh(v3.SOH).requires_grad_(False)
    bh=runtime.param_hash(actor._model); sh=v3.module_hash(soh)
    assert bh==pre['base_model_sha256'] and sh==pre['soh_module_sha256']
    bv=v3.versions(actor._model,include_buffers=False); sv=v3.versions(soh)
    native=v3.CallAudit(actor)
    fps=read(v3.AUDIT/'initial_state_fingerprints.json'); states={(r['task_id'],r['init_index']):r for r in fps['states']}; assets={r['task_id']:r for r in fps['assets']}; gates=read(ROOT/v3.ASSETS['source_gate'][0])['tasks']
    original_setup=v3.shift.setup; latest={}
    def setup(c):
        suite,spec,raw=original_setup(c)
        try:
            assert c['task_id'] in v3.TASKS and 10<=c['init_index']<=19
            meta=suite._spec_index[spec.episode_id]; assert sha(meta['bddl_file'])==assets[c['task_id']]['bddl_sha256']
            assert meta['language']==c['language'] and not v3.re.search(r'\d',meta['language'])
            val=meta['init_state']; a=np.ascontiguousarray(val.detach().cpu().numpy() if torch.is_tensor(val) else np.asarray(val))
            assert hashlib.sha256(a.tobytes()).hexdigest()==states[(c['task_id'],c['init_index'])]['native_sha256']
            latest['renderer']=v3.renderer(suite,raw); return suite,spec,raw
        except BaseException:
            suite.close(); raise
    dest=OUT/'pairs'; dest.mkdir(exist_ok=True)
    # runtime.rollout hard-codes seed_torch(0); wrapper preserves the paired RNG
    # protocol while selecting the requested policy seed.
    original_seed=v3.runtime.seed_torch
    v3.runtime.seed_torch=lambda _unused: original_seed(seed)
    try:
        with patch.object(v3.shift,'setup',setup):
            for idx,c in enumerate(m['cases']):
                if idx%workers!=shard: continue
                p=dest/(f's{seed}_'+c['id']+'.json')
                if p.exists():
                    saved=read(p); assert saved['seed']==seed and saved['case']==c and saved['manifest_sha256']==sha(OUT/'manifest.json'); v3.pair_check(saved); continue
                rows={}; cache={}; order=v3.ARMS if idx%2==0 else v3.ARMS[::-1]
                refs=reference_for(v3.source.CALIB,c['task_id']); tau=gates[str(c['task_id'])]['threshold']
                for arm in order:
                    native.context=dict(case=c,arm=arm); before=len(native.records)
                    row=runtime.rollout(actor,c,arm,refs,tau,soh,cache)
                    calls=native.records[before:]; assert len(calls)==row['steps']
                    for frame,count in zip(row['trace'],calls): frame['native_call_counts']=count
                    assert bh==runtime.param_hash(actor._model) and sh==v3.module_hash(soh) and bv==v3.versions(actor._model,include_buffers=False) and sv==v3.versions(soh)
                    row.update(renderer=dict(latest['renderer']),weights_frozen_and_versions_unchanged=True,policy_seed=seed); rows[arm]=row
                    print('ARM_DONE',seed,c['id'],arm,row['success'],row['steps'],flush=True)
                r=dict(seed=seed,case=c,arms=rows,order=list(order),manifest_sha256=sha(OUT/'manifest.json'),checkpoint_sha256=m['assets']['soh']['sha256'],base_model_sha256=bh,soh_module_sha256=sh,historical_zero_exposure_claim=False)
                r['pairing']=v3.pair_check(r); write(p,r); print('PAIR_DONE',seed,c['id'],flush=True)
    finally:
        v3.runtime.seed_torch=original_seed; native.close()

def all_rows():
    rows=[]
    for seed in (0,1,2):
        d=BASE/'pairs' if seed==0 else OUT/'pairs'; fs=sorted(d.glob(('*.json' if seed==0 else f's{seed}_*.json')))
        if seed!=0: fs=[p for p in fs if p.name.startswith(f's{seed}_')]
        rr=[read(p) for p in fs]; assert len(rr)==135,(seed,len(rr)); rows+=rr
    keys=[(r['seed'],r['case']['id']) for r in rows]; assert len(keys)==len(set(keys))==405
    return rows

def tables(rows,total='Total405',clean='Clean135',sensor='Sensor270'):
    from analyze_phase4_closeout_campaign import calc
    groups={total:rows,clean:[r for r in rows if r['case']['group']=='Clean'],sensor:[r for r in rows if r['case']['group']=='Sensor']}
    for fam in ('motion_blur','gaussian_blur','zoom_blur','glass_blur','fog'): groups[fam]=[r for r in rows if r['case']['subgroup']==fam]
    return {g:calc(rr,'soh','frozen') for g,rr in groups.items()}

def report():
    setup_out(); m=lock(); rows=all_rows(); tabs=tables(rows)
    per={s:tables([r for r in rows if r['seed']==s],'Total135','Clean45','Sensor90') for s in (0,1,2)}
    result=dict(experiment_kind='preregistered_paired_confirmation_multiseed_with_incomplete_legacy_source_provenance',
        audit_status='PASS',audit_scope='Raw paired execution and asset integrity only;not historical blindness',
        historical_zero_exposure_audit_status='FAIL',zero_historical_exposure_claim=False,
        historical_qualification=m['historical_qualification'],pairs=405,episodes=810,tables=tabs,per_seed=per,
        manifest_sha256=sha(OUT/'manifest.json'),protocol=m['protocol'],
        raw_sha256={f's{seed}/{p.name}':sha(p) for seed in (0,1,2) for p in ((BASE/'pairs').glob('*.json') if seed==0 else (OUT/'pairs').glob(f's{seed}_*.json'))})
    write(OUT/'summary.json',result)
    lines=['# Spatial9 3-seed preregistered paired confirmation','','Historical zero-exposure: FAIL/not proven. Technical execution audit: PASS. Fixed b4fe weight; 9 tasks; 405 pairs/810 episodes; Frozen vs SOH.','', '| Group | Frozen | SOH | Rescue/harm | Delta pp | Exact p | Task95%CI pp | Gate rate |','|---|---:|---:|---:|---:|---:|---|---:|']
    for g,r in tabs.items():
        lines.append(f"| {g} | {r['reference_success']}/{r['n']} | {r['success']}/{r['n']} | {r['rescued']}/{r['harmed']} | {r['delta_pp']:+.2f} | {r['p']:.6g} | {r['task_cluster95_pp']} | {r['gate']['rate']:.2%} |")
    lines+=['','Per seed:','', '| Seed | Total135 | Clean45 | Sensor90 |','|---|---:|---:|---:|']
    for s in (0,1,2): lines.append(f"| {s} | {per[s]['Total135']['reference_success']}/135 -> {per[s]['Total135']['success']}/135 | {per[s]['Clean45']['reference_success']}/45 -> {per[s]['Clean45']['success']}/45 | {per[s]['Sensor90']['reference_success']}/90 -> {per[s]['Sensor90']['success']}/90 |")
    lines+=['','Task3 excluded; historical source-fit provenance incomplete; three policy seeds (0,1,2) over one pre-registered condition table. Do not call this zero-exposure or full 10-task Spatial.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n'); print('REPORT_COMPLETE',flush=True)

def independent_audit():
    setup_out(); summary=read(OUT/'summary.json'); rows=all_rows(); assert len(rows)==405
    for seed in (0,1,2):
        rr=[r for r in rows if r['seed']==seed]; assert len(rr)==135
        assert sum(r['case']['group']=='Clean' for r in rr)==45 and sum(r['case']['group']=='Sensor' for r in rr)==90
        assert all(r['case']['task_id']!=3 for r in rr)
    assert len({(r['seed'],r['case']['id']) for r in rows})==405
    from analyze_phase4_closeout_campaign import calc,audit
    recomputed=tables(rows)
    for g,r in recomputed.items():
        s=summary['tables'][g]
        for k in ('n','reference_success','success','rescued','harmed','net','delta_pp','p'):
            if isinstance(r[k],float): assert abs(r[k]-s[k])<1e-9,(g,k,r[k],s[k])
            else: assert r[k]==s[k],(g,k,r[k],s[k])
    mech=audit(rows)
    result=dict(status='PASS',scope='mechanical execution plus summary recomputation;not historical blindness',
        pairs=405,episodes=810,seeds=[0,1,2],per_seed_pairs={str(s):135 for s in (0,1,2)},task3_count=0,
        recomputed_tables=list(recomputed),mechanical=mech,manifest_sha256=sha(OUT/'manifest.json'),
        historical_zero_exposure_audit_status='FAIL',zero_historical_exposure_claim=False)
    write(OUT/'independent_audit.json',result)
    summary['audit_sha256']=sha(OUT/'independent_audit.json'); summary['audit_status']='PASS'; write(OUT/'summary.json',summary)
    print('INDEPENDENT_AUDIT_PASS',json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('preflight','worker','report','audit'));p.add_argument('--shard',type=int,default=0);p.add_argument('--workers',type=int,default=3);p.add_argument('--seed',type=int,default=1);a=p.parse_args();torch.set_num_threads(1)
    if a.mode=='worker':worker(a.shard,a.workers,a.seed)
    elif a.mode=='audit':independent_audit()
    else:globals()[a.mode]()
