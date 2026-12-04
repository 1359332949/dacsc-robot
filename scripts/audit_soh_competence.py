"""Source-only optical gate separability audit. No policy inference/rollout.

Only the214 hashed init0 batches and same previously accessed50 Dev t0 images.
Reuse archived DeepGate score/actions only after exact historical pixel/state
verification. No gate installation, training, threshold search or blind access.
"""
import argparse,hashlib,json,subprocess,time
from pathlib import Path
import numpy as np
import torch
from roboeval.policies.smolvla import SmolVLAPolicy
import phase3_smolvla_unified_diag as diag
from dacsc.optical_quality import optical_features,fit_loto_quality,deficiency,FEATURES

ROOT=Path('/hy-tmp/patch-diag');OUT=ROOT/'runs/soh_competence_audit_v1'
CACHE=ROOT/'runs/soh_statefix_v1/source_cache';RECEIPT=CACHE.parent/'source_cache_receipt.json'
DEV=ROOT/'runs/phase3_smolvla_unified_diag_v1';PRISM=ROOT/'runs/prism_stage1_v1'
CODE=('dacsc/optical_quality.py','scripts/audit_soh_competence.py','scripts/phase3_smolvla_common.py',
      'scripts/phase3_smolvla_unified_diag.py','scripts/phase3_smolvla_shift.py','dacsc/plus_glass_exact.py')
ASSETS={'runs/soh_statefix_v1/source_cache_receipt.json':'a30d47dc15ddc4a72a5ad59a8e6d561a7c1713bfb9ae5c34ebc1d82d8fb29222',
        'runs/phase3_smolvla_unified_diag_v1/manifest.json':'4004de56f94edae4e2db8468f5fc3d4d80feb5021ce29ce5664925382e896d5f',
        'runs/phase4_soh/soh_v2_ckpt.pt':'b4fe1ac8c4d206fa13f445c93b351682a488170de8ac117fb9c799d7145a8ceb'}
read=lambda p:json.loads(Path(p).read_text())
write=diag.write
sha=diag.base.sha

def framehash(b):
    h=hashlib.sha256()
    for k in sorted(b):
        h.update(k.encode());v=b[k]
        if torch.is_tensor(v):
            h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        else:h.update(str(v).encode())
    return h.hexdigest()


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    for name,digest in ASSETS.items():assert sha(ROOT/name)==digest,name
    submitted=read(OUT/'submitted_code_receipt.json')
    assert submitted['code_sha256']=={p:sha(ROOT/p) for p in CODE}
    cases=read(DEV/'manifest.json')['cases']
    assert len(cases)==50 and all(c['init_index'] in (1,2) for c in cases)
    value=dict(schema='source_optical_competence_candidate_v1',git_commit=submitted['git_commit'],
        code_sha256=submitted['code_sha256'],assets=ASSETS,cases=cases,
        features=list(FEATURES),fixed_rule=dict(gray_coefficients=[.299,.587,.114],
            laplacian='4-neighbor kernel,reflect boundary,population variance',
            contrast='RMS residual from9x9 local mean,reflect boundary',log_floor=1e-12,
            reference='per-view/feature median and IQR;IQR floor1e-6',
            score='mean over both cameras of max(0,max over two features of (source median-log_quality)/IQR)',
            threshold='95th percentile of source9 held folds,each source frame scored using the other8 source tasks',
            deployment='reference fits outer9 source tasks;strict > optical threshold AND unchanged original binocular DeepGate',
            camera_treatment='same definitions;per-camera source references;no camera ratio,domain labels or outcomes'),
        evaluation=dict(primary_sensor_recall='>=18/20',primary_background_false_release='<=2/10',
                        subtypes='all5 families,including fog/glass;always report each4 cases',
                        Lighting_full_trajectory='NA unless preserved per-step pixels/optical measurements exist;no success extrapolation',
                        target_metric_selection=False,threshold_sweep=False,model_training=False,
                        policy_inference=False,new_rollout=False,blind_access=False,
                        offline_action_reuse='Gate? archived SOH action:archived Frozen action;proxy only,not a deployed native-policy test',
                        no_autostart=True),
        source_pool='exact214 cached init0 frames for optical references/threshold;original full-init0 source deep gate retained',
        limitations=['Source-crossfit reference-size8 vs deployment9;empirical quantile,not a target FPR guarantee',
                    'Optical deficiency is only a candidate in-scope proxy;not observed adaptation benefit',
                    't0 Lighting already rejected by old DeepGate;cannot establish improved temporal safety',
                    'Source pose/texture/exposure variation can confound absolute optical quality',
                    'Threshold constants and metric design are newly declared Dev-stage choices,not independent validation'])
    if (OUT/'technical_revision.json').exists():value['technical_revision_sha256']=sha(OUT/'technical_revision.json')
    dest=OUT/'manifest.json'
    if dest.exists():assert read(dest)==json.loads(json.dumps(value))
    else:write(dest,value)
    return value


def lock():
    m=read(OUT/'manifest.json')
    for p,h in m['code_sha256'].items():assert sha(ROOT/p)==h,p
    for p,h in m['assets'].items():assert sha(ROOT/p)==h,p
    return m


def source_fit():
    lock();receipts=read(RECEIPT)['tasks'];raw={};details=[]
    assert len(receipts)==10 and sum(r['n'] for r in receipts)==214
    for t,r in enumerate(receipts):
        p=CACHE/f'task{t}.pt';assert r['task']==t and r['init_index']==0 and sha(p)==r['cache_sha256']
        z=torch.load(p,map_location='cpu',weights_only=False)
        assert [framehash(b) for b in z['batches']]==r['frame_sha256']
        ff=[]
        for i,b in enumerate(z['batches']):
            x=torch.cat([b[k].cpu() for k in ('observation.images.image','observation.images.image2')])
            f=optical_features(x);ff.append(f)
            details.append(dict(task=t,frame=i,frame_sha256=r['frame_sha256'][i],features=f.tolist()))
        raw[t]=torch.stack(ff)
    fitted=fit_loto_quality(raw);serial={}
    for t,v in fitted.items():serial[str(t)]={k:x.tolist() if torch.is_tensor(x) else x for k,x in v.items()}
    write(OUT/'source_features.json',dict(total=214,features=list(FEATURES),rows=details))
    write(OUT/'source_fit.json',serial)
    return fitted


def renderer():
    from OpenGL.GL import glGetString,GL_VENDOR,GL_RENDERER
    d=dict(vendor=glGetString(GL_VENDOR).decode(),renderer=glGetString(GL_RENDERER).decode())
    assert d['vendor']=='NVIDIA Corporation' and 'RTX 3090' in d['renderer'] and 'Mesa' not in d['renderer'],d
    return d


def run():
    m=lock();fitted=source_fit()
    funcs=dict(diag.base.corruption_functions(),glass_blur=diag.glass_blur_exact)
    for i,c in enumerate(m['cases']):
        dest=OUT/'cases'/(c['id']+'.json')
        if dest.exists():continue
        suite,_,raw=diag.base.setup(c)
        try:
            render=renderer();obs=diag.base.perturb(raw,c,0,funcs)
            oldbase=diag.SEV3 if c['group']=='Sensor' else diag.OLD
            old=read(oldbase/'pairs'/(c['id']+'_frozen.json'))
            assert diag.base.snapshot(suite,raw)==old['start'],(c['id'],'physical/raw mismatch')
            assert diag.base.snapshot(suite,obs)==old['observed_start'],(c['id'],'historical pixels mismatch')
            images=torch.stack([torch.from_numpy(SmolVLAPolicy._prep_image(obs[k]).astype(np.float32)/255.0).permute(2,0,1) for k in diag.base.KEYS])
            f=optical_features(images);fit=fitted[c['task_id']]
            score,deficits=deficiency(f,(fit['median'],fit['scale']))
            optical=bool(score>fit['threshold'])
            history=read(DEV/'cases'/(c['id']+'.json'))
            deep=bool(history['gate']['score']>history['gate']['threshold']);assert deep==history['gate']['accepted']
            comparison=read(PRISM/'cases'/(c['id']+'.json'))
            assert comparison['actions']['Frozen']==history['frozen_action'] and comparison['clean_frozen_action']==history['clean_frozen_action']
            write(dest,dict(case=c,features=f.tolist(),deficits=deficits.tolist(),score=float(score),threshold=float(fit['threshold']),
                           optical=optical,deep=deep,combined=deep and optical,
                           deep_score=history['gate']['score'],deep_threshold=history['gate']['threshold'],
                           source_fit_tasks=fit['outer_tasks'],renderer=render,historical_pixels_exact=True,
                           clean_action=history['clean_frozen_action'],frozen_action=history['frozen_action'],soh_action=comparison['actions']['SOH'],
                           historical_actions_only=True,source_row_sha256=sha(PRISM/'cases'/(c['id']+'.json'))))
            write(OUT/'status.json',dict(completed=i+1,total=50,policy_inference_calls=0,closed_loop_episodes=0))
            print('QUALITY',i+1,c['id'],flush=True)
        finally:suite.close()
    report()


def auc(pos,neg):
    return sum((p>n)+.5*(p==n) for p in pos for n in neg)/(len(pos)*len(neg)) if pos and neg else None


def report():
    m=lock();rr=[read(OUT/'cases'/(c['id']+'.json')) for c in m['cases']]
    groups={g:[r for r in rr if r['case']['group']==g] for g in ('Clean','Lighting','Background','Sensor')}
    for family in diag.base.FAMILIES:groups[family]=[r for r in rr if r['case']['subgroup']==family]
    table={}
    for group,rows in groups.items():
        base={k:sum(diag.errors(np.asarray(r['frozen_action'],np.float32),np.asarray(r['clean_action'],np.float32))[k] for r in rows) for k in ('xyz','rotation')}
        d=dict(n=len(rows),deep=sum(r['deep'] for r in rows),optical=sum(r['optical'] for r in rows),combined=sum(r['combined'] for r in rows),
               rejected_cases=[r['case']['id'] for r in rows if not r['combined']],action_proxy={})
        for name,gate in (('old_soh',lambda r:r['deep']),('candidate',lambda r:r['combined'])):
            errors={k:sum(diag.errors(np.asarray(r['soh_action'] if gate(r) else r['frozen_action'],np.float32),np.asarray(r['clean_action'],np.float32))[k] for r in rows) for k in base}
            d['action_proxy'][name]={k:100*(1-errors[k]/base[k]) if base[k]>0 else None for k in base}
        table[group]=d
    nonsensor=[r['score'] for r in rr if r['case']['group']!='Sensor']
    rocs={family:auc([r['score'] for r in rows],nonsensor) for family,rows in groups.items() if family in ('Sensor',)+diag.base.FAMILIES}
    source=read(OUT/'source_fit.json')
    folds_ok=all(set(source[str(t)]['outer_tasks'])==set(range(10))-{t} and all(set(inner)==set(range(10))-{t,int(h)} for h,inner in source[str(t)]['inner_tasks'].items()) for t in range(10))
    raw_audit=dict(status='PASS' if folds_ok else 'FAIL',cases=50,source_target_exclusion=folds_ok,
                   raw_sha256={r['case']['id']:sha(OUT/'cases'/(r['case']['id']+'.json')) for r in rr},
                   historical_pixels_exact=all(r['historical_pixels_exact'] for r in rr),policy_forward_calls=0,closed_loop_episodes=0)
    assert folds_ok and raw_audit['historical_pixels_exact'];write(OUT/'raw_audit.json',raw_audit)
    criteria=dict(sensor_at_least18=table['Sensor']['combined']>=18,background_at_most2=table['Background']['combined']<=2,
                  Lighting_full_trajectory='NOT_EVALUABLE',closed_loop_success_change='NOT_EVALUABLE',gate_installation_authorized=False)
    summary=dict(schema='soh_competence_readonly_v1',groups=table,ranking_auc_vs_nonSensor30=rocs,criteria=criteria,
                 t0_count_criteria_pass=criteria['sensor_at_least18'] and criteria['background_at_most2'],
                 audit_status='PASS',audit_sha256=sha(OUT/'raw_audit.json'),manifest_sha256=sha(OUT/'manifest.json'),
                 source_fit_sha256=sha(OUT/'source_fit.json'),policy_inference_calls=0,closed_loop_episodes=0,
                 scope='Source-only fitted single fixed candidate; previously accessed Dev t0,not a validated competence gate or policy safety claim',
                 archive_Lighting='Audited old safety traces contain actions and scalar gate logs,not preserved images or these optical measurements;no counterfactual trajectory replay',
                 no_training=True,no_threshold_sweep=True,no_blind_access=True)
    write(OUT/'summary.json',summary)
    lines=['# Source-only optical gate: read-only separability audit','','No policy inference/training/rollout;50 existing Dev images only. A candidate optical classifier is not a validated competence oracle.',
           'Native256RGB, symmetric cameras, log Laplacian variance and9x9 local RMS contrast; source median/IQR; source nested8/9 joint95th percentile threshold.',
           '', '| Group | n | Old deep gate | Optical alone | Combined |', '|---|---:|---:|---:|---:|']
    for g,d in table.items():lines.append(f"| {g} | {d['n']} | {d['deep']} | {d['optical']} | {d['combined']} |")
    lines+=['','## Locked count checks','','```json',json.dumps(criteria,indent=2),'```','',
            'Lighting t0 already has0/10 old deep acceptance; rejecting these does not demonstrate improved full-trajectory safety.',
            'Full Lighting frames absent. No new success rate can be inferred. Source-crossfit quantiles are empirical,not a target false-alarm guarantee.',
            'AUC is diagnostic only; no threshold/metric is selected from target labels. All five families are retained,even if aggregate recall conceals failures.',
            '', '## Offline reuse of archived actions','', '| Group | Old SOH XYZ / Rot reduction | Candidate XYZ / Rot reduction |', '|---|---:|---:|']
    def fmt(v):return 'NA' if v is None else f'{v:+.2f}'
    for g,d in table.items():
        old=d['action_proxy']['old_soh'];new=d['action_proxy']['candidate']
        lines.append(f"| {g} | {fmt(old['xyz'])} / {fmt(old['rotation'])} | {fmt(new['xyz'])} / {fmt(new['rotation'])} |")
    lines+=['','These are t0 command-component distances from archived native actions. Not new forward validation,not SO(3) geodesic/physical rotation,not closed-loop success.',
            '', '## Diagnostic ranking AUC','','```json',json.dumps(rocs,indent=2),'```','']
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    write(OUT/'status.json',dict(stage='complete',completed=50,total=50,audit_status='PASS',policy_inference_calls=0,closed_loop_episodes=0))
    print('AUDIT_COMPLETE',json.dumps({g:{k:d[k] for k in ('n','deep','optical','combined')} for g,d in table.items()}),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','run','report','all'));a=p.parse_args()
    torch.set_num_threads(2)
    with torch.no_grad():
        if a.stage in ('prepare','all'):prepare()
        if a.stage in ('run','all'):run()
        if a.stage=='report':report()
if __name__=='__main__':main()
