"""Frozen SOH closeout: safety completion and separately-trained beta ablation.

No method or legacy runtime source is modified. Arm order is balanced by case
and seed; actual rollout RNG is paired and logged. Existing Dev, not blind.
"""
import argparse, hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch
import phase4_soh_clean5_eval as old
import phase3_smolvla_deepgate_closedloop as base
import phase3_smolvla_shift as shift
from phase3_smolvla_common import load_actor, reference_for, seed_torch, sha
from dacsc.smolvla_soh import SmolVLASOHAdapter

ROOT=Path('/hy-tmp/patch-diag')
OUT=ROOT/'runs/phase4_closeout_20261201'
CKPTS={'soh':ROOT/'runs/phase4_soh/soh_v2_ckpt.pt', 'beta0':ROOT/'runs/phase4_soh/soh_v2_beta0_ckpt.pt'}
EXPECTED={'soh':'b4fe1ac8c4d206fa13f445c93b351682a488170de8ac117fb9c799d7145a8ceb',
'beta0':'e409f6bad80083585821b5095dd4157b6d19931e4964a39dd70691be9689fa40'}

def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix('.pending');q.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');q.replace(p)

def manifest(stage):
    m,cases=old.manifest(('Clean','Lighting') if stage=='safety' else ('Sensor',))
    seeds=(0,1,2) if stage=='safety' else (0,)
    arms=('frozen','soh') if stage=='safety' else ('frozen','soh','beta0')
    return m,cases,seeds,arms

def lock():
    renderer=json.loads((OUT/'runtime_render_receipt.json').read_text())
    assert renderer['vendor']=='NVIDIA Corporation' and 'RTX 3090' in renderer['renderer'],'NVIDIA EGL required; no Mesa fallback'
    for a,p in CKPTS.items():assert sha(p)==EXPECTED[a],a
    files=['scripts/phase4_closeout_campaign.py','scripts/analyze_phase4_closeout_campaign.py',
    'scripts/check_phase4_nvidia_renderer.py','scripts/run_phase4_closeout_campaign.sh','scripts/phase4_soh_clean5_eval.py',
    'scripts/phase3_smolvla_deepgate_closedloop.py','scripts/phase3_smolvla_shift.py',
    'scripts/phase3_smolvla_common.py','dacsc/smolvla_soh.py']
    value=dict(code={f:sha(ROOT/f) for f in files},checkpoints=EXPECTED,calib=sha(old.CALIB),
        manifest=sha(old.DIAG/'manifest.json'),ema_beta=0.,H=50,E=1,Euler=10,max_steps=220,
        arm_order='balanced rotation of arms by case index plus policy seed',
        evidence='Spatial previously accessed Dev; not independent confirmation',
        beta='separately trained 30-epoch checkpoints, not inference-only damping toggle')
    p=OUT/'lock.json'
    if p.exists():assert json.loads(p.read_text())==value,'campaign lock changed'
    else:write(p,value)

def preflight(stage):
    lock();d=OUT/stage;d.mkdir(parents=True,exist_ok=True)
    old.OUT=d;old.preflight(CKPTS['soh'],('Clean','Lighting') if stage=='safety' else ('Sensor',))
    mods={a:old.load_soh(p).requires_grad_(False) for a,p in CKPTS.items()}
    assert mods['beta0'].damping_beta==0.
    assert torch.equal(mods['beta0'].damping,torch.ones_like(mods['beta0'].damping))
    assert mods['soh'].damping_beta==1.
    write(d/'beta_assertions.json',dict(beta0=0.,damping_all_one=True,sha256=EXPECTED))
    if stage=='beta':old.preflight(CKPTS['beta0'],('Sensor',))
    print('CAMPAIGN_PREFLIGHT_PASS',stage,flush=True)

def worker(stage,shard,workers):
    lock();m,cases,seeds,arms=manifest(stage);dest=OUT/stage/'pairs';dest.mkdir(parents=True,exist_ok=True)
    assert json.loads((OUT/stage/'preflight.json').read_text())['status']=='PASS'
    actor=load_actor();mods={a:old.load_soh(CKPTS[a]).requires_grad_(False) for a in arms if a!='frozen'}
    funcs=dict(shift.corruption_functions(),glass_blur=base.glass_blur_exact)
    original=base.seed_torch
    for idx,(seed,c) in enumerate((s,c) for s in seeds for c in cases):
        if idx%workers!=shard:continue
        p=dest/f's{seed}_{c["id"]}.json'
        if p.exists():
            saved=json.loads(p.read_text());assert saved['case']==c and saved['checkpoint_sha256']==EXPECTED
            continue
        base.seed_torch=lambda _unused,s=seed:seed_torch(s)
        refs=reference_for(old.CALIB,c['task_id']);threshold=m['protocol']['gate'][str(c['task_id'])]['threshold']
        k=(cases.index(c)+seed)%len(arms);order=arms[k:]+arms[:k];rows={};cache={}
        versions={a:[x._version for x in mod.parameters()] for a,mod in mods.items()}
        for arm in order:
            if arm!='frozen':
                mod=mods[arm]
                base.SmolVLADeepGate=lambda policy,ref,tau,mod=mod,**kw:SmolVLASOHAdapter(policy,ref,tau,mod,ema_beta=0.,**kw)
            rows[arm]=base.rollout(actor,c,arm,refs,threshold,funcs,cache)
            rows[arm]['policy_seed']=seed
            print('ARM_DONE',stage,seed,c['id'],arm,rows[arm]['success'],rows[arm]['steps'],flush=True)
        checks={}
        for arm in arms[1:]:checks[arm]=old.pair_check({'frozen':rows['frozen'],'soh':rows[arm]})
        assert all(v==[x._version for x in mods[a].parameters()] for a,v in versions.items())
        write(p,dict(seed=seed,case=c,arms=rows,arm_order=order,pairing=checks,checkpoint_sha256=EXPECTED,
            calibration_sha256=sha(old.CALIB),weights_frozen=True))
        print('PAIR_DONE',stage,seed,c['id'],flush=True)
    base.seed_torch=original

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('preflight','worker'));p.add_argument('--stage',choices=('safety','beta'),required=True)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--workers',type=int,default=8);a=p.parse_args();torch.set_num_threads(1)
    if a.mode=='preflight':preflight(a.stage)
    else:worker(a.stage,a.shard,a.workers)
