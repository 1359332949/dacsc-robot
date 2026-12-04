"""PRISM Stage-1, source-only fit and existing Dev t=0 probe. NO suite.step.

Independent of historical SOH code/results. No training, generated training
perturbations, init>=10 or blind dataset API. Eval reconstructs ONLY the exact
previously audited official 50 t=0 conditions and aborts on historical RGB,
physical state, Frozen action or Flow RNG mismatch. Missing archive B stays NA.
"""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import json
import subprocess
import time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import phase3_smolvla_unified_diag as diag
from phase3_smolvla_common import load_actor, reference_for, seed_torch, rng_hash
from phase4_soh_diag import _load_soh
from dacsc.smolvla_soh import SmolVLASOHAdapter, spatial_hf_ratio
from dacsc.smolvla_deepgate import SmolVLADeepGate
from dacsc.prism_tta import (VARIANTS, ViewStats, PRISMAdapter, dc_basis, residual,
                            covariance, repair_l0)

ROOT=Path('/hy-tmp/patch-diag')
OUT=ROOT/'runs/prism_stage1_v1'
CACHE=ROOT/'runs/soh_statefix_v1/source_cache'
DEV=ROOT/'runs/phase3_smolvla_unified_diag_v1'
SOH=ROOT/'runs/phase4_soh/soh_v2_ckpt.pt'
RECEIPT=ROOT/'runs/soh_statefix_v1/source_cache_receipt.json'
ASSETS={
 'runs/phase4_soh/soh_v2_ckpt.pt':'b4fe1ac8c4d206fa13f445c93b351682a488170de8ac117fb9c799d7145a8ceb',
 'runs/phase3_smolvla/spatial_init0_calib.npz':'e573729434d6cdba404d887dc3f685d33b6c67fd6901cd487c512a18fa0ef606',
 'runs/phase3_smolvla_unified_diag_v1/source_gate.json':'b046038cbbaee77fe23a4d20d639b5c54f8728b1ff27444aa0a57977737655c1',
 'runs/soh_statefix_v1/source_cache_receipt.json':'a30d47dc15ddc4a72a5ad59a8e6d561a7c1713bfb9ae5c34ebc1d82d8fb29222',
 'runs/phase3_smolvla_unified_diag_v1/manifest.json':'4004de56f94edae4e2db8468f5fc3d4d80feb5021ce29ce5664925382e896d5f'}
CODE=('dacsc/prism_tta.py','scripts/phase4_prism_stage1.py','scripts/phase3_smolvla_unified_diag.py',
      'scripts/phase3_smolvla_shift.py','scripts/phase3_smolvla_common.py','scripts/phase4_soh_diag.py',
      'dacsc/smolvla_soh.py','dacsc/smolvla_deepgate.py','dacsc/smolvla_v1_hook.py','dacsc/plus_glass_exact.py')
EXPECTED=[15,19,32,15,22,32,22,19,17,21]
ARMS=('Frozen','DeepGate','SOH')+tuple(VARIANTS)
BASE_HASH='2910e8f470bee65604f66083efb5425e0551cc4533ce57dbb15116db88bcca4b'
read=lambda p:json.loads(Path(p).read_text())
write=diag.write
sha=diag.base.sha


def tensor_hash(x):
    return hashlib.sha256(x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def param_hash(model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        h.update(name.encode());h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def frame_hash(b):
    h=hashlib.sha256()
    for k in sorted(b):
        h.update(k.encode());v=b[k]
        if torch.is_tensor(v):
            h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode())
            h.update(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        else:h.update(str(v).encode())
    return h.hexdigest()


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    for path,digest in ASSETS.items():
        assert sha(ROOT/path)==digest,('asset mismatch',path)
    receipts=read(RECEIPT)['tasks']
    assert len(receipts)==10 and sum(r['n'] for r in receipts)==214
    for task,r in enumerate(receipts):
        assert r['task']==task and r['n']==EXPECTED[task] and r['init_index']==0
        assert sha(CACHE/f'task{task}.pt')==r['cache_sha256']
    submitted=read(OUT/'submitted_code_receipt.json')
    assert submitted['code_sha256']=={p:sha(ROOT/p) for p in CODE},'local/server execution code mismatch'
    m=read(DEV/'manifest.json');cases=m['cases']
    assert len(cases)==50 and all(c['init_index'] in (1,2) for c in cases)
    assert {g:sum(c['group']==g for c in cases) for g in diag.GROUPS}==dict(Clean=10,Lighting=10,Background=10,Sensor=20)
    # Select plots before seeing any new masks/actions.
    plots=[next(c['id'] for c in cases if c['group']=='Background' and c['subgroup']==family)
           for family in ('table_texture','scene_texture')]
    value=dict(schema='prism_stage1_v1',assets=ASSETS,code={p:sha(ROOT/p) for p in CODE},
        git_commit=read(OUT/'submitted_code_receipt.json')['git_commit'],cases=cases,arms=list(ARMS),
        aliases={'Gate+LightCheck':'gate_l3','Sensor4a':'gate_l3','Sensor4b':'sensor_l0_l3','Sensor4c':'sensor_l0_l3_fft'},
        plots=plots,source_cache=[dict(task=r['task'],sha256=r['cache_sha256'],n=r['n']) for r in receipts],
        source_policy='214 init0 cached frames for new geometric statistics; original full init0 moments for unchanged LOTO refs and nested per-view gate; task excluded everywhere',
        constants=dict(K0=96,kac=64,k3=64,delta=.1,eigen_floor=1e-6,eta_hinge=1.,kappa_low=.16,kappa_high=.30,
                       ood_cut=1.5,ood_fraction=.15,clean_fraction=.08,prototype_quantile=.30,q_quantile=.95,
                       fft_gain_max=2.2,fft_noise=.05,diag_alpha=.75,fft_norm='backward'),
        decision=dict(clean='all Full actions bitwise equal to Frozen, not rounded L2',
                      lighting='both Full variants alpha mean<.05 and pooled XYZ/rotation errors no greater than Frozen',
                      background='bg_l0 pooled XYZ reduction>=20pp and Sensor episodes with any bg_l0 application<=1/20',
                      sensor='each fixed sensor variant: >=28% green, <22% yellow, [22,28) inconclusive',
                      fft='4c minus4b pooled XYZ reduction<3 percentage points: omit FFT in future; both scores retained',
                      full='both Full variants reported; no post-hoc winning Full primary score; no rollout autostart'),
        timing='5 interleaved measured rounds after warmup for first manifest case of Clean/Background/Sensor; synchronized end-to-end actor.act including operators, reruns, diagnostics and native Flow; deterministic RNG resets outside timer',
        limitations=['Dev-informed .16/.30; not target-hyperparameter-free',
                    'occupancy is not a foreground/background segmentation or proof of bimodality',
                    'fixed shrinkage, not estimated Ledoit-Wolf; transport matches surrogate covariance, cannot reverse information loss',
                    'patch stride/positions/boundaries preclude arbitrary-pixel exact translation equivariance',
                    't0 action distance is not closed-loop success or safety',
                    'original SOH offline geometric statistics not overwritten'],
        protocol=dict(no_training=True,no_backprop=True,no_closed_loop=True,no_blind_access=True,seed=0,H=50,E=1,Euler=10,
                      native='BF16; CPU NumPy pixel scaling then native CUDA observation/state normalization',
                      reconstruction='No new conditions/training corruptions; replay only audited official t0 conditions and require historical state/RGB/Frozen/RNG exactness',
                      archive_B='only preserved first-trigger pixels acceptable; absent pixels => NA; no rollout regeneration'))
    if (OUT/'technical_revision.json').exists():
        value['technical_revision_sha256']=sha(OUT/'technical_revision.json')
    p=OUT/'manifest.json'
    if p.exists():assert read(p)==json.loads(json.dumps(value)), 'immutable protocol changed'
    else:write(p,value)
    return value


def lock():
    m=read(OUT/'manifest.json')
    for p,h in m['code'].items():assert sha(ROOT/p)==h,('source code changed',p)
    for p,h in m['assets'].items():assert sha(ROOT/p)==h,p
    return m


def capture(actor):
    receipts=read(RECEIPT)['tasks'];vision=actor._model.model.vlm_with_expert.vlm.model.vision_model
    weight=vision.embeddings.patch_embedding.weight
    assert tuple(weight.shape)==(768,3,16,16),tuple(weight.shape)
    dc=dc_basis(weight).cpu();torch.save(dc,OUT/'dc.pt')
    for task,r in enumerate(receipts):
        dest=OUT/'source'/f'task{task}.pt'
        if dest.exists():continue
        payload=torch.load(CACHE/f'task{task}.pt',map_location='cpu',weights_only=False)
        assert [frame_hash(b) for b in payload['batches']]==r['frame_sha256']
        feats={0:[[],[]],3:[[],[]]}
        for b in payload['batches']:
            b={k:v.cuda() if torch.is_tensor(v) else v for k,v in b.items()}
            b=actor._model._prepare_batch(dict(b))
            images,_=actor._model.prepare_images(b)
            assert len(images)==2 and all(tuple(im.shape)==(1,3,512,512) for im in images)
            for view,im in enumerate(images):
                def l0(m,a,o):
                    assert tuple(o.shape)==(1,768,32,32) and o.dtype==torch.bfloat16
                    feats[0][view].append(o.detach().flatten(2).transpose(1,2)[0].cpu())
                def l3(m,a,o):
                    x=o[0] if isinstance(o,tuple) else o
                    assert tuple(x.shape)==(1,1024,768)
                    feats[3][view].append(x.detach()[0].cpu())
                handles=[vision.embeddings.patch_embedding.register_forward_hook(l0),vision.encoder.layers[2].register_forward_hook(l3)]
                try:vision(pixel_values=im.to(vision.dtype),patch_attention_mask=None)
                finally:
                    for h in handles:h.remove()
        dest.parent.mkdir(parents=True,exist_ok=True)
        torch.save({l:[torch.stack(v) for v in views] for l,views in feats.items()},dest)
        write(dest.with_suffix('.json'),dict(task=task,frames=r['n'],input_sha256=r['cache_sha256'],feature_sha256=sha(dest)))
        print('SOURCE_CAPTURE',task,r['n'],flush=True)
    write(OUT/'source_receipt.json',dict(patch_weight_shape=list(weight.shape),dc_rank=dc.shape[1],
        source_files={str(t):sha(OUT/'source'/f'task{t}.pt') for t in range(10)},no_target_inputs=True))


def per_view_gates():
    raw={}
    for t in range(10):
        path=diag.SOURCE/'source'/f'task{t}.npz';meta=read(path.with_suffix('.json'))
        assert meta['init_index']==0 and sha(path)==meta['moments_sha256']
        with np.load(path,allow_pickle=False) as z:
            raw[t]=tuple(torch.from_numpy(z[k][:,3].copy()).float() for k in ('mean','second'))
    pools,refs={},{}
    def pooled(tasks):
        tasks=tuple(tasks)
        if tasks not in pools:
            m,q=[torch.cat([raw[t][k] for t in tasks]) for k in (0,1)]
            mu=m.mean(0);pools[tasks]=(mu,(q.mean(0)-mu.square()).clamp_min(0).sqrt())
        return pools[tasks]
    def score(t,tasks):
        mu,ss=pooled(tasks);m,q=raw[t];sd=(q-m.square()).clamp_min(0).sqrt()
        return ((m-mu).square()+(sd-ss).square())/(ss.square()+1e-6)
    def fitted(tasks):
        tasks=tuple(tasks)
        if tasks not in refs:
            tau=torch.cat([score(h,[t for t in tasks if t!=h]) for h in tasks]).quantile(.95,dim=0)
            refs[tasks]=(*pooled(tasks),tau)
        return refs[tasks]
    out={}
    for target in range(10):
        outer=[t for t in range(10) if t!=target]
        expected=reference_for(diag.CALIB,target,device='cpu')[12]
        assert all(torch.equal(a,b) for a,b in zip(fitted(outer),expected))
        values=[]
        for h in outer:
            inner=[t for t in outer if t!=h]
            values.append((score(h,inner)/fitted(inner)[2].clamp_min(1e-6)).mean(-1))
        theta=torch.cat(values).quantile(.95,dim=0)
        out[str(target)]=dict(theta=theta.tolist(),outer_tasks=outer,
                             inner_tasks={str(h):[t for t in outer if t!=h] for h in outer},
                             source_moments_sha256={str(t):sha(diag.SOURCE/'source'/f'task{t}.npz') for t in outer})
    write(OUT/'view_gate.json',out)
    return out


def pca(x,k):
    mu=x.double().mean(0)
    cov=(x.double().T@x.double()/x.shape[0])-mu[:,None]*mu[None,:]
    ev,q=torch.linalg.eigh((cov+cov.T)*.5)
    q=q[:,-k:].flip(1).float()
    # Canonical eigenvector signs keep FFT references consistent per fitted fold.
    signs=q.gather(0,q.abs().argmax(0)[None]).sign()
    q=q*signs
    return mu.float(),q,ev[-k:].flip(0).float()


def fit():
    lock();gates=per_view_gates();dc=torch.load(OUT/'dc.pt',weights_only=True).cuda()
    for target in range(10):
        dest=OUT/'folds'/f'task{target}.pt'
        if dest.exists():continue
        start=time.perf_counter();outer=[t for t in range(10) if t!=target]
        source=[torch.load(OUT/'source'/f'task{t}.pt',weights_only=False) for t in outer]
        views=[]
        for view in range(2):
            e0=torch.cat([f[0][view] for f in source]).cuda().float().reshape(-1,768)
            mu0,u0,_=pca(e0,96)
            centered=e0-mu0
            ac=residual(centered,dc)
            ac_energy=ac.square().sum(-1)
            bg=e0[ac_energy<=ac_energy.quantile(.30)].mean(0)
            q0=residual(centered,u0).square().sum(-1).quantile(.95)
            _,qac,_=pca(ac,64)
            # Remove numerical DC leakage, reorthogonalize the fixed source basis.
            qac=torch.linalg.qr(residual(qac.T,dc).T,mode='reduced')[0]
            cov0=covariance(ac@qac)
            del e0,centered,ac,ac_energy
            frames=torch.cat([f[3][view] for f in source]).cuda().float()
            p3=frames.reshape(-1,768);mu3,q3,_=pca(p3,64)
            cov3=covariance((p3-mu3)@q3)
            hf=spatial_hf_ratio(frames,frames.std(1,unbiased=False)).mean(-1).median()
            z=((frames-mu3)@q3).reshape(-1,32,32,64)
            # Test z is per-frame centered: match this centering including DC bin.
            z=z-z.mean((1,2),keepdim=True)
            amp=torch.fft.rfft2(z,dim=(1,2)).abs().mean(0)
            s=ViewStats(dc,mu0,u0,bg,q0,qac,cov0,q3,cov3,hf,amp)
            assert all(torch.isfinite(v).all() for v in vars(s).values())
            assert (dc.T@qac).abs().max()<1e-5
            views.append({k:v.cpu() for k,v in vars(s).items()})
            del frames,p3,z
        dest.parent.mkdir(parents=True,exist_ok=True);torch.save(views,dest)
        torch.cuda.synchronize()
        write(dest.with_suffix('.json'),dict(target_excluded=target,fit_tasks=outer,
            frames=sum(EXPECTED[t] for t in outer),seconds=time.perf_counter()-start,
            feature_sha256={str(t):sha(OUT/'source'/f'task{t}.pt') for t in outer},
            view_theta=gates[str(target)]['theta'],fold_sha256=sha(dest)))
        print('FOLD_FITTED',target,'seconds',round(time.perf_counter()-start,2),flush=True)
    write(OUT/'fit_receipt.json',dict(folds={str(t):sha(OUT/'folds'/f'task{t}.pt') for t in range(10)},view_gate_sha256=sha(OUT/'view_gate.json')))


class Calls:
    def __init__(self,actor):
        self.core=actor._model.model;self.vision=self.core.vlm_with_expert.vlm.model.vision_model
        self.expert=self.core.vlm_with_expert;self.n=dict(encoder=0,prefill=0,flow=0)
        self.original_forward=self.expert.forward;self.original_flow=self.core.denoise_step
    def __enter__(self):
        def encoder(*a):self.n['encoder']+=1
        def forward(*a,**kw):
            if kw.get('fill_kv_cache'):self.n['prefill']+=1
            return self.original_forward(*a,**kw)
        def flow(*a,**kw):self.n['flow']+=1;return self.original_flow(*a,**kw)
        self.handle=self.vision.encoder.register_forward_hook(encoder)
        self.expert.forward=forward;self.core.denoise_step=flow
        return self
    def __exit__(self,*a):
        self.handle.remove();self.expert.forward=self.original_forward;self.core.denoise_step=self.original_flow


def predict(actor,obs,refs,stats,theta,arm,soh,old_theta,force_zero=False):
    actor.reset(0);seed_torch(0);before=rng_hash();adapter=None
    if arm=='DeepGate':adapter=SmolVLADeepGate(actor._model,refs,old_theta,audit_inputs=True)
    elif arm=='SOH':adapter=SmolVLASOHAdapter(actor._model,refs,old_theta,soh,ema_beta=0.,audit_inputs=True)
    elif arm!='Frozen':adapter=PRISMAdapter(actor._model,refs,stats,theta,arm,force_zero=force_zero)
    try:
        if adapter is not None and hasattr(adapter,'begin'):adapter.begin()
        with Calls(actor) as calls:
            action=actor.act(obs)
        gate=adapter.last if isinstance(adapter,PRISMAdapter) else adapter.end() if adapter else None
        after=rng_hash()
        assert calls.n['prefill']==1 and calls.n['flow']==10
        expected=gate['encoder_calls'] if gate else 2
        assert calls.n['encoder']==expected,calls.n
        assert action.shape==(7,) and np.isfinite(action).all()
        maps=adapter.maps if isinstance(adapter,PRISMAdapter) else None
        return np.asarray(action,dtype=np.float32),dict(gate=gate,calls=calls.n,rng_before=before,rng_after=after),maps
    finally:
        if adapter:adapter.close()


def renderer(suite):
    from OpenGL.GL import glGetString,GL_VENDOR,GL_RENDERER,GL_VERSION
    d=dict(vendor=glGetString(GL_VENDOR).decode(),renderer=glGetString(GL_RENDERER).decode(),version=glGetString(GL_VERSION).decode(),gpu=torch.cuda.get_device_name(0),noise=int(suite._env.noise))
    assert d['vendor']=='NVIDIA Corporation' and 'RTX 3090' in d['renderer'] and 'RTX 3090' in d['gpu'] and 'Mesa' not in d['version'] and d['noise']==0,d
    return d


def native_vision_zero_test(actor,obs,stats):
    b=actor._build_observation(obs);b=actor._model._prepare_batch(dict(b));images,_=actor._model.prepare_images(b)
    vision=actor._model.model.vlm_with_expert.vlm.model.vision_model
    im=images[0].to(vision.dtype)
    a=vision(pixel_values=im,patch_attention_mask=None).last_hidden_state
    zero=dict(eta=0.,alpha=0.)
    h=vision.embeddings.patch_embedding.register_forward_hook(lambda m,args,o:repair_l0(o,stats[0],zero,background=True,sensor=True)[0])
    try:b=vision(pixel_values=im,patch_attention_mask=None).last_hidden_state
    finally:h.remove()
    assert torch.equal(a,b),'zero hook native visual drift'
    return True


def timing(actor,obs,refs,stats,theta,soh,old_theta):
    names=('Frozen','full_nofft','full_fft')
    result={n:[] for n in names};peaks={n:[] for n in names}
    # Include exactly the same adapter, diagnostics and reruns as evaluation.
    for n in names:predict(actor,obs,refs,stats,theta,n,soh,old_theta)
    for r in range(5):
        order=names if r%2==0 else names[::-1]
        for n in order:
            actor.reset(0);seed_torch(0)
            if n=='Frozen':adapter=None
            else:adapter=PRISMAdapter(actor._model,refs,stats,theta,n)
            try:
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                actor.act(obs)
                torch.cuda.synchronize();ms=(time.perf_counter()-start)*1000
                result[n].append(ms);peaks[n].append(torch.cuda.max_memory_allocated()/1048576)
            finally:
                if adapter:adapter.close()
    med={n:float(np.median(result[n])) for n in names}
    return dict(raw_ms=result,median_ms=med,extra_ms={n:med[n]-med['Frozen'] for n in names},
                relative={n:med[n]/med['Frozen'] for n in names},peak_allocated_mib={n:max(peaks[n]) for n in names})


def evaluate():
    m=lock();assert sha(OUT/'view_gate.json')==read(OUT/'fit_receipt.json')['view_gate_sha256']
    actor=load_actor();soh=_load_soh(SOH).requires_grad_(False)
    before=param_hash(actor._model);assert before==BASE_HASH
    soh_before=param_hash(soh);versions=[p._version for p in actor._model.parameters()]
    # Bind computed hash without assuming a different helper's naming protocol.
    write(OUT/'model_receipt.json',dict(parameter_sha256=before,soh_sha256=sha(SOH),native_revision='6721902bc4d61e50a3bfdb11dfb4cb626f05d102'))
    funcs=dict(diag.base.corruption_functions(),glass_blur=diag.glass_blur_exact)
    gates=read(OUT/'view_gate.json');timings={};zero_tested=False
    for i,c in enumerate(m['cases']):
        assert c['init_index'] in (1,2)
        dest=OUT/'cases'/(c['id']+'.json')
        if dest.exists():continue
        historical=read(DEV/'cases'/(c['id']+'.json'))
        refs=reference_for(diag.CALIB,c['task_id'])
        fold=OUT/'folds'/f"task{c['task_id']}.pt"
        assert sha(fold)==read(OUT/'fit_receipt.json')['folds'][str(c['task_id'])]
        stats=[ViewStats(**s).to('cuda') for s in torch.load(fold,weights_only=False)]
        theta=gates[str(c['task_id'])]['theta'];old_theta=historical['gate']['threshold']
        suite,_,raw=diag.base.setup(c)
        try:
            render=renderer(suite)
            obs=diag.base.perturb(raw,c,0,funcs)
            archived=diag.SEV3 if c['group']=='Sensor' else diag.OLD
            old=read(archived/'pairs'/f"{c['id']}_frozen.json")
            assert diag.base.snapshot(suite,raw)==old['start'],('historical raw changed',c['id'])
            assert diag.base.snapshot(suite,obs)==old['observed_start'],('historical observed changed',c['id'])
            if not zero_tested:
                native_vision_zero_test(actor,obs,stats);zero_tested=True
            actions={};metadata={};maps=None
            for arm in ARMS:
                a,audit,omega=predict(actor,obs,refs,stats,theta,arm,soh,old_theta)
                if arm=='Frozen':
                    assert np.array_equal(a,np.asarray(historical['frozen_action'],np.float32)),('Frozen mismatch',c['id'])
                    assert audit['rng_before']==historical['rng_before'] and audit['rng_after']==historical['rng_after']
                elif arm=='DeepGate':
                    assert np.array_equal(a,np.asarray(historical['methods']['deep_gate_L3_a0.75']['action'],np.float32)),('DeepGate mismatch',c['id'])
                assert audit['rng_before']==metadata.get('Frozen',audit)['rng_before']
                assert audit['rng_after']==metadata.get('Frozen',audit)['rng_after']
                actions[arm]=a.tolist();metadata[arm]=audit
                if arm=='bg_l0':maps=omega
            # Force reject real model once per category, not only a tensor test.
            if not any(read(p)['case']['group']==c['group'] for p in (OUT/'cases').glob('*.json')):
                reject,aa,_=predict(actor,obs,refs,stats,theta,'full_fft',soh,old_theta,force_zero=True)
                assert np.array_equal(reject,np.asarray(actions['Frozen'],np.float32)) and aa['calls']['encoder']==2
                write(OUT/f"reject_preflight_{c['group']}.json",dict(case_id=c['id'],action_bit_exact=True,calls=aa['calls']))
            if c['id'] in m['plots']:
                save_plot(c,obs,maps)
            if c['group'] in ('Clean','Background','Sensor') and c['group'] not in timings:
                timings[c['group']]=timing(actor,obs,refs,stats,theta,soh,old_theta)
                write(OUT/'timing.json',timings)
            result=dict(case=c,clean_frozen_action=historical['clean_frozen_action'],actions=actions,audits=metadata,
                        observed_start=old['observed_start'],renderer=render,
                        frozen_historical_bit_exact=True,deepgate_historical_bit_exact=True,
                        native_zero_hook_visual_bit_exact=zero_tested,no_environment_steps=True,
                        fold_sha256=sha(fold),historical_row_sha256=sha(DEV/'cases'/(c['id']+'.json')))
            write(dest,result)
            assert versions==[p._version for p in actor._model.parameters()]
            assert all(not p.requires_grad and p.grad is None for p in actor._model.parameters())
            write(OUT/'status.json',dict(completed=i+1,total=50,stage='t0_evaluation',closed_loop_episodes=0))
            print('CASE',i+1,c['id'],flush=True)
        finally:suite.close()
    after=param_hash(actor._model)
    assert before==after and soh_before==param_hash(soh)
    write(OUT/'preflight.json',dict(status='PASS',model_before=before,model_after=after,
          model_parameters_unchanged=True,soh_parameters_unchanged=True,soh_parameter_sha256=soh_before,versions_unchanged=True,no_gradients=True,all_rng_pairs_exact=True,
          native_l0_zero_hook_bit_exact=zero_tested,all_camera_pixels_historically_exact=True,closed_loop_episodes=0))


def save_plot(c,obs,maps):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from roboeval.policies.smolvla import SmolVLAPolicy
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for view,key in enumerate(diag.base.KEYS):
        ax=axes[view];ax.imshow(SmolVLAPolicy._prep_image(obs[key]));mask=maps[view].numpy().reshape(32,32)
        im=ax.imshow(mask,extent=(-.5,255.5,255.5,-.5),interpolation='nearest',cmap='magma',vmin=0,vmax=1,alpha=.65)
        ax.set_title(('agentview','wrist')[view]+' (native orientation)');ax.axis('off')
    fig.colorbar(im,ax=list(axes),label='omega (not segmentation truth)',fraction=.025)
    fig.suptitle(c['id']);fig.savefig(OUT/(c['id']+'_omega.png'),dpi=140,bbox_inches='tight');plt.close(fig)
    torch.save(maps,OUT/(c['id']+'_omega.pt'))


def summarize():
    m=lock();rows=[read(OUT/'cases'/(c['id']+'.json')) for c in m['cases']]
    assert len(rows)==50 and read(OUT/'preflight.json')['status']=='PASS'
    groups={g:[r for r in rows if r['case']['group']==g] for g in diag.GROUPS}
    for family in ('table_texture','scene_texture')+diag.base.FAMILIES:
        groups[family]=[r for r in rows if r['case'].get('subgroup')==family]
    table={};diagnostics={}
    for group,rr in groups.items():
        table[group]={}
        baseline={k:sum(diag.errors(np.asarray(r['actions']['Frozen'],np.float32),np.asarray(r['clean_frozen_action'],np.float32))[k] for r in rr) for k in ('xyz','rotation')}
        for arm in ARMS:
            errors={k:sum(diag.errors(np.asarray(r['actions'][arm],np.float32),np.asarray(r['clean_frozen_action'],np.float32))[k] for r in rr) for k in ('xyz','rotation')}
            drift=[float(np.linalg.norm(np.asarray(r['actions'][arm],np.float32)-np.asarray(r['actions']['Frozen'],np.float32))) for r in rr]
            table[group][arm]=dict(n=len(rr),sum_error=errors,
                pooled_reduction_pct={k:100*(1-errors[k]/baseline[k]) if baseline[k]>0 else None for k in errors},
                exact_frozen_actions=sum(np.array_equal(np.asarray(r['actions'][arm],np.float32),np.asarray(r['actions']['Frozen'],np.float32)) for r in rr),max_action_drift=max(drift))
        diagnostics[group]={}
        for view,name in enumerate(('agentview','wrist')):
            dd=[r['audits']['full_nofft']['gate']['views'][view] for r in rr]
            diagnostics[group][name]={k:float(np.mean([d[k] for d in dd])) for k in ('R3','R12','kappa','eta','psi','alpha','pi_ood','pi_fg','bg_applied','sensor_l0_applied','rerun')}
    sensor=table['Sensor'];lighting=table['Lighting'];clean=table['Clean']
    falsebg=sum(any(v['bg_applied'] for v in r['audits']['bg_l0']['gate']['views']) for r in groups['Sensor'])
    gates=dict(clean={arm:clean[arm]['exact_frozen_actions']==10 for arm in ('full_nofft','full_fft')},
               lighting={arm:bool(np.mean([v['alpha'] for r in groups['Lighting'] for v in r['audits'][arm]['gate']['views']])<.05) and all(lighting[arm]['sum_error'][k]<=lighting['Frozen']['sum_error'][k] for k in ('xyz','rotation')) for arm in ('full_nofft','full_fft')},
               background=table['Background']['bg_l0']['pooled_reduction_pct']['xyz']>=20 and falsebg<=1,
               sensor_bg_false_trigger_episodes=falsebg,
               sensor={arm:('green' if sensor[arm]['pooled_reduction_pct']['xyz']>=28 else 'yellow' if sensor[arm]['pooled_reduction_pct']['xyz']<22 else 'inconclusive') for arm in ('sensor_l0_l3','sensor_l0_l3_fft')},
               fft_increment_pp=sensor['sensor_l0_l3_fft']['pooled_reduction_pct']['xyz']-sensor['sensor_l0_l3']['pooled_reduction_pct']['xyz'])
    gates['fft_keep']=gates['fft_increment_pp']>=3
    audit=dict(status='PASS',pairs=50,arms=list(ARMS),no_closed_loop=True,no_training=True,
               raw_rows={r['case']['id']:sha(OUT/'cases'/(r['case']['id']+'.json')) for r in rows},
               source_task_exclusion=all(set(read(OUT/'folds'/f'task{t}.json')['fit_tasks'])==set(range(10))-{t} for t in range(10)),
               per_view_nested_exclusion=all(t not in names and int(h) not in names for t in range(10) for h,names in read(OUT/'view_gate.json')[str(t)]['inner_tasks'].items()))
    assert audit['source_task_exclusion'] and audit['per_view_nested_exclusion']
    for r in rows:
        for arm,aa in r['audits'].items():
            assert aa['calls']['prefill']==1 and aa['calls']['flow']==10
            assert aa['rng_before']==r['audits']['Frozen']['rng_before'] and aa['rng_after']==r['audits']['Frozen']['rng_after']
            assert len(r['actions'][arm])==7 and np.isfinite(r['actions'][arm]).all()
    write(OUT/'independent_raw_audit.json',audit)
    summary=dict(schema='prism_stage1_v1',table=table,diagnostics=diagnostics,decision=gates,
                 audit_status='PASS',audit_sha256=sha(OUT/'independent_raw_audit.json'),manifest_sha256=sha(OUT/'manifest.json'),
                 scope='t0 previously accessed development only; no success/safety or untouched generalization claim',
                 archive_B=dict(status='NA',reason='No preserved first-trigger pixel observations found in audited campaign assets; no trajectory regenerated'),
                 closed_loop_autostart=False,aliases=m['aliases'],timing=read(OUT/'timing.json'))
    write(OUT/'summary.json',summary)
    lines=['# PRISM Stage-1 forward-only Dev probe','','No training, no rollout, no P1/init10..19 access. No SOH historical result was replaced.',
           'Gate+LightCheck and Sensor4a are the same gate_l3 arm. Both Full variants retained, no best-of Full selection.',
           'New geometry fits use the214 cached init0 frames; original source moments/LOTO references and nested per-view gates retain their original full init0 pool.',
           'Pooled reduction is100*(1-sum(adapted action errors)/sum(Frozen action errors)); not mean per-case percentages.',
           '', '| Group | Arm | n | XYZ reduction % | Rotation reduction % | max drift from Frozen |',
           '|---|---|---:|---:|---:|---:|']
    for g,aa in table.items():
        for arm,d in aa.items():
            def fmt(v):return 'NA' if v is None else f'{v:+.2f}'
            lines.append(f"| {g} | {arm} | {d['n']} | {fmt(d['pooled_reduction_pct']['xyz'])} | {fmt(d['pooled_reduction_pct']['rotation'])} | {d['max_action_drift']:.9g} |")
    lines+=['','## Locked go/no-go diagnostics','', '```json',json.dumps(gates,indent=2),'```','',
            'No green light here starts a closed-loop run. Fixed thresholds are Dev-informed design, not target-free hyperparameter selection.',
            'Background occupancy/omega is not foreground segmentation truth. Fixed .1 shrinkage is not Ledoit-Wolf estimation.',
            'L3 complement uses old bounded active-channel scale with alpha=.75, orthogonally projected; no source-mean translation; per-frame means preserved in FP32.',
            'Exact Gaussian covariance transport applies to the regularized surrogate; patch alignment/photometric recovery/action safety are not guaranteed.',
            'Collection B: NA; no preserved first-trigger pixel frames available. Timing includes diagnostics, actual reruns and single native Flow.',
            '', '## Group/view diagnostics','', '| Group | View | R3 | R12 | kappa | eta | psi | alpha | pi_ood | pi_fg | bg applied |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for g,views in diagnostics.items():
        for v,d in views.items():lines.append('| '+g+' | '+v+' | '+' | '.join(f'{d[k]:.5f}' for k in ('R3','R12','kappa','eta','psi','alpha','pi_ood','pi_fg','bg_applied'))+' |')
    lines+=['','## Synchronized end-to-end timing','','```json',json.dumps(summary['timing'],indent=2),'```','']
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    print('STAGE1_COMPLETE',json.dumps(gates),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','capture','fit','evaluate','report','all'));a=p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    if a.stage in ('prepare','all'):prepare()
    if a.stage in ('capture','all'):
        lock();actor=load_actor()
        with torch.inference_mode():capture(actor)
        del actor;torch.cuda.empty_cache()
    if a.stage in ('fit','all'):fit()
    if a.stage in ('evaluate','all'):
        # Instantiate parameters outside inference_mode so native version
        # counters remain auditable; no_grad still forbids graph construction.
        with torch.no_grad():evaluate()
    if a.stage in ('report','all'):summarize()
if __name__=='__main__':main()
