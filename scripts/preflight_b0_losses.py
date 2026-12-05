"""Five source cases, exact cached native Euler and loss gradients; zero optimizer steps."""
import argparse
import copy
import inspect
import statistics
import time
from pathlib import Path
import numpy as np
import torch
from audit_smolvla_causal_source import ROOT,BASE_HASH,read,write,sha,framehash,load_actor,model_hash,buffers_hash,batch_to_cuda
from dacsc.post_bridge import PostConnectorBridge
from dacsc.post_action_tape import capture_native_post,cached_native_action,tensor_digest,batch_digest
from dacsc.procedural_background import sample_spec,apply_background

OUT=ROOT/'runs/dacsc_b0_preflight_v1';DATA=ROOT/'runs/dacsc_bridge_source_v2'
CASES=((0,'fourier','hard'),(1,'fractal','shade_mix'),(2,'stripes','hard'),(3,'wood','shade_mix'),(4,'checker','shade_mix'))
CODE=('scripts/preflight_b0_losses.py','dacsc/post_action_tape.py','dacsc/post_bridge.py','dacsc/procedural_background.py',
      'docs/DACSC_B0_PREFLIGHT_PROTOCOL.md','tests/test_procedural_background.py',
      'scripts/audit_smolvla_causal_source.py','scripts/phase3_smolvla_common.py','dacsc/native_action_tape.py','dacsc/smolvla_causal_probe.py')


def prepare():
    OUT.mkdir(parents=True,exist_ok=True);s=read(OUT/'submitted_code_receipt.json')
    assert s['code_sha256']=={name:sha(ROOT/name) for name in CODE}
    da=read(DATA/'data_audit.json');assert da['status']=='DATA_READY'
    import lerobot.common.policies.smolvla.modeling_smolvla as native_model
    import lerobot.common.policies.smolvla.smolvlm_with_expert as native_expert
    import lerobot.common.policies.normalize as native_norm
    m=dict(schema='b0_no_update_preflight_v1',source_commit=s['git_commit'],code_sha256=s['code_sha256'],
        dataset_audit_sha256=sha(DATA/'data_audit.json'),dataset_manifest_sha256=sha(DATA/'manifest.json'),
        task_receipt_sha256={str(t):sha(DATA/'tasks'/f'task{t}'/'receipt.json') for t,_,_ in CASES},
        cases=[dict(task=t,frame=0,family=f,recipe=r,noise_seed=31000000+t) for t,f,r in CASES],
        native_code_sha256={inspect.getsourcefile(module):sha(inspect.getsourcefile(module)) for module in (native_model,native_expert,native_norm)},
        initialization_seed=0,stress_seed=20261205,stress_up_std=.005,
        lambda_rule='median of five zero-init gradient norm F/A;must be finite in[.001,1000];Clean multiplier1',
        base_parameter_sha256=BASE_HASH,optimizer_steps=0,no_style_outcomes_no_dev_no_blind=True)
    path=OUT/'manifest.json'
    if path.exists():assert read(path)==m
    else:write(path,m)
    print('B0_PREFLIGHT_SEALED',sha(path),flush=True)


def lock():
    m=read(OUT/'manifest.json')
    for name,h in m['code_sha256'].items():assert sha(ROOT/name)==h,name
    for name,h in m['native_code_sha256'].items():assert sha(name)==h,name
    assert sha(DATA/'data_audit.json')==m['dataset_audit_sha256'] and sha(DATA/'manifest.json')==m['dataset_manifest_sha256']
    for t,h in m['task_receipt_sha256'].items():assert sha(DATA/'tasks'/f'task{t}'/'receipt.json')==h
    return m


def grad_norm(g):return float(torch.sqrt(sum(x.detach().double().square().sum() for x in g)))


def cosine(a,b):
    na,nb=grad_norm(a),grad_norm(b)
    if na==0 or nb==0:return None
    return float(sum((x.detach().double()*y.detach().double()).sum() for x,y in zip(a,b))/(na*nb))


def state_terms(policy,batch,cache,target,noise,bridge):
    _,normalized,fixed,counts=cached_native_action(policy,batch,cache,noise,bridge)
    feat=sum((a.float()-b.float()).square().mean()/(b.float().var(unbiased=False)+1e-6)
        for a,b in zip(fixed,target.features))/2
    act=(normalized[:,:,:7]-target.normalized[:,:,:7]).square().mean()
    return feat,act,counts


def grad_diagnostic(policy,case,bridge,lambda_a):
    params=list(bridge.parameters())
    f,a,counts=state_terms(policy,case['bg'],case['bg_cache'],case['clean_cache'],case['noise'],bridge)
    gf=torch.autograd.grad(f,params,retain_graph=True,allow_unused=False)
    ga=torch.autograd.grad(a,params,allow_unused=False)
    fvalue,avalue=float(f.detach()),float(a.detach())
    del f,a
    cf,ca,ccounts=state_terms(policy,case['clean'],case['clean_cache'],case['clean_cache'],case['noise'],bridge)
    c=cf+lambda_a*ca;gc=torch.autograd.grad(c,params,allow_unused=False)
    assert all(torch.isfinite(x).all() for group in (gf,ga,gc) for x in group)
    bg=tuple(x+lambda_a*y for x,y in zip(gf,ga))
    return dict(feat_loss=fvalue,action_loss=avalue,clean_feature_loss=float(cf.detach()),clean_action_loss=float(ca.detach()),
        feat_grad_norm=grad_norm(gf),action_grad_norm=grad_norm(ga),clean_grad_norm=grad_norm(gc),
        feat_action_gradient_cosine=cosine(gf,ga),bg_clean_gradient_cosine=cosine(bg,gc),
        weighted_action_over_feature=lambda_a*grad_norm(ga)/max(grad_norm(gf),1e-300),counts=counts,clean_counts=ccounts)


def profile(policy,case,bridge,lambda_a):
    params=list(bridge.parameters());torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    f,a,counts=state_terms(policy,case['bg'],case['bg_cache'],case['clean_cache'],case['noise'],bridge)
    gb=torch.autograd.grad(f+lambda_a*a,params,allow_unused=False)
    del f,a
    cf,ca,_=state_terms(policy,case['clean'],case['clean_cache'],case['clean_cache'],case['noise'],bridge)
    gc=torch.autograd.grad(cf+lambda_a*ca,params,allow_unused=False)
    total=tuple(x+y for x,y in zip(gb,gc))
    norm=grad_norm(total);assert np.isfinite(norm) and norm>0
    torch.cuda.synchronize()
    return dict(seconds=time.perf_counter()-start,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,combined_gradient_norm=norm,counts_per_state=counts,
        excludes='teacher/vision-cache preprocessing,I/O,optimizer and additional per-loss gradient diagnostics')


def run():
    m=lock();actor=load_actor();policy=actor._model;assert model_hash(policy)==BASE_HASH
    before=(buffers_hash(policy),[p._version for p in policy.parameters()]);assert all(not p.requires_grad for p in policy.parameters())
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(m['initialization_seed']);bridge=PostConnectorBridge().cuda().train()
    initial_hash=model_hash(bridge)
    initial=OUT/'initial_bridge.pt'
    if initial.exists():
        obj=torch.load(initial,map_location='cpu',weights_only=False);bridge.load_state_dict(obj['state_dict'])
        assert model_hash(bridge)==initial_hash
    else:torch.save(dict(state_dict={k:v.detach().cpu() for k,v in bridge.state_dict().items()},seed=0,untrained=True),initial)
    cases=[];equivalence=[];start=time.monotonic()
    for c in m['cases']:
        t=c['task'];td=DATA/'tasks'/f'task{t}';receipt=read(td/'receipt.json')
        assert all(sha(td/path)==h for path,h in receipt['file_sha256'].items())
        batch=torch.load(td/'batches.pt',map_location='cpu',weights_only=False)['batches'][0]
        meta=read(td/'frames.json')['rows'][0];assert framehash(batch)==meta['input_sha256']
        bg=dict(batch);proofs=[];specs=[]
        with np.load(td/meta['sidecar_path'],allow_pickle=False) as z:
            for v,key in enumerate(('observation.images.image','observation.images.image2')):
                image=(batch[key][0].permute(1,2,0).numpy()*255).round().clip(0,255).astype(np.uint8)
                fg=z[f'fg_actor_view{v}'];spec=sample_spec(20261205+100*t+v,c['family'],c['recipe'])
                changed,proof=apply_background(image,fg,spec)
                value=torch.from_numpy(changed.copy()).permute(2,0,1)[None].float()/255
                assert torch.equal(value.permute(0,2,3,1)[0][fg],batch[key].permute(0,2,3,1)[0][fg])
                bg[key]=value;proofs.append(proof);specs.append(spec)
        torch.save(specs,OUT/f'case{t}_spec.pt')
        noise=torch.randn((1,50,policy.config.max_action_dim),generator=torch.Generator().manual_seed(c['noise_seed'])).cuda()
        # Cached data is CPU; use the same raw-batch device path as the proven
        # native source/census entry, before the policy's own normalization.
        batch=batch_to_cuda(batch);bg=batch_to_cuda(bg)
        clean_cache=capture_native_post(policy,batch,noise);bg_cache=capture_native_post(policy,bg,noise)
        for name,b,cache in (('clean',batch,clean_cache),('bg',bg,bg_cache)):
            with torch.enable_grad():raw,norm,_,counts=cached_native_action(policy,b,cache,noise,bridge)
            assert tensor_digest(raw)==tensor_digest(cache.actions),('native raw mismatch',t,name)
            assert tensor_digest(norm)==tensor_digest(cache.normalized),('native normalized mismatch',t,name)
            equivalence.append(dict(task=t,input=name,full50x7_bit_exact=True,full50x32_bit_exact=True,counts=counts))
            del raw,norm
        # Explicit negative tests bind a cached view to the correct full input and z0.
        try:cached_native_action(policy,bg,clean_cache,noise,bridge)
        except AssertionError:pass
        else:raise RuntimeError('wrong-image cache was accepted')
        cases.append(dict(task=t,clean=batch,bg=bg,clean_cache=clean_cache,bg_cache=bg_cache,noise=noise,proofs=proofs,
            spec_sha256=[s.digest() for s in specs]))
        print('B0_NATIVE_CACHE_EQUIVALENCE',t,flush=True)
    initial_rows=[dict(task=c['task'],**grad_diagnostic(policy,c,bridge,1.)) for c in cases]
    for row in initial_rows:
        assert row['feat_grad_norm']>0 and row['action_grad_norm']>0
        assert row['clean_feature_loss']==row['clean_action_loss']==row['clean_grad_norm']==0
    ratios=[r['feat_grad_norm']/r['action_grad_norm'] for r in initial_rows]
    lambda_a=float(statistics.median(ratios));assert np.isfinite(lambda_a) and .001<=lambda_a<=1000,('source lambda outside predeclared guard',lambda_a)
    stress=copy.deepcopy(bridge)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(m['stress_seed'])
        with torch.no_grad():stress.up.weight.normal_(std=m['stress_up_std'])
    stress_hash=model_hash(stress);stress_rows=[];profiles=[]
    for case in cases:
        stress_rows.append(dict(task=case['task'],**grad_diagnostic(policy,case,stress,lambda_a)))
        profiles.append(dict(task=case['task'],**profile(policy,case,stress,lambda_a)))
        print('B0_NO_UPDATE_PROFILE',case['task'],profiles[-1]['seconds'],profiles[-1]['peak_allocated_mib'],flush=True)
    assert model_hash(bridge)==initial_hash and model_hash(stress)==stress_hash
    assert model_hash(policy)==BASE_HASH and before==(buffers_hash(policy),[p._version for p in policy.parameters()])
    assert all(p.grad is None for p in policy.parameters())
    result=dict(status='NO_UPDATE_PREFLIGHT_PASS_NOT_TRAINED',manifest_sha256=sha(OUT/'manifest.json'),
        initial_checkpoint_sha256=sha(initial),bridge_parameters=sum(p.numel() for p in bridge.parameters()),
        equivalence=equivalence,zero_init_gradients=initial_rows,stress_gradients=stress_rows,profiles=profiles,
        lambda_action=lambda_a,lambda_clean=1.,ratio_calibration='source-only five zero-init cases;no clipping or outcome tuning',
        zero_init_clean_zero_is_expected=True,stress_is_separate_fixed_untrained_copy=True,
        seconds=time.monotonic()-start,optimizer_steps=0,backbone_parameters_buffers_versions_unchanged=True,
        initial_bridge_and_stress_copy_unchanged=True,no_style_scores_no_dev_no_blind=True,
        augmentation_proofs=[dict(task=c['task'],spec_sha256=c['spec_sha256'],proofs=c['proofs']) for c in cases])
    write(OUT/'summary.json',result)
    print('B0_NO_UPDATE_PREFLIGHT_PASS',lambda_a,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','run'));args=p.parse_args();globals()[args.stage]()
