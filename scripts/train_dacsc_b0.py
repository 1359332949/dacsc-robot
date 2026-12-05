"""Sealed B0 only: full source tape/cache preparation before the first optimizer step."""
import argparse
import dataclasses
import inspect
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from audit_smolvla_causal_source import ROOT,BASE_HASH,read,write,sha,framehash,load_actor,model_hash,buffers_hash,batch_to_cuda
from dacsc.b0_training_plan import make_plan,validate_plan,COUNTS,LAMBDA_ACTION
from dacsc.post_bridge import PostConnectorBridge
from dacsc.post_action_tape import capture_native_post,cached_native_action,tensor_digest,batch_digest
from dacsc.procedural_background import sample_spec,apply_background

OUT=ROOT/'runs/dacsc_b0_v1'
DATA=ROOT/'runs/dacsc_bridge_source_v2'
PREFLIGHT=ROOT/'runs/dacsc_b0_preflight_v1'
CODE=('scripts/train_dacsc_b0.py','scripts/run_dacsc_b0.py','dacsc/b0_training_plan.py','dacsc/post_bridge.py',
      'dacsc/post_action_tape.py','dacsc/procedural_background.py','dacsc/native_action_tape.py',
      'scripts/phase3_smolvla_common.py','scripts/audit_smolvla_causal_source.py','dacsc/smolvla_causal_probe.py',
      'docs/DACSC_B0_FINAL_PROTOCOL.md','docs/DACSC_B0_RUN_PROTOCOL.md','tests/test_b0_training_plan.py')
INITIAL_SHA='eb682d275fe110077a2070b47cb7b43af0fbdfb0ff7fab9f94cd6b2f8f3eefe0'
DATA_SHA='c59f41b5d4e8e46af1f1ab39440e228852cfd7f58068f08246862ac6dfb801a1'
AUDIT_SHA='ec7eda45a839bd7d77d65ca966e42c18db1d765bc576721043a4ded0bd43f4a6'
KEYS=('observation.images.image','observation.images.image2')


def save_atomic(obj,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.pending')
    with temp.open('wb') as f:
        torch.save(obj,f);f.flush();os.fsync(f.fileno())
    temp.replace(path)


def save_once(obj,path):
    path=Path(path)
    if path.exists():raise RuntimeError(f'Immutable output already exists: {path}')
    save_atomic(obj,path)


def cpu_cache(cache):
    return dataclasses.replace(cache,features=[x.detach().cpu().clone() for x in cache.features],
        normalized=cache.normalized.detach().cpu().clone(),actions=cache.actions.detach().cpu().clone())


def gpu_cache(cache):
    return dataclasses.replace(cache,features=[x.cuda() for x in cache.features],
        normalized=cache.normalized.cuda(),actions=cache.actions.cuda())


def noise_for(row):
    return torch.randn((1,50,32),generator=torch.Generator(device='cpu').manual_seed(row['noise_seed']))


def source_frames():
    assert sha(DATA/'manifest.json')==DATA_SHA and sha(DATA/'data_audit.json')==AUDIT_SHA
    audit=read(DATA/'data_audit.json');assert audit['status']=='DATA_READY'
    result={}
    for task,count in enumerate(COUNTS):
        td=DATA/'tasks'/f'task{task}';receipt=read(td/'receipt.json')
        assert sha(td/'receipt.json')==audit['receipt_sha256'][str(task)]
        for name,h in receipt['file_sha256'].items():assert sha(td/name)==h,(task,name)
        batches=torch.load(td/'batches.pt',map_location='cpu',weights_only=False)['batches']
        rows=read(td/'frames.json')['rows'];assert len(batches)==len(rows)==count
        for index,(batch,meta) in enumerate(zip(batches,rows)):
            assert framehash(batch)==meta['input_sha256']
            with np.load(td/meta['sidecar_path'],allow_pickle=False) as z:
                masks=[z[f'fg_actor_view{v}'].copy() for v in range(2)]
            result[task,index]=(batch,masks,meta['input_sha256'])
    assert len(result)==214
    return result


def altered(batch,masks,specs):
    bg=dict(batch)
    for view,key in enumerate(KEYS):
        image=(batch[key][0].permute(1,2,0).numpy()*255).round().clip(0,255).astype(np.uint8)
        changed,proof=apply_background(image,masks[view],specs[view])
        assert proof['foreground_bit_exact'] and proof['alpha_foreground_max']==0
        bg[key]=torch.from_numpy(changed.copy()).permute(2,0,1)[None].float()/255
        assert torch.equal(bg[key].permute(0,2,3,1)[0][masks[view]],batch[key].permute(0,2,3,1)[0][masks[view]])
    return bg


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'manifest.json').exists(),'Existing sealed run: use cache/train with its original files'
    submitted=read(OUT/'submitted_code_receipt.json')
    assert submitted['code_sha256']=={p:sha(ROOT/p) for p in CODE}
    assert sha(PREFLIGHT/'initial_bridge.pt')==INITIAL_SHA
    summary=read(PREFLIGHT/'summary.json')
    assert summary['status']=='NO_UPDATE_PREFLIGHT_PASS_NOT_TRAINED' and summary['lambda_action']==LAMBDA_ACTION
    frames=source_frames();rows=make_plan();assert validate_plan(rows)
    payload=[]
    for row in rows:
        specs=[sample_spec(seed,row['family'],row['recipe']) for seed in row['spec_seeds']]
        batch,_,h=frames[row['task'],row['frame']]
        payload.append(dict(**row,source_frame_sha256=h,specs=specs,spec_sha256=[s.digest() for s in specs],noise=noise_for(row)))
    save_once(payload,OUT/'random_tape.pt')
    import lerobot.common.policies.smolvla.modeling_smolvla as nm
    import lerobot.common.policies.smolvla.smolvlm_with_expert as ne
    import lerobot.common.policies.normalize as nn
    manifest=dict(schema='dacsc_b0_training_v1',source_commit=submitted['git_commit'],code_sha256=submitted['code_sha256'],
        data_manifest_sha256=DATA_SHA,data_audit_sha256=AUDIT_SHA,preflight_summary_sha256=sha(PREFLIGHT/'summary.json'),
        initial_checkpoint_sha256=INITIAL_SHA,random_tape_sha256=sha(OUT/'random_tape.pt'),
        native_code_sha256={inspect.getsourcefile(m):sha(inspect.getsourcefile(m)) for m in (nm,ne,nn)},
        base_parameter_sha256=BASE_HASH,updates=6420,epochs=30,source_frames=214,
        lambda_action=LAMBDA_ACTION,lambda_clean=1.,optimizer=dict(name='AdamW',lr=.001,betas=[.9,.999],eps=1e-8,weight_decay=.01),
        scheduler=dict(name='CosineAnnealingLR',T_max=6420,eta_min=0.),clip_grad_norm=1.,microbatch=1,
        scheduler_step_after_optimizer=True,background_clean_sequential_backward=True,
        final_epoch_only=True,no_dev_no_blind_no_stage1b=True,cache_must_be_fully_sealed_before_updates=True)
    write(OUT/'manifest.json',manifest)
    write(OUT/'status.json',dict(stage='PLAN_SEALED_CACHE_NOT_READY',optimizer_steps=0,manifest_sha256=sha(OUT/'manifest.json')))
    print('B0_PLAN_SEALED',sha(OUT/'manifest.json'),flush=True)


def lock():
    m=read(OUT/'manifest.json')
    for p,h in m['code_sha256'].items():assert sha(ROOT/p)==h,p
    for p,h in m['native_code_sha256'].items():assert sha(p)==h,p
    assert sha(PREFLIGHT/'initial_bridge.pt')==m['initial_checkpoint_sha256']
    assert sha(OUT/'random_tape.pt')==m['random_tape_sha256']
    assert sha(DATA/'manifest.json')==m['data_manifest_sha256'] and sha(DATA/'data_audit.json')==m['data_audit_sha256']
    return m


def native_snapshot(policy):
    assert model_hash(policy)==BASE_HASH and all(not p.requires_grad for p in policy.parameters())
    return (buffers_hash(policy),[p._version for p in policy.parameters()],[b._version for b in policy.buffers()])


def check_native(policy,before):
    assert native_snapshot(policy)==before
    assert all(p.grad is None for p in policy.parameters())


def cache():
    lock();assert not (OUT/'cache_receipt.json').exists(),'cache already sealed'
    assert not (OUT/'checkpoints').exists(),'cache preparation after training forbidden'
    frames=source_frames();tape=torch.load(OUT/'random_tape.pt',map_location='cpu',weights_only=False)
    actor=load_actor();policy=actor._model;before=native_snapshot(policy)
    clean={};records={};start=time.monotonic()
    for key,(batch,masks,h) in frames.items():
        path=OUT/'cache'/f'clean_t{key[0]}_f{key[1]}.pt'
        batch_gpu=batch_to_cuda(batch)
        z=torch.zeros((1,50,32),device='cuda')
        if path.exists():
            obj=torch.load(path,map_location='cpu',weights_only=False)
            assert obj['source_frame_sha256']==h and obj['manifest_sha256']==sha(OUT/'manifest.json')
            c=gpu_cache(obj['cache'])
            assert c.input_sha256==batch_digest(batch_gpu)
        else:
            c=capture_native_post(policy,batch_gpu,z)
            save_once(dict(source_frame_sha256=h,manifest_sha256=sha(OUT/'manifest.json'),cache=cpu_cache(c)),path)
        clean[key]=cpu_cache(c);records[str(path.relative_to(OUT))]=sha(path)
    del c,batch_gpu
    print('B0_CLEAN_POST_CACHE_READY',len(clean),flush=True)
    for row in tape:
        d=row['draw'];path=OUT/'cache'/f'draw{d:05d}.pt'
        if path.exists():
            obj=torch.load(path,map_location='cpu',weights_only=False)
            assert obj['manifest_sha256']==sha(OUT/'manifest.json') and obj['draw']==d
            assert obj['source_frame_sha256']==row['source_frame_sha256'] and obj['spec_sha256']==row['spec_sha256']
            assert obj['noise_sha256']==tensor_digest(row['noise'])
        else:
            batch,masks,h=frames[row['task'],row['frame']]
            assert h==row['source_frame_sha256'] and row['spec_sha256']==[s.digest() for s in row['specs']]
            z=row['noise'].cuda();clean_gpu=gpu_cache(clean[row['task'],row['frame']])
            clean_gpu=dataclasses.replace(clean_gpu,noise_sha256=tensor_digest(z))
            with torch.no_grad():
                raw,norm,_,_=cached_native_action(policy,batch_to_cuda(batch),clean_gpu,z)
            teacher=dataclasses.replace(clean_gpu,actions=raw.detach(),normalized=norm.detach())
            bg=altered(batch,masks,row['specs']);bg_gpu=batch_to_cuda(bg)
            # Reuse the proven native capture rather than adding a second visual preprocessing path.
            bc=capture_native_post(policy,bg_gpu,z)
            obj=dict(draw=d,manifest_sha256=sha(OUT/'manifest.json'),source_frame_sha256=h,
                spec_sha256=row['spec_sha256'],noise_sha256=tensor_digest(z),
                teacher_normalized=norm.detach().cpu(),teacher_actions=raw.detach().cpu(),bg_cache=cpu_cache(bc))
            assert all(torch.isfinite(x).all() for x in [obj['teacher_normalized'],obj['teacher_actions'],*obj['bg_cache'].features])
            if d<5:
                bridge=PostConnectorBridge().cuda();bridge.load_state_dict(torch.load(PREFLIGHT/'initial_bridge.pt',map_location='cpu',weights_only=False)['state_dict'])
                for b,c in ((batch_to_cuda(batch),teacher),(bg_gpu,bc)):
                    with torch.no_grad():a,n,_,_=cached_native_action(policy,b,c,z,bridge)
                    assert tensor_digest(a)==tensor_digest(c.actions) and tensor_digest(n)==tensor_digest(c.normalized)
                del bridge
            save_once(obj,path)
            del z,clean_gpu,teacher,bc,raw,norm,bg_gpu
        records[str(path.relative_to(OUT))]=sha(path)
        if (d+1)%50==0 or d==0:
            write(OUT/'status.json',dict(stage='CACHE_PREPARING',prepared_draws=d+1,total_draws=6420,optimizer_steps=0,
                seconds=time.monotonic()-start,manifest_sha256=sha(OUT/'manifest.json')))
            print('B0_CACHE_PROGRESS',d+1,6420,round(time.monotonic()-start,2),flush=True)
    check_native(policy,before)
    assert len(records)==214+6420
    write(OUT/'cache_receipt.json',dict(status='CACHE_READY_ZERO_UPDATES',manifest_sha256=sha(OUT/'manifest.json'),
        files=records,draws=6420,source_frames=214,optimizer_steps=0,base_parameters_buffers_versions_unchanged=True,
        native_zero_bridge_draws_checked=5,seconds=time.monotonic()-start))
    print('B0_FULL_CACHE_SEALED',sha(OUT/'cache_receipt.json'),flush=True)


def terms(policy,batch,cache,target,noise,bridge):
    _,norm,fixed,counts=cached_native_action(policy,batch,cache,noise,bridge)
    f=sum((a.float()-b.float()).square().mean()/(b.float().var(unbiased=False)+1e-6)
        for a,b in zip(fixed,target.features))/2
    a=(norm[:,:,:7]-target.normalized[:,:,:7]).square().mean()
    loss=f+LAMBDA_ACTION*a
    assert torch.isfinite(loss)
    return loss,f,a


def train(resume=False):
    m=lock();receipt=read(OUT/'cache_receipt.json');rh=sha(OUT/'cache_receipt.json')
    assert receipt['status']=='CACHE_READY_ZERO_UPDATES' and receipt['manifest_sha256']==sha(OUT/'manifest.json')
    for p,h in receipt['files'].items():assert sha(OUT/p)==h,p
    frames=source_frames();tape=torch.load(OUT/'random_tape.pt',map_location='cpu',weights_only=False)
    actor=load_actor();policy=actor._model;before=native_snapshot(policy)
    bridge=PostConnectorBridge().cuda().train()
    bridge.load_state_dict(torch.load(PREFLIGHT/'initial_bridge.pt',map_location='cpu',weights_only=False)['state_dict'])
    assert sum(p.numel() for p in bridge.parameters())==1087809
    opt=torch.optim.AdamW(bridge.parameters(),lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=6420,eta_min=0.)
    ckdir=OUT/'checkpoints';latest=ckdir/'latest.pt';start_step=0
    log=OUT/'training.jsonl';retained=[]
    if resume:
        assert latest.exists(),'Explicit resume needs a checkpoint'
        state=torch.load(latest,map_location='cuda',weights_only=False)
        assert state['manifest_sha256']==sha(OUT/'manifest.json') and state['cache_receipt_sha256']==rh
        bridge.load_state_dict(state['bridge']);opt.load_state_dict(state['optimizer']);sched.load_state_dict(state['scheduler'])
        start_step=state['completed_updates'];torch.set_rng_state(state['cpu_rng'].cpu());torch.cuda.set_rng_state(state['cuda_rng'].cpu())
        if log.exists():
            lines=log.read_text().splitlines();retained=[line for line in lines if json.loads(line)['completed_updates']<=start_step]
            archive=OUT/f'resume_trace_before_{time.time_ns()}.jsonl';archive.write_text(log.read_text())
            log.write_text(''.join(line+'\n' for line in retained))
        assert len(retained)==start_step
    else:
        assert not latest.exists() and not log.exists(),'Run exists; explicit --resume required'
        assert not (OUT/'training_started.json').exists()
        write(OUT/'training_started.json',dict(manifest_sha256=sha(OUT/'manifest.json'),cache_receipt_sha256=rh,
            initial_checkpoint_sha256=INITIAL_SHA,base_parameter_sha256=BASE_HASH,start_time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    ckdir.mkdir(exist_ok=True);started=time.monotonic();epoch_rows=[];clean_cache={}
    for key in frames:
        p=f'cache/clean_t{key[0]}_f{key[1]}.pt'
        clean_cache[key]=torch.load(OUT/p,map_location='cpu',weights_only=False)['cache']
    params=list(bridge.parameters())
    with log.open('a',buffering=1) as stream:
        for row in tape[start_step:]:
            d=row['draw'];tick=time.monotonic();path=f'cache/draw{d:05d}.pt'
            assert sha(OUT/path)==receipt['files'][path]
            obj=torch.load(OUT/path,map_location='cpu',weights_only=False)
            batch,masks,h=frames[row['task'],row['frame']]
            assert obj['draw']==d and h==row['source_frame_sha256']==obj['source_frame_sha256']
            assert row['spec_sha256']==obj['spec_sha256']==[s.digest() for s in row['specs']]
            noise=row['noise'].cuda();assert tensor_digest(noise)==obj['noise_sha256']
            clean=batch_to_cuda(batch);bg=batch_to_cuda(altered(batch,masks,row['specs']))
            target=gpu_cache(clean_cache[row['task'],row['frame']])
            target=dataclasses.replace(target,noise_sha256=obj['noise_sha256'],
                normalized=obj['teacher_normalized'].cuda(),actions=obj['teacher_actions'].cuda())
            bgc=gpu_cache(obj['bg_cache']);opt.zero_grad(set_to_none=True)
            loss,f,a=terms(policy,bg,bgc,target,noise,bridge)
            fv,av=float(f.detach()),float(a.detach());loss.backward();del loss,f,a
            cl,cf,ca=terms(policy,clean,target,target,noise,bridge)
            cfv,cav=float(cf.detach()),float(ca.detach());cl.backward();del cl,cf,ca
            if d==0:assert cfv==cav==0.,'zero-init clean identity failed'
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
            gn=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            assert torch.isfinite(gn) and gn>0
            used_lr=opt.param_groups[0]['lr'];opt.step();sched.step()
            assert all(torch.isfinite(p).all() for p in params)
            assert all(p.grad is None for p in policy.parameters())
            done=d+1;record=dict(completed_updates=done,epoch=row['epoch']+1,step=row['step'],task=row['task'],frame=row['frame'],
                family=row['family'],recipe=row['recipe'],feature_bg=fv,action_bg=av,feature_clean=cfv,action_clean=cav,
                loss=fv+LAMBDA_ACTION*av+cfv+LAMBDA_ACTION*cav,grad_norm_before_clip=float(gn),lr=used_lr,
                seconds=time.monotonic()-tick,manifest_sha256=sha(OUT/'manifest.json'))
            stream.write(json.dumps(record,allow_nan=False)+'\n');epoch_rows.append(record)
            if done%50==0 or done%214==0 or done==1:
                state=dict(completed_updates=done,manifest_sha256=sha(OUT/'manifest.json'),cache_receipt_sha256=rh,
                    bridge=bridge.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                    cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),final=done==6420)
                save_atomic(state,latest)
                write(OUT/'status.json',dict(stage='TRAINING' if done<6420 else 'TRAINING_DONE_AWAITING_AUDIT',
                    optimizer_steps=done,total_updates=6420,epoch=row['epoch']+1,last_loss=record['loss'],
                    seconds_this_process=time.monotonic()-started,manifest_sha256=sha(OUT/'manifest.json')))
                print('B0_UPDATE',done,'epoch',row['epoch']+1,'loss',record['loss'],flush=True)
            if done%214==0:
                check_native(policy,before)
                save_once(state,ckdir/f'epoch{done//214:02d}.pt')
                write(OUT/f'epoch{done//214:02d}.json',dict(epoch=done//214,completed_updates=done,
                    logged_rows_this_process=len(epoch_rows),mean_loss_this_process=float(np.mean([r['loss'] for r in epoch_rows])),
                    checkpoint_sha256=sha(ckdir/f'epoch{done//214:02d}.pt'),base_parameters_buffers_versions_unchanged=True))
                epoch_rows=[]
            del target,bgc,clean,bg,noise,obj
    check_native(policy,before)
    final=ckdir/'epoch30.pt'
    final_state=torch.load(final,map_location='cpu',weights_only=False)
    assert final_state['completed_updates']==6420 and final_state['final']
    assert all(torch.equal(v.detach().cpu(),final_state['bridge'][k]) for k,v in bridge.state_dict().items())
    write(OUT/'training_complete.json',dict(status='B0_TRAINING_COMPLETE_NOT_EVALUATED',optimizer_steps=6420,epochs=30,
        manifest_sha256=sha(OUT/'manifest.json'),random_tape_sha256=sha(OUT/'random_tape.pt'),cache_receipt_sha256=rh,
        final_checkpoint_sha256=sha(final),base_parameters_buffers_versions_unchanged=True,
        base_parameter_sha256=BASE_HASH,bridge_parameter_sha256=model_hash(bridge),no_dev_no_blind_no_stage1b=True))
    print('B0_TRAINING_COMPLETE_NOT_EVALUATED',sha(final),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','cache','train'));p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.stage=='train':train(a.resume)
    else:globals()[a.stage]()
