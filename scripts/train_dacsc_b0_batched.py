"""Independent source-only B0 minibatch variant; original B1 run is untouched."""
import argparse,dataclasses,json,math,time,traceback
from pathlib import Path
import numpy as np
import torch
import train_dacsc_b0 as base
from benchmark_dacsc_b0_batches import collate,make_cache,batch_terms
from dacsc.post_bridge import PostConnectorBridge
from dacsc.post_action_tape import tensor_digest

OUT=base.OUT.parent/'dacsc_b0_batch_v1'
BENCH=base.OUT.parent/'dacsc_b0_batch_bench_v1/summary.json'
NEW_CODE=('scripts/train_dacsc_b0_batched.py','scripts/benchmark_dacsc_b0_batches.py','docs/DACSC_B0_BATCH_PROTOCOL.md')


def prepare():
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'manifest.json').exists()
    original=base.lock();receipt=base.read(base.OUT/'cache_receipt.json')
    assert receipt['manifest_sha256']==base.sha(base.OUT/'manifest.json')
    for p,h in receipt['files'].items():assert base.sha(base.OUT/p)==h,p
    bench=base.read(BENCH);assert bench['status']=='BENCHMARK_COMPLETE'
    assert bench['code_sha256']==base.sha(base.ROOT/'scripts/benchmark_dacsc_b0_batches.py')
    eligible=[r for r in bench['results'] if r['batch_size']>1 and r['peak_reserved_mib']<=17000 and np.isfinite(r['gradient_relative_l2'])]
    chosen=max(eligible,key=lambda r:r['source_samples_per_second']);batch=chosen['batch_size']
    assert chosen['source_samples_per_second']>=1.5*bench['results'][0]['source_samples_per_second']
    manifest=dict(schema='b0_parallel_minibatch_v1',original_manifest_sha256=base.sha(base.OUT/'manifest.json'),
        random_tape_sha256=original['random_tape_sha256'],cache_receipt_sha256=base.sha(base.OUT/'cache_receipt.json'),
        initial_checkpoint_sha256=base.INITIAL_SHA,benchmark_sha256=base.sha(BENCH),batch_size=batch,
        source_draws=6420,epochs=30,updates=30*math.ceil(214/batch),keep_epoch_tail=True,
        lr=.001,lambda_action=base.LAMBDA_ACTION,lambda_clean=1.,optimizer='AdamW(.9,.999),eps1e-8,wd.01,clip1',
        scheduler='CosineAnnealingLR per update;T_max=updates;eta_min0',
        grouping='within each214-draw epoch in the existing sealed tape;last group smaller;no draws added or dropped',
        criterion='maximum source samples/sec among measured B2/B4/B8 with reserved memory<=17000MiB;no outcome selection',
        code_sha256={p:base.sha(base.ROOT/p) for p in NEW_CODE},source_commit=base.read(OUT/'submitted_code_receipt.json')['git_commit'],
        base_frozen=True,no_dev_no_blind=True,
        scientific_status='Separate batch-size variant, not a bit-identical runtime replacement of sequential B1 SGD',
        numerical_note='Native BF16 batch GEMM can differ from B1;fixed teacher targets remain B1-native for eventual B1 deployment')
    submitted=base.read(OUT/'submitted_code_receipt.json');assert submitted['code_sha256']==manifest['code_sha256']
    base.write(OUT/'manifest.json',manifest)
    base.write(OUT/'status.json',dict(stage='PREPARED',batch_size=batch,optimizer_steps=0,total_updates=manifest['updates']))
    print('BATCH_VARIANT_SEALED',batch,manifest['updates'],base.sha(OUT/'manifest.json'),flush=True)


def lock():
    base.lock();m=base.read(OUT/'manifest.json')
    for p,h in m['code_sha256'].items():assert base.sha(base.ROOT/p)==h,p
    assert base.sha(base.OUT/'manifest.json')==m['original_manifest_sha256']
    assert base.sha(base.OUT/'cache_receipt.json')==m['cache_receipt_sha256']
    assert base.sha(base.PREFLIGHT/'initial_bridge.pt')==m['initial_checkpoint_sha256']
    return m


def make_groups(tape,batch_size):
    assert len(tape)==6420 and batch_size in (1,2,4,8)
    groups=[]
    for epoch in range(30):
        rows=tape[214*epoch:214*(epoch+1)]
        for i in range(0,214,batch_size):groups.append((epoch,rows[i:i+batch_size]))
    assert sum(len(g) for _,g in groups)==6420
    return groups


def train(resume=False):
    m=lock();frames=base.source_frames();receipt=base.read(base.OUT/'cache_receipt.json')
    tape=torch.load(base.OUT/'random_tape.pt',map_location='cpu',weights_only=False)
    assert base.sha(base.OUT/'random_tape.pt')==m['random_tape_sha256']
    actor=base.load_actor();policy=actor._model;before=base.native_snapshot(policy)
    bridge=PostConnectorBridge().cuda().train()
    bridge.load_state_dict(torch.load(base.PREFLIGHT/'initial_bridge.pt',map_location='cpu',weights_only=False)['state_dict'])
    opt=torch.optim.AdamW(bridge.parameters(),lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=m['updates'],eta_min=0.)
    ckdir=OUT/'checkpoints';ckdir.mkdir(exist_ok=True);log=OUT/'training.jsonl';latest=ckdir/'latest.pt';start_update=0
    if resume:
        state=torch.load(latest,map_location='cuda',weights_only=False)
        assert state['manifest_sha256']==base.sha(OUT/'manifest.json')
        bridge.load_state_dict(state['bridge']);opt.load_state_dict(state['optimizer']);sched.load_state_dict(state['scheduler'])
        start_update=state['completed_updates'];torch.set_rng_state(state['cpu_rng'].cpu());torch.cuda.set_rng_state(state['cuda_rng'].cpu())
        if log.exists():
            old=log.read_text();(OUT/f'resume_trace_{time.time_ns()}.jsonl').write_text(old)
            kept=[s for s in old.splitlines() if json.loads(s)['completed_updates']<=start_update]
            assert len(kept)==start_update;log.write_text(''.join(s+'\n' for s in kept))
    else:assert not latest.exists() and not log.exists()
    clean_cache={k:torch.load(base.OUT/f'cache/clean_t{k[0]}_f{k[1]}.pt',map_location='cpu',weights_only=False)['cache'] for k in frames}
    groups=make_groups(tape,m['batch_size'])
    assert len(groups)==m['updates'] and sum(len(g) for _,g in groups)==6420
    params=list(bridge.parameters());started=time.monotonic();draws=sum(len(g) for _,g in groups[:start_update])
    with log.open('a',buffering=1) as stream:
        for u,(epoch,rows) in enumerate(groups[start_update:],start_update):
            tick=time.monotonic();individual=[]
            for row in rows:
                key=row['task'],row['frame'];batch,masks,h=frames[key]
                p=f"cache/draw{row['draw']:05d}.pt";assert base.sha(base.OUT/p)==receipt['files'][p]
                obj=torch.load(base.OUT/p,map_location='cpu',weights_only=False)
                assert h==row['source_frame_sha256']==obj['source_frame_sha256']
                assert obj['spec_sha256']==row['spec_sha256']==[s.digest() for s in row['specs']]
                noise=row['noise'].cuda();assert tensor_digest(noise)==obj['noise_sha256']
                target=dataclasses.replace(base.gpu_cache(clean_cache[key]),noise_sha256=obj['noise_sha256'],
                    normalized=obj['teacher_normalized'].cuda(),actions=obj['teacher_actions'].cuda())
                individual.append(dict(clean=base.batch_to_cuda(batch),bg=base.batch_to_cuda(base.altered(batch,masks,row['specs'])),
                    noise=noise,target=target,bg_cache=base.gpu_cache(obj['bg_cache'])))
            clean=collate([c['clean'] for c in individual]);bg=collate([c['bg'] for c in individual]);noise=torch.cat([c['noise'] for c in individual])
            target=make_cache(policy,clean,[c['target'] for c in individual],noise);bc=make_cache(policy,bg,[c['bg_cache'] for c in individual],noise)
            opt.zero_grad(set_to_none=True);vals=[]
            for b,c in ((bg,bc),(clean,target)):
                loss,f,a,_=batch_terms(policy,b,c,target,noise,bridge)
                assert torch.isfinite(loss);vals.extend([float(f.detach()),float(a.detach())]);loss.backward();del loss,f,a
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);lr=opt.param_groups[0]['lr'];opt.step();sched.step()
            assert all(torch.isfinite(p).all() for p in params) and all(p.grad is None for p in policy.parameters())
            done=u+1;draws+=len(rows)
            record=dict(completed_updates=done,completed_draws=draws,epoch=epoch+1,batch_size=len(rows),draw_indices=[r['draw'] for r in rows],
                feature_bg=vals[0],action_bg=vals[1],feature_clean=vals[2],action_clean=vals[3],
                loss=vals[0]+base.LAMBDA_ACTION*vals[1]+vals[2]+base.LAMBDA_ACTION*vals[3],
                grad_norm_before_clip=float(norm),lr=lr,seconds=time.monotonic()-tick,manifest_sha256=base.sha(OUT/'manifest.json'))
            stream.write(json.dumps(record,allow_nan=False)+'\n')
            epoch_end=draws%214==0
            if done==1 or done%25==0 or epoch_end:
                state=dict(completed_updates=done,completed_draws=draws,manifest_sha256=base.sha(OUT/'manifest.json'),
                    bridge=bridge.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                    cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),final=done==m['updates'])
                base.save_atomic(state,latest)
                base.write(OUT/'status.json',dict(stage='TRAINING',batch_size=m['batch_size'],optimizer_steps=done,total_updates=m['updates'],
                    completed_draws=draws,total_draws=6420,epoch=epoch+1,last_loss=record['loss'],seconds=time.monotonic()-started))
                print('BATCH_TRAIN_UPDATE',done,'draws',draws,'epoch',epoch+1,'loss',record['loss'],flush=True)
            if epoch_end:
                base.check_native(policy,before);base.save_once(state,ckdir/f'epoch{epoch+1:02d}.pt')
            del individual,clean,bg,noise,target,bc,obj
    base.check_native(policy,before)
    assert draws==6420
    base.write(OUT/'training_complete.json',dict(status='BATCH_B0_TRAINING_COMPLETE_NOT_EVALUATED',batch_size=m['batch_size'],
        updates=m['updates'],draws=draws,epochs=30,manifest_sha256=base.sha(OUT/'manifest.json'),
        final_checkpoint_sha256=base.sha(ckdir/'epoch30.pt'),base_parameters_buffers_versions_unchanged=True,no_dev_no_blind=True))
    print('BATCH_B0_TRAINING_COMPLETE_NOT_EVALUATED',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','train','all'));p.add_argument('--resume',action='store_true');a=p.parse_args()
    try:
        if a.stage in ('prepare','all'):prepare()
        if a.stage in ('train','all'):train(a.resume)
    except Exception:
        OUT.mkdir(exist_ok=True)
        base.write(OUT/'failure.json',dict(stage=a.stage,error=traceback.format_exc(),status='STOPPED_NO_AUTOMATIC_RETRY'))
        raise
