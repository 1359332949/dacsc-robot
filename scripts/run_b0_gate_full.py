"""Seal and continue the .1 gate-LR trajectory108->810, then fixed native source gates."""
import argparse,copy,gc,hashlib,json,math,os,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
import train_dacsc_b0 as base
import train_dacsc_b0_batched as parent
import run_b0_gate_lr as short
from dacsc.b0_gate_optimizer import make_optimizer
from dacsc.b0_resume import restore_training_state

OUT=base.OUT.parent/'dacsc_b0_gate_full_v1'
SHORT=short.OUT
CODE=('scripts/run_b0_gate_full.py','scripts/eval_b0_gate_full.py','dacsc/b0_resume.py','tests/test_b0_resume.py','docs/DACSC_B0_GATE_FULL_PROTOCOL.md')
PREFIX_SHA='340ea978040cf5d95d52c4107a1eb1dc56b2bc35df345faafea4d5673cd1599b'


def describe(row):return dict(draw=row['draw'],frame_sha256=row['source_frame_sha256'],spec_sha256=row['spec_sha256'],noise_sha256=base.tensor_digest(row['noise']))


def prepare():
    OUT.mkdir(exist_ok=True);assert not (OUT/'manifest.json').exists()
    sm=short.lock();assert base.read(SHORT/'summary.json')['pair_audit']['all_step_data_hashes_equal']
    prefix=SHORT/'low_gate/step108.pt';assert base.sha(prefix)==PREFIX_SHA
    prefix_trace=SHORT/'low_gate/training.jsonl';rows=[json.loads(x) for x in prefix_trace.read_text().splitlines()]
    assert len(rows)==108 and [i for row in rows for i in row['draw_indices']]==list(range(856))
    tape=torch.load(base.OUT/'random_tape.pt',map_location='cpu',weights_only=False);groups=parent.make_groups(tape,8)
    schedule=[dict(update=i,epoch=ep+1,draw_indices=[r['draw'] for r in rs],data_sha256=short.digest([describe(r) for r in rs])) for i,(ep,rs) in enumerate(groups,1)]
    assert len(schedule)==810
    for row,expected in zip(rows,schedule):assert row['update']==expected['update'] and row['data_sha256']==expected['data_sha256']
    receipt=base.read(base.OUT/'cache_receipt.json')
    for p,h in receipt['files'].items():assert base.sha(base.OUT/p)==h,p
    submitted=base.read(OUT/'submitted_code_receipt.json');hashes={p:base.sha(base.ROOT/p) for p in CODE};assert hashes==submitted['code_sha256']
    old_eval=parent.OUT/'evaluation'
    assert base.read(old_eval/'independent_audit.json')['status']=='PASS'
    m=dict(schema='b0_gate_lr_full810_conditional_v1',source_commit=submitted['git_commit'],code_sha256=hashes,
        short_manifest_sha256=base.sha(SHORT/'manifest.json'),short_summary_sha256=base.sha(SHORT/'summary.json'),
        prefix_checkpoint_sha256=PREFIX_SHA,prefix_trace_sha256=base.sha(prefix_trace),prefix_updates=108,prefix_draws=856,
        prefix_probe_sha256=base.sha(SHORT/'low_gate/probe_step108.json'),prefix_available_steps=[0,27,54,108],prefix_epoch3_checkpoint_not_saved=True,
        parent_control_manifest_sha256=base.sha(parent.OUT/'manifest.json'),control_evaluation_manifest_sha256=base.sha(old_eval/'manifest.json'),
        control_evaluation_audit_sha256=base.sha(old_eval/'independent_audit.json'),
        control_evaluation_summary_sha256=base.sha(old_eval/'summary.json'),control_checkpoint_sha256=base.read(old_eval/'manifest.json')['checkpoint_sha256'],
        random_tape_sha256=sm['random_tape_sha256'],cache_receipt_sha256=sm['cache_receipt_sha256'],initial_checkpoint_sha256=sm['initial_checkpoint_sha256'],
        group_schedule=schedule,probe_draws=sm['probe_draws'],gradient_probe_draws=list(range(8)),
        updates=810,new_updates=702,total_draws=6420,new_draws=5564,epochs=30,batch_size=8,gate_lr_multiplier=.1,
        lr=.001,scheduler_T_max=810,eta_min=0.,lambda_action=base.LAMBDA_ACTION,lambda_clean=1.,
        inference_batch=1,final_epoch_only=True,no_dev_no_blind_no_automatic_next_stage=True,
        scope='Source-only full validation after candidate choice from short source diagnostic;not unseen-model-selection or TTA performance proof')
    base.save_once(torch.load(prefix,map_location='cpu',weights_only=False),OUT/'prefix_step108.pt')
    (OUT/'prefix_training.jsonl').write_bytes(prefix_trace.read_bytes())
    m['local_prefix_copy_sha256']=base.sha(OUT/'prefix_step108.pt')
    base.write(OUT/'manifest.json',m)
    base.write(OUT/'status.json',dict(stage='PREPARED_CONTINUATION',updates=108,total_updates=810,draws=856))
    print('FULL_GATE_PROTOCOL_SEALED',base.sha(OUT/'manifest.json'),flush=True)


def lock():
    short.lock();m=base.read(OUT/'manifest.json')
    for p,h in m['code_sha256'].items():assert base.sha(base.ROOT/p)==h,p
    for path,key in ((SHORT/'manifest.json','short_manifest_sha256'),(SHORT/'summary.json','short_summary_sha256'),
                     (SHORT/'low_gate/step108.pt','prefix_checkpoint_sha256'),(OUT/'prefix_training.jsonl','prefix_trace_sha256'),
                     (OUT/'prefix_step108.pt','local_prefix_copy_sha256'),(base.OUT/'random_tape.pt','random_tape_sha256'),
                     (base.OUT/'cache_receipt.json','cache_receipt_sha256')):assert base.sha(path)==m[key],str(path)
    return m


def train(resume=False):
    m=lock();frames=base.source_frames();tape=torch.load(base.OUT/'random_tape.pt',map_location='cpu',weights_only=False)
    receipt=base.read(base.OUT/'cache_receipt.json');actor=base.load_actor();policy=actor._model;before=base.native_snapshot(policy)
    bridge=short.initial_bridge();opt=make_optimizer(bridge,.1);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=810,eta_min=0.)
    dest=OUT/'checkpoints';dest.mkdir(exist_ok=True);latest=dest/'latest.pt';log=OUT/'training.jsonl'
    if resume:
        state=torch.load(latest,map_location='cpu',weights_only=False);assert state['manifest_sha256']==base.sha(OUT/'manifest.json')
        start=state['completed_updates']
        previous=log.read_text();(OUT/f'resume_trace_{time.time_ns()}.jsonl').write_text(previous)
        kept=[x for x in previous.splitlines() if json.loads(x)['update']<=start];assert len(kept)==start
        log.write_text(''.join(x+'\n' for x in kept))
    else:
        assert not log.exists() and not latest.exists()
        state=torch.load(OUT/'prefix_step108.pt',map_location='cpu',weights_only=False)
        assert state['manifest_sha256']==m['short_manifest_sha256'];start=108
        log.write_bytes((OUT/'prefix_training.jsonl').read_bytes())
    restored=restore_training_state(bridge,opt,sched,state,start)
    for group,old_group in zip(opt.param_groups,state['optimizer']['param_groups']):
        for param,old_id in zip(group['params'],old_group['params']):
            for key in ('step','exp_avg','exp_avg_sq'):
                assert torch.equal(opt.state[param][key].detach().cpu(),state['optimizer']['state'][old_id][key].detach().cpu())
    for name,param in bridge.named_parameters():assert torch.equal(param.detach().cpu(),state['bridge'][name]),name
    for name,value in bridge.named_buffers():assert torch.equal(value.detach().cpu(),state['bridge'][name]),name
    if not resume:
        assert base.model_hash(bridge)==base.read(SHORT/'low_gate/probe_step108.json')['bridge_sha256']
        expected=.001*(1+math.cos(math.pi*108/810))/2
        assert abs(opt.param_groups[0]['lr']-expected)<1e-15
    restored.update(prefix_checkpoint_sha256=m['prefix_checkpoint_sha256'],manifest_sha256=base.sha(OUT/'manifest.json'))
    base.write(OUT/('restore_resume_audit.json' if resume else 'restore_audit.json'),restored)
    params=list(bridge.parameters());names=dict(bridge.named_parameters())
    group_names={g['name']:[k for k,p in names.items() if any(p is x for x in g['params'])] for g in opt.param_groups}
    groups=parent.make_groups(tape,8);draws=sum(len(rs) for _,rs in groups[:start]);started=time.monotonic()
    assert draws==sum(len(x['draw_indices']) for x in m['group_schedule'][:start])
    with log.open('a',buffering=1) as stream:
        for index,(epoch,rows) in enumerate(groups[start:],start+1):
            tick=time.monotonic();description=[describe(r) for r in rows];expected=m['group_schedule'][index-1]
            assert expected['update']==index and short.digest(description)==expected['data_sha256']
            c=short.merged(policy,frames,rows,receipt);previous={k:p.detach().clone() for k,p in names.items()}
            vals=short.backward(policy,bridge,c)
            gn={g['name']:short.magnitude(short.vector([p.grad for p in g['params']])) for g in opt.param_groups}
            n=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);lr={g['name']:g['lr'] for g in opt.param_groups}
            opt.step();sched.step()
            assert all(torch.isfinite(p).all() for p in params) and all(p.grad is None for p in policy.parameters())
            updates={group:short.magnitude(short.vector([names[k].detach()-previous[k] for k in keys])) for group,keys in group_names.items()}
            draws+=len(rows)
            record=dict(update=index,epoch=epoch+1,draws=draws,draw_indices=[r['draw'] for r in rows],data_sha256=expected['data_sha256'],
                feature_bg=vals[0],action_bg=vals[1],feature_clean=vals[2],action_clean=vals[3],
                loss=vals[0]+base.LAMBDA_ACTION*vals[1]+vals[2]+base.LAMBDA_ACTION*vals[3],lr=lr,
                group_gradient_norm_before_clip=gn,global_gradient_norm_before_clip=float(n),group_update_norm=updates,
                seconds=time.monotonic()-tick,phase='continuation',manifest_sha256=base.sha(OUT/'manifest.json'))
            stream.write(json.dumps(record,allow_nan=False)+'\n');del c,previous
            epoch_end=draws%214==0
            if index==start+1 or index%25==0 or epoch_end:
                saved=dict(bridge=bridge.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),completed_updates=index,draws=draws,
                    manifest_sha256=base.sha(OUT/'manifest.json'),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),final=index==810)
                base.save_atomic(saved,latest)
                base.write(OUT/'status.json',dict(stage='TRAINING',updates=index,total_updates=810,new_updates=index-108,draws=draws,total_draws=6420,
                    epoch=epoch+1,last_loss=record['loss'],seconds_this_process=time.monotonic()-started))
                print('FULL_GATE_UPDATE',index,draws,'epoch',epoch+1,'loss',record['loss'],flush=True)
            if epoch_end:
                base.check_native(policy,before);base.save_once(saved,dest/f'epoch{epoch+1:02d}.pt')
    base.check_native(policy,before);assert draws==6420
    final=dest/'epoch30.pt';assert torch.load(final,map_location='cpu',weights_only=False)['completed_updates']==810
    old_out=short.OUT
    try:
        short.OUT=OUT
        short.probe(policy,bridge,frames,tape,receipt,m,810,OUT/'fixed_source_probe810.json')
    finally:short.OUT=old_out
    base.check_native(policy,before)
    records=[json.loads(x) for x in log.read_text().splitlines()]
    assert len(records)==810 and [r['update'] for r in records]==list(range(1,811))
    assert [i for r in records for i in r['draw_indices']]==list(range(6420))
    for row,expected in zip(records,m['group_schedule']):
        assert row['data_sha256']==expected['data_sha256']
        assert all(math.isfinite(row[k]) for k in ('feature_bg','action_bg','feature_clean','action_clean','loss','global_gradient_norm_before_clip','seconds'))
        assert all(math.isfinite(v) for v in row['lr'].values())
    audit=dict(status='TRAINING_RECORD_AUDIT_PASS_NOT_METHOD_ADMISSION',updates=810,source_draws=6420,prefix_updates=108,new_updates=702,
        prefix_trace_sha256=m['prefix_trace_sha256'],full_trace_sha256=base.sha(log),draw_order_exact=True,step_data_hashes_exact=True,
        all_scalar_records_finite=True,prefix_checkpoint_steps=m['prefix_available_steps'],new_epoch_checkpoints=[p.name for p in sorted(dest.glob('epoch*.pt'))],
        final_checkpoint_sha256=base.sha(final),manifest_sha256=base.sha(OUT/'manifest.json'))
    base.write(OUT/'training_record_audit.json',audit)
    base.write(OUT/'training_complete.json',dict(status='BATCH_B0_TRAINING_COMPLETE_NOT_EVALUATED',experiment='gate_lr_0.1_full',updates=810,
        continuation_updates=702,draws=6420,new_draws=5564,epochs=30,batch_size=8,manifest_sha256=base.sha(OUT/'manifest.json'),
        final_checkpoint_sha256=base.sha(final),base_parameters_buffers_versions_unchanged=True,no_dev_no_blind=True))
    base.write(OUT/'status.json',dict(stage='TRAINING_COMPLETE_AWAITING_SOURCE_EVALUATION',updates=810,draws=6420))
    print('FULL_GATE_TRAINING_COMPLETE',base.sha(final),flush=True)


def pipeline():
    prepare()
    for script,args in (('scripts/run_b0_gate_full.py',['train']),('scripts/eval_b0_gate_full.py',['all'])):
        name='training' if args==['train'] else 'evaluation'
        with (OUT/f'{name}.log').open('x') as log:
            code=subprocess.run([sys.executable,str(base.ROOT/script),*args],cwd=base.ROOT,stdout=log,stderr=subprocess.STDOUT).returncode
        if code:raise RuntimeError(f'{name} failed:{code};see {name}.log')
    print('FULL_GATE_PIPELINE_COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','train','all'));p.add_argument('--resume',action='store_true');a=p.parse_args()
    try:
        if a.stage=='all':pipeline()
        elif a.stage=='train':train(a.resume)
        else:prepare()
    except Exception:
        OUT.mkdir(exist_ok=True);base.write(OUT/'failure.json',dict(stage=a.stage,error=traceback.format_exc(),no_automatic_retry=True));raise
