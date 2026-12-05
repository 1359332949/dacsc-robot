"""Matched108-step source-only gate learning-rate diagnostic; no target evaluation."""
import argparse,copy,dataclasses,gc,hashlib,json,os,signal,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
import train_dacsc_b0 as base
import train_dacsc_b0_batched as parent
from benchmark_dacsc_b0_batches import combine,batch_terms
from dacsc.b0_gate_optimizer import make_optimizer
from dacsc.post_action_tape import tensor_digest,cached_native_action
from dacsc.post_bridge import PostConnectorBridge

OUT=base.OUT.parent/'dacsc_b0_gate_lr_v1'
CODE=('scripts/run_b0_gate_lr.py','dacsc/b0_gate_optimizer.py','tests/test_b0_gate_optimizer.py','docs/DACSC_B0_GATE_LR_PROTOCOL.md')
ARMS={'control':1.,'low_gate':.1}
MILESTONES=(27,54,108)


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def initial_bridge():
    model=PostConnectorBridge().cuda().train()
    model.load_state_dict(torch.load(base.PREFLIGHT/'initial_bridge.pt',map_location='cpu',weights_only=False)['state_dict'])
    return model


def prepare():
    OUT.mkdir(exist_ok=True);assert not (OUT/'manifest.json').exists()
    old=parent.lock();receipt=base.read(base.OUT/'cache_receipt.json')
    for p,h in receipt['files'].items():assert base.sha(base.OUT/p)==h,p
    tape=torch.load(base.OUT/'random_tape.pt',map_location='cpu',weights_only=False);groups=parent.make_groups(tape,8)[:108]
    assert sum(len(r) for _,r in groups)==856
    probes=[next(r for r in tape if r['task']==t)['draw'] for t in range(10)]
    source=[dict(draw=r['draw'],frame_sha256=r['source_frame_sha256'],spec_sha256=r['spec_sha256'],noise_sha256=tensor_digest(r['noise'])) for r in tape[:856]]
    submitted=base.read(OUT/'submitted_code_receipt.json');hashes={p:base.sha(base.ROOT/p) for p in CODE};assert submitted['code_sha256']==hashes
    m=dict(schema='b0_gate_lr108_v1',source_commit=submitted['git_commit'],code_sha256=hashes,
        parent_manifest_sha256=base.sha(parent.OUT/'manifest.json'),original_manifest_sha256=base.sha(base.OUT/'manifest.json'),
        initial_checkpoint_sha256=base.INITIAL_SHA,cache_receipt_sha256=base.sha(base.OUT/'cache_receipt.json'),random_tape_sha256=old['random_tape_sha256'],
        source_draws=source,probe_draws=probes,gradient_probe_draws=list(range(8)),arms=ARMS,steps=108,draws=856,epochs=4,batch=8,
        schedule_T_max=810,eta_min=0.,lr=.001,lambda_action=base.LAMBDA_ACTION,lambda_clean=1.,milestones=[0,*MILESTONES],
        pair_data_digest=digest(source),no_target_metrics_no_dev_no_blind=True,no_method_admission=True,
        extra_preflight_copy_steps=4,preflight_role='two original+two grouped unit-multiplier clone updates,excluded from108 formal updates')
    base.write(OUT/'manifest.json',m);print('GATE_LR_PROTOCOL_SEALED',base.sha(OUT/'manifest.json'),flush=True)


def lock():
    parent.lock();m=base.read(OUT/'manifest.json')
    for p,h in m['code_sha256'].items():assert base.sha(base.ROOT/p)==h,p
    assert base.sha(parent.OUT/'manifest.json')==m['parent_manifest_sha256']
    assert base.sha(base.OUT/'random_tape.pt')==m['random_tape_sha256']
    assert base.sha(base.OUT/'cache_receipt.json')==m['cache_receipt_sha256']
    assert base.sha(base.PREFLIGHT/'initial_bridge.pt')==m['initial_checkpoint_sha256']
    return m


def make_case(policy,frames,row,receipt):
    key=row['task'],row['frame'];batch,masks,h=frames[key];p=f"cache/draw{row['draw']:05d}.pt"
    assert base.sha(base.OUT/p)==receipt['files'][p]
    obj=torch.load(base.OUT/p,map_location='cpu',weights_only=False)
    assert obj['draw']==row['draw'] and h==row['source_frame_sha256']==obj['source_frame_sha256']
    assert obj['spec_sha256']==row['spec_sha256']==[s.digest() for s in row['specs']]
    noise=row['noise'].cuda();assert tensor_digest(noise)==obj['noise_sha256']
    cc=torch.load(base.OUT/f'cache/clean_t{key[0]}_f{key[1]}.pt',map_location='cpu',weights_only=False)['cache']
    target=dataclasses.replace(base.gpu_cache(cc),noise_sha256=obj['noise_sha256'],normalized=obj['teacher_normalized'].cuda(),actions=obj['teacher_actions'].cuda())
    return dict(clean=base.batch_to_cuda(batch),bg=base.batch_to_cuda(base.altered(batch,masks,row['specs'])),
        target=target,bg_cache=base.gpu_cache(obj['bg_cache']),noise=noise)


def merged(policy,frames,rows,receipt):return combine(policy,[make_case(policy,frames,r,receipt) for r in rows])


def backward(policy,bridge,c):
    bridge.zero_grad(set_to_none=True);vals=[]
    for batch,cache in ((c['bg'],c['bg_cache']),(c['clean'],c['target'])):
        loss,f,a,_=batch_terms(policy,batch,cache,c['target'],c['noise'],bridge)
        assert torch.isfinite(loss);vals.extend([float(f.detach()),float(a.detach())]);loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in bridge.parameters())
    return vals


def vector(grads):return torch.cat([g.detach().cpu().double().flatten() for g in grads])
def magnitude(v):return float(torch.linalg.vector_norm(v))

def full_grad_probe(policy,bridge,c):
    values=[];g=[];params=list(bridge.parameters())
    for batch,cache in ((c['bg'],c['bg_cache']),(c['clean'],c['target'])):
        loss,f,a,pred=batch_terms(policy,batch,cache,c['target'],c['noise'],bridge)
        values.extend([float(f.detach()),float(a.detach())])
        gf=torch.autograd.grad(f,params,retain_graph=True);ga=torch.autograd.grad(a,params)
        g.extend([vector(gf),vector(ga)]);del loss,f,a,pred,gf,ga
    bg=g[0]+base.LAMBDA_ACTION*g[1];clean=g[2]+base.LAMBDA_ACTION*g[3]
    nb,nc=magnitude(bg),magnitude(clean)
    return dict(values=values,raw_grad_norms=dict(zip(('F_BG','A_BG','F_Clean','A_Clean'),map(magnitude,g))),
        weighted_bg_norm=nb,weighted_clean_norm=nc,clean_over_bg=nc/nb if nb else None,
        bg_clean_cosine_fp64=float(torch.dot(bg,clean)/(torch.linalg.vector_norm(bg)*torch.linalg.vector_norm(clean))) if nb*nc else None)


def probe(policy,bridge,frames,tape,receipt,m,step,dest):
    before=(base.model_hash(bridge),base.buffers_hash(bridge),[p._version for p in bridge.parameters()])
    cpu_rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state();rows=[]
    for index in m['probe_draws']:
        row=tape[index];c=make_case(policy,frames,row,receipt)
        for condition,batch,cache in (('clean',c['clean'],c['target']),('bg',c['bg'],c['bg_cache'])):
            captured={'token':[],'channel':[],'full':[],'branch':[]}
            def tok(mod,args,out):captured['token'].append(out.detach().sigmoid())
            def channel(mod,args,out):captured['channel'].append(out.detach().sigmoid())
            def up(mod,args,out):
                captured['full'].append(out.detach())
                with torch.no_grad():captured['branch'].append(torch.nn.functional.linear(args[0].detach(),bridge.up.weight,bias=None))
            handles=[bridge.token_gate.register_forward_hook(tok),bridge.channel_gate.register_forward_hook(channel),bridge.up.register_forward_hook(up)]
            try:
                with torch.inference_mode():
                    actions,normalized,fixed,_=cached_native_action(policy,batch,cache,c['noise'],bridge)
                    f=sum((a.float()-b.float()).square().mean()/(b.float().var(unbiased=False)+1e-6) for a,b in zip(fixed,c['target'].features))/2
                    a=(normalized[:,:,:7]-c['target'].normalized[:,:,:7]).square().mean()
                    observed=actions[0,:,:7].clamp(-1,1).float().cpu().numpy().astype(np.float64)
                    teacher=c['target'].actions[0,:,:7].clamp(-1,1).float().cpu().numpy().astype(np.float64)
                    frozen=cache.actions[0,:,:7].clamp(-1,1).float().cpu().numpy().astype(np.float64)
                    gates=torch.cat([x.flatten() for x in captured['token']]).cpu().double()
                    channels=torch.cat([x.flatten() for x in captured['channel']]).cpu().double()
                    rows.append(dict(task=row['task'],frame=row['frame'],draw=index,condition=condition,feature=float(f),action=float(a),
                        xyz_first_error=float(np.linalg.norm(observed[0,:3]-teacher[0,:3])),rotation_first_error=float(np.linalg.norm(observed[0,3:6]-teacher[0,3:6])),
                        xyz_full50_mean=float(np.linalg.norm(observed[:,:3]-teacher[:,:3],axis=-1).mean()),
                        frozen_xyz_first_error=float(np.linalg.norm(frozen[0,:3]-teacher[0,:3])),
                        token_gate_mean=float(gates.mean()),token_gate_below_1e_3=float((gates<.001).double().mean()),channel_gate_mean=float(channels.mean()),
                        full_residual_rms=float(torch.cat([x.flatten().double().cpu() for x in captured['full']]).square().mean().sqrt()),
                        conditional_branch_rms=float(torch.cat([x.flatten().double().cpu() for x in captured['branch']]).square().mean().sqrt()),
                        up_bias_rms=float(bridge.up.bias.detach().cpu().double().square().mean().sqrt())))
            finally:
                for handle in handles:handle.remove()
            del captured,actions,normalized,fixed
        del c
    c=merged(policy,frames,tape[:8],receipt);gradient=full_grad_probe(policy,bridge,c);del c
    assert before==(base.model_hash(bridge),base.buffers_hash(bridge),[p._version for p in bridge.parameters()])
    assert torch.equal(cpu_rng,torch.get_rng_state()) and torch.equal(cuda_rng,torch.cuda.get_rng_state())
    summary={condition:{key:float(np.mean([r[key] for r in rows if r['condition']==condition])) for key in
        ('feature','action','xyz_first_error','rotation_first_error','xyz_full50_mean','frozen_xyz_first_error','token_gate_mean','token_gate_below_1e_3','channel_gate_mean','full_residual_rms','conditional_branch_rms','up_bias_rms')} for condition in ('clean','bg')}
    result=dict(step=step,manifest_sha256=base.sha(OUT/'manifest.json'),bridge_sha256=before[0],rows=rows,summary=summary,
        fixed_batch_gradient=gradient,parameters_buffers_versions_rng_unchanged=True,scope='Fixed training-source conditions;not validation,geometry,task success or method admission')
    base.write(dest,result);print('SOURCE_PROBE_COMPLETE',step,json.dumps(summary),flush=True)
    return result


def preflight():
    m=lock();assert not (OUT/'preflight.json').exists();frames=base.source_frames();receipt=base.read(base.OUT/'cache_receipt.json')
    tape=torch.load(base.OUT/'random_tape.pt',map_location='cpu',weights_only=False)
    actor=base.load_actor();policy=actor._model;before=base.native_snapshot(policy)
    old=initial_bridge();new=copy.deepcopy(old);initial_hash=base.model_hash(old)
    oa=torch.optim.AdamW(old.parameters(),lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=.01)
    ob=make_optimizer(new,1.);sa=torch.optim.lr_scheduler.CosineAnnealingLR(oa,T_max=810);sb=torch.optim.lr_scheduler.CosineAnnealingLR(ob,T_max=810)
    checks=[]
    for step,(_,rows) in enumerate(parent.make_groups(tape,8)[:2],1):
        c=merged(policy,frames,rows,receipt);va=backward(policy,old,c);vb=backward(policy,new,c)
        assert va==vb and all(torch.equal(a.grad,b.grad) for a,b in zip(old.parameters(),new.parameters()))
        torch.nn.utils.clip_grad_norm_(old.parameters(),1.,error_if_nonfinite=True);torch.nn.utils.clip_grad_norm_(new.parameters(),1.,error_if_nonfinite=True)
        oa.step();ob.step();sa.step();sb.step()
        assert all(torch.equal(a,b) for a,b in zip(old.parameters(),new.parameters()))
        for a,b in zip(old.parameters(),new.parameters()):
            for key in ('step','exp_avg','exp_avg_sq'):assert torch.equal(oa.state[a][key],ob.state[b][key])
        checks.append(dict(copy_update=step,loss_gradient_parameters_adam_states_bit_exact=True));del c
    del old,new,oa,ob
    initial=initial_bridge();assert base.model_hash(initial)==initial_hash
    probe(policy,initial,frames,tape,receipt,m,0,OUT/'probe_step000.json')
    base.check_native(policy,before)
    result=dict(status='PREFLIGHT_PASS',manifest_sha256=base.sha(OUT/'manifest.json'),checks=checks,initial_bridge_sha256=initial_hash,
        shared_initial_probe_sha256=base.sha(OUT/'probe_step000.json'),formal_updates=0,extra_copy_optimizer_updates=4,no_dev_no_blind=True)
    base.write(OUT/'preflight.json',result);print('GATE_LR_PREFLIGHT_PASS',flush=True)


def arm_run(name):
    m=lock();pre=base.read(OUT/'preflight.json');assert pre['status']=='PREFLIGHT_PASS' and pre['manifest_sha256']==base.sha(OUT/'manifest.json')
    dest=OUT/name;dest.mkdir(exist_ok=True);assert not (dest/'training.jsonl').exists()
    frames=base.source_frames();receipt=base.read(base.OUT/'cache_receipt.json');tape=torch.load(base.OUT/'random_tape.pt',map_location='cpu',weights_only=False)
    actor=base.load_actor();policy=actor._model;before=base.native_snapshot(policy)
    bridge=initial_bridge();assert base.model_hash(bridge)==pre['initial_bridge_sha256']
    opt=make_optimizer(bridge,m['arms'][name]);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=810,eta_min=0.)
    torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    params=list(bridge.parameters());names=dict(bridge.named_parameters());group_names={g['name']:[k for k,p in names.items() if any(p is x for x in g['params'])] for g in opt.param_groups}
    base.save_once(dict(bridge=bridge.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),completed_updates=0,
        shared_probe_sha256=pre['shared_initial_probe_sha256'],manifest_sha256=base.sha(OUT/'manifest.json')),dest/'step000.pt')
    initial_probe=base.read(OUT/'probe_step000.json');base.write(dest/'probe_step000.json',initial_probe)
    started=time.monotonic();draw_count=0
    with (dest/'training.jsonl').open('x',buffering=1) as log:
        for index,(epoch,rows) in enumerate(parent.make_groups(tape,8)[:108],1):
            tick=time.monotonic();c=merged(policy,frames,rows,receipt);previous={k:p.detach().clone() for k,p in names.items()}
            vals=backward(policy,bridge,c)
            norms={g['name']:magnitude(vector([p.grad for p in g['params']])) for g in opt.param_groups}
            n=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            lr={g['name']:g['lr'] for g in opt.param_groups};opt.step();sched.step()
            assert all(torch.isfinite(p).all() for p in params) and all(p.grad is None for p in policy.parameters())
            updates={group:magnitude(vector([names[k].detach()-previous[k] for k in keys])) for group,keys in group_names.items()}
            draw_count+=len(rows)
            data_hash=digest([m['source_draws'][r['draw']] for r in rows])
            record=dict(update=index,epoch=epoch+1,draws=draw_count,draw_indices=[r['draw'] for r in rows],data_sha256=data_hash,
                feature_bg=vals[0],action_bg=vals[1],feature_clean=vals[2],action_clean=vals[3],
                loss=vals[0]+base.LAMBDA_ACTION*vals[1]+vals[2]+base.LAMBDA_ACTION*vals[3],lr=lr,
                group_gradient_norm_before_clip=norms,global_gradient_norm_before_clip=float(n),group_update_norm=updates,seconds=time.monotonic()-tick)
            log.write(json.dumps(record,allow_nan=False)+'\n');del c,previous
            if index==1 or index%10==0 or index in MILESTONES:
                base.write(dest/'status.json',dict(stage='TRAINING',arm=name,updates=index,total_updates=108,draws=draw_count,total_draws=856,seconds=time.monotonic()-started))
                print('ARM_PROGRESS',name,index,draw_count,record['loss'],flush=True)
            if index in MILESTONES:
                state=dict(bridge=bridge.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),completed_updates=index,draws=draw_count,
                    manifest_sha256=base.sha(OUT/'manifest.json'),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
                base.save_once(state,dest/f'step{index:03d}.pt')
                base.check_native(policy,before)
                base.write(dest/'status.json',dict(stage='SOURCE_PROBING',arm=name,updates=index,draws=draw_count))
                probe(policy,bridge,frames,tape,receipt,m,index,dest/f'probe_step{index:03d}.json')
        assert draw_count==856
    base.check_native(policy,before)
    base.write(dest/'complete.json',dict(status='SOURCE_DIAGNOSTIC_COMPLETE',arm=name,updates=108,draws=856,
        checkpoint_sha256=base.sha(dest/'step108.pt'),manifest_sha256=base.sha(OUT/'manifest.json'),
        source_only_no_method_admission=True,base_parameters_buffers_versions_unchanged=True,seconds=time.monotonic()-started))
    base.write(dest/'status.json',dict(stage='COMPLETE',arm=name,updates=108,draws=856))


def report():
    m=lock();all_rows={};arms={}
    for name in ARMS:
        d=OUT/name;receipt=base.read(d/'complete.json');assert receipt['updates']==108 and receipt['draws']==856
        rows=[json.loads(x) for x in (d/'training.jsonl').read_text().splitlines()];assert [r['update'] for r in rows]==list(range(1,109))
        assert [i for r in rows for i in r['draw_indices']]==list(range(856))
        for p in (0,*MILESTONES):assert base.read(d/f'probe_step{p:03d}.json')['step']==p
        arms[name]=dict(complete=receipt,probes={str(p):base.read(d/f'probe_step{p:03d}.json') for p in (0,*MILESTONES)})
        all_rows[name]=rows
    assert all(a['data_sha256']==b['data_sha256'] for a,b in zip(all_rows['control'],all_rows['low_gate']))
    result=dict(status='MATCHED_SOURCE_DIAGNOSTIC_COMPLETE',manifest_sha256=base.sha(OUT/'manifest.json'),arms=arms,
        pair_audit=dict(updates_per_arm=108,draws_per_arm=856,all_step_data_hashes_equal=True,draw_order_exact=True),
        no_method_admission_no_geometry_no_target_evaluation=True,no_automatic_next_stage=True)
    base.write(OUT/'summary.json',result);base.write(OUT/'status.json',dict(stage='COMPLETE',source_only=True,updates_per_arm=108,draws_per_arm=856))
    print('MATCHED_SOURCE_GATE_DIAGNOSTIC_COMPLETE',flush=True)


def all_stages():
    prepare();preflight();gc.collect();torch.cuda.empty_cache()
    assert torch.cuda.memory_allocated()<512*2**20,'preflight supervisor retained live model tensors'
    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    assert free>=23000,('insufficient free GPU memory for both fixed B8 arms',free)
    children=[];start=time.monotonic()
    try:
        for name in ARMS:
            dest=OUT/name;dest.mkdir(exist_ok=True)
            log=(dest/'run.log').open('x')
            p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'arm','--arm',name],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            children.append((name,p,log))
        base.write(OUT/'status.json',dict(stage='RUNNING_MATCHED_ARMS',pids={name:p.pid for name,p,_ in children}))
        while any(p.poll() is None for _,p,_ in children):
            failed=[(name,p.returncode) for name,p,_ in children if p.poll() not in (None,0)]
            if failed:raise RuntimeError(f'arm failed:{failed}')
            if time.monotonic()-start>1800:raise TimeoutError('30-minute operational watchdog;no automatic retry')
            time.sleep(2)
        assert all(p.returncode==0 for _,p,_ in children)
        report()
    finally:
        for name,p,log in children:
            if p.poll() is None:os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=15)
            log.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','preflight','arm','report','all'));p.add_argument('--arm',choices=tuple(ARMS));a=p.parse_args()
    try:
        if a.stage=='all':all_stages()
        elif a.stage=='arm':assert a.arm;arm_run(a.arm)
        else:globals()[a.stage]()
    except Exception:
        OUT.mkdir(exist_ok=True);dest=OUT/a.arm if a.arm else OUT;dest.mkdir(exist_ok=True)
        base.write(dest/'failure.json',dict(stage=a.stage,error=traceback.format_exc(),no_automatic_retry=True));raise
