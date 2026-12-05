"""Fixed matched 810-step arms, unlocked only by source activation and native preflight."""
import argparse
import dataclasses
from functools import lru_cache
import json
from pathlib import Path
import time
import numpy as np
import torch
from preflight_dacsc_v3_c0 import ROOT,sha,write
from audit_smolvla_causal_source import load_actor,model_hash,buffers_hash,BASE_HASH,batch_to_cuda
from dacsc.post_action_tape import batch_digest,tensor_digest,capture_native_post,cached_native_action,NativePostCache
from dacsc.post_bridge import PostConnectorBridge
from dacsc.dacsc_channel_bridge import DACSCChannelBridge,ViewRoutedBridge
from route1_3d_v2_features_priors import load_input,as_native
from benchmark_dacsc_b0_batches import collate,make_cache

OUT=ROOT/'runs/dacsc_route1_3d_v2';LAMBDA_ACTION=.10331801156527444


def atomic(obj,path):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.pending');torch.save(obj,tmp);tmp.replace(path)


def lock_priors():
    m=json.loads((OUT/'prior_summary.json').read_text());assert m['status']=='PASS_SOURCE_ACTIVATION_PREFLIGHT'
    assert min(m['activation_rate'])>=.8 and sha(OUT/'source_priors.pt')==m['source_prior_sha256']
    assert m['code_sha256']==sha(ROOT/'scripts/route1_3d_v2_features_priors.py')
    return m


def construct(arm):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        if arm=='c':model=PostConnectorBridge()
        else:
            priors=torch.load(OUT/'source_priors.pt',map_location='cpu',weights_only=False)['priors']
            model=DACSCChannelBridge(priors)
    return model


def snapshot(policy):return model_hash(policy),buffers_hash(policy),[p._version for p in policy.parameters()],[b._version for b in policy.buffers()]
def check_native(policy,before,full=False):
    assert [p._version for p in policy.parameters()]==before[2]
    assert [b._version for b in policy.buffers()]==before[3]
    assert all(p.grad is None for p in policy.parameters())
    if full:assert snapshot(policy)==before


class Inputs:
    def __init__(self):
        records=json.loads((OUT/'feature_inputs.json').read_text())['rows']
        assert len(records)==2280
        self.rows={(r['task'],r['frame'],r['family'],r['scope']):r for r in records}
    @lru_cache(maxsize=10)
    def batches(self,task):
        return torch.load(OUT/'rgb'/f'task{task}'/'archived_batches.pt',map_location='cpu',weights_only=False)['batches']
    @lru_cache(maxsize=512)
    def get(self,task,frame,family,scope):
        row=self.rows[task,frame,family,scope];p=OUT/'features'/row['feature_path'];assert sha(p)==row['feature_sha256']
        raw=torch.load(p,map_location='cpu',weights_only=False);batch=load_input(task,row,self.batches(task))
        assert batch_digest(batch)==raw['input_sha256']
        return batch,raw,row


def raw_case(inputs,row,clean=False):
    return inputs.get(row['task'],row['frame'],'clean' if clean else row['family'],'clean' if clean else row['scope'])


def cached_forward(policy,batch,cache,noise,bridge):
    route=None if bridge is None else ViewRoutedBridge(bridge)
    result=cached_native_action(policy,batch,cache,noise,route)
    if route is not None:assert route.calls==2
    return result


def prepare():
    lock_priors();assert not (OUT/'initial_arm_c.pt').exists()
    inputs=Inputs();actor=load_actor();policy=actor._model;before=snapshot(policy);assert before[0]==BASE_HASH
    models={a:construct(a).cuda().eval() for a in ('c','t')}
    for a,model in models.items():atomic(dict(state_dict=model.cpu().state_dict(),priors_sha256=sha(OUT/'source_priors.pt')),OUT/f'initial_arm_{a}.pt');model.cuda()
    pre=[]
    cases=[(0,0,'clean','clean'),(0,0,'fourier','table-only'),(2,3,'stripes','wall-only'),(5,1,'wood','wall-only'),(7,5,'fourier','wall-only')]
    noise=torch.randn((1,50,32),generator=torch.Generator(device='cpu').manual_seed(0)).cuda()
    for key in cases:
        batch,raw,_=inputs.get(*key);batch=batch_to_cuda(batch);cache=as_native(raw,noise)
        native=capture_native_post(policy,batch,noise)
        for a,model in models.items():
            with torch.no_grad():actions,normal,_,counts=cached_forward(policy,batch,cache,noise,model)
            assert torch.equal(actions,native.actions) and torch.equal(normal,native.normalized)
        bad_noise=noise.clone();bad_noise[0,0,0]+=1
        rejected=False
        try:cached_forward(policy,batch,cache,bad_noise,models['t'])
        except AssertionError:rejected=True
        assert rejected
        bad=dict(batch);bad['observation.images.image']=bad['observation.images.image'].clone();bad['observation.images.image'][0,0,0,0]+=.01
        rejected=False
        try:cached_forward(policy,bad,cache,noise,models['t'])
        except AssertionError:rejected=True
        assert rejected
        pre.append(dict(case=key,native_50x32_and_50x7_bit_exact=True,input_noise_rejected=True,counts=counts))
    check_native(policy,before,True)
    write(OUT/'native_preflight.json',dict(status='PASS_NATIVE_EQUIVALENCE_AND_BINDING',cases=pre,model_unchanged=True,formal_optimizer_updates=0))
    del models
    td=OUT/'teachers';assert not td.exists();td.mkdir();tape=json.loads((OUT/'planned_draws.json').read_text());teacher_rows=[]
    for row in tape:
        batch,raw,source=raw_case(inputs,row,True);gpu=batch_to_cuda(batch)
        noise=torch.randn((1,50,32),generator=torch.Generator(device='cpu').manual_seed(row['noise_seed'])).cuda()
        with torch.no_grad():actions,normal,_,counts=cached_forward(policy,gpu,as_native(raw,noise),noise,None)
        p=td/f"draw{row['draw']:05d}.pt"
        atomic(dict(noise=noise.cpu(),normalized=normal.cpu(),actions=actions.cpu(),input_sha256=raw['input_sha256'],noise_sha256=tensor_digest(noise)),p)
        teacher_rows.append(dict(draw=row['draw'],file_sha256=sha(p),noise_sha256=tensor_digest(noise),input_sha256=raw['input_sha256']))
        check_native(policy,before)
        if (row['draw']+1)%214==0:
            write(OUT/'teacher_progress.json',dict(done=row['draw']+1,total=6420));print('V2_TEACHER',row['draw']+1,flush=True)
    assert len(teacher_rows)==6420;write(OUT/'teacher_receipt.json',dict(rows=teacher_rows))
    groups=[]
    for block in range(30):
        for start in range(0,214,8):
            selected=tape[block*214+start:block*214+min(start+8,214)];proof=[]
            for r in selected:
                _,cr,_=raw_case(inputs,r,True);_,br,_=raw_case(inputs,r)
                proof.append(dict(draw=r['draw'],clean_input_sha256=cr['input_sha256'],bg_input_sha256=br['input_sha256'],teacher=teacher_rows[r['draw']]))
            import hashlib
            groups.append(dict(update=len(groups)+1,block=block,draw_indices=[r['draw'] for r in selected],data_sha256=hashlib.sha256(json.dumps(proof,sort_keys=True).encode()).hexdigest()))
    assert len(groups)==810;write(OUT/'group_schedule.json',dict(rows=groups))
    code=('scripts/route1_3d_v2_train.py','dacsc/dacsc_channel_bridge.py','dacsc/route1_priors.py','dacsc/post_bridge.py','dacsc/post_action_tape.py','scripts/benchmark_dacsc_b0_batches.py','scripts/route1_3d_v2_evaluate.py')
    check_native(policy,before,True)
    write(OUT/'training_seal.json',dict(status='PREPARED_NOT_TRAINED',groups_sha256=sha(OUT/'group_schedule.json'),teachers_sha256=sha(OUT/'teacher_receipt.json'),
        source_priors_sha256=sha(OUT/'source_priors.pt'),draw_sha256=sha(OUT/'planned_draws.json'),initial={a:sha(OUT/f'initial_arm_{a}.pt') for a in ('c','t')},
        code_sha256={p:sha(ROOT/p) for p in code},batch=8,draws=6420,updates=810,lambda_action=LAMBDA_ACTION,teacher_batch=1))


def merged(policy,inputs,rows,teachers):
    individual=[]
    for row in rows:
        cb,cr,_=raw_case(inputs,row,True);bb,br,_=raw_case(inputs,row)
        p=OUT/'teachers'/f"draw{row['draw']:05d}.pt";assert sha(p)==teachers[row['draw']]['file_sha256']
        teacher=torch.load(p,map_location='cpu',weights_only=False);noise=teacher['noise'].cuda();assert tensor_digest(noise)==teacher['noise_sha256']
        clean=batch_to_cuda(cb);bg=batch_to_cuda(bb)
        target=as_native(cr,noise,teacher['normalized'].cuda(),teacher['actions'].cuda())
        individual.append(dict(clean=clean,bg=bg,noise=noise,target=target,bg_cache=as_native(br,noise)))
    clean=collate([r['clean'] for r in individual]);bg=collate([r['bg'] for r in individual]);noise=torch.cat([r['noise'] for r in individual])
    return dict(clean=clean,bg=bg,noise=noise,target=make_cache(policy,clean,[r['target'] for r in individual],noise),
        bg_cache=make_cache(policy,bg,[r['bg_cache'] for r in individual],noise))


def train(arm):
    seal=json.loads((OUT/'training_seal.json').read_text())
    for p,h in seal['code_sha256'].items():assert sha(ROOT/p)==h,p
    for p,h in (('group_schedule.json',seal['groups_sha256']),('teacher_receipt.json',seal['teachers_sha256']),('source_priors.pt',seal['source_priors_sha256'])):assert sha(OUT/p)==h
    dest=OUT/f'arm_{arm}';assert not dest.exists();dest.mkdir()
    actor=load_actor();policy=actor._model;before=snapshot(policy);inputs=Inputs();bridge=construct(arm).cuda().train()
    assert sha(OUT/f'initial_arm_{arm}.pt')==seal['initial'][arm]
    bridge.load_state_dict(torch.load(OUT/f'initial_arm_{arm}.pt',map_location='cpu',weights_only=False)['state_dict'])
    fixed_buffers=buffers_hash(bridge)
    slow=[];fast=[]
    for name,p in bridge.named_parameters():
        (slow if name.startswith('token_gate.') or (arm=='t' and name=='w_align') else fast).append(p)
    opt=torch.optim.AdamW([dict(params=slow,lr=1e-4),dict(params=fast,lr=1e-3)],betas=(.9,.999),eps=1e-8,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=810,eta_min=0.)
    teachers=json.loads((OUT/'teacher_receipt.json').read_text())['rows'];tape=json.loads((OUT/'planned_draws.json').read_text());groups=json.loads((OUT/'group_schedule.json').read_text())['rows']
    params=list(bridge.parameters());started=time.monotonic()
    with (dest/'training.jsonl').open('x',buffering=1) as log:
        for group in groups:
            tick=time.monotonic();rows=[tape[d] for d in group['draw_indices']];case=merged(policy,inputs,rows,teachers);opt.zero_grad(set_to_none=True);vals=[];deadzone={}
            for condition,batch,cache in (('bg',case['bg'],case['bg_cache']),('clean',case['clean'],case['target'])):
                _,normal,fixed,counts=cached_forward(policy,batch,cache,case['noise'],bridge)
                feature=sum(((a.float()-b.float()).square().mean((1,2))/(b.float().var((1,2),unbiased=False)+1e-6)).mean() for a,b in zip(fixed,case['target'].features))/2
                action=(normal[:,:,:7]-case['target'].normalized[:,:,:7]).square().mean();loss=feature+LAMBDA_ACTION*action
                assert torch.isfinite(loss);vals.extend([float(feature.detach()),float(action.detach())]);loss.backward()
                if arm=='t':
                    with torch.no_grad():deadzone[condition]=[float((bridge.score(x,v)<=bridge.tau_src[v]).float().mean()) for v,x in enumerate(cache.features)]
                del loss,feature,action,normal,fixed
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step();scheduler.step()
            assert all(torch.isfinite(p).all() for p in params);check_native(policy,before);assert buffers_hash(bridge)==fixed_buffers
            entry=dict(**group,arm=arm,feature_bg=vals[0],action_bg=vals[1],feature_clean=vals[2],action_clean=vals[3],gradient_norm=float(norm),deadzone=deadzone,
                up_weight_norm=float(bridge.up.weight.detach().norm()),w_align_norm=float(bridge.w_align.detach().norm()) if arm=='t' else None,seconds=time.monotonic()-tick)
            log.write(json.dumps(entry)+'\n');del case
            if group['update']%27==0:
                check_native(policy,before,True)
                path=dest/f"block{group['block']+1:02d}.pt";atomic(dict(bridge=bridge.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),completed_updates=group['update'],cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),path)
                write(dest/'progress.json',dict(update=group['update'],total=810,block=group['block']+1,last=entry,elapsed_seconds=time.monotonic()-started));print('V2_TRAIN_BLOCK',arm,group['block']+1,vals,flush=True)
    check_native(policy,before,True)
    write(dest/'complete.json',dict(status='TRAINED_NOT_EVALUATED',updates=810,draws=6420,final_checkpoint_sha256=sha(dest/'block30.pt'),seconds=time.monotonic()-started,model_parameters_buffers_versions_unchanged=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('prepare','train'));p.add_argument('--arm',choices=('c','t'));a=p.parse_args()
    prepare() if a.phase=='prepare' else train(a.arm)
