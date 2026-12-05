"""Read-only source checkpoints/gradient audit. No optimizer, target data or new training."""
import dataclasses,json,time
from pathlib import Path
import numpy as np
import torch
import train_dacsc_b0 as base
from benchmark_dacsc_b0_batches import combine,batch_terms
from dacsc.post_bridge import PostConnectorBridge

TRAIN=base.OUT.parent/'dacsc_b0_batch_v1'
OUT=base.OUT.parent/'dacsc_b0_v2_source_audit_v1'
EPOCHS=(1,5,10,14,15,24,30)


def norm(x):return float(torch.linalg.vector_norm(x.detach().double()))


def cpu_audit():
    bridge=PostConnectorBridge();names=list(dict(bridge.named_parameters()))
    init=torch.load(base.PREFLIGHT/'initial_bridge.pt',map_location='cpu',weights_only=False)['state_dict']
    cache=torch.load(base.OUT/'cache/draw00000.pt',map_location='cpu',weights_only=False)['bg_cache']
    tape=torch.load(base.OUT/'random_tape.pt',map_location='cpu',weights_only=False)
    row=tape[0];clean=torch.load(base.OUT/f"cache/clean_t{row['task']}_f{row['frame']}.pt",map_location='cpu',weights_only=False)['cache']
    rows=[json.loads(x) for x in (TRAIN/'training.jsonl').read_text().splitlines()]
    history=[]
    for epoch in EPOCHS:
        group=[r for r in rows if r['epoch']==epoch];weight=sum(r['batch_size'] for r in group)
        means={k:sum(r[k]*r['batch_size'] for r in group)/weight for k in ('loss','feature_bg','action_bg','feature_clean','action_clean')}
        history.append(dict(epoch=epoch,weighted_means=means,mean_grad_norm=float(np.mean([r['grad_norm_before_clip'] for r in group])),
            first_lr=group[0]['lr'],last_lr=group[-1]['lr'],mean_lr=float(np.mean([r['lr'] for r in group])),
            clean_scalar_share=(means['feature_clean']+base.LAMBDA_ACTION*means['action_clean'])/means['loss']))
    snapshots=[]
    for epoch in (0,)+EPOCHS:
        path=base.PREFLIGHT/'initial_bridge.pt' if epoch==0 else TRAIN/'checkpoints'/f'epoch{epoch:02d}.pt'
        state=torch.load(path,map_location='cpu',weights_only=False)
        sd=state['state_dict'] if epoch==0 else state['bridge'];bridge.load_state_dict(sd);bridge.zero_grad(set_to_none=True)
        stats=dict(epoch=epoch,checkpoint_sha256=base.sha(path),up_weight_norm=norm(bridge.up.weight),
            up_bias_norm=norm(bridge.up.bias),non_up_parameter_delta_norm=norm(torch.cat([(sd[k]-init[k]).flatten() for k in names if not k.startswith('up.')])) )
        if epoch:
            ids=[i for g in state['optimizer']['param_groups'] for i in g['params']]
            assert len(ids)==len(names)
            moments={name:dict(first_moment_norm=norm(state['optimizer']['state'][i]['exp_avg']),
                second_moment_norm=norm(state['optimizer']['state'][i]['exp_avg_sq']),step=float(state['optimizer']['state'][i]['step'])) for name,i in zip(names,ids)}
            stats['upstream_moment_examples']={k:moments[k] for k in ('down.weight','qkv.weight','ffn.0.weight','token_gate.weight','channel_gate.weight')}
            stats['non_up_nonzero_first_moments']=sum(v['first_moment_norm']>0 for k,v in moments.items() if not k.startswith('up.'))
        activity=[]
        for x in cache.features:
            captured={}
            handles=[bridge.up.register_forward_hook(lambda m,a,o:captured.update(residual=o.detach())),
                     bridge.token_gate.register_forward_hook(lambda m,a,o:captured.update(token_gate=o.detach().sigmoid())),
                     bridge.channel_gate.register_forward_hook(lambda m,a,o:captured.update(channel_gate=o.detach().sigmoid()))]
            with torch.no_grad():fixed=bridge(x)
            for h in handles:h.remove()
            delta=fixed.float()-x.float();res=captured['residual'].float()
            activity.append(dict(changed_bf16_fraction=float((fixed!=x).float().mean()),effective_delta_rms=float(delta.square().mean().sqrt()),
                fp32_residual_rms=float(res.square().mean().sqrt()),token_gate_mean=float(captured['token_gate'].mean()),channel_gate_mean=float(captured['channel_gate'].mean())))
        stats['fixed_source_bg_activity']=activity
        f=sum((bridge(x).float()-y.float()).square().mean()/(y.float().var(unbiased=False)+1e-6) for x,y in zip(cache.features,clean.features))/2
        f.backward();stats['feature_only_source_grad_norms']={k:norm(p.grad) for k,p in bridge.named_parameters()}
        snapshots.append(stats)
    return dict(epoch_history=history,checkpoints=snapshots,note='Feature-only CPU probe uses one fixed source BG condition;Adam moments establish past gradients,parameter drift alone would also include weight decay.')


def source_gradients():
    actor=base.load_actor();policy=actor._model;before=base.native_snapshot(policy)
    bridge=PostConnectorBridge().cuda().train()
    bridge.load_state_dict(torch.load(TRAIN/'checkpoints/epoch30.pt',map_location='cpu',weights_only=False)['bridge'])
    bh=base.model_hash(bridge);frames=base.source_frames();tape=torch.load(base.OUT/'random_tape.pt',map_location='cpu',weights_only=False)
    params=list(bridge.parameters());result=[]
    for offset in (0,14*214,29*214):
        selected=tape[offset:offset+8];cases=[]
        for row in selected:
            batch,masks,h=frames[row['task'],row['frame']];obj=torch.load(base.OUT/f"cache/draw{row['draw']:05d}.pt",map_location='cpu',weights_only=False)
            assert h==row['source_frame_sha256']==obj['source_frame_sha256']
            assert row['spec_sha256']==obj['spec_sha256']==[s.digest() for s in row['specs']]
            cc=torch.load(base.OUT/f"cache/clean_t{row['task']}_f{row['frame']}.pt",map_location='cpu',weights_only=False)['cache']
            target=dataclasses.replace(base.gpu_cache(cc),noise_sha256=obj['noise_sha256'],normalized=obj['teacher_normalized'].cuda(),actions=obj['teacher_actions'].cuda())
            cases.append(dict(clean=base.batch_to_cuda(batch),bg=base.batch_to_cuda(base.altered(batch,masks,row['specs'])),
                noise=row['noise'].cuda(),target=target,bg_cache=base.gpu_cache(obj['bg_cache'])))
        c=combine(policy,cases);values=[];grads=[]
        for batch,cache in ((c['bg'],c['bg_cache']),(c['clean'],c['target'])):
            loss,f,a,pred=batch_terms(policy,batch,cache,c['target'],c['noise'],bridge)
            values.extend([float(f.detach()),float(a.detach())])
            gf=torch.autograd.grad(f,params,retain_graph=True);ga=torch.autograd.grad(a,params)
            grads.extend([torch.cat([g.detach().cpu().double().flatten() for g in group]) for group in (gf,ga)])
            del loss,f,a,pred,gf,ga
        assert all(torch.isfinite(g).all() for g in grads)
        bg=grads[0]+base.LAMBDA_ACTION*grads[1];clean=grads[2]+base.LAMBDA_ACTION*grads[3]
        nb,nc=norm(bg),norm(clean)
        cosine=float(torch.dot(bg,clean)/(torch.linalg.vector_norm(bg)*torch.linalg.vector_norm(clean))) if nb*nc else None
        row=dict(draw_indices=[r['draw'] for r in selected],values=dict(zip(('F_BG','A_BG','F_Clean','A_Clean'),values)),
            raw_grad_norms=dict(zip(('F_BG','A_BG','F_Clean','A_Clean'),map(norm,grads))),
            clean_scalar_share=(values[2]+base.LAMBDA_ACTION*values[3])/(values[0]+base.LAMBDA_ACTION*values[1]+values[2]+base.LAMBDA_ACTION*values[3]),
            weighted_bg_grad_norm=nb,weighted_clean_grad_norm=nc,clean_to_bg_grad_norm=nc/nb if nb else None,bg_clean_gradient_cosine_fp64=cosine)
        result.append(row);print('SOURCE_GRADIENT_BATCH',json.dumps(row),flush=True)
        del cases,c,grads,bg,clean
    base.check_native(policy,before);assert base.model_hash(bridge)==bh
    return result


def main():
    OUT.mkdir(exist_ok=True);assert not (OUT/'summary.json').exists()
    base.lock();start=time.monotonic();cpu=cpu_audit();base.write(OUT/'checkpoint_audit.json',cpu)
    print('CPU_CHECKPOINT_AUDIT_COMPLETE',flush=True)
    grad=source_gradients()
    result=dict(status='SOURCE_ONLY_READ_ONLY_AUDIT_COMPLETE',optimizer_steps=0,no_new_training=True,no_target_metrics_no_dev_no_blind=True,
        final_checkpoint_sha256=base.sha(TRAIN/'checkpoints/epoch30.pt'),script_sha256=base.sha(Path(__file__)),
        cpu_audit=cpu,source_full_loss_gradient_batches=grad,seconds=time.monotonic()-start,
        limitations='Exploratory fixed source probes at final weights,not historical per-step training gradients or a causal ablation. No evaluation actions were accessed.')
    base.write(OUT/'summary.json',result);print('SOURCE_AUDIT_COMPLETE',flush=True)


if __name__=='__main__':main()
