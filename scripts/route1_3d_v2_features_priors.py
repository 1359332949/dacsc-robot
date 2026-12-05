"""Frozen native feature cache and source-only priors; stops below80% activation."""
import json
from pathlib import Path
import time
import numpy as np
import torch
from preflight_dacsc_v3_c0 import ROOT,sha,write
from audit_smolvla_causal_source import load_actor,model_hash,buffers_hash,BASE_HASH,batch_to_cuda
from dacsc.post_action_tape import NativePostCache,batch_digest,tensor_digest,capture_native_post,cached_native_action
from dacsc.route1_priors import loto_priors,scores

OUT=ROOT/'runs/dacsc_route1_3d_v2'


def load_input(task,row,batches):
    from roboeval.policies.smolvla import SmolVLAPolicy
    path=OUT/'rgb'/f'task{task}'/row['path'];assert sha(path)==row['sha256']
    batch=dict(batches[row['frame']])
    with np.load(path) as z:
        for view,key in enumerate(('observation.images.image','observation.images.image2')):
            image=SmolVLAPolicy._prep_image(z['rgb'][view]).astype(np.float32)/255
            batch[key]=torch.from_numpy(image).permute(2,0,1)[None]
    return batch


def feature_cache(policy,batch):
    prepared=policy._prepare_batch(dict(batch));images,_=policy.prepare_images(prepared)
    assert len(images)==2
    with torch.no_grad():features=[policy.model.vlm_with_expert.embed_image(im).detach().cpu().clone() for im in images]
    assert all(tuple(f.shape)==(1,64,960) and f.dtype==torch.bfloat16 for f in features)
    return dict(input_sha256=batch_digest(batch),image_hashes=[tensor_digest(im) for im in images],features=features)


def as_native(raw,noise,normalized=None,actions=None):
    return NativePostCache(raw['input_sha256'],tensor_digest(noise),raw['image_hashes'],[f.cuda() for f in raw['features']],
        torch.zeros((1,50,32),device='cuda') if normalized is None else normalized,
        torch.zeros((1,50,7),device='cuda') if actions is None else actions)


class LeafFeatures:
    def __init__(self):self.leaves=[]
    def __call__(self,x):
        leaf=x.detach().clone().requires_grad_(True);self.leaves.append(leaf);return leaf


def correlation(a,b):
    a=a.double().flatten();b=b.double().flatten();a=a-a.mean();b=b-b.mean();d=a.norm()*b.norm()
    return float(a@b/d) if d>0 else None


def main():
    summary=json.loads((OUT/'render_summary.json').read_text());assert summary['status']=='PASS_BOUNDED_RENDER_ONLY'
    assert json.loads((OUT/'validation_render_summary.json').read_text())['status']=='PASS_BOUNDED_RENDER_ONLY'
    dest=OUT/'features';assert not dest.exists();dest.mkdir()
    actor=load_actor();policy=actor._model;assert model_hash(policy)==BASE_HASH
    before=(buffers_hash(policy),[p._version for p in policy.parameters()]);started=time.monotonic()
    inputrows=[];clean={};bg=[]
    for task in range(10):
        td=OUT/'rgb'/f'task{task}';receipt=json.loads((td/'receipt.json').read_text())
        assert sha(td/'receipt.json')==summary['receipts_sha256'][str(task)]
        assert receipt['script_sha256']==sha(ROOT/'scripts/route1_3d_v2_render.py')
        batches=torch.load(td/'archived_batches.pt',map_location='cpu',weights_only=False)['batches']
        rows=json.loads((td/'inputs.json').read_text())['rows']
        for row in rows:
            batch=batch_to_cuda(load_input(task,row,batches));raw=feature_cache(policy,batch)
            name=f"t{task}_f{row['frame']}_{row['family']}_{row['scope']}.pt";path=dest/name;torch.save(raw,path)
            record=dict(**row,feature_path=name,feature_sha256=sha(path));inputrows.append(record)
            if row['family']=='clean':clean[task,row['frame']]=(raw,row)
            else:bg.append(record)
        print('ROUTE1_FEATURE_TASK',task,'inputs',len(inputrows),flush=True)
    assert len(inputrows)==2280 and len(clean)==120 and len(bg)==2160
    write(OUT/'feature_inputs.json',dict(rows=inputrows))
    clean_m=[];clean_s=[];jac=[];frame_tasks=[];jrecords=[]
    for task in range(10):
        td=OUT/'rgb'/f'task{task}';batches=torch.load(td/'archived_batches.pt',map_location='cpu',weights_only=False)['batches']
        for frame in range(12):
            raw,row=clean[task,frame];batch=batch_to_cuda(load_input(task,row,batches));noise=torch.randn((1,50,32),generator=torch.Generator(device='cpu').manual_seed(0)).cuda()
            native=capture_native_post(policy,batch,noise)
            assert all(torch.equal(a.cpu(),b) for a,b in zip(native.features,raw['features']))
            leaves=LeafFeatures();actions,normal,_,counts=cached_native_action(policy,batch,as_native(raw,noise),noise,leaves)
            assert torch.equal(actions.detach(),native.actions) and torch.equal(normal.detach(),native.normalized)
            assert len(leaves.leaves)==2
            executed=actions.clamp(-1,1)[0,0,:6];energy=[torch.zeros(960,dtype=torch.float64,device='cuda') for _ in range(2)]
            scales=(.05,.05,.05,.5,.5,.5)
            for axis in range(6):
                gradients=torch.autograd.grad(executed[axis],leaves.leaves,retain_graph=axis<5,allow_unused=False)
                for view,g in enumerate(gradients):
                    assert torch.isfinite(g).all();energy[view]+=(g[0].double()*scales[axis]).square().mean(0)
            feature=torch.cat(raw['features'],0).float();clean_m.append(feature.mean(1));clean_s.append(torch.sqrt(feature.var(1,unbiased=False)+1e-6))
            jac.append(torch.stack(energy).cpu());frame_tasks.append(task)
            assert all(p.grad is None for p in policy.parameters())
            jrecords.append(dict(task=task,frame=frame,native_primal_bit_exact=True,counts=counts,noise_sha256=tensor_digest(noise),energy_sum=[float(e.sum()) for e in energy]))
            print('ROUTE1_JACOBIAN',task,frame,flush=True)
            del actions,normal,leaves,gradients,native
        write(OUT/'jacobian_progress.json',dict(rows=jrecords))
    m=torch.stack(clean_m);s=torch.stack(clean_s);jac=torch.stack(jac);energy_sum=torch.zeros((120,2,960),dtype=torch.float64);visible_count=torch.zeros((120,2),dtype=torch.float64)
    for row in bg:
        raw=torch.load(dest/row['feature_path'],map_location='cpu',weights_only=False);cleanraw=clean[row['task'],row['frame']][0];i=row['task']*12+row['frame']
        for view in range(2):
            if row['visible_effect'][view]:
                delta=raw['features'][view][0].double()-cleanraw['features'][view][0].double();energy_sum[i,view]+=delta.square().mean(0);visible_count[i,view]+=1
    priors,diagnostic=loto_priors(torch.tensor(frame_tasks),m,s,energy_sum,visible_count,jac)
    activations=[];on=torch.zeros(2,dtype=torch.long);total=torch.zeros(2,dtype=torch.long)
    for row in bg:
        raw=torch.load(dest/row['feature_path'],map_location='cpu',weights_only=False);f=torch.cat(raw['features'],0).float()
        score=scores(f.mean(1),torch.sqrt(f.var(1,unbiased=False)+1e-6),priors);active=score>priors['tau_src']
        mask=torch.tensor(row['visible_effect']);on+=(active&mask).long();total+=mask.long()
        activations.append(dict(task=row['task'],frame=row['frame'],family=row['family'],scope=row['scope'],visible_effect=row['visible_effect'],score=score.tolist(),active=active.tolist()))
    rates=on.double()/total;passed=bool((rates>=.8).all())
    folds=[]
    for fold in diagnostic['folds']:
        held=fold['held_task'];active_count=torch.zeros(2,dtype=torch.long);visible=torch.zeros(2,dtype=torch.long)
        for row in [r for r in bg if r['task']==held]:
            raw=torch.load(dest/row['feature_path'],map_location='cpu',weights_only=False);f=torch.cat(raw['features'],0).float()
            score=scores(f.mean(1),torch.sqrt(f.var(1,unbiased=False)+1e-6),fold['priors']);mask=torch.tensor(row['visible_effect'])
            active_count+=((score>priors['tau_src'])&mask).long();visible+=mask.long()
        folds.append(dict(held_task=held,fit_tasks=fold['fit_tasks'],fit_frames=fold['fit_frames'],
            pi_correlation=[correlation(fold['priors']['pi_prior'][v],priors['pi_prior'][v]) for v in range(2)],
            u_prob_correlation=[correlation(fold['priors']['u_prob'][v],priors['u_prob'][v]) for v in range(2)],
            oof_bg_rate=(active_count.double()/visible).tolist()))
    clean_score=scores(m,s,priors)
    torch.save(dict(priors=priors,clean_m=m,clean_s=s,jacobian_channel_energy=jac,bg_energy_sum=energy_sum,bg_visible_count=visible_count,diagnostic=diagnostic),OUT/'source_priors.pt')
    write(OUT/'activation_rows.json',dict(rows=activations))
    assert model_hash(policy)==BASE_HASH and before==(buffers_hash(policy),[p._version for p in policy.parameters()])
    write(OUT/'prior_summary.json',dict(status='PASS_SOURCE_ACTIVATION_PREFLIGHT' if passed else 'STOP_SOURCE_ACTIVATION_LT80',
        source_frames=120,feature_inputs=2280,tau=priors['tau_src'].tolist(),kappa=priors['kappa_src'].tolist(),
        visible=total.tolist(),activated=on.tolist(),activation_rate=rates.tolist(),minimum_required=.8,
        clean_deadzone_rate=(clean_score<=priors['tau_src']).float().mean(0).tolist(),folds=folds,
        source_prior_sha256=sha(OUT/'source_priors.pt'),code_sha256=sha(__file__),unchanged_parameters_buffers_versions=True,
        no_validation_or_historical_geometry_used_for_priors=True,training_updates=0,seconds=time.monotonic()-started,
        jacobian_scope='first6 unclipped-to-clipped native commands; .05 xyz/.5 rotation scaling after BF16 VJP, same census convention'))
    print((OUT/'prior_summary.json').read_text(),flush=True)

if __name__=='__main__':main()
