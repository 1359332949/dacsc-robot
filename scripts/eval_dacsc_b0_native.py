"""Final B0 B1-inference source-only gates; reuses the historical32 physical inputs."""
import argparse,gzip,json,time,traceback
from pathlib import Path
import numpy as np
import torch
import train_dacsc_b0 as base
from dacsc.smolvla_causal_probe import ScopedMethods
from dacsc.post_bridge import PostConnectorBridge
from dacsc.procedural_background import TRAIN_FAMILIES,HELDOUT_FAMILIES,RECIPES,sample_spec
from eval_soh_pair_ablation_v1 import errors,response,response_stats
from phase3_smolvla_common import rng_hash

TRAIN=base.OUT.parent/'dacsc_b0_batch_v1';DEST=TRAIN/'evaluation'
PARENT=base.ROOT/'runs/soh_pair_ablation_v1/evaluation'
GEO=base.ROOT/'runs/source_contraction_v1/evaluation.json'
CODE=('scripts/eval_dacsc_b0_native.py','dacsc/post_bridge.py','dacsc/procedural_background.py',
      'scripts/eval_soh_pair_ablation_v1.py','scripts/train_dacsc_b0.py','docs/DACSC_B0_FINAL_PROTOCOL.md')


def prepare():
    DEST.mkdir(exist_ok=True);complete=base.read(TRAIN/'training_complete.json')
    assert complete['status']=='BATCH_B0_TRAINING_COMPLETE_NOT_EVALUATED'
    checkpoint=TRAIN/'checkpoints/epoch30.pt';assert base.sha(checkpoint)==complete['final_checkpoint_sha256']
    assert base.read(PARENT/'independent_audit.json')['status']=='PASS'
    parent_rows=[base.read(p) for p in sorted((PARENT/'samples').glob('*.json'))]
    selected=[r for r in parent_rows if r['category'] in ('clean','style','style_reference','geometry')]
    assert len(selected)==367
    for r in selected:
        assert base.sha(PARENT/'inputs'/f"{r['id']}.pt")==r['input_file_sha256']
        assert base.sha(PARENT/'actions'/f"{r['id']}.npz")==r['action_file_sha256']
    geo=[r for r in base.read(GEO)['geometry'] if r['status']=='VALID']
    assert len(geo)==32 and len({r['task'] for r in geo})==9
    m=dict(schema='b0_final_source_native_v1',checkpoint_sha256=base.sha(checkpoint),
        training_manifest_sha256=base.sha(TRAIN/'manifest.json'),training_complete_sha256=base.sha(TRAIN/'training_complete.json'),
        parent_manifest_sha256=base.sha(PARENT/'manifest.json'),parent_audit_sha256=base.sha(PARENT/'independent_audit.json'),
        geometry_parent_sha256=base.sha(GEO),geometry=geo,
        source_manifest_sha256=base.DATA_SHA,source_audit_sha256=base.AUDIT_SHA,
        parent_samples={r['id']:base.sha(PARENT/'samples'/f"{r['id']}.json") for r in selected},
        expected_samples=527,source_only=True,always_on=True,inference_batch=1,
        seed=0,bootstrap_seed=20261205,bootstrap_draws=10000,code_sha256={p:base.sha(base.ROOT/p) for p in CODE},
        procedure='214Clean+30known-style references/shift+123geometry inputs+160procedural;no new renders/steps/Dev/Blind',
        generators=list(TRAIN_FAMILIES+HELDOUT_FAMILIES),recipes=list(RECIPES))
    p=DEST/'manifest.json'
    if p.exists():assert base.read(p)==m
    else:base.write(p,m)
    return m,selected


class PostBridge(ScopedMethods):
    def __init__(self,policy,bridge):
        super().__init__();self.policy=policy;self.bridge=bridge;self.counts=dict(encoder=0,connector=0,embed=0,prefill=0,flow=0)
    def __enter__(self):
        expert=self.policy.model.vlm_with_expert;vlm=expert.get_vlm_model()
        def count_encoder(*args):self.counts['encoder']+=1
        def count_connector(*args):self.counts['connector']+=1
        self.handles.append(vlm.vision_model.encoder.register_forward_hook(count_encoder))
        self.handles.append(vlm.connector.register_forward_hook(count_connector))
        original=expert.embed_image
        def embed(image):
            self.counts['embed']+=1;x=original(image)
            assert tuple(x.shape)==(1,64,960)
            return x if self.bridge is None else self.bridge(x)
        self.replace(expert,'embed_image',embed)
        forward=expert.forward
        def counted_forward(*a,**kw):
            if kw.get('fill_kv_cache'):self.counts['prefill']+=1
            return forward(*a,**kw)
        self.replace(expert,'forward',counted_forward)
        denoise=self.policy.model.denoise_step
        def counted_denoise(*a,**kw):self.counts['flow']+=1;return denoise(*a,**kw)
        self.replace(self.policy.model,'denoise_step',counted_denoise)
        return self


def prediction(policy,batch,noise,bridge):
    policy.reset()
    with PostBridge(policy,bridge) as hook,torch.inference_mode():
        value=policy.predict_action_chunk(dict(batch),noise=noise.clone())[0,:,:7].clamp(-1,1).float().cpu().numpy()
    assert hook.counts==dict(encoder=2,connector=2,embed=2,prefill=1,flow=10),hook.counts
    assert value.shape==(50,7) and np.isfinite(value).all()
    return value,hook.counts


def evaluate():
    m,parent_rows=prepare();mh=base.sha(DEST/'manifest.json')
    actor=base.load_actor();policy=actor._model;before=base.native_snapshot(policy)
    bridge=PostConnectorBridge().cuda().eval().requires_grad_(False)
    bridge.load_state_dict(torch.load(TRAIN/'checkpoints/epoch30.pt',map_location='cpu',weights_only=False)['bridge'])
    model_before=(base.model_hash(bridge),base.buffers_hash(bridge),[p._version for p in bridge.parameters()])
    noise=torch.randn((1,50,32),generator=torch.Generator(device='cpu').manual_seed(0)).cuda()
    # Zero residual only checks instrumentation/native identity, never changes final weights.
    zero=PostConnectorBridge().cuda().eval().requires_grad_(False)
    zero.load_state_dict(torch.load(base.PREFLIGHT/'initial_bridge.pt',map_location='cpu',weights_only=False)['state_dict'])
    pre=[]
    for identifier in ('clean_t0_i0','style_t0_table','geo_t0_base_clean'):
        batch=base.batch_to_cuda(torch.load(PARENT/'inputs'/f'{identifier}.pt',map_location='cpu',weights_only=False))
        a,c=prediction(policy,batch,noise,None);b,d=prediction(policy,batch,noise,zero)
        assert np.array_equal(a,b),(identifier,'zero bridge changes native')
        pre.append(dict(id=identifier,zero_bridge_bit_exact=True,counts=c))
    base.write(DEST/'preflight.json',dict(status='PASS',manifest_sha256=mh,rows=pre))
    del zero
    start=time.monotonic();completed=0
    def sample(identifier,category,task,batch,input_path,extra,old=None):
        nonlocal completed
        p=DEST/'samples'/f'{identifier}.json';input_hash=base.framehash(batch)
        if p.exists():
            row=base.read(p);assert row['manifest_sha256']==mh and row['input_sha256']==input_hash
            assert base.sha(DEST/'actions'/f'{identifier}.npz')==row['action_file_sha256']
        else:
            rng=rng_hash();actions={};counts={}
            for name in (('frozen','b0') if completed%2==0 else ('b0','frozen')):
                actions[name],counts[name]=prediction(policy,batch,noise,None if name=='frozen' else bridge)
            assert rng_hash()==rng and base.framehash(batch)==input_hash
            if old is not None:
                with np.load(PARENT/'actions'/f'{identifier}.npz') as z:assert np.array_equal(actions['frozen'],z['frozen']),(identifier,'historical native mismatch')
            ad=DEST/'actions';ad.mkdir(exist_ok=True);np.savez_compressed(ad/f'{identifier}.npz',**actions)
            row=dict(id=identifier,category=category,task=task,manifest_sha256=mh,input_sha256=input_hash,
                input_path=str(input_path),input_file_sha256=base.sha(input_path),action_file_sha256=base.sha(ad/f'{identifier}.npz'),
                counts=counts,extra=extra,historical_frozen_bit_exact=old is not None)
            base.write(p,row)
        completed+=1
        if completed%25==0:
            base.write(DEST/'status.json',dict(stage='EVALUATING',completed=completed,total=527,seconds=time.monotonic()-start))
            print('B0_EVAL_PROGRESS',completed,527,flush=True)
    # Reuse the already-audited raw inputs of the known physical32 pairs; no simulator transitions.
    for row in parent_rows:
        path=PARENT/'inputs'/f"{row['id']}.pt";raw=torch.load(path,map_location='cpu',weights_only=False)
        assert base.framehash(raw)==row['input_sha256']
        sample(row['id'],row['category'],row['task'],base.batch_to_cuda(raw),path,row['extra'],row)
    frames=base.source_frames()
    for task in range(10):
        raw,masks,h=frames[task,0]
        assert h==base.read(PARENT/'samples'/f'clean_t{task}_i0.json')['input_sha256']
        for gi,family in enumerate(TRAIN_FAMILIES+HELDOUT_FAMILIES):
            for ri,recipe in enumerate(RECIPES):
                specs=[sample_spec(800000000+1000*task+100*gi+10*ri+v,family,recipe) for v in range(2)]
                batch=base.altered(raw,masks,specs);identifier=f'proc_t{task}_g{gi}_r{ri}'
                idir=DEST/'procedural_inputs';idir.mkdir(exist_ok=True);path=idir/f'{identifier}.pt'
                if not path.exists():base.save_once(batch,path)
                else:assert base.framehash(torch.load(path,map_location='cpu',weights_only=False))==base.framehash(batch)
                sp=idir/f'{identifier}_spec.pt'
                if not sp.exists():base.save_once(specs,sp)
                sample(identifier,'procedural',task,base.batch_to_cuda(batch),path,
                    dict(family=family,recipe=recipe,heldout_generator=family in HELDOUT_FAMILIES,spec_sha256=[s.digest() for s in specs]))
    assert completed==527
    base.check_native(policy,before)
    assert model_before==(base.model_hash(bridge),base.buffers_hash(bridge),[p._version for p in bridge.parameters()])
    base.write(DEST/'run_receipt.json',dict(status='COMPLETE',samples=527,predictions=1054,manifest_sha256=mh,
        parameters_buffers_versions_unchanged=True,seconds=time.monotonic()-start,no_environment_steps=True,no_dev_no_blind=True))
    print('B0_NATIVE_EVALUATION_COMPLETE',flush=True)


def report():
    m,_=prepare();mh=base.sha(DEST/'manifest.json');receipt=base.read(DEST/'run_receipt.json');assert receipt['status']=='COMPLETE'
    rows=[base.read(p) for p in sorted((DEST/'samples').glob('*.json'))];assert len(rows)==527
    data={}
    for row in rows:
        assert row['manifest_sha256']==mh
        path=Path(row['input_path']);assert base.sha(path)==row['input_file_sha256']
        assert base.framehash(torch.load(path,map_location='cpu',weights_only=False))==row['input_sha256']
        ap=DEST/'actions'/f"{row['id']}.npz";assert base.sha(ap)==row['action_file_sha256']
        with np.load(ap) as z:data[row['id']]={k:z[k].copy() for k in z.files}
    clean_rows=[r for r in rows if r['category']=='clean'];assert len(clean_rows)==214
    clean_values=[errors(data[r['id']]['b0'],data[r['id']]['frozen']) for r in clean_rows]
    clean={k:dict(mean=float(np.mean([v[k] for v in clean_values])),p95=float(np.quantile([v[k] for v in clean_values],.95)),
        max=float(max(v[k] for v in clean_values))) for k in ('xyz','rotation','full50_xyz_mean','full50_rotation_mean','full50_frobenius')}
    clean['full50_bit_exact']=sum(v['full50_bit_exact'] for v in clean_values)
    draws=np.random.default_rng(20261205).integers(0,10,(10000,10));recovery={}
    selections={'known_style20':[r for r in rows if r['category']=='style'],
        'procedural_seed120':[r for r in rows if r['category']=='procedural' and not r['extra']['heldout_generator']],
        'procedural_family40':[r for r in rows if r['category']=='procedural' and r['extra']['heldout_generator']]}
    selections.update({f'known_{style}':[r for r in selections['known_style20'] if r['extra']['style']==style] for style in ('table','scene')})
    for family in TRAIN_FAMILIES+HELDOUT_FAMILIES:selections['proc_'+family]=[r for r in rows if r['category']=='procedural' and r['extra']['family']==family]
    for recipe in RECIPES:selections['proc_'+recipe]=[r for r in rows if r['category']=='procedural' and r['extra']['recipe']==recipe]
    for name,selected in selections.items():
        result=dict(n=len(selected))
        for comp in ('xyz','rotation'):
            sums=np.zeros((10,2),np.float64)
            for r in selected:
                refid=f"style_t{r['task']}_clean" if r['category']=='style' else f"clean_t{r['task']}_i0"
                reference=data[refid]['frozen']
                for i,arm in enumerate(('frozen','b0')):sums[r['task'],i]+=errors(data[r['id']][arm],reference)[comp]
            denominator=sums[:,0].sum();assert denominator>1e-12
            boot=sums[draws].sum(1);assert (boot[:,0]>1e-12).all()
            result[comp]=dict(frozen_error_sum=float(denominator),b0_error_sum=float(sums[:,1].sum()),
                recovery_pct=float(100*(1-sums[:,1].sum()/denominator)),
                task_cluster_ci95_pct=np.quantile(100*(1-boot[:,1]/boot[:,0]),[.025,.975]).tolist())
        recovery[name]=result
    geometry=[]
    for g in m['geometry']:
        task,axis,offset=g['task'],g['axis'],g['offset'];label=f'a{axis}_{"neg" if offset<0 else "pos"}'
        reference=data[f'geo_t{task}_{label}_clean']['frozen'];refbase=data[f'geo_t{task}_base_clean']['frozen']
        for style in ('clean','table','scene'):
            row=dict(task=task,axis=axis,offset=offset,style=style)
            for arm in ('frozen','b0'):row[arm]=response(data[f'geo_t{task}_{label}_{style}'][arm],data[f'geo_t{task}_base_{style}'][arm],reference,refbase)
            geometry.append(row)
    geo={name:{arm:response_stats([r for r in geometry if r['style'] in styles],arm) for arm in ('frozen','b0')} for name,styles in
        (('clean',('clean',)),('shift',('table','scene')),('table',('table',)),('scene',('scene',)))}
    c,s=geo['clean']['b0'],geo['shift']['b0']
    gates=dict(clean214=clean['xyz']['mean']<=.015,
        geometry_clean32=c['valid'] and c['adapted_zero']==0 and c['median_cosine']>.98 and c['minimum_cosine']>=.9 and .9<=c['median_amplitude']<=1.1,
        geometry_shift64=s['valid'] and s['adapted_zero']==0 and s['median_cosine']>.85 and .75<=s['median_amplitude']<=1.25,
        known_style20=recovery['known_style20']['xyz']['task_cluster_ci95_pct'][0]>0 and recovery['known_style20']['rotation']['recovery_pct']>=0,
        procedural_seed120=recovery['procedural_seed120']['xyz']['recovery_pct']>0 and recovery['procedural_seed120']['rotation']['recovery_pct']>=0,
        procedural_family40=recovery['procedural_family40']['xyz']['recovery_pct']>0 and recovery['procedural_family40']['rotation']['recovery_pct']>=0)
    base.write(DEST/'independent_audit.json',dict(status='PASS',samples=527,predictions=1054,input_hashes_checked=True,
        action_hashes_checked=True,manifest_sha256=mh,checkpoint_sha256=m['checkpoint_sha256'],run_receipt_sha256=base.sha(DEST/'run_receipt.json'),
        no_new_environment_steps=True,no_dev_no_blind=True,not_closed_loop_success=True))
    result=dict(status='ADMITTED_SOURCE_GATES' if all(gates.values()) else 'NOT_ADMITTED_SOURCE_GATES',
        audit_status='PASS',audit_sha256=base.sha(DEST/'independent_audit.json'),clean=clean,recovery=recovery,geometry=geo,gates=gates,
        inference_batch=1,training_batch=8,scope='Final source-only native action diagnostics;not closed-loop success or independent heldout',no_automatic_next_stage=True)
    base.write(DEST/'summary.json',result);base.write(DEST/'geometry_responses.json',dict(rows=geometry))
    base.write(DEST/'status.json',dict(stage='COMPLETE',admitted=all(gates.values()),samples=527))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('evaluate','report','all'));a=p.parse_args()
    try:
        if a.stage in ('evaluate','all'):evaluate()
        if a.stage in ('report','all'):report()
    except Exception:
        DEST.mkdir(exist_ok=True);base.write(DEST/'failure.json',dict(status='STOPPED',stage=a.stage,error=traceback.format_exc()));raise
