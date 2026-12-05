"""One final B1 full-native source evaluation. No Dev/Blind/P1 or model selection."""
import json
from pathlib import Path
import time
import numpy as np
import torch
from preflight_dacsc_v3_c0 import ROOT,sha,write
from audit_smolvla_causal_source import load_actor,batch_to_cuda
from dacsc.post_action_tape import batch_digest
from dacsc.dacsc_channel_bridge import ViewRoutedBridge
from route1_3d_v2_train import construct,snapshot,check_native
from route1_3d_v2_features_priors import load_input
from eval_dacsc_b0_native import prediction
from eval_soh_pair_ablation_v1 import errors,response,response_stats

OUT=ROOT/'runs/dacsc_route1_3d_v2';DEST=OUT/'evaluation';ARMS=('frozen','c','t')


def evaluate():
    assert not DEST.exists();DEST.mkdir();(DEST/'actions').mkdir();(DEST/'samples').mkdir()
    actor=load_actor();policy=actor._model;before=snapshot(policy);models={}
    checkpoints={}
    for arm in ('c','t'):
        complete=json.loads((OUT/f'arm_{arm}'/'complete.json').read_text());p=OUT/f'arm_{arm}'/'block30.pt'
        assert complete['updates']==810 and sha(p)==complete['final_checkpoint_sha256'];checkpoints[arm]=sha(p)
        model=construct(arm).cuda().eval().requires_grad_(False)
        model.load_state_dict(torch.load(p,map_location='cpu',weights_only=False)['bridge']);models[arm]=model
    val=json.loads((OUT/'validation_seal.json').read_text());assert len(val['valid'])==29
    write(DEST/'manifest.json',dict(checkpoints=checkpoints,validation_sha256=sha(OUT/'validation_seal.json'),script_sha256=sha(__file__),
        inference_batch=1,seed=0,bootstrap_seed=20261206,bootstrap_replicates=10000,no_target_updates=True))
    noise=torch.randn((1,50,32),generator=torch.Generator(device='cpu').manual_seed(0)).cuda();rows=[];started=time.monotonic()
    def sample(identifier,category,task,batch,meta):
        gpu=batch_to_cuda(batch);ih=batch_digest(gpu);actions={};counts={};deadzone=[]
        order=ARMS[len(rows)%3:]+ARMS[:len(rows)%3]
        for arm in order:
            route=None if arm=='frozen' else ViewRoutedBridge(models[arm]);handle=None
            if arm=='t':
                def observe(mod,args):
                    x,view=args;score=mod.score(x,view);deadzone.append(dict(view=view,score=float(score[0]),closed=bool(score[0]<=mod.tau_src[view])))
                handle=models[arm].register_forward_pre_hook(observe)
            try:actions[arm],counts[arm]=prediction(policy,gpu,noise,route)
            finally:
                if handle is not None:handle.remove()
            if route is not None:assert route.calls==2
        assert ih==batch_digest(gpu);check_native(policy,before)
        path=DEST/'actions'/f'{identifier}.npz';np.savez_compressed(path,**actions)
        row=dict(id=identifier,category=category,task=task,input_sha256=ih,action_sha256=sha(path),meta=meta,counts=counts,t_deadzone=deadzone)
        write(DEST/'samples'/f'{identifier}.json',row);rows.append(row)
        if len(rows)%25==0:print('V2_FINAL_EVALUATION',len(rows),flush=True)
    for task in range(10):
        td=OUT/'validation'/f'task{task}';summary=json.loads((OUT/'validation_render_summary.json').read_text())
        assert sha(td/'receipt.json')==summary['receipts_sha256'][str(task)]
        for r in json.loads((td/'inputs.json').read_text())['rows']:
            p=td/r['path'];assert sha(p)==r['sha256']
            batch=torch.load(td/f"{r['pose']}_batch.pt",map_location='cpu',weights_only=False)['batch']
            from roboeval.policies.smolvla import SmolVLAPolicy
            batch=dict(batch)
            with np.load(p) as z:
                for v,key in enumerate(('observation.images.image','observation.images.image2')):
                    image=SmolVLAPolicy._prep_image(z['rgb'][v]).astype(np.float32)/255;batch[key]=torch.from_numpy(image).permute(2,0,1)[None]
            identifier=f"val_t{task}_{r['pose']}_{r['family']}_{r['scope']}"
            sample(identifier,'validation',task,batch,dict(**{k:r[k] for k in ('pose','family','scope','init')},source_files={str(p):sha(p),str(td/f"{r['pose']}_batch.pt"):sha(td/f"{r['pose']}_batch.pt")}))
    assert len(rows)==337
    parent=ROOT/'runs/soh_pair_ablation_v1/evaluation'
    for p in sorted((parent/'samples').glob('*.json')):
        if p.name.startswith('generic_'):continue
        r=json.loads(p.read_text());assert r['category'] in ('clean','style','style_reference','geometry')
        ip=parent/'inputs'/f"{r['id']}.pt";assert sha(ip)==r['input_file_sha256']
        batch=torch.load(ip,map_location='cpu',weights_only=False)
        sample('hist_'+r['id'],'hist_'+r['category'],r['task'],batch,dict(**r['extra'],source_files={str(ip):sha(ip)}))
    assert len(rows)==337+367
    old=ROOT/'runs/dacsc_b0_batch_v1/evaluation'
    for p in sorted((old/'samples').glob('proc_*.json')):
        r=json.loads(p.read_text());assert r['category']=='procedural';ip=Path(r['input_path']);assert sha(ip)==r['input_file_sha256']
        sample('hist_'+r['id'],'hist_procedural',r['task'],torch.load(ip,map_location='cpu',weights_only=False),dict(**r['extra'],source_files={str(ip):sha(ip)}))
    assert len(rows)==864
    check_native(policy,before,True)
    write(DEST/'run_receipt.json',dict(status='COMPLETE',inputs=864,predictions=2592,checkpoints=checkpoints,model_unchanged=True,seconds=time.monotonic()-started))
    print('V2_FINAL_NATIVE_COMPLETE',flush=True)


def summary_stats(values):
    a=np.asarray(values,np.float64);return dict(n=len(a),mean=float(a.mean()),p95=float(np.quantile(a,.95)),max=float(a.max()))


def recovery(rows,data,reference):
    tasks=sorted({r['task'] for r in rows});indices={t:i for i,t in enumerate(tasks)}
    rng=np.random.default_rng(20261206);ids=rng.integers(0,len(tasks),(10000,len(tasks)));result=dict(n=len(rows),tasks=tasks)
    for component in ('xyz','rotation'):
        sums=np.zeros((len(tasks),3),np.float64)
        for r in rows:
            ref=data[reference(r)]['frozen']
            for j,a in enumerate(ARMS):sums[indices[r['task']],j]+=errors(data[r['id']][a],ref)[component]
        total=sums.sum(0);boot=sums[ids].sum(1);den=boot[:,0]
        if total[0]<=1e-12 or (den<=1e-12).any():
            result[component]=dict(status='UNDEFINED_ZERO_FROZEN_BASELINE',raw_sums=total.tolist());continue
        comp={a:dict(recovery_pct=float(100*(1-total[j]/total[0])),ci95_pct=np.quantile(100*(1-boot[:,j]/den),[.025,.975]).tolist()) for j,a in enumerate(ARMS)}
        comp['t_minus_c']=dict(recovery_gain_pp=float(100*(total[1]-total[2])/total[0]),ci95_pp=np.quantile(100*(boot[:,1]-boot[:,2])/den,[.025,.975]).tolist())
        result[component]=comp
    return result


def report():
    receipt=json.loads((DEST/'run_receipt.json').read_text());assert receipt['inputs']==864
    rows=[json.loads(p.read_text()) for p in sorted((DEST/'samples').glob('*.json'))];assert len(rows)==864
    lookup={r['id']:r for r in rows};data={}
    for r in rows:
        p=DEST/'actions'/f"{r['id']}.npz";assert sha(p)==r['action_sha256']
        for source,h in r['meta']['source_files'].items():assert sha(Path(source))==h
        with np.load(p) as z:data[r['id']]={a:z[a].copy() for a in ARMS}
        assert all(v==dict(encoder=2,connector=2,embed=2,prefill=1,flow=10) for v in r['counts'].values())
    clean={}
    for label,selected in [('val_clean',[r for r in rows if r['category']=='validation' and r['meta']['pose']=='base' and r['meta']['family']=='clean']),
                           ('historical_clean214',[r for r in rows if r['category']=='hist_clean'])]:
        clean[label]={}
        for a in ('c','t'):
            values=[errors(data[r['id']][a],data[r['id']]['frozen']) for r in selected]
            clean[label][a]={k:summary_stats([v[k] for v in values]) for k in ('xyz','rotation','full50_xyz_mean','full50_rotation_mean','full50_frobenius')}
        clean[label]['t_deadzone_closed_views']=sum(d['closed'] for r in selected for d in r['t_deadzone']);clean[label]['views']=len(selected)*2
    selections={
      'val_new_seed':[r for r in rows if r['category']=='validation' and r['meta']['pose']=='base' and r['meta']['family'] in ('fourier','stripes','checker','gradient','fractal','wood')],
      'val_heldout_family':[r for r in rows if r['category']=='validation' and r['meta']['pose']=='base' and r['meta']['family'] in ('voronoi','weave')],
      'known_style20':[r for r in rows if r['category']=='hist_style'],
      'historical_program160':[r for r in rows if r['category']=='hist_procedural']}
    for family in ('fourier','stripes','checker','gradient','fractal','wood','voronoi','weave'):
        selections['historical_'+family]=[r for r in selections['historical_program160'] if r['meta']['family']==family]
    def ref(r):
        if r['category']=='validation':return f"val_t{r['task']}_base_clean_clean"
        return f"hist_style_t{r['task']}_clean" if r['category']=='hist_style' else f"hist_clean_t{r['task']}_i0"
    recover={k:recovery(v,data,ref) for k,v in selections.items()}
    georows=[];val=json.loads((OUT/'validation_seal.json').read_text())
    for g in val['valid']:
        t=g['task'];pose=f"a{g['axis']}_{'pos' if g['offset_m']>0 else 'neg'}"
        reference=data[f'val_t{t}_{pose}_clean_clean']['frozen'];reference_base=data[f'val_t{t}_base_clean_clean']['frozen']
        for family,scope in (('clean','clean'),('wood','table-only'),('wood','table+wall')):
            r=dict(group='new',task=t,axis=g['axis'],offset_m=g['offset_m'],style=scope)
            for a in ARMS:r[a]=response(data[f'val_t{t}_{pose}_{family}_{scope}'][a],data[f'val_t{t}_base_{family}_{scope}'][a],reference,reference_base)
            georows.append(r)
    oldgeo=json.loads((ROOT/'runs/soh_pair_ablation_v1/evaluation/manifest.json').read_text())['geometry']
    for g in oldgeo:
        t=g['task'];pose=f"a{g['axis']}_{'pos' if g['offset']>0 else 'neg'}";reference=data[f'hist_geo_t{t}_{pose}_clean']['frozen'];reference_base=data[f'hist_geo_t{t}_base_clean']['frozen']
        for style in ('clean','table','scene'):
            r=dict(group='historical',task=t,axis=g['axis'],offset_m=g['offset'],style=style)
            for a in ARMS:r[a]=response(data[f'hist_geo_t{t}_{pose}_{style}'][a],data[f'hist_geo_t{t}_base_{style}'][a],reference,reference_base)
            georows.append(r)
    geometry={}
    for label,group,styles in [('new_clean','new',('clean',)),('new_shift','new',('table-only','table+wall')),('historical_clean32','historical',('clean',)),('historical_shift64','historical',('table','scene'))]:
        selected=[r for r in georows if r['group']==group and r['style'] in styles];geometry[label]={a:response_stats(selected,a) for a in ARMS}
        if all(geometry[label][a]['valid'] for a in ('c','t')):
            tasks=sorted({r['task'] for r in selected});rng=np.random.default_rng(20261206);deltas=[]
            for sampled in rng.integers(0,len(tasks),(10000,len(tasks))):
                cluster=[r for i in sampled for r in selected if r['task']==tasks[i]]
                deltas.append(float(np.median([r['t']['cosine'] for r in cluster])-np.median([r['c']['cosine'] for r in cluster])))
            geometry[label]['t_minus_c_cosine_ci95']=np.quantile(deltas,[.025,.975]).tolist()
    def geo_gate(g,shift=False):
        return bool(g.get('valid') and g['adapted_zero']==0 and g['median_cosine']>(.85 if shift else .98)
          and (.75 if shift else .9)<=g['median_amplitude']<=(1.25 if shift else 1.1) and (shift or g['minimum_cosine']>=.9))
    def recovery_gate(label,arm):
        group=recover[label]
        return bool(group['xyz'].get(arm,{}).get('recovery_pct',-1)>0 and group['rotation'].get(arm,{}).get('recovery_pct',-1)>=0)
    gates={a:dict(val_clean=clean['val_clean'][a]['xyz']['mean']<=.015,new_clean_geometry=geo_gate(geometry['new_clean'][a]),
        new_shift_geometry=geo_gate(geometry['new_shift'][a],True),
        new_seed=recovery_gate('val_new_seed',a),
        heldout_families=recovery_gate('val_heldout_family',a)) for a in ('c','t')}
    # Independently bind all raw action files and matched update records.
    c=[json.loads(l) for l in (OUT/'arm_c/training.jsonl').read_text().splitlines()];t=[json.loads(l) for l in (OUT/'arm_t/training.jsonl').read_text().splitlines()]
    assert len(c)==len(t)==810 and all(x['draw_indices']==y['draw_indices'] and x['data_sha256']==y['data_sha256'] for x,y in zip(c,t))
    write(DEST/'independent_file_audit.json',dict(status='PASS',source_only=True,input_file_hashes_checked=True,action_files=864,predictions=2592,matched_updates=810,script_sha256=sha(__file__),run_receipt_sha256=sha(DEST/'run_receipt.json')))
    write(DEST/'summary.json',dict(status='FINAL_SOURCE_EVALUATION_COMPLETE',clean=clean,recovery=recover,geometry=geometry,gates=gates,
        primary_admitted={a:all(gates[a].values()) for a in ('c','t')},bootstrap_replicates=10000,bootstrap_seed=20261206,
        audit_status='PASS',audit_sha256=sha(DEST/'independent_file_audit.json'),no_online_tta_or_closed_loop_success_claim=True,no_automatic_next_stage=True))
    write(DEST/'geometry_responses.json',dict(rows=georows));print((DEST/'summary.json').read_text(),flush=True)

if __name__=='__main__':evaluate();report()
