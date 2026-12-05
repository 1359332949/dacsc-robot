"""Sealed source-only bridge diagnostic. Never trains or opens an environment."""
import argparse
import time
from pathlib import Path
import numpy as np
import torch
from audit_smolvla_causal_source import (ROOT, SOURCE, RECEIPT, RECEIPT_HASH, BASE_HASH,
    read, write, sha, framehash, batch_to_cuda, prediction, load_actor, model_hash,
    buffers_hash, rng_hash, tensor_hash)
from dacsc.smolvla_causal_probe import ScopedMethods
from dacsc.bridge_stage0 import (FAMILIES, procedural, covariance, principal, orthogonalize,
    protected_residual, energy_fraction, diagnostics, project_difference)

OUT = ROOT/'runs/dacsc_bridge_stage0_v1'
PARENT = ROOT/'runs/soh_pair_ablation_v1/evaluation'
ORACLE = ROOT/'runs/smolvla_source_oracle_v1'
CENSUS = ROOT/'runs/native_pullback_v1'
CUTS = ('L3', 'post')
IMAGE_KEYS = ('observation.images.image', 'observation.images.image2')
RAW_KEYS = ('agentview_image', 'robot0_eye_in_hand_image')
CODE = ('scripts/probe_bridge_stage0.py', 'dacsc/bridge_stage0.py', 'tests/test_bridge_stage0.py',
        'docs/DACSC_BRIDGE_STAGE0_PROTOCOL.md', 'docs/DACSC_BRIDGE_STAGE0_LITERATURE.md',
        'scripts/report_bridge_stage0.py', 'scripts/run_bridge_stage0.py',
        'scripts/audit_smolvla_causal_source.py',
        'scripts/phase3_smolvla_common.py', 'dacsc/smolvla_causal_probe.py')


def seal():
    OUT.mkdir(parents=True, exist_ok=True)
    submitted = read(OUT/'submitted_code_receipt.json')
    assert submitted['code_sha256'] == {p: sha(ROOT/p) for p in CODE}
    assert sha(RECEIPT) == RECEIPT_HASH
    source = read(RECEIPT)['tasks']
    assert sum(t['n'] for t in source) == 214
    selected = []
    for p in sorted((PARENT/'samples').glob('*.json')):
        # Deliberately do not read the parent's generic50 inputs or samples.
        if p.name.startswith('generic_'):
            continue
        r = read(p)
        assert r['category'] in ('clean', 'style', 'style_reference', 'geometry')
        ip, ap = PARENT/'inputs'/f"{r['id']}.pt", PARENT/'actions'/f"{r['id']}.npz"
        assert sha(ip) == r['input_file_sha256'] and sha(ap) == r['action_file_sha256']
        selected.append(dict(id=r['id'], task=r['task'], category=r['category'], extra=r['extra'],
                             input_file_sha256=sha(ip), input_sha256=r['input_sha256'], action_file_sha256=sha(ap)))
    assert len(selected) == 367
    geometry = read(PARENT/'manifest.json')['geometry']
    assert len(geometry) == 32 and len({g['task'] for g in geometry}) == 9
    asset_paths = [RECEIPT, PARENT/'manifest.json', PARENT/'independent_audit.json',
                   ORACLE/'manifest.json', CENSUS/'manifest.json']
    asset_paths += [SOURCE/f'task{t}.pt' for t in range(10)]
    asset_paths += [ORACLE/'raw'/f'task{t}.npz' for t in range(10)]
    asset_paths += [CENSUS/'stats'/f'task{t}.npz' for t in range(10)]
    for item in source:
        assert sha(SOURCE/f"task{item['task']}.pt") == item['cache_sha256']
    m = dict(schema='dacsc_bridge_stage0_v1', code_sha256=submitted['code_sha256'],
             submitted_commit=submitted['git_commit'], selected=selected, geometry=geometry,
             asset_sha256={str(p.relative_to(ROOT)):sha(p) for p in asset_paths},
             source_receipt_sha256=RECEIPT_HASH, base_parameter_sha256=BASE_HASH,
             rank_mass=.9, seed=20261205, bootstrap_replicates=10000,
             scope='source-only finite fixed-bias diagnostics;no training,Dev,Blind,new environment or steps',
             no_automatic_training=True)
    path = OUT/'manifest.json'
    if path.exists(): assert read(path) == m
    else: write(path, m)
    print('BRIDGE_STAGE0_SEALED', sha(path), flush=True)


def lock():
    m = read(OUT/'manifest.json')
    for p, h in m['code_sha256'].items(): assert sha(ROOT/p) == h, p
    for p, h in m['asset_sha256'].items(): assert sha(ROOT/p) == h, p
    return m


def load_batch(row):
    p = PARENT/'inputs'/f"{row['id']}.pt"
    assert sha(p) == row['input_file_sha256']
    b = torch.load(p, map_location='cpu', weights_only=False)
    assert framehash(b) == row['input_sha256']
    return b


def reference(row):
    path = PARENT/'actions'/f"{row['id']}.npz"
    assert sha(path) == row['action_file_sha256']
    with np.load(path, allow_pickle=False) as z:
        return z['frozen'].copy()


class CutHook(ScopedMethods):
    def __init__(self, policy, cut=None, offsets=None):
        super().__init__()
        self.policy, self.cut, self.offsets = policy, cut, offsets
        self.features = {c:[] for c in CUTS}
        self.counts = dict(encoder=0, prefill=0, flow=0)

    def __enter__(self):
        expert = self.policy.model.vlm_with_expert
        vision = expert.get_vlm_model().vision_model
        for cut, module in (('L3', vision.encoder.layers[2]), ('post', expert.get_vlm_model().connector)):
            def hook(mod, args, output, name=cut):
                x = output[0] if isinstance(output, tuple) else output
                v = len(self.features[name]); assert v < 2
                assert tuple(x.shape) == ((1,1024,768) if name == 'L3' else (1,64,960))
                assert x.dtype == torch.bfloat16
                self.features[name].append(x[0].detach().float().cpu().numpy())
                if name != self.cut: return output
                correction = self.offsets[v]
                assert correction.shape == tuple(x.shape[1:]) and np.isfinite(correction).all()
                # Exact zero bypass; do not convert/reconstruct a native BF16 tensor.
                if not np.any(correction): return output
                y = (x.float()-torch.as_tensor(correction, device=x.device, dtype=torch.float32)[None]).to(x.dtype)
                assert torch.isfinite(y).all()
                return (y, *output[1:]) if isinstance(output, tuple) else y
            self.handles.append(module.register_forward_hook(hook))
        def encoder(*args): self.counts['encoder'] += 1
        self.handles.append(vision.encoder.register_forward_hook(encoder))
        original_forward = expert.forward
        def forward(*args, **kw):
            self.counts['prefill' if kw.get('fill_kv_cache') else 'flow'] += 1
            return original_forward(*args, **kw)
        self.replace(expert, 'forward', forward)
        return self


def native(actor, batch, noise, cut=None, offsets=None):
    before, nh = rng_hash(), tensor_hash(noise)
    with CutHook(actor._model, cut, offsets) as h:
        a = prediction(actor, batch_to_cuda(batch), noise)
    assert h.counts == dict(encoder=2,prefill=1,flow=10)
    assert all(len(x) == 2 for x in h.features.values())
    assert rng_hash() == before and tensor_hash(noise) == nh and np.isfinite(a).all()
    return a, {k:np.stack(v) for k,v in h.features.items()}


def guards(policy):
    return (model_hash(policy), buffers_hash(policy), [p._version for p in policy.parameters()])


def save_npz(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.pending.npz')
    np.savez_compressed(temp, **values); temp.replace(path)


def features(identifier):
    path = OUT/'capture'/f'{identifier}.npz'
    r = read(OUT/'capture'/f'{identifier}.json')
    assert r['manifest_sha256'] == sha(OUT/'manifest.json') and sha(path) == r['file_sha256']
    with np.load(path, allow_pickle=False) as z:
        return {k:z[k].copy() for k in CUTS}


def capture():
    m = lock(); actor = load_actor(); p = actor._model
    before = guards(p); assert before[0] == BASE_HASH
    assert p.config.chunk_size == 50 and p.model.config.num_steps == 10
    noise = torch.randn((1,50,p.config.max_action_dim), generator=torch.Generator().manual_seed(0)).cuda()
    nh = tensor_hash(noise); start = time.monotonic()
    raw_rows = {r['id']:r for r in m['selected']}
    first = raw_rows['clean_t0_i0']; b = load_batch(first)
    a, f = native(actor,b,noise)
    assert np.array_equal(a,reference(first))
    preflight = []
    for cut in CUTS:
        zero = np.zeros_like(f[cut],dtype=np.float64)
        z, _ = native(actor,b,noise,cut,zero)
        assert np.array_equal(a,z)
        finite, _ = native(actor,b,noise,cut,zero+1e-4)
        preflight.append(dict(cut=cut,zero_full50_bit_exact=True,nonzero_full50_finite=bool(np.isfinite(finite).all())))
    write(OUT/'preflight.json',dict(status='PASS',rows=preflight,native_full50_replay=True,
        manifest_sha256=sha(OUT/'manifest.json'),calls=dict(encoder=2,prefill=1,flow=10)))

    def one(identifier, batch, expected=None, extra=None):
        dest = OUT/'capture'/f'{identifier}.npz'; receipt = dest.with_suffix('.json')
        ih = framehash(batch)
        if receipt.exists():
            r = read(receipt)
            assert r['manifest_sha256'] == sha(OUT/'manifest.json') and r['input_sha256'] == ih
            assert sha(dest) == r['file_sha256']
            return
        result, captured = native(actor,batch,noise)
        if expected is not None: assert np.array_equal(result,expected), identifier
        assert guards_versions == [v._version for v in p.parameters()]
        assert framehash(batch) == ih
        save_npz(dest, **captured, action=result)
        write(receipt,dict(id=identifier,input_sha256=ih,file_sha256=sha(dest),
            manifest_sha256=sha(OUT/'manifest.json'),native_replay_checked=expected is not None,extra=extra or {}))

    guards_versions = before[2]
    for i,row in enumerate(m['selected']):
        one(row['id'],load_batch(row),reference(row))
        if i%25 == 0: print('BRIDGE_CAPTURE',i+1,len(m['selected']),flush=True)
    for t in range(10):
        base = load_batch(raw_rows[f'style_t{t}_clean'])
        with np.load(ORACLE/'raw'/f'task{t}.npz') as z: raw = {k:z[k].copy() for k in z.files}
        for j,family in enumerate(FAMILIES):
            b = dict(base); proofs = []
            for v,(key,rawkey) in enumerate(zip(IMAGE_KEYS,RAW_KEYS)):
                # Parent actor inputs use 180-degree-rotated raw RGB; masks already match actor coordinates.
                image = np.ascontiguousarray(raw[rawkey][::-1,::-1])
                fg = raw[f'fg_view{v}']
                original = torch.from_numpy(image.copy()).permute(2,0,1)[None].float()/255
                assert torch.equal(original,base[key]), ('orientation',t,v)
                seed = m['seed']+100*t+10*j+v
                changed = procedural(image,fg,family,seed)
                b[key] = torch.from_numpy(changed.copy()).permute(2,0,1)[None].float()/255
                assert torch.equal(b[key].permute(0,2,3,1)[0][fg],base[key].permute(0,2,3,1)[0][fg])
                proofs.append(dict(view=v,seed=seed,foreground_bit_exact=True,
                    changed_background_fraction=float(np.any(changed!=image,axis=-1)[~fg].mean())))
            assert torch.equal(b['observation.state'],base['observation.state']) and b['task'] == base['task']
            one(f'proc_t{t}_{family}',b,extra=dict(family=family,pixels=proofs))
        print('BRIDGE_PROCEDURAL_TASK',t,flush=True)
    assert guards(p) == before and tensor_hash(noise) == nh and all(v.grad is None for v in p.parameters())
    write(OUT/'capture_receipt.json',dict(status='PASS',samples=407,existing_full50_replays=367,
        manifest_sha256=sha(OUT/'manifest.json'),parameters_buffers_versions_unchanged=True,
        noise_sha256=nh,seconds=time.monotonic()-start,no_environment_no_backward_no_training=True))


def fit():
    m = lock(); assert read(OUT/'capture_receipt.json')['status'] == 'PASS'
    stats = []
    for t in range(10):
        with np.load(CENSUS/'stats'/f'task{t}.npz',allow_pickle=False) as z:
            stats.append({k:z[k].copy() for k in z.files if k.endswith(('_diag','_sx','_n')) or k == 'frames'})
    geometry = m['geometry']; records = []
    for cut in CUTS:
        # Cache per-task uncentered sums: excludes held task before any decomposition.
        moment = {}
        for t in range(10):
            base = features(f'style_t{t}_clean')[cut]
            bg = [features(f'proc_t{t}_{family}')[cut]-base for family in FAMILIES]
            gs = [g for g in geometry if g['task']==t]
            geo = []
            if gs:
                gb = features(f'geo_t{t}_base_clean')[cut]
                for g in gs:
                    label=f"a{g['axis']}_{'neg' if g['offset']<0 else 'pos'}"
                    geo.append(features(f'geo_t{t}_{label}_clean')[cut]-gb)
            for view in range(2):
                for axis in ('channel','token'):
                    b = covariance([x[view] for x in bg],axis)
                    z = covariance([x[view] for x in geo],axis) if geo else np.zeros_like(b)
                    moment[t,view,axis] = (b*len(bg),len(bg),z*len(geo),len(geo))
        for held in range(10):
            train = [t for t in range(10) if t!=held]
            for view in range(2):
                d = 768 if cut=='L3' else 960
                record = dict(cut=cut,held_task=held,view=view,fit_tasks=train,
                    fit_geometry_tasks=sorted({g['task'] for g in geometry if g['task']!=held}),
                    fit_geometry_pairs=sum(g['task']!=held for g in geometry),
                    source_frames=sum(int(stats[t]['frames']) for t in train),axes={})
                for axis in ('channel','token'):
                    values = [moment[t,view,axis] for t in train]
                    b = sum(x[0] for x in values)/sum(x[1] for x in values)
                    g = sum(x[2] for x in values)/sum(x[3] for x in values)
                    u, eb = principal(b,m['rank_mass']); v, eg = principal(g,m['rank_mass'])
                    desc = diagnostics(b,g,u,v)
                    desc.update(background_eigenvalues=eb.tolist(),geometry_eigenvalues=eg.tolist())
                    record['axes'][axis] = desc
                    if axis == 'token':
                        desc['token63_background_fraction'] = float(b[63,63]/np.trace(b))
                        desc['token63_geometry_fraction'] = float(g[63,63]/np.trace(g))
                        continue
                    act = {}; act_bases=[]
                    for component in ('xyz','rotation'):
                        key=f'{cut}_v{view}_{component}_diag'
                        ga=sum(stats[t][key] for t in train)/sum(int(stats[t]['frames']) for t in train)
                        va, ea = principal(ga,m['rank_mass']); act_bases.append(va)
                        act[component] = dict(rank=va.shape[1],background_energy_in_action=energy_fraction(b,va),
                            geometry_energy_in_action=energy_fraction(g,va),
                            action_energy_in_geometry=energy_fraction(ga,v))
                    protected = orthogonalize(np.concatenate([v,*act_bases],axis=1))
                    q = protected_residual(u,protected)
                    assert q.shape[0] == d
                    for component in act:
                        key=f'{cut}_v{view}_{component}_diag'
                        ga=sum(stats[t][key] for t in train)/sum(int(stats[t]['frames']) for t in train)
                        act[component]['action_energy_in_correction'] = energy_fraction(ga,q)
                    mu=sum(stats[t][f'{cut}_v{view}_sx'] for t in train)/sum(int(stats[t][f'{cut}_v{view}_n']) for t in train)
                    record.update(protected_rank=protected.shape[1],correction_rank=q.shape[1],
                        correction_background_capture=energy_fraction(b,q),action=act,
                        max_protection_inner_product=float(np.max(np.abs(protected.T@q),initial=0.)))
                    fp=OUT/'fits'/f'{cut}_held{held}_v{view}.npz'
                    save_npz(fp,q=q,protected=protected,mu=mu,background_basis=u,geometry_basis=v)
                    record['fit_sha256']=sha(fp)
                records.append(record)
            print('BRIDGE_FIT',cut,held,flush=True)
    write(OUT/'subspaces.json',dict(status='PASS',manifest_sha256=sha(OUT/'manifest.json'),rows=records))


def load_fit(cut,task):
    result=[]; rows=read(OUT/'subspaces.json')['rows']
    for view in range(2):
        row=next(r for r in rows if (r['cut'],r['held_task'],r['view'])==(cut,task,view))
        path=OUT/'fits'/f'{cut}_held{task}_v{view}.npz'; assert sha(path)==row['fit_sha256']
        with np.load(path,allow_pickle=False) as z:result.append({k:z[k].copy() for k in z.files})
    return result


def calibrations(cut,task,style):
    fitted=load_fit(cut,task)
    clean=features(f'style_t{task}_clean')[cut]
    shift=clean if style=='clean' else features(f'style_t{task}_{style}')[cut]
    oracle=[]; mean=[]; proofs=[]
    for view,f in enumerate(fitted):
        q=f['q']; n=shift.shape[1]
        oracle.append(project_difference(shift[view]-clean[view],q))
        mean.append(np.broadcast_to(project_difference(shift[view].mean(0)-f['mu'],q),(n,len(f['mu']))).copy())
        for name,c in (('fixed_bias_oracle',oracle[-1]),('loto_mean',mean[-1])):
            leak=float(np.linalg.norm(c@f['protected']))
            assert leak <= 1e-7*max(1.,np.linalg.norm(c))
            proofs.append(dict(view=view,arm=name,correction_norm=float(np.linalg.norm(c)),protection_leak=leak))
    return dict(fixed_bias_oracle=oracle,loto_mean=mean),proofs


def evaluate():
    m=lock(); assert read(OUT/'subspaces.json')['status']=='PASS'
    actor=load_actor(); p=actor._model; before=guards(p); assert before[0]==BASE_HASH
    noise=torch.randn((1,50,p.config.max_action_dim),generator=torch.Generator().manual_seed(0)).cuda()
    nh=tensor_hash(noise); start=time.monotonic(); count=0
    for cut in CUTS:
        for task in range(10):
            cal={style:calibrations(cut,task,style) for style in ('clean','table','scene')}
            selected=[r for r in m['selected'] if r['task']==task]
            for row in selected:
                if row['category']=='style_reference':continue
                style='clean' if row['category']=='clean' else row['extra']['style']
                # Clean oracle is identity by definition, not empirical safety evidence.
                arms=('loto_mean',) if row['category']=='clean' else ('fixed_bias_oracle','loto_mean')
                batch=None
                for arm in arms:
                    name=f"{cut}_{arm}_{row['id']}"; path=OUT/'evaluation'/f'{name}.json'; ap=path.with_suffix('.npz')
                    if path.exists():
                        r=read(path); assert r['manifest_sha256']==sha(OUT/'manifest.json') and sha(ap)==r['action_sha256']
                        count+=1;continue
                    if batch is None:batch=load_batch(row)
                    offsets=cal[style][0][arm]
                    a,_=native(actor,batch,noise,cut,offsets)
                    assert framehash(batch)==row['input_sha256'] and before[2]==[v._version for v in p.parameters()]
                    save_npz(ap,action=a)
                    write(path,dict(id=row['id'],cut=cut,task=task,arm=arm,style=style,category=row['category'],
                        extra=row['extra'],action_sha256=sha(ap),input_sha256=row['input_sha256'],
                        manifest_sha256=sha(OUT/'manifest.json'),noise_sha256=nh,correction_proofs=cal[style][1]))
                    count+=1
            print('BRIDGE_EVALUATE_TASK',cut,task,'predictions',count,flush=True)
    assert count==1000,count
    assert guards(p)==before and tensor_hash(noise)==nh and all(v.grad is None for v in p.parameters())
    write(OUT/'run_receipt.json',dict(status='COMPLETE',manifest_sha256=sha(OUT/'manifest.json'),
        evaluated_predictions=count,parameters_buffers_versions_unchanged=True,seconds=time.monotonic()-start,
        source_only_no_training_no_environment_no_dev=True,calls_per_prediction=dict(encoder=2,prefill=1,flow=10)))


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('stage',choices=('seal','capture','fit','evaluate'))
    args=parser.parse_args();globals()[args.stage]()


if __name__=='__main__':main()
