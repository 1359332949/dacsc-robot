"""Independent file/action/subspace audit and fixed source-only Stage0 report."""
import gzip
import json
import numpy as np
from probe_bridge_stage0 import (OUT, PARENT, CUTS, lock, read, write, sha, reference,
                                 load_batch, load_fit, calibrations)


def error(a,b):
    delta=np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64)
    return dict(xyz=float(np.linalg.norm(delta[0,:3])),rotation=float(np.linalg.norm(delta[0,3:6])),
        full50_xyz=float(np.linalg.norm(delta[:,:3],axis=1).mean()),
        full50_rotation=float(np.linalg.norm(delta[:,3:6],axis=1).mean()),
        full50_frobenius=float(np.linalg.norm(delta)),bit_exact=bool(np.array_equal(a,b)))


def stats(values):
    a=np.asarray(values,dtype=float)
    return dict(n=len(a),mean=float(a.mean()),median=float(np.median(a)),
                p95=float(np.quantile(a,.95)),max=float(a.max()))


def response(a,base,target,target_base):
    delta=np.asarray(a,dtype=np.float64)[0,:3]-np.asarray(base,dtype=np.float64)[0,:3]
    ref=np.asarray(target,dtype=np.float64)[0,:3]-np.asarray(target_base,dtype=np.float64)[0,:3]
    norm, rn=float(np.linalg.norm(delta)),float(np.linalg.norm(ref))
    assert rn>1e-8,'undefined teacher response; stop rather than silently drop pair'
    return dict(cosine=float(np.clip(delta@ref/(norm*rn),-1,1)) if norm>1e-8 else -1.,
                amplitude=norm/rn,zero=bool(norm<=1e-8))


def geometry_stats(rows):
    return dict(n=len(rows),zero=sum(r['zero'] for r in rows),
        median_cosine=float(np.median([r['cosine'] for r in rows])),
        minimum_cosine=float(min(r['cosine'] for r in rows)),
        median_amplitude=float(np.median([r['amplitude'] for r in rows])),
        median_absolute_log_amplitude=float(np.median([abs(np.log(max(r['amplitude'],1e-300))) for r in rows])))


def main():
    m=lock(); receipt=read(OUT/'run_receipt.json')
    assert receipt['status']=='COMPLETE' and receipt['evaluated_predictions']==1000
    sub=read(OUT/'subspaces.json'); assert len(sub['rows'])==40
    source={r['id']:r for r in m['selected']}
    frozen={identifier:reference(r) for identifier,r in source.items()}
    assert len(list((OUT/'capture').glob('*.json')))==407
    for path in sorted((OUT/'capture').glob('*.json')):
        r=read(path); file=path.with_suffix('.npz')
        assert r['manifest_sha256']==sha(OUT/'manifest.json') and sha(file)==r['file_sha256']
        with np.load(file,allow_pickle=False) as z:
            assert all(np.isfinite(z[k]).all() for k in z.files)
            if r['id'] in frozen:assert np.array_equal(z['action'],frozen[r['id']])
    # All367 selected input tensors verified again; no re-execution of GPU predictions claimed.
    for r in source.values():load_batch(r)
    adapted={}; compact=[]
    paths=list((OUT/'evaluation').glob('*.json'));assert len(paths)==1000
    for path in sorted(paths):
        r=read(path); ap=path.with_suffix('.npz')
        assert r['manifest_sha256']==sha(OUT/'manifest.json') and sha(ap)==r['action_sha256']
        assert r['input_sha256']==source[r['id']]['input_sha256']
        with np.load(ap,allow_pickle=False) as z:a=z['action'].copy()
        assert a.shape==(50,7) and np.isfinite(a).all() and np.max(np.abs(a))<=1
        adapted[r['cut'],r['arm'],r['id']]=a;compact.append(r)
    projection_audits=[]
    for cut in CUTS:
        for t in range(10):
            fits=load_fit(cut,t)
            for v,f in enumerate(fits):
                q,p=f['q'],f['protected']
                assert np.allclose(q.T@q,np.eye(q.shape[1]),atol=1e-8)
                assert np.allclose(p.T@q,0,atol=1e-8)
                projection_audits.append(dict(cut=cut,task=t,view=v,fit_sha256=sha(OUT/'fits'/f'{cut}_held{t}_v{v}.npz'),
                    protected_rank=p.shape[1],correction_rank=q.shape[1]))
            for style in ('clean','table','scene'):calibrations(cut,t,style)
    bootstrap=np.random.default_rng(m['seed']).integers(0,10,(m['bootstrap_replicates'],10))
    recovery={}; clean={}; geo={}; geometry_rows=[]
    arms=('fixed_bias_oracle','loto_mean')
    for cut in CUTS:
        recovery[cut]={};clean[cut]={};geo[cut]={}
        for arm in arms:
            # Oracle Clean zero offset is by construction, not an independently learned guarantee.
            if arm=='loto_mean':
                drifts=[error(adapted[cut,arm,r['id']],frozen[r['id']]) for r in source.values() if r['category']=='clean']
                assert len(drifts)==214
                clean[cut][arm]={k:stats([r[k] for r in drifts]) for k in ('xyz','rotation','full50_xyz','full50_rotation','full50_frobenius')}
                clean[cut][arm]['bit_exact']=sum(r['bit_exact'] for r in drifts)
            recovery[cut][arm]={}
            for group in ('all','table','scene'):
                rlist=[r for r in source.values() if r['category']=='style' and (group=='all' or r['extra']['style']==group)]
                table={}
                for component in ('xyz','rotation'):
                    sums=np.zeros((10,2))
                    for r in rlist:
                        ref=frozen[f"style_t{r['task']}_clean"]
                        sums[r['task'],0]+=error(frozen[r['id']],ref)[component]
                        sums[r['task'],1]+=error(adapted[cut,arm,r['id']],ref)[component]
                    boot=sums[bootstrap].sum(1);assert (boot[:,0]>1e-12).all()
                    table[component]=dict(recovery_pct=float(100*(1-sums[:,1].sum()/sums[:,0].sum())),
                        ci95_pct=np.quantile(100*(1-boot[:,1]/boot[:,0]),[.025,.975]).tolist(),
                        shift_error_sum=float(sums[:,0].sum()),corrected_error_sum=float(sums[:,1].sum()))
                recovery[cut][arm][group]=table
            records=[]
            for g in m['geometry']:
                t=g['task'];pose=f"a{g['axis']}_{'neg' if g['offset']<0 else 'pos'}"
                ref=frozen[f'geo_t{t}_{pose}_clean']; rb=frozen[f'geo_t{t}_base_clean']
                for style in ('clean','table','scene'):
                    ident=f'geo_t{t}_{pose}_{style}';base=f'geo_t{t}_base_{style}'
                    result=response(adapted[cut,arm,ident],adapted[cut,arm,base],ref,rb)
                    records.append(dict(cut=cut,arm=arm,task=t,pose=pose,style=style,**result))
            geo[cut][arm]={group:geometry_stats([r for r in records if r['style'] in styles])
                for group,styles in (('clean',('clean',)),('shift',('table','scene')),('table',('table',)),('scene',('scene',)))}
            geometry_rows.extend(records)
    fg=[]
    for g in m['geometry']:
        t=g['task'];pose=f"a{g['axis']}_{'neg' if g['offset']<0 else 'pos'}"
        ref=frozen[f'geo_t{t}_{pose}_clean'];rb=frozen[f'geo_t{t}_base_clean']
        for style in ('clean','table','scene'):
            fg.append(dict(style=style,**response(frozen[f'geo_t{t}_{pose}_{style}'],frozen[f'geo_t{t}_base_{style}'],ref,rb)))
    frozen_geo={group:geometry_stats([r for r in fg if r['style'] in styles]) for group,styles in
        (('clean',('clean',)),('shift',('table','scene')),('table',('table',)),('scene',('scene',)))}
    separation={}; gates={}
    for cut in CUTS:
        rows=[r for r in sub['rows'] if r['cut']==cut]
        ov=[r['axes']['channel']['background_energy_in_geometry'] for r in rows]
        rem=[r['correction_background_capture'] for r in rows]
        separation[cut]=dict(background_in_geometry=stats(ov),correction_background_capture=stats(rem),
            protected_rank=stats([r['protected_rank'] for r in rows]),correction_rank=stats([r['correction_rank'] for r in rows]))
        def action_gate(arm):
            rec=recovery[cut][arm]['all'];gs=geo[cut][arm]['shift']
            return rec['xyz']['recovery_pct']>30 and rec['rotation']['recovery_pct']>0 and gs['median_cosine']>.85 and gs['zero']==0 and .75<=gs['median_amplitude']<=1.25
        gc=geo[cut]['loto_mean']['clean']
        safe=clean[cut]['loto_mean']['xyz']['mean']<=.015 and gc['median_cosine']>.98 and gc['minimum_cosine']>=.90 and .9<=gc['median_amplitude']<=1.1
        gates[cut]=dict(separation=bool(np.median(ov)<=.25 and np.median(rem)>=.25),
            fixed_bias_oracle_actions=bool(action_gate('fixed_bias_oracle')),loto_mean_actions=bool(action_gate('loto_mean')),
            loto_mean_clean=bool(safe))
    post=gates['post']
    decision=('SOURCE_SCREEN_PASS_PROPOSAL_ONLY' if all(post.values()) else
              'PRIVILEGED_ONLY_NOT_DEPLOYABLE' if post['fixed_bias_oracle_actions'] else
              'FINITE_PROBE_NO_GO_NOT_IMPOSSIBILITY')
    audit=dict(status='PASS',manifest_sha256=sha(OUT/'manifest.json'),capture_files=407,
        frozen_full50_replays_checked=367,input_files_checked=367,adapted_action_files=1000,
        projection_audits=projection_audits,parameters_buffers_versions_guard=receipt['parameters_buffers_versions_unchanged'],
        no_gpu_reexecution_by_this_audit=True,no_training_no_environment_no_dev=True)
    write(OUT/'independent_audit.json',audit)
    summary=dict(audit_status='PASS',audit_sha256=sha(OUT/'independent_audit.json'),decision=decision,
        separation=separation,recovery=recovery,clean=clean,geometry=geo,frozen_geometry=frozen_geo,gates=gates,
        source_only=True,no_automatic_training=True,not_all_calibrators_upper_bound=True,
        scene_calibration_K=1,geometry_tasks=9,geometry_missing_task=5)
    write(OUT/'summary.json',summary);write(OUT/'geometry_responses.json',dict(rows=geometry_rows))
    with gzip.open(OUT/'compact_action_receipts.json.gz','wt') as stream:json.dump(compact,stream,separators=(',',':'),allow_nan=False)
    plot(summary,sub)
    lines=['# DACSC-Bridge Stage0 source-only results','',f'Decision: **{decision}**','',
        'Audit PASS means evidence checks passed, not that calibration works. No training/Dev/Blind/closed-loop.',
        '', '| Cut | Arm | XYZ recovery % | rotation recovery % | shift geometry median cos |',
        '|---|---|---:|---:|---:|']
    for cut in CUTS:
        for arm in arms:
            r=recovery[cut][arm]['all'];lines.append(f"| {cut} | {arm} | {r['xyz']['recovery_pct']:.3f} | {r['rotation']['recovery_pct']:.3f} | {geo[cut][arm]['shift']['median_cosine']:.4f} |")
    lines+=['','The fixed-bias oracle uses a privileged held-state Clean reference; its Clean identity is structural.',
        'loto_mean uses one shifted first frame and other-task source means; it is not K10–20 deployment validation.',
        'Subspaces fitted LOTO; 32 controlled displacement pairs from9tasks. No result proves LoRA is necessary.',
        'All subgroups, Clean tails, uncertainty intervals, ranks and energy maps retained in JSON/figures.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(decision=decision,gates=gates),indent=2),flush=True)


def plot(summary,sub):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,2,figsize=(9,13))
    for row,(cut,view) in enumerate((c,v) for c in CUTS for v in range(2)):
        records=[r for r in sub['rows'] if r['cut']==cut and r['view']==view]
        side=32 if cut=='L3' else 8
        for col,(name,key) in enumerate((('background','background_token_or_channel_energy'),('geometry','geometry_token_or_channel_energy'))):
            data=np.mean([r['axes']['token'][key] for r in records],axis=0).reshape(side,side)
            im=axes[row,col].imshow(data,cmap='magma');fig.colorbar(im,ax=axes[row,col],fraction=.046)
            axes[row,col].set_title(f'{cut} view{view}: {name} energy');axes[row,col].axis('off')
    fig.suptitle('Source LOTO pooled energy maps; not semantic masks or task truth')
    fig.tight_layout();fig.savefig(OUT/'token_energy_maps.png',dpi=140);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4));labels=[];xyz=[];rot=[];cos=[];cleans=[]
    for cut in CUTS:
        for arm in ('fixed_bias_oracle','loto_mean'):
            labels.append(cut+'\n'+('oracle' if arm=='fixed_bias_oracle' else 'LOTO mean'))
            r=summary['recovery'][cut][arm]['all'];xyz.append(r['xyz']['recovery_pct']);rot.append(r['rotation']['recovery_pct'])
            cos.append(summary['geometry'][cut][arm]['shift']['median_cosine'])
    x=np.arange(4)
    axes[0].bar(x-.17,xyz,width=.34,label='XYZ');axes[0].bar(x+.17,rot,width=.34,label='rotation')
    axes[0].axhline(0,color='black',lw=.7);axes[0].set_ylabel('Known-style action recovery %');axes[0].legend()
    axes[1].bar(x,cos);axes[1].axhline(.85,color='red',ls='--',label='screen threshold')
    axes[1].axhline(summary['frozen_geometry']['shift']['median_cosine'],color='black',ls=':',label='Frozen shift')
    axes[1].set_ylim(-1,1);axes[1].set_ylabel('Shift bowl-response median cosine');axes[1].legend(fontsize=8)
    for i,cut in enumerate(CUTS):
        clean=summary['clean'][cut]['loto_mean']['xyz']
        axes[2].bar(i,clean['mean']);axes[2].scatter(i,clean['p95'],marker='x',color='black')
    axes[2].axhline(.015,color='red',ls='--');axes[2].set_xticks([0,1],CUTS)
    axes[2].set_ylabel('Clean214 mean drift; x=P95 (LOTO mean)')
    for ax in axes[:2]:ax.set_xticks(x,labels,fontsize=8)
    fig.suptitle('Finite source-only fixed-bias probes; not success rates or a universal upper bound')
    fig.tight_layout();fig.savefig(OUT/'action_screen.png',dpi=140);plt.close(fig)


if __name__=='__main__':main()
