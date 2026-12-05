"""Unchanged source gates plus explicitly cached-Control paired comparison."""
import argparse,json,traceback
from pathlib import Path
import numpy as np
import torch
import train_dacsc_b0 as base
import train_dacsc_b0_batched as parent
import run_b0_gate_full as full
import eval_dacsc_b0_native as native
from eval_soh_pair_ablation_v1 import errors

OUT=full.OUT
native.TRAIN=OUT
native.DEST=OUT/'evaluation'
native.CODE=tuple(dict.fromkeys((*native.CODE,*full.CODE,'dacsc/b0_gate_optimizer.py','scripts/run_b0_gate_lr.py','scripts/benchmark_dacsc_b0_batches.py')))
OLD=parent.OUT/'evaluation'


def compare_cached_control():
    m=full.lock();new=native.DEST
    ns=base.read(new/'summary.json');old=base.read(OLD/'summary.json')
    assert base.sha(OLD/'manifest.json')==m['control_evaluation_manifest_sha256']
    assert base.sha(OLD/'independent_audit.json')==m['control_evaluation_audit_sha256']
    assert base.sha(OLD/'summary.json')==m['control_evaluation_summary_sha256']
    assert base.read(OLD/'manifest.json')['checkpoint_sha256']==m['control_checkpoint_sha256']
    samples=[base.read(p) for p in sorted((new/'samples').glob('*.json'))];assert len(samples)==527
    data={};cache_proofs=[]
    for row in samples:
        previous=base.read(OLD/'samples'/f"{row['id']}.json")
        assert row['input_sha256']==previous['input_sha256']
        op=OLD/'actions'/f"{row['id']}.npz";np_=new/'actions'/f"{row['id']}.npz"
        assert base.sha(op)==previous['action_file_sha256'] and base.sha(np_)==row['action_file_sha256']
        with np.load(op) as a,np.load(np_) as b:
            assert np.array_equal(a['frozen'],b['frozen']),(row['id'],'Frozen replay mismatch')
            data[row['id']]=dict(frozen=b['frozen'].copy(),control=a['b0'].copy(),treatment=b['b0'].copy())
        cache_proofs.append(dict(id=row['id'],input_sha256=row['input_sha256'],control_action_sha256=previous['action_file_sha256'],fresh_action_sha256=row['action_file_sha256']))
    bootstrap=np.random.default_rng(20261205).integers(0,10,(10000,10));result={}
    groups={'known_style20':[r for r in samples if r['category']=='style'],
        'procedural_seed120':[r for r in samples if r['category']=='procedural' and not r['extra']['heldout_generator']],
        'procedural_family40':[r for r in samples if r['category']=='procedural' and r['extra']['heldout_generator']]}
    groups.update({f'known_{style}':[r for r in groups['known_style20'] if r['extra']['style']==style] for style in ('table','scene')})
    for group,rows in groups.items():
        values={'n':len(rows)}
        for component in ('xyz','rotation'):
            sums=np.zeros((10,3),np.float64)
            for row in rows:
                reference=f"style_t{row['task']}_clean" if row['category']=='style' else f"clean_t{row['task']}_i0"
                ref=data[reference]['frozen']
                for col,arm in enumerate(('frozen','control','treatment')):sums[row['task'],col]+=errors(data[row['id']][arm],ref)[component]
            total=sums.sum(0);assert total[0]>1e-12
            cr=100*(1-total[1]/total[0]);tr=100*(1-total[2]/total[0]);delta=tr-cr
            assert abs(cr-old['recovery'][group][component]['recovery_pct'])<1e-10
            assert abs(tr-ns['recovery'][group][component]['recovery_pct'])<1e-10
            boot=sums[bootstrap].sum(1);assert (boot[:,0]>1e-12).all()
            ci=np.quantile(100*(boot[:,1]-boot[:,2])/boot[:,0],[.025,.975]).tolist()
            values[component]=dict(control_recovery_pct=float(cr),treatment_recovery_pct=float(tr),
                treatment_minus_control_recovery_points=float(delta),task_cluster_ci95_points=ci)
        result[group]=values
    clean=[r for r in samples if r['category']=='clean'];assert len(clean)==214
    cleanstats={}
    for component in ('xyz','rotation'):
        sums=np.zeros((10,3),np.float64)
        for row in clean:
            ref=data[row['id']]['frozen'];sums[row['task'],0]+=1
            sums[row['task'],1]+=errors(data[row['id']]['control'],ref)[component]
            sums[row['task'],2]+=errors(data[row['id']]['treatment'],ref)[component]
        total=sums.sum(0);boot=sums[bootstrap].sum(1)
        cleanstats[component]=dict(control_mean=float(total[1]/total[0]),treatment_mean=float(total[2]/total[0]),
            treatment_minus_control_mean=float((total[2]-total[1])/total[0]),
            task_cluster_ci95_mean_difference=np.quantile((boot[:,2]-boot[:,1])/boot[:,0],[.025,.975]).tolist())
    out=dict(status='CACHED_CONTROL_COMPARISON_AUDIT_PASS',control_is_historical_cached_not_fresh=True,
        source_inputs=527,fresh_predictions=1054,cached_control_predictions=527,input_hashes_all_match=True,frozen_predictions_all_bit_exact=True,
        control_checkpoint_sha256=base.read(OLD/'manifest.json')['checkpoint_sha256'],treatment_checkpoint_sha256=base.read(new/'manifest.json')['checkpoint_sha256'],
        recovery=result,clean=cleanstats,geometry=dict(control=old['geometry'],treatment=ns['geometry']),
        gates=dict(control=old['gates'],treatment=ns['gates']),bootstrap_tasks=10,bootstrap_draws=10000,bootstrap_seed=20261205,
        no_new_acceptance_thresholds=True,no_dev_no_blind_no_closed_loop=True)
    base.write(new/'cached_control_input_action_audit.json',dict(proofs=cache_proofs))
    base.write(new/'cached_control_comparison.json',out)
    base.write(OUT/'status.json',dict(stage='SOURCE_EVALUATION_COMPLETE',updates=810,draws=6420,epochs_complete=30,
        method_admission=ns['status'],gates=ns['gates'],audit_status=ns['audit_status'],cached_control_audit='PASS',
        final_checkpoint_sha256=out['treatment_checkpoint_sha256'],no_automatic_next_stage=True))
    print(json.dumps(out,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('evaluate','report','compare','all'));a=p.parse_args()
    try:
        full.lock()
        if a.stage in ('evaluate','all'):native.evaluate()
        if a.stage in ('report','all'):native.report()
        if a.stage in ('compare','all'):compare_cached_control()
    except Exception:
        OUT.mkdir(exist_ok=True);base.write(OUT/'evaluation_failure.json',dict(stage=a.stage,error=traceback.format_exc(),no_automatic_retry=True));raise
