"""Independent NumPy refit/count verification; no producer imports or models."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def ref(x):
    return np.quantile(x,.5,axis=0),np.maximum(np.quantile(x,.75,axis=0)-np.quantile(x,.25,axis=0),1e-6)

def score(x,r):return np.maximum((r[0]-x)/r[1],0).max(-1).mean(-1)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root
    m=read(root/'manifest.json');s=read(root/'summary.json');raw_audit=read(root/'raw_audit.json');source=read(root/'source_features.json');fits=read(root/'source_fit.json')
    assert s['manifest_sha256']==sha(root/'manifest.json') and s['source_fit_sha256']==sha(root/'source_fit.json')
    assert s['audit_sha256']==sha(root/'raw_audit.json') and raw_audit['status']=='PASS'
    assert source['total']==len(source['rows'])==214
    raw={t:np.asarray([r['features'] for r in source['rows'] if r['task']==t],np.float64) for t in range(10)}
    max_refit=0.
    for t in range(10):
        f=fits[str(t)];outer=set(range(10))-{t}
        assert set(f['outer_tasks'])==outer
        calibration=[]
        for h,inner in f['inner_tasks'].items():
            assert set(inner)==outer-{int(h)}
            calibration.extend(score(raw[int(h)],ref(np.concatenate([raw[k] for k in inner]))).tolist())
        fit=ref(np.concatenate([raw[k] for k in sorted(outer)]))
        for want,got in ((fit[0],f['median']),(fit[1],f['scale']),
                         (np.quantile(calibration,.95),f['threshold'])):
            err=float(np.max(np.abs(np.asarray(want)-np.asarray(got))));max_refit=max(max_refit,err)
            assert np.allclose(want,got,rtol=2e-5,atol=2e-5),(t,err)
    rows=[];max_score=0.
    for c in m['cases']:
        pth=root/'cases'/(c['id']+'.json');r=read(pth);assert r['case']==c and sha(pth)==raw_audit['raw_sha256'][c['id']]
        assert c['init_index'] in (1,2) and r['historical_pixels_exact'] and r['historical_actions_only']
        f=fits[str(c['task_id'])];f0=(np.asarray(f['median']),np.asarray(f['scale']))
        val=float(score(np.asarray(r['features']),f0));max_score=max(max_score,abs(val-r['score']))
        assert np.isclose(val,r['score'],rtol=2e-5,atol=2e-5)
        assert bool(val>f['threshold'])==r['optical']
        assert bool(r['deep_score']>r['deep_threshold'])==r['deep']
        assert r['combined']==(r['deep'] and r['optical'])
        assert set(r['source_fit_tasks'])==set(range(10))-{c['task_id']}
        rows.append(r)
    for group,d in s['groups'].items():
        rr=[r for r in rows if r['case']['group']==group or r['case']['subgroup']==group]
        assert len(rr)==d['n']
        for k in ('deep','optical','combined'):assert sum(r[k] for r in rr)==d[k]
        for name,g in (('old_soh','deep'),('candidate','combined')):
            for k,sl in (('xyz',slice(0,3)),('rotation',slice(3,6))):
                def error(r,a):return float(np.linalg.norm(np.asarray(a,np.float32)[sl]-np.asarray(r['clean_action'],np.float32)[sl]))
                base=sum(error(r,r['frozen_action']) for r in rr)
                err=sum(error(r,r['soh_action'] if r[g] else r['frozen_action']) for r in rr)
                reported=d['action_proxy'][name][k]
                if base==0:assert reported is None
                else:assert abs(100*(1-err/base)-reported)<1e-8
    positives=[r['score'] for r in rows if r['case']['group']=='Sensor'];negative=[r['score'] for r in rows if r['case']['group']!='Sensor']
    auc=sum((x>y)+.5*(x==y) for x in positives for y in negative)/(len(positives)*len(negative))
    assert auc==s['ranking_auc_vs_nonSensor30']['Sensor']
    assert s['policy_inference_calls']==s['closed_loop_episodes']==0
    result=dict(status='PASS',script_sha256=sha(Path(__file__)),manifest_sha256=sha(root/'manifest.json'),summary_sha256=sha(root/'summary.json'),
                source_frames=214,target_frames=50,independent_numpy_source_refit=True,max_source_refit_difference=max_refit,
                max_target_score_difference=max_score,all_count_and_proxy_recomputations_match=True,no_model_inference=True,no_rollouts=True)
    (root/'external_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,6))
    styles={'Clean':('o','#666666'),'Lighting':('s','#e69f00'),'Background':('D','#0072b2'),
            'motion_blur':('^','#009e73'),'gaussian_blur':('v','#cc79a7'),'zoom_blur':('P','#d55e00'),
            'glass_blur':('X','#56b4e9'),'fog':('*','#332288')}
    for g,(marker,color) in styles.items():
        rr=[r for r in rows if (r['case']['subgroup'] if r['case']['group']=='Sensor' else r['case']['group'])==g]
        ax.scatter([r['score']/r['threshold'] for r in rr],[r['deep_score']/r['deep_threshold'] for r in rr],
                   marker=marker,color=color,label=f'{g} (n={len(rr)})',s=60,alpha=.85)
    ax.axvline(1,color='black',linestyle='--',linewidth=1);ax.axhline(1,color='black',linestyle='--',linewidth=1)
    ax.set_xlabel('Optical deficiency / source-only threshold');ax.set_ylabel('Original deep shift score / source-only threshold')
    ax.set_title('Existing Dev50: candidate accepts only upper-right quadrant\nThresholds fitted on source tasks; no policy inference')
    ax.grid(alpha=.15);ax.legend(fontsize=8,loc='best');fig.tight_layout();fig.savefig(root/'gate_separability.png',dpi=160);plt.close(fig)

if __name__=='__main__':main()
