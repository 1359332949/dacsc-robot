"""Independent read-only recomputation of the archived PRISM t0 action metrics.

No imports from the producer/operator, no model/environment access. Writes one
external_audit.json receipt; all comparisons are against sealed raw JSON rows.
"""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def norm(a,b,sl):return float(np.linalg.norm(np.asarray(a,np.float32)[sl]-np.asarray(b,np.float32)[sl]))

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root
    m=read(root/'manifest.json');s=read(root/'summary.json');audit=read(root/'independent_raw_audit.json')
    assert s['manifest_sha256']==sha(root/'manifest.json') and s['audit_sha256']==sha(root/'independent_raw_audit.json')
    assert s['audit_status']==audit['status']=='PASS'
    assert len(m['cases'])==50 and len({c['id'] for c in m['cases']})==50
    rows=[];max_error=0.
    for c in m['cases']:
        f=root/'cases'/(c['id']+'.json');r=read(f)
        assert sha(f)==audit['raw_rows'][c['id']] and r['case']==c
        assert c['init_index'] in (1,2)
        assert r['frozen_historical_bit_exact'] and r['deepgate_historical_bit_exact'] and r['no_environment_steps']
        assert set(r['actions'])==set(m['arms'])==set(r['audits'])
        for arm in m['arms']:
            assert len(r['actions'][arm])==7 and np.isfinite(r['actions'][arm]).all()
            aa=r['audits'][arm];assert aa['rng_before']==r['audits']['Frozen']['rng_before'] and aa['rng_after']==r['audits']['Frozen']['rng_after']
            assert aa['calls']['prefill']==1 and aa['calls']['flow']==10
            gg=aa['gate'];assert aa['calls']['encoder']==(gg['encoder_calls'] if gg else 2)
            if gg and 'views' in gg:
                assert len(gg['views'])==2
                for view in gg['views']:
                    assert abs(view['alpha']-view['eta']*view['psi'])<1e-12
                    assert abs(view['kappa']-view['R12']/max(view['R3'],1e-4))<1e-12
        rows.append(r)
    assert read(root/'preflight.json')['model_before']==read(root/'preflight.json')['model_after']
    for t in range(10):
        f=read(root/'folds'/f'task{t}.json');g=read(root/'view_gate.json')[str(t)]
        assert f['target_excluded']==t and set(f['fit_tasks'])==set(range(10))-{t}
        assert set(g['outer_tasks'])==set(range(10))-{t}
        assert set(f['feature_sha256'])=={str(v) for v in range(10) if v!=t}
        for h,inner in g['inner_tasks'].items():assert set(inner)==set(range(10))-{t,int(h)}
    for group,recorded in s['table'].items():
        rr=[r for r in rows if r['case']['group']==group or r['case'].get('subgroup')==group]
        assert rr
        for arm,reported in recorded.items():
            assert reported['n']==len(rr)
            for name,sl in (('xyz',slice(0,3)),('rotation',slice(3,6))):
                base=sum(norm(r['actions']['Frozen'],r['clean_frozen_action'],sl) for r in rr)
                err=sum(norm(r['actions'][arm],r['clean_frozen_action'],sl) for r in rr)
                assert abs(err-reported['sum_error'][name])<1e-8
                got=reported['pooled_reduction_pct'][name]
                if base==0:assert got is None
                else:
                    expected=100*(1-err/base);max_error=max(max_error,abs(expected-got));assert abs(expected-got)<1e-8
    clean=[r for r in rows if r['case']['group']=='Clean']
    for arm in ('full_nofft','full_fft'):
        assert all(np.array_equal(np.asarray(r['actions'][arm],np.float32),np.asarray(r['actions']['Frozen'],np.float32)) for r in clean)
    false_bg=sum(any(v['bg_applied'] for v in r['audits']['bg_l0']['gate']['views']) for r in rows if r['case']['group']=='Sensor')
    assert false_bg==s['decision']['sensor_bg_false_trigger_episodes']
    figures=read(root/'figure_coordinate_audit.json')
    assert figures['action_summary_sha256_before']==sha(root/'summary.json')
    for case_id,data in figures['cases'].items():assert sha(root/(case_id+'_omega.png'))==data['corrected_png_sha256']
    result=dict(status='PASS',script_sha256=sha(Path(__file__)),raw_cases=50,arms=len(m['arms']),
                action_vectors=50*len(m['arms']),max_metric_recalculation_error=max_error,
                manifest_sha256=sha(root/'manifest.json'),summary_sha256=sha(root/'summary.json'),
                all_source_target_exclusion=True,all_native_rng_and_call_checks=True,
                corrected_figures_verified=True,zero_closed_loop_steps=True,
                scope='Independent read-only reparse/recomputation of preserved JSON; not fresh model inference')
    (root/'external_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
