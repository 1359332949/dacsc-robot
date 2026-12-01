"""Read raw pairs, audit provenance/action/RNG invariants, generate closeout tables."""
import argparse,hashlib,json,re
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
ROOT=Path('/hy-tmp/patch-diag');OUT=ROOT/'runs/phase4_closeout_20261201'
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.pending');q.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');q.replace(p)
def readrows(directory):
    rows=[]
    for p in sorted(directory.glob('*.json')):
        r=json.loads(p.read_text());seed=int(re.match(r's([0-9]+)_',p.name).group(1))
        if 'seed' in r:assert r['seed']==seed
        else:
            assert seed==0,'Only historical seed0 records lacked outer metadata'
            r=dict(r,seed=seed,legacy_seed0_from_filename=True)
        rows.append(r)
    return rows
def calc(rows,arm='soh',ref='frozen'):
    f=np.array([r['arms'][ref]['success'] for r in rows],bool);g=np.array([r['arms'][arm]['success'] for r in rows],bool)
    res=int((~f&g).sum());harm=int((f&~g).sum());tasks=sorted({r['case']['task_id'] for r in rows})
    nums=np.array([sum(int(r['arms'][arm]['success'])-int(r['arms'][ref]['success']) for r in rows if r['case']['task_id']==t) for t in tasks]);dens=np.array([sum(r['case']['task_id']==t for r in rows) for t in tasks])
    draws=np.random.default_rng(2026120101).integers(0,len(tasks),size=(10000,len(tasks)))
    ci=np.percentile(100*nums[draws].sum(1)/dens[draws].sum(1),[2.5,97.5]).tolist()
    result=dict(n=len(rows),reference=ref,arm=arm,reference_success=int(f.sum()),success=int(g.sum()),rescued=res,harmed=harm,net=res-harm,
        delta_pp=100*(res-harm)/len(rows),p=float(binomtest(res,res+harm,.5).pvalue) if res+harm else 1.,task_cluster95_pp=ci)
    trace=[r['arms'][arm]['trace'] for r in rows];gates=[x['gate'] for t in trace for x in t]
    result['gate']=dict(accepted=sum(g['accepted'] for g in gates),replans=len(gates),
        rate=sum(g['accepted'] for g in gates)/len(gates),first_accepted=sum(t[0]['gate']['accepted'] for t in trace),
        episodes_ever=sum(any(x['gate']['accepted'] for x in t) for t in trace),
        episodes_later_trigger_only=sum(not t[0]['gate']['accepted'] and any(x['gate']['accepted'] for x in t[1:]) for t in trace))
    return result

def audit(rows):
    keys=set();equal=0;replans=0
    for r in rows:
        key=(r['seed'],r['case']['id']);assert key not in keys;keys.add(key)
        f=r['arms']['frozen'];c=r['case']
        for name,a in r['arms'].items():
            assert a['start']==f['start'] and a['observed_start']==f['observed_start']
            assert a['finite_actions'] and a['weights_frozen_and_versions_unchanged']
            assert a['steps']==len(a['trace']) and 0<a['steps']<=220
            h=hashlib.sha256()
            for i,x in enumerate(a['trace']):
                assert x['step']==i;action=np.array(x['action'],np.float32);assert action.shape==(7,) and np.isfinite(action).all();h.update(action.tobytes());replans+=1
                if name!='frozen':
                    g=x['gate'];assert g['ema_beta']==0 and g['encoder_calls']==(4 if g['accepted'] else 2)
                    assert g['accepted']==(g['score']>g['threshold'])
            assert h.hexdigest()==a['action_sha256']
            for e in a['rounding_events']:assert e['pixels']<=64 and e['max_lsb']<=1
            if name=='frozen':continue
            for x,y in zip(f['trace'],a['trace']):
                assert x['rng_before']==y['rng_before'] and x['rng_after']==y['rng_after']
                if x['snapshot']==y['snapshot'] and x['render_state']==y['render_state'] and not y['gate']['accepted']:
                    assert np.array_equal(np.array(x['action'],np.float32),np.array(y['action'],np.float32));equal+=1
    return dict(status='PASS',pairs=len(rows),replans=replans,same_input_rejected_exact_checks=equal)

def main(stage):
    d=OUT/stage;rows=readrows(d/'pairs')
    assert len(rows)==(60 if stage=='safety' else 20)
    result=dict(stage=stage,audit=audit(rows),comparisons={})
    selections={'all':rows}
    for g in sorted({r['case']['group'] for r in rows}):selections[g]=[r for r in rows if r['case']['group']==g]
    for s in sorted({r['seed'] for r in rows}):
        for g in sorted({r['case']['group'] for r in rows}):selections[f'seed{s}_{g}']=[r for r in rows if r['seed']==s and r['case']['group']==g]
    for g in sorted({r['case']['subgroup'] for r in rows}):selections[f'subgroup_{g}']=[r for r in rows if r['case']['subgroup']==g]
    comps=[('soh','frozen')] if stage=='safety' else [('soh','frozen'),('beta0','frozen'),('soh','beta0')]
    result['comparisons']={f'{a}_vs_{b}':{g:calc(rr,a,b) for g,rr in selections.items()} for a,b in comps}
    if stage=='safety':
        old=readrows(ROOT/'runs/phase4_soh_v2_3seed/pairs')
        assert len(old)==90 and all(r['case']['group'] in ('Sensor','Background') for r in old)
        allrows=rows+old;assert len(allrows)==150
        result['combined_audit']=audit(allrows)
        result['combined150']={g:calc([r for r in allrows if r['case']['group']==g]) for g in ('Clean','Lighting','Background','Sensor')}
        result['combined150']['Total']=calc(allrows)
        result['combined_per_seed']={str(s):calc([r for r in allrows if r['seed']==s]) for s in (0,1,2)}
    result['raw_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (d/'pairs').glob('*.json')}
    result['limitations']=['Previously accessed Spatial Dev; no independent confirmation.','Pointwise gate quantile is not an episode safety guarantee.','Beta checkpoints separately trained; no temporal smoothness claim from success rates.','Zero-discordance bootstrap is not equivalence proof.']
    write(d/'summary.json',result)
    lines=[f'# SOH frozen closeout: {stage}','','Native BF16 / CPU pixels / H50 E1 Euler10 / max220 / EGL / noise0 / EMA0.','',
    '| comparison/group | Frozen or reference | SOH or candidate | rescue/harm | delta pp | exact p | task-cluster 95% CI pp | gate rate |','|---|---:|---:|---:|---:|---:|---|---:|']
    tables={'combined150':result['combined150']} if stage=='safety' else result['comparisons']
    for comp,groups in tables.items():
        for g,r in groups.items():
            lines.append(f"| {comp}/{g} | {r['reference_success']}/{r['n']} | {r['success']}/{r['n']} | {r['rescued']}/{r['harmed']} | {r['delta_pp']:+.2f} | {r['p']:.6g} | {r['task_cluster95_pp']} | {r['gate']['rate']:.2%} |")
    lines+=['']+result['limitations'];(d/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result.get('combined150',result['comparisons']),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('safety','beta'),required=True);main(p.parse_args().stage)
