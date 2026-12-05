"""Local stdlib verifier: independent counts/status and retained file hashes."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'docs/data/dacsc_route1_3d_v2';REVIEW=DATA/'review'


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    for name,r in read(REVIEW/'review_sha256.json').items():assert sha(REVIEW/name)==r['sha256'],name
    arch=REVIEW/'metadata_archive'
    assert sha(arch/'acquisition_audit_stageA.py')==read(arch/'acquisition_audit_stageA.json')['audit_script_sha256']
    inherited=read(REVIEW/'inheritance_seal.json')
    for name,h in inherited['code_sha256'].items():assert sha(ROOT/name)==h,name
    assert inherited['validation_sha256']=='46374174bfc62d9c5e2a47a5df39a766e0269fe6e28ac6821bcbef17b1315976'
    with gzip.open(REVIEW/'feature_inputs.json.gz','rt') as f:inputs=json.load(f)['rows']
    assert len(inputs)==2280 and all(r['role']=='train' and r['init']==0 for r in inputs)
    assert len({(r['task'],r['frame'],r['family'],r['scope']) for r in inputs})==2280
    assert len([r for r in inputs if r['family']=='clean'])==120
    with gzip.open(REVIEW/'activation_rows.json.gz','rt') as f:rows=json.load(f)['rows']
    assert len(rows)==2160
    priors=read(REVIEW/'prior_summary.json');assert priors['code_sha256']==sha(ROOT/'scripts/route1_3d_v2_features_priors.py')
    totals=[0,0];activated=[0,0]
    for r in rows:
        for v in range(2):
            assert r['active'][v]==(r['score'][v]>priors['tau'][v])
            totals[v]+=int(r['visible_effect'][v]);activated[v]+=int(r['visible_effect'][v] and r['active'][v])
    assert totals==[2160,1452] and activated==[1146,443]
    assert priors['status']=='STOP_SOURCE_ACTIVATION_LT80' and priors['clean_deadzone_rate']==[1.,1.]
    assert all(abs(priors['activation_rate'][v]-activated[v]/totals[v])<1e-14 and priors['activation_rate'][v]<.8 for v in range(2))
    native=read(REVIEW/'jacobian_progress.json')['rows'];assert len(native)==120
    assert {(r['task'],r['frame']) for r in native}=={(t,f) for t in range(10) for f in range(12)}
    assert len({r['noise_sha256'] for r in native})==1
    for r in native:assert r['native_primal_bit_exact'] and r['counts']==dict(encoder=0,connector=0,cached_embed=2,prefill=1,flow=10)
    acq=read(REVIEW/'acquisition_audit.json');assert acq['inputs']==2617 and acq['same_state_view_comparisons']==9832 and acq['jitter_events']==13
    events=read(REVIEW/'egl_1lsb_jitter_events.json')['events'];assert len(events)==13
    for e in events:
        assert e['accepted'] and e['max_abs_diff']==1 and 0<e['changed_pixels']<=16 and len(e['pixels'])==e['changed_pixels']
        for p in e['pixels']:assert max(abs(a-b) for a,b in zip(p['rgb_before'],p['rgb_after']))<=1
    source=read(REVIEW/'prior_independent_audit.json');assert source['cpu_cuda_bridge_score_counts_identical'] and source['numpy_priors_and_loto_recomputed']
    assert source['source_prior_sha256']==priors['source_prior_sha256'] and source['summary_sha256']==sha(REVIEW/'prior_summary.json')
    assert source['audit_script_sha256']==sha(ROOT/'scripts/route1_v2_audit_priors.py')
    status=read(REVIEW/'status.json');assert status['status']=='STOP_SOURCE_ACTIVATION_LT80' and status['formal_training_updates']==0 and status['validation_policy_outputs']==0
    for name,n in [('route1_v2_readback_tests.log',4),('route1_v2_channel_tests.log',5),('route1_v2_prior_tests.log',3)]:
        text=(REVIEW/name).read_text();assert f'Ran {n} tests' in text and '\nOK' in text
    result=dict(status='REVIEW_AUDIT_PASS_EXPERIMENT_STOP_ACTIVATION',training_inputs=2280,validation_inputs=337,
        visible=totals,activated=activated,activation_rate=[activated[v]/totals[v] for v in range(2)],native_jacobian_frames=120,
        jitter_log_entries=13,mathematical_readback_tests=12,formal_training_updates=0,no_arm_or_validation_performance_claim=True,
        audit_script_sha256=sha(Path(__file__)))
    (DATA/'local_review_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))

if __name__=='__main__':main()
