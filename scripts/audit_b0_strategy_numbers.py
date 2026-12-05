"""Recompute reviewer numbers from existing compact evidence; no new evaluation."""
import argparse,gzip,hashlib,json,math,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SUB=ROOT/'docs/data/dacsc_bridge_stage0_v1/final/subspaces.json.gz'
SAMPLES=ROOT/'docs/data/soh_pair_ablation_v1/final/evaluation/compact_samples.json.gz'


def audit():
    subs=json.loads(gzip.decompress(SUB.read_bytes()));rows=json.loads(gzip.decompress(SAMPLES.read_bytes()));lookup={r['id']:r for r in rows}
    traces=[]
    for view in (0,1):
        selected=[r for r in subs['rows'] if r['cut']=='post' and r['view']==view]
        fold=[]
        for r in selected:
            bg=sum(r['axes']['channel']['background_eigenvalues']);geo=sum(r['axes']['channel']['geometry_eigenvalues'])
            fold.append(dict(held_task=r['held_task'],background_trace=bg,geometry_trace=geo,energy_ratio=bg/geo,rms_ratio=math.sqrt(bg/geo)))
        traces.append(dict(view=view,folds=fold,ratio_of_mean_traces=statistics.mean(r['background_trace'] for r in fold)/statistics.mean(r['geometry_trace'] for r in fold)))
    def distance(a,b):return math.sqrt(sum((a[i]-b[i])**2 for i in range(3)))
    geometry=[];style=[]
    for r in rows:
        if r['category']=='geometry' and r['extra']['style']=='clean' and r['extra']['pose']!='base':
            geometry.append(distance(r['first_actions']['frozen'],lookup[f"geo_t{r['task']}_base_clean"]['first_actions']['frozen']))
        if r['category']=='style':style.append(distance(r['first_actions']['frozen'],lookup[f"style_t{r['task']}_clean"]['first_actions']['frozen']))
    def stats(x):
        s=sorted(x);return dict(n=len(s),minimum=s[0],maximum=s[-1],lower_middle=s[len(s)//2-1],upper_middle=s[len(s)//2],standard_median=statistics.median(s))
    result=dict(status='EXISTING_EVIDENCE_NUMBERS_RECOMPUTED',post_traces=traces,geometry_xyz=stats(geometry),style_xyz=stats(style),
        hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (SUB,SAMPLES)},
        definitions='Traces are uncentered mean feature-difference energies,not stochastic sensor SNR;actions are native first-step XYZ command units,not mm',
        upper_middle_is_not_standard_even_sample_median=True,no_new_model_calls=True,no_new_training=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.parent.mkdir(parents=True,exist_ok=True)
    assert not a.out.exists();r=audit();a.out.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
