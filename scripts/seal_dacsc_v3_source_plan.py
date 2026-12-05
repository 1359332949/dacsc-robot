"""Seal bounded source-only design metadata. Never opens a simulator or policy."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/data/dacsc_v3_source_plan_v1'
CODE=('scripts/seal_dacsc_v3_source_plan.py','docs/DACSC_V3_SOURCE_PROTOCOL.md','docs/DACSC_V3_SOURCE_REVIEW.md')
SEED=20261205


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def schedule():
    rows=[]
    for task in range(10):
        for j in range(642):
            frame=j%12
            rows.append(dict(task=task,frame=frame,source_step=frame*6,
                single_init=0,multi_init=(j//12+j%12)%3))
    random.Random(SEED).shuffle(rows)
    g=random.Random(SEED+1)
    families=('fourier','stripes','checker','gradient','fractal','wood')
    scopes=('table-only','wall-only','table+wall')
    for d,r in enumerate(rows):
        r.update(draw=d,block=d//214,family=families[d%6],scope=scopes[(d//6)%3],
                 material_spec_seed=g.randrange(2**63),noise_seed=g.randrange(2**63))
    assert len(rows)==6420
    assert set(Counter(r['task'] for r in rows).values())=={642}
    assert set(Counter((r['task'],r['multi_init']) for r in rows).values())=={214}
    assert set(Counter((r['task'],r['frame']) for r in rows).values())=={53,54}
    assert set(Counter((r['task'],r['multi_init'],r['frame']) for r in rows).values())=={17,18}
    return rows


def analytical_sanity():
    def norm(x):
        m=sum(x)/len(x);v=sum((y-m)**2 for y in x)/len(x)
        return [(y-m)/math.sqrt(v+1e-6) for y in x]
    a,b=[0.,2.],[1.,3.]
    # A counterexample to universal signal preservation, not a VLA prediction.
    assert norm(a)==norm(b) and a!=b
    return dict(kind='mathematical_counterexample_not_robot_experiment',a=a,b=b,
        normalized_a=norm(a),normalized_b=norm(b),different_inputs_same_normalized_output=True,
        conclusion='matching moments does not imply preservation of task-relevant differences')


def seal():
    assert all((ROOT/p).exists() for p in CODE)
    assert not (OUT/'protocol_seal.json').exists(),'sealed plan exists; use --verify, never overwrite'
    OUT.mkdir(parents=True,exist_ok=True)
    rows=schedule();write(OUT/'planned_draws.json',rows)
    cases=[dict(task=t,init_index=i,role='fit' if i<3 else 'source_validation_only_relative_to_this_run',
                sampled_steps=list(range(0,67,6)),candidate_only=True)
           for t in range(10) for i in range(4)]
    write(OUT/'candidate_cases.json',cases)
    write(OUT/'analytical_counterexample.json',analytical_sanity())
    dev=ROOT/'docs/data/static_visual_v2_suite/final/dev_manifest.json'
    blind=ROOT/'docs/data/static_visual_v2_suite/final/blind_manifest.json'
    # Metadata only: no pixel/action/outcome assets are opened.
    d=json.loads(dev.read_text());b=json.loads(blind.read_text())
    write(OUT/'exclusion_metadata_status.json',dict(status='INCOMPLETE_NOT_ZERO_OVERLAP_PASS',
        metadata_only=True,files={str(dev.relative_to(ROOT)):sha(dev),str(blind.relative_to(ROOT)):sha(blind)},
        dev_case_count=len(d['cases']),dev_init_index_counts=dict(Counter(str(c.get('init_state_index')) for c in d['cases'])),
        local_blind_manifest_cases=len(b['cases']),
        no_global_blind_absence_claim=True,no_rgb_actions_outcomes_opened=True,
        missing=['complete physical-state exclusion catalog','candidate train/validation physical coordinates',
                 'old32 displaced-endpoint coordinates and distance proof','contact/support validity for new geometry pairs']))
    paths=[OUT/p for p in ('planned_draws.json','candidate_cases.json','analytical_counterexample.json','exclusion_metadata_status.json','literature_receipt.json')]
    assert all(p.exists() for p in paths)
    record=dict(schema='dacsc_v3_source_plan_v1',status='DESIGN_SEALED_COLLECTION_NOT_ADMITTED',
        seed=SEED,source_only=True,actual_new_capture_count=0,actual_training_updates=0,
        scheduled_draws=6420,planned_updates=810,batch_size=8,blocks=30,block_draws=214,
        training_source_state_upper_bound=360,source_validation_state_upper_bound=120,new_geometry_candidate_pairs=40,
        arms=['A00_single_2d','A10_single_3d','A11_multi_3d'],
        code_sha256={p:sha(ROOT/p) for p in CODE},artifact_sha256={p.name:sha(p) for p in paths},
        prerequisite_status='PENDING_C0_EXCLUSIONS_NONZERO_FRAME_ORIENTATION_CACHE_PREFLIGHT',
        no_collection_training_or_target_evaluation_authorized_by_this_seal=True)
    write(OUT/'protocol_seal.json',record)
    verify()


def verify():
    r=json.loads((OUT/'protocol_seal.json').read_text())
    assert r['status']=='DESIGN_SEALED_COLLECTION_NOT_ADMITTED'
    assert r['actual_new_capture_count']==r['actual_training_updates']==0
    for p,h in r['code_sha256'].items():assert sha(ROOT/p)==h,p
    for p,h in r['artifact_sha256'].items():assert sha(OUT/p)==h,p
    rows=json.loads((OUT/'planned_draws.json').read_text());assert rows==schedule()
    groups=[rows[b*214+j:b*214+min(j+8,214)] for b in range(30) for j in range(0,214,8)]
    assert len(groups)==810 and sum(map(len,groups))==6420
    assert Counter(map(len,groups))=={8:780,6:30}
    assert analytical_sanity()==json.loads((OUT/'analytical_counterexample.json').read_text())
    print(json.dumps(dict(status='DESIGN_INTEGRITY_PASS',collection_admitted=False,
        planned_cases=40,planned_draws=len(rows),planned_updates=len(groups),seal_sha256=sha(OUT/'protocol_seal.json'))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');a=p.parse_args()
    verify() if a.verify else seal()
