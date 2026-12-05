"""Fixed route1 schedule: exact task, frame, family and scope margins."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

FAMILIES=('fourier','stripes','checker','gradient','fractal','wood')
SCOPES=('table-only','wall-only','table+wall')
ROOT=Path(__file__).resolve().parents[1]


def seed_for(task,frame,family,surface):
    if family not in FAMILIES or surface not in ('table','wall'):raise ValueError('unknown material')
    text=f'dacsc-route1-3d-v1|20261206|{task}|0|{frame}|{family}|{surface}'
    return max(1,int.from_bytes(hashlib.sha256(text.encode()).digest()[:8],'big')&((1<<63)-1))


def schedule():
    old=json.loads((ROOT/'docs/data/dacsc_v3_source_plan_v1/planned_draws.json').read_text())
    source=[dict(task=r['task'],frame=r['frame']) for r in old]
    conditions=[(f,s) for i,f in enumerate(FAMILIES) for j,s in enumerate(SCOPES) for _ in range(356+int(j!=i%3))]
    assert len(conditions)==6420
    random.Random(20261206).shuffle(conditions)
    rows=[]
    for d,(base,(family,scope)) in enumerate(zip(source,conditions)):
        rows.append(dict(draw=d,block=d//214,**base,family=family,scope=scope,noise_seed=old[d]['noise_seed'],
            material_seeds={s:seed_for(base['task'],base['frame'],family,s) for s in ('table','wall')}))
    assert set(Counter(r['task'] for r in rows).values())=={642}
    assert set(Counter((r['task'],r['frame']) for r in rows).values())=={53,54}
    assert set(Counter(r['family'] for r in rows).values())=={1070}
    assert set(Counter(r['scope'] for r in rows).values())=={2140}
    return rows

if __name__=='__main__':
    p=ROOT/'docs/data/dacsc_route1_3d_v1';p.mkdir(exist_ok=True)
    out=p/'planned_draws.json';assert not out.exists(),'immutable schedule'
    out.write_text(json.dumps(schedule(),indent=2)+'\n');print(out)
