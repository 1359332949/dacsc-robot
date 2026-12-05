"""Deterministic B0 source draw/recipe schedule; no model or environment access."""
import numpy as np

COUNTS=(15,19,32,15,22,32,22,19,17,21)
FAMILIES=('fourier','stripes','checker','gradient','fractal','wood')
RECIPES=('hard','shade_mix')
EPOCHS=30
LAMBDA_ACTION=0.10331801156527444


def make_plan():
    frames=[(t,i) for t,n in enumerate(COUNTS) for i in range(n)]
    shuffle=np.random.default_rng(0)
    recipes=np.random.default_rng(104729)
    combinations=[(f,r) for f in FAMILIES for r in RECIPES]
    rows=[];block=[]
    for epoch in range(EPOCHS):
        for step,offset in enumerate(shuffle.permutation(len(frames))):
            d=len(rows)
            if d%12==0:block=recipes.permutation(12).tolist()
            family,recipe=combinations[block[d%12]]
            task,frame=frames[int(offset)]
            rows.append(dict(draw=d,epoch=epoch,step=step,task=task,frame=frame,
                family=family,recipe=recipe,spec_seeds=[100000000+2*d,100000001+2*d],noise_seed=200000000+d))
    assert len(rows)==6420
    return rows


def validate_plan(rows):
    assert rows==make_plan(),'draw schedule mismatch'
    for epoch in range(EPOCHS):
        group=rows[214*epoch:214*(epoch+1)]
        assert len({(r['task'],r['frame']) for r in group})==214
    for d in range(0,len(rows),12):
        assert len({(r['family'],r['recipe']) for r in rows[d:d+12]})==12
    assert sum(r['recipe']=='hard' for r in rows)==3210
    return True
