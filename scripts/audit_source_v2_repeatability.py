"""Two unhooked3->7 source sequences; distinguish replay limits from sidecar effects."""
from capture_bridge_source_v2 import OUT,lock,read,write,sha,load_actor,BASE_HASH,model_hash,buffers_hash,state_digest
from phase3_smolvla_common import setup_case,seed_torch
from dacsc.exposure_capture import rng_digest,snapshot,array_digest
from audit_smolvla_causal_source import framehash
import numpy as np


def main():
    lock();actor=load_actor();policy=actor._model;assert model_hash(policy)==BASE_HASH
    before=(buffers_hash(policy),[p._version for p in policy.parameters()]);runs=[]
    for repeat in range(2):
        sequence={}
        for task in (3,7):
            suite,_,obs=setup_case(task,0);rows=[]
            try:
                actor.reset(0);seed_torch(0)
                for step in range(220):
                    batch=actor._build_observation(obs)
                    row=dict(step=step,input_sha256=framehash(batch),state_sha256=state_digest(snapshot(suite._env.sim)),
                        rgb_sha256=[array_digest(obs[k]) for k in ('agentview_image','robot0_eye_in_hand_image')],
                        rng_before=rng_digest())
                    action=actor.act(obs);row['action']=np.asarray(action).tolist();row['rng_after']=rng_digest();rows.append(row)
                    result=suite.step(action);obs=result.obs
                    if result.done or result.success:break
            finally:suite.close()
            sequence[str(task)]=rows
            print('NATIVE_REPEATABILITY',repeat,task,len(rows),flush=True)
        runs.append(sequence)
    comparisons=[]
    for task in ('3','7'):
        a,b=runs[0][task],runs[1][task];differences=[]
        for x,y in zip(a,b):
            keys=[k for k in x if x[k]!=y[k]]
            if keys:differences.append(dict(step=x['step'],different_keys=keys))
        comparisons.append(dict(task=int(task),lengths=[len(a),len(b)],mismatching_steps=len(differences),
            first_difference=differences[0] if differences else None,all_equal=not differences and len(a)==len(b)))
    assert model_hash(policy)==BASE_HASH and before==(buffers_hash(policy),[p._version for p in policy.parameters()])
    write(OUT/'native_repeatability_audit.json',dict(status='NATIVE_REPEATS_EXACT' if all(c['all_equal'] for c in comparisons) else 'NATIVE_REPLAY_NOT_BIT_EXACT',
        comparisons=comparisons,runs=runs,script_sha256=sha(__file__),no_sidecar_no_training_no_dev_no_blind=True,
        note='Both sequences have no capture sidecar;does not certify universal nondeterminism or identify its underlying mechanism.'))


if __name__=='__main__':main()
