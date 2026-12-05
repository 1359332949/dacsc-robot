"""Current unhooked source3->7 versus captured v2; never reports task success."""
import numpy as np
from capture_bridge_source_v2 import OUT,ROOT,lock,read,write,sha,load_actor,BASE_HASH,model_hash,buffers_hash
from phase3_smolvla_common import setup_case,seed_torch
from dacsc.exposure_capture import rng_digest
from audit_smolvla_causal_source import framehash


def main():
    lock();actor=load_actor();policy=actor._model;assert model_hash(policy)==BASE_HASH
    before=(buffers_hash(policy),[p._version for p in policy.parameters()]);rows=[]
    for task in (3,7):
        expected_frames={r['step']:r for r in read(OUT/'tasks'/f'task{task}'/'frames.json')['rows']}
        expected_trace=read(OUT/'tasks'/f'task{task}'/'trace.json')['rows']
        mismatches=[];source_steps=0;checked=0
        suite,_,obs=setup_case(task,0)
        try:
            actor.reset(0);seed_torch(0)
            for step in range(220):
                if step in expected_frames:
                    actual=framehash(actor._build_observation(obs));expected=expected_frames[step]['input_sha256'];checked+=1
                    if actual!=expected:mismatches.append(dict(step=step,kind='input',actual=actual,expected=expected))
                rng_before=rng_digest();action=actor.act(obs);rng_after=rng_digest()
                if step>=len(expected_trace):mismatches.append(dict(step=step,kind='extra_native_step'))
                else:
                    ex=expected_trace[step]
                    if rng_before!=ex['rng_before'] or rng_after!=ex['rng_after']:mismatches.append(dict(step=step,kind='RNG'))
                    if np.asarray(action).tolist()!=ex['action']:
                        mismatches.append(dict(step=step,kind='action',max_abs=float(np.max(np.abs(np.asarray(action)-np.asarray(ex['action']))))))
                result=suite.step(action);source_steps+=1;obs=result.obs
                if result.done or result.success:break
        finally:suite.close()
        if source_steps!=len(expected_trace):mismatches.append(dict(kind='length',native=source_steps,v2=len(expected_trace)))
        rows.append(dict(task=task,source_steps=source_steps,sampled_inputs_checked=checked,mismatches=mismatches,
            all_equal=len(mismatches)==0))
        print('SOURCE_NATIVE_SEQUENCE_TASK',task,source_steps,'mismatches',len(mismatches),flush=True)
    assert model_hash(policy)==BASE_HASH and before==(buffers_hash(policy),[p._version for p in policy.parameters()])
    write(OUT/'native_sequence_audit.json',dict(status='PASS' if all(r['all_equal'] for r in rows) else 'MISMATCH_REQUIRES_ATTRIBUTION',
        dataset_manifest_sha256=sha(OUT/'manifest.json'),rows=rows,script_sha256=sha(__file__),
        source_only_no_training_no_dev_no_blind=True,
        note='Contemporaneous unhooked3->7 sequence againstv2;does not by itself identify why historical214 differs.'))


if __name__=='__main__':main()
