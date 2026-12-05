"""Read-only independent mapping/mask audit; never constructs a policy or simulator."""
import numpy as np
import torch
from probe_bridge_stage0 import (OUT, ORACLE, RECEIPT, lock, read, write, sha, framehash,
                                load_batch, FAMILIES, IMAGE_KEYS, RAW_KEYS, procedural)


def main():
    m=lock();rows={r['id']:r for r in m['selected']}
    tasks={r['task']:r for r in read(RECEIPT)['tasks']};clean_count=0
    for row in rows.values():
        if row['category']!='clean':continue
        t,i=row['task'],row['extra']['frame']
        assert row['id']==f'clean_t{t}_i{i}'
        assert row['input_sha256']==tasks[t]['frame_sha256'][i]
        load_batch(row);clean_count+=1
    assert clean_count==214
    geometry_count=0
    for g in m['geometry']:
        t=g['task'];assert t!=5 and g['axis'] in (0,1) and abs(abs(g['offset'])-.01)<1e-12
        label=f"a{g['axis']}_{'neg' if g['offset']<0 else 'pos'}"
        base=load_batch(rows[f'geo_t{t}_base_clean'])
        for style in ('clean','table','scene'):
            row=rows[f'geo_t{t}_{label}_{style}'];b=load_batch(row)
            assert row['extra']['pose']==label and row['extra']['style']==style
            assert b['task']==base['task'] and torch.equal(b['observation.state'],base['observation.state'])
            geometry_count+=1
    assert geometry_count==96
    procedural_count=0
    for t in range(10):
        base=load_batch(rows[f'style_t{t}_clean'])
        with np.load(ORACLE/'raw'/f'task{t}.npz',allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files}
        for j,family in enumerate(FAMILIES):
            b=dict(base)
            for v,(key,rawkey) in enumerate(zip(IMAGE_KEYS,RAW_KEYS)):
                image=np.ascontiguousarray(raw[rawkey][::-1,::-1]);fg=raw[f'fg_view{v}']
                x=procedural(image,fg,family,m['seed']+100*t+10*j+v)
                assert np.array_equal(x[fg],image[fg])
                b[key]=torch.from_numpy(x.copy()).permute(2,0,1)[None].float()/255
            receipt=read(OUT/'capture'/f'proc_t{t}_{family}.json')
            assert receipt['input_sha256']==framehash(b)
            procedural_count+=1
    assert procedural_count==40
    write(OUT/'input_provenance_audit.json',dict(status='PASS',script_sha256=sha(__file__),
        manifest_sha256=sha(OUT/'manifest.json'),source_receipt_sha256=sha(RECEIPT),
        exact_source_frame_mapping=clean_count,controlled_pose_state_language_checks=geometry_count,
        procedural_input_hash_reconstructions=procedural_count,foreground_unchanged_both_views=True,
        no_policy_no_simulator_no_backward=True))
    print('BRIDGE_INPUT_PROVENANCE_PASS',flush=True)


if __name__=='__main__':main()
