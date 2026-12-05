"""Independent byte-level audit of the source-only v3 feasibility evidence."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/dacsc_v3_feasibility_v1'
SOURCE=ROOT/'runs/dacsc_bridge_source_v2'


def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    manifest=json.loads((OUT/'manifest.json').read_text())
    for name,h in json.loads((OUT/'artifact_sha256.json').read_text()).items():assert sha(OUT/name)==h,name
    assert sha(ROOT/'scripts/audit_dacsc_v3_feasibility.py')==manifest['script_sha256']
    assert sha(ROOT/'docs/DACSC_V3_FEASIBILITY_PLAN.md')==manifest['protocol_sha256']
    for name,h in manifest['dependencies_sha256'].items():assert sha(ROOT/name)==h,name
    assert sha(SOURCE/'manifest.json')==manifest['source_manifest_sha256']
    receipts=[]; checks=[]; frames=0
    for task in range(10):
        td=SOURCE/'tasks'/f'task{task}'
        assert sha(td/'receipt.json')==manifest['input_receipts'][str(task)]
        receipt=json.loads((td/'receipt.json').read_text())
        assert receipt['manifest_sha256']==manifest['source_manifest_sha256']
        a=json.loads((OUT/f'a_task{task}.json').read_text());frames+=len(a['frames'])
        for name,h in receipt['file_sha256'].items():
            if name in ('model_static.npz','frames.json') or name.startswith('frames/'):
                assert sha(td/name)==h,name
        b=json.loads((OUT/f'b_task{task}.json').read_text())
        with np.load(td/'model_static.npz') as st:
            names=st['geom_names'].tolist();kind=int(st['geom_object_type'])
        ids=[i for i,n in enumerate(names) if not (n=='floor' or n.startswith(('wall_','table_')))]
        for row in b['variants']:
            if row['status']=='BLOCKED':continue
            with np.load(OUT/f"task{task}_{row['variant']}.npz") as raw:
                assert raw['clean'].dtype==np.uint8 and raw['clean'].shape==(2,256,256,3)
                assert np.array_equal(raw['clean'],raw['after'])
                for v in range(2):
                    changed=np.any(raw['clean'][v]!=raw['shift'][v],axis=-1)
                    seg=raw['seg'][v];fg=(seg[...,0]==kind)&np.isin(seg[...,1],ids)
                    assert int(changed.sum())==row['views'][v]['all']['changed']
                    assert int(changed[fg].sum())==row['views'][v]['foreground']['changed']
                    checks.append(dict(task=task,variant=row['variant'],view=v,restored=True,
                        changed=int(changed.sum()),foreground_changed=int(changed[fg].sum())))
        receipts.append(dict(task=task,source_hashes_unchanged=True,frames=len(a['frames'])))
    summary=json.loads((OUT/'summary.json').read_text())
    assert len(checks)==summary['passed_restore_checks']
    assert frames==summary['source_frames']==214
    audit=dict(status='PASS',scope='artifact hashes; source input hashes; raw restoration and changed-pixel counts; not independent re-render',
        manifest_sha256=sha(OUT/'manifest.json'),summary_sha256=sha(OUT/'summary.json'),verifier_sha256=sha(__file__),
        restore_checks=len(checks),source_frames=frames,tasks=receipts,checks=checks)
    (OUT/'independent_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps({k:v for k,v in audit.items() if k not in ('tasks','checks')}))

if __name__=='__main__':main()
