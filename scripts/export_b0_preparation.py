"""Small verified preparation evidence only; no RGB/seg tensors, trajectories or weights."""
import hashlib
import json
import shutil
from pathlib import Path

ROOT=Path('/hy-tmp/patch-diag');SOURCE=ROOT/'runs/dacsc_bridge_source_v2';PROBE=ROOT/'runs/dacsc_b0_preflight_v1'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    def read(p):return json.loads(p.read_text())
    assert read(SOURCE/'data_audit.json')['status']=='DATA_READY'
    summary=read(PROBE/'summary.json');assert summary['status']=='NO_UPDATE_PREFLIGHT_PASS_NOT_TRAINED' and summary['optimizer_steps']==0
    assert sha(PROBE/'initial_bridge.pt')==summary['initial_checkpoint_sha256']
    dest=PROBE/'delivery';dest.mkdir(exist_ok=True)
    def put(path,name):
        target=dest/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
        assert sha(path)==sha(target)
    def dump(name,obj):
        path=dest/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,indent=2)+'\n')
    for name in ('manifest.json','submitted_code_receipt.json','summary.json','prepare.log','run.log',
                 'cache_binding_tests.log','augmentation_preview.json','augmentation_example.png'):
        put(PROBE/name,'preflight/'+name)
    for name in ('manifest.json','submitted_code_receipt.json','data_audit.json','capture_status.json','frame_index.json',
                 'legacy_difference_description.json','tests.log'):
        put(SOURCE/name,'source_v2/'+name)
    pilot=read(SOURCE/'pilot.json')
    dump('source_v2/pilot_summary.json',{k:v for k,v in pilot.items() if k!='runs'}|{'raw_audit_sha256':sha(SOURCE/'pilot.json')})
    repeated=read(SOURCE/'native_repeatability_audit.json')
    dump('source_v2/native_repeatability_summary.json',{k:v for k,v in repeated.items() if k!='runs'}|{'raw_audit_sha256':sha(SOURCE/'native_repeatability_audit.json')})
    native=read(SOURCE/'native_sequence_audit.json')
    rows=[]
    for r in native['rows']:
        rows.append({k:v for k,v in r.items() if k!='mismatches'}|{'mismatch_count':len(r['mismatches']),
            'first_mismatch':r['mismatches'][0] if r['mismatches'] else None})
    dump('source_v2/native_sequence_summary.json',{k:v for k,v in native.items() if k!='rows'}|{'rows':rows,'raw_audit_sha256':sha(SOURCE/'native_sequence_audit.json')})
    for task in range(10):put(SOURCE/'tasks'/f'task{task}'/'receipt.json',f'source_v2/task_receipts/task{task}.json')
    archive=ROOT/'runs/_attempt_archives'
    for name in ('dacsc_source_v2_shared_context_receipt.json','b0_preflight_device_receipt.json'):
        put(archive/name,'attempts/'+name)
    for tag,folder in (('shared_context',ROOT/'runs/dacsc_bridge_source_v2_shared_context_attempt'),
                       ('preflight_device',ROOT/'runs/dacsc_b0_preflight_v1_device_attempt')):
        for log in (('worker3.log',) if tag=='shared_context' else ('run.log',)):
            put(folder/log,f'attempts/{tag}_{log}')
    files={str(p.relative_to(dest)):dict(sha256=sha(p),bytes=p.stat().st_size)
        for p in sorted(dest.rglob('*')) if p.is_file() and p.name!='delivery_receipt.json'}
    dump('delivery_receipt.json',dict(files=files,export_script_sha256=sha(__file__),
        scope='Source-data/preflight metadata and selected diagnostic figure only;no raw images,segmentation/state tensors,full traces or model weights. No B0 training has started.'))
    print('B0_PREPARATION_EXPORT',len(files),flush=True)


if __name__=='__main__':main()
