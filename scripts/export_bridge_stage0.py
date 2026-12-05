"""Compact evidence export only; never includes raw images/features/actions or weights."""
import gzip
import hashlib
import json
import shutil
from pathlib import Path

ROOT=Path('/hy-tmp/patch-diag')
OUT=ROOT/'runs/dacsc_bridge_stage0_v1'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    def read(name):return json.loads((OUT/name).read_text())
    assert read('campaign_status.json')['status']=='COMPLETE'
    summary=read('summary.json');assert summary['audit_status']=='PASS'
    assert digest(OUT/'independent_audit.json')==summary['audit_sha256']
    assert read('input_provenance_audit.json')['status']=='PASS'
    manifest=digest(OUT/'manifest.json')
    assert read('input_provenance_audit.json')['manifest_sha256']==manifest
    destination=OUT/'delivery';destination.mkdir(exist_ok=True)
    names=('manifest.json','submitted_code_receipt.json','campaign_status.json','preflight.json',
        'capture_receipt.json','run_receipt.json','independent_audit.json','input_provenance_audit.json',
        'summary.json','geometry_responses.json','REPORT.md','token_energy_maps.png','action_screen.png',
        'compact_action_receipts.json.gz','tests.log','capture.log','fit.log','evaluate.log','report.log',
        'input_provenance_audit.log','attempts/launch_import_error.log')
    for name in names:
        source=OUT/name;target=destination/name;target.parent.mkdir(parents=True,exist_ok=True)
        assert source.is_file() and source.stat().st_size>0,name
        shutil.copyfile(source,target)
        assert digest(source)==digest(target)
    with (destination/'subspaces.json.gz').open('wb') as stream:
        with gzip.GzipFile(fileobj=stream,mode='wb',mtime=0) as zipped:
            zipped.write((OUT/'subspaces.json').read_bytes())
    assert gzip.decompress((destination/'subspaces.json.gz').read_bytes())==(OUT/'subspaces.json').read_bytes()
    files={str(p.relative_to(destination)):dict(sha256=digest(p),bytes=p.stat().st_size)
        for p in sorted(destination.rglob('*')) if p.is_file() and p.name!='delivery_receipt.json'}
    receipt=dict(manifest_sha256=manifest,export_script_sha256=digest(__file__),files=files,
        scope='source-only statistics/figures/audits;no raw tensors,images,weights or closed-loop claims')
    (destination/'delivery_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('BRIDGE_COMPACT_EXPORT_COMPLETE',len(files),flush=True)


if __name__=='__main__':main()
