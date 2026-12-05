"""Independent raw input/count/visibility audit; source/validation strictly separate."""
import json
from pathlib import Path
import numpy as np
from preflight_dacsc_v3_c0 import ROOT,sha,write
from dacsc.egl_readback_guard import rgb_stats

OUT=ROOT/'runs/dacsc_route1_3d_v2'


def apply_pixels(image,stats):
    result=image.copy()
    if stats['changed_pixels']:
        assert stats['accepted'] and len(stats['pixels'])==stats['changed_pixels']
        for p in stats['pixels']:
            y,x=p['y'],p['x'];assert result[y,x].tolist()==p['rgb_before'];result[y,x]=p['rgb_after']
    actual=rgb_stats(image,result)
    for k in ('max_abs_diff','changed_pixels','accepted','exact'):assert actual[k]==stats[k]
    return result


def main():
    seal=json.loads((OUT/'inheritance_seal.json').read_text())
    for p,h in seal['code_sha256'].items():assert sha(ROOT/p)==h,p
    assert sha(OUT/'validation_seal.json')==seal['validation_sha256']
    total=0;comparison_count=0;events=0;roles={};counts_visible={};weak_material=0
    complete=json.loads((OUT/'egl_1lsb_jitter_events.json').read_text())
    extras={tuple(e[k] for k in ('task','frame','pose','family','scope','role','view')):e for e in complete['events'] if e['comparison']=='changed_vs_cb_within_noise_bound'}
    for role,folder,summaryname,wanted in [('train','rgb','render_summary.json',2280),('validation','validation','validation_render_summary.json',337)]:
        summary=json.loads((OUT/summaryname).read_text());assert summary['status']=='PASS_BOUNDED_RENDER_ONLY'
        count=0;visible=np.zeros(2,np.int64)
        for task in range(10):
            td=OUT/folder/f'task{task}';rp=td/'receipt.json';assert sha(rp)==summary['receipts_sha256'][str(task)]
            receipt=json.loads(rp.read_text());assert receipt['script_sha256']==sha(ROOT/'scripts/route1_3d_v2_render.py')
            for name,h in receipt['files'].items():assert sha(td/name)==h,name
            rows=json.loads((td/'inputs.json').read_text())['rows'];count+=len(rows)
            anchors={}
            for r in rows:
                assert r['role']==role and r['task']==task and sha(td/r['path'])==r['sha256']
                with np.load(td/r['path']) as raw:images=raw['rgb'].copy()
                assert images.shape==(2,256,256,3) and images.dtype==np.uint8
                if r['family']=='clean':anchors[r['pose']]=images;continue
                assert r['strict_state_rng_segmentation_material_cpu_texture']
                for v in range(2):
                    cb=apply_pixels(anchors[r['pose']][v],r['clean_comparison'][v]);after=apply_pixels(cb,r['restore_comparison'][v])
                    for s in (r['clean_comparison'][v],r['restore_comparison'][v]):
                        assert s['accepted'] and s['max_abs_diff']<=1 and s['changed_pixels']<=16
                        comparison_count+=1;events+=int(not s['exact'])
                    effect=rgb_stats(images[v],cb)
                    assert effect==r['material_effect'][v]
                    assert r['visible_effect'][v]==(not effect['accepted'])
                    if effect['accepted'] and effect['changed_pixels']:
                        weak_material+=1;k=tuple(r[q] for q in ('task','frame','pose','family','scope','role'))+(v,)
                        assert extras[k]['pixels']==rgb_stats(cb,images[v],details=True)['pixels']
                    assert r['target_surface_pixels'][v]>=0;visible[v]+=r['visible_effect'][v]
            er=json.loads((td/'egl_1lsb_jitter_events.json').read_text())['events']
            assert len(er)==receipt['jitter_events']
            for e in er:assert 0<e['changed_pixels']<=16 and e['max_abs_diff']==1 and len(e['pixels'])==e['changed_pixels']
            if role=='validation':
                pp=td/'geometry_state_proof.json';assert sha(pp)==summary['geometry_proof_sha256'][str(task)]
                proof=json.loads(pp.read_text());assert proof['status']=='PASS_SEALED_ENDPOINTS' and proof['observer_sha256']==summary['observer_sha256']
        assert count==wanted;total+=count;roles[role]=count;counts_visible[role]=visible.tolist()
    pooled=complete['events'];clean_events=[e for e in pooled if e['comparison'] in ('clean_vs_cb','cb_vs_after')]
    assert len(clean_events)==events and len(extras)==weak_material and len(pooled)==events+weak_material
    write(OUT/'acquisition_audit.json',dict(status='PASS_BOUNDED_RGB_AND_RAW_INPUT_AUDIT',inputs=total,roles=roles,
        same_state_view_comparisons=comparison_count,clean_repeat_restore_jitter_events=events,bounded_material_events=weak_material,jitter_events=len(pooled),visible_effect_counts=counts_visible,
        no_pixel_substitution=True,rgb_not_claimed_bit_exact=True,
        scope='raw RGB files, receipts, reconstructed recorded same-state comparisons, visibility/counts; runtime non-RGB guards and geometry SHA proofs',
        validation_sha256=sha(OUT/'validation_seal.json'),inheritance_sha256=sha(OUT/'inheritance_seal.json'),audit_script_sha256=sha(__file__)))
    print((OUT/'acquisition_audit.json').read_text(),flush=True)

if __name__=='__main__':main()
