"""Append bounded material-difference records, preserving the original clean-comparison log."""
import json
import shutil
from pathlib import Path
import numpy as np
from preflight_dacsc_v3_c0 import ROOT,sha,write
from dacsc.egl_readback_guard import rgb_stats

OUT=ROOT/'runs/dacsc_route1_3d_v2'


def main():
    path=OUT/'egl_1lsb_jitter_events.json';original=json.loads(path.read_text());archive=OUT/'egl_1lsb_jitter_events.clean_comparisons.json'
    assert not archive.exists();shutil.copyfile(path,archive);extra=[]
    for folder in ('rgb','validation'):
        for td in sorted((OUT/folder).glob('task[0-9]')):
            rows=json.loads((td/'inputs.json').read_text())['rows'];anchors={}
            for row in rows:
                with np.load(td/row['path']) as z:images=z['rgb'].copy()
                if row['family']=='clean':anchors[row['pose']]=images;continue
                for v in range(2):
                    m=row['material_effect'][v]
                    if not (m['accepted'] and m['changed_pixels']):continue
                    cb=anchors[row['pose']][v].copy()
                    for p in row['clean_comparison'][v].get('pixels',[]):cb[p['y'],p['x']]=p['rgb_after']
                    stats=rgb_stats(cb,images[v],details=True);assert stats['accepted'] and stats['max_abs_diff']==1
                    extra.append(dict(**{k:row[k] for k in ('task','frame','pose','init','family','scope','role')},view=v,
                        comparison='changed_vs_cb_within_noise_bound',event_class='bounded_material_difference_cause_not_assigned',
                        coordinate_order='native_render_array',**stats))
    write(path,dict(events=original['events']+extra,clean_repeat_restore_events=len(original['events']),bounded_material_events=len(extra),
        clean_log_archive_sha256=sha(archive),definition=dict(max_abs_diff=1,changed_pixels=16),no_pixel_substitution=True,
        note='Material differences within the bound are recorded, not proven to be hardware noise; unchanged visible_effect remains False.'))
    print('COMPLETE_JITTER_LOG',len(original['events']),len(extra),flush=True)

if __name__=='__main__':main()
