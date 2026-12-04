"""Posthoc descriptive residual geometry; no new masks/arms or VLA forward."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from probe_pixel_canon_stage1 import OUT,KEYS,raw_data,lock,write,sha


def main():
 lock();rows=[];raws=raw_data()
 for t,r in raws.items():
  for v,key in enumerate(KEYS):
   fg=np.rot90(r[f'fg_view{v}'],2);distance=distance_transform_edt(fg)
   for style in ('table','scene'):
    delta=np.max(np.abs(r[style+'_'+key].astype(np.int16)-r[key].astype(np.int16)),axis=-1)
    changed=(delta>0)&fg;n=int(changed.sum());assert n>0
    rows.append(dict(task=t,view=v,style=style,foreground_pixels=int(fg.sum()),changed_foreground_pixels=n,
     fraction_within2px_of_fg_boundary=float(np.count_nonzero(changed&(distance<=2))/n),
     fraction_within4px_of_fg_boundary=float(np.count_nonzero(changed&(distance<=4))/n),
     max_distance_to_fg_boundary=float(distance[changed].max()),
     median_max_channel_change=float(np.median(delta[changed])),max_channel_change=int(delta[changed].max())))
 n=sum(r['changed_foreground_pixels'] for r in rows)
 summary={k:sum(r[k]*r['changed_foreground_pixels'] for r in rows)/n for k in ('fraction_within2px_of_fg_boundary','fraction_within4px_of_fg_boundary')}
 write(OUT/'foreground_residual_diagnosis.json',dict(manifest_sha256=sha(OUT/'manifest.json'),rows=rows,weighted_summary=summary,
  changed_foreground_pixels=n,code_sha256=sha(__file__),scope='posthoc localization only;consistent with boundary mixing if concentrated,but not a causal renderer diagnosis or method selection'))
 print(summary,flush=True)

if __name__=='__main__':main()
