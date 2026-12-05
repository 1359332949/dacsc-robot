"""Preregistered uint8 readback bounds; never modifies any image."""
import numpy as np


def rgb_stats(a,b,details=False):
    if a.shape!=b.shape or a.ndim!=3 or a.shape[-1]!=3 or a.dtype!=np.uint8 or b.dtype!=np.uint8:
        raise ValueError('matching uint8 HWC RGB required')
    diff=np.abs(a.astype(np.int16)-b.astype(np.int16));mask=np.any(diff!=0,axis=-1)
    n=int(mask.sum());maximum=int(diff.max(initial=0))
    result=dict(max_abs_diff=maximum,changed_pixels=n,accepted=maximum<=1 and n<=16,exact=n==0)
    if details and result['accepted'] and n:
        result['pixels']=[dict(y=int(y),x=int(x),rgb_before=a[y,x].tolist(),rgb_after=b[y,x].tolist()) for y,x in np.argwhere(mask)]
    return result


def visible_effect(changed,clean):return not rgb_stats(changed,clean)['accepted']


def check_clean(a,b,meta,events):
    rows=[]
    for view,(x,y) in enumerate(zip(a,b)):
        row=rgb_stats(x,y,details=True);rows.append(row)
        if not row['accepted']:raise RuntimeError(f'readback exceeds frozen bound: {meta}, view={view}, stats={row}')
        if not row['exact']:events.append(dict(**meta,view=view,coordinate_order='native_render_array',**row))
    return rows
