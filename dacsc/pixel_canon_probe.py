"""Source-LOTO RGB diagnostics with privileged semantic masks, not a TTA policy."""
import numpy as np
import cv2

ARMS=('pixel_bg_flat_loto','pixel_bg_shadow_loto','pixel_bg_template_loto','pixel_bg_black')
CANDIDATES=ARMS[:3]
KEYS=('agentview_image','robot0_eye_in_hand_image')


def raw_foreground(raw,view):
    mask=raw[f'fg_view{view}']
    if mask.dtype!=np.bool_ or mask.ndim!=2:raise ValueError('native-orientation Boolean mask required')
    # Oracle masks are in the actor's 180-degree-rotated coordinates.
    return np.ascontiguousarray(mask[::-1,::-1])


def calibrate(raws,held):
    tasks=[t for t in sorted(raws) if t!=held]
    if held not in raws or len(tasks)<1:raise ValueError('held task missing or no training tasks')
    fitted=[]
    for view,key in enumerate(KEYS):
        images=[raws[t][key] for t in tasks]
        masks=[raw_foreground(raws[t],view) for t in tasks]
        if any(x.dtype!=np.uint8 or x.shape!=images[0].shape for x in images):raise ValueError('uint8 RGB shape mismatch')
        pixels=np.concatenate([x[~m] for x,m in zip(images,masks)],axis=0)
        if not len(pixels):raise ValueError('no source background pixels; abort rather than use held Clean')
        color=np.median(pixels.astype(np.float64),axis=0)
        stack=np.stack(images).astype(np.float64);invalid=np.broadcast_to(np.stack(masks)[...,None],stack.shape)
        template=np.ma.median(np.ma.array(stack,mask=invalid),axis=0).filled(np.nan)
        unsupported=np.all(np.stack(masks),axis=0)
        # Explicit predefined fallback only where every training task is foreground.
        template[unsupported]=color
        if not np.isfinite(template).all():raise ValueError('nonfinite LOTO template')
        fitted.append(dict(color=color,template=template,unsupported=unsupported,
                           training_tasks=tasks,background_pixels=len(pixels)))
    return fitted


def transform(image,foreground,fit,arm,oracle=None):
    if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[-1]!=3:raise ValueError('uint8 RGB required')
    if foreground.dtype!=np.bool_ or foreground.shape!=image.shape[:2]:raise ValueError('mask contract')
    bg=~foreground
    if not bg.any():raise ValueError('no target background pixels')
    if arm=='pixel_bg_flat_loto':replacement=np.broadcast_to(fit['color'],image.shape)
    elif arm=='pixel_bg_shadow_loto':
        low=cv2.bilateralFilter(image,d=17,sigmaColor=32.,sigmaSpace=8.).astype(np.float64)
        replacement=fit['color']+.3*(low-low[bg].mean(0,dtype=np.float64))
    elif arm=='pixel_bg_template_loto':replacement=fit['template']
    elif arm=='pixel_bg_black':replacement=np.zeros(image.shape,dtype=np.float64)
    elif arm=='pixel_bg_oracle_same_state':
        if oracle is None or oracle.shape!=image.shape or oracle.dtype!=np.uint8:raise ValueError('explicit privileged donor required')
        replacement=oracle
    else:raise ValueError(arm)
    out=image.copy();out[bg]=np.rint(np.clip(replacement[bg],0,255)).astype(np.uint8)
    if not np.array_equal(out[foreground],image[foreground]):raise AssertionError('foreground pixel changed')
    return out


def distances(actions,reference):
    a=np.asarray(actions,dtype=np.float64);b=np.asarray(reference,dtype=np.float64)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=7:raise ValueError('full Hx7 action contract')
    return {name:float(np.linalg.norm(a[0,sl]-b[0,sl])) for name,sl in
            (('xyz',slice(0,3)),('rotation',slice(3,6)),('action7',slice(0,7)))}
