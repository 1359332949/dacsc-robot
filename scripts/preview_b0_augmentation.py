"""Fixed source example only; never uses a trained bridge or outcome selection."""
import copy
import numpy as np
import torch
import cv2
from capture_bridge_source_v2 import ROOT,OUT as DATA,read,write,sha
from dacsc.procedural_background import sample_spec,apply_background

OUT=ROOT/'runs/dacsc_b0_preflight_v1'


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    td=DATA/'tasks/task0';batch=torch.load(td/'batches.pt',map_location='cpu',weights_only=False)['batches'][0]
    frame=read(td/'frames.json')['rows'][0];rows=[]
    fig,axes=plt.subplots(2,4,figsize=(12,6))
    with np.load(td/frame['sidecar_path'],allow_pickle=False) as z:
        for v,key in enumerate(('observation.images.image','observation.images.image2')):
            image=(batch[key][0].permute(1,2,0).numpy()*255).round().clip(0,255).astype(np.uint8);fg=z[f'fg_actor_view{v}']
            hard=sample_spec(20261205+v,'wood','hard');shade=copy.deepcopy(hard);shade.recipe='shade_mix';shade.values['alpha']=.6
            a,ap=apply_background(image,fg,hard);b,bp=apply_background(image,fg,shade)
            overlay=image.copy();contours,_=cv2.findContours(fg.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay,contours,-1,(0,255,0),1)
            for ax,title,x in zip(axes[v],('source','FG contour','hard','shade mix (same texture)'),(image,overlay,a,b)):
                ax.imshow(x);ax.set_title(f'view{v}: {title}',fontsize=9);ax.axis('off')
            rows.append(dict(view=v,hard_proof=ap,shade_proof=bp,hard_spec_sha256=hard.digest(),shade_spec_sha256=shade.digest()))
    fig.suptitle('Fixed source task0/frame0; foreground exact. RGB-luma guidance is NOT physical shadow invariance.',fontsize=10)
    fig.tight_layout();fig.savefig(OUT/'augmentation_example.png',dpi=120);plt.close(fig)
    write(OUT/'augmentation_preview.json',dict(source_task=0,source_frame=0,sidecar_sha256=sha(td/frame['sidecar_path']),
        rows=rows,figure_sha256=sha(OUT/'augmentation_example.png'),script_sha256=sha(__file__),
        scope='one predetermined matched-texture illustration;not trained performance or a physical lighting proof'))


if __name__=='__main__':main()
