"""CPU-only source-cache salience diagnostic; no policy forward or retraining.

Selection is fixed before inspection: global-maximum frame (both cameras),
then task0 first,task3 middle,task9 last (both cameras). Shared absolute log
color scale; nearest-neighbor patch overlays; no per-panel normalization.
"""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle
from huggingface_hub import hf_hub_download
ROOT=Path('/hy-tmp/patch-diag');MAP=ROOT/'runs/soh_salience_v1/salience_214.pt';CACHE=ROOT/'runs/soh_statefix_v1/source_cache'
EXPECTED_MAP='18c40b0a8dedeead3fad83dc5a43bf2115f9674e620ac7cabaf240d88b8c1ad3'
KEYS=('observation.images.image','observation.images.image2')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def framehash(b):
 h=hashlib.sha256()
 for k in sorted(b):
  h.update(k.encode());v=b[k]
  if torch.is_tensor(v):h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
  else:h.update(str(v).encode())
 return h.hexdigest()
def main(out):
 torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=True);assert sha(MAP)==EXPECTED_MAP
 payload=torch.load(MAP,map_location='cpu',weights_only=False);w=payload['weights'];keys=payload['keys'];assert w.shape==(214,2,1024) and torch.isfinite(w).all()
 assert torch.allclose(w.mean(-1),torch.ones(214,2),atol=1e-6)
 configpath=hf_hub_download('HuggingFaceVLA/smolvla_libero','config.json',revision='6721902bc4d61e50a3bfdb11dfb4cb626f05d102',local_files_only=True)
 config=json.loads(Path(configpath).read_text());assert config['resize_imgs_with_padding']==[512,512] and config['normalization_mapping']['VISUAL']=='IDENTITY'
 global_index=int(w.argmax());peak_frame,peak_view,peak_patch=global_index//2048,(global_index%2048)//1024,global_index%1024
 selected=[peak_frame]
 for task,position in ((0,'first'),(3,'middle'),(9,'last')):
  inds=[i for i,k in enumerate(keys) if k[0]==task];selected.append(inds[0] if position=='first' else inds[-1] if position=='last' else inds[len(inds)//2])
 assert len(set(selected))==4
 frames=[];images=[];maps=[]
 for fi in selected:
  task,local,h=keys[fi];path=CACHE/f'task{task}.pt';receipt=json.loads((CACHE/f'task{task}.json').read_text());assert sha(path)==receipt['cache_sha256']
  z=torch.load(path,map_location='cpu',weights_only=False);b=z['batches'][local];assert h==framehash(b)==receipt['frame_sha256'][local]
  row=dict(global_frame=fi,task=task,local_source_frame=local,selection='global-max frame' if fi==peak_frame else 'fixed source control',frame_sha256=h,cache_sha256=receipt['cache_sha256'],language=b['task'],views=[])
  imgs=[];wm=[]
  for view,k in enumerate(KEYS):
   im=b[k][0].permute(1,2,0).numpy();assert im.shape==(256,256,3) and im.min()>=0 and im.max()<=1
   weights=w[fi,view].numpy().reshape(32,32);p=int(weights.argmax());yy,xx=divmod(p,32);ordered=np.sort(weights.ravel())[::-1]
   row['views'].append(dict(view=view,camera=('agent','wrist')[view],max=float(weights.max()),mean=float(weights.mean()),patch_index=p,patch_xy_zero_based=[xx,yy],raw_pixel_center=[(xx+.5)*8,(yy+.5)*8],top103_mass=float(ordered[:103].sum()/1024),top205_mass=float(ordered[:205].sum()/1024)))
   imgs.append(np.round(im*255).astype(np.uint8));wm.append(weights)
  frames.append(row);images.append(imgs);maps.append(wm)
 images=np.asarray(images);maps=np.asarray(maps);np.savez_compressed(out/'selected_source_data.npz',images=images,weights=maps,global_frames=np.asarray(selected))
 meta=dict(map_sha256=sha(MAP),config_sha256=sha(configpath),selection_policy='global maximum frame plus task0first/task3middle/task9last;each shown in both cameras;no outcome-based selection',global_peak=dict(global_frame=peak_frame,task=keys[peak_frame][0],local_source_frame=keys[peak_frame][1],view=peak_view,patch=peak_patch,patch_xy_zero_based=[peak_patch%32,peak_patch//32],value=float(w.max())),geometry='32x32 row-major token grid over source256x256 RGB. Native input resizes square256 to square512 without crop or aspect-ratio padding; intensity affine transform does not change coordinates. Each raw patch spans8x8pixels.',color_scale=dict(kind='shared absolute logarithmic',vmin=float(w.min()),vmax=float(w.max()),overlay_alpha=.60,interpolation='nearest',per_panel_normalization=False),frames=frames,interpretation='A Layer12 output-token index is mapped to its input patch anchor;global attention means this is not a localized input-pixel gradient or foreground mask. Image inspection alone cannot establish register-token behavior or causal performance loss.',all_source_maps=dict(min=float(w.min()),median=float(w.median()),max=float(w.max()),top103_mass_mean=float((w.sort(-1,descending=True).values[...,:103].sum(-1)/1024).mean())))
 per_view=[]
 for view in range(2):
  arg=w[:,view].argmax(-1);counts=torch.bincount(arg,minlength=1024);freq=counts.argsort(descending=True)[:5]
  grid=w[:,view].reshape(214,32,32);yy,xx=torch.meshgrid(torch.arange(32),torch.arange(32),indexing='ij');border=(yy==0)|(yy==31)|(xx==0)|(xx==31)
  per_view.append(dict(view=view,most_frequent_argmax=[dict(patch=int(i),frames=int(counts[i])) for i in freq],outer_one_cell_border_patch_fraction=float(border.float().mean()),outer_one_cell_border_weight_fraction_mean=float((grid[:,border].sum(-1)/1024).mean())))
 meta['all_source_positional_diagnostics']=per_view
 meta['code_sha256']=sha(__file__)
 (out/'diagnostic.json').write_text(json.dumps(meta,indent=2)+'\n')
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':10,'pdf.fonttype':42})
 norm=LogNorm(vmin=float(w.min()),vmax=float(w.max()));cmap='magma'
 fig,axes=plt.subplots(4,4,figsize=(12,10.9),layout='constrained');titles=('Agent RGB','Agent + L12 sensitivity','Wrist RGB','Wrist + L12 sensitivity')
 for r,rec in enumerate(frames):
  for v in range(2):
   clean,over=axes[r,2*v],axes[r,2*v+1]
   for ax in (clean,over):ax.imshow(images[r,v]);ax.set_xticks([]);ax.set_yticks([])
   heat=over.imshow(maps[r,v],extent=(-.5,255.5,255.5,-.5),norm=norm,cmap=cmap,alpha=.60,interpolation='nearest')
   view=rec['views'][v];xx,yy=view['patch_xy_zero_based'];over.add_patch(Rectangle((xx*8-.5,yy*8-.5),8,8,fill=False,edgecolor='#39ffda',linewidth=1.25))
   over.set_title(f"max {view['max']:.2f} | top10% {100*view['top103_mass']:.1f}%",fontsize=9,pad=4)
  axes[r,0].set_ylabel(f"Task {rec['task']} | frame {rec['local_source_frame']}\n"+('GLOBAL-MAX FRAME' if r==0 else 'Fixed source control'),fontsize=9,labelpad=9)
  if r==0:
   for ax,title in zip(axes[r],titles):ax.text(.5,1.15,title,transform=ax.transAxes,ha='center',fontsize=11,fontweight='bold')
 fig.suptitle('Where does the frozen policy have high Layer-12 action sensitivity?',fontsize=15,fontweight='bold')
 cbar=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),ax=axes.ravel().tolist(),orientation='horizontal',shrink=.65,pad=.025,fraction=.025);cbar.set_ticks([.06,.25,1,4,20]);cbar.set_ticklabels(['.06','.25','1','4','20']);cbar.set_label('Relative weight (mean 1 per view) | shared LOG scale | outlined cell = per-view maximum',fontsize=9)
 fig.savefig(out/'salience_four_frames.png',dpi=150,facecolor='white');fig.savefig(out/'salience_four_frames.pdf',dpi=160,facecolor='white');plt.close(fig)
 # Enlarged peak-frame diagnosis preserves raw,uninterpolated32x32map,and overlay.
 fig,axes=plt.subplots(2,3,figsize=(10.8,7.3),layout='constrained')
 for v in range(2):
  axes[v,0].imshow(images[0,v]);axes[v,1].imshow(maps[0,v],norm=norm,cmap=cmap,interpolation='nearest');axes[v,2].imshow(images[0,v]);heat=axes[v,2].imshow(maps[0,v],extent=(-.5,255.5,255.5,-.5),norm=norm,cmap=cmap,alpha=.6,interpolation='nearest')
  xx,yy=frames[0]['views'][v]['patch_xy_zero_based'];axes[v,1].add_patch(Rectangle((xx-.5,yy-.5),1,1,fill=False,edgecolor='#39ffda',linewidth=1.5));axes[v,2].add_patch(Rectangle((xx*8-.5,yy*8-.5),8,8,fill=False,edgecolor='#39ffda',linewidth=1.5))
  axes[v,0].set_ylabel(('Agent','Wrist')[v],fontsize=11)
  for ax in axes[v]:ax.set_xticks([]);ax.set_yticks([])
  for ax,title in zip(axes[v],('Source RGB','Exact 32 x 32 token weights','Overlay; maximum outlined')):ax.set_title(title)
 fig.suptitle(f"Global maximum: task {keys[peak_frame][0]}, source frame {keys[peak_frame][1]}, wrist token {peak_patch}, weight {float(w.max()):.2f}",fontsize=12)
 cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),ax=axes.ravel().tolist(),orientation='horizontal',shrink=.65,pad=.03,fraction=.035,label='Shared absolute log scale; mean 1 per camera');cb.set_ticks([.06,.25,1,4,20]);cb.set_ticklabels(['.06','.25','1','4','20'])
 fig.savefig(out/'salience_global_peak.png',dpi=150,facecolor='white');fig.savefig(out/'salience_global_peak.pdf',dpi=160,facecolor='white');plt.close(fig)
 write={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in out.iterdir() if p.is_file() and p.name!='artifact_receipt.json'}
 (out/'artifact_receipt.json').write_text(json.dumps(write,indent=2)+'\n');print(json.dumps(meta['global_peak']));print('VISUALIZATION_COMPLETE')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'runs/soh_salience_visual_v1');main(p.parse_args().out)
