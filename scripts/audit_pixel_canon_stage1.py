"""Independent source-statistic and transformed-pixel replay, no model forward."""
import warnings
import numpy as np
from probe_pixel_canon_stage1 import OUT,ORACLE,ARMS,SHIFT_ARMS,POSITIVE,KEYS,read,write,sha,lock,raw_data,array_hash
from dacsc.pixel_canon_probe import transform


def main():
 m=lock();raws=raw_data();checks=[];views=0
 for t in range(10):
  row=read(OUT/'tasks'/f'task{t}.json');old=read(ORACLE/'tasks'/f'task{t}.json')
  tasks=[j for j in range(10) if j!=t]
  assert row['source_fit_tasks']==tasks
  with np.load(OUT/'fits'/f'task{t}.npz') as fitdata:
   for v,key in enumerate(KEYS):
    foreground=np.ascontiguousarray(np.rot90(raws[t][f'fg_view{v}'],2))
    masks=[np.rot90(raws[j][f'fg_view{v}'],2) for j in tasks]
    images=[raws[j][key] for j in tasks]
    color=np.median(np.concatenate([x[~mask] for x,mask in zip(images,masks)]),axis=0)
    stack=np.stack(images).astype(np.float64);invalid=np.stack(masks);stack[invalid]=np.nan
    with warnings.catch_warnings():
     warnings.filterwarnings('ignore',message='All-NaN slice encountered',category=RuntimeWarning)
     template=np.nanmedian(stack,axis=0)
    missing=np.isnan(template).all(-1);assert np.array_equal(missing,np.all(invalid,axis=0))
    template[missing]=color
    assert np.array_equal(fitdata[f'v{v}_color'],color)
    assert np.array_equal(fitdata[f'v{v}_template'],template)
    assert np.array_equal(fitdata[f'v{v}_unsupported'],missing)
    fit=dict(color=color,template=template)
    raw=raws[t];clean=raw[key]
    for arm in ARMS:
     y=transform(clean,foreground,fit,arm);receipt=row['clean_safety'][arm]['pixels'][v]
     assert np.array_equal(y[foreground],clean[foreground]) and array_hash(y)==receipt['output_sha256'];views+=1
    changed_fg={}
    for style in ('table','scene'):
     image=raw[style+'_'+key]
     fraction=float(np.any(image!=clean,axis=-1)[foreground].mean())
     assert fraction==row['styles'][style]['original_foreground_changed_fraction'][v]
     assert fraction==old['results'][style]['pixel_change'][v]['foreground_changed_fraction']
     changed_fg[style]=fraction
     for arm in SHIFT_ARMS:
      y=transform(image,foreground,fit,arm,oracle=clean if arm==POSITIVE else None)
      receipt=row['styles'][style]['arms'][arm]['pixels'][v]
      assert np.array_equal(y[foreground],image[foreground]) and array_hash(y)==receipt['output_sha256'];views+=1
      if arm==POSITIVE:
       assert bool(np.array_equal(y,clean))==(fraction==0.0)
    checks.append(dict(task=t,view=v,source_tasks=tasks,template_and_color_exact=True,
     unsupported_fraction=float(missing.mean()),shift_foreground_difference_fraction=changed_fg))
 for t in range(10):
  row=read(OUT/'tasks'/f'task{t}.json')
  for style in ('table','scene'):
   assert row['styles'][style]['arms'][POSITIVE]['input_equals_clean']==all(x==0. for x in row['styles'][style]['original_foreground_changed_fraction'])
 assert views==280
 result=dict(status='PASS',manifest_sha256=sha(OUT/'manifest.json'),checks=checks,transformed_view_inputs_replayed=views,
  source_reference_reconstruction='independent nanmedian vs production masked-array median',
  orientation='independent rot90(...,2) agrees with raw-image coordinate masks and historical pixel-change fractions',
  foreground_exact=True,input_hashes_exact=True,code_sha256=sha(__file__),no_model_forward=True)
 write(OUT/'pixel_input_audit.json',result);print('PIXEL_INPUT_AUDIT_PASS',views,flush=True)

if __name__=='__main__':main()
