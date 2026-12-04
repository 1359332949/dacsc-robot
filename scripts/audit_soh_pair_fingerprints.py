"""Recompute each preflight fingerprint from its own source input; equal values allowed."""
from soh_pair_ablation_v1 import (OUT,lock,read,write,sha,load_actor,BASE_HASH,model_hash,buffers_hash,load_frames,
 reference_for,CALIB,tape,apply_perturb,legacy,fingerprints,tensor_hash,framehash)


def main():
 lock();pre=read(OUT/'preflight.json');assert pre['status']=='PASS'
 actor=load_actor();p=actor._model;assert model_hash(p)==BASE_HASH;bh=buffers_hash(p)
 frames=load_frames();refs={t:reference_for(CALIB,t) for t in range(10)};records=tape(0);checks=[];equal=0
 vision=p.model.vlm_with_expert.vlm.model.vision_model
 for step in range(5):
  r=records[step];proof=pre['rows'][step]['proof'];fp_values=[]
  for label,idx in [('frame_i',r['i']),('frame_j',r['j'])]:
   batch=frames[r['task']][idx];assert framehash(batch)==proof[label]['source_sha256']
   b=dict(batch)
   for v,key in enumerate(('observation.images.image','observation.images.image2')):
    b[key]=apply_perturb(batch[key],r['specs'][v]);assert tensor_hash(b[key])==proof[label]['perturbed_sha256'][v]
   images,_=p.prepare_images(p._prepare_batch(dict(b)));_,raw=legacy._capture_vision(vision,images)
   fps=fingerprints(raw,refs[r['task']]);hashes=[tensor_hash(x) for x in fps]
   assert hashes==proof[label]['fingerprint_sha256'];fp_values.append(hashes)
   checks.append(dict(step=step,owner=label,source_sha256=framehash(batch),fingerprint_sha256=hashes,own_input_recompute_exact=True))
  equal+=int(fp_values[0]==fp_values[1])
 assert model_hash(p)==BASE_HASH and buffers_hash(p)==bh
 write(OUT/'fingerprint_independence_audit.json',dict(status='PASS',manifest_sha256=sha(OUT/'manifest.json'),preflight_sha256=sha(OUT/'preflight.json'),
  rows=checks,equal_value_pairs=equal,equality_not_a_failure=True,code_sha256=sha(__file__),scope='actual independent raw-forward recomputation;no training'))
 print('PAIR_FINGERPRINT_INDEPENDENCE_PASS',equal,flush=True)

if __name__=='__main__':main()
