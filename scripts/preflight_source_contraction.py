"""Technical branch checks only, before finite candidate outcome evaluation."""
import torch
import numpy as np
from probe_source_contraction import OUT,lock,Capture,getfits,prediction
from audit_smolvla_causal_source import load_actor,SOURCE,BASE_HASH,model_hash,buffers_hash,read,write,sha,batch_to_cuda
from dacsc.smolvla_causal_probe import ScopedMethods


def main():
 lock();actor=load_actor();p=actor._model;assert model_hash(p)==BASE_HASH
 bh=buffers_hash(p);versions=[x._version for x in p.parameters()]
 cal=read(OUT/'calibration.json');fits,_=getfits(0,cal)
 b=batch_to_cuda(torch.load(SOURCE/'task0.pt',map_location='cpu',weights_only=False)['batches'][0])
 noise=torch.randn((1,50,p.config.max_action_dim),generator=torch.Generator(device='cpu').manual_seed(0)).cuda()
 native=prediction(actor,b,noise);records=[]
 for label,radii in [('forced_reject',[float('inf')]*2),('forced_accept',[0.,0.])]:
  counts=dict(encoder=0,prefill=0,flow=0);scope=ScopedMethods();expert=p.model.vlm_with_expert;original=expert.forward
  def forward(*a,**kw):
   counts['prefill' if kw.get('fill_kv_cache') else 'flow']+=1
   return original(*a,**kw)
  scope.replace(expert,'forward',forward)
  def encoder(*args):counts['encoder']+=1
  scope.handles.append(expert.get_vlm_model().vision_model.encoder.register_forward_hook(encoder))
  try:
   with Capture(p,fits,radii) as h:a=prediction(actor,b,noise)
  finally:scope.__exit__()
  assert counts==dict(encoder=2,prefill=1,flow=10)
  assert np.isfinite(a).all()
  if label=='forced_reject':assert np.array_equal(a,native) and all(r['passthrough'] for r in h.rows)
  else:assert all(not r['passthrough'] for r in h.rows)
  records.append(dict(branch=label,finite=True,native_bit_exact=bool(np.array_equal(a,native)),counts=counts))
 assert model_hash(p)==BASE_HASH and buffers_hash(p)==bh and versions==[x._version for x in p.parameters()]
 write(OUT/'preflight.json',dict(status='PASS',manifest_sha256=sha(OUT/'manifest.json'),branches=records,
  parameters_buffers_versions_unchanged=True,source_only=True,code_sha256=sha(__file__)))
 print('CONTRACTION_PREFLIGHT_PASS',flush=True)

if __name__=='__main__':main()
