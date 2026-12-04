"""Source init0 only: exact single-key interventions and language sensitivity."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from phase3_smolvla_common import load_actor,rng_hash
from dacsc.smolvla_causal_probe import VisualCache,AttentionProbe

ROOT=Path('/hy-tmp/patch-diag');OUT=ROOT/'runs/smolvla_causal_source_v1'
SOURCE=ROOT/'runs/soh_statefix_v1/source_cache';RECEIPT=SOURCE.parent/'source_cache_receipt.json'
RECEIPT_HASH='a30d47dc15ddc4a72a5ad59a8e6d561a7c1713bfb9ae5c34ebc1d82d8fb29222'
BASE_HASH='2910e8f470bee65604f66083efb5425e0551cc4533ce57dbb15116db88bcca4b'
CODE=('scripts/audit_smolvla_causal_source.py','dacsc/smolvla_causal_probe.py','scripts/phase3_smolvla_common.py','tests/test_smolvla_causal_probe.py')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_suffix('.pending');temp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');temp.replace(p)
def tensor_hash(v):return hashlib.sha256(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
def framehash(b):
 h=hashlib.sha256()
 for k in sorted(b):
  h.update(k.encode());v=b[k]
  if torch.is_tensor(v):h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
  else:h.update(str(v).encode())
 return h.hexdigest()
def model_hash(model):
 h=hashlib.sha256()
 for n,p in model.named_parameters():h.update(n.encode());h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
def buffers_hash(model):
 h=hashlib.sha256()
 for n,p in model.named_buffers():h.update(n.encode());h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
def batch_to_cuda(b):return {k:v.cuda() if torch.is_tensor(v) else v for k,v in b.items()}
def prediction(actor,batch,noise):
 actor.reset(0)
 with torch.inference_mode():
  result=actor._model.predict_action_chunk(dict(batch),noise=noise.clone())
 return np.clip(result[0,:,:7].float().cpu().numpy(),-1,1)
def measure(a,b):return {name:float(np.linalg.norm(a[0,sl]-b[0,sl])) for name,sl in (('xyz',slice(0,3)),('rotation',slice(3,6)),('action7',slice(0,7)))}

def prepare():
 OUT.mkdir(parents=True,exist_ok=True);r=read(OUT/'submitted_code_receipt.json')
 assert sha(RECEIPT)==RECEIPT_HASH
 assert r['code_sha256']=={p:sha(ROOT/p) for p in CODE}
 tasks=read(RECEIPT)['tasks'];assert len(tasks)==10
 m=dict(schema='source_causal_v1',source_commit=r['git_commit'],code_sha256=r['code_sha256'],source_receipt_sha256=RECEIPT_HASH,
  selected=[dict(task=t['task'],init_index=0,frame=0,cache_sha256=t['cache_sha256'],frame_sha256=t['frame_sha256'][0]) for t in tasks],
  protocol=dict(scope='ten previously captured source-init0 first frames;no Dev50,Blind,P1 or environment action',
   visual_tokens='2views x64;delete each single key in BOTH prefill and every Euler attention;no position compaction',
   controls='native full image pass;cached visual pass;instrumentation-only pass must all be bit exact',
   noise='one private CPU generator seed0;clone same explicit z0 per call;never let Euler mutate source noise',
   signals='true-text language-to-visual prefill and first10 action-query-to-visual Flow;all32layers/all10Euler steps means primary;layer breakdown exploratory',
   dependence='first executed clipped native7D action L2;XYZ and rotation separately;first10chunk retained;not task-correctness truth',
   language_variants={'erased':'replace first black bowl with object','replaced':'replace first black bowl with white plate'},
   statistics='per-view Spearman and Top8/64 overlap;intersection=normalized action*normalized language;no winner selection;task-balanced summaries',
   safety='frozen parameters/buffers/versions;zero optimization;no subsequent experiment auto-launch',
   oracle_next='separate source-init0 same-state known texture pairs;MuJoCo segmentation,not pixel equality;post/L0/L3 partial swaps with full-clean positive and equal-count random controls;not universal impossibility proof'))
 p=OUT/'manifest.json'
 if p.exists():assert read(p)==m
 else:write(p,m)
 print('SEALED_SOURCE_AUDIT',sha(p),flush=True)

def lock():
 m=read(OUT/'manifest.json');assert sha(RECEIPT)==m['source_receipt_sha256']
 for p,h in m['code_sha256'].items():assert sha(ROOT/p)==h,p
 return m

def run():
 m=lock();actor=load_actor();model=actor._model
 assert model_hash(model)==BASE_HASH
 bh=buffers_hash(model);versions=[p._version for p in model.parameters()]
 gen=torch.Generator(device='cpu').manual_seed(0)
 noise=torch.randn((1,50,model.config.max_action_dim),generator=gen,dtype=torch.float32).cuda();nh=tensor_hash(noise)
 run_start=time.monotonic()
 for item in m['selected']:
  task=item['task'];path=OUT/'tasks'/f'task{task}.json'
  if path.exists():assert read(path)['manifest_sha256']==sha(OUT/'manifest.json');continue
  cache=SOURCE/f'task{task}.pt';assert sha(cache)==item['cache_sha256']
  raw=torch.load(cache,map_location='cpu',weights_only=False)['batches'][0];assert framehash(raw)==item['frame_sha256']
  batch=batch_to_cuda(raw);before=rng_hash();start=time.monotonic()
  with VisualCache(model) as capture:
   native=prediction(actor,batch,noise)
  assert capture.calls==capture.encoder_calls==2
  torch.save(capture.outputs,OUT/f'visual_task{task}.pt')
  with VisualCache(model,capture.outputs) as cached:
   direct=prediction(actor,batch,noise)
  assert cached.encoder_calls==0 and cached.calls==2 and np.array_equal(native,direct)
  with VisualCache(model,capture.outputs) as cached,AttentionProbe(model,record=True) as probe:
   recorded=prediction(actor,batch,noise);signals=probe.data()
  assert np.array_equal(native,recorded),'recording changes native output'
  assert cached.encoder_calls==0 and signals['counts']['prefill']==1 and signals['counts']['flow']==10
  pre=dict(status='PASS',manifest_sha256=sha(OUT/'manifest.json'),native_cached_recorded_bit_exact=True,
   encoder_capture=2,encoder_cached=0,noise_sha256=nh,counts=signals['counts'])
  write(OUT/'preflight'/f'task{task}.json',pre)
  progress=OUT/'progress'/f'task{task}.jsonl';progress.parent.mkdir(exist_ok=True)
  assert not progress.exists(),'partial interventions retained;investigate before recovery'
  interventions=[]
  with progress.open('x') as stream:
   for view in range(2):
    for token in range(64):
     with VisualCache(model,capture.outputs) as cached,AttentionProbe(model,deleted=[view*64+token]) as probe:
      a=prediction(actor,batch,noise)
     assert cached.encoder_calls==0 and cached.calls==2
     assert probe.counts['prefill']==1 and probe.counts['flow']==10
     assert tensor_hash(noise)==nh and rng_hash()==before
     r=dict(view=view,token=token,action=a[0].tolist(),first10=a[:10].tolist(),delta=measure(a,native))
     interventions.append(r);stream.write(json.dumps(r)+'\n');stream.flush()
     if token%16==15:print(json.dumps(dict(task=task,view=view,done=token+1,seconds=round(time.monotonic()-start,1))),flush=True)
  variants={}
  assert 'black bowl' in batch['task']
  for name,replacement in [('erased','object'),('replaced','white plate')]:
   altered=dict(batch,task=batch['task'].replace('black bowl',replacement,1))
   with VisualCache(model,capture.outputs) as cached,AttentionProbe(model,record=True) as probe:
    a=prediction(actor,altered,noise);d=probe.data()
   assert cached.encoder_calls==0 and rng_hash()==before
   variants[name]=dict(instruction=altered['task'],action=a[0].tolist(),first10=a[:10].tolist(),delta=measure(a,native),attention=d)
  assert versions==[p._version for p in model.parameters()]
  write(path,dict(task=task,init_index=0,frame=0,source_frame_sha256=item['frame_sha256'],manifest_sha256=sha(OUT/'manifest.json'),
   instruction=batch['task'],noise_sha256=nh,native_action=native[0].tolist(),native_first10=native[:10].tolist(),signals=signals,
   interventions=interventions,language_variants=variants,preflight=pre,Flow_RNG_unchanged=True,parameter_versions_unchanged=True,
   seconds=time.monotonic()-start))
  print('TASK_COMPLETE',task,flush=True)
 assert model_hash(model)==BASE_HASH and buffers_hash(model)==bh
 write(OUT/'run_receipt.json',dict(tasks=10,interventions=1280,manifest_sha256=sha(OUT/'manifest.json'),model_parameter_sha256=BASE_HASH,
  buffers_sha256=bh,unchanged_parameters_buffers=True,unchanged_versions=versions==[p._version for p in model.parameters()],
  no_environment_execution=True,no_training=True,no_dev_or_blind=True,seconds=time.monotonic()-run_start))
 print('SOURCE_CAUSAL_COMPLETE',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','run'));a=p.parse_args();(prepare if a.stage=='prepare' else run)()
