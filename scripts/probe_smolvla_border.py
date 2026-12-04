"""Sealed 50 existing Dev first frames; no environment actions or learning."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
import phase3_smolvla_unified_diag as diag
from phase3_smolvla_common import seed_torch, rng_hash
from audit_soh_lighting_trajectory import model_hash, normalization_hash, renderer
from dacsc.smolvla_border_router import BorderRouter

ROOT=Path('/hy-tmp/patch-diag')
OUT=ROOT/'runs/smolvla_border_probe_v1'
DEV=ROOT/'runs/phase3_smolvla_unified_diag_v1'
ARMS=('Frozen','zero','spatial','uniform','permuted')
CODE=('dacsc/smolvla_border_router.py','scripts/probe_smolvla_border.py','tests/test_smolvla_border_router.py',
 'scripts/phase3_smolvla_unified_diag.py','scripts/phase3_smolvla_common.py','scripts/phase3_smolvla_shift.py',
 'dacsc/plus_glass_exact.py','scripts/audit_soh_lighting_trajectory.py')
read=diag.read;write=diag.write;sha=diag.base.sha

def prepare():
 OUT.mkdir(parents=True,exist_ok=True)
 receipt=read(OUT/'submitted_code_receipt.json')
 assert receipt['code_sha256']=={p:sha(ROOT/p) for p in CODE}
 assert sha(DEV/'manifest.json')=='4004de56f94edae4e2db8468f5fc3d4d80feb5021ce29ce5664925382e896d5f'
 m=dict(schema='smolvla_border_probe_v1',source_commit=receipt['git_commit'],code_sha256=receipt['code_sha256'],
  dev_manifest_sha256=sha(DEV/'manifest.json'),cases=read(DEV/'manifest.json')['cases'],
  native_frozen_records={c['id']:sha(DEV/'cases'/(c['id']+'.json')) for c in read(DEV/'manifest.json')['cases']},
  protocol=dict(arms=ARMS,lambda_log_bias=float(np.log(2)),scope='same50 Dev t0;zero suite.step;zero training;no blind',
   border='full one-patch perimeter;exclude927 only from reference anchors;never remove token927',
   score='unit L12 features;unit mean border prototype;cosine c;median m;clip((c-m)/max(1-m,1e-6),0,1);zero if prototype norm<=1e-8',
   pooling='native connector.pixel_shuffle then channel mean;no assumed flatten order',
   uniform='per-view same mean log bias',permuted='private CPU generator seed20261204;fixed permutation;preserves histogram',
   attention='all actual VLM prefix and all Euler Flow attention visual keys;causal/padding mask unchanged',
   execution='native BF16 H50 E1 Euler10 RTX3090 NVIDIA EGL;both views symmetric;no domain dispatch',
   evaluation='distance to historical clean Frozen at same physical init;XYZ/rotation separately;not success',
   selected_visuals=['t00_table_texture_i1','t04_scene_texture_i1'],
   latency='5 interleaved CUDA-synchronized end-to-end rounds on final case;includes route compute;no preset latency claim',
   stopping='all50 or explicit provenance failure;no tuning/no selection based on result'))
 p=OUT/'manifest.json'
 if p.exists():assert read(p)==json.loads(json.dumps(m))
 else:write(p,m)
 print('SEALED',sha(p),flush=True)

def prediction(actor,obs,arm):
 actor.reset(0);seed_torch(0);before=rng_hash()
 torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
 if arm=='Frozen':
  action=actor.act(obs);data=None
 else:
  with BorderRouter(actor._model,'spatial' if arm=='zero' else arm,strength=0 if arm=='zero' else float(np.log(2))) as h:
   action=actor.act(obs)
   data=dict(counts=h.counts,spans=h.spans,prefix_len=h.prefix_len,
    similarity=[s.cpu().numpy() for s,w in h.maps],weights=[w.cpu().numpy() for s,w in h.maps],
    coarse=[w.cpu().numpy() for w in h.coarse])
 torch.cuda.synchronize();ms=1000*(time.perf_counter()-start)
 assert action.shape==(7,) and np.isfinite(action).all()
 return action.copy(),(before,rng_hash()),data,ms,torch.cuda.max_memory_allocated()/2**20

def run():
 m=read(OUT/'manifest.json')
 for p,h in m['code_sha256'].items():assert sha(ROOT/p)==h,p
 assert sha(DEV/'manifest.json')==m['dev_manifest_sha256']
 actor=diag.base.load_actor();params=model_hash(actor._model);norm=normalization_hash(actor._model)
 assert params=='2910e8f470bee65604f66083efb5425e0551cc4533ce57dbb15116db88bcca4b'
 versions=[p._version for p in actor._model.parameters()]
 funcs=dict(diag.base.corruption_functions(),glass_blur=diag.glass_blur_exact)
 for index,case in enumerate(m['cases']):
  path=OUT/'cases'/(case['id']+'.json')
  if path.exists():
   assert read(path)['manifest_sha256']==sha(OUT/'manifest.json');continue
  old=read(DEV/'cases'/(case['id']+'.json'))
  assert sha(DEV/'cases'/(case['id']+'.json'))==m['native_frozen_records'][case['id']]
  suite,_,raw=diag.base.setup(case)
  try:
   obs=diag.base.perturb(raw,case,0,funcs)
   historical=read((diag.SEV3 if case['group']=='Sensor' else diag.OLD)/'pairs'/(case['id']+'_frozen.json'))
   assert diag.base.snapshot(suite,raw)==historical['start'],(case['id'],'raw snapshot mismatch')
   assert diag.base.snapshot(suite,obs)==historical['observed_start'],(case['id'],'observed snapshot mismatch')
   render=renderer(suite,raw)
   actions={};streams={};timing={};diagnostics={};mapfile={}
   for arm in ARMS:
    a,rng,d,ms,mem=prediction(actor,obs,arm)
    actions[arm]=a.tolist();streams[arm]=list(rng);timing[arm]=dict(ms=ms,peak_mib=mem)
    if d:
     assert d['counts']['encoder']==2 and d['counts']['prefill']==1 and d['counts']['flow']==10
     if arm!='zero':assert d['counts']['attention_prefill']>0 and d['counts']['attention_flow']>0
     diagnostics[arm]={k:d[k] for k in ('counts','spans','prefix_len')}
     if arm=='spatial':
      for k in ('similarity','weights','coarse'):mapfile[k]=np.stack(d[k])
   assert len(set(tuple(r) for r in streams.values()))==1,'Flow RNG mismatch'
   assert np.array_equal(np.array(actions['Frozen'],dtype=np.float32),np.asarray(old['frozen_action'],dtype=np.float32)),'historical Frozen mismatch'
   assert actions['zero']==actions['Frozen'],'zero strength not bit exact'
   assert streams['Frozen'][0]==historical['rng_before_replans'][0]
   assert versions==[p._version for p in actor._model.parameters()]
   clean=np.asarray(old['clean_frozen_action'],dtype=np.float32)
   errors={arm:diag.errors(np.asarray(a,dtype=np.float32),clean) for arm,a in actions.items()}
   (OUT/'maps').mkdir(exist_ok=True)
   mp=OUT/'maps'/(case['id']+'.npz');np.savez_compressed(mp,**mapfile)
   if case['id'] in m['protocol']['selected_visuals']:
    np.savez_compressed(OUT/'maps'/(case['id']+'_images.npz'),**{k:obs[k] for k in diag.base.KEYS})
   write(path,dict(case=case,manifest_sha256=sha(OUT/'manifest.json'),snapshot=diag.base.snapshot(suite,obs),
    actions=actions,errors=errors,clean_action=clean.tolist(),rng=streams,timing=timing,diagnostics=diagnostics,map_sha256=sha(mp),renderer=render,
    zero_bit_exact=True,historical_frozen_exact=True,parameter_versions_unchanged=True,environment_steps=0))
   print(json.dumps(dict(completed=index+1,id=case['id'],group=case['group'])),flush=True)
   if index==len(m['cases'])-1:
    latency=[]
    for r in range(5):
     for arm in ('Frozen','spatial','uniform','permuted')[r%4:]+('Frozen','spatial','uniform','permuted')[:r%4]:
      _,_,_,ms,mem=prediction(actor,obs,arm);latency.append(dict(round=r,arm=arm,ms=ms,peak_mib=mem))
    write(OUT/'latency.json',dict(case=case['id'],rows=latency))
  finally:suite.close()
 assert model_hash(actor._model)==params and normalization_hash(actor._model)==norm
 write(OUT/'run_receipt.json',dict(manifest_sha256=sha(OUT/'manifest.json'),model_hash=params,normalization_hash=norm,
  unchanged_parameters=True,unchanged_versions=versions==[p._version for p in actor._model.parameters()],cases=50,environment_steps=0))
 print('PROBE_COMPLETE',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','run'));a=p.parse_args()
 (prepare if a.stage=='prepare' else run)()
