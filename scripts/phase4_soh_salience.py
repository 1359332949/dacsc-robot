"""Source-only L12 action sensitivity weighting. Inference code is unchanged."""
import argparse, ast, copy, hashlib, inspect, json, random
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as F
import phase4_soh_train as train
import phase4_soh_subspace as basis
import phase4_soh_statefix as statefix
import phase4_soh_clean5_eval as source
import phase4_smolvla_actmad as runtime
from phase3_smolvla_common import load_actor, reference_for, sha
from dacsc.smolvla_soh import SmolVLASOHAdapter
ROOT=Path('/hy-tmp/patch-diag'); OUT=ROOT/'runs/soh_salience_v1'
CACHE=ROOT/'runs/soh_statefix_v1/source_cache'; OLD=ROOT/'runs/soh_statefix_v1/soh_statefix.pt'
BASIS=ROOT/'runs/phase4_soh/subspace_7dof_init0.npz'; NEW=OUT/'salience_soh.pt'
ARMS=('frozen','statefix_soh','salience_soh')
write=runtime.write
read=lambda p:json.loads(Path(p).read_text())
def weighted_loss(pred,teacher,w):
 assert w.shape==pred.shape[:-1] and torch.isfinite(w).all() and (w>=0).all()
 mse=(w*(pred-teacher).square().mean(-1)).mean()/(teacher.var()+1e-6)
 sw=w.sqrt().unsqueeze(-1)
 return mse+(1-F.cosine_similarity((pred*sw).flatten(1),(teacher*sw).flatten(1),dim=1)).mean()
def loss_test():
 gen=torch.Generator().manual_seed(32);p=torch.randn(2,1024,768,generator=gen,requires_grad=True);t=torch.randn(p.shape,generator=gen)
 old=F.mse_loss(p,t)/(t.var()+1e-6)+(1-F.cosine_similarity(p.flatten(1),t.flatten(1),dim=1)).mean()
 new=weighted_loss(p,t,torch.ones(2,1024));g0=torch.autograd.grad(old,p,retain_graph=True)[0];g1=torch.autograd.grad(new,p)[0]
 assert abs(float(old-new))<1e-6 and (g0-g1).abs().max()<1e-6
 return dict(status='PASS',full_loss_abs_error=float((old-new).abs()),input_gradient_max_error=float((g0-g1).abs().max()))
def prepare():
 OUT.mkdir(parents=True,exist_ok=True)
 assert sha(OLD)=='871569bfd2e96522f47e5d18dcd9fb1a35354f6275b1ccfe2cdade5064b04044'
 assert sha(BASIS)=='77cd50012ffe62a75cb990c96f790159c76e8e59e0ca9c49ce14813077392c34'
 receipts=[read(CACHE/f'task{t}.json') for t in range(10)]
 assert sum(r['n'] for r in receipts)==214
 for t,r in enumerate(receipts):assert sha(CACHE/f'task{t}.pt')==r['cache_sha256']
 _,cases=statefix.inventory();assert len(cases)==50
 files=['scripts/phase4_soh_salience.py','scripts/phase4_soh_train.py','scripts/phase4_soh_subspace.py','scripts/phase4_soh_statefix.py','dacsc/smolvla_soh.py','scripts/phase4_smolvla_actmad.py']
 manifest=dict(cases=cases,source_cache={str(t):r['cache_sha256'] for t,r in enumerate(receipts)},old_sha256=sha(OLD),basis_sha256=sha(BASIS),calib_sha256=sha(source.CALIB),code_sha256={f:sha(ROOT/f) for f in files},protocol=dict(sole_change='L12 spatial action-sensitivity weighting of MSE and original whole-image cosine',probes='4 per frame: t=.25,.25,.75,.75; Gaussian initial noise and isotropic Gaussian projections of first10x7 native Flow velocities; fixed CUDA generator seed0',interpretation='Local stochastic sensitivity proxy, not segmentation or certified action-error bound',training='same214 init0 cache;rank16,bases8,6modes,30epochs,AdamW1e-3,act1,id.5,seed0,historical basis;Flow surrogate unchanged',evaluation='Spatial Dev previously accessed,50 conditions,seed0,three contemporary arms,K1,EMA0,BF16/CPU,EGL,H50/E1/Euler10,max220',initialization='reconstructed by deterministic replay;epoch1 must match archived statefix checkpoint exactly before salience training'))
 if (OUT/'manifest.json').exists():assert read(OUT/'manifest.json')==manifest
 else:write(OUT/'manifest.json',manifest)
 write(OUT/'uniform_weight_test.json',loss_test())
def maps():
 prepare();actor=load_actor();actor._model.eval().requires_grad_(False);h0=runtime.param_hash(actor._model);gen=torch.Generator(device='cuda').manual_seed(0);all_maps=[];keys=[]
 capture=basis._capture_views
 with patch.object(basis,'_capture_views',new=lambda actor,layer:capture(actor,12)):
  for task in range(10):
   z=torch.load(CACHE/f'task{task}.pt',map_location='cpu',weights_only=False)
   for idx,b0 in enumerate(z['batches']):
    b={k:v.cuda() if torch.is_tensor(v) else v for k,v in b0.items()};assert statefix.framehash(b)==read(CACHE/f'task{task}.json')['frame_sha256'][idx]
    e=torch.zeros(2,1024,device='cuda')
    for tm in (.25,.25,.75,.75):
     grads,path=basis.flow_velocity_gradient(actor,b,gen,tm);assert path=='native_flow_velocity'
     for view,g in enumerate(grads):
      assert g.shape==(1,1024,768);e[view]+=g[0].float().norm(dim=-1)/4
    assert torch.isfinite(e).all() and (e.mean(-1)>1e-8).all(),'Degenerate salience;halt'
    w=e/e.mean(-1,keepdim=True);assert torch.allclose(w.mean(-1),torch.ones(2,device='cuda'),atol=1e-6)
    all_maps.append(w.cpu());keys.append([task,idx,statefix.framehash(b)])
    if idx%8==0:print('MAP_PROGRESS',task,idx,flush=True)
 assert runtime.param_hash(actor._model)==h0
 weights=torch.stack(all_maps);torch.save(dict(weights=weights,keys=keys),OUT/'salience_214.pt');flat=weights.flatten();sort=weights.sort(-1,descending=True).values
 write(OUT/'salience_diagnostics.json',dict(shape=list(weights.shape),min=float(flat.min()),median=float(flat.median()),p90=float(torch.quantile(flat,.9)),max=float(flat.max()),top10_mass=float((sort[...,:103].sum(-1)/1024).mean()),top20_mass=float((sort[...,:205].sum(-1)/1024).mean()),weights_sha256=sha(OUT/'salience_214.pt'),base_model_sha256=h0,weights_unchanged=True,uniform_test=loss_test()))
 print('MAPS_COMPLETE',flush=True)
def training(control=False):
 prepare();weights=torch.load(OUT/'salience_214.pt',weights_only=False)['weights'].cuda();lookup={};orders=[];offset=0;initial={}
 old_collect=train.collect_frames;old_shuffle=random.shuffle;old_cls=train.SOHModuleV2;old_save=torch.save
 class ReplayDone(Exception):pass
 class Recorded(old_cls):
  def __init__(self,*a,**kw):
   super().__init__(*a,**kw);initial['sha256']=hashlib.sha256(b''.join(p.detach().cpu().contiguous().numpy().tobytes() for p in self.parameters())).hexdigest()
 def collect(actor,task,n):
  nonlocal offset
  z=torch.load(CACHE/f'task{task}.pt',map_location='cpu',weights_only=False);batches=[]
  for b0 in z['batches']:
   b={k:v.cuda() if torch.is_tensor(v) else v for k,v in b0.items()};lookup[id(b)]=weights[offset];offset+=1;batches.append(b)
  statefix.rng_restore(z['rng_after']);return batches
 def shuffle(order):old_shuffle(order);orders.append(hashlib.sha256(np.asarray(order,dtype=np.int64).tobytes()).hexdigest())
 def save(obj,path,*a,**kw):
  if control and obj.get('epoch')==1:
   archived=torch.load(ROOT/'runs/soh_statefix_v1/soh_statefix_epoch1.pt',map_location='cpu',weights_only=False)
   assert obj['state_dict'].keys()==archived['state_dict'].keys()
   for k,v in obj['state_dict'].items():assert torch.equal(v.cpu(),archived['state_dict'][k].cpu()),'Replay differs: '+k
   write(OUT/'baseline_replay.json',dict(status='PASS',epoch1_state_dict_exact=True,initial=initial,epoch1_shuffle=orders[0],archived_epoch1_sha256=sha(ROOT/'runs/soh_statefix_v1/soh_statefix_epoch1.pt')));raise ReplayDone()
  return old_save(obj,path,*a,**kw)
 tree=ast.parse(inspect.getsource(train.main));replaced=0
 for node in ast.walk(tree):
  if isinstance(node,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='l_feat' for x in node.targets):
   node.value=ast.parse('weighted_loss(pred, teacher, lookup[id(batch)])',mode='eval').body;replaced+=1
 assert replaced==1
 ns=dict(train.__dict__,weighted_loss=weighted_loss,lookup=lookup);exec(compile(ast.fix_missing_locations(tree),'<salience-only trainer>','exec'),ns)
 if not control:assert read(OUT/'baseline_replay.json')['status']=='PASS'
 args=argparse.Namespace(subspace=BASIS,calib=source.CALIB,out=OUT/('replay.pt' if control else 'salience_soh.pt'),tasks=10,frames_per_task=32,epochs=30,steps=0,rank=16,num_bases=8,v2=True,damping_beta=1.,num_perturb_modes=6,lr=1e-3,id_weight=.5,act_weight=1.,seed=0,checkpoint_every=1)
 with patch.object(train,'collect_frames',collect),patch.object(train,'SOHModuleV2',Recorded),patch.object(random,'shuffle',shuffle),patch.object(torch,'save',save):
  # AST namespace contains globals by value; explicitly use recorded bindings.
  ns.update(collect_frames=collect,SOHModuleV2=Recorded)
  try:(train.main if control else ns['main'])(args)
  except ReplayDone:
   assert control;print('BASELINE_REPLAY_PASS',flush=True);return
 assert not control and len(orders)==30 and offset==214
 replay=read(OUT/'baseline_replay.json');assert initial==replay['initial'] and orders[0]==replay['epoch1_shuffle']
 write(OUT/'training_complete.json',dict(status='PASS',epochs=30,updates=6420,checkpoint_sha256=sha(NEW),initial=initial,epoch_shuffle_sha256=orders,baseline_epoch1_exact=True))
 print('SALIENCE_TRAINING_COMPLETE',flush=True)
def preflight():
 prepare();statefix.OUT=OUT;statefix.OLD=OLD;statefix.NEW=NEW;statefix.ARMS=('statefix_soh','salience_soh');statefix.prepare=prepare;statefix.preflight()
def worker(shard,workers):
 prepare();assert read(OUT/'preflight.json')['status']=='PASS';m,cases=statefix.inventory();actor=load_actor();mods={'statefix_soh':source.load_soh(OLD).requires_grad_(False),'salience_soh':source.load_soh(NEW).requires_grad_(False)};h0=runtime.param_hash(actor._model)
 dest=OUT/'pairs';dest.mkdir(exist_ok=True)
 for idx,c in enumerate(cases):
  if idx%workers!=shard:continue
  path=dest/(c['id']+'.json')
  if path.exists():continue
  refs=reference_for(source.CALIB,c['task_id']);tau=m['protocol']['gate'][str(c['task_id'])]['threshold'];cache={};rows={};order=ARMS[idx%3:]+ARMS[:idx%3]
  if (idx//3)%2:order=order[::-1]
  for arm in order:
   rows[arm]=runtime.rollout(actor,c,'frozen' if arm=='frozen' else 'soh',refs,tau,mods.get(arm),cache);rows[arm]['arm']=arm
   assert runtime.param_hash(actor._model)==h0
   print('ARM_DONE',c['id'],arm,rows[arm]['success'],flush=True)
  for arm in ARMS[1:]:
   a,b=rows[ARMS[0]],rows[arm];assert a['start']==b['start'] and a['observed_start']==b['observed_start']
   for x,y in zip(a['trace'],b['trace']):assert x['rng_before']==y['rng_before'] and x['rng_after']==y['rng_after']
  write(path,dict(seed=0,case=c,arms=rows,order=order,paired_initial_pixels_and_rng=True,checkpoints={'statefix_soh':sha(OLD),'salience_soh':sha(NEW)}));print('PAIR_DONE',c['id'],flush=True)
def report():
 from analyze_phase4_closeout_campaign import calc
 rows=[read(p) for p in sorted((OUT/'pairs').glob('*.json'))];assert len(rows)==50
 groups={'Total50':rows,**{g:[r for r in rows if r['case']['group']==g] for g in ('Clean','Lighting','Background','Sensor')}}
 for g in sorted({r['case']['subgroup'] for r in rows if r['case']['group'] in ('Sensor','Background')}):groups[g]=[r for r in rows if r['case']['subgroup']==g]
 tables={g:{a+'_vs_'+b:calc(rr,a,b) for a,b in (('salience_soh','statefix_soh'),('salience_soh','frozen'),('statefix_soh','frozen'))} for g,rr in groups.items()}
 write(OUT/'summary.json',dict(pairs=50,episodes=150,tables=tables,manifest=read(OUT/'manifest.json'),raw_sha256={p.name:sha(p) for p in (OUT/'pairs').glob('*.json')}))
 lines=['# Action-salience weighting: contemporary three-arm Spatial Dev test','','| Group | Frozen | Statefix | Salience | Salience vs Statefix rescue/harm | p | task CI pp |','|---|---:|---:|---:|---:|---:|---|']
 for g,v in tables.items():
  r=v['salience_soh_vs_statefix_soh'];f=v['salience_soh_vs_frozen'];lines.append(f"| {g} | {f['reference_success']}/{r['n']} | {r['reference_success']}/{r['n']} | {r['success']}/{r['n']} | {r['rescued']}/{r['harmed']} | {r['p']:.6g} | {r['task_cluster95_pp']} |")
 lines+=['','Single seed on previously accessed Dev. Salience is stochastic sensitivity, not foreground truth. Training surrogate Flow sampling unchanged. No language conditioning. Inference implementation unchanged; no new latency claim.']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('REPORT_COMPLETE',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=('maps','replay','training','preflight','worker','report'));p.add_argument('--shard',type=int,default=0);p.add_argument('--workers',type=int,default=4);a=p.parse_args();torch.set_num_threads(1)
 if a.mode=='replay':training(True)
 elif a.mode=='worker':worker(a.shard,a.workers)
 else:globals()[a.mode]()
