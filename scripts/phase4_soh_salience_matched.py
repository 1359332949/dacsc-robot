"""Repair salience experiment provenance with explicit matched fresh training.

Historical871 stays a fourth evaluation reference, never a matched-training claim.
Only L_feat weighting differs between fresh arms. Reuses immutable v1 maps.
"""
import argparse,ast,hashlib,inspect,json,random,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import phase4_soh_train as train
import phase4_soh_salience as sal
import phase4_soh_statefix as sf
import phase4_soh_clean5_eval as source
import phase4_smolvla_actmad as runtime
from phase3_smolvla_common import load_actor,seed_torch,sha,reference_for
ROOT=sal.ROOT;OUT=ROOT/'runs/soh_salience_matched_v2';CACHE=sal.CACHE;BASIS=sal.BASIS;HIST=sal.OLD
TRAIN_ARMS=('matched_unweighted','salience_soh');ARMS=('frozen',*TRAIN_ARMS,'historical_statefix')
MAP=ROOT/'runs/soh_salience_v1/salience_214.pt';write=runtime.write
read=lambda p:json.loads(Path(p).read_text())
def ckpt(a):return HIST if a=='historical_statefix' else OUT/a/'soh.pt'
def tensor_hash(x):return hashlib.sha256(x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
def learned_hash(m):
 h=hashlib.sha256()
 for n,p in m.named_parameters():h.update(n.encode());h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
def prepare():
 OUT.mkdir(parents=True,exist_ok=True)
 assert sha(HIST)=='871569bfd2e96522f47e5d18dcd9fb1a35354f6275b1ccfe2cdade5064b04044'
 assert sha(BASIS)=='77cd50012ffe62a75cb990c96f790159c76e8e59e0ca9c49ce14813077392c34'
 assert sha(MAP)==read(ROOT/'runs/soh_salience_v1/salience_diagnostics.json')['weights_sha256']
 receipts=[read(CACHE/f'task{t}.json') for t in range(10)];assert sum(x['n'] for x in receipts)==214
 for t,r in enumerate(receipts):assert sha(CACHE/f'task{t}.pt')==r['cache_sha256']
 _,cases=sf.inventory();files=['scripts/phase4_soh_salience_matched.py','scripts/phase4_soh_salience.py','scripts/phase4_soh_train.py','scripts/phase4_soh_statefix.py','scripts/phase4_smolvla_actmad.py','scripts/phase3_smolvla_common.py','scripts/analyze_phase4_closeout_campaign.py','dacsc/smolvla_soh.py','scripts/audit_soh_salience_matched.py']
 m=dict(cases=cases,source_cache={str(t):r['cache_sha256'] for t,r in enumerate(receipts)},basis_sha256=sha(BASIS),historical_sha256=sha(HIST),map_sha256=sha(MAP),calib_sha256=sha(source.CALIB),gate_sha256=sha(source.DIAG/'manifest.json'),code_sha256={f:sha(ROOT/f) for f in files},protocol=dict(sole_method_variable='spatial weighting of feature MSE and original whole-image cosine;production SOH unchanged',training='2fresh matched arms:shared serialized initial state,214cached Spatial init0 frames,30epochs,6modes,rank16,bases8,AdamW1e-3,act1,id.5,seed0;historical77cd basis and Flow surrogate unchanged',rng='restore shared training-start RNG after actor load;restore per-task archived source RNG;record every epoch shuffle,dual-camera perturbation pixels,Flow noise/time,and batch hash;must match between arms',evaluation='50previously accessed Spatial Dev conditions,seed0,4contemporary arms,200episodes;Frozen,fresh unweighted,salience,historical871reference;K1,EMA0,nativeBF16/CPU,EGL,H50/E1/Euler10,max220',limitation='historical871 initialization/order not archived;failed historical replay retained;primary causal comparison is fresh salience versus fresh unweighted,not historical871',scope='source-only sensitivity proxy;not segmentation,no guaranteed latency or success benefit,no language1B'))
 if (OUT/'manifest.json').exists():assert read(OUT/'manifest.json')==m
 else:write(OUT/'manifest.json',m)
 return m
def initialize():
 prepare();assert not (OUT/'initial.pt').exists();seed_torch(0);actor=load_actor();z=np.load(BASIS)
 # Explicitly separate learned-parameter initialization from actor-loading RNG use.
 seed_torch(0);random.seed(0);np.random.seed(0)
 soh=train.SOHModuleV2(v_basis=torch.as_tensor(z['v_basis'],device='cuda'),eigenvalues=torch.as_tensor(z['eigenvalues'],device='cuda'),rank=16,num_bases=8,damping_beta=1.).cuda()
 torch.save(dict(state_dict={k:v.detach().cpu().clone() for k,v in soh.state_dict().items()},rng_after=sf.rng_save()),OUT/'initial.pt')
 write(OUT/'initial_receipt.json',dict(sha256=sha(OUT/'initial.pt'),learned_sha256=learned_hash(soh),base_model_sha256=runtime.param_hash(actor._model),source='fresh explicit seed0 initialization;not claimed identical to unrecorded historical initialization'))
 write(OUT/'uniform_weight_test.json',sal.loss_test());print('INITIALIZATION_SAVED',flush=True)
def training(arm):
 m=prepare();d=OUT/arm;d.mkdir(exist_ok=True);assert not ckpt(arm).exists()
 assert sha(OUT/'initial.pt')==read(OUT/'initial_receipt.json')['sha256'];initial=torch.load(OUT/'initial.pt',map_location='cpu',weights_only=False)
 maps=torch.load(MAP,map_location='cpu',weights_only=False);weights=maps['weights'].cuda();assert weights.shape==(214,2,1024)
 lookup={};orders=[];records=[];pending=[];actors=[];initial_seen={};offset=0
 old_cls=train.SOHModuleV2;old_load=train.load_actor;old_shuffle=random.shuffle;old_pert=train.generic_perturb;old_flow=train._flow_velocity;old_save=torch.save
 class Recorded(old_cls):
  def __init__(self,*a,**kw):
   super().__init__(*a,**kw);self.load_state_dict(initial['state_dict'],strict=True)
   initial_seen['sha256']=learned_hash(self);assert initial_seen['sha256']==read(OUT/'initial_receipt.json')['learned_sha256']
   sf.rng_restore(initial['rng_after']);write(d/'initial_parameters.json',initial_seen)
 def actor_load():
  actor=old_load();assert runtime.param_hash(actor._model)==read(OUT/'initial_receipt.json')['base_model_sha256'];actors.append(actor);return actor
 def collect(actor,task,n):
  nonlocal offset
  z=torch.load(CACHE/f'task{task}.pt',map_location='cpu',weights_only=False);batches=[]
  for idx,b0 in enumerate(z['batches']):
   b={k:v.cuda() if torch.is_tensor(v) else v for k,v in b0.items()};h=sf.framehash(b);assert h==read(CACHE/f'task{task}.json')['frame_sha256'][idx]
   assert maps['keys'][offset]==[task,idx,h];lookup[id(b)]=weights[offset];offset+=1;batches.append(b)
  sf.rng_restore(z['rng_after'])
  # Same native-prefix assertions and runtime warm-up in both fresh arms.
  sf.native_input_check(actor,batches[0]);sf.native_input_check(actor,batches[-1]);return batches
 def shuffle(order):old_shuffle(order);orders.append(hashlib.sha256(np.asarray(order,dtype=np.int64).tobytes()).hexdigest())
 def perturb(x,gen,modes):
  y=old_pert(x,gen,modes);pending.append(tensor_hash(y));return y
 def flow(actor,batch,**kw):
  if kw.get('soh') is None:
   assert len(pending)==2
   records.append(dict(batch=sf.framehash(batch),perturbations=pending.copy(),noise=tensor_hash(kw['noise']),flow_time=kw['flow_time'],generator_protocol='perstep_seed0+1000epoch+step'));pending.clear()
  return old_flow(actor,batch,**kw)
 def feature(pred,teacher,batch):
  if arm=='salience_soh':return sal.weighted_loss(pred,teacher,lookup[id(batch)])
  return train.F.mse_loss(pred,teacher)/(teacher.var()+1e-6)+(1-train.F.cosine_similarity(pred.flatten(1),teacher.flatten(1),dim=1)).mean()
 def save(obj,path,*a,**kw):
  if isinstance(obj,dict) and obj.get('epoch'):
   ep=obj['epoch'];assert len(records)==ep*214 and not pending
   proof=dict(epoch=ep,initial_sha256=initial_seen['sha256'],epoch_shuffle_sha256=orders.copy(),training_stream_sha256=hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest(),source_exposures=len(records))
   write(d/f'epoch{ep}_stream.json',proof)
   if ep==1:
    other=OUT/(TRAIN_ARMS[1] if arm==TRAIN_ARMS[0] else TRAIN_ARMS[0])/'epoch1_stream.json';deadline=time.monotonic()+300
    while not other.exists():
     if time.monotonic()>deadline:raise RuntimeError('Other matched arm did not finish epoch1')
     time.sleep(1)
    assert read(other)==proof,'Matched training inputs differ at epoch1;halt'
  return old_save(obj,path,*a,**kw)
 tree=ast.parse(inspect.getsource(train.main));count=0
 for node in ast.walk(tree):
  if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='l_feat' for t in node.targets):node.value=ast.parse('feature(pred,teacher,batch)',mode='eval').body;count+=1
 assert count==1
 ns=dict(train.__dict__,SOHModuleV2=Recorded,load_actor=actor_load,collect_frames=collect,generic_perturb=perturb,_flow_velocity=flow,feature=feature)
 exec(compile(ast.fix_missing_locations(tree),'<matched salience trainer>','exec'),ns)
 args=argparse.Namespace(subspace=BASIS,calib=source.CALIB,out=ckpt(arm),tasks=10,frames_per_task=32,epochs=30,steps=0,rank=16,num_bases=8,v2=True,damping_beta=1.,num_perturb_modes=6,lr=1e-3,id_weight=.5,act_weight=1.,seed=0,checkpoint_every=1)
 with patch.object(random,'shuffle',shuffle),patch.object(torch,'save',save):ns['main'](args)
 assert offset==214 and len(records)==6420 and len(orders)==30 and not pending
 assert runtime.param_hash(actors[0]._model)==read(OUT/'initial_receipt.json')['base_model_sha256']
 write(d/'training_stream.json',dict(records=records,epoch_shuffle_sha256=orders));write(d/'training_complete.json',dict(status='PASS',epochs=30,updates=6420,checkpoint_sha256=sha(ckpt(arm)),initial_sha256=initial_seen['sha256'],stream_receipt=read(d/'epoch30_stream.json'),base_model_unchanged=True));print('MATCHED_TRAINING_COMPLETE',arm,flush=True)
def pair_check():
 prepare();a,b=[read(OUT/x/'training_complete.json') for x in TRAIN_ARMS];assert a['stream_receipt']==b['stream_receipt'] and a['initial_sha256']==b['initial_sha256']
 assert read(OUT/TRAIN_ARMS[0]/'training_stream.json')==read(OUT/TRAIN_ARMS[1]/'training_stream.json')
 write(OUT/'training_pair_audit.json',dict(status='PASS',same_serialized_initial_weights=True,same214source_inputs=True,same30shuffles=True,same6420perturbation_pairs_flow_noises_times=True,sole_change='L_feat weighting'))
def preflight():
 pair_check();sf.OUT=OUT;sf.OLD=ckpt('matched_unweighted');sf.NEW=ckpt('salience_soh');sf.ARMS=TRAIN_ARMS;sf.prepare=prepare;sf.preflight()
def worker(shard,workers):
 prepare();assert read(OUT/'preflight.json')['status']=='PASS';m,cases=sf.inventory();actor=load_actor();mods={a:source.load_soh(ckpt(a)).requires_grad_(False) for a in ARMS if a!='frozen'};h0=runtime.param_hash(actor._model)
 dest=OUT/'pairs';dest.mkdir(exist_ok=True)
 for idx,c in enumerate(cases):
  if idx%workers!=shard:continue
  p=dest/(c['id']+'.json')
  if p.exists():continue
  refs=reference_for(source.CALIB,c['task_id']);tau=m['protocol']['gate'][str(c['task_id'])]['threshold'];cache={};rows={};order=ARMS[idx%4:]+ARMS[:idx%4]
  if (idx//4)%2:order=order[::-1]
  for arm in order:
   rows[arm]=runtime.rollout(actor,c,'frozen' if arm=='frozen' else 'soh',refs,tau,mods.get(arm),cache);rows[arm]['arm']=arm
   assert runtime.param_hash(actor._model)==h0;print('ARM_DONE',c['id'],arm,rows[arm]['success'],flush=True)
  a=rows['frozen']
  for b in rows.values():
   assert a['start']==b['start'] and a['observed_start']==b['observed_start']
   for x,y in zip(a['trace'],b['trace']):assert x['rng_before']==y['rng_before'] and x['rng_after']==y['rng_after']
  write(p,dict(seed=0,case=c,arms=rows,order=order,paired_initial_pixels_and_rng=True,checkpoints={a:sha(ckpt(a)) for a in ARMS if a!='frozen'}));print('PAIR_DONE',c['id'],flush=True)
def report():
 from analyze_phase4_closeout_campaign import calc
 rows=[read(p) for p in sorted((OUT/'pairs').glob('*.json'))];assert len(rows)==50
 groups={'Total50':rows,**{g:[r for r in rows if r['case']['group']==g] for g in ('Clean','Lighting','Background','Sensor')}}
 for g in sorted({r['case']['subgroup'] for r in rows if r['case']['group'] in ('Sensor','Background')}):groups[g]=[r for r in rows if r['case']['subgroup']==g]
 tables={g:{a+'_vs_'+b:calc(rr,a,b) for a,b in (('salience_soh','matched_unweighted'),('salience_soh','frozen'),('matched_unweighted','frozen'),('historical_statefix','frozen'),('salience_soh','historical_statefix'))} for g,rr in groups.items()}
 write(OUT/'summary.json',dict(pairs=50,episodes=200,tables=tables,manifest=read(OUT/'manifest.json'),training_pair=read(OUT/'training_pair_audit.json'),raw_sha256={p.name:sha(p) for p in (OUT/'pairs').glob('*.json')}))
 lines=['# SOH salience: explicitly matched fresh controls','','Historical initialization could not be verified. Primary single-variable comparison uses fresh shared initialization and identical recorded training streams. Historical871 is an additional contemporary evaluation reference.','', '| Group | Frozen | Fresh unweighted | Salience | Historical871 | Rescue/harm vs fresh | Exact p | Task95%CI pp |','|---|---:|---:|---:|---:|---:|---:|---|']
 for g,t in tables.items():
  r=t['salience_soh_vs_matched_unweighted'];f=t['salience_soh_vs_frozen'];h=t['historical_statefix_vs_frozen'];lines.append(f"| {g} | {f['reference_success']}/{r['n']} | {r['reference_success']}/{r['n']} | {r['success']}/{r['n']} | {h['success']}/{r['n']} | {r['rescued']}/{r['harmed']} | {r['p']:.6g} | {r['task_cluster95_pp']} |")
 lines+=['','Single-seed,previously accessed Spatial Dev. No foreground truth or guaranteed benefit. No inference changes or newly measured latency. Failed historical replay retained separately;does not establish a historical result invalid.']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('REPORT_COMPLETE',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=('initialize','training','preflight','worker','report'));p.add_argument('--arm',choices=TRAIN_ARMS);p.add_argument('--shard',type=int,default=0);p.add_argument('--workers',type=int,default=4);a=p.parse_args();torch.set_num_threads(1)
 if a.mode=='training':training(a.arm)
 elif a.mode=='worker':worker(a.shard,a.workers)
 else:globals()[a.mode]()
