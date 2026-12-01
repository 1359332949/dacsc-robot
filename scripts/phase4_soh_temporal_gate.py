"""Frozen K1/K3 gate-only intervention on the existing complete50-case Dev set."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from scipy.stats import binomtest
import phase4_smolvla_actmad as runtime
import phase4_soh_clean5_eval as source
import phase3_smolvla_shift as shift
from phase3_smolvla_common import load_actor,reference_for,seed_torch,sha
from dacsc.smolvla_soh import SmolVLASOHAdapter
from dacsc.smolvla_temporal_gate import ConsecutiveConfirmation,SmolVLATemporalSOH

ROOT=Path('/hy-tmp/patch-diag');OUT=ROOT/'runs/soh_temporal_gate_v1';SOH=runtime.SOH;ARMS=('frozen','soh_k1','soh_k3')
def write(p,v):runtime.write(p,v)
def inventory():return source.manifest(('Clean','Lighting','Background','Sensor'))
def prepare():
 m,cases=inventory();assert len(cases)==50
 assert {g:sum(c['group']==g for c in cases) for g in ('Clean','Lighting','Background','Sensor')}==dict(Clean=10,Lighting=10,Background=10,Sensor=20)
 assert all(c['init_index']==(2 if c['group']=='Clean' else 1) for c in cases)
 assert sha(SOH)=='b4fe1ac8c4d206fa13f445c93b351682a488170de8ac117fb9c799d7145a8ceb'
 files=('dacsc/smolvla_temporal_gate.py','scripts/phase4_soh_temporal_gate.py','scripts/phase4_smolvla_actmad.py','dacsc/smolvla_soh.py','scripts/phase3_smolvla_common.py','scripts/phase3_smolvla_shift.py','scripts/phase3_smolvla_deepgate_closedloop.py')
 v=dict(cases=cases,arms=ARMS,soh_sha256=sha(SOH),calib_sha256=sha(source.CALIB),gate_manifest_sha256=sha(source.DIAG/'manifest.json'),code_sha256={f:sha(ROOT/f) for f in files},
 protocol=dict(seed=0,H=50,E=1,Euler=10,max_steps=220,precision='native BF16 / CPU pixels',renderer='NVIDIA EGL RTX3090',noise=0,ema_beta=0.,
 sole_variable='consecutive raw source-threshold exceedances K1 versus K3; no latch; counter resets and gate closes immediately on any non-exceedance',
 delay='K3 skips first two exceeding replans even for Sensor at step0',
 threshold='original source-only task-LOTO scalar gate and original channel reference; no refit or threshold change',
 isolation='same SOH weights/subspace/repair formula/source statistics/layer3; no training or gradients; no K sweep',
 statistics='exact two-sided McNemar;10000 task-cluster bootstrap; previously accessed Spatial Dev; no independent confirmation',
 arm_order='rotated by case index; contemporary initial state/pixels/policy RNG paired',
 source_gate_table=m['protocol']['gate']))
 p=OUT/'manifest.json'
 if p.exists():assert json.loads(p.read_text())==json.loads(json.dumps(v))
 else:write(p,v)
 print('PREPARED',flush=True)

def preflight():
 prepare();a=ConsecutiveConfirmation(3);seq=[True,True,True,True,False,True,True,False,True,True,True]
 expected=[False,False,True,True,False,False,False,False,False,False,True]
 assert [a.step(x) for x in seq]==expected;a.reset();assert a.streak==0
 actor=load_actor();soh=source.load_soh(SOH).requires_grad_(False);h0=runtime.param_hash(actor._model);versions=[p._version for p in soh.parameters()]
 m,cases=inventory();checks=[]
 for group in ('Clean','Sensor'):
  c=next(c for c in cases if c['group']==group);suite,_,raw=shift.setup(c)
  refs=reference_for(source.CALIB,c['task_id']);tau=m['protocol']['gate'][str(c['task_id'])]['threshold'];obs=shift.perturb(raw,c,0,runtime.funcs())
  try:
   actor.reset(0);seed_torch(0);f=actor.act(obs)
   def once(cls,k=None):
    actor.reset(0);seed_torch(0)
    ad=cls(actor._model,refs,tau,soh,ema_beta=0.,audit_inputs=True,**({} if k is None else dict(k=k)))
    try:ad.begin();v=actor.act(obs);g=ad.end();return v,g
    finally:ad.close()
   old,gold=once(SmolVLASOHAdapter);one,gone=once(SmolVLATemporalSOH,1)
   assert np.array_equal(old,one) and gold['accepted']==gone['accepted']
   ad=SmolVLATemporalSOH(actor._model,refs,tau,soh,k=3,ema_beta=0.,audit_inputs=True)
   rows=[]
   try:
    for i in range(3):
     actor.reset(0);seed_torch(0);ad.begin();v=actor.act(obs);g=ad.end()
     if not g['accepted']:assert np.array_equal(v,f)
     rows.append(g)
     if group=='Sensor':
      assert g['raw_exceeded'] and g['accepted']==(i==2)
      if i==2:assert np.array_equal(v,old)
    ad.reset_episode();assert ad.confirmation.streak==0
   finally:ad.close()
   checks.append(dict(group=group,k1_action_bit_exact_original=True,k3_rejected_exact_frozen=True,k3_sequence=rows))
  finally:suite.close()
 assert runtime.param_hash(actor._model)==h0 and versions==[p._version for p in soh.parameters()]
 assert all(not p.requires_grad and p.grad is None for p in actor._model.parameters())
 write(OUT/'preflight.json',dict(status='PASS',checks=checks,automaton_sequence=seq,automaton_output=expected,episode_reset=True,all_weights_unchanged=True,policy_parameter_sha256=h0))
 print('PREFLIGHT_PASS',flush=True)

def worker(shard,workers):
 prepare();pre=json.loads((OUT/'preflight.json').read_text());assert pre['status']=='PASS'
 m,cases=inventory();actor=load_actor();soh=source.load_soh(SOH).requires_grad_(False);dest=OUT/'pairs';dest.mkdir(parents=True,exist_ok=True)
 h0=runtime.param_hash(actor._model);assert h0==pre['policy_parameter_sha256'];sv=[p._version for p in soh.parameters()]
 for idx,c in enumerate(cases):
  if idx%workers!=shard:continue
  p=dest/(c['id']+'.json')
  if p.exists():
   r=json.loads(p.read_text());assert r['case']==c and r['soh_sha256']==sha(SOH);continue
  refs=reference_for(source.CALIB,c['task_id']);tau=m['protocol']['gate'][str(c['task_id'])]['threshold'];k=idx%3;order=ARMS[k:]+ARMS[:k];rows={};cache={}
  for arm in order:
   if arm!='frozen':
    confirmation=1 if arm=='soh_k1' else 3
    runtime.SmolVLASOHAdapter=lambda *args,k=confirmation,**kwargs:SmolVLATemporalSOH(*args,k=k,**kwargs)
   rows[arm]=runtime.rollout(actor,c,'frozen' if arm=='frozen' else 'soh',refs,tau,soh,cache);rows[arm]['arm']=arm
   assert runtime.param_hash(actor._model)==h0 and sv==[p._version for p in soh.parameters()]
   print('ARM_DONE',c['id'],arm,rows[arm]['success'],rows[arm]['steps'],flush=True)
  for arm in ARMS[1:]:
   f,a=rows['frozen'],rows[arm];assert f['start']==a['start'] and f['observed_start']==a['observed_start']
   for x,y in zip(f['trace'],a['trace']):assert x['rng_before']==y['rng_before'] and x['rng_after']==y['rng_after']
  write(p,dict(seed=0,case=c,arms=rows,arm_order=order,paired_initial_pixels_and_rng=True,weights_unchanged=True,soh_sha256=sha(SOH),calib_sha256=sha(source.CALIB)))
  print('TRIPLET_DONE',c['id'],flush=True)

def calculate(rows,a,b):
 f=np.array([r['arms'][b]['success'] for r in rows],bool);v=np.array([r['arms'][a]['success'] for r in rows],bool)
 res=int((~f&v).sum());harm=int((f&~v).sum());tasks=sorted({r['case']['task_id'] for r in rows})
 ns=np.array([sum(int(r['arms'][a]['success'])-int(r['arms'][b]['success']) for r in rows if r['case']['task_id']==t) for t in tasks]);ds=np.array([sum(r['case']['task_id']==t for r in rows) for t in tasks])
 draw=np.random.default_rng(2026120117).integers(0,len(tasks),(10000,len(tasks)));ci=np.percentile(100*ns[draw].sum(1)/ds[draw].sum(1),[2.5,97.5]).tolist()
 out=dict(n=len(rows),reference=b,candidate=a,reference_success=int(f.sum()),success=int(v.sum()),rescued=res,harmed=harm,net=res-harm,p=float(binomtest(res,res+harm,.5).pvalue) if res+harm else 1.,task_cluster95_pp=ci)
 if a!='frozen':
  traces=[r['arms'][a]['trace'] for r in rows];gates=[x['gate'] for t in traces for x in t]
  first=[next((x['step'] for x in t if x['gate']['accepted']),None) for t in traces]
  out['gate']=dict(accepted=sum(g['accepted'] for g in gates),replans=len(gates),accepted_rate=sum(g['accepted'] for g in gates)/len(gates),raw_exceeded_rate=sum(g['raw_exceeded'] for g in gates)/len(gates),episodes_ever=sum(x is not None for x in first),first_accepted_steps=first,first_observation_accepted=sum(t[0]['gate']['accepted'] for t in traces))
 return out

def report():
 m=json.loads((OUT/'manifest.json').read_text());rows=[json.loads(p.read_text()) for p in sorted((OUT/'pairs').glob('*.json'))];assert len(rows)==50 and {r['case']['id'] for r in rows}=={c['id'] for c in m['cases']}
 groups={'Total50':rows,**{g:[r for r in rows if r['case']['group']==g] for g in ('Clean','Lighting','Background','Sensor')}}
 for g in sorted({r['case']['subgroup'] for r in rows if r['case']['group'] in ('Sensor','Background')}):groups[g]=[r for r in rows if r['case']['subgroup']==g]
 tables={a+'_vs_'+b:{g:calculate(rr,a,b) for g,rr in groups.items()} for a,b in (('soh_k1','frozen'),('soh_k3','frozen'),('soh_k3','soh_k1'))}
 write(OUT/'summary.json',dict(protocol=m['protocol'],triplets=50,episodes=150,tables=tables,preflight=json.loads((OUT/'preflight.json').read_text()),raw_sha256={p.name:sha(p) for p in (OUT/'pairs').glob('*.json')}))
 lines=['# Frozen SOH consecutive-confirmation gate:K1 versus K3','','Previously accessed Spatial Dev;seed0;no training,no new thresholds,no layer/source-data changes.','', '| group | Frozen | K1 | K3 | K3 vs K1 rescue/harm | net | exact p | task-cluster95%CI pp |','|---|---:|---:|---:|---:|---:|---:|---|']
 for g in groups:
  x=tables['soh_k1_vs_frozen'][g];y=tables['soh_k3_vs_soh_k1'][g];lines.append(f"| {g} | {x['reference_success']}/{x['n']} | {x['success']}/{x['n']} | {y['success']}/{y['n']} | {y['rescued']}/{y['harmed']} | {y['net']:+d} | {y['p']:.6g} | {y['task_cluster95_pp']} |")
 lines+=['','K3 confirmation is not a latched hysteresis gate. It delays step0 repair by two exceeding replans and resets immediately on a non-exceedance.','This is a single-seed exploratory mechanism test, not independent confirmation. Zero-discordance bootstrap intervals are not equivalence proofs.']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('REPORT_DONE',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=('preflight','worker','report'));p.add_argument('--shard',type=int,default=0);p.add_argument('--workers',type=int,default=4);a=p.parse_args();torch.set_num_threads(1)
 if a.mode=='worker':worker(a.shard,a.workers)
 else:globals()[a.mode]()
