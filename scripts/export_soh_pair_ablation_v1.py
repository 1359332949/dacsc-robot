"""Compact final source evidence; exclude weights, tensor tapes and raw images."""
import gzip,hashlib,json
from pathlib import Path
import numpy as np
from soh_pair_ablation_v1 import OUT,ARMS,read,write,sha,lock,matched,tape,COUNTS


def export():
 m=lock();matched();dest=OUT/'delivery';dest.mkdir(exist_ok=True);curves={};proofs=[];losses={}
 for arm in ARMS:
  curves[arm]=[];losses[arm]=[]
  for epoch in range(1,31):
   stream=read(OUT/arm/f'epoch{epoch}_stream.json');lr=read(OUT/arm/f'epoch{epoch}_loss.json');records=tape(epoch-1)
   assert len(stream['rows'])==len(lr['rows'])==len(records)==214
   seen_i=[];seen_j=[]
   for step,(r,proof) in enumerate(zip(records,stream['rows'])):
    assert (r['task'],r['i'],r['j'])==(proof['task'],proof['i'],proof['j'])
    assert proof['spec_sha256']==[s.digest() for s in r['specs']]
    assert proof['frame_i']['source_sha256']==m['source'][r['task']]['frame_sha256'][r['i']]
    assert proof['frame_j']['source_sha256']==m['source'][r['task']]['frame_sha256'][r['j']]
    seen_i.append((r['task'],r['i']));seen_j.append((r['task'],r['j']))
    if arm=='control':proofs.append(dict(epoch=epoch,step=step,task=r['task'],i=r['i'],j=r['j'],proof_sha256=hashlib.sha256(json.dumps(proof,sort_keys=True).encode()).hexdigest()))
   expected=[(t,i) for t,n in enumerate(COUNTS) for i in range(n)];assert sorted(seen_i)==sorted(seen_j)==expected
   rows=lr['rows'];curves[arm].append(dict(epoch=epoch,base_mean=float(np.mean([r['base'] for r in rows])),pair_mean=float(np.mean([r['pair'] for r in rows])),
    total_mean=float(np.mean([r['loss'] for r in rows])),gradient_norm_max=max(r['gradient_norm'] for r in rows),seconds=lr['epoch_seconds'],stream_receipt=stream['receipt']))
   losses[arm].extend([dict(epoch=epoch,**r) for r in rows])
 write(dest/'training_curves.json',curves)
 for name,obj in [('input_proof_digests',proofs),('full_training_losses',losses)]:
  with gzip.open(dest/(name+'.json.gz'),'wt') as f:json.dump(obj,f,separators=(',',':'),allow_nan=False)
 import shutil
 for name in ('manifest.json','submitted_code_receipt.json','initial_receipt.json','tape_receipt.json','preflight.json','fingerprint_independence_audit.json','epoch1_pair_audit.json','training_pair_audit.json','tests.log'):
  if (OUT/name).exists():shutil.copy2(OUT/name,dest/name)
 for arm in ARMS:shutil.copy2(OUT/arm/'training_complete.json',dest/f'{arm}_training_complete.json')
 result=read(OUT/'evaluation/summary.json');assert result['audit_status']=='PASS'
 ed=dest/'evaluation';ed.mkdir(exist_ok=True)
 for name in ('manifest.json','run_receipt.json','summary.json','independent_audit.json','geometry_responses.json','compact_samples.json.gz'):
  shutil.copy2(OUT/'evaluation'/name,ed/name)
 plots(dest,curves,result)
 verdict='PASS_SOURCE_SCREEN' if result['admitted'] else 'NO_GO_SOURCE_SCREEN'
 lines=['# SOH paired-state ablation result','',f'Verdict: {verdict}. Data audits PASS is not method acceptance.','',
 'Both arms:30epochs,6420updates,12840source-frame exposures,same serialized initialization and exact recorded source streams.',
 'Frozen BF16 backbone unchanged;only lambda_pair0vs.1 differs. No Dev/Blind/closed-loop result.',
 '', '| Group | Control XYZ recovery% | Treatment XYZ recovery% | T-C pp [task95%CI] | Control rotation% | Treatment rotation% |', '|---|---:|---:|---|---:|---:|']
 for group in ('generic','style'):
  r=result['recovery'][group]['all'];d=r['xyz']['treatment_minus_control'];lines.append(f"| {group} | {r['xyz']['control']['recovery_pct']:.4f} | {r['xyz']['treatment']['recovery_pct']:.4f} | {d['advantage_pp']:.4f} {d['ci95_pp']} | {r['rotation']['control']['recovery_pct']:.4f} | {r['rotation']['treatment']['recovery_pct']:.4f} |")
 lines.extend(['','Clean mean firstXYZ drift: '+str({a:result['clean'][a]['xyz']['mean'] for a in ARMS}),
  'Gates: '+str(result['gates']),'','Source geometry9tasks/32positions:Clean32 and table/scene64;all invalid/zero responses retained.',
  'Known source styles,training-source Clean and heldout perturbation seeds are not fresh physical states or independent blind evidence.',
  'Flow loss remains off-trajectory velocity surrogate;Frozen reference responses are not expert correctness.',
  'No lambda tuning or checkpoint selection from evaluation. Final epoch30 weights only.',''])
 (dest/'REPORT.md').write_text('\n'.join(lines))
 receipt=dict(verdict=verdict,training_manifest_sha256=sha(OUT/'manifest.json'),evaluation_audit_sha256=result['audit_sha256'],
  code_sha256=sha(__file__),files={str(p.relative_to(dest)):sha(p) for p in dest.rglob('*') if p.is_file() and p.name!='delivery_receipt.json'})
 write(dest/'delivery_receipt.json',receipt);print('PAIR_DELIVERY_COMPLETE',verdict,flush=True)


def plots(dest,curves,result):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
 for arm in ARMS:
  axes[0].plot(range(1,31),[r['base_mean'] for r in curves[arm]],label=arm)
  axes[1].plot(range(1,31),[r['pair_mean'] for r in curves[arm]],label=arm)
 for ax,title in zip(axes,('Shared base objective','Cross-state pair objective (unweighted)')):ax.set(title=title,xlabel='Epoch',ylabel='Mean loss');ax.legend();ax.grid(alpha=.15)
 fig.suptitle('Matched training | do not compare total objectives with different lambda');fig.savefig(dest/'training_curves.png',dpi=150);plt.close(fig)
 fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
 for col,comp in enumerate(('xyz','rotation')):
  for i,group in enumerate(('generic','style')):
   for j,arm in enumerate(ARMS):
    r=result['recovery'][group]['all'][comp][arm];x=i+.2*j;lo,hi=r['recovery_ci95_pct']
    axes[col].vlines(x,lo,hi,color=['#2966aa','#d07025'][j]);axes[col].scatter([x],[r['recovery_pct']],color=['#2966aa','#d07025'][j],label=arm if i==0 else None)
  axes[col].axhline(0,color='gray',linestyle=':');axes[col].set_xticks([.1,1.1],['Generic50','Known styles20']);axes[col].set(title=comp+' first-action recovery',ylabel='Recovery (%)');axes[col].legend()
 for j,arm in enumerate(ARMS):
  r=result['clean'][arm]['xyz'];axes[2].bar([j],[r['mean']],color=['#2966aa','#d07025'][j]);axes[2].scatter([j],[r['p95']],marker='x',color='black')
 axes[2].axhline(.015,color='red',linestyle=':');axes[2].set_xticks([0,1],ARMS);axes[2].set(title='Clean214 XYZ drift | x=p95',ylabel='Command L2')
 fig.suptitle('Source-only offline screen | action distance is not task success');fig.savefig(dest/'source_evaluation.png',dpi=150);plt.close(fig)

if __name__=='__main__':export()
