"""Finite collector for this one baseline job; no recurring automation."""
import hashlib,json,subprocess,time,zipfile
from pathlib import Path
from collect_phase4_closeout_once import ROOT,SSH,SCP,run,copy
D='runs/smolvla_actmad_v1';DEST=ROOT/'docs/data/smolvla_actmad_v1';ART=ROOT.parent/'remote_artifacts/smolvla_actmad_v1'
def remote(cmd):return run(SSH+[cmd],timeout=180)
if __name__=='__main__':
 deadline=time.monotonic()+8*3600
 while time.monotonic()<deadline:
  if remote('test -f /hy-tmp/patch-diag/'+D+'/COMPLETE').returncode==0:break
  if remote("pgrep -f '^bash scripts/run_smolvla_actmad_v1.sh' >/dev/null").returncode!=0:
   # COMPLETE may appear between the first probe and process-exit check.
   if remote('test -f /hy-tmp/patch-diag/'+D+'/COMPLETE').returncode==0:break
   raise RuntimeError('Baseline driver stopped; inspect logs, do not publish incomplete data')
  time.sleep(30)
 else:raise TimeoutError('Finite baseline collector expired')
 r=remote('source /hy-tmp/libero10_env.sh; /hy-tmp/smolvla_venv/bin/python scripts/audit_smolvla_actmad_v1.py')
 if r.returncode:raise RuntimeError(r.stdout+r.stderr)
 for f in ('summary.json','manifest.json','preflight.json','latency.json','independent_audit.json'):copy(D+'/'+f,DEST/f)
 copy(D+'/REPORT.md',ROOT/'docs/SMOLVLA_ACTMAD_BASELINE_V1.md')
 s=json.loads((DEST/'summary.json').read_text());audit=json.loads((DEST/'independent_audit.json').read_text());assert audit['status']=='PASS'
 report=ROOT/'docs/SMOLVLA_ACTMAD_BASELINE_V1.md'
 lines=['','| arm | median replan ms | relative | peak allocated MiB |','|---|---:|---:|---:|']
 for a,r in s['latency']['summary'].items():lines.append(f"| {a} | {r['median_ms']:.3f} | {r['relative']:.4f} | {r['peak_mib']:.3f} |")
 report.write_text(report.read_text()+'\n'.join(lines)+'\n\nRaw audit: '+json.dumps(audit)+'\n')
 ART.mkdir(parents=True,exist_ok=True);archive='/hy-tmp/smolvla_actmad_v1_evidence.tar.gz'
 r=remote('tar -czf '+archive+' -C /hy-tmp/patch-diag '+D)
 if r.returncode:raise RuntimeError(r.stderr)
 r=run(SCP+['root@i-1.gpushare.com:'+archive,str(ART/Path(archive).name)],timeout=300)
 if r.returncode:raise RuntimeError(r.stderr)
 (DEST/'evidence_receipt.json').write_text(json.dumps(dict(archive=Path(archive).name,sha256=hashlib.sha256((ART/Path(archive).name).read_bytes()).hexdigest()),indent=2)+'\n')
 package=DEST/'SmolVLA_ActMAD_reports_v1.zip'
 with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
  for p in sorted(DEST.glob('*.json')):z.write(p,str(p.relative_to(ROOT)))
  for p in (ROOT/'docs/SMOLVLA_ACTMAD_BASELINE_V1.md',ROOT/'docs/SMOLVLA_ACTMAD_PROTOCOL_V1.md'):z.write(p,str(p.relative_to(ROOT)))
 assert package.stat().st_size<1_000_000
 assert run(['git','branch','--show-current']).stdout.strip()=='fix/patch-freshness-v1'
 for cmd in (['git','add','--','docs/SMOLVLA_ACTMAD_BASELINE_V1.md','docs/data/smolvla_actmad_v1'],['git','commit','-m','Report contemporary SmolVLA LN-only ActMAD-inspired control with audited evidence'],['git','-c','core.sshCommand=ssh -i '+str(Path.home()/'.ssh/id_ed25519_macmini_codex')+' -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=15','push','origin','HEAD']):
  r=run(cmd,timeout=120)
  if r.returncode:raise RuntimeError(r.stdout+r.stderr)
 (ART/'PUBLISHED').write_text(run(['git','rev-parse','HEAD']).stdout)
 print('BASELINE_COLLECTED_AND_PUSHED',package,flush=True)
