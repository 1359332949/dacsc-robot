"""Finite single-job collector with completion/process-exit race handling."""
import hashlib,json,time,zipfile
from pathlib import Path
from collect_phase4_closeout_once import ROOT,SSH,SCP,run,copy
D='runs/soh_statefix_v1';DEST=ROOT/'docs/data/soh_statefix_v1';ART=ROOT.parent/'remote_artifacts/soh_statefix_v1'
def remote(cmd,timeout=180):return run(SSH+[cmd],timeout=timeout)
if __name__=='__main__':
 deadline=time.monotonic()+12*3600;transport_errors=0
 command="if test -f /hy-tmp/patch-diag/"+D+"/COMPLETE; then echo COMPLETE; elif pgrep -f '^bash scripts/(run|finish)_soh_statefix_v1.sh' >/dev/null; then echo RUNNING; elif test -f /hy-tmp/patch-diag/"+D+"/COMPLETE; then echo COMPLETE; else echo STOPPED; fi"
 while time.monotonic()<deadline:
  status=remote(command)
  if status.returncode:
   transport_errors+=1
   if transport_errors>=6:raise RuntimeError('SSH unavailable repeatedly; preserve server work and retry collector later')
   time.sleep(30);continue
  transport_errors=0;state=status.stdout.strip().splitlines()[-1]
  if state=='COMPLETE':break
  if state=='STOPPED':raise RuntimeError('Statefix driver stopped without COMPLETE; inspect logs; no partial result publication')
  time.sleep(30)
 else:raise TimeoutError('Finite12h collector expired')
 result=remote('source /hy-tmp/libero10_env.sh; /hy-tmp/smolvla_venv/bin/python scripts/audit_soh_statefix_v1.py')
 if result.returncode:raise RuntimeError(result.stdout+result.stderr)
 DEST.mkdir(parents=True,exist_ok=True)
 for f in ('summary.json','manifest.json','preflight.json','independent_audit.json','training_complete.json','source_cache_receipt.json','soh_statefix.json'):copy(D+'/'+f,DEST/f)
 assert json.loads((DEST/'independent_audit.json').read_text())['status']=='PASS'
 copy(D+'/REPORT.md',ROOT/'docs/SOH_STATEFIX_V1.md')
 ART.mkdir(parents=True,exist_ok=True);archive='/hy-tmp/soh_statefix_v1_evidence.tar.gz'
 result=remote('tar -czf '+archive+' -C /hy-tmp/patch-diag '+D,timeout=600)
 if result.returncode:raise RuntimeError(result.stderr)
 result=run(SCP+['root@i-1.gpushare.com:'+archive,str(ART/Path(archive).name)],timeout=1800)
 if result.returncode:raise RuntimeError(result.stderr)
 (DEST/'evidence_receipt.json').write_text(json.dumps(dict(archive=Path(archive).name,sha256=hashlib.sha256((ART/Path(archive).name).read_bytes()).hexdigest()),indent=2)+'\n')
 bundle=DEST/'SOH_statefix_reports_v1.zip'
 with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
  for p in sorted(DEST.glob('*.json')):z.write(p,str(p.relative_to(ROOT)))
  for name in ('docs/SOH_STATEFIX_V1.md','docs/SOH_STATEFIX_PROTOCOL_V1.md','scripts/phase4_soh_train.py','scripts/phase4_soh_statefix.py'):
   z.write(ROOT/name,name)
 assert bundle.stat().st_size<1_000_000
 with zipfile.ZipFile(bundle) as z:assert z.testzip() is None
 assert run(['git','branch','--show-current']).stdout.strip()=='fix/patch-freshness-v1'
 for cmd in (['git','add','--','docs/SOH_STATEFIX_V1.md','docs/data/soh_statefix_v1'],['git','commit','-m','Report audited SOH state-normalization retraining comparison'],['git','-c','core.sshCommand=ssh -i '+str(Path.home()/'.ssh/id_ed25519_macmini_codex')+' -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=15','push','origin','HEAD']):
  result=run(cmd,timeout=120)
  if result.returncode:raise RuntimeError(result.stdout+result.stderr)
 (ART/'PUBLISHED').write_text(run(['git','rev-parse','HEAD']).stdout)
 print('STATEFIX_COLLECTED_AND_PUSHED',bundle,flush=True)
