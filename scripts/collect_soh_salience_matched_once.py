"""One finite collector for the matched repair; preserves failed-v1 evidence."""
import json,time,zipfile
from pathlib import Path
from collect_phase4_closeout_once import ROOT,SSH,run,copy
D='runs/soh_salience_matched_v2';DEST=ROOT/'docs/data/soh_salience_matched_v2'
def checked(args,timeout=180):
 r=run(args,timeout=timeout)
 if r.returncode:raise RuntimeError(r.stdout+r.stderr)
 return r
if __name__=='__main__':
 deadline=time.monotonic()+12*3600;errors=0
 while time.monotonic()<deadline:
  cmd='cd /hy-tmp/patch-diag; if test -f '+D+'/COMPLETE; then echo COMPLETE; elif test -f '+D+'/FAILED; then echo FAILED; elif pgrep -f "^bash scripts/run_soh_salience_matched_v2.sh" >/dev/null; then echo RUNNING; elif test -f '+D+'/COMPLETE; then echo COMPLETE; else echo STOPPED; fi'
  r=run(SSH+[cmd],timeout=45)
  if r.returncode:
   errors+=1
   if errors>=6:raise RuntimeError(r.stderr)
   time.sleep(30);continue
  errors=0;state=r.stdout.strip().splitlines()[-1]
  if state=='COMPLETE':break
  if state in ('FAILED','STOPPED'):raise RuntimeError('Matched salience driver '+state+';inspect server logs;no partial score publication')
  time.sleep(30)
 else:raise TimeoutError('Finite collector expired;server evidence retained')
 checked(SSH+['source /hy-tmp/libero10_env.sh; cd /hy-tmp/patch-diag; /hy-tmp/smolvla_venv/bin/python scripts/audit_soh_salience_matched.py'])
 for f in ('manifest.json','summary.json','preflight.json','uniform_weight_test.json','initial_receipt.json','training_pair_audit.json','independent_audit.json'):copy(D+'/'+f,DEST/f)
 for arm in ('matched_unweighted','salience_soh'):
  for f in ('initial_parameters.json','training_complete.json','soh.json','epoch1_stream.json','epoch30_stream.json'):copy(D+'/'+arm+'/'+f,DEST/arm/f)
 copy(D+'/REPORT.md',ROOT/'docs/SOH_SALIENCE_MATCHED_V2.md')
 assert json.loads((DEST/'independent_audit.json').read_text())['status']=='PASS'
 bundle=DEST/'SOH_salience_matched_reports_v2.zip'
 with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
  for p in sorted(DEST.rglob('*.json')):z.write(p,str(p.relative_to(ROOT)))
  for f in ('docs/SOH_SALIENCE_MATCHED_V2.md','docs/SOH_SALIENCE_MATCHED_PROTOCOL_V2.md','docs/SOH_SALIENCE_V1.md','scripts/phase4_soh_salience_matched.py','scripts/audit_soh_salience_matched.py','scripts/run_soh_salience_matched_v2.sh','scripts/phase4_soh_salience.py'):z.write(ROOT/f,f)
 assert bundle.stat().st_size<1_000_000
 with zipfile.ZipFile(bundle) as z:assert z.testzip() is None
 assert checked(['git','branch','--show-current']).stdout.strip()=='fix/patch-freshness-v1'
 checked(['git','add','--','docs/SOH_SALIENCE_MATCHED_V2.md',str(DEST.relative_to(ROOT))])
 checked(['git','commit','-m','Report audited matched fresh salience controls with historical reference'])
 for attempt in range(3):
  r=run(['git','-c','core.sshCommand=ssh -i '+str(Path.home()/'.ssh/id_ed25519_macmini_codex')+' -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=15','push','origin','HEAD'],timeout=120)
  if r.returncode==0:break
  if attempt==2:raise RuntimeError(r.stderr)
  time.sleep(20)
 print('REPORTS_PUSHED',bundle,flush=True)
