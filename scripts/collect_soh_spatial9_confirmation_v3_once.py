"""Finite collection of the qualified Spatial9 confirmation,not an automation."""
import json,time,zipfile
from pathlib import Path
from collect_phase4_closeout_once import ROOT,SSH,run,copy
D='runs/soh_spatial9_confirmation_v3';DEST=ROOT/'docs/data/soh_spatial9_confirmation_v3';ART=ROOT.parent/'remote_artifacts/soh_spatial9_confirmation_v3'
def checked(args,timeout=180):
 r=run(args,timeout=timeout)
 if r.returncode:raise RuntimeError(r.stdout+r.stderr)
 return r
if __name__=='__main__':
 deadline=time.monotonic()+12*3600;errors=0
 while time.monotonic()<deadline:
  cmd='cd /hy-tmp/patch-diag; if test -f '+D+'/COMPLETE; then echo COMPLETE; elif test -f '+D+'/FAILED; then echo FAILED; elif pgrep -f "^bash scripts/run_soh_spatial9_confirmation_v3.sh" >/dev/null; then echo RUNNING; elif test -f '+D+'/COMPLETE; then echo COMPLETE; else echo STOPPED; fi'
  r=run(SSH+[cmd],timeout=45)
  if r.returncode:
   errors+=1
   if errors>=6:raise RuntimeError(r.stderr)
   time.sleep(30);continue
  errors=0;state=r.stdout.strip().splitlines()[-1]
  if state=='COMPLETE':break
  if state in ('FAILED','STOPPED'):raise RuntimeError('Confirmation driver '+state+';no partial success-rate publication;server evidence retained')
  time.sleep(30)
 else:raise TimeoutError('Finite12h collector expired;server evidence retained')
 checked(SSH+['source /hy-tmp/libero10_env.sh; cd /hy-tmp/patch-diag; /hy-tmp/smolvla_venv/bin/python scripts/audit_soh_spatial9_confirmation_v3.py'])
 for f in ('manifest.json','summary.json','preflight.json','independent_audit.json'):copy(D+'/'+f,DEST/f)
 copy(D+'/REPORT.md',ROOT/'docs/SOH_SPATIAL9_CONFIRMATION_V3.md')
 s=json.loads((DEST/'summary.json').read_text());assert s['audit_status']=='PASS' and s['historical_zero_exposure_audit_status']=='FAIL' and not s['zero_historical_exposure_claim'] and s['pairs']==135 and s['episodes']==270
 assert checked(['git','branch','--show-current']).stdout.strip()=='fix/patch-freshness-v1'
 checked(['git','add','--','docs/SOH_SPATIAL9_CONFIRMATION_V3.md',str(DEST.relative_to(ROOT))]);checked(['git','commit','-m','Report qualified Spatial9 paired confirmation with explicit legacy-source limitation'])
 ART.mkdir(parents=True,exist_ok=True)
 checked(['python3','scripts/package_review_bundle.py','--profile','reports','--ref','HEAD','--out',str(ART/'soh_spatial9_confirmation_reports.zip'),'--max-mib','1'])
 checked(['python3','scripts/package_review_bundle.py','--profile','review','--ref','HEAD','--out',str(ART/'soh_spatial9_confirmation_review.zip'),'--max-mib','5'])
 for attempt in range(3):
  r=run(['git','-c','core.sshCommand=ssh -i '+str(Path.home()/'.ssh/id_ed25519_macmini_codex')+' -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=15','push','origin','HEAD'],timeout=120)
  if r.returncode==0:break
  if attempt==2:raise RuntimeError(r.stderr)
  time.sleep(20)
 (ART/'REPORTS_PUBLISHED').write_text(checked(['git','rev-parse','HEAD']).stdout)
 print('REPORTS_PUSHED',str(ART),flush=True)
 # Preserve full run evidence separately;never include it in the review bundle.
 archive='/hy-tmp/soh_spatial9_confirmation_v3_evidence.tar.gz'
 checked(SSH+['tar -czf '+archive+' -C /hy-tmp/patch-diag '+D],timeout=600)
 from collect_phase4_closeout_once import SCP
 checked(SCP+['root@i-1.gpushare.com:'+archive,str(ART/Path(archive).name)],timeout=1800)
 print('FULL_EVIDENCE_COLLECTED',flush=True)
