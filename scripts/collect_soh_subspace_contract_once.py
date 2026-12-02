"""One finite collector; publish small reports before full evidence transfer."""
import hashlib,json,time,zipfile
from pathlib import Path
from collect_phase4_closeout_once import ROOT,SSH,SCP,run,copy
D='runs/soh_subspace_contract_v1';DEST=ROOT/'docs/data/soh_subspace_contract_v1';ART=ROOT.parent/'remote_artifacts/soh_subspace_contract_v1'
def remote(cmd,timeout=180):return run(SSH+[cmd],timeout=timeout)
def publish(message):
 assert run(['git','branch','--show-current']).stdout.strip()=='fix/patch-freshness-v1'
 for cmd in (['git','add','--','docs/SOH_SUBSPACE_CONTRACT_V1.md',str(DEST.relative_to(ROOT))],['git','commit','-m',message],['git','-c','core.sshCommand=ssh -i '+str(Path.home()/'.ssh/id_ed25519_macmini_codex')+' -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=15','push','origin','HEAD']):
  r=run(cmd,timeout=120)
  if r.returncode:raise RuntimeError(r.stdout+r.stderr)
def bundle():
 out=DEST/'SOH_subspace_contract_reports_v1.zip'
 with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
  for p in sorted(DEST.rglob('*.json')):z.write(p,str(p.relative_to(ROOT)))
  for f in ('docs/SOH_SUBSPACE_CONTRACT_V1.md','docs/SOH_SUBSPACE_CONTRACT_PROTOCOL_V1.md','scripts/phase4_soh_subspace.py','scripts/phase4_soh_subspace_contract.py'):z.write(ROOT/f,f)
 assert out.stat().st_size<1_000_000
 with zipfile.ZipFile(out) as z:assert z.testzip() is None
 return out
if __name__=='__main__':
 deadline=time.monotonic()+12*3600;errors=0
 cmd="if test -f /hy-tmp/patch-diag/"+D+"/COMPLETE; then echo COMPLETE; elif pgrep -f '^bash scripts/run_soh_subspace_contract_v1.sh' >/dev/null; then echo RUNNING; elif test -f /hy-tmp/patch-diag/"+D+"/COMPLETE; then echo COMPLETE; else echo STOPPED; fi"
 while time.monotonic()<deadline:
  r=remote(cmd)
  if r.returncode:
   errors+=1
   if errors>=6:raise RuntimeError('SSH repeatedly unavailable;server artifacts retained')
   time.sleep(30);continue
  errors=0;state=r.stdout.strip().splitlines()[-1]
  if state=='COMPLETE':break
  if state=='STOPPED':raise RuntimeError('Subspace driver stopped before COMPLETE;no partial scoring publication')
  time.sleep(30)
 else:raise TimeoutError('Finite12h collector expired')
 r=remote('source /hy-tmp/libero10_env.sh; /hy-tmp/smolvla_venv/bin/python scripts/audit_soh_subspace_contract.py')
 if r.returncode:raise RuntimeError(r.stdout+r.stderr)
 for f in ('manifest.json','summary.json','preflight.json','input_preflight.json','bases_receipt.json','training_pair_audit.json','independent_audit.json'):copy(D+'/'+f,DEST/f)
 for arm in ('raw_basis','normalized_basis'):
  for f in ('training_complete.json','initial_parameters.json','soh.json'):copy(D+'/'+arm+'/'+f,DEST/arm/f)
 copy(D+'/REPORT.md',ROOT/'docs/SOH_SUBSPACE_CONTRACT_V1.md')
 assert json.loads((DEST/'independent_audit.json').read_text())['status']=='PASS'
 out=bundle();publish('Report audited matched-cache raw versus normalized SOH subspace comparison')
 ART.mkdir(parents=True,exist_ok=True);(ART/'REPORTS_PUBLISHED').write_text(run(['git','rev-parse','HEAD']).stdout)
 print('REPORTS_PUBLISHED',out,flush=True)
 archive='/hy-tmp/soh_subspace_contract_v1_evidence.tar.gz'
 r=remote('tar -czf '+archive+' -C /hy-tmp/patch-diag '+D,timeout=600)
 if r.returncode:raise RuntimeError(r.stderr)
 r=run(SCP+['root@i-1.gpushare.com:'+archive,str(ART/Path(archive).name)],timeout=1800)
 if r.returncode:raise RuntimeError(r.stderr)
 (DEST/'evidence_receipt.json').write_text(json.dumps(dict(archive=Path(archive).name,sha256=hashlib.sha256((ART/Path(archive).name).read_bytes()).hexdigest(),source_cache='Shared214inputs retained in previous soh_statefix_v1 evidence archive;see manifest per-task SHA256'),indent=2)+'\n')
 bundle();publish('Retain full paired-subspace evidence archive receipt')
 (ART/'PUBLISHED').write_text(run(['git','rev-parse','HEAD']).stdout)
 print('ALL_EVIDENCE_COLLECTED',flush=True)
