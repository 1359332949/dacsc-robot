"""One-shot batch-job coordinator; never schedules new work or unlocks test sets."""
import json,os,signal,subprocess,time,traceback
from pathlib import Path
from soh_pair_ablation_v1 import OUT,ARMS,read,write,sha,lock

ROOT=OUT.parents[1];PYTHON='/hy-tmp/smolvla_venv/bin/python'


def alive(arm):
 if not (OUT/arm/'pid').exists():return False
 pid=int((OUT/arm/'pid').read_text());path=Path(f'/proc/{pid}/cmdline')
 if not path.exists():return False
 cmd=path.read_bytes().replace(b'\0',b' ').decode()
 return 'soh_pair_ablation_v1.py train --arm '+arm in cmd


def stop_owned_workers():
 for arm in ARMS:
  if alive(arm):os.kill(int((OUT/arm/'pid').read_text()),signal.SIGTERM)


def call(stage,args):
 write(OUT/'campaign_status.json',dict(status=stage,training_manifest_sha256=sha(OUT/'manifest.json')))
 with (OUT/(stage+'.log')).open('a') as f:subprocess.run([PYTHON,*args],cwd=ROOT,check=True,stdout=f,stderr=subprocess.STDOUT)


def main():
 lock();sealed=read(OUT/'orchestration_code_receipt.json')
 for path,digest in sealed['code_sha256'].items():assert sha(ROOT/path)==digest,path
 assert read(OUT/'preflight.json')['status']==read(OUT/'fingerprint_independence_audit.json')['status']=='PASS'
 checked=set();started=time.monotonic()
 while not all((OUT/a/'training_complete.json').exists() for a in ARMS):
  progress={}
  for arm in ARMS:
   if (OUT/f'failure_train_{arm}.json').exists():raise RuntimeError('Training failure receipt: '+arm)
   if not (OUT/arm/'training_complete.json').exists() and not alive(arm):raise RuntimeError('Worker exited without completion: '+arm)
   path=OUT/arm/'progress.json';progress[arm]=read(path) if path.exists() else dict(status='loading')
  for epoch in range(1,31):
   paths=[OUT/a/f'epoch{epoch}_stream.json' for a in ARMS]
   if epoch not in checked and all(p.exists() for p in paths):
    a,b=map(read,paths)
    if a!=b:raise RuntimeError(f'Source stream mismatch epoch{epoch};stop both')
    checked.add(epoch);print('CAMPAIGN_MATCHED_EPOCH',epoch,flush=True)
  write(OUT/'campaign_status.json',dict(status='TRAINING',progress=progress,matched_epochs=sorted(checked),training_manifest_sha256=sha(OUT/'manifest.json')))
  if time.monotonic()-started>8*3600:raise RuntimeError('Eight-hour technical runtime guard exceeded;no automatic retry')
  time.sleep(15)
 call('matched_audit',['scripts/soh_pair_ablation_v1.py','matched'])
 call('native_evaluation',['scripts/eval_soh_pair_ablation_v1.py','evaluate'])
 call('native_report',['scripts/eval_soh_pair_ablation_v1.py','report'])
 call('export',['scripts/export_soh_pair_ablation_v1.py'])
 result=read(OUT/'evaluation/summary.json')
 write(OUT/'campaign_status.json',dict(status='COMPLETE',source_screen_passed=result['admitted'],
  gates=result['gates'],evaluation_audit_sha256=result['audit_sha256'],report=str(OUT/'delivery/REPORT.md')))
 print('CAMPAIGN_COMPLETE',result['admitted'],flush=True)

if __name__=='__main__':
 try:main()
 except BaseException as ex:
  stop_owned_workers();write(OUT/'campaign_status.json',dict(status='STOPPED_ERROR',error=repr(ex),traceback=traceback.format_exc()))
  raise
