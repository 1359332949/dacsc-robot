"""One finite collector for the authorized campaign, not a recurring scheduler.

Copies only named experiment outputs; commits only named report files on the
expected branch. Never executes content received from the server.
"""
import hashlib,json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
ART=ROOT.parent/'remote_artifacts/phase4_closeout_20261201'
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-i',str(Path.home()/'.ssh/id_ed25519_macmini_codex'),'-p','28287','root@i-1.gpushare.com']
SCP=['scp','-q','-o','BatchMode=yes','-o','ConnectTimeout=15','-i',str(Path.home()/'.ssh/id_ed25519_macmini_codex'),'-P','28287']
REMOTE='/hy-tmp/patch-diag/'
STEPS=[('safety','runs/phase4_closeout_20261201/safety','PHASE4_SOH_SPATIAL_COMPLETE.md'),
       ('beta','runs/phase4_closeout_20261201/beta','PHASE4_SOH_BETA_CLOSEDLOOP.md'),
       ('object','runs/phase4_object_transfer_20261201','PHASE4_SOH_OBJECT_TRANSFER.md')]

def run(args,**kw):return subprocess.run(args,cwd=ROOT,text=True,capture_output=True,timeout=kw.pop('timeout',60),**kw)
def probe(cmd):
    r=run(SSH+[cmd]);return r.returncode==0

def copy(remote,local):
    local.parent.mkdir(parents=True,exist_ok=True)
    r=run(SCP+['root@i-1.gpushare.com:'+REMOTE+remote,str(local)],timeout=180)
    if r.returncode:raise RuntimeError(r.stderr)

def collect(name,d,doc):
    dest=ROOT/'docs/data/phase4_closeout_20261201'/name;dest.mkdir(parents=True,exist_ok=True)
    if name=='object' and probe(f'test -f {REMOTE+d}/STOPPED_WEAK_BASELINE'):
        copy(d+'/baseline_gate.json',dest/'baseline_gate.json');r=json.loads((dest/'baseline_gate.json').read_text())
        (ROOT/'docs'/doc).write_text('# SOH Object transfer: baseline gate\n\nSource init0 native Frozen Clean: '+str(r['source_clean'])+'/10.\n\nThe fixed pre-evaluation minimum7/10 was not met; no shifted evaluation or parameter tuning was performed.\n')
        copy(d+'/manifest.json',dest/'manifest.json')
    else:
        copy(d+'/summary.json',dest/'summary.json')
        copy(d+('/PHASE4_LIBERO10_TRANSFER.md' if name=='object' else '/REPORT.md'),ROOT/'docs'/doc)
        if name=='object':
            for f in ('baseline_gate.json','manifest.json','calibration_audit.json','preflight.json','independent_audit.json'):
                copy(d+'/'+f,dest/f)
    archive='/hy-tmp/phase4_closeout_'+name+'_20261201.tar.gz'
    r=run(SSH+[f'tar -czf {archive} -C {REMOTE} {d}'],timeout=180)
    if r.returncode:raise RuntimeError(r.stderr)
    ART.mkdir(parents=True,exist_ok=True)
    r=run(SCP+['root@i-1.gpushare.com:'+archive,str(ART/Path(archive).name)],timeout=300)
    if r.returncode:raise RuntimeError(r.stderr)
    receipt=dict(stage=name,archive=Path(archive).name,sha256=hashlib.sha256((ART/Path(archive).name).read_bytes()).hexdigest())
    (dest/'evidence_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    branch=run(['git','branch','--show-current']).stdout.strip()
    if branch!='fix/patch-freshness-v1':raise RuntimeError('Branch changed; preserve outputs without committing')
    paths=['docs/'+doc,str(dest.relative_to(ROOT))]
    for args in (['git','add','--',*paths],['git','commit','-m',f'Report frozen SOH closeout {name} with raw evidence receipt']):
        r=run(args)
        if r.returncode and not ('nothing to commit' in r.stdout):raise RuntimeError(r.stdout+r.stderr)
    for attempt in range(3):
        r=run(['git','-c','core.sshCommand=ssh -i '+str(Path.home()/'.ssh/id_ed25519_macmini_codex')+' -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=15','push','origin','HEAD'],timeout=90)
        if not r.returncode:break
        if attempt==2:raise RuntimeError(r.stderr)
        time.sleep(30)
    print('COLLECTED_AND_PUSHED',name,receipt,flush=True)
    (ART/(name+'_PUBLISHED')).write_text(run(['git','rev-parse','HEAD']).stdout)

if __name__=='__main__':
    ART.mkdir(parents=True,exist_ok=True);deadline=time.monotonic()+12*3600
    for name,d,doc in STEPS:
        if (ART/(name+'_PUBLISHED')).exists():continue
        while time.monotonic()<deadline:
            ready=probe(f'test -f {REMOTE+d}/COMPLETE'+(f' -o -f {REMOTE+d}/STOPPED_WEAK_BASELINE' if name=='object' else ''))
            if ready:collect(name,d,doc);break
            alive=probe("pgrep -f '^bash scripts/run_phase4_closeout_campaign_4workers.sh' >/dev/null")
            if not alive:
                raise RuntimeError('Campaign driver stopped before stage completion; inspect server logs, do not fabricate results')
            time.sleep(30)
        else:raise TimeoutError('Finite12h collector expired; experiment files retained')
    (ART/'COLLECTOR_COMPLETE').write_text(time.strftime('%Y-%m-%dT%H:%M:%S%z')+'\n')
