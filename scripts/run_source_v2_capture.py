"""Four bounded source capture workers plus audit; no training dispatch."""
import fcntl
import subprocess
import sys
import time
from capture_bridge_source_v2 import OUT,ROOT,lock,read,write,sha


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'capture.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        lock();pilot=read(OUT/'pilot.json');assert pilot['status']=='PASS'
        start=time.monotonic();children=[];logs=[]
        try:
            for shard in range(4):
                log=(OUT/f'worker{shard}.log').open('a');logs.append(log)
                proc=subprocess.Popen([sys.executable,'-u','scripts/capture_bridge_source_v2.py','worker',
                    '--shard',str(shard),'--workers','4'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                children.append(proc)
            while True:
                status=[p.poll() for p in children]
                completed=sorted(int(p.parent.name[4:]) for p in (OUT/'tasks').glob('task*/receipt.json'))
                write(OUT/'capture_status.json',dict(status='RUNNING',stage='source_capture',tasks_completed=completed,
                    worker_exit_codes=status,worker_pids=[p.pid for p in children],seconds=time.monotonic()-start))
                if any(code not in (None,0) for code in status):
                    for p in children:
                        if p.poll() is None:p.terminate()
                    for p in children:p.wait()
                    write(OUT/'capture_status.json',dict(status='STOPPED',stage='source_capture',worker_exit_codes=[p.returncode for p in children],
                        tasks_completed=completed,seconds=time.monotonic()-start))
                    raise SystemExit('source worker failed; partial evidence retained')
                if all(code==0 for code in status):break
                time.sleep(5)
            with (OUT/'audit.log').open('a') as log:
                rc=subprocess.call([sys.executable,'scripts/capture_bridge_source_v2.py','audit'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            if rc:
                write(OUT/'capture_status.json',dict(status='STOPPED',stage='data_audit',returncode=rc));raise SystemExit(rc)
            write(OUT/'capture_status.json',dict(status='COMPLETE',stage='data_audit',seconds=time.monotonic()-start,
                data_audit_sha256=sha(OUT/'data_audit.json'),no_training_started=True))
        finally:
            for p in children:
                if p.poll() is None:p.terminate();p.wait()
            for log in logs:log.close()


if __name__=='__main__':main()
