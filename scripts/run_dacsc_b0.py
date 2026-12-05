"""One B0 process chain: seal plan, fully cache, then train. Never launch further stages."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path('/hy-tmp/patch-diag')
OUT=ROOT/'runs/dacsc_b0_v1'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=OUT/'supervisor.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        for stage in ('prepare','cache','train'):
            print('B0_SUPERVISOR_STAGE',stage,flush=True)
            with (OUT/f'{stage}.log').open('x') as log:
                result=subprocess.run([sys.executable,str(ROOT/'scripts/train_dacsc_b0.py'),stage],cwd=ROOT,
                    stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                failure=dict(status='FAILED_NO_AUTOMATIC_RETRY',stage=stage,exit_code=result.returncode,
                    time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),log=str(OUT/f'{stage}.log'))
                (OUT/'failure.json').write_text(json.dumps(failure,indent=2)+'\n')
                print(json.dumps(failure),flush=True);return result.returncode
        print('B0_PIPELINE_FINISHED_TRAINING_ONLY_NOT_EVALUATED',flush=True)
        return 0
    finally:
        lock.unlink()


if __name__=='__main__':sys.exit(main())
