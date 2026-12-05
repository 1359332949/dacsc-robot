"""Bounded Stage0 campaign; stop on failure; never starts training."""
import subprocess
import sys
import time
from probe_bridge_stage0 import OUT, ROOT, write, sha


def main():
    stages=[('tests',['-m','unittest','discover','-s','tests','-p','test_bridge_stage0.py','-v']),
            ('seal',['scripts/probe_bridge_stage0.py','seal']),
            ('capture',['scripts/probe_bridge_stage0.py','capture']),
            ('fit',['scripts/probe_bridge_stage0.py','fit']),
            ('evaluate',['scripts/probe_bridge_stage0.py','evaluate']),
            ('report',['scripts/report_bridge_stage0.py'])]
    OUT.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    for name,command in stages:
        write(OUT/'campaign_status.json',dict(status='RUNNING',stage=name,seconds=time.monotonic()-start))
        with (OUT/f'{name}.log').open('a') as stream:
            result=subprocess.run([sys.executable,*command],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:
            write(OUT/'campaign_status.json',dict(status='STOPPED',stage=name,returncode=result.returncode,
                seconds=time.monotonic()-start,log=str(OUT/f'{name}.log')))
            raise SystemExit(result.returncode)
    write(OUT/'campaign_status.json',dict(status='COMPLETE',stage='report',seconds=time.monotonic()-start,
        summary_sha256=sha(OUT/'summary.json'),no_automatic_training=True))


if __name__=='__main__':main()
