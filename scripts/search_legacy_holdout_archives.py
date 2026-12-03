"""Bounded read-only lookup of missing legacy provenance in retained archives."""
import hashlib,io,json,tarfile,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT.parent/'remote_artifacts/repository_import_29829e4'
OUT=ROOT/'docs/data/soh_object_heldout_v1';WANTED={'c78729ac5c2ed5bfbf75f361f9dade13558391678aa974a2835a18240f3a27f5','33911bc08cfb8ab02487bef6c80b3eb412087d0c0a4898e319abc3f72748273a'}
records=[];matches=[];checked=0;skipped=[]
def inspect(data,name):
 global checked
 checked+=1;h=hashlib.sha256(data).hexdigest()
 if h in WANTED:
  suffix='.json' if name.endswith('.json') else '.py';p=OUT/('recovered_'+h+suffix);assert not p.exists();p.write_bytes(data);matches.append(dict(member=name,sha256=h,recovered_file=str(p.relative_to(ROOT))))
def scan_tar(tf,prefix,depth=0):
 for m in tf:
  if not m.isfile():continue
  name=prefix+'!'+m.name
  if m.name.endswith(('.json','.py')) and m.size<=2_000_000:inspect(tf.extractfile(m).read(),name)
  elif depth<1 and m.name.endswith(('.tar.gz','.tgz','.tar.xz')):
   if m.size>25_000_000:skipped.append(dict(member=name,reason='nested archive exceeds25MB bound'));continue
   payload=tf.extractfile(m).read()
   with tarfile.open(fileobj=io.BytesIO(payload),mode='r:*') as sub:scan_tar(sub,name,depth+1)
for p in (BASE/'dacsc-robot-lite.zip',BASE/'legacy-evidence.tar.gz'):
 records.append(dict(file=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
 if p.suffix=='.zip':
  with zipfile.ZipFile(p) as z:
   for member in z.infolist():
    if member.filename.endswith(('.json','.py')) and member.file_size<=2_000_000:inspect(z.read(member),str(p)+'!'+member.filename)
 else:
  with tarfile.open(p,'r:*') as tf:scan_tar(tf,str(p))
r=dict(archives=records,metadata_members_checked=checked,matches=matches,unrecovered_hashes=sorted(WANTED-{m['sha256'] for m in matches}),skipped_nested=skipped,scope='Read-only JSON/Python identity search;no archive instructions executed,no images or numerical feature arrays inspected',code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
p=OUT/'archive_search_receipt.json';assert not p.exists();p.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
