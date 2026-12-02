import sys,json,hashlib
from pathlib import Path
from unittest.mock import patch
import torch
sys.path.insert(0,'/hy-tmp/patch-diag/scripts')
import phase4_soh_statefix as sf
import phase4_soh_train as tr
root=Path('/hy-tmp/patch-diag');out=root/'runs/soh_salience_replay_diagnostic_v1';out.mkdir(exist_ok=True)
sf.OUT=out;sf.NEW=out/'unused.pt';sf.prepare=lambda:None
initial={};cls=tr.SOHModuleV2
class Recorded(cls):
 def __init__(self,*a,**kw):
  super().__init__(*a,**kw);initial['sha256']=hashlib.sha256(b''.join(p.detach().cpu().contiguous().numpy().tobytes() for p in self.parameters())).hexdigest()
class Done(Exception):pass
orig_save=torch.save
def save(obj,path,*a,**kw):
 if isinstance(obj,dict) and obj.get('epoch')==1:
  archived=torch.load(root/'runs/soh_statefix_v1/soh_statefix_epoch1.pt',map_location='cpu',weights_only=False)
  diffs={k:float((v.cpu().float()-archived['state_dict'][k].cpu().float()).abs().max()) if v.numel() else 0.0 for k,v in obj['state_dict'].items()}
  orig_save(obj,out/'replayed_epoch1.pt')
  result=dict(initial=initial,exact=all(v==0 for v in diffs.values()),max_abs_differences=diffs)
  (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True);raise Done()
 return orig_save(obj,path,*a,**kw)
# Use the original cached collector, including its native-input checks.
(out/'source_cache').symlink_to(root/'runs/soh_statefix_v1/source_cache',target_is_directory=True) if not (out/'source_cache').exists() else None
# Do not rewrite historical per-task receipt files during the diagnostic.
orig_write=sf.write
sf.write=lambda p,v:None if str(p).startswith(str(out/'source_cache')+'/') else orig_write(p,v)
torch.set_num_threads(1)
with patch.object(tr,'SOHModuleV2',Recorded),patch.object(torch,'save',save):
 try:sf.training()
 except Done:pass
