"""Correct only the diagnostic figure coordinate system, never action scores.

Native SmolVLA rotates raw LIBERO pixels180deg before patch encoding. Plot the
preselected omega maps on those prepared pixels. Retain the original incorrectly
oriented draft figures as failure evidence. No model inference or suite.step.
"""
import hashlib,json,shutil
from pathlib import Path
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from roboeval.policies.smolvla import SmolVLAPolicy
import phase3_smolvla_unified_diag as diag

OUT=Path('/hy-tmp/patch-diag/runs/prism_stage1_v1')
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    m=read(OUT/'manifest.json');summary=read(OUT/'summary.json')
    assert summary['audit_status']=='PASS'
    correction=dict(reason='Native actor._prep_image rotates raw LIBERO pixels180deg; plot masks in native prepared-image coordinates. Actions and weights unchanged.',
                    script_sha256=sha(Path(__file__)),cases={},action_summary_sha256_before=sha(OUT/'summary.json'),no_policy_inference=True)
    for case_id in m['plots']:
        c=next(c for c in m['cases'] if c['id']==case_id)
        assert c['group']=='Background' and c['init_index']==1
        maps=torch.load(OUT/(case_id+'_omega.pt'),map_location='cpu',weights_only=True)
        suite,_,obs=diag.base.setup(c)
        try:
            old=read(diag.OLD/'pairs'/(case_id+'_frozen.json'))
            assert diag.base.snapshot(suite,obs)==old['observed_start']
            path=OUT/(case_id+'_omega.png');draft=OUT/'attempts/raw_orientation_plot'/path.name
            draft.parent.mkdir(parents=True,exist_ok=True)
            if not draft.exists():shutil.copy2(path,draft)
            fig,axes=plt.subplots(1,2,figsize=(9,4))
            for v,key in enumerate(diag.base.KEYS):
                im=SmolVLAPolicy._prep_image(obs[key])
                assert (im==obs[key][::-1,::-1]).all()
                ax=axes[v];ax.imshow(im)
                image=ax.imshow(maps[v].numpy().reshape(32,32),extent=(-.5,255.5,255.5,-.5),
                    interpolation='nearest',cmap='magma',vmin=0,vmax=1,alpha=.65)
                ax.set_title(('agentview','wrist')[v]+' (native orientation)');ax.axis('off')
            fig.colorbar(image,ax=list(axes),label='omega (not segmentation truth)',fraction=.025)
            fig.suptitle(case_id);fig.savefig(path,dpi=140,bbox_inches='tight');plt.close(fig)
            correction['cases'][case_id]=dict(original_draft_sha256=sha(draft),corrected_png_sha256=sha(path),
                omega_sha256=sha(OUT/(case_id+'_omega.pt')),historical_pixels_exact=True)
        finally:suite.close()
    assert sha(OUT/'summary.json')==correction['action_summary_sha256_before']
    diag.write(OUT/'figure_coordinate_audit.json',correction)
    print('FIGURE_COORDINATE_AUDIT_PASS',flush=True)

if __name__=='__main__':main()
