"""Post-screen descriptive tail check; adds no acceptance gate or model execution."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path('/hy-tmp/patch-diag');OUT=ROOT/'runs/dacsc_bridge_stage0_v1'


def main():
    def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    manifest=json.loads((OUT/'manifest.json').read_text());rows=[]
    assert json.loads((OUT/'campaign_status.json').read_text())['status']=='COMPLETE'
    for item in manifest['selected']:
        if item['category']!='clean':continue
        parent=ROOT/'runs/soh_pair_ablation_v1/evaluation/actions'/f"{item['id']}.npz"
        candidate=OUT/'evaluation'/f"post_loto_mean_{item['id']}.npz"
        assert sha(parent)==item['action_file_sha256']
        receipt=json.loads(candidate.with_suffix('.json').read_text());assert sha(candidate)==receipt['action_sha256']
        with np.load(parent,allow_pickle=False) as z:a=z['frozen'].copy()
        with np.load(candidate,allow_pickle=False) as z:b=z['action'].copy()
        d=np.abs(a[:,6].astype(float)-b[:,6].astype(float));sign=(a[:,6]*b[:,6]<0)
        rows.append(dict(task=item['task'],id=item['id'],first_abs_difference=float(d[0]),
            first_sign_change=bool(sign[0]),full50_sign_changes=int(sign.sum()),full50_abs_max=float(d.max())))
    assert len(rows)==214
    result=dict(scope='posthoc descriptive gripper tail check only;not additional gate or closed-loop harm',
        script_sha256=sha(__file__),manifest_sha256=sha(OUT/'manifest.json'),n=214,
        first_abs_difference_mean=float(np.mean([r['first_abs_difference'] for r in rows])),
        first_abs_difference_max=max(r['first_abs_difference'] for r in rows),
        first_sign_change_count=sum(r['first_sign_change'] for r in rows),
        source_frames_with_any_full50_sign_change=sum(r['full50_sign_changes']>0 for r in rows),
        full50_sign_change_commands=sum(r['full50_sign_changes'] for r in rows),
        denominator_full50_commands=50*len(rows),rows=rows,
        note='Existing native pullback protects XYZ/rotation estimates, not gripper; sign changes are command differences,not observed grasp failures.')
    (OUT/'gripper_tail_description.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))


if __name__=='__main__':main()
