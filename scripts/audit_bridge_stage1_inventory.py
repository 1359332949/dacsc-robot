"""Read-only source-cache/mask inventory. No policy, renderer, or environment execution."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

ROOT=Path('/hy-tmp/patch-diag')
OUT=ROOT/'runs/dacsc_bridge_stage1_design_v1'
SOURCE=ROOT/'runs/soh_statefix_v1/source_cache'
ORACLE=ROOT/'runs/smolvla_source_oracle_v1'
RECEIPT=SOURCE.parent/'source_cache_receipt.json'
EXPECTED_RECEIPT='a30d47dc15ddc4a72a5ad59a8e6d561a7c1713bfb9ae5c34ebc1d82d8fb29222'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert sha(RECEIPT)==EXPECTED_RECEIPT
    receipt=json.loads(RECEIPT.read_text());rows=[]
    for item in receipt['tasks']:
        task=item['task'];path=SOURCE/f'task{task}.pt'
        assert sha(path)==item['cache_sha256']
        obj=torch.load(path,map_location='cpu',weights_only=False)
        batches=obj['batches'];assert len(batches)==item['n']
        rawpath=ORACLE/'raw'/f'task{task}.npz'
        first_frame_masks=[]
        with np.load(rawpath,allow_pickle=False) as raw:
            for view,(batch_key,raw_key) in enumerate(zip(
                ('observation.images.image','observation.images.image2'),
                ('agentview_image','robot0_eye_in_hand_image'))):
                ref=torch.from_numpy(raw[raw_key][::-1,::-1].copy()).permute(2,0,1)[None].float()/255
                original=batches[0][batch_key]
                difference=(original-ref).abs()
                first_frame_masks.append(dict(view=view,mask_shape=list(raw[f'fg_view{view}'].shape),
                    original_cache_image_matches_oracle_rgb=bool(torch.equal(original,ref)),
                    maximum_normalized_rgb_difference=float(difference.max()),
                    differing_pixels=int((difference[0].amax(0)>0).sum())))
        rows.append(dict(task=task,frames=len(batches),cache_sha256=sha(path),cache_keys=list(obj),
            observation_keys=sorted(set(k for b in batches for k in b)),
            full_simulator_state_saved=any(k in obj for k in ('sim_states','sim_state','qpos','physics')),
            per_frame_masks_saved=any(any('mask' in k or 'segmentation' in k for k in b) for b in batches),
            rng_after_only='rng_after' in obj,existing_initial_mask_asset_sha256=sha(rawpath),
            existing_first_frame_mask_alignment=first_frame_masks))
    total=sum(r['frames'] for r in rows);assert total==214
    result=dict(schema='bridge_stage1_source_inventory_v1',status='AUDIT_COMPLETE_DATA_NOT_READY',
        source_receipt_sha256=EXPECTED_RECEIPT,script_sha256=sha(__file__),source_frames=total,
        all_task_caches_checked=len(rows),full_simulator_state_caches=sum(r['full_simulator_state_saved'] for r in rows),
        saved_per_frame_mask_caches=sum(r['per_frame_masks_saved'] for r in rows),
        first_frame_both_views_exactly_aligned_tasks=[r['task'] for r in rows if all(v['original_cache_image_matches_oracle_rgb'] for v in r['existing_first_frame_mask_alignment'])],
        rows=rows,no_policy_no_environment_no_training=True,
        decision='Do not assume214 exact masks exist; strict source replay alignment or separately versioned new collection is required.')
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'inventory.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))


if __name__=='__main__':main()
