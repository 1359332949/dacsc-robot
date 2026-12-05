"""Read-only gate activity on first sealed training draw per source task."""
import json
from pathlib import Path
import numpy as np
import torch
import train_dacsc_b0 as base
from dacsc.post_bridge import PostConnectorBridge

TRAIN=base.OUT.parent/'dacsc_b0_batch_v1'
OUT=base.OUT.parent/'dacsc_b0_v2_source_audit_v1'


def main():
    assert not (OUT/'gate_source_coverage.json').exists()
    tape=torch.load(base.OUT/'random_tape.pt',map_location='cpu',weights_only=False)
    selected=[next(r for r in tape if r['task']==task) for task in range(10)]
    caches={r['task']:torch.load(base.OUT/f"cache/draw{r['draw']:05d}.pt",map_location='cpu',weights_only=False)['bg_cache'] for r in selected}
    bridge=PostConnectorBridge();rows=[]
    for epoch in (0,1,5,10,14,15,30):
        path=base.PREFLIGHT/'initial_bridge.pt' if epoch==0 else TRAIN/'checkpoints'/f'epoch{epoch:02d}.pt'
        state=torch.load(path,map_location='cpu',weights_only=False)
        bridge.load_state_dict(state['state_dict'] if epoch==0 else state['bridge'])
        for r in selected:
            for view,x in enumerate(caches[r['task']].features):
                output={}
                def tok(m,a,o):output['token']=o.detach().sigmoid()
                def up(m,a,o):output['full_residual']=o.detach();output['gated_input']=a[0].detach()
                handles=[bridge.token_gate.register_forward_hook(tok),bridge.up.register_forward_hook(up)]
                with torch.no_grad():fixed=bridge(x)
                for h in handles:h.remove()
                gates=output['token'].double()
                with torch.no_grad():branch=torch.nn.functional.linear(output['gated_input'],bridge.up.weight,bias=None)
                rows.append(dict(epoch=epoch,task=r['task'],draw=r['draw'],frame=r['frame'],view=view,
                    gate_mean=float(gates.mean()),gate_median=float(gates.median()),gate_below_1e_3_fraction=float((gates<1e-3).double().mean()),
                    effective_changed_fraction=float((fixed!=x).double().mean()),
                    full_residual_rms=float(output['full_residual'].double().square().mean().sqrt()),
                    bias_rms=float(bridge.up.bias.double().square().mean().sqrt()),gated_branch_rms=float(branch.double().square().mean().sqrt())))
    summaries=[]
    for epoch in (0,1,5,10,14,15,30):
        group=[r for r in rows if r['epoch']==epoch]
        summaries.append(dict(epoch=epoch,task_views=20,
            gate_mean_across_views=float(np.mean([r['gate_mean'] for r in group])),
            median_view_gate_mean=float(np.median([r['gate_mean'] for r in group])),
            min_view_gate_mean=min(r['gate_mean'] for r in group),max_view_gate_mean=max(r['gate_mean'] for r in group),
            mean_fraction_below_1e_3=float(np.mean([r['gate_below_1e_3_fraction'] for r in group])),
            median_gated_branch_rms=float(np.median([r['gated_branch_rms'] for r in group])),bias_rms=group[0]['bias_rms']))
    result=dict(status='SOURCE_COVERAGE_GATE_AUDIT_COMPLETE',source_only=True,no_optimizer_steps=True,no_target_metrics=True,
        selected=[{k:r[k] for k in ('task','frame','draw')} for r in selected],summaries=summaries,rows=rows,script_sha256=base.sha(Path(__file__)),
        limitation='One sealed training BG frame per task,two views;not full source distribution or causal proof. Gate mean does not define semantic correctness.')
    base.write(OUT/'gate_source_coverage.json',result)
    print(json.dumps(summaries,indent=2),flush=True)


if __name__=='__main__':main()
