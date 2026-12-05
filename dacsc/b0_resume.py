"""Restore complete optimizer trajectory without advancing the scheduler or RNG."""
import torch


def restore_training_state(bridge,optimizer,scheduler,state,expected_updates,expected_tmax=810):
    assert state['completed_updates']==expected_updates
    assert state['scheduler']['T_max']==expected_tmax and state['scheduler']['last_epoch']==expected_updates
    bridge.load_state_dict(state['bridge']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
    assert scheduler.last_epoch==expected_updates and scheduler.T_max==expected_tmax
    assert len(optimizer.param_groups)==len(state['optimizer']['param_groups'])
    for group,old in zip(optimizer.param_groups,state['optimizer']['param_groups']):
        assert group['lr']==old['lr'] and group['name']==old['name']
        for p in group['params']:
            slot=optimizer.state[p]
            assert int(slot['step'])==expected_updates
            assert slot['exp_avg'].device==p.device and slot['exp_avg_sq'].device==p.device
            if not group.get('capturable',False) and not group.get('fused',False):assert slot['step'].device.type=='cpu'
    torch.set_rng_state(state['cpu_rng'].cpu())
    if 'cuda_rng' in state and torch.cuda.is_available():torch.cuda.set_rng_state(state['cuda_rng'].cpu())
    assert torch.equal(torch.get_rng_state(),state['cpu_rng'].cpu())
    return dict(completed_updates=expected_updates,scheduler_last_epoch=scheduler.last_epoch,scheduler_T_max=scheduler.T_max,
        lrs={g['name']:g['lr'] for g in optimizer.param_groups},weights_optimizer_scheduler_rng_restored=True,
        adam_step_tensors_kept_on_cpu_for_noncapturable=True)
