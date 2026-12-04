"""Admit native initial pixels only with exact or pre-recorded legacy evidence.

Does not edit/reconstruct any pixel. A historic pair-local cache may have
changed native RGB. Its logged native/canonical hashes and numeric bounds
must match exactly; otherwise fail. Never relax physical/render equality.
"""
PHYSICAL=('sim','eef','quat','gripper')
VIEWS={'agent':'agentview_image','wrist':'robot0_eye_in_hand_image'}


def initial_replay_qualification(snapshot,render_state,historical):
    reference=historical['observed_start']
    if reference!=historical['start']:
        raise AssertionError('Lighting history changed the starting observation')
    if any(snapshot[k]!=reference[k] for k in PHYSICAL):
        raise AssertionError('initial physical state mismatch')
    if render_state!=historical['trace'][0]['render_state']:
        raise AssertionError('initial render state mismatch')
    differing=[k for k in VIEWS if snapshot[k]!=reference[k]]
    evidence=[]
    for view in differing:
        matching=[e for e in historical['rounding_events'] if e['step']==0 and e['view']==VIEWS[view]
            and e['native_sha256']==snapshot[view] and e['canonical_sha256']==reference[view]
            and e['physical_hash']==snapshot['sim'] and e['render_hash']==render_state
            and 0<e['pixels']<=64 and 0<e['max_lsb']<=1]
        if len(matching)!=1:
            raise AssertionError('initial RGB mismatch lacks unique bounded legacy-native evidence')
        evidence.append(dict(matching[0]))
    return dict(physical_exact=True,render_exact=True,pixels_exact=not differing,
                native_pixels_unchanged=True,legacy_native_evidence=evidence,
                qualification='exact historical pixels' if not differing else 'native pixels match recorded pre-canonical history;not a byte-identical historical-input replay')
