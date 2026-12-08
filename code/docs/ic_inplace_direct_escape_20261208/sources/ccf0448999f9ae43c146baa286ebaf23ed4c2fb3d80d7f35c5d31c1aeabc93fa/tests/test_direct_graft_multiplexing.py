"""Actual measured IC selection and continuous direct Escape execution."""
import json
import os
from pathlib import Path
import numpy as np
import pytest
from cultiv.direct_graft_escape import DirectGraftEscapeSampler


@pytest.mark.parametrize('noise',[0,.0001])
def test_actual_direct_winner_selection(noise):
    sampler=DirectGraftEscapeSampler(noise_strength=noise,seed=20261125)
    batch=sampler.sample_batch(2048)
    for shot,winner in enumerate(batch.winners):
        if winner>=0:assert batch.passed[winner,shot]
        else:assert not batch.passed[:,shot].any()
    assert np.count_nonzero(batch.winners>=0)>0
    if not noise:
        assert batch.kept.all() and not batch.errors.any()
        assert batch.passed.all()
    else:assert np.isfinite(batch.gaps[batch.kept]).all()
    assert all(np.count_nonzero(batch.winners==s)>0 for s in range(3))
    gap20=batch.kept & (batch.gaps>=20)
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/f'multiplexing_p{noise}.json').write_text(json.dumps(dict(shots=2048,seed=20261125,
        noise=noise,selected=[int(np.count_nonzero(batch.winners==s)) for s in range(3)],
        ic_passed=batch.passed.sum(axis=1).tolist(),kept=int(batch.kept.sum()),
        errors=int(batch.errors[batch.kept].sum()),gap20_kept=int(gap20.sum()),
        gap20_errors=int(batch.errors[gap20].sum()),qubits=sampler.num_qubits,
        all_ic_failed=int(np.count_nonzero(batch.winners<0)),
        scope='functional smoke; not a precision logical error-rate estimate'),indent=2)+'\n')
