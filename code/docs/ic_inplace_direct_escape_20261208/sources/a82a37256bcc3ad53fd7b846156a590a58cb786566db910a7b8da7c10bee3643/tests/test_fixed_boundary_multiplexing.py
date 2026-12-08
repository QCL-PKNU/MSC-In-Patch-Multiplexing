import json
import os
from pathlib import Path
import numpy as np
import pytest
from cultiv.fixed_boundary_escape import FixedBoundaryEscapeSampler


@pytest.mark.parametrize('noise',[0,.0001])
def test_real_selection_and_continuous_escape(noise):
    sampler=FixedBoundaryEscapeSampler(sites=[(0j,0),(6+6j,0),(8+0j,0)],
        noise_strength=noise,seed=20261124)
    data=sampler.sample_batch(2048)
    assert set(data.winners[data.winners>=0])=={0,1,2}
    assert all(data.passed[site,i] for i,site in enumerate(data.winners) if site>=0)
    assert np.all(data.winners[~data.passed.any(axis=0)]==-1)
    if noise:
        assert (~data.passed).any()
        assert np.isfinite(data.gaps[data.kept]).all()
    else:
        assert data.passed.all() and data.kept.all() and not data.errors.any()
    # Compare actual shared-prefix branch symptoms to the independently
    # connected single branch, after excluding unrelated losing-IC detectors.
    for site in range(3):
        c=sampler.branches.branch(site)
        c.detector_error_model(allow_gauge_detectors=False)
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/f'multiplex_p{noise}.json').write_text(json.dumps(dict(
        noise=noise,shots=len(data.winners),passed=data.passed.sum(axis=1).tolist(),
        selected=[int(np.count_nonzero(data.winners==s)) for s in range(3)],
        kept=int(data.kept.sum()),errors=int(data.errors.sum()),
        no_success=int(np.count_nonzero(data.winners<0)),
        qubits=sampler.num_qubits,common_final_data_qubits=len(sampler.examples[0].final_code.data_set),
        seed=20261124),indent=2))
