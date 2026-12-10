import json
import os
from pathlib import Path
import numpy as np
import pytest
from cultiv.ic_capacity import refine_packing


@pytest.mark.parametrize('D',[19,23])
def test_local_search(D):
    root=Path(__file__).resolve().parents[1]
    path=root/f'.collab/checks/20261126-100044-479553/pytest-outer-diagnostic/symmetric_D{D}.json'
    best=json.loads(path.read_text())
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    rng=np.random.default_rng(20261126+D)
    history=[]
    for iteration in range(18):
        center=(D-1)+0j if iteration<3 else (D-1)+complex(*rng.uniform(-D/2,D/2,2))
        free_count=[14,22,30][iteration%3]
        ordered=sorted(best['placements'],key=lambda p:abs(complex(*p['origin'])-center))
        fixed=[p['candidate_index'] for p in ordered[free_count:]]
        r=refine_packing(best,time_limit=8,fixed_ids=fixed)
        history.append(dict(iteration=iteration,lower_bound=r['lower_bound'],elapsed_seconds=r['elapsed_seconds']))
        if r['lower_bound']>=best['lower_bound']:best=r
        (out/f'local_D{D}.json').write_text(json.dumps(dict(best,history=history),indent=2)+'\n')
        if best['lower_bound']>={19:48,23:70}[D]:break
    assert best['lower_bound']>={19:46,23:68}[D]
