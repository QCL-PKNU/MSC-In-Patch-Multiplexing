import json
import os
from pathlib import Path
import pytest
from cultiv.ic_capacity import solve_symmetric_packing


@pytest.mark.parametrize('D',[15,19,23])
def test_symmetric_search(D):
    r=solve_symmetric_packing(D,fold=2,time_limit=90)
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/f'symmetric_D{D}.json').write_text(json.dumps(r,indent=2)+'\n')
    assert r['lower_bound']>=12
