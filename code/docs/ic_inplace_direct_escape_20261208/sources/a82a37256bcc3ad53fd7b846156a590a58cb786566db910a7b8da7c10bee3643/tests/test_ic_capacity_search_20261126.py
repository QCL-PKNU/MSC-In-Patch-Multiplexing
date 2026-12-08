"""Pilot exact packing search; retains a verified lower and solver upper bound."""
import json
import os
from pathlib import Path
import pytest
from cultiv.ic_capacity import solve_packing,ic_footprint,xy


@pytest.mark.parametrize('D',[15,19,23])
def test_search(D):
    result=solve_packing(D,time_limit=60)
    result['base_IC_footprint_xy']=xy(ic_footprint())
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/f'packing_D{D}.json').write_text(json.dumps(result,indent=2)+'\n')
    assert result['lower_bound']>=12
