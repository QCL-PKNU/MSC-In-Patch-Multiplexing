import json
import os
from pathlib import Path
import pytest
from cultiv.ic_capacity import refine_packing


@pytest.mark.parametrize('D',[15,19,23])
def test_refine(D):
    root=Path(__file__).resolve().parents[1]
    base=root/'.collab/checks'
    candidates=[base/f'20261126-095728-327441/pytest-outer-diagnostic/packing_D{D}.json',
                base/f'20261126-100044-479553/pytest-outer-diagnostic/symmetric_D{D}.json']
    best=max((json.loads(p.read_text()) for p in candidates),key=lambda p:p['lower_bound'])
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    r=refine_packing(best,time_limit=600,log_file=out/f'highs_D{D}.log')
    (out/f'refined_D{D}.json').write_text(json.dumps(r,indent=2)+'\n')
    assert r['lower_bound']>=best['lower_bound']
