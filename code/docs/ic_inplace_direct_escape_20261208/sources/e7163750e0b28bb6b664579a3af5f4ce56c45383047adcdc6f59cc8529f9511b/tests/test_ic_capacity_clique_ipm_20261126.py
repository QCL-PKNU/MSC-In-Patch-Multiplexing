import json
import os
from pathlib import Path
import pytest
from cultiv.ic_capacity import packing_clique_cover


@pytest.mark.parametrize('D',[15,19,23])
def test_ipm_cover(D):
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    r=packing_clique_cover(D,iterations=4,method='highs-ipm',progress_path=out/f'progress_D{D}.json')
    (out/f'clique_cover_D{D}.json').write_text(json.dumps(r,indent=2)+'\n')
    assert r['upper_bound']>={15:29,19:46,23:68}[D]
