import json
import os
from pathlib import Path
import pytest
from cultiv._outer import REPO_ROOT,_metrics,_four_seam as fs
from cultiv._outer import _four_d4 as d4,_four_d4_local as local
from cultiv._outer._four_d4_fixed import verify
from cultiv._outer._four_d4_repair_search_test import rebuild


def test_exact_fixed_verified_candidate_and_missing_x():
    built=rebuild(3,0,'W','g3o0kB')
    result=verify(built['dom'],built['selected'],built['xrows'])
    assert result['status']=='static_distance_candidate'
    assert {b:r['value'] for b,r in result['distances'].items()}=={'X':32,'Z':15}
    with pytest.raises(ValueError,match='span'):
        verify(built['dom'],built['selected'],built['xrows'][:-1])
    folder=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (folder/'fixed_known_d3_candidate.json').write_text(json.dumps(result,indent=2)+'\n')
    _metrics.record('four_d4_fixed_verifier_mismatch_count','d3_known',[],result)


def test_exact_fixed_capacity4_known_short_logical_error():
    path=REPO_ROOT/'.collab/checks/20261118-224117-827964/pytest-outer-diagnostic/d5_resume_candidate.json'
    seed=json.loads(path.read_text())
    selected=next(h['selected'] for h in reversed(seed['history']) if h['solver']['status']=='sat')+[1282]
    dom=dict(d4.augmented_domain(fs.seam_domain(5,0,'W','g3o0kB','D3'),'D4b',include_rho=True),capacity=4)
    completed=local.localise(dom,selected,timeout_seconds=30,iterations=100)
    assert completed['ok']
    result=verify(dom,selected,completed['selected_x'])
    assert result['status']=='rejected_distance'
    assert result['distances']['Z']['status']=='exact' and result['distances']['Z']['value']==1
    assert result['distance_rejected'][0]['weight']==1
    folder=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (folder/'fixed_d5_capacity4_z1282.json').write_text(json.dumps(result,indent=2)+'\n')
    _metrics.record('four_d4_fixed_verifier_mismatch_count','d5_cap4_known_rejection',[],result)
