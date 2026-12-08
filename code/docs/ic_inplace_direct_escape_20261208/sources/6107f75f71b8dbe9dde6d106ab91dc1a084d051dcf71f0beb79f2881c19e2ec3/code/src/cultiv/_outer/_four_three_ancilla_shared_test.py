"""Independent acceptance remains strict after relaxing only the search model."""
import json
import os
from pathlib import Path
from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs, _four_d4 as d4
from cultiv._outer._four_three_ancilla_shared import SharedRelaxedThreeModel
from cultiv._outer._four_d4_repair_search_test import rebuild
from cultiv._outer._four_three_ancilla_diagnostic_test import augment


def test_shared_search_preserves_known_distance_and_rejects_real_distance_one():
    good = rebuild(3,0,'W','g3o0kB')
    bad_source = REPO_ROOT/'.collab/checks/20261118-224117-827964/pytest-outer-diagnostic/d5_resume_candidate.json'
    seed = json.loads(bad_source.read_text())
    bad_selected = next(h['selected'] for h in reversed(seed['history']) if h['solver']['status']=='sat')
    bad_dom = augment(dict(d4.augmented_domain(fs.seam_domain(5,0,'W','g3o0kB','D3'),
                      'D4b',include_rho=True),capacity=4),bad_selected)
    domains = [(dict(good['dom'],three_ancilla_diagnostic=True,three_primitives=[]),good['selected']),
               (bad_dom,bad_selected)]
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    for label,(dom,selected) in zip(('good_d3','bad_d5'),domains):
        model = SharedRelaxedThreeModel(dom)
        for j,v in enumerate(model.boolean.selected): model.boolean.solver.add(v == (j in selected))
        result = model.solve(timeout_seconds=30,iterations=4,minimum_distance=15,
                             checkpoint=folder/f'shared_control_{label}.json')
        if label == 'good_d3':
            assert result['status'] == 'static_distance_candidate'
            assert {b:r['value'] for b,r in result['distances'].items()} == {'X':32,'Z':15}
        else:
            assert result['history'][0]['distance_rejected']['basis'] == 'Z'
            assert result['distances']['Z']['value'] == 1
            assert result['status'] != 'static_distance_candidate'
        assert not result['physical_acceptance']
        _metrics.record('four_three_ancilla_shared_control_mismatch_count',label,[],result)
