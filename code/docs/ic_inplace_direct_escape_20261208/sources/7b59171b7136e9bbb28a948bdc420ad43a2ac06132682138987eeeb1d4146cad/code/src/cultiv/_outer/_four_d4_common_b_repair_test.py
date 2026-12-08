"""Use the now verified c2 north-B seam to repair the opposite common choice."""

import json
import os
from pathlib import Path

from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs
from cultiv._outer import _four_d4 as d4, _four_d4_joint as joint
from cultiv._outer import _four_d4_candidate as candidate, _four_d4_repair_search as repair


def test_common_north_b_from_verified_c2(tmp_path):
    path = REPO_ROOT/'code/docs/outer/d4_d3c2N_g3o0kB_distance_candidate_20261118.json'
    template = candidate.rebuild(path, d=3, c=2, side='N', cand='g3o0kB')
    dom = d4.augmented_domain(fs.seam_domain(3, 1, 'N', 'g3o0kB', 'D3'), 'D4b', include_rho=True)
    assert dom['capacity'] == 2
    model = joint.JointModel(dom, backend='finite_domain')
    seed = REPO_ROOT/'.collab/checks/20261118-110743-041975/pytest-outer-diagnostic/d4_d3c1N_common_colour_continue.json'
    model.seed_constraints(json.loads(seed.read_text()), minimum_distance=15)
    preferences, template_report = repair.template_preferences(model, template)
    preferences = preferences[:len(model.boolean.selected)]
    reused = repair.BudgetSolver(model.boolean)
    model.boolean.solver = reused
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    history = []
    for budget in (0, 8, 32, 96):
        reused.activate(repair.change_bound(model.boolean, preferences, budget))
        result = model.solve(timeout_seconds=180, iterations=16, minimum_distance=15,
            checkpoint=folder/f'common_north_b_budget{budget}.json')
        history.append({'budget': budget, 'status': result['status'], 'history': result['history']})
        (folder/'common_north_b_summary.json').write_text(json.dumps({
            'scope': 'unchanged capacity2; c1 native X checks free; c2 north-B Z template',
            'template': template_report, 'history': history, 'physical_acceptance': False}, indent=2)+'\n')
        if result['status'] in ('static_distance_candidate', 'local_candidate_distance_unresolved'):
            break
    _metrics.record('four_d4_common_b_repair_tool_mismatch_count', 'c1N_B', [],
                    {'history': history, 'result': result, 'physical_acceptance': False})
