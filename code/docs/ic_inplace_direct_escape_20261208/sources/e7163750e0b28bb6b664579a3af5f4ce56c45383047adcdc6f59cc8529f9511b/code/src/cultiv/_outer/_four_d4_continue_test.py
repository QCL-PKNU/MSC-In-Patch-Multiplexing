"""Continue approved-domain synthesis without mistaking a tool pass for acceptance."""

import json
import os
from pathlib import Path

import pytest

from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs
from cultiv._outer import _four_d4 as d4, _four_d4_candidate as candidate
from cultiv._outer import _four_d4_joint as joint, _four_d4_repair_search as repair


@pytest.mark.parametrize('mode', ['d5_native', 'common_z_only'])
def test_continue_approved_domain(tmp_path, mode):
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    if mode == 'd5_native':
        d, c, side, colour = 5, 0, 'W', 'B'
        template = REPO_ROOT/'code/docs/outer/d4_d5c0W_g3o0kB_rejected_local_candidate_20261118.json'
        built = candidate.rebuild(template, d=d, c=c, side=side, cand='g3o0kB')
        seed = REPO_ROOT/'.collab/checks/20261118-205800-375643/pytest-outer-diagnostic/d4_d5_native_repair_budget48.json'
        budgets = (16, 48)
    else:
        d, c, side, colour = 3, 2, 'N', 'A'
        template = REPO_ROOT/'code/docs/outer/d4_d3c1N_g3o0kA_distance_candidate_20261118.json'
        built = candidate.rebuild(template, d=3, c=1, side=side, cand='g3o0kA')
        seed = REPO_ROOT/'.collab/checks/20261118-204244-322476/pytest-outer-diagnostic/d4_d3c2N_g3o0kA_template_repair_budget64.json'
        budgets = (8, 24)
    dom = d4.augmented_domain(fs.seam_domain(d, c, side, f'g3o0k{colour}', 'D3'), 'D4b', include_rho=True)
    model = joint.JointModel(dom, backend='finite_domain')
    model.seed_constraints(json.loads(seed.read_text()), minimum_distance=15)
    preferences, template_report = repair.template_preferences(model, built)
    if mode == 'common_z_only':
        # Native X schedules differ between corners. Search target X checks
        # freely while anchoring only the source's physical Z checks.
        preferences = preferences[:len(model.boolean.selected)]
    model.boolean.solver.set(random_seed=53)
    reuse = repair.BudgetSolver(model.boolean)
    model.boolean.solver = reuse
    history = []
    for budget in budgets:
        reuse.activate(repair.change_bound(model.boolean, preferences, budget))
        result = model.solve(timeout_seconds=300, iterations=40, minimum_distance=15,
            checkpoint=folder/f'{mode}_budget{budget}.json')
        history.append({'budget': budget, 'status': result['status'], 'iterations': len(result['history'])})
        (folder/f'{mode}_summary.json').write_text(json.dumps({'history': history,
            'template': template_report, 'preference_count_used': len(preferences),
            'seed': str(seed.relative_to(REPO_ROOT)), 'physical_acceptance': False}, indent=2)+'\n')
        if result['status'] in ('static_distance_candidate', 'local_candidate_distance_unresolved'):
            break
    _metrics.record('four_d4_continuation_tool_mismatch_count', mode, [],
        {'history': history, 'result': result, 'physical_acceptance': False})
