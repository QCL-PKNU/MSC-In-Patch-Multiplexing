"""User-authorized capacity4 diagnosis: vary Z checks near current incumbents.

This is a restricted diagnostic, never physical acceptance or adoption.
Every target/domain/input/distance check remains the original exact check.
"""
import hashlib
import json
import os
from pathlib import Path
import pytest
from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs
from cultiv._outer import _four_d4 as d4, _four_d4_repair_search as repair
from cultiv._outer._four_d4_joint_complete import CompletionModel


@pytest.mark.parametrize('case', ['d5', 'common'])
def test_diagnostic_repair_z_at_capacity_four(tmp_path, case):
    authority = REPO_ROOT/'code/docs/outer/d4_capacity4_diagnostic_authorization_20261118.json'
    approval = json.loads(authority.read_text())
    assert approval['user_answer'] == '최대 4회 진단만 허용'
    assert not approval['adoption_authorized']
    if case == 'd5':
        d, c, side, colour = 5, 0, 'W', 'B'
        source = '20261118-225606-552818/pytest-outer-diagnostic/d5_completion_seed.json'
    else:
        d, c, side, colour = 3, 2, 'N', 'A'
        source = '20261118-215337-613518/pytest-outer-diagnostic/common_span_budget24_step1.json'
    path = REPO_ROOT/'.collab/checks'/source
    seed = json.loads(path.read_text())
    old = d4.augmented_domain(fs.seam_domain(d, c, side, f'g3o0k{colour}', 'D3'), 'D4b', include_rho=True)
    assert old['capacity'] == 2 and seed['domain_digest'] == fs.domain_digest(old)
    incumbent_path = (path if case == 'd5' else REPO_ROOT/'.collab/checks/20261118-215337-613518/pytest-outer-diagnostic/common_span_budget24_step0.json')
    incumbent = json.loads(incumbent_path.read_text())
    assert incumbent['domain_digest'] == seed['domain_digest']
    selected = next(h['selected'] for h in reversed(incumbent['history']) if h['solver']['status'] == 'sat')
    dom = dict(old, capacity=4)
    model = CompletionModel(dom, backend='finite_domain')
    # These are necessary algebraic/distance cuts, not capacity assumptions.
    model.seed_constraints(dict(seed, domain_digest=fs.domain_digest(dom)), minimum_distance=15)
    preferences = [(v, j in set(selected)) for j, v in enumerate(model.boolean.selected)]
    reused = repair.BudgetSolver(model.boolean)
    model.boolean.solver = reused
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    history = []
    for budget in (0, 4, 16, 64):
        reused.activate(repair.change_bound(model.boolean, preferences, budget))
        result = model.solve(timeout_seconds=90, iterations=8, minimum_distance=15,
                             checkpoint=folder/f'{case}_capacity4_repair{budget}.json')
        history.append({'budget': budget, 'status': result['status'], 'history': result['history'],
                        'distances': result.get('distances')})
        report = {'proposal_only': True, 'physical_acceptance': False, 'adoption_authorized': False,
                  'diagnostic_capacity': 4, 'ancillas_per_primitive': 2, 'minimum_distance': 15,
                  'restricted_search_only': True, 'source': source,
                  'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                  'incumbent_sha256': hashlib.sha256(incumbent_path.read_bytes()).hexdigest(),
                  'authorization_sha256': hashlib.sha256(authority.read_bytes()).hexdigest(),
                  'history': history}
        (folder/f'{case}_capacity4_repair_summary.json').write_text(json.dumps(report, indent=2)+'\n')
        if result['status'] in ('static_distance_candidate', 'local_candidate_distance_unresolved'):
            break
    _metrics.record('four_d4_capacity4_repair_tool_mismatch_count', case, [], report)
