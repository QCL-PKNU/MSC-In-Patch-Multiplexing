"""Bound expensive span-membership alternatives, not physical check changes.

Most missing-X witnesses can be hit directly. Permit a growing number to be
eliminated through the exact Z-span alternative, retaining every universal
cut and the original distance test. These are incomplete search subsets.
"""

import hashlib
import json
import os
from pathlib import Path

import pytest

from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs
from cultiv._outer import _four_d4 as d4, _four_d4_joint as joint
from cultiv._outer import _four_d4_repair_search as repair


@pytest.mark.parametrize('case', ['common', 'd5'])
def test_bounded_span_alternatives(tmp_path, case):
    if case == 'd5':
        d, c, side, colour = 5, 0, 'W', 'B'
        source = '20261118-214220-501802/pytest-outer-diagnostic/d5_direct_repair.json'
    else:
        d, c, side, colour = 3, 2, 'N', 'A'
        source = '20261118-214840-365758/pytest-outer-diagnostic/common_direct_repair.json'
    raw = (REPO_ROOT/'.collab/checks'/source).read_bytes()
    dom = d4.augmented_domain(fs.seam_domain(d, c, side, f'g3o0k{colour}', 'D3'), 'D4b', include_rho=True)
    model = joint.JointModel(dom, backend='finite_domain')
    model.seed_constraints(json.loads(raw), minimum_distance=15)
    b, ns = model.boolean, len(model.alg.strip)
    reuse = repair.BudgetSolver(b)
    b.solver = reuse
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    scope = {'capacity': dom['capacity'], 'physical_acceptance': False,
             'restricted_search_only': True, 'distance_required': 15,
             'seed': source, 'seed_sha256': hashlib.sha256(raw).hexdigest(), 'history': []}
    assert dom['capacity'] == 2
    done = False
    for budget in (0, 2, 8, 24):
        for step in range(3):
            preferences = []
            for witness in model.full_span_witnesses:
                hits = [v for v, row in zip(model.xselected, model.xrows)
                        if ((row['strip'] | (row['pn'] << ns)) & witness).bit_count() % 2]
                hit = b.z3.Or(*hits) if hits else b.z3.BoolVal(False, b.context)
                preferences.append((hit, True))
            reuse.activate(repair.change_bound(b, preferences, budget))
            result = model.solve(timeout_seconds=90, iterations=1, minimum_distance=15,
                checkpoint=folder/f'{case}_span_budget{budget}_step{step}.json')
            scope['history'].append({'budget': budget, 'step': step, 'status': result['status'],
                'full_span_constraints': len(model.full_span_witnesses),
                'distance_constraints': len(model.distance_witnesses), 'history': result['history']})
            (folder/f'{case}_span_budget_scope.json').write_text(json.dumps(scope, indent=2)+'\n')
            if result['status'] in ('static_distance_candidate', 'local_candidate_distance_unresolved'):
                done = True
                break
            if not result['history'] or result['history'][-1]['solver']['status'] != 'sat':
                break
        if done:
            break
    _metrics.record('four_d4_span_budget_tool_mismatch_count', case, [], dict(scope, result=result))
