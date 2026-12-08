"""Resume necessary cuts with the original successful search restriction.

New full-span cuts keep their exact Z-span alternative. Forcing every new
cut to have a direct X hit would silently narrow the previous search.
"""

import hashlib
import json
import os
from pathlib import Path

import pytest

from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs
from cultiv._outer import _four_d4 as d4, _four_d4_joint as joint
from cultiv._outer import _four_d4_repair_search as repair


@pytest.mark.parametrize('case', ['d5'])
def test_resume_d5_with_grouped_closure(tmp_path, case):
    if case == 'd5':
        d, c, side, colour = 5, 0, 'W', 'B'
        source = '20261118-231050-612608/pytest-outer-diagnostic/d5_resume_candidate.json'
        restriction_source = '20261118-211529-331512/pytest-outer-diagnostic/d5_native_budget48.json'
    else:
        d, c, side, colour = 3, 2, 'N', 'A'
        source = '20261118-215337-613518/pytest-outer-diagnostic/common_span_budget24_step1.json'
        restriction_source = '20261118-214840-365758/pytest-outer-diagnostic/common_direct_repair.json'
    root = REPO_ROOT/'.collab/checks'
    raw, restricted_raw = (root/source).read_bytes(), (root/restriction_source).read_bytes()
    state, restricted = json.loads(raw), json.loads(restricted_raw)
    dom = d4.augmented_domain(fs.seam_domain(d, c, side, f'g3o0k{colour}', 'D3'), 'D4b', include_rho=True)
    assert dom['capacity'] == 2
    from cultiv._outer._four_d4_joint_grouped import GroupedCompletionModel
    model = GroupedCompletionModel(dom, backend='finite_domain')
    model.seed_constraints(state, minimum_distance=15)
    b, alg = model.boolean, model.alg
    ns = len(alg.strip)
    preferences = []
    for witness in restricted['full_span_witnesses']:
        assert witness in model.full_span_witnesses
        hits = [v for v, row in zip(model.xselected, model.xrows)
                if ((row['strip'] | (row['pn'] << ns)) & witness).bit_count() % 2]
        hit = b.z3.Or(*hits) if hits else b.z3.BoolVal(False, b.context)
        preferences.append((hit, True))
    b.solver.add(repair.change_bound(b, preferences, 0 if case == 'd5' else 24))
    if case == 'd5':
        for error in restricted['distance_witnesses']:
            if error['basis'] != 'Z':
                continue
            support = set(map(tuple, error['support']))
            sw = sum(1 << alg.sidx[q] for q in support if q in alg.sidx)
            pw = sum(1 << alg.pidx[q] for q in support if q in alg.pidx)
            hits = [v for v, row in zip(model.xselected, model.xrows)
                    if ((row['strip'] & sw).bit_count() + (row['pn'] & pw).bit_count()) % 2]
            absent = [b.z3.Not(b.z3.Or(*[b.selected[j] for j in model.strip_users[i]]))
                      for i in range(ns) if sw >> i & 1]
            b.solver.add(b.z3.Or(*(hits+absent)))
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    scope = {'physical_acceptance': False, 'capacity': 2, 'minimum_distance': 15,
             'seed': source, 'seed_sha256': hashlib.sha256(raw).hexdigest(),
             'restriction_seed': restriction_source,
             'restriction_sha256': hashlib.sha256(restricted_raw).hexdigest(),
             'restricted_old_full_span_count': len(preferences),
             'total_full_span_count': len(model.full_span_witnesses),
             'restricted_search_only': True}
    (folder/f'{case}_resume_scope.json').write_text(json.dumps(scope, indent=2)+'\n')
    result = model.solve(timeout_seconds=300, iterations=20, minimum_distance=15,
                         checkpoint=folder/f'{case}_resume_candidate.json')
    _metrics.record('four_d4_resume_tool_mismatch_count', case, [], dict(scope, result=result))
