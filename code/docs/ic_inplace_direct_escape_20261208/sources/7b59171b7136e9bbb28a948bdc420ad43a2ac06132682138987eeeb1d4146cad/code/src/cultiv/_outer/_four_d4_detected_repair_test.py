"""Restricted syndrome-first search inside the unchanged capacity-two family.

Prefer direct measured-X witnesses over the much larger optional Z-span
membership branches. This is an incomplete search restriction, not an
additional scientific criterion or a full-domain impossibility argument.
"""

import json
import os
from pathlib import Path

import pytest

from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs
from cultiv._outer import _four_d4 as d4, _four_d4_joint as joint


@pytest.mark.parametrize('case', ['d5', 'common'])
def test_direct_syndrome_repair(tmp_path, case):
    run_restricted_repair(tmp_path, case, force_distance=True)


@pytest.mark.parametrize('case', ['d5', 'common'])
def test_full_span_only_repair(tmp_path, case):
    run_restricted_repair(tmp_path, case, force_distance=False)


def run_restricted_repair(tmp_path, case, *, force_distance):
    if case == 'd5':
        d, c, side, colour = 5, 0, 'W', 'B'
        seed = '20261118-211529-331512/pytest-outer-diagnostic/d5_native_budget48.json'
    else:
        d, c, side, colour = 3, 2, 'N', 'A'
        seed = '20261118-211529-763605/pytest-outer-diagnostic/common_z_only_budget24.json'
    dom = d4.augmented_domain(fs.seam_domain(d, c, side, f'g3o0k{colour}', 'D3'), 'D4b', include_rho=True)
    assert dom['capacity'] == 2
    model = joint.JointModel(dom, backend='finite_domain')
    model.seed_constraints(json.loads((REPO_ROOT/'.collab/checks'/seed).read_text()), minimum_distance=15)
    b, alg = model.boolean, model.alg
    ns = len(alg.strip)
    full_constraints = len(model.full_span_witnesses)
    for witness in model.full_span_witnesses:
        hits = [v for v, row in zip(model.xselected, model.xrows)
                if ((row['strip'] | (row['pn'] << ns)) & witness).bit_count() % 2]
        b.solver.add(b.z3.Or(*hits) if hits else b.z3.BoolVal(False, b.context))
    short_constraints = 0
    for error in model.distance_witnesses if force_distance else ():
        if error['basis'] != 'Z':
            continue
        support = set(map(tuple, error['support']))
        sw = sum(1 << alg.sidx[q] for q in support if q in alg.sidx)
        pw = sum(1 << alg.pidx[q] for q in support if q in alg.pidx)
        hits = [v for v, row in zip(model.xselected, model.xrows)
                if ((row['strip'] & sw).bit_count() + (row['pn'] & pw).bit_count()) % 2]
        absent = [b.z3.Not(b.z3.Or(*[b.selected[j] for j in model.strip_users[i]]))
                  for i in range(ns) if sw >> i & 1]
        terms = hits+absent
        b.solver.add(b.z3.Or(*terms) if terms else b.z3.BoolVal(False, b.context))
        short_constraints += 1
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    scope = {'physical_acceptance': False, 'capacity': 2, 'minimum_distance': 15,
             'force_distance_syndrome': force_distance,
             'restricted_search_only': True, 'full_span_direct_hit_constraints': full_constraints,
             'short_Z_direct_syndrome_constraints': short_constraints,
             'seed': seed, 'reason': 'remove optional stabilizer-membership branches; failure is not full-domain impossibility'}
    (folder/f'{case}_direct_scope.json').write_text(json.dumps(scope, indent=2)+'\n')
    result = model.solve(timeout_seconds=180, iterations=20, minimum_distance=15,
                         checkpoint=folder/f'{case}_direct_repair.json')
    _metrics.record('four_d4_direct_repair_tool_mismatch_count', case, [], dict(scope, result=result))
