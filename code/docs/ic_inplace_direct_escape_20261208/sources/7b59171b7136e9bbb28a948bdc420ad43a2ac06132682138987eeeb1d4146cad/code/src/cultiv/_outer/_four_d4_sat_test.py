import os
import random
from pathlib import Path

import pytest

from cultiv._construction import _common_interface as ci
from cultiv._outer import _four_d4 as d4
from cultiv._outer import _four_d4_sat as sat
from cultiv._outer import _four_seam as fs
from cultiv._outer import _metrics


def test_linear_quotient_against_exhaustive_cosets():
    rng = random.Random(1811)
    for _ in range(12):
        rows = [rng.randrange(256) for _ in range(4)]
        pivots, _ = fs._elim_combos(rows)
        span = {0}
        for row in rows:
            span |= {v ^ row for v in list(span)}
        for v in range(256):
            assert sat.quotient(pivots, v) == min(v ^ u for u in span)
            assert (sat.quotient(pivots, v) == 0) == (fs._reduce(pivots, v)[0] == 0)
        for _ in range(16):
            a, b = rng.randrange(256), rng.randrange(256)
            assert sat.quotient(pivots, a ^ b) == sat.quotient(pivots, a) ^ sat.quotient(pivots, b)


def test_actual_milp_incumbent_is_allowed_by_boolean_model():
    dom = d4.augmented_domain(fs.seam_domain(3, 0, 'W', 'g1o0kA', 'D3'), 'D4b', include_rho=True)
    alg = d4.Algebra(dom)
    selected, info = d4.milp_selection(alg, time_limit=30)
    assert selected is not None, info
    ns = len(alg.strip)
    vectors = [alg.a[j] | alg.b[j] << ns for j in selected]+[u << ns for u in alg.u]
    pivots, _ = fs._elim_combos(vectors)
    remainder, combo = fs._reduce(pivots, alg.t << ns)
    assert not remainder
    retained = {j for i, j in enumerate(selected) if combo >> i & 1}
    boolean = sat.BooleanModel(alg)
    for j, variable in enumerate(boolean.selected):
        boolean.solver.add(variable == (j in retained))
    result, proof = boolean.solve(30)
    assert result is not None, proof
    assert set(result) == retained


def test_boolean_model_against_exhaustive_and_integer_models():
    from cultiv._outer import _four_d4_synthesis as integer
    p, n, strip = (0, 0), (4, 0), (2, 0)
    def code(name, q):
        return ci.Code(name, (q,), (), ci.pauli([(q, 'X')]), ci.pauli([(q, 'Z')]))
    supports = [(p, strip), (n, strip), (p,), (n,), (strip,)]
    centres = [(i, 3) for i in range(5)]
    dom = {'pw': code('P', p), 'nw': code('N', n), 'strip': [strip], 'capacity': 2,
           'zc': [ci.Tile(ci.pauli((q, 'Z') for q in s), c) for s, c in zip(supports, centres)],
           'centres_of': [(c,) for c in centres]}
    for conflict in (False, True):
        roles = list(dom['centres_of'])
        if conflict:
            roles[0] = (centres[0], strip)
        alg = d4.Algebra(dict(dom, centres_of=roles))
        exact = []
        for mask in range(1 << len(supports)):
            selected = [j for j in range(len(supports)) if mask >> j & 1]
            if alg.roles_ok(selected) and alg.r_a(selected) and not alg.r_b_bad(selected):
                exact.append(selected)
        model = sat.BooleanModel(alg)
        witnesses = ci.gf2_nullspace(alg.u+[alg.t], len(alg.pn))
        for w in witnesses:
            model.add_witness(w)
        selected, info = model.solve(10)
        integer_selected, _ = integer.solve(alg, witnesses, time_limit=10)
        assert (selected is None) == (integer_selected is None) == (not exact)
        if selected is not None:
            assert selected in exact
        else:
            assert info['status'] == 'unsat'


def test_optional_z_rows_need_not_enter_ra_combination():
    p, n, s = (0, 0), (4, 0), (2, 0)
    def code(name, q):
        return ci.Code(name, (q,), (), ci.pauli([(q, 'X')]), ci.pauli([(q, 'Z')]))
    # All three rows together have odd strip parity; only rows 0,1 belong
    # to the R-a combination. Row 2 repeats an existing check at another centre.
    supports = [(p, s), (n, s), (p, s)]
    dom = {'pw': code('P', p), 'nw': code('N', n), 'strip': [s], 'capacity': 2,
           'zc': [ci.Tile(ci.pauli((q, 'Z') for q in row), (i, 3)) for i, row in enumerate(supports)],
           'centres_of': [((i, 3),) for i in range(3)]}
    alg = d4.Algebra(dom)
    model = sat.BooleanModel(alg, coefficient_selection=False)
    model.solver.add(*model.selected)
    selected, info = model.solve(10)
    assert selected == [0, 1, 2], info
    assert alg.r_a(selected) and not alg.r_b_bad(selected)


@pytest.mark.parametrize('cand', ['g1o0kA', 'g2o0kA', 'g3o0kA'])
def test_boolean_actual_search(tmp_path, cand):
    dom = d4.augmented_domain(fs.seam_domain(3, 0, 'W', cand, 'D3'), 'D4b', include_rho=True)
    metrics = os.environ.get('COLLAB_METRICS_FILE')
    folder = Path(metrics).parent if metrics else tmp_path
    result = sat.search(dom, timeout_seconds=60, checkpoint=folder / f'd4_sat_{cand}.json')
    _metrics.record('four_d4_search_tool_mismatch_count', 'd4_sat_'+cand, [],
                    {'result': result, 'solver': 'isolated z3-solver==4.12.2.0',
                     'status': 'Boolean search diagnostic; no physical acceptance'})
