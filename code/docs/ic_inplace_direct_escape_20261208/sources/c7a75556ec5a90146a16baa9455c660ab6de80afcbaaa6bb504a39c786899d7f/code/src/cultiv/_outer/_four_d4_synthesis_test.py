import os
import json
from pathlib import Path

import pytest

from cultiv._construction import _common_interface as ci
from cultiv._outer import _four_d4 as d4
from cultiv._outer import _four_d4_synthesis as synthesis
from cultiv._outer import _four_seam as fs
from cultiv._outer import _metrics


def test_global_R_b_model_against_exhaustive_selections():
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
        witnesses = ci.gf2_nullspace(alg.u+[alg.t], len(alg.pn))
        selected, info = synthesis.solve(alg, witnesses, time_limit=10)
        assert (selected is None) == (not exact)
        if selected is not None:
            assert info['optimal']
            assert len(selected) == min(map(len, exact))
            assert not alg.r_b_bad(selected)


@pytest.mark.parametrize('cand', ['g1o0kA', 'g2o0kA', 'g2o0kB'])
def test_global_R_b_actual_search(tmp_path, cand):
    dom = d4.augmented_domain(fs.seam_domain(3, 0, 'W', cand, 'D3'), 'D4b', include_rho=True)
    metrics = os.environ.get('COLLAB_METRICS_FILE')
    folder = Path(metrics).parent if metrics else tmp_path
    result = synthesis.search(dom, time_limit=30, checkpoint=folder / f'd4_global_Rb_{cand}.json')
    _metrics.record('four_d4_search_tool_mismatch_count', 'd4_global_Rb_'+cand, [],
                    {'result': result, 'status': 'exact algebra search only; no physical acceptance'})


def test_sparse_R_b_longer_search(tmp_path):
    cand = 'g2o0kA'
    dom = d4.augmented_domain(fs.seam_domain(3, 0, 'W', cand, 'D3'), 'D4b', include_rho=True)
    metrics = os.environ.get('COLLAB_METRICS_FILE')
    folder = Path(metrics).parent if metrics else tmp_path
    checkpoint = folder / 'd4_sparse_Rb_g2o0kA.json'
    result = synthesis.search(dom, time_limit=180, checkpoint=checkpoint)
    _metrics.record('four_d4_search_tool_mismatch_count', 'd4_sparse_Rb_g2o0kA', [],
                    {'result': result, 'status': 'exact algebra search only; no physical acceptance'})


def test_other_grafted_cases(tmp_path):
    metrics = os.environ.get('COLLAB_METRICS_FILE')
    folder = Path(metrics).parent if metrics else tmp_path
    reports = {}
    for d, c, side in [(3, 1, 'N'), (3, 2, 'N'), (3, 3, 'S'), (5, 0, 'W'),
                       (5, 1, 'N'), (5, 2, 'N'), (5, 3, 'S')]:
        tag = f'd{d}c{c}{side}'
        dom = fs.seam_domain(d, c, side, 'g1o0kA', 'D3')
        if dom['status'] != 'ok':
            reports[tag] = {'status': dom['status'], 'reason': dom.get('reason')}
        else:
            aug = d4.augmented_domain(dom, 'D4b', include_rho=True)
            result = synthesis.search(aug, time_limit=30, checkpoint=folder / f'd4_global_Rb_{tag}.json')
            reports[tag] = {'status': result['status'], 'algebra': result.get('algebra'),
                            'iterations': len(result['history']), 'selected': result.get('selected'),
                            'domain_digest': result['domain_digest'], 'physical_acceptance': False}
        (folder / 'd4_grafted_case_progress.json').write_text(json.dumps(reports, indent=2)+'\n')
    _metrics.record('four_d4_search_tool_mismatch_count', 'd4_other_grafted_cases', [],
                    {'cases': reports, 'status': 'fixed-placement search diagnostics; no family acceptance'})
