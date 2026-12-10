import itertools
import os
from pathlib import Path

import pytest
import stim

from cultiv._outer import _four_d4 as d4
from cultiv._outer import _four_seam as fs
from cultiv._outer import _metrics
from cultiv._outer._boundary_frame_instrument import SignedSpan
from cultiv._construction import _common_interface as ci


def fixture():
    ab, aa = (0.5, 0.5), (0, 0)
    sa = ((0, 1), (1, 0), (1, 1))
    sb = ((-0.5, -0.5), (-0.5, 0.5), (0.5, -0.5))
    return ab, aa, sa, sb


def build(p, basis='Z'):
    return p.circuit(basis=basis, strip=p.support, region=p.support | p.ancillas, live_data=p.support)


def test_v_rev_complete_instruments():
    ab, aa, sa, sb = fixture()
    reports, problems = [], []
    for a, b in itertools.product(range(1, 8), repeat=2):
        p = d4.Primitive(ab, aa, tuple(q for i, q in enumerate(sa) if a >> i & 1),
                         tuple(q for i, q in enumerate(sb) if b >> i & 1))
        for basis in ('Z', 'X'):
            built = build(p, basis)
            report = d4.verify_primitive(built)
            if not report['ok']:
                problems.append((a, b, basis, report))
            circ = built['circuit']
            # Both partial parities are absent, for any raw-record parity.
            raw = fs.flow_space(circ)
            data = sorted(p.support)
            for key in ('flows', 'stim_flows'):
                span = SignedSpan(raw[key], circ.num_qubits)
                for support in (p.s_a, p.s_b):
                    mask = sum(1 << data.index(q) for q in support)
                    x, z = (mask, 0) if basis == 'X' else (0, mask)
                    assert all(span.member((x, z, 0, 0, rec, sign)) != 'signed'
                               for rec in range(4) for sign in (0, 1))
            for layer in fs.layers(circ):
                used = []
                for inst in layer:
                    if inst.name == 'QUBIT_COORDS':
                        continue
                    used.extend(t.value for t in inst.targets_copy())
                    if inst.name == 'CX':
                        a0, a1 = [built['positions'][t.value] for t in inst.targets_copy()]
                        assert d4.adjacent(a0, a1)
                assert len(used) == len(set(used))
            reports.append({'sizes': [len(p.s_a), len(p.s_b)], 'basis': basis, **report})
    _metrics.record('four_d4_primitive_mismatch_count', 'd4_v_rev', problems,
                    {'cases': len(reports), 'reports': reports, 'production_acceptance': False})


def test_v_rev_detects_missing_uncompute_partial_leakage_and_sign():
    ab, aa, sa, sb = fixture()
    p = d4.Primitive(ab, aa, sa[:1], sb[:1])
    for basis in ('Z', 'X'):
        built = build(p, basis)
        assert d4.verify_primitive(built)['ok']
        cx_seen, no_uncompute = 0, stim.Circuit()
        for inst in built['circuit']:
            if inst.name == 'CX':
                cx_seen += 1
                if cx_seen == 4:
                    continue
            no_uncompute.append(inst)
        assert not d4.verify_primitive(dict(built, circuit=no_uncompute))['ok']
        flipped, done = stim.Circuit(), False
        for inst in built['circuit']:
            if inst.name in ('M', 'MX') and not done:
                flipped.append(inst.name, [stim.target_inv(inst.targets_copy()[0].value)])
                done = True
            else:
                flipped.append(inst)
        assert not d4.verify_primitive(dict(built, circuit=flipped))['ok']
    with pytest.raises(ValueError, match='live or occupied'):
        p.circuit(basis='Z', strip=p.support, region=p.support | p.ancillas,
                  live_data=p.support | {aa})
    with pytest.raises(ValueError, match='reservation'):
        p.circuit(basis='Z', strip=p.support, region=p.support, live_data=p.support)
    with pytest.raises(ValueError, match='include a strip'):
        p.circuit(basis='Z', strip=(), region=p.support | p.ancillas, live_data=p.support)


def test_real_d3c0w_domain_precheck():
    dom = fs.seam_domain(3, 0, 'W', 'g1o0kA', 'D3')
    assert dom['status'] == 'ok', dom
    reports = {}
    for level in ('D4a', 'D4b'):
        aug = d4.augmented_domain(dom, level)
        alg = d4.Algebra(aug)
        witness = alg.r_a_dual_witness()
        if witness:
            assert witness['w'] and all(witness['checks'].values()), witness
        reports[level] = {'single_centre_candidates': aug['d4_start'],
                          'two_centre_candidates': len(aug['d4_primitives']),
                          'strip_capable_sites': len(aug['strip']),
                          'R_a_dual_witness': witness, 'coverage': aug['coverage']}
        for j, p in enumerate(aug['d4_primitives'], aug['d4_start']):
            assert alg.roles_ok([j])
            assert set(aug['centres_of'][j]) == p.ancillas
    _metrics.record('four_d4_domain_tool_mismatch_count', 'd4_d3c0w_domain', [],
                    {'instance': 'd3 c0 W g1o0kA', 'levels': reports,
                     'status': 'domain diagnostic only; not physical acceptance'})


def test_milp_two_centre_roles_against_exhaustive_subsets():
    p, n, strip = (0, 0), (4, 0), (2, 0)
    c1, c2, aux1, aux2 = (1, 1), (3, 1), (1, -1), (3, -1)
    def code(name, q):
        return ci.Code(name, (q,), (), ci.pauli([(q, 'X')]), ci.pauli([(q, 'Z')]))
    dom = {'pw': code('P', p), 'nw': code('N', n), 'strip': [strip], 'capacity': 2,
           'zc': [ci.Tile(ci.pauli([(p, 'Z'), (strip, 'Z')]), c1),
                  ci.Tile(ci.pauli([(n, 'Z'), (strip, 'Z')]), c2)]}
    for roles, capacity in [([(c1, aux1), (c2, aux2)], 2),
                             ([(c1, strip), (c2, aux2)], 2),
                             ([(c1, aux1), (c2, aux1)], 1)]:
        alg = d4.Algebra(dict(dom, centres_of=roles, capacity=capacity))
        exact = [s for mask in range(4) if alg.roles_ok(s := [j for j in range(2) if mask >> j & 1])
                 and alg.r_a(s)]
        selected, info = d4.milp_selection(alg, time_limit=10)
        assert (selected is None) == (not exact)
        if exact:
            assert info['optimal']
            assert len(selected) == min(map(len, exact))
        else:
            assert info['status'] == 2


@pytest.mark.parametrize('level,rho', [('D4a', False), ('D4b', False), ('D4a', True), ('D4b', True)])
def test_real_d3c0w_algebra_search(tmp_path, level, rho):
    dom = d4.augmented_domain(fs.seam_domain(3, 0, 'W', 'g1o0kA', 'D3'), level, include_rho=rho)
    metrics = os.environ.get('COLLAB_METRICS_FILE')
    name = f'd4_d3c0w_{level}_rho{int(rho)}_search'
    checkpoint = Path(metrics).with_name(name+'_state.json') if metrics else tmp_path / 'state.json'
    result = d4.search_algebra(dom, unit=50, time_limit=30, checkpoint=checkpoint)
    if result['status'] == 'algebraic_candidate':
        assert result['two_centre_selected']
        assert result['algebra']['k'] == 1
        assert result['algebra']['in_span'] == ['Z_PZ_N']
        assert not result['physical_acceptance']
    _metrics.record('four_d4_search_tool_mismatch_count', name, [],
                    {'result': result, 'checkpoint': str(checkpoint),
                     'n_candidates': len(dom['zc']), 'n_two_centre': len(dom['d4_primitives']),
                     'coverage': dom['coverage'],
                     'status': 'bounded algebra search only; not a production certificate'})


def test_d3c0w_declared_placements(tmp_path):
    """Each pre-existing placement is held fixed during its D4 search.

    No neighbour is moved inside an evaluation and no placement is adopted.
    """
    metrics = os.environ.get('COLLAB_METRICS_FILE')
    folder = Path(metrics).parent if metrics else tmp_path
    reports = {}
    for cand in fs.CANDIDATES:
        if cand == 'g1o0kA':
            # Evaluated with both D4 levels and rho settings by the other node.
            continue
        dom = fs.seam_domain(3, 0, 'W', cand, 'D3')
        if dom['status'] != 'ok':
            reports[cand] = {'status': dom['status'], 'reason': dom.get('reason')}
        else:
            aug = d4.augmented_domain(dom, 'D4b', include_rho=True)
            result = d4.search_algebra(aug, unit=50, time_limit=30,
                                      checkpoint=folder / f'd4_d3c0W_{cand}_state.json')
            reports[cand] = {'status': result['status'], 'iterations': result.get('iterations'),
                             'selected': result.get('selected'), 'algebra': result.get('algebra'),
                             'n_two_centre': len(aug['d4_primitives'])}
        (folder / 'd4_declared_placement_progress.json').write_text(
            __import__('json').dumps(reports, indent=2)+'\n')
    _metrics.record('four_d4_search_tool_mismatch_count', 'd4_d3c0w_declared_placements', [],
                    {'placements': reports, 'status': 'search diagnostic; no production acceptance'})
