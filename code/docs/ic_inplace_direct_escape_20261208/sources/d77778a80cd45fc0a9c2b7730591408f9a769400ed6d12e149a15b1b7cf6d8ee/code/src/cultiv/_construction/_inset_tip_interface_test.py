"""Acceptance tests for the static grafted-interface searcher (plan R15, section 2.9).

Metric (COLLAB_METRICS_FILE, shots=4, seed=0; asserted exactly 0):
  tip_interface_search_selfcheck_mismatch_count = sum of
    (1) fixtures (a)-(d): expected status / termination / solutions / complete /
        nodes / rejection counters (hand derived, see docstrings) and, for (a)/(b),
        agreement with an independent brute-force oracle written in this file;
    (2) role partition invariants of the six Phase-I instances + the F25 counterexample;
    (3) family-B grammar fixtures (e) positive, (f1)-(f4) negative;
    (4) recorded fixed-set anticommuting pairs really anticommute, commuting entries commute;
    (5) every recorded solution re-checked with family-specific rules written here
        (independent edge re-extraction, numpy GF(2) rank, D1, logicals);
    (6) witness artifacts: validity (fresh re-verification) and X/Z completeness — no numeric gate;
    (7) ``_phase1_artifacts.verify`` passes on the real artifacts.
Search statuses and witness weights are reported as facts.
"""

import collections
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pytest
import stim

import cultiv
import gen
from gen import PauliMap, Tile
from cultiv import _phase1_artifacts as art
from cultiv._construction import _inset_tip_interface as tip
from cultiv._construction._escape_stage import make_hybrid_color_surface_code, make_post_escape_matchable_code
from cultiv._construction._surface_code import make_surface_code

METRIC_SHOTS = 4
METRIC_SEED = 0
_METRICS = collections.Counter()
_MISMATCH_KEY = 'tip_interface_search_selfcheck_mismatch_count'


def _record_metrics(values: dict[str, float]) -> None:
    for k, v in values.items():
        _METRICS[k] += v
    path = os.environ.get('COLLAB_METRICS_FILE')
    if not path:
        return
    p = Path(path)
    try:
        existing = json.loads(p.read_text())
        metrics = dict(existing.get('metrics', {}))
    except (OSError, ValueError):
        metrics = {}
    metrics.update({k: float(v) for k, v in _METRICS.items()})
    p.write_text(json.dumps({'metrics': metrics, 'shots': METRIC_SHOTS, 'seed': METRIC_SEED}, indent=2) + '\n')


def _report(section: str, data) -> None:
    path = os.environ.get('COLLAB_METRICS_FILE')
    if not path:
        return
    p = Path(path).with_name('tip_interface_report.json')
    try:
        existing = json.loads(p.read_text())
    except (OSError, ValueError):
        existing = {}
    existing.setdefault(section, []).append(data)
    p.write_text(json.dumps(existing, indent=1, default=str) + '\n')


def _add(n: int) -> None:
    _record_metrics({_MISMATCH_KEY: int(n)})


def canon(q):
    q = complex(q)
    return complex(round(q.real, 6) + 0.0, round(q.imag, 6) + 0.0)


def ck(q):
    q = canon(q)
    return (q.real, q.imag)


# ── independent edge extraction (test-local, not _ic_packing) ─────────────

_TIPS = {0: 0j, 1: 28 + 0j, 2: 14 + 14j, 3: 14 - 14j}


def _T(c, q):
    q = complex(q)
    return (q, 28 - q.conjugate(), -1j * q + (14 + 14j), 1j * q + (14 - 14j))[c]


def _L(c, q):
    return _T(c, q) - _T(c, 0)


_EDGE_CACHE: dict[int, frozenset] = {}


def independent_edges(dcolor: int) -> frozenset:
    """Standard P15 measure-data edges ∪ two-qubit gate edges of the four paper-layout E2E circuits."""
    if dcolor in _EDGE_CACHE:
        return _EDGE_CACHE[dcolor]
    edges = set()
    code = make_surface_code(15, 15)
    for t in code.tiles:
        for q in t.data_set:
            edges.add(frozenset((canon(t.measure_qubit), canon(q))))
    for c in range(4):
        circ = cultiv.make_end2end_cultivation_circuit(
            dcolor=dcolor, dsurface=15, basis='Y', r_growing=dcolor, r_end=5, inject_style='unitary',
            qubit_transform=lambda q, c=c: _L(c, q), _skip_layer_optimization=True)
        coords = {i: canon(complex(v[0], v[1]) + _TIPS[c]) for i, v in circ.get_final_qubit_coordinates().items()}
        for inst in circ.flattened():
            try:
                if not stim.gate_data(inst.name).is_two_qubit_gate:
                    continue
            except Exception:
                continue
            ts = inst.targets_copy()
            for a, b in zip(ts[::2], ts[1::2]):
                edges.add(frozenset((coords[a.qubit_value], coords[b.qubit_value])))
    _EDGE_CACHE[dcolor] = frozenset(edges)
    return _EDGE_CACHE[dcolor]


def _nbrs(edges):
    out = collections.defaultdict(set)
    for e in edges:
        a, b = tuple(e)
        out[a].add(b)
        out[b].add(a)
    return out


# ── fixture (a)/(b): real-source positive / negative ───────────────────────

Q_SPECS = [(3 - 2j, 'Z', {2 - 2j, 3 - 3j, 3 - 1j, 4 - 2j}), (2 - 3j, 'X', {2 - 2j, 3 - 3j}), (-1j, 'X', {0j, 1 - 1j})]
S_SITES = {0j, 1 - 1j, 2 - 2j, 3 - 3j, 3 - 1j, 4 - 2j}       # uv (0,0),(1,0),(2,0),(3,0),(2,1),(3,1)
EXPECT_A = dict(nodes=101, complete=12, d1=8, k=3, logical=0, solutions=1, status='found', reason='exhausted')
EXPECT_B = dict(nodes=45, complete=4, d1=4, k=0, logical=0, solutions=0, status='exhaustive_no_solution', reason='exhausted')


def _fixture_ab(remove_edge=None):
    h = make_hybrid_color_surface_code(dcolor=3, dsurface=15, obs_location='right')
    q_tiles = []
    for m, b, ds in Q_SPECS:
        matches = [t for t in h.tiles if canon(t.measure_qubit) == canon(m) and t.basis == b
                   and {canon(q) for q in t.data_set} == {canon(q) for q in ds}]
        assert len(matches) == 1, (m, b)
        q_tiles.append(matches[0])
    fixed = tuple(t for t in h.tiles if t.data_set and t not in q_tiles)
    edges = set(independent_edges(3))
    if remove_edge is not None:
        e = frozenset(canon(q) for q in remove_edge)
        assert e in edges
        edges.discard(e)
    lx, lz = h.logicals[0]
    ctx = tip.SearchContext(fixed=fixed, sites=tuple(canon(m) for m, _, _ in Q_SPECS), data_univ=h.data_set,
                            edges=frozenset(edges), sliver=S_SITES, logical_x=lx, logical_z=lz)
    return h, q_tiles, ctx


def _oracle(ctx: tip.SearchContext):
    """Independent brute force with the plan's semantics (S family only)."""
    nb = _nbrs(ctx.edges)
    fixed = [t.to_data_pauli_string() for t in ctx.fixed]
    options_per_site = []
    for m in ctx.sites:
        nbrs = sorted(nb[m] & ctx.data_univ, key=ck)
        opts = [None]
        for basis in 'XZ':
            for size in range(2, 5):
                for combo in itertools.combinations(nbrs, size):
                    opts.append(PauliMap({q: basis for q in combo}))
        options_per_site.append(opts)

    def commutes_all(p, assigned):
        return all(p.commutes(f) for f in fixed) and all(p.commutes(a) for a in assigned)

    nodes = complete = d1 = kk = lg = sols = 0
    qs = sorted(ctx.data_univ, key=ck)
    qi = {q: i for i, q in enumerate(qs)}
    n = len(qs)

    def row(p):
        r = np.zeros(2 * n, dtype=np.uint8)
        for q, b in p.items():
            if b in 'XY':
                r[qi[q]] = 1
            if b in 'ZY':
                r[n + qi[q]] = 1
        return r

    def rank(rows):
        m = np.array(rows, dtype=np.uint8) % 2
        r = 0
        for col in range(m.shape[1]):
            piv = next((i for i in range(r, m.shape[0]) if m[i, col]), None)
            if piv is None:
                continue
            m[[r, piv]] = m[[piv, r]]
            for i in range(m.shape[0]):
                if i != r and m[i, col]:
                    m[i] ^= m[r]
            r += 1
        return r

    fixed_rows = [row(p) for p in fixed]

    def rec(i, assigned):
        nonlocal nodes, complete, d1, kk, lg, sols
        if i == len(ctx.sites):
            complete += 1
            cov = {q: set() for q in ctx.sliver}
            for p in fixed + assigned:
                for q, b in p.items():
                    if q in cov:
                        cov[q].add(b)
            if any(cov[q] != {'X', 'Z'} and not ({'X', 'Z'} <= cov[q]) for q in ctx.sliver):
                d1 += 1
                return
            k = n - rank(fixed_rows + [row(p) for p in assigned])
            if k != 1:
                kk += 1
                return
            if any(not (ctx.logical_x.commutes(p) and ctx.logical_z.commutes(p)) for p in assigned):
                lg += 1
                return
            sols += 1
            return
        for opt in options_per_site[i]:
            nodes += 1
            if opt is None:
                rec(i + 1, assigned)
            elif commutes_all(opt, assigned):
                rec(i + 1, assigned + [opt])

    rec(0, [])
    return dict(nodes=nodes, complete=complete, d1=d1, k=kk, logical=lg, solutions=sols)


def _compare(res: tip.SearchResult, expect: dict, oracle: dict | None, label: str) -> int:
    got = dict(nodes=res.nodes_visited, complete=res.complete_evaluated, d1=res.rejected_d1, k=res.rejected_k,
               logical=res.rejected_logical, solutions=res.solutions_found, status=res.status,
               reason=res.termination_reason)
    bad = [k for k in expect if got[k] != expect[k]]
    bad_oracle = [k for k in oracle if got[k] != oracle[k]] if oracle else []
    print(f'[{label}] got={got} expected={expect} oracle={oracle} mismatch={bad} oracle_mismatch={bad_oracle}')
    _report('fixtures', {'fixture': label, 'got': got, 'expected': expect, 'oracle': oracle,
                         'mismatch': bad, 'oracle_mismatch': bad_oracle})
    return len(bad) + len(bad_oracle)


def test_fixture_a_real_source_positive():
    h, q_tiles, ctx = _fixture_ab()
    n = 0
    # existence / non-occupancy / grammar membership / fixed commutation asserted before the expectation
    assert not ctx.fixed_anticommuting_pairs()
    for t in q_tiles:
        assert canon(t.measure_qubit) in ctx.sites
        opts = tip.enumerate_options(ctx, t.measure_qubit, (), ('S',))
        keys = {o.key() for o in opts}
        cand = tip.Option('S', (tip.CandidateTile(canon(t.measure_qubit), t.basis,
                                                   tuple(sorted((canon(q) for q in t.data_set), key=ck)), 'S'),))
        assert cand.key() in keys, t
        assert tip.validate_option(cand, ctx) is None
    res = tip.search(ctx, families=('S',))
    n += _compare(res, EXPECT_A, _oracle(ctx), 'fixture-a')
    # the unique solution is the original assignment
    if res.solutions_found == 1:
        sol = {(ck(t.measure), t.basis, tuple(ck(q) for q in t.support)) for t in res.solutions[0]}
        orig = {(ck(t.measure_qubit), t.basis, tuple(sorted(ck(q) for q in t.data_set))) for t in q_tiles}
        if sol != orig:
            n += 1
    _add(n)
    assert n == 0


def test_fixture_b_real_source_negative():
    h, q_tiles, ctx = _fixture_ab(remove_edge=(3 - 2j, 3 - 3j))
    n = 0
    # Z@2-3i{(2,0),(3,0)} is grammar-allowed but pruned by anticommutation with F
    opts = tip.enumerate_options(ctx, 2 - 3j, (), ('S',))
    z_cand = tip.Option('S', (tip.CandidateTile(canon(2 - 3j), 'Z', (canon(2 - 2j), canon(3 - 3j)), 'S'),))
    assert z_cand.key() in {o.key() for o in opts}, 'grammar must allow the candidate'
    assert tip.validate_option(z_cand, ctx) is None
    anti = ctx.anticommutes_fixed(z_cand.tiles[0].pauli())
    assert anti, 'the candidate must be pruned by F (anticommutation), not by the grammar'
    anti_measures = {ck(ctx.fixed[i].measure_qubit) for i in anti}
    assert ck(4 - 3j) in anti_measures and ck(2 - 1j) in anti_measures, anti_measures   # X@(3.5,0.5)uv, triangle X
    # the removed edge changes the neighbourhood of 3-2i only
    assert canon(3 - 3j) not in ctx.neighbours(3 - 2j)
    res = tip.search(ctx, families=('S',))
    n += _compare(res, EXPECT_B, _oracle(ctx), 'fixture-b')
    _add(n)
    assert n == 0


# ── fixture (c): synthetic truth table and limits ─────────────────────────

def _fixture_c():
    ctx = tip.SearchContext(fixed=(), sites=(-1j, 1 - 1j), data_univ=frozenset({0j, 1 + 0j}),
                            edges=frozenset({frozenset((-1j, 0j)), frozenset((-1j, 1 + 0j)),
                                             frozenset((1 - 1j, 0j)), frozenset((1 - 1j, 1 + 0j))}),
                            sliver=frozenset(), logical_x=PauliMap(xs=[0j]), logical_z=PauliMap(zs=[0j, 1 + 0j]))
    return ctx


def test_fixture_c_synthetic_truth_table_and_limits():
    ctx = _fixture_c()
    n = 0
    for m in ctx.sites:
        opts = tip.enumerate_options(ctx, m, (), ('S',))
        kinds = [(o.kind, o.tiles[0].basis if o.tiles else None) for o in opts]
        if kinds != [('none', None), ('S', 'X'), ('S', 'Z')]:
            n += 1
    assert PauliMap(xs=[0j, 1]).commutes(PauliMap(zs=[0j, 1]))
    res = tip.search(ctx)
    n += _compare(res, dict(nodes=12, complete=9, d1=0, k=3, logical=3, solutions=3, status='found', reason='exhausted'),
                  None, 'fixture-c')
    sols = {tuple((t.basis if t else None) for t in (dict((ck(s.measure), s) for s in sol).get(ck(m)) for m in ctx.sites))
            for sol in res.solutions}
    if sols != {(None, 'X'), ('X', None), ('X', 'X')}:
        n += 1
    r1 = tip.search(ctx, max_complete=1)
    n += _compare(r1, dict(complete=1, solutions=0, status='candidate_limit', reason='candidate_limit'), None, 'fixture-c-limit1')
    r2 = tip.search(ctx, max_complete=2)
    n += _compare(r2, dict(complete=2, solutions=1, status='candidate_limit', reason='candidate_limit'), None, 'fixture-c-limit2')
    r3 = tip.search(ctx, max_nodes=1)
    n += _compare(r3, dict(nodes=2, complete=0, solutions=0, status='node_limit', reason='node_limit'), None, 'fixture-c-node1')
    r4 = tip.search(ctx, stop_at_first=True)
    n += _compare(r4, dict(complete=2, solutions=1, status='found', reason='first_solution'), None, 'fixture-c-first')
    if r4.first_solution_complete_index != 2:
        n += 1
    _add(n)
    assert n == 0


# ── fixture (d): tool / serialisation errors are explicit, never success ──

def test_fixture_d_error_paths(tmp_path):
    n = 0
    target = tmp_path / 'broken.json'
    with pytest.raises(TypeError):
        art.write_artifact(target, {'data': object()})
    if target.exists() or list(tmp_path.iterdir()):
        n += 1
    broken = gen.StabilizerCode(stabilizers=gen.Patch([]), logicals=[])
    row = tip.witness_search(broken, 'X')
    if row['status'] != 'error' or 'message' not in row or row.get('weight') is not None:
        n += 1
    assert row['status'] not in ('found_verified', 'unknown_within_limits')
    _add(n)
    assert n == 0


# ── fixtures (e)/(f): family-B grammar (unit tests of the grammar, not code/k=1 certification) ──

def _fixture_b_family(edges=None, fixed=()):
    if edges is None:
        edges = {frozenset((0j, 1 + 0j)), frozenset((0j, 1j)), frozenset((1 + 0j, 2 + 0j))}
    return tip.SearchContext(fixed=tuple(fixed), sites=(0j, 1 + 0j), data_univ=frozenset({1j, 2 + 0j, 3 + 0j}),
                             edges=frozenset(edges), sliver=frozenset(), logical_x=PauliMap(), logical_z=PauliMap(),
                             bell_dir=1 + 0j)


def _b_option(x_support, z_support):
    return tip.Option('B', (tip.CandidateTile(0j, 'X', tuple(sorted(x_support, key=ck)), 'B', 1 + 0j),
                            tip.CandidateTile(1 + 0j, 'Z', tuple(sorted(z_support, key=ck)), 'B', 0j)))


def test_fixture_e_family_b_positive():
    ctx = _fixture_b_family()
    n = 0
    assert ctx.neighbours(0j) & ctx.data_univ == {1j}
    assert ctx.neighbours(1 + 0j) & ctx.data_univ == {2 + 0j}
    opt = _b_option({1j, 2 + 0j}, {1j, 2 + 0j})
    if tip.validate_option(opt, ctx) is not None:
        n += 1
    # the same support read as a family-S tile at 0 is rejected (2 ∉ N_H(0))
    s_opt = tip.Option('S', (tip.CandidateTile(0j, 'X', (1j, 2 + 0j), 'S'),))
    if tip.validate_option(s_opt, ctx) != 'support_outside_neighbourhood':
        n += 1
    # a single-neighbourhood rule would wrongly reject the B pair: shown explicitly
    single_rule_ok = set(opt.tiles[0].support) <= ctx.neighbours(0j) and set(opt.tiles[1].support) <= ctx.neighbours(1 + 0j)
    if single_rule_ok:
        n += 1
    gen_opts = tip.enumerate_options(ctx, 0j, (), ('S', 'B'))
    if opt.key() not in {o.key() for o in gen_opts}:
        n += 1
    if any(o.kind == 'S' for o in gen_opts):   # no S candidate of weight >= 2 exists at site 0
        n += 1
    _add(n)
    assert n == 0


def test_fixture_f_family_b_negatives():
    n = 0
    # f1: data 3 outside the union neighbourhood
    ctx = _fixture_b_family()
    if tip.validate_option(_b_option({1j, 2 + 0j, 3 + 0j}, {1j, 2 + 0j}), ctx) != 'support_outside_neighbourhood':
        n += 1
    # f2: Bell edge {0,1} missing
    ctx2 = _fixture_b_family(edges={frozenset((0j, 1j)), frozenset((1 + 0j, 2 + 0j))})
    if tip.validate_option(_b_option({1j, 2 + 0j}, {1j, 2 + 0j}), ctx2) != 'bell_edge_missing':
        n += 1
    if any(o.kind == 'B' for o in tip.enumerate_options(ctx2, 0j, (), ('S', 'B'))):
        n += 1
    # f3: ancilla 1 occupied by a fixed tile Z@1 {2}
    fixed_tile = Tile(bases='Z', data_qubits=[2 + 0j], measure_qubit=1 + 0j, flags={'basis=Z'})
    ctx3 = _fixture_b_family(fixed=(fixed_tile,))
    occupied_fixed = {canon(t.measure_qubit) for t in ctx3.fixed}
    if tip.validate_option(_b_option({1j, 2 + 0j}, {1j, 2 + 0j}), ctx3, occupied_fixed) != 'ancilla_occupied':
        n += 1
    # f4: isolated occupancy check with an explicit occupancy input (plan-19 F30 resolution):
    # site 0 is declared occupied; the only rejection reason must be the duplicate occupancy.
    ctx4 = _fixture_b_family()
    opt = _b_option({1j, 2 + 0j}, {1j, 2 + 0j})
    if tip.validate_option(opt, ctx4) is not None:            # grammar itself accepts
        n += 1
    if tip.check_occupancy(opt, {0j}) != 'ancilla_occupied':
        n += 1
    if tip.validate_option(opt, ctx4, {0j}) != 'ancilla_occupied':
        n += 1
    if tip.check_occupancy(opt, set()) is not None:
        n += 1
    _add(n)
    assert n == 0


# ── role partition invariants and the F25 counterexample ──────────────────

def test_role_partition_invariants_and_f25():
    n = 0
    for label in tip.INSTANCE_LABELS:
        inst = tip.cached_instance(label)
        bad = [k for k, v in inst.invariants.items() if not v]
        if bad:
            n += len(bad)
        print(f'[partition] {label}: invariants={inst.invariants} counts={ {k: len(v) for k, v in inst.sets.items()} } '
              f'classes={ {k: len(v) for k, v in inst.tile_classes.items()} } fixed_pairs={len(inst.fixed_pairs)}')
        _report('partition', {'label': label, 'invariants': inst.invariants,
                              'counts': {k: len(v) for k, v in inst.sets.items()},
                              'classes': {k: len(v) for k, v in inst.tile_classes.items()},
                              'fixed_pairs': len(inst.fixed_pairs)})
    inst = tip.cached_instance('d3-P1-P15')
    # source Z ancilla 2 and triangle measure 2-i shift to 3-i (uv (2,1), a patch data site) and 3-2i
    if canon(3 - 1j) not in inst.sets['C_a']:
        n += 1
    if canon(3 - 2j) not in inst.sets['anc_full_R']:
        n += 1
    zt = [t for t in inst.patch.tiles if canon(t.measure_qubit) == canon(3 - 2j)]
    assert len(zt) == 1 and zt[0].basis == 'Z' and canon(3 - 1j) in {canon(q) for q in zt[0].data_set}
    m = canon(3 - 2j)
    if m not in inst.tile_classes['Drop'] or m not in inst.tile_classes['Q_patch']:
        n += 1
    if m in inst.tile_classes['Q_eff'] or m in inst.tile_classes['F_patch']:
        n += 1
    for mm in (2 - 1j, 3 + 0j, 4 - 1j, 3 - 2j):
        if canon(mm) not in inst.tile_classes['Drop']:
            n += 1
    _add(n)
    assert n == 0


# ── recorded artifacts: fixed pairs, solutions, witnesses, verify ──────────

def _load(name):
    path = art.PHASE1_DIR / name
    assert path.exists(), f'artifact missing: {path}'
    return art.read_artifact(path)


def _independent_solution_check(inst: tip.Instance, tiles: list[tip.CandidateTile], edges) -> list[str]:
    """Family-specific grammar + occupancy + roles + D1 + commutation + rank + logicals (test-local)."""
    problems = []
    nb = _nbrs(edges)
    M = inst.sets['M']
    D = inst.sets['D_univ']
    A_fixed = inst.sets['A_fixed']
    measures = [canon(t.measure) for t in tiles]
    if len(set(measures)) != len(measures):
        problems.append('duplicate measure')
    by_m = {canon(t.measure): t for t in tiles}
    for t in tiles:
        m = canon(t.measure)
        supp = {canon(q) for q in t.support}
        if m not in M:
            problems.append('measure not in M')
        if m in D or m in A_fixed:
            problems.append('measure is a data or fixed-ancilla site')
        if not supp <= D:
            problems.append('support not data-only')
        if supp & (set(measures) | A_fixed):
            problems.append('support touches an ancilla site')
        if t.family == 'S':
            if not (2 <= len(supp) <= 4) or not supp <= nb[m]:
                problems.append('S grammar')
        elif t.family == 'B':
            partner = canon(t.measure + inst.context.bell_dir) if t.basis == 'X' else canon(t.measure - inst.context.bell_dir)
            pt = by_m.get(partner)
            if pt is None or pt.family != 'B' or pt.basis == t.basis:
                problems.append('B partner missing')
                continue
            if frozenset((m, partner)) not in edges:
                problems.append('B bell edge missing')
            if not (2 <= len(supp) <= 6) or not supp <= (nb[m] | nb[partner]):
                problems.append('B grammar')
        else:
            problems.append('unknown family')
    fixed = [t.to_data_pauli_string() for t in inst.context.fixed]
    paulis = [t.pauli() for t in tiles]
    for i, p in enumerate(paulis):
        if any(p.anticommutes(f) for f in fixed):
            problems.append(f'tile {i} anticommutes with F')
        for j in range(i + 1, len(paulis)):
            if p.anticommutes(paulis[j]):
                problems.append('tiles anticommute')
    cov = {q: set() for q in inst.sets['S']}
    for p in fixed + paulis:
        for q, b in p.items():
            if q in cov:
                cov[q].add(b)
    if any(not ({'X', 'Z'} <= v) for v in cov.values()):
        problems.append('D1')
    qs = sorted(D, key=ck)
    qi = {q: i for i, q in enumerate(qs)}
    nq = len(qs)
    rows = np.zeros((len(fixed) + len(paulis), 2 * nq), dtype=np.uint8)
    for r, p in enumerate(fixed + paulis):
        for q, b in p.items():
            if b in 'XY':
                rows[r, qi[q]] = 1
            if b in 'ZY':
                rows[r, nq + qi[q]] = 1
    rank = _gf2_rank_numpy(rows)
    if nq - rank != 1:
        problems.append(f'k={nq - rank}')
    lx, lz = inst.context.logical_x, inst.context.logical_z
    if any(not (lx.commutes(p) and lz.commutes(p)) for p in paulis):
        problems.append('logical')
    return problems


def _gf2_rank_numpy(m: np.ndarray) -> int:
    m = m.copy() % 2
    r = 0
    rows, cols = m.shape
    for col in range(cols):
        piv = None
        for i in range(r, rows):
            if m[i, col]:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            m[[r, piv]] = m[[piv, r]]
        mask = m[:, col].astype(bool)
        mask[r] = False
        m[mask] ^= m[r]
        r += 1
        if r == rows:
            break
    return r


def test_search_artifacts_fixed_pairs_and_solutions():
    n = 0
    for label in tip.INSTANCE_LABELS:
        payload = _load(art.search_artifact_name(label))
        inst = tip.cached_instance(label)
        data = payload['data']
        rec = data['instance']
        fixed_tiles = [tip._tile_from_json(r) for r in rec['fixed_tiles']]
        paulis = [t.to_data_pauli_string() for t in fixed_tiles]
        recorded_pairs = {(p['i'], p['j']) for p in rec['fixed_anticommuting_pairs']}
        actual_pairs = set()
        for i in range(len(paulis)):
            for j in range(i + 1, len(paulis)):
                if paulis[i].anticommutes(paulis[j]):
                    actual_pairs.add((i, j))
        if recorded_pairs != actual_pairs:
            n += 1
        for i, j in recorded_pairs:
            if not paulis[i].anticommutes(paulis[j]):
                n += 1
        search = data['search']
        status = search['status']
        if status not in tip.COMPLETED_STATUSES:      # not_run / error are not completed investigations (F35)
            n += 1
        if status == 'candidate_limit' and search.get('complete_evaluated') != tip.SEARCH_LIMITS['max_complete']:
            n += 1
        if status == 'node_limit' and not search.get('nodes_visited', 0) > tip.SEARCH_LIMITS['max_nodes']:
            n += 1
        if search.get('limits') != dict(tip.SEARCH_LIMITS):
            n += 1
        if (search.get('solutions_found', 0) + search.get('rejected_d1', 0) + search.get('rejected_k', 0)
                + search.get('rejected_logical', 0)) != search.get('complete_evaluated'):
            n += 1
        if (status == 'fixed_set_inconsistent') != bool(actual_pairs):
            n += 1
        edges = independent_edges(inst.dcolor)
        rec_edges = {frozenset(canon(complex(*q)) for q in e) for e in rec['edges_xy']}
        if rec_edges != edges:
            n += 1
        for s_idx, sol in enumerate(search.get('solutions', [])):
            tiles = [tip.CandidateTile.from_json(r) for r in sol['tiles']]
            problems = _independent_solution_check(inst, tiles, edges)
            if problems:
                n += len(problems)
                print(f'[solution] {label} #{s_idx}: {problems}')
        if len(search.get('solutions', [])) != search.get('solutions_found'):
            n += 1
        print(f"[artifact] {label}: status={status} reason={search.get('termination_reason')} "
              f"solutions={search.get('solutions_found')} complete={search.get('complete_evaluated')} "
              f"nodes={search.get('nodes_visited')} d1/k/logical={search.get('rejected_d1')}/{search.get('rejected_k')}/"
              f"{search.get('rejected_logical')} fixed_pairs={len(actual_pairs)} "
              f"opdef={rec['operator_def_collisions']['anticommuting_pairs']}/{rec['operator_def_collisions']['role_conflicts']}")
        _report('artifact', {'label': label, 'status': status, 'reason': search.get('termination_reason'),
                             'solutions': search.get('solutions_found'), 'complete': search.get('complete_evaluated'),
                             'nodes': search.get('nodes_visited'), 'rejected_d1': search.get('rejected_d1'),
                             'rejected_k': search.get('rejected_k'), 'rejected_logical': search.get('rejected_logical'),
                             'fixed_pairs': len(actual_pairs), 'passes': [p.get('status') for p in search.get('passes', [])],
                             'operator_def_collisions': {k: rec['operator_def_collisions'][k]
                                                         for k in ('anticommuting_pairs', 'role_conflicts')}})
    _add(n)
    assert n == 0


def _fresh_code(payload):
    if payload['artifact'] == 'witness':
        d, ds, kind = tip.WITNESS_CODES[payload['inputs']['code']]
        if kind == 'hybrid_right':
            return make_hybrid_color_surface_code(dcolor=d, dsurface=ds, obs_location='right')
        return make_post_escape_matchable_code(dcolor=d, dsurface=ds)
    inst = tip.cached_instance(payload['inputs']['label'])
    tiles = [tip.CandidateTile.from_json(r) for r in payload['data']['solution']['tiles']]
    return gen.StabilizerCode(stabilizers=gen.Patch(list(inst.context.fixed) + [t.to_tile() for t in tiles]),
                              logicals=[(inst.context.logical_x, inst.context.logical_z)])


def test_witness_artifacts_validity_and_completeness():
    n = 0
    names = [art.witness_artifact_name(c) for c in tip.WITNESS_CODES]
    for label in tip.INSTANCE_LABELS:
        p = art.PHASE1_DIR / art.candidate_witness_name(label)
        if p.exists():
            names.append(p.name)
    rows = []
    for name in names:
        payload = _load(name)
        code = _fresh_code(payload)
        for basis in ('X', 'Z'):
            row = payload['data']['witness'].get(basis)
            if row is None:
                n += 1
                continue
            if row['status'] not in ('found_verified', 'unknown_within_limits'):
                n += 1
                continue
            if row['status'] == 'found_verified':
                pauli = PauliMap({canon(complex(x, y)): p for x, y, p in row['pauli_xy']})
                obs = code.with_observables_from_basis(basis).logicals[0]
                ok = all(pauli.commutes(t.to_data_pauli_string()) for t in code.tiles if t.data_set) and pauli.anticommutes(obs)
                if not ok or row['weight'] != len(pauli):
                    n += 1
            rows.append({'artifact': name, 'basis': basis, 'status': row['status'], 'weight': row.get('weight')})
            print(f"[witness] {name} {basis}: {row['status']} weight={row.get('weight')} (validated upper bound; no numeric gate)")
    _report('witness', rows)
    _add(n)
    assert n == 0


def test_phase1_verify_passes():
    report = art.verify()
    for p in report.problems:
        print(f'[verify] {p}')
    _add(len(report.problems))
    assert report.ok, report.problems


def test_metric_total_is_zero():
    """Final assertion of the integer metric after all contributions above."""
    observed = int(_METRICS[_MISMATCH_KEY])
    _record_metrics({})
    assert isinstance(observed, int) and observed >= 0
    assert observed == 0
