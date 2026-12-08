"""Paper 4-corner layout: baseline re-extraction and whole-patch packing envelopes (plan-10 R1–R4).

Stage-0 geometry only.  The paper corner placement (``T_c(q) = L_c(q) + tip_c``,
no inward shift), the four IC rectangles, the winner staying at its corner and
the grafted Escape are kept exactly as in the current sources.  Nothing here
activates a qubit, builds a packed circuit, or changes any cost: padding and
envelope sites are reservations, not active resources.

Sets (all physical positions, reported in ``(u, v)``; see ``cultiv._ic_packing``)
-------------------------------------------------------------------------------
* ``ic[c]``         gate support of the IC chunks placed at corner c (paper layout).
* ``loser_reset[w]`` union of the other corners' IC supports (reset after winner w is chosen).
* ``escape[c][s]``  gate support of Escape chunk s of corner c, s in
  growth / hybrid_transition / hybrid_rounds / matchable_transition / matchable_rounds.
* ``H4E2E``         union of the four paper E2E circuits (485 / 510 sites for d3 / d5).
* edges             the actual two-qubit gate edges of ``ic[c]`` and ``escape[c][s]`` and of
  H4E2E are stored next to the sites (``sets_uv.edges``); loser reset has no edges.
* protrusion        ``H4E2E \\ B449`` (36 / 61): positions outside the standard d15 patch.
  These are NOT additional qubits of a packed construction and NOT an IC-only overhang.

Envelope problem (R3)
---------------------
Candidate ``E = (u0, v0, Du, Dv)``: data sites ``u in [u0, u0+Du-1]``, ``v in
[v0, v0+Dv-1]`` (integers) and measure sites ``[u0-.5, u0+Du-.5] x [v0-.5,
v0+Dv-.5]`` (half integers); ``Du*Dv + (Du+1)(Dv+1)`` reserved lattice sites.
Constraint: every H4E2E site lies in E.  Objective: (reserved sites, Du*Dv),
lexicographic.  Families: rectangle, square (Du == Dv).  Search domain: Du, Dv
in 1..24, u0, v0 in -4..4, enumerated exhaustively (containment is separable
in u and v, both enumerated point by point).  Minimality is claimed only
within this family/domain/objective; the bounding-box lower bound and the
violating site of every one-unit-smaller candidate are recorded.  A
configuration needing sites outside E only yields "the minimum circumscribed
envelope of that configuration".

Code compatibility (R4)
-----------------------
Winner type: absolute colouring of the winner's shingle bulk tiles (A: basis Z
iff ``floor(cu)+floor(cv)`` even) and the bases of its distinguishing boundary
slots.  ``P_c`` = corner c's standard frame rectangle code ``(A, standard)`` on
``T_c^{-1}(E)`` moved by ``T_c``; ``P* = (A, standard)`` on E.  The exact
distances of P* are static code distances (graphlike BFS), not a circuit fault
distance of any packed construction (none exists in Stage 0).
"""

from __future__ import annotations

import functools
import itertools
import math
from typing import Any, Iterable

import gen
from cultiv import _ic_packing as geo
from cultiv._construction import _common_interface as ci

DSURFACE = 15
DCOLORS = (3, 5)
ESCAPE_STAGES = ('growth', 'hybrid_transition', 'hybrid_rounds', 'matchable_transition', 'matchable_rounds')
STAGE_ORDER = ('ic', 'loser_reset') + ESCAPE_STAGES
FAMILIES = ('rect', 'square')
SEARCH_DOMAIN = {'size_min': 1, 'size_max': 24, 'origin_min': -4, 'origin_max': 4}
REFERENCE_ENVELOPES = {          # operator probe values (operator-paper-envelope-probe.json)
    'rect': (-1, -1, 16, 17),
    'square_a': (-2, -1, 17, 17),
    'square_b': (-1, -1, 17, 17),
}
GEOMETRY_INPUTS = {
    'dsurface': DSURFACE, 'corner_frames': 'T_c(q)=L_c(q)+tip_c, L=(id,-conj,-i q,+i q), tips (0,28,14+14i,14-14i)',
    'shift': [0.0, 0.0], 'e2e_params': dict(geo.E2E_PARAMS), 'r_growing': 'dcolor',
    'escape_stages': list(ESCAPE_STAGES), 'stage_order': list(STAGE_ORDER), 'families': list(FAMILIES),
    'search_domain': dict(SEARCH_DOMAIN), 'reference_envelopes': {k: list(v) for k, v in REFERENCE_ENVELOPES.items()},
    'sampler': {'basis': 'Y', 'r_end': 5, 'inject_style': 'unitary', 'noise_strength': 1e-3},
}

uv = geo.uv
canon = geo.canon


def uvs(points: Iterable[complex]) -> list[list[float]]:
    return [list(p) for p in sorted(uv(q) for q in points)]


def uv_edges(edges: Iterable[frozenset]) -> list[list[list[float]]]:
    """Two-qubit gate edges as sorted (u, v) endpoint pairs, sorted."""
    return sorted(sorted(list(uv(q)) for q in e) for e in edges)


def _is_int(x: float) -> bool:
    return float(x) == math.floor(x)


# ── corner frames / IC / Escape stage supports ───────────────────────────

def corner_frames() -> dict[str, Any]:
    from cultiv._decoding._shared_qubit_sampler import _COMBINED_TRANSFORMS
    probes = (1, 1j, 2 + 3j, -1.5 + 0.5j)
    same = all(canon(geo.place(c, DSURFACE, q, 0j)) == canon(_COMBINED_TRANSFORMS[c](q))
               for c in range(4) for q in probes)
    return {'linear_matrices_xy': [geo.linear_matrix(c) for c in range(4)],
            'tips_xy': [geo.xy(geo.corner_tip(c, DSURFACE)) for c in range(4)],
            'equal_to_sampler_combined_transforms': same, 'inward_shift_used': False}


def ic_sets(dcolor: int) -> dict[int, dict[str, Any]]:
    p = geo.placement(dcolor, DSURFACE, 0j)
    return {c['corner']: c for c in p['corners']}


@functools.lru_cache(maxsize=None)
def escape_stage_sets(dcolor: int, c: int) -> dict[str, tuple[frozenset, frozenset]]:
    from cultiv._construction._escape_stage import make_color_code_to_big_matchable_code_escape_chunks
    chunks = make_color_code_to_big_matchable_code_escape_chunks(
        dcolor=dcolor, dsurface=DSURFACE, basis=geo.E2E_PARAMS['basis'], r_growing=dcolor,
        r_end=geo.E2E_PARAMS['r_end'], qubit_transform=lambda q: geo.corner_linear(c, q))
    if len(chunks) != 1 + len(ESCAPE_STAGES):
        raise ValueError(f'unexpected Escape chunk layout: {len(chunks)} chunks')
    tip = geo.corner_tip(c, DSURFACE)
    out = {}
    for label, ch in zip(ESCAPE_STAGES, chunks[1:]):
        sites: set = set()
        edges: set = set()
        for leaf in geo._leaves([ch]):
            s, e = geo.gate_support(leaf.circuit, {i: q for q, i in leaf.q2i.items()})
            sites |= {canon(q + tip) for q in s}
            edges |= {frozenset(canon(q + tip) for q in ed) for ed in e}
        out[label] = (frozenset(sites), frozenset(edges))
    return out


def stage_sets(dcolor: int) -> dict[str, Any]:
    ic = ic_sets(dcolor)
    corners = {}
    for c in range(4):
        esc = escape_stage_sets(dcolor, c)
        corners[c] = {'ic': ic[c]['sites'], **{k: v[0] for k, v in esc.items()},
                      'ic_edges': ic[c]['edges'], 'escape_edges': {k: v[1] for k, v in esc.items()}}
    loser = {w: frozenset().union(*(ic[c]['sites'] for c in range(4) if c != w)) for w in range(4)}
    for w in range(4):
        corners[w]['loser_reset'] = loser[w]
    return {'corners': corners, 'loser_reset': loser}


# ── baseline numbers / identities ─────────────────────────────────────────

def baseline(dcolor: int, sets: dict[str, Any]) -> dict[str, Any]:
    std_sites, _ = geo.standard_patch(DSURFACE)
    env = geo.envelope_sites(DSURFACE)
    hull = geo.standard_hull(DSURFACE)
    union_sites, union_edges = geo.h4e2e(dcolor)
    pts = [uv(q) for q in union_sites]
    per_corner = []
    for c in range(4):
        fp = geo.corner_footprint(dcolor, DSURFACE, c, 0j)
        per_corner.append({'corner': c, 'declared': len(fp['declared']), 'gate_sites': len(fp['sites']),
                           'declared_equals_gate_sites': fp['declared'] == fp['sites']})
    return {
        'B449': len(std_sites), 'union_sites': len(union_sites), 'union_edges': len(union_edges),
        'outside_B449': len(union_sites - std_sites), 'outside_B481': len(union_sites - env),
        'outside_Hull': sum(not geo.in_hull(q, hull) for q in union_sites),
        'union_bounds_uv': [min(p[0] for p in pts), max(p[0] for p in pts), min(p[1] for p in pts), max(p[1] for p in pts)],
        'per_corner': per_corner,
        'protrusion_uv': uvs(union_sites - std_sites),
        'note': 'outside_B449 counts positions outside the standard d15 used_set; it is NOT a number of added '
                'qubits of a packed construction and NOT an IC-only overhang',
    }


def partition_identities(dcolor: int, sets: dict[str, Any]) -> dict[str, Any]:
    std_sites, _ = geo.standard_patch(DSURFACE)
    union_sites, _ = geo.h4e2e(dcolor)
    rows = []
    for c in range(4):
        fp = geo.corner_footprint(dcolor, DSURFACE, c, 0j)
        parts = [sets['corners'][c][k] for k in ('ic',) + ESCAPE_STAGES]
        rows.append({'identity': f'corner {c}: E2E gate sites == IC ∪ Escape stages',
                     'holds': fp['sites'] == frozenset().union(*parts), 'lhs': len(fp['sites']),
                     'rhs': len(frozenset().union(*parts))})
    all_c = frozenset().union(*(sets['corners'][c][k] for c in range(4) for k in ('ic',) + ESCAPE_STAGES))
    rows.append({'identity': 'union over corners and stages == H4E2E', 'holds': all_c == union_sites,
                 'lhs': len(all_c), 'rhs': len(union_sites)})
    prot = union_sites - std_sites
    first: dict[str, int] = {}
    seen: set = set()
    for k in STAGE_ORDER:
        s = frozenset().union(*(sets['corners'][c][k] for c in range(4))) & prot
        first[k] = len(s - seen)
        seen |= s
    rows.append({'identity': 'protrusion partitioned by first-use stage sums to |H4E2E \\ B449|',
                 'holds': sum(first.values()) == len(prot) and seen == prot, 'lhs': sum(first.values()),
                 'rhs': len(prot), 'by_stage': first})
    rows.append({'identity': '|H4E2E ∩ B449| + |H4E2E \\ B449| == |H4E2E|',
                 'holds': len(union_sites & std_sites) + len(prot) == len(union_sites),
                 'lhs': len(union_sites & std_sites) + len(prot), 'rhs': len(union_sites)})
    _, union_edges = geo.h4e2e(dcolor)
    for c in range(4):
        fp = geo.corner_footprint(dcolor, DSURFACE, c, 0j)
        parts = [sets['corners'][c]['ic_edges'], *sets['corners'][c]['escape_edges'].values()]
        rows.append({'identity': f'corner {c}: E2E gate edges == IC edges ∪ Escape stage edges',
                     'holds': fp['edges'] == frozenset().union(*parts), 'lhs': len(fp['edges']),
                     'rhs': len(frozenset().union(*parts))})
    all_e = frozenset().union(*(sets['corners'][c]['ic_edges'] for c in range(4)),
                              *(e for c in range(4) for e in sets['corners'][c]['escape_edges'].values()))
    rows.append({'identity': 'edge union over corners and stages == H4E2E edges', 'holds': all_e == union_edges,
                 'lhs': len(all_e), 'rhs': len(union_edges)})
    ic_union = frozenset().union(*(sets['corners'][c]['ic'] for c in range(4)))
    rows.append({'identity': 'loser reset sets ⊆ IC union and disjoint from the winner IC',
                 'holds': all(sets['loser_reset'][w] <= ic_union and not (sets['loser_reset'][w] & sets['corners'][w]['ic'])
                              for w in range(4)), 'lhs': None, 'rhs': None})
    per_stage = {k: [len(sets['corners'][c][k]) for c in range(4)] for k in STAGE_ORDER}
    per_stage_out = {k: [len(sets['corners'][c][k] - std_sites) for c in range(4)] for k in STAGE_ORDER}
    winner_exec = {w: len(ic_union | frozenset().union(*(sets['corners'][w][k] for k in ESCAPE_STAGES)))
                   for w in range(4)}
    return {'identities': rows, 'all_hold': all(r['holds'] for r in rows), 'stage_sizes': per_stage,
            'stage_outside_B449': per_stage_out, 'winner_execution_union_sizes': winner_exec,
            'protrusion_first_use': first}


def sampler_comparison(dcolor: int, sets: dict[str, Any]) -> dict[str, Any]:
    """Build the production SharedQubitCultivationSampler and compare its position sets (generator only)."""
    from cultiv._decoding._shared_qubit_sampler import SharedQubitCultivationSampler
    s = SharedQubitCultivationSampler(dcolor=dcolor, dsurface=DSURFACE, basis='Y', r_growing=dcolor, r_end=5,
                                      inject_style='unitary', noise_strength=1e-3)
    i2q = {i: canon(q) for q, i in s.master_q2i.items()}
    union_sites, _ = geo.h4e2e(dcolor)
    out = {'num_qubits': s.num_qubits, 'master_positions_equal_H4E2E': frozenset(i2q.values()) == union_sites}
    rows = []
    for c in range(4):
        esc = frozenset(i2q[i] for i in s.escape_gate_qubits_per_corner[c])
        mine = frozenset().union(*(sets['corners'][c][k] for k in ESCAPE_STAGES))
        reset = frozenset(i2q[t.qubit_value] for t in s.reset_instructions[c].targets_copy())
        rows.append({'corner': c, 'escape_gate_support_equal': esc == mine, 'sampler_escape': len(esc),
                     'escape_stages_union': len(mine), 'only_sampler': uvs(esc - mine), 'only_stages': uvs(mine - esc),
                     'loser_reset_equal': reset == sets['loser_reset'][c], 'sampler_reset': len(reset),
                     'loser_reset': len(sets['loser_reset'][c])})
    out['corners'] = rows
    out['all_equal'] = out['master_positions_equal_H4E2E'] and all(
        r['escape_gate_support_equal'] and r['loser_reset_equal'] for r in rows)
    return out


# ── envelopes ─────────────────────────────────────────────────────────────

def _cond(x: float, lo: int, size: int) -> bool:
    if _is_int(x):
        return lo <= x <= lo + size - 1
    return lo - 0.5 <= x <= lo + size - 0.5


def reserved_count(du: int, dv: int) -> int:
    return du * dv + (du + 1) * (dv + 1)


def envelope_sites(e: tuple[int, int, int, int]) -> frozenset:
    u0, v0, du, dv = e
    out = {(float(u), float(v)) for u in range(u0, u0 + du) for v in range(v0, v0 + dv)}
    out |= {(u0 + i - 0.5, v0 + j - 0.5) for i in range(du + 1) for j in range(dv + 1)}
    return frozenset(out)


def contains(e: tuple[int, int, int, int], p: tuple[float, float]) -> bool:
    u0, v0, du, dv = e
    return _cond(p[0], u0, du) and _cond(p[1], v0, dv)


def envelope_search(points: Iterable[tuple[float, float]], family: str, domain: dict[str, int] = SEARCH_DOMAIN) -> dict[str, Any]:
    pts = sorted(set((float(u), float(v)) for u, v in points))
    sizes = range(domain['size_min'], domain['size_max'] + 1)
    origins = range(domain['origin_min'], domain['origin_max'] + 1)
    u_ok = {(o, s): all(_cond(p[0], o, s) for p in pts) for o in origins for s in sizes}
    v_ok = {(o, s): all(_cond(p[1], o, s) for p in pts) for o in origins for s in sizes}
    feas = [(u0, v0, du, dv) for (u0, du), a in u_ok.items() if a for (v0, dv), b in v_ok.items() if b
            if family == 'rect' or du == dv]
    n_candidates = len(u_ok) * len(v_ok) if family == 'rect' else sum(1 for (_, a) in u_ok for (_, b) in v_ok if a == b)
    lo_u = min(p[0] if _is_int(p[0]) else p[0] + .5 for p in pts)
    hi_u = max(p[0] if _is_int(p[0]) else p[0] - .5 for p in pts)
    lo_v = min(p[1] if _is_int(p[1]) else p[1] + .5 for p in pts)
    hi_v = max(p[1] if _is_int(p[1]) else p[1] - .5 for p in pts)
    lb_u, lb_v = int(hi_u - lo_u + 1), int(hi_v - lo_v + 1)
    if family == 'square':
        lb_u = lb_v = max(lb_u, lb_v)
    out: dict[str, Any] = {'family': family, 'n_points': len(pts), 'domain': dict(domain),
                           'candidates_enumerated': n_candidates, 'feasible': len(feas),
                           'bounding_box_lower_bound': {'Du': lb_u, 'Dv': lb_v, 'reserved': reserved_count(lb_u, lb_v)}}
    if not feas:
        out['status'] = 'no_feasible_candidate_in_domain'
        return out
    key = lambda e: (reserved_count(e[2], e[3]), e[2] * e[3])
    best = min(key(e) for e in feas)
    optima = sorted(e for e in feas if key(e) == best)
    du, dv = optima[0][2], optima[0][3]
    out.update(status='minimum_within_domain', reserved=best[0], area_uv=best[1], size=[du, dv],
               optima=[list(e) for e in optima], lower_bound_attained=(best[0] == reserved_count(lb_u, lb_v)))
    smaller = []
    shrink = [(du - 1, dv), (du, dv - 1)] if family == 'rect' else [(du - 1, dv - 1)]
    for sdu, sdv in shrink:
        if sdu < 1 or sdv < 1:
            continue
        for u0 in origins:
            for v0 in origins:
                e = (u0, v0, sdu, sdv)
                bad = next((p for p in pts if not contains(e, p)), None)
                smaller.append({'candidate': list(e), 'violating_site_uv': list(bad) if bad else None})
    out['one_smaller_candidates'] = len(smaller)
    out['one_smaller_all_violate'] = all(r['violating_site_uv'] is not None for r in smaller)
    out['one_smaller_examples'] = [r for r in smaller if r['candidate'][:2] == list(optima[0][:2])]
    return out


def min_circumscribed(e: tuple[int, int, int, int], extras: Iterable[tuple[float, float]], family: str) -> dict[str, Any]:
    """Minimum circumscribed envelope (same family/domain) of E plus a configuration's extra sites."""
    r = envelope_search(set(envelope_sites(e)) | set(extras), family)
    return {'size': r.get('size'), 'optima': r.get('optima'), 'reserved': r.get('reserved'),
            'scope': 'minimum circumscribed envelope of this configuration only'}


ORACLES = {
    'single_data_point': {'points': [(0, 0)], 'family': 'rect', 'size': [1, 1], 'optima': [[0, 0, 1, 1]], 'reserved': 5},
    'single_measure_point': {'points': [(0.5, 0.5)], 'family': 'rect', 'size': [1, 1],
                             'optima': [[0, 0, 1, 1], [0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 1, 1]], 'reserved': 5},
    'two_data_points_square': {'points': [(0, 0), (3, 1)], 'family': 'square', 'size': [4, 4],
                               'optima': [[0, -2, 4, 4], [0, -1, 4, 4], [0, 0, 4, 4]], 'reserved': 41},
}
EXTENSION_EXAMPLES = {
    'rect_plus_data': {'E': (0, 0, 3, 3), 'extras': [(4, 1)], 'family': 'rect', 'size': [5, 3],
                       'optima': [[0, 0, 5, 3]], 'reserved': 39},
    'square_plus_measure': {'E': (0, 0, 3, 3), 'extras': [(-1.5, 1.5)], 'family': 'square', 'size': [4, 4],
                            'optima': [[-1, -1, 4, 4], [-1, 0, 4, 4]], 'reserved': 41},
}


def oracle_results() -> dict[str, Any]:
    out = {}
    for name, o in ORACLES.items():
        r = envelope_search(o['points'], o['family'])
        out[name] = {'got': {'size': r.get('size'), 'optima': r.get('optima'), 'reserved': r.get('reserved')},
                     'expected': {'size': o['size'], 'optima': o['optima'], 'reserved': o['reserved']}}
        out[name]['match'] = out[name]['got'] == out[name]['expected']
    for name, x in EXTENSION_EXAMPLES.items():
        r = min_circumscribed(x['E'], x['extras'], x['family'])
        got = {'size': r['size'], 'optima': r['optima'], 'reserved': r['reserved']}
        exp = {'size': x['size'], 'optima': x['optima'], 'reserved': x['reserved']}
        out[name] = {'got': got, 'expected': exp, 'match': got == exp}
    return out


# ── code compatibility ────────────────────────────────────────────────────

def _uvkey(q: complex) -> tuple:
    u, v = uv(q)
    return (int(u) if _is_int(u) else u, int(v) if _is_int(v) else v)


def _side_of(centre: tuple, rect: tuple[int, int, int, int]) -> str | None:
    u0, u1, v0, v1 = rect
    if centre[0] == u0 - .5:
        return 'L'
    if centre[0] == u1 + .5:
        return 'R'
    if centre[1] == v0 - .5:
        return 'B'
    if centre[1] == v1 + .5:
        return 'T'
    return None


def classify_type(tiles: Iterable[tuple[tuple, str, int]], rect: tuple[int, int, int, int]) -> dict[str, Any]:
    """tiles: (centre uv, basis, weight).  Absolute colouring of bulk tiles + boundary slot bases per side."""
    a_ok = b_ok = 0
    sides: dict[str, set] = {s: set() for s in ci.SIDES}
    counts: dict[str, int] = {s: 0 for s in ci.SIDES}
    for centre, basis, wt in tiles:
        if wt == 4:
            if basis == ci.colour_basis(centre[0], centre[1], 'A'):
                a_ok += 1
            else:
                b_ok += 1
        elif wt == 2:
            s = _side_of(centre, rect)
            if s is not None:
                sides[s].add(basis)
                counts[s] += 1
    colouring = 'A' if a_ok and not b_ok else ('B' if b_ok and not a_ok else 'mixed')
    st = {s: sorted(sides[s]) for s in ci.SIDES}
    if all(st[s] in ([], ['Z']) for s in 'LR') and all(st[s] in ([], ['X']) for s in 'TB'):
        typ = 'standard'
    elif all(st[s] in ([], ['X']) for s in 'LR') and all(st[s] in ([], ['Z']) for s in 'TB'):
        typ = 'exchanged'
    else:
        typ = 'mixed'
    return {'colouring': colouring, 'side_type': typ, 'slot_bases_by_side': st, 'slot_counts_by_side': counts,
            'bulk_A_consistent': a_ok, 'bulk_B_consistent': b_ok}


@functools.lru_cache(maxsize=None)
def winner_code3(dcolor: int, c: int):
    from cultiv._construction._escape_stage import make_post_escape_matchable_code
    tip = geo.corner_tip(c, DSURFACE)
    return make_post_escape_matchable_code(dcolor=dcolor, dsurface=DSURFACE).with_transformed_coords(
        lambda q: canon(geo.corner_linear(c, q) + tip))


def shingles(dcolor: int, c: int) -> list[tuple[tuple, str, frozenset]]:
    code = winner_code3(dcolor, c)
    out = []
    for t in code.tiles:
        if t.flags & {'cycle=shingle', 'cycle=shingle-boundary'} and t.data_set:
            out.append((_uvkey(t.measure_qubit), t.basis, frozenset(_uvkey(q) for q in t.data_set)))
    return sorted(out, key=lambda r: (r[0], r[1]))


def winner_type_table(dcolor: int) -> dict[str, Any]:
    rows = []
    for c in range(4):
        sh = shingles(dcolor, c)
        typ = classify_type(((m, b, len(d)) for m, b, d in sh), (0, DSURFACE - 1, 0, DSURFACE - 1))
        code = winner_code3(dcolor, c)
        shingle_roles = (all(all(_is_int(x) for x in q) for _, _, d in sh for q in d)
                         and all(not _is_int(m[0]) and not _is_int(m[1]) for m, _, _ in sh))
        rows.append({'corner': c, 'n_shingles': len(sh), **typ,
                     'roles': {'shingle_data_integer_measure_half': shingle_roles,
                               'final_code_data_off_integer_sublattice': sum(
                                   1 for q in code.data_set if not all(_is_int(x) for x in uv(q))),
                               'final_code_measure_off_half_sublattice': sum(
                                   1 for t in code.tiles if t.measure_qubit is not None
                                   and not all(not _is_int(x) for x in uv(t.measure_qubit))),
                               'note': 'the grafted colour-code region is not on the surface sublattices; '
                                       'recorded, not asserted'}})
    return {'rows': rows, 'prediction': {'0': 'A/standard', '1': 'A/exchanged', '2': 'B/exchanged', '3': 'B/exchanged'},
            'computed': {str(r['corner']): f"{r['colouring']}/{r['side_type']}" for r in rows}}


def _inv_linear(c: int, q: complex) -> complex:
    return (q, -q.conjugate(), 1j * q, -1j * q)[c]


def p_c(e: tuple[int, int, int, int], c: int) -> ci.Code:
    """Corner c's standard-frame (A, standard) rectangle on T_c^{-1}(E), moved to the physical frame."""
    u0, v0, du, dv = e
    tip = geo.corner_tip(c, DSURFACE)
    corners = [geo.physical(u0, v0), geo.physical(u0 + du - 1, v0 + dv - 1)]
    loc = [uv(_inv_linear(c, q - tip)) for q in corners]
    lu0, lu1 = int(min(p[0] for p in loc)), int(max(p[0] for p in loc))
    lv0, lv1 = int(min(p[1] for p in loc)), int(max(p[1] for p in loc))
    local = ci.rect_code(lu0, lu1, lv0, lv1, 'A', 'standard')
    mv = lambda k: _uvkey(canon(geo.corner_linear(c, geo.physical(*k)) + tip))
    tiles = tuple(ci.Tile(ci.pauli((mv(q), b) for q, b in t.pauli), mv(t.measure)) for t in local.tiles)
    lmap = lambda p: ci.pauli((mv(q), b) for q, b in p)
    return ci.Code(f'P_c{c}', tuple(sorted(mv(q) for q in local.data)), tiles, lmap(local.logical_x),
                   lmap(local.logical_z), (u0, u0 + du - 1, v0, v0 + dv - 1))


def compatibility(dcolor: int, e: tuple[int, int, int, int], *, distances: bool,
                  union_uv: Iterable[tuple[float, float]] | None = None) -> dict[str, Any]:
    """union_uv: the H4E2E union in (u, v); recomputed from the E2E circuits when omitted."""
    u0, v0, du, dv = e
    rect = (u0, u0 + du - 1, v0, v0 + dv - 1)
    if union_uv is None:
        union_uv = [uv(q) for q in geo.h4e2e(dcolor)[0]]
    union_uv = [(float(a), float(b)) for a, b in union_uv]
    union_in = all(contains(e, p) for p in union_uv)
    square = frozenset((u, v) for u in range(DSURFACE) for v in range(DSURFACE))
    corners = []
    for c in range(4):
        pc = p_c(e, c)
        by_m = {t.measure: t for t in pc.tiles}
        mism = 0
        for m, b, d in shingles(dcolor, c):
            t = by_m.get(m)
            if t is None or t.basis != b or (t.support & square) != d:
                mism += 1
        typ = classify_type(((t.measure, t.basis, len(t.pauli)) for t in pc.tiles), rect)
        ref = ci.rect_code(*rect, typ['colouring'] if typ['colouring'] in 'AB' else 'A',
                           typ['side_type'] if typ['side_type'] in ci.SIDE_TYPES else 'standard')
        corners.append({'corner': c, 'shingle_vs_P_c_restriction_mismatches': mism,
                        'P_c_type': f"{typ['colouring']}/{typ['side_type']}",
                        'P_c_equals_rect_code_of_its_type': ref.tile_paulis == pc.tile_paulis,
                        'P_c_valid_k1': ci.code_check(pc)['valid_k1']})
    pstar = ci.rect_code(*rect, 'A', 'standard', name='P*')
    chk = ci.code_check(pstar)
    out: dict[str, Any] = {'envelope': list(e), 'rect_uv': list(rect), 'union_inside': union_in, 'corners': corners,
                           'P_star': {'check': chk, 'Du': du, 'Dv': dv},
                           'xz_flip_identity': ci.xz_flip(pstar).tile_paulis == ci.rect_code(*rect, 'B', 'exchanged').tile_paulis}
    if distances:
        d = ci.code_distances(pstar, brute=False, stim_cross=True)
        out['P_star']['distances'] = d
        out['P_star']['dX_equals_Dv'] = d['X'].get('value') == dv and d['X'].get('status') == 'exact'
        out['P_star']['dZ_equals_Du'] = d['Z'].get('value') == du and d['Z'].get('status') == 'exact'
    pd = set(pstar.data)
    pm = {t.measure for t in pstar.tiles}
    used = {(int(a) if _is_int(a) else a, int(b) if _is_int(b) else b) for a, b in union_uv}
    out['P_star']['data_not_in_union'] = len(pd - used)
    out['P_star']['measure_positions_not_in_union'] = len(pm - used)
    out['P_star']['note'] = ('static positions of the P* code that the paper E2E union does not use; '
                             'not activated qubits and not a cost of any existing circuit')
    return out


# ── whole payload ─────────────────────────────────────────────────────────

def table_rows(dcolor: int, base: dict[str, Any], env: dict[str, Any], comp: dict[str, Any],
               stage_ext: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for fam in FAMILIES:
        r = env[fam]
        e = tuple(r['optima'][0])
        c = comp['rect' if fam == 'rect' else 'square_a']
        rows.append({
            'family': fam, 'size': r['size'], 'origins': r['optima'], 'continuous_area_uv': r['area_uv'],
            'reserved_sites': r['reserved'], 'existing_used_sites': base['union_sites'],
            'protrusion': {'outside_B449': base['outside_B449'], 'outside_B481': base['outside_B481'],
                           'outside_Hull': base['outside_Hull']},
            'unused_reserved_sites': r['reserved'] - base['union_sites'],
            'P_star_data_not_in_union': c['P_star']['data_not_in_union'],
            'P_star_measure_positions_not_in_union': c['P_star']['measure_positions_not_in_union'],
            'stage_circumscribed': stage_ext[fam],
            'notes': ['protrusion counts are positions outside B449/B481/Hull, not added qubits',
                      'padding/reserved sites are reservations, never active cost',
                      'P* counts are static code positions; no packed circuit exists in Stage 0'],
        })
    return rows


def analyse_geometry(dcolor: int, *, sampler: bool = True) -> dict[str, Any]:
    sets = stage_sets(dcolor)
    base = baseline(dcolor, sets)
    ident = partition_identities(dcolor, sets)
    union_sites, _ = geo.h4e2e(dcolor)
    pts = [uv(q) for q in union_sites]
    env = {fam: envelope_search(pts, fam) for fam in FAMILIES}
    stage_ext: dict[str, list] = {fam: [] for fam in FAMILIES}
    acc: set = set()
    for k in STAGE_ORDER:
        acc |= frozenset().union(*(sets['corners'][c][k] for c in range(4)))
        for fam in FAMILIES:
            r = envelope_search([uv(q) for q in acc], fam)
            e = tuple(env[fam]['optima'][0])
            stage_ext[fam].append({'through_stage': k, 'sites': len(acc), 'min_size': r.get('size'),
                                   'min_reserved': r.get('reserved'),
                                   'inside_selected_envelope': all(contains(e, uv(q)) for q in acc)})
    comp = {name: compatibility(dcolor, e, distances=True) for name, e in REFERENCE_ENVELOPES.items()}
    paper = geo.placement(dcolor, DSURFACE, 0j)
    ic_rect = {'corners': [{'corner': c['corner'], 'bounds_uv': list(c['bounds_uv']), 'n_ic_sites': c['n_ic_sites'],
                            'n_reserved_sites': c['n_reserved_sites'], 'n_padding_sites': c['n_padding_sites'],
                            'area_uv': c['area_uv'], 'padding_uv': uvs(c['padding_sites'])}
                           for c in paper['corners']],
               'pairs': paper['pairs'], 'any_rectangles_intersect': paper['any_rectangles_intersect'],
               'total_shared_reserved_sites': paper['total_shared_reserved_sites'],
               'padding_charged_as_active': False}
    rec: dict[str, Any] = {
        'dcolor': dcolor, 'corner_frames': corner_frames(), 'baseline': base, 'stage_identities': ident,
        'ic_rectangles_paper': ic_rect, 'envelopes': env, 'oracles': oracle_results(),
        'winner_types': winner_type_table(dcolor), 'compatibility': comp,
        'table': table_rows(dcolor, base, env, comp, stage_ext),
        'sets_uv': {
            'union': uvs(union_sites),
            'ic': {str(c): uvs(sets['corners'][c]['ic']) for c in range(4)},
            'escape': {str(c): {k: uvs(sets['corners'][c][k]) for k in ESCAPE_STAGES} for c in range(4)},
            'loser_reset': {str(w): uvs(sets['loser_reset'][w]) for w in range(4)},
            'edges': {
                'ic': {str(c): uv_edges(sets['corners'][c]['ic_edges']) for c in range(4)},
                'escape': {str(c): {k: uv_edges(sets['corners'][c]['escape_edges'][k]) for k in ESCAPE_STAGES}
                           for c in range(4)},
                'union': uv_edges(geo.h4e2e(dcolor)[1]),
                'loser_reset': 'single-qubit reset instructions only; no two-qubit gate edges',
            },
        },
    }
    if sampler:
        rec['sampler_comparison'] = sampler_comparison(dcolor, sets)
    return rec


def geometry_payload(dcolor: int) -> dict[str, Any]:
    return {'records': [ci.run_keyed(f'geometry/d{dcolor}', lambda: analyse_geometry(dcolor))]}


# ── SVG (same coordinates and scale in all three panels) ──────────────────

def render_svg(rec: dict[str, Any]) -> str:
    scale, pad = 14.0, 1.5
    lo_u, hi_u, lo_v, hi_v = -3.0, 16.0, -3.0, 17.0
    pw = (hi_u - lo_u + 2 * pad) * scale
    ph = (hi_v - lo_v + 2 * pad) * scale
    width, height = 3 * pw, ph + 40

    def X(u: float, panel: int) -> float:
        return panel * pw + (u - lo_u + pad) * scale

    def Y(v: float) -> float:
        return 40 + (hi_v - v + pad) * scale

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
           f'viewBox="0 0 {width:.0f} {height:.0f}" font-family="sans-serif" font-size="11">',
           '<rect width="100%" height="100%" fill="white"/>']
    titles = ['1. paper 4-corner E2E union (red: outside B449)', '2. paper IC reserved rectangles (padding hatched)',
              '3. whole-patch envelopes: rect (blue) / square (green)']
    std_sites, _ = geo.standard_patch(DSURFACE)
    std_uv = {uv(q) for q in std_sites}
    union = [tuple(p) for p in rec['sets_uv']['union']]
    for panel in range(3):
        out.append(f'<text x="{panel * pw + 8:.1f}" y="16">{titles[panel]} (d={rec["dcolor"]}, u right, v up)</text>')
        for (u, v) in sorted(std_uv):
            out.append(f'<circle cx="{X(u, panel):.1f}" cy="{Y(v):.1f}" r="1.2" fill="#bbbbbb"/>')
        for (u, v) in union:
            col = '#000000' if (u, v) in std_uv else '#d62728'
            out.append(f'<circle cx="{X(u, panel):.1f}" cy="{Y(v):.1f}" r="{2.2 if panel == 0 else 1.6}" fill="{col}"/>')
    colours = ['#9467bd', '#ff7f0e', '#2ca02c', '#8c564b']
    for c in rec['ic_rectangles_paper']['corners']:
        lu, hu, lv, hv = c['bounds_uv']
        out.append(f'<rect x="{X(lu, 1):.1f}" y="{Y(hv):.1f}" width="{(hu - lu) * scale:.1f}" '
                   f'height="{(hv - lv) * scale:.1f}" fill="none" stroke="{colours[c["corner"]]}" stroke-width="2"/>')
        for (u, v) in c['padding_uv']:
            out.append(f'<rect x="{X(u, 1) - 2:.1f}" y="{Y(v) - 2:.1f}" width="4" height="4" fill="none" '
                       f'stroke="{colours[c["corner"]]}" stroke-width="0.8"/>')
        out.append(f'<text x="{X(lu, 1):.1f}" y="{Y(hv) - 3:.1f}" fill="{colours[c["corner"]]}">c{c["corner"]}</text>')
    for name, e in REFERENCE_ENVELOPES.items():
        u0, v0, du, dv = e
        col, dash = ('#1f77b4', '') if name == 'rect' else ('#2ca02c', ' stroke-dasharray="5,3"')
        out.append(f'<rect x="{X(u0 - .5, 2):.1f}" y="{Y(v0 + dv - .5):.1f}" width="{du * scale:.1f}" '
                   f'height="{dv * scale:.1f}" fill="none" stroke="{col}" stroke-width="1.6"{dash}/>')
    rows = rec['table']
    txt = '; '.join(f"{r['family']} {r['size'][0]}x{r['size'][1]} reserved {r['reserved_sites']} "
                    f"unused {r['unused_reserved_sites']}" for r in rows)
    out.append(f'<text x="{2 * pw + 8:.1f}" y="30">{txt}</text>')
    out.append('</svg>')
    return '\n'.join(out) + '\n'
