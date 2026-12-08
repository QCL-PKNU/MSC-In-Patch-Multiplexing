"""Stage-1 common packed output contract, winner inputs and resource ledgers (plan-09 R1, R2, R10).

Stage 1 keeps the paper placement of Stage 0 exactly: the four IC rectangles at the paper
corners (no inward shift), the winner Escaping at its own corner with the original grafted
Escape (``cultiv._patch_packing.winner_code3``), and the three reference envelopes
``rect 16x17 (-1,-1)``, ``square 17x17 (-2,-1)`` and ``square 17x17 (-1,-1)``.  Both tied square
origins are evaluated to the end; neither is chosen.  Envelope minimality holds only inside the
Stage-0 family/domain/objective; geometric size is not a code distance.

Coordinates are ``(u, v)`` keys (``cultiv._ic_packing.uv``): data positions of the surface lattice
are integer points, measure positions half-integer points.

Common output (R1)
------------------
``P*(E) = rect_code(E, 'A', 'standard')`` for every winner and every envelope; roles: data
(integer sites of E), tile centres (one ancilla per tile), idle reservations (the rest of E).
Faces: L/R carry Z-type two-body slots, T/B X-type slots; ``X_L`` = X on the column ``u = u0``,
``Z_L`` = Z on the row ``v = v0``.  ``G_hw`` = unit diagonal edges between a data site and an
adjacent measure site (uv offsets ``(+-1/2, +-1/2)``) inside E.  Padding/reserved sites are
reservations, never activated cost.

Winner input and role conflicts (R2)
------------------------------------
``W_c`` = the post-Escape matchable code of corner c (same object as Stage 0's ``winner_code3``),
converted to ``(u, v)`` keys.  Ancilla positions are the actual gate support of the Escape's
matchable rounds minus the data (superdense partners included).  Conflict classes against the
target code T (T15_c, P_c(E) or P*): (a) W data on a T measure position, (b) W ancilla on a T data
position, (c) W data not in data(T) (to be measured out), (d) T data not in data(W) (to be reset),
(e) W ancilla outside the T primitive ancilla set (tile centres).
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
from typing import Any, Iterable, Sequence

from cultiv import _ic_packing as geo
from cultiv import _patch_packing as pp
from cultiv._construction import _common_interface as ci

DCOLORS = (3, 5)
CORNERS = (0, 1, 2, 3)
ENVELOPES = dict(pp.REFERENCE_ENVELOPES)          # rect, square_a, square_b
ENVELOPE_NAMES = tuple(ENVELOPES)
SQUARE = (0, pp.DSURFACE - 1, 0, pp.DSURFACE - 1)  # the d15 data square [0,14]^2 (all corners)
PSTAR_TYPE = ('A', 'standard')
EXPECTED_RESERVED = {'rect': 578, 'square_a': 613, 'square_b': 613}
EXPECTED_PSTAR_DISTANCES = {'rect': (17, 16), 'square_a': (17, 17), 'square_b': (17, 17)}   # (dX, dZ)
EXPECTED_UNION_U_RANGE = {3: (-1.0, 14.5), 5: (-1.5, 14.5)}
CONFLICT_CLASSES = ('a', 'b', 'c', 'd', 'e')


def key(q: complex) -> tuple:
    """(u, v) key with ints on integer coordinates (equal/hash-equal to rect_code keys)."""
    u, v = geo.uv(q)
    f = lambda x: int(x) if float(x) == math.floor(x) else float(x)
    return (f(u), f(v))


def is_int_site(k: tuple) -> bool:
    return all(float(x) == math.floor(x) for x in k)


def is_half_site(k: tuple) -> bool:
    return all(float(x) - math.floor(x) == 0.5 for x in k)


def sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def rect_of(env: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    u0, v0, du, dv = env
    return (u0, u0 + du - 1, v0, v0 + dv - 1)


# ── codes ─────────────────────────────────────────────────────────────────

def pstar(env_name: str) -> ci.Code:
    return ci.rect_code(*rect_of(ENVELOPES[env_name]), *PSTAR_TYPE, name=f'P*[{env_name}]')


@functools.lru_cache(maxsize=None)
def corner_type(c: int) -> tuple[str, str]:
    """(colouring, side type) of P_c (the winner type; Stage-0 R4), computed from the sources."""
    e = ENVELOPES['rect']
    pc = pp.p_c(e, c)
    typ = pp.classify_type(((t.measure, t.basis, len(t.pauli)) for t in pc.tiles), rect_of(e))
    if typ['colouring'] not in ('A', 'B') or typ['side_type'] not in ci.SIDE_TYPES:
        raise ci.ToolError(f'P_c{c} type not pure: {typ}')
    return typ['colouring'], typ['side_type']


def pc_env(env_name: str, c: int) -> ci.Code:
    """P_c(E) as a rect code of the winner type on E (checked equal to Stage-0 ``p_c``)."""
    col, side = corner_type(c)
    code = ci.rect_code(*rect_of(ENVELOPES[env_name]), col, side, name=f'P_c{c}[{env_name}]')
    if code.tile_paulis != pp.p_c(ENVELOPES[env_name], c).tile_paulis:
        raise ci.ToolError(f'P_c{c}({env_name}) differs from Stage-0 p_c')
    return code


def t15(c: int) -> ci.Code:
    """Regular 15x15 code of the winner type on the d15 square (the target of REG)."""
    col, side = corner_type(c)
    return ci.rect_code(*SQUARE, col, side, name=f'T15_c{c}')


def _pauli_of_map(pm) -> tuple:
    return ci.pauli((key(q), b) for q, b in pm.qubits.items())


@functools.lru_cache(maxsize=None)
def winner_code(dcolor: int, c: int) -> ci.Code:
    """W_c (post-Escape matchable code at corner c, paper placement) in (u, v) keys."""
    g = pp.winner_code3(dcolor, c)
    tiles = []
    for t in g.tiles:
        if not t.data_set:
            continue
        if t.basis not in ('X', 'Z'):
            raise ci.ToolError(f'non-CSS winner tile {t}')
        p = ci.pauli((key(q), t.basis) for q in t.data_set)
        tiles.append(ci.Tile(p, key(t.measure_qubit) if t.measure_qubit is not None else None))
    obs = g.logicals[0]
    if not isinstance(obs, tuple):
        raise ci.ToolError('winner logical is not an (X, Z) pair')
    a, b = _pauli_of_map(obs[0]), _pauli_of_map(obs[1])
    lx, lz = (a, b) if ci.p_basis(a) == 'X' else (b, a)
    if ci.p_basis(lx) != 'X' or ci.p_basis(lz) != 'Z':
        raise ci.ToolError('winner logicals are not pure X / pure Z')
    data = tuple(sorted({key(q) for q in g.data_set}))
    tiles = tuple(sorted(tiles, key=lambda t: (str(t.measure), t.pauli)))
    return ci.Code(f'W_c{c}[d{dcolor}]', data, tiles, lx, lz, SQUARE)


@functools.lru_cache(maxsize=None)
def winner_ancillas(dcolor: int, c: int) -> frozenset:
    """Actual ancilla positions of the Escape matchable rounds (gate support minus data)."""
    sites, _ = pp.escape_stage_sets(dcolor, c)['matchable_rounds']
    w = winner_code(dcolor, c)
    return frozenset(key(q) for q in sites) - frozenset(w.data)


@functools.lru_cache(maxsize=None)
def winner_round_edges(dcolor: int, c: int) -> frozenset:
    _, edges = pp.escape_stage_sets(dcolor, c)['matchable_rounds']
    return frozenset(frozenset(key(q) for q in e) for e in edges)


def code_ancillas(code: ci.Code) -> frozenset:
    return frozenset(t.measure for t in code.tiles if t.measure is not None)


def conflicts(w: ci.Code, w_anc: Iterable[tuple], target: ci.Code) -> dict[str, list]:
    wd, td = frozenset(w.data), frozenset(target.data)
    tm = code_ancillas(target)
    wa = frozenset(w_anc)
    srt = lambda xs: sorted(xs)
    return {
        'a': srt(q for q in wd if q in tm),
        'b': srt(q for q in wa if q in td),
        'c': srt(wd - td),
        'd': srt(td - wd),
        'e': srt(wa - tm),
    }


# ── R1 output contract ────────────────────────────────────────────────────

def g_hw_edges(env_name: str) -> frozenset:
    """Unit diagonal edges (data site, measure site) with both ends inside E."""
    sites = pp.envelope_sites(ENVELOPES[env_name])
    out = set()
    for (u, v) in sites:
        if float(u) == math.floor(u) and float(v) == math.floor(v):
            for du in (-.5, .5):
                for dv in (-.5, .5):
                    m = (u + du, v + dv)
                    if m in sites:
                        out.add(frozenset({(float(u), float(v)), m}))
    return frozenset(out)


def output_contract(env_name: str, dcolor: int, *, distances: bool = True) -> dict[str, Any]:
    e = ENVELOPES[env_name]
    rect = rect_of(e)
    ps = pstar(env_name)
    chk = ci.code_check(ps)
    sites = pp.envelope_sites(e)
    data_sites = {q for q in sites if is_int_site(q)}
    anc = {(float(t.measure[0]), float(t.measure[1])) for t in ps.tiles}
    faces = {}
    for s, typ in ci.SIDE_TYPES['standard'].items():
        n_slots = len(ci.side_slots(*rect)[s])
        active = sum(1 for t in ps.tiles if len(t.pauli) == 2 and pp._side_of(t.measure, rect) == s)
        faces[s] = {'type': typ, 'slots': n_slots, 'active_two_body_tiles': active}
    union_sites, union_edges = geo.h4e2e(dcolor)
    union_uv = [geo.uv(q) for q in union_sites]
    non_unit = sum(1 for ed in union_edges
                   if (lambda a, b: not (abs(abs(a[0] - b[0]) - .5) < 1e-9 and abs(abs(a[1] - b[1]) - .5) < 1e-9))(
                       *[geo.uv(q) for q in ed]))
    us = [p[0] for p in union_uv]
    rec: dict[str, Any] = {
        'envelope': env_name, 'E': list(e), 'rect_uv': list(rect), 'type': list(PSTAR_TYPE),
        'reserved_sites': len(sites), 'reserved_formula': pp.reserved_count(e[2], e[3]),
        'roles': {'data': len(data_sites), 'tile_centres': len(anc), 'idle_reserved': len(sites) - len(data_sites) - len(anc),
                  'note': 'idle reserved sites are reservations, never activated cost'},
        'n_tiles': len(ps.tiles), 'check': chk, 'faces': faces,
        'logical': {'X_L': 'X on column u = u0', 'Z_L': 'Z on row v = v0',
                    'X_L_support': len(ps.logical_x), 'Z_L_support': len(ps.logical_z)},
        'G_hw_unit_edges': len(g_hw_edges(env_name)),
        'H4E2E': {'dcolor': dcolor, 'sites': len(union_sites), 'inside_E': all(pp.contains(e, p) for p in union_uv),
                  'u_range': [min(us), max(us)], 'non_unit_edges': non_unit, 'edges': len(union_edges)},
        'minimality_scope': 'family/domain-limited geometric minimum (Stage 0); not a code distance',
    }
    if distances:
        d = ci.code_distances(ps, brute=False, stim_cross=True)
        rec['distances'] = {k: {kk: d[k].get(kk) for kk in ('status', 'value', 'graphlike', 'stim_graphlike',
                                                             'witness_verified')} for k in 'XZ'}
        rec['distances_witness'] = {k: d[k].get('witness') for k in 'XZ'}
    return rec


def tied_origins_note() -> dict[str, Any]:
    return {'square_a': list(ENVELOPES['square_a']), 'square_b': list(ENVELOPES['square_b']),
            'u_ranges': {f'd{d}': list(r) for d, r in EXPECTED_UNION_U_RANGE.items()},
            'reason': 'data columns u in [-1,14] (16) are needed for both dcolors; rect (u0=-1, Du=16) covers the '
                      'measure range [-1.5,14.5]; a square has Du=17 so the spare column sits at u=-2 or u=15: '
                      'both origins are tied and both are evaluated to the end (neither is chosen)'}


# ── R2 winner input / conflicts ───────────────────────────────────────────

def winner_record(dcolor: int, c: int) -> dict[str, Any]:
    w = winner_code(dcolor, c)
    g = pp.winner_code3(dcolor, c)
    same = (frozenset(key(q) for q in g.data_set) == frozenset(w.data))
    chk = ci.code_check(w)
    d = ci.code_distances(w, brute=False, stim_cross=True) if chk['k'] == 1 else None
    anc = winner_ancillas(dcolor, c)
    rec: dict[str, Any] = {
        'dcolor': dcolor, 'corner': c, 'type': list(corner_type(c)), 'equals_stage0_winner_code3': same,
        'n_data': len(w.data), 'n_tiles': len(w.tiles), 'check': chk, 'k': chk['k'],
        'distances': ({k: {kk: d[k].get(kk) for kk in ('status', 'value', 'graphlike', 'stim_graphlike',
                                                       'witness_verified')} for k in 'XZ'}
                      if d is not None else 'not_evaluated:input_contract'),
        'b': {k: d[k].get('value') for k in 'XZ'} if d is not None else None,
        'n_ancillas': len(anc), 'off_sublattice_data': sorted(q for q in w.data if not is_int_site(q)),
        'ancillas_off_half_sublattice': sorted(q for q in anc if not is_half_site(q)),
    }
    # plan-12 R2: the k = 1 contract is kept; a static tile code with k != 1 violates the input contract
    # (no subsystem/gauge interpretation; the actual Escape output is extracted separately)
    rec['input_contract_static'] = 'k1' if chk['k'] == 1 else 'violated'
    targets = {'T15': t15(c)}
    for env in ENVELOPE_NAMES:
        targets[f'P_c({env})'] = pc_env(env, c)
        targets[f'P*({env})'] = pstar(env)
    rec['conflicts'] = {}
    for name, t in targets.items():
        cf = conflicts(w, anc, t)
        rec['conflicts'][name] = {k: {'n': len(v), 'positions': v} for k, v in cf.items()}
    return rec


# ── R8 h3: static seam diagnostic (plan-12; stabilizer level only) ─────────

FACES = ('L', 'T', 'R', 'B')
OPPOSITE = {'L': 'R', 'R': 'L', 'T': 'B', 'B': 'T'}
H3_THICKNESS = (3, 4)


def _face_slots(code: ci.Code, face: str) -> set:
    """Active two-body slots of ``code`` on one face (tile centre outside the face line)."""
    u0, u1, v0, v1 = code.rect
    centres = {c for c, _ in ci.side_slots(u0, u1, v0, v1)[face]}
    return {t.pauli for t in code.tiles if len(t.pauli) == 2 and t.measure in centres}


def h3_neighbour(p: ci.Code, face: str, *, colouring: str = 'A') -> tuple[ci.Code, list[tuple]] | None:
    """N_s with the smallest thickness t in H3_THICKNESS such that N is a valid k = 1 code, and the gap g."""
    u0, u1, v0, v1 = p.rect
    for t in H3_THICKNESS:
        rect, g = {
            'R': ((u1 + 2, u1 + 1 + t, v0, v1), [(u1 + 1, v) for v in range(v0, v1 + 1)]),
            'L': ((u0 - 1 - t, u0 - 2, v0, v1), [(u0 - 1, v) for v in range(v0, v1 + 1)]),
            'T': ((u0, u1, v1 + 2, v1 + 1 + t), [(u, v1 + 1) for u in range(u0, u1 + 1)]),
            'B': ((u0, u1, v0 - 1 - t, v0 - 2), [(u, v0 - 1) for u in range(u0, u1 + 1)]),
        }[face]
        try:
            n = ci.rect_code(*rect, colouring, 'standard', name=f'N_{face}')
        except (ValueError, ci.RunConstructionError):
            continue
        chk = ci.code_check(n)
        if chk['k'] == 1 and chk['noncommuting_pairs'] == 0 and not chk['logical_problems']:
            return n, g
    return None


def _bbox(*sets: Iterable[tuple]) -> tuple[int, int, int, int]:
    pts = [q for s in sets for q in s]
    return (min(q[0] for q in pts), max(q[0] for q in pts), min(q[1] for q in pts), max(q[1] for q in pts))


def seam_check(p: ci.Code, n: ci.Code, g: Sequence[tuple], m: ci.Code, face: str, *,
               gap_basis: str | None = None) -> dict[str, Any]:
    """Tile bookkeeping and the numeric criteria (1)-(5) of plan-12 R8 for merging P and N across g into M.

    gap_basis: basis in which the gap qubits are initialised (default t_face; 'X'/'Z' for negatives)."""
    t_face = ci.SIDE_TYPES['standard'][face]
    t_meas = 'X' if t_face == 'Z' else 'Z'
    gb = gap_basis or t_face
    tp, tn, tm = set(p.tile_paulis), set(n.tile_paulis), set(m.tile_paulis)
    keep, removed, added = tm & (tp | tn), (tp | tn) - tm, tm - (tp | tn)
    gs = set(g)
    removed_exp = _face_slots(p, face) | _face_slots(n, OPPOSITE[face])
    added_exp = {t for t in tm if {q for q, _ in t} & gs}
    keep_exp = tm - added_exp
    qs = set(p.data) | set(n.data) | set(m.data) | gs
    sp = ci.Space(qs)
    base = ci.GF2Basis()
    for t in tp | tn:
        base.add(sp.vec(t), 0)
    with_g = ci.GF2Basis()
    for t in tp | tn:
        with_g.add(sp.vec(t), 0)
    for q in gs:
        with_g.add(sp.vec(((q, gb),)), 0)
    tm_b = ci.GF2Basis()
    for t in tm:
        tm_b.add(sp.vec(t), 0)
    in_ = lambda b, v: b.reduce(v)[0] == 0
    vecs = [sp.vec(t) for t in tm]
    nc = sum(1 for i in range(len(vecs)) for j in range(i) if not sp.commute(vecs[i], vecs[j]))
    k = {name: ci.code_check(c)['k'] for name, c in (('P', p), ('N', n), ('M', m))}
    face_added = [t for t in added if ci.p_basis(t) == t_face]
    meas_added = [t for t in added if ci.p_basis(t) == t_meas]
    lp = {'X': p.logical_x, 'Z': p.logical_z}
    ln = {'X': n.logical_x, 'Z': n.logical_z}
    lm = {'X': m.logical_x, 'Z': m.logical_z}
    prod = 0
    for t in meas_added:
        prod ^= sp.vec(t)
    c4 = prod ^ sp.vec(lp[t_meas]) ^ sp.vec(ln[t_meas])
    c5a = sp.vec(lm[t_face]) ^ sp.vec(lp[t_face]) ^ sp.vec(ln[t_face])
    c5b = sp.vec(lm[t_meas]) ^ sp.vec(lp[t_meas])
    crit = {
        '1_noncommuting_pairs': nc,
        '2_k': k,
        '3_face_added_in_TP_TN_Ig': all(in_(with_g, sp.vec(t)) for t in face_added),
        '4_meas_product_in_TP_TN': in_(base, c4),
        '4_literal_identity': c4 == 0,
        '4_meas_added_each_random': all(not in_(with_g, sp.vec(t)) for t in meas_added),
        '5_face_logical': in_(with_g, c5a),
        '5_meas_logical_in_TM': in_(tm_b, c5b),
    }
    ok = (nc == 0 and all(v == 1 for v in k.values()) and crit['3_face_added_in_TP_TN_Ig']
          and crit['4_meas_product_in_TP_TN'] and crit['4_meas_added_each_random'] and crit['5_face_logical']
          and crit['5_meas_logical_in_TM'])
    srt = lambda s: sorted(ci.pj(t) for t in s)
    return {'face': face, 't_face': t_face, 't_meas': t_meas, 'gap_basis': gb,
            'n_M': len(m.data), 'n_tiles_M': len(tm), 'keep': len(keep), 'removed': srt(removed), 'added': srt(added),
            'sets_match_expected': removed == removed_exp and added == added_exp and keep == keep_exp,
            'n_nonface_removed': len(removed - removed_exp), 'criteria': crit, 'criteria_ok': ok}


def h3_record(p: ci.Code, face: str, *, n_colouring: str = 'A') -> dict[str, Any]:
    nb = h3_neighbour(p, face, colouring=n_colouring)
    if nb is None:
        return {'face': face, 'status': 'tool_failure', 'reason': 'no valid k=1 neighbour for t in (3,4)'}
    n, g = nb
    m = ci.rect_code(*_bbox(p.data, g, n.data), 'A', 'standard', name=f'M_{face}')
    rec = seam_check(p, n, g, m, face)
    rec.update(status='completed', N_rect=list(n.rect), M_rect=list(m.rect), thickness=(
        n.rect[1] - n.rect[0] + 1 if face in 'LR' else n.rect[3] - n.rect[2] + 1))
    return rec


def h3_fixture() -> dict[str, Any]:
    """Hand-computed fixture and the wrong-seam negatives (m1)-(m3) (plan-12 R8)."""
    p = ci.rect_code(0, 1, 0, 1, 'A', 'standard', name='P')
    n = ci.rect_code(3, 4, 0, 1, 'A', 'standard', name='N')
    g = [(2, 0), (2, 1)]
    m = ci.rect_code(0, 4, 0, 1, 'A', 'standard', name='M')
    pos = seam_check(p, n, g, m, 'R')
    x = lambda *qs: ci.pauli((q, 'X') for q in qs)
    z = lambda *qs: ci.pauli((q, 'Z') for q in qs)
    exp_removed = [z((3, 0), (3, 1))]
    exp_added = [x((1, 0), (2, 0), (1, 1), (2, 1)), z((2, 0), (3, 0), (2, 1), (3, 1)), x((2, 1), (3, 1)),
                 x((3, 0), (2, 0))]
    p_x = [t for t in p.tile_paulis if ci.p_basis(t) == 'X']
    prod = set()
    for t in exp_added:
        if ci.p_basis(t) == 'X':
            prod ^= {q for q, _ in t}
    prod ^= {q for q, _ in p.logical_x} ^ {q for q, _ in n.logical_x}
    p_x_prod = set()
    for t in p_x:
        p_x_prod ^= {q for q, _ in t}
    fixture_ok = (pos['removed'] == sorted(ci.pj(t) for t in exp_removed)
                  and pos['added'] == sorted(ci.pj(t) for t in exp_added)
                  and pos['n_tiles_M'] == 9 and pos['n_M'] == 10 and pos['criteria']['2_k']['M'] == 1
                  and len(p_x) == 2 and prod == p_x_prod and pos['criteria_ok'] and pos['sets_match_expected'])
    m1 = seam_check(p, n, g, m, 'R', gap_basis='X')
    zseam = z((2, 0), (3, 0), (2, 1), (3, 1))
    m_missing = ci.Code('M-missing-Z-seam', m.data, tuple(t for t in m.tiles if t.pauli != zseam), m.logical_x,
                        m.logical_z, m.rect)
    m2 = seam_check(p, n, g, m_missing, 'R')
    n_b = ci.rect_code(3, 4, 0, 1, 'B', 'standard', name='N_B')
    m3 = seam_check(p, n_b, g, m, 'R')
    neg = {'m1_gap_X': {'criterion_3': m1['criteria']['3_face_added_in_TP_TN_Ig'],
                        'rejected': not m1['criteria']['3_face_added_in_TP_TN_Ig']},
           'm2_missing_Z_seam_tile': {'k_M': m2['criteria']['2_k']['M'], 'rejected': m2['criteria']['2_k']['M'] == 2},
           'm3_N_B_colouring': {'n_nonface_removed': m3['n_nonface_removed'], 'rejected': m3['n_nonface_removed'] > 0}}
    return {'positive': pos, 'fixture_matches': fixture_ok, 'negatives': neg,
            'all_negatives_rejected': all(v['rejected'] for v in neg.values())}


def h3_records() -> dict[str, Any]:
    """3 E x 4 faces x {(a) P* = (A, standard), (b) (B, standard)}; (b) is recorded without expectations."""
    out: dict[str, Any] = {}
    for env in ENVELOPE_NAMES:
        rect = rect_of(ENVELOPES[env])
        for label, col in (('a', 'A'), ('b', 'B')):
            p = ci.rect_code(*rect, col, 'standard', name=f'P[{env},{col}]')
            for face in FACES:
                out[f'{env}/{label}/{face}'] = h3_record(p, face)
    a_ok = all(r.get('status') == 'completed' and r['criteria_ok'] and r['sets_match_expected']
               and r['n_nonface_removed'] == 0 for k, r in out.items() if '/a/' in k)
    return {'records': out, 'a_all_ok': a_ok, 'b_present': sum(1 for k in out if '/b/' in k) == 12,
            'scope': 'static stabilizer level only (no circuit, no schedule)'}


# ── R10 ledgers ───────────────────────────────────────────────────────────

def reserved_ledger(env_name: str) -> dict[str, Any]:
    e = ENVELOPES[env_name]
    return {'envelope': env_name, 'reserved_sites': len(pp.envelope_sites(e)),
            'note': 'reserved space only; padding and idle sites are never activated cost'}


def activation_ledger(dcolor: int, env_name: str, c: int, stages: Sequence[dict[str, Any]],
                      centres: dict[tuple, Any]) -> dict[str, Any]:
    """Cumulative activated physical positions for winner c (attempts included, no extra x4)."""
    sets = pp.stage_sets(dcolor)
    ic = {k: frozenset(geo.uv(q) for q in sets['corners'][k]['ic']) for k in CORNERS}
    loser = frozenset(geo.uv(q) for q in sets['loser_reset'][c])
    esc = frozenset().union(*(frozenset(geo.uv(q) for q in sets['corners'][c][s]) for s in pp.ESCAPE_STAGES))
    act: set = set()
    rows = []
    ic_all = frozenset().union(*ic.values())
    act |= ic_all
    rows.append({'event': 'IC attempts at all four corners (failures included)', 'new': len(ic_all), 'cumulative': len(act)})
    rows.append({'event': f'winner {c} chosen; loser reset', 'reset_positions': len(loser), 'new': len(loser - act),
                 'cumulative': len(act | loser)})
    act |= loser
    new = esc - act
    act |= esc
    rows.append({'event': 'original grafted Escape at the winner corner', 'new': len(new), 'cumulative': len(act)})
    norm_data = set()
    norm_anc = set()
    deact = set()
    for st in stages:
        if st['type'] == 'R':
            norm_data |= {(float(q[0]), float(q[1])) for q, _ in st['resets']}
        else:
            for p in st['paulis']:
                if len(p) == 1:
                    deact.add((float(p[0][0][0]), float(p[0][0][1])))
                else:
                    a = centres.get(p)
                    if a is not None:
                        norm_anc.add((float(a[0]), float(a[1])))
    new_d = norm_data - act
    new_a = norm_anc - act - norm_data
    react = (norm_data | norm_anc) & act
    act |= norm_data | norm_anc
    rows.append({'event': 'normalisation', 'new_data': len(new_d), 'new_ancilla': len(new_a),
                 'reactivated': len(react), 'deactivated_by_measurement': len(deact), 'cumulative': len(act)})
    env_sites = pp.envelope_sites(ENVELOPES[env_name])
    outside = sorted(q for q in act if q not in env_sites)
    return {'rows': rows, 'cumulative_activated_positions': len(act), 'outside_E': outside,
            'identity_holds': len(act) == len(ic_all | loser | esc | norm_data | norm_anc),
            'x4_applied': False, 'cost_computed': False,
            'note': 'positions, not a lifetime cost; failed attempts and loser reset included once (no extra x4)'}


def render_svg(dcolor: int, cells: dict[str, dict[str, Any]]) -> str:
    """Envelope / winner / P* layout per envelope (one panel per envelope; corners overlaid)."""
    scale, pad = 13.0, 1.5
    lo_u, hi_u, lo_v, hi_v = -3.0, 16.0, -3.0, 17.0
    pw = (hi_u - lo_u + 2 * pad) * scale
    ph = (hi_v - lo_v + 2 * pad) * scale
    width, height = 3 * pw, ph + 40
    X = lambda u, k: k * pw + (u - lo_u + pad) * scale
    Y = lambda v: 40 + (hi_v - v + pad) * scale
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
           f'viewBox="0 0 {width:.0f} {height:.0f}" font-family="sans-serif" font-size="11">',
           '<rect width="100%" height="100%" fill="white"/>']
    colours = ['#9467bd', '#ff7f0e', '#2ca02c', '#8c564b']
    for k, env in enumerate(ENVELOPE_NAMES):
        u0, v0, du, dv = ENVELOPES[env]
        out.append(f'<text x="{k * pw + 8:.1f}" y="16">d={dcolor} {env} {du}x{dv} origin ({u0},{v0}): '
                   f'P* data (grey), W_c off-lattice data (coloured), status per corner</text>')
        out.append(f'<rect x="{X(u0 - .5, k):.1f}" y="{Y(v0 + dv - .5):.1f}" width="{du * scale:.1f}" '
                   f'height="{dv * scale:.1f}" fill="none" stroke="#1f77b4" stroke-width="1.6"/>')
        for u in range(u0, u0 + du):
            for v in range(v0, v0 + dv):
                out.append(f'<circle cx="{X(u, k):.1f}" cy="{Y(v):.1f}" r="1.3" fill="#bbbbbb"/>')
        for c in CORNERS:
            w = winner_code(dcolor, c)
            for q in w.data:
                if not is_int_site(q):
                    out.append(f'<circle cx="{X(q[0], k):.1f}" cy="{Y(q[1]):.1f}" r="2.4" fill="{colours[c]}"/>')
            st = cells.get(f'{env}/c{c}', {}).get('status', '?')
            out.append(f'<text x="{k * pw + 8:.1f}" y="{30 + 0 * c:.1f}" dx="{c * 150}" fill="{colours[c]}">c{c}: {st}</text>')
    out.append('</svg>')
    return '\n'.join(out) + '\n'
