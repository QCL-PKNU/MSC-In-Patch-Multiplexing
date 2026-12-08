"""plan-16/20 R2 geometry of the grafted output code W_c (input of G_pad; the padded patch itself follows in S3).

``side_table(code)``: for each side s in N / S / E / W of the code's data (outermost data row / column of that side),
the edge data, the 2-body boundary tiles on that side (slot tiles) with their bases, the irregular boundary tiles
(any other tile touching the edge whose support is not a full 2 x 2 cell or a 2-body edge pair of that side), the
basis summary beta_s^P ('X' / 'Z' / 'mixed' / None), and every centre-less tile (tracking-only generators, never
measured).  ``corner_table(d, c)``: the same for W_c = ``_packed_contract.winner_code`` plus the signed extra
generators of ``actual_input_code`` (S_act), with W_c's k / commutation check.

This is the deterministic input of the facing-basis majority vote (beta_s^N fixed before the winner is known) and of
G_pad (2-body slots completed to 4-body, irregular tiles completed by adjacent cells).
"""

from __future__ import annotations

import copy
import functools
import json
from typing import Any

import stim

from cultiv._construction import _common_interface as ci

SIDES = ('N', 'S', 'E', 'W')
_AXIS = {'N': (1, max), 'S': (1, min), 'E': (0, max), 'W': (0, min)}


def edge_of(code: ci.Code, side: str) -> tuple[int, list]:
    ax, f = _AXIS[side]
    coord = f(q[ax] for q in code.data)
    return coord, sorted(q for q in code.data if q[ax] == coord)


def side_table(code: ci.Code) -> dict[str, Any]:
    out: dict[str, Any] = {}
    assigned: dict[Any, str] = {}
    for s in SIDES:
        ax, _ = _AXIS[s]
        coord, edge = edge_of(code, s)
        es = set(edge)
        slots, irregular = [], []
        for t in code.tiles:
            sup = [q for q, _ in t.pauli]
            on = [q for q in sup if q in es]
            if not on or t.measure is None:
                continue
            if len(sup) == 2 and len(on) == 2 and sup[0][ax] == sup[1][ax] == coord:
                slots.append({'support': [list(q) for q in sup], 'basis': t.basis, 'centre': list(t.measure)})
                assigned[t] = s
            elif len(sup) not in (2, 4) or (len(sup) == 2 and len(on) != 2):
                irregular.append({'support': [list(q) for q in sup], 'basis': t.basis, 'centre': list(t.measure)})
        bases = sorted({x['basis'] for x in slots})
        out[s] = {'edge_coordinate': coord, 'n_edge_data': len(edge), 'slots': slots, 'irregular': irregular,
                  'beta': bases[0] if len(bases) == 1 else ('mixed' if bases else None)}
    out['tracking_only'] = [{'support': [list(q) for q, _ in t.pauli], 'basis': t.basis} for t in code.tiles if t.measure is None]
    out['problems'] = [f'tile {t.measure} assigned to more than one side' for t in assigned if
                       sum(1 for s in SIDES if any(x['centre'] == list(t.measure) for x in out[s]['slots'])) > 1]
    return out


def integer_edges(code: ci.Code) -> dict[str, Any]:
    """Per side, the boundary of the INTEGER data lattice (a protruding graft has non-integer keys): the 2-body slots
    on that integer edge row with their bases, and the tiles touching a non-integer (graft) qubit beyond it."""
    ints = [q for q in code.data if q[0] == int(q[0]) and q[1] == int(q[1])]
    # the edge row of the regular lattice: the outermost integer row holding at least half of the longest row (a
    # protruding graft may own a few integer qubits beyond it, as in d5)
    lim = {}
    for s in SIDES:
        ax, sg = _OUT[s]
        rows: dict[Any, int] = {}
        for q in ints:
            rows[q[ax]] = rows.get(q[ax], 0) + 1
        big = max(rows.values())
        lim[s] = max((x for x, k in rows.items() if 2 * k >= big), key=lambda x: sg * x)
    out = {}
    for s in SIDES:
        ax, sg = _OUT[s]
        e = lim[s]
        slots, graft = [], []
        for t in code.tiles:
            if t.measure is None:
                continue
            sup = [q for q, _ in t.pauli]
            beyond = (t.measure[ax] - e) * sg > 0
            if not beyond:
                continue
            if len(sup) == 2 and all(q[ax] == e for q in sup):
                slots.append({'basis': t.basis, 'lateral': [q[1 - ax] for q in sup]})
            elif any(q[0] != int(q[0]) or q[1] != int(q[1]) or (q[ax] - e) * sg > 0 for q in sup):
                graft.append({'basis': t.basis, 'support': [list(q) for q in sup], 'centre': list(t.measure)})
        out[s] = {'edge': e, 'n_slots': len(slots), 'slot_bases': sorted({x['basis'] for x in slots}),
                  'slot_lateral_span': [min(min(x['lateral']) for x in slots), max(max(x['lateral']) for x in slots)] if slots else None,
                  'graft_tiles': graft}
    return out


def _is_int(q) -> bool:
    return float(q[0]).is_integer() and float(q[1]).is_integer()


def boundary_classification(code: ci.Code, *, production_ancillas=frozenset()) -> dict[str, Any]:
    """plan-21 D1, per side s (the extreme-data ``side_table`` stays a diagnostic):
    (a) the integer data edge row and its 2-body slot types (``integer_edges``);
    (b) the graft tiles beyond it (a non-integer key in the support) and the maximal protrusion of graft data;
    (c) the logical type with a representative supported on the outer layer of s (integer edge row plus the graft
        data beyond it), decided by GF(2) (stabiliser products included): it must be the partner of the slot type
        (Z slots carry an X string along the side, X slots a Z string);
    (d) the kept tiles K (no qubit on the outer layer).
    beta_s = the single slot type of (a) when (c) agrees, else 'classification_conflict' (or None without slots)."""
    from cultiv._construction import _surface_finish_circuit as sfc
    ie = integer_edges(code)
    cm = ci.css_masks(code)
    idx, hx, hz = cm
    out: dict[str, Any] = {}
    for s in SIDES:
        ax, sg = _OUT[s]
        e = ie[s]['edge']
        graft = [q for q in code.data if (q[ax] - e) * sg > 0]          # data beyond the regular edge row (graft)
        # the outer layer: the regular edge row and the graft beyond it, plus every data qubit that is outermost
        # within half a lateral unit (an irregular boundary, e.g. a bump left behind a partial strip)
        dl = list(code.data)
        lat_ = 1 - ax
        outermost = [q for q in dl if not any(abs(r[lat_] - q[lat_]) <= 0.5 and (r[ax] - q[ax]) * sg >= 0.5 for r in dl)]
        outer = sorted({q for q in dl if (_is_int(q) and q[ax] == e) or q in graft} | set(outermost))
        prot = max((abs(q[ax] - e) for q in graft), default=0)
        along = []
        for lt in 'XZ':
            checks = hz if lt == 'X' else hx
            other = ci._pure_mask(code.logical_z if lt == 'X' else code.logical_x, idx, 'Z' if lt == 'X' else 'X')
            rows = [m for m in checks if m] + [other]
            cols = [sum(1 << r for r, m in enumerate(rows) if (m >> idx[q]) & 1) for q in outer]
            if sfc._gf2_solve(cols, 1 << (len(rows) - 1)) is not None:
                along.append(lt)
        bases = ie[s]['slot_bases']
        partner = {'Z': 'X', 'X': 'Z'}
        if len(bases) != 1:
            beta = None if not bases else 'classification_conflict'
        elif along != [partner[bases[0]]]:
            beta = 'classification_conflict'
        else:
            beta = bases[0]
        outer_set = set(outer)
        out[s] = {'beta': beta, 'slot_bases': bases, 'n_slots': ie[s]['n_slots'], 'edge': e, 'graft_data': sorted(graft),
                  'max_protrusion': prot, 'graft_tiles': ie[s]['graft_tiles'], 'logical_along': along,
                  'n_kept': sum(1 for t in code.tiles if not any(q in outer_set for q, _ in t.pauli)),
                  'grafted': bool(graft),
                  'production_ancillas_beyond': sorted(a for a in production_ancillas if (a[ax] - e) * sg > 0)}
    return out


def pad_candidate(code: ci.Code, theta: dict[str, int], colouring: str | None = None, *, name: str = 'G_pad') -> dict[str, Any]:
    """DRAFT construction step of a G_pad candidate (no acceptance; the irregular-tile completion by adjacent cells
    and the GROW_E intersection basis are not implemented yet, so a construction_invalid here is a tool-stage
    finding, never a family result): theta_s rows outside the actual data edge of every
    side s, corner intersections included once, the 2-body slots of every padded side removed, every 2 x 2 cell
    touching a new site built by the draft region rule (>= 3 sites: colour-basis tile; 2 sites: edge tile if the
    face type matches), W_c's other tiles (interior, irregular, tracking-only) kept unchanged.  Returns the code
    (or construction_invalid with its reason) and its k / commutation check."""
    from cultiv._construction import _surface_finish_interface as sfi
    col = colouring or sfi.code_colouring(code)
    data = set(code.data)
    us, vs = [q[0] for q in data], [q[1] for q in data]
    if any(x != int(x) for x in us + vs):
        return {'status': 'construction_invalid', 'reason': 'non-integer data coordinates (grafted colour-code keys); '
                'the lattice embedding of this W_c is not handled by this draft builder', 'theta': dict(theta)}
    u0, u1, v0, v1 = int(min(us)), int(max(us)), int(min(vs)), int(max(vs))
    tn, ts, te, tw = (theta.get(s, 0) for s in ('N', 'S', 'E', 'W'))
    new = set()
    for u in range(u0 - tw, u1 + te + 1):
        for v in range(v0 - ts, v1 + tn + 1):
            outside = u < u0 or u > u1 or v < v0 or v > v1
            if outside:
                new.add((u, v))
    sites = data | new
    padded = {s for s in SIDES if theta.get(s, 0) > 0}
    tbl = side_table(code)
    drop = {tuple(map(tuple, x['support'])) for s in padded for x in tbl[s]['slots']}
    kept = [t for t in code.tiles if tuple(q for q, _ in t.pauli) not in drop]
    have = {t.measure for t in kept if t.measure is not None}
    tiles = list(kept)
    for u in range(u0 - tw - 1, u1 + te + 1):
        for v in range(v0 - ts - 1, v1 + tn + 1):
            corners = [(u, v), (u + 1, v), (u, v + 1), (u + 1, v + 1)]
            inside = [q for q in corners if q in sites]
            if not any(q in new for q in inside) or len(inside) < 2:
                continue
            centre = (u + .5, v + .5)
            if centre in have:
                continue
            basis = ci.colour_basis(centre[0], centre[1], col)
            if len(inside) >= 3:
                tiles.append(ci.Tile(ci.pauli((q, basis) for q in inside), centre))
                continue
            a, b = inside
            face = 'Z' if a[0] == b[0] else ('X' if a[1] == b[1] else None)
            if face is not None and basis == face:
                tiles.append(ci.Tile(ci.pauli([(a, basis), (b, basis)]), centre))
    d_sorted = tuple(sorted(sites))
    tmp = ci.Code(name, d_sorted, tuple(sorted(tiles, key=lambda t: (str(t.measure), t.pauli))), None, None,
                  (u0 - tw, u1 + te, v0 - ts, v1 + tn))
    chk = ci.code_check(tmp)
    if chk['noncommuting_pairs'] or chk['k'] != 1:
        return {'status': 'construction_invalid', 'reason': f'k {chk["k"]}, {chk["noncommuting_pairs"]} non-commuting pairs',
                'theta': dict(theta), 'colouring': col, 'n_new_sites': len(new)}
    lx, lz = ci.auto_css_logicals(d_sorted, tmp.tiles)
    g = ci.Code(name, d_sorted, tmp.tiles, lx, lz, tmp.rect)
    return {'status': 'constructed', 'code': g, 'theta': dict(theta), 'colouring': col, 'n_new_sites': len(new),
            'n_tiles': len(g.tiles), 'n_dropped_slots': len(drop), 'k': chk['k']}


_OUT = {'N': (1, 1), 'S': (1, -1), 'E': (0, 1), 'W': (0, -1)}
_GROW_TIE = ('W', 'S', 'E', 'N')            # GROW_E tie order L, B, R, T


def bulk_colouring(code: ci.Code) -> dict[str, Any]:
    """Majority colouring of the integer-lattice 4-body tiles (votes recorded; disagreeing tiles counted)."""
    votes = {'A': 0, 'B': 0}
    for t in code.tiles:
        if t.measure is None or len(t.pauli) != 4:
            continue
        cu, cv = t.measure
        if cu - int(cu) != 0.5 or cv - int(cv) != 0.5 and not (cv < 0 and abs(cv - int(cv)) == 0.5):
            continue
        for col in votes:
            if ci.colour_basis(cu, cv, col) == t.basis:
                votes[col] += 1
    best = max(votes, key=votes.get)
    return {'colouring': best, 'votes': votes}


def g_pad(s_act: ci.Code, theta: dict[str, int], *, name: str = 'G_pad') -> dict[str, Any]:
    """Native padded patch G_pad (construction + checks 0 and 5; no window / C_pre here).

    * integer data lattice of S_act; padding rows theta_s outside the actual data edge of side s; the corner blocks
      of two padded sides are included once;
    * every boundary tile of a padded side (2-body slot or irregular tile touching the edge from outside / on the
      edge) is completed by the adjacent new qubits just outside its edge qubits, keeping its basis;
    * every other cell touching a new qubit gets the bulk-colouring tile (4 / 3 corners) or, on the new outer edge,
      a 2-body slot of type beta_s of that side;
    * reset basis of a new qubit: beta_s inside the strip of side s; in a corner block the type of the nearest
      outer face, ties W, S, E, N (GROW_E); a grafted side (beta None) is never padded;
    * checks here: k = 1 and commuting tiles; every added qubit of a completed tile / extended generator is reset in
      that generator's basis; the extended logical pair.  The returned ``resets`` (reset layer) and ``extension``
      (input generator -> output generator, added qubits with reset basis; kept tiles map to themselves) are the
      input of ``validate``, which joins them with the signed producer relations (b, records) and decides every
      changed relation exactly; without ``validate`` this function claims support / commutation / logical-pair
      checks only."""
    tbl = side_table(s_act)
    beta = {s: tbl[s]['beta'] for s in SIDES}
    bad = [s for s in SIDES if theta.get(s, 0) and beta[s] not in ('X', 'Z')]
    if bad:
        return {'status': 'construction_invalid', 'reason': f'padded side(s) {bad} without a pure boundary type', 'theta': dict(theta)}
    data = set(s_act.data)
    ints = [q for q in data if q[0] == int(q[0]) and q[1] == int(q[1])]
    u0, u1 = int(min(q[0] for q in ints)), int(max(q[0] for q in ints))
    v0, v1 = int(min(q[1] for q in ints)), int(max(q[1] for q in ints))
    th = {s: theta.get(s, 0) for s in SIDES}
    U0, U1, V0, V1 = u0 - th['W'], u1 + th['E'], v0 - th['S'], v1 + th['N']
    beyond = {'N': lambda q: q[1] > v1, 'S': lambda q: q[1] < v0, 'E': lambda q: q[0] > u1, 'W': lambda q: q[0] < u0}
    blocked = sorted({s for s in SIDES if th[s] for q in data if beyond[s](q)})
    if blocked:
        return {'status': 'construction_invalid', 'reason': f'data beyond the padded edge of side(s) {blocked}', 'theta': dict(theta)}
    # strips over the ACTUAL edge row of each padded side (a protruding graft never gets padding above / beside it);
    # the corner block of two padded sides is included once
    edge0 = {'N': v1, 'S': v0, 'E': u1, 'W': u0}
    new = set()
    for s in SIDES:
        if not th[s]:
            continue
        ax, sg = _OUT[s]
        lat = 1 - ax
        lats = [q[lat] for q in ints if q[ax] == edge0[s]]
        lo_side, hi_side = ('W', 'E') if lat == 0 else ('S', 'N')
        l0, l1 = int(min(lats)) - th[lo_side], int(max(lats)) + th[hi_side]
        for t in range(1, th[s] + 1):
            for l in range(l0, l1 + 1):
                q = [0, 0]
                q[ax] = edge0[s] + sg * t
                q[lat] = l
                new.add(tuple(q))
    new -= data
    sites = data | new
    col = bulk_colouring(s_act)['colouring']
    edge = {'N': v1, 'S': v0, 'E': u1, 'W': u0}

    def on_edge(q, s):
        ax, _ = _OUT[s]
        return q[ax] == edge[s] and u0 <= q[0] <= u1 and v0 <= q[1] <= v1

    def outward(q, s):
        ax, sg = _OUT[s]
        r = list(q)
        r[ax] += sg
        return tuple(r)

    def reset_basis(q):
        u, v = q
        out_of = [s for s, cond in (('N', v > v1), ('S', v < v0), ('E', u > u1), ('W', u < u0)) if cond and th[s]]
        if len(out_of) == 1:
            return beta[out_of[0]]
        dist = {'W': u - U0, 'S': v - V0, 'E': U1 - u, 'N': V1 - v}       # corner block: nearest outer face (GROW_E)
        m = min(dist[s] for s in out_of)
        return beta[next(s for s in _GROW_TIE if s in out_of and dist[s] == m)]

    tiles, replaced, completed, covered = [], [], [], set()
    extension: list[dict[str, Any]] = []
    for t in s_act.tiles:
        supp = [q for q, _ in t.pauli]
        # a boundary tile of side s is one whose centre lies beyond the edge of s (a slot or an irregular boundary
        # tile of that side); tiles of another side that touch a corner qubit are not
        sides = [s for s in SIDES if th[s] and t.measure is not None and any(on_edge(q, s) for q in supp)
                 and (t.measure[_OUT[s][0]] - edge[s]) * _OUT[s][1] > 0]
        if not sides or t.measure is None:
            tiles.append(t)
            if t.measure is not None:
                extension.append({'kind': 'measured', 'input': t.pauli, 'output': t.pauli, 'added': []})
            continue
        add = []
        for s in sides:
            add += [outward(q, s) for q in supp if on_edge(q, s)]
        ext = ci.Tile(ci.pauli([(q, t.basis) for q in supp] + [(q, t.basis) for q in add]), t.measure)
        tiles.append(ext)
        replaced.append((t, ext, add))
        extension.append({'kind': 'measured', 'input': t.pauli, 'output': ext.pauli, 'added': [(q, reset_basis(q)) for q in add]})
        covered |= {frozenset([q, outward(q, s)]) for s in sides for q in supp if on_edge(q, s)}
    have_centres = {t.measure for t in tiles if t.measure is not None}
    end_cells: list = []
    for u in range(U0 - 1, U1 + 1):
        for v in range(V0 - 1, V1 + 1):
            corners = [(u, v), (u + 1, v), (u, v + 1), (u + 1, v + 1)]
            inside = [q for q in corners if q in sites]
            if not any(q in new for q in inside) or len(inside) < 2:
                continue
            centre = (u + .5, v + .5)
            if centre in have_centres:               # the cell of a kept / completed tile (same centre)
                continue
            basis = ci.colour_basis(centre[0], centre[1], col)
            if len(inside) >= 3:
                tiles.append(ci.Tile(ci.pauli((q, basis) for q in inside), centre))
                continue
            a, b = inside
            missing = [q for q in corners if q not in sites]
            if a[1] == b[1]:
                side = 'N' if all(q[1] > a[1] for q in missing) else 'S' if all(q[1] < a[1] for q in missing) else None
            elif a[0] == b[0]:
                side = 'E' if all(q[0] > a[0] for q in missing) else 'W' if all(q[0] < a[0] for q in missing) else None
            else:
                side = None
            if side is None:
                continue
            if th[side]:
                active = basis == beta[side]                     # new outer edge of a padded side: type beta_s
            elif beta[side] in ('X', 'Z'):
                active = basis == beta[side]                     # strip end on an unpadded side: continue its type
            else:
                end_cells.append((centre, a, b))                # strip end on the grafted side: chosen below
                continue
            if active:
                tiles.append(ci.Tile(ci.pauli([(a, basis), (b, basis)]), centre))
    d_sorted = tuple(sorted(sites))
    order = lambda ts: tuple(sorted(ts, key=lambda t: (t.measure is None, () if t.measure is None else t.measure, t.pauli)))
    # tracking-only signed generators (never measured): extended through new qubits reset in their own basis so they
    # commute with every measured tile (equal on the prepared state: the sign is carried) -- GF(2) solve
    from cultiv._construction import _surface_finish_circuit as sfc
    sp0 = ci.Space(d_sorted)
    measured = [t for t in tiles if t.measure is not None]
    mvecs = [sp0.vec(t.pauli) for t in measured]
    track_ext, track_fail = [], []
    for t in [t for t in tiles if t.measure is None]:
        tv = sp0.vec(t.pauli)
        target = sum(1 << i for i, mv in enumerate(mvecs) if not sp0.commute(tv, mv))
        cand = sorted(q for q in new if reset_basis(q) == t.basis)
        rows = [sum(1 << i for i, mv in enumerate(mvecs) if not sp0.commute(sp0.vec(ci.pauli([(q, t.basis)])), mv)) for q in cand]
        sol = sfc._gf2_solve(rows, target) if target else []
        if sol is None:
            track_fail.append(t)
            track_ext.append(t)
        else:
            track_ext.append(ci.Tile(ci.pauli(list(t.pauli) + [(cand[i], t.basis) for i in sol]), None))
            extension.append({'kind': 'tracking', 'input': t.pauli, 'output': track_ext[-1].pauli,
                              'added': [(cand[i], reset_basis(cand[i])) for i in sol]})
    tiles = measured + track_ext
    # strip ends on the grafted side: every assignment in {none, X, Z} per end cell, the first with k = 1 and
    # commuting tiles (recorded; a finite family, never an impossibility)
    import itertools
    end_choice, tried = None, 0
    for combo in itertools.product((None, 'X', 'Z'), repeat=len(end_cells)):
        extra = [ci.Tile(ci.pauli([(a, bb), (b, bb)]), c0) for (c0, a, b), bb in zip(end_cells, combo) if bb]
        cand = ci.Code(name, d_sorted, order(tiles + extra), None, None, (U0, U1, V0, V1))
        cchk = ci.code_check(cand)
        tried += 1
        if cchk['k'] == 1 and cchk['noncommuting_pairs'] == 0:
            end_choice, tiles = list(combo), tiles + extra
            break
    code = ci.Code(name, d_sorted, order(tiles), None, None, (U0, U1, V0, V1))
    chk = ci.code_check(code)
    probs = []
    if track_fail:
        probs.append(f'{len(track_fail)} tracking-only generator(s) cannot be extended through same-basis reset qubits')
    if chk['k'] != 1 or chk['noncommuting_pairs']:
        probs.append(f'k {chk["k"]}, {chk["noncommuting_pairs"]} non-commuting pairs')
    # signed span: completion x resets of the added qubits = the replaced tile
    for t, ext, add in replaced:
        if any(reset_basis(q) != t.basis for q in add):
            probs.append(f'tile {t.measure}: added qubits not reset in its basis {t.basis} (sign not carried)')
    # logical transfer: the original representative times reset Paulis of new qubits reset in the SAME basis (equal on
    # the prepared state, so the sign is carried) must commute with every padded tile (GF(2) solve)
    from cultiv._construction import _surface_finish_circuit as sfc
    sp = ci.Space(d_sorted)
    tvecs = [sp.vec(t.pauli) for t in code.tiles]
    ext_logicals = {}
    for L, nm in ((s_act.logical_x, 'X'), (s_act.logical_z, 'Z')):
        lv = sp.vec(L)
        target = sum(1 << i for i, tv in enumerate(tvecs) if not sp.commute(lv, tv))
        cand = sorted(q for q in new if reset_basis(q) == nm)
        rows = [sum(1 << i for i, tv in enumerate(tvecs) if not sp.commute(sp.vec(ci.pauli([(q, nm)])), tv)) for q in cand]
        sol = sfc._gf2_solve(rows, target) if target else []
        if sol is None:
            probs.append(f'original logical {nm} has no extension through {nm}-reset new qubits commuting with the padded tiles')
            continue
        ext_logicals[nm] = ci.pauli(list(L) + [(cand[i], nm) for i in sol])
        extension.append({'kind': f'logical_{nm}', 'input': tuple(L), 'output': ext_logicals[nm],
                          'added': [(cand[i], reset_basis(cand[i])) for i in sol]})
    if len(ext_logicals) == 2 and sp.commute(sp.vec(ext_logicals['X']), sp.vec(ext_logicals['Z'])):
        probs.append('extended logical X and Z commute (no logical pair)')
    out = {'theta': dict(theta), 'colouring': col, 'beta': beta, 'n_new': len(new), 'n_replaced': len(replaced),
           'grafted_end_cells': [list(c0) for c0, _, _ in end_cells], 'grafted_end_choice': end_choice, 'grafted_end_tried': tried,
           'k': chk['k'], 'noncommuting_pairs': chk['noncommuting_pairs'], 'rect': [U0, U1, V0, V1],
           'resets': sorted((q, reset_basis(q)) for q in new), 'extension': extension,
           'grafted_sides': [s for s in SIDES if beta[s] not in ('X', 'Z')]}
    if probs:
        if chk['noncommuting_pairs']:
            spx = ci.Space(d_sorted)
            vs = [(t, spx.vec(t.pauli)) for t in code.tiles]
            out['noncommuting_examples'] = [
                {'a': {'centre': None if a.measure is None else list(a.measure), 'basis': a.basis, 'support': [list(q) for q, _ in a.pauli]},
                 'b': {'centre': None if b.measure is None else list(b.measure), 'basis': b.basis, 'support': [list(q) for q, _ in b.pauli]}}
                for i, (a, va) in enumerate(vs) for b, vb in vs[i + 1:] if not spx.commute(va, vb)][:3]
        return dict(out, status='construction_invalid', reason='; '.join(probs[:4]), problems=probs)
    code = ci.Code(name, code.data, code.tiles, ext_logicals['X'], ext_logicals['Z'], code.rect)
    return dict(out, status='constructed', code=code, logical_extension={k: len(v) for k, v in ext_logicals.items()})


# ── signed producer relations of the S_act generators (F29) ────────────────

@functools.lru_cache(maxsize=None)
def _producers(d: int, c: int) -> dict[str, Any]:
    """Circuits and record sets fixing every S_act generator (read from the existing sources, never modified):
    * W_c tiles: the compiled Escape (``escape_body``: mpp_init harness, then the body); records = the compiler's
      open-flow measurement indices (absolute in that circuit; the compiler flows are unsigned, so b is derived);
    * signed extra generators g_c: the H_esc prefix circuit (code1a tile MPPs, then the Escape body) with the
      existing exact b and record list (``signed_extra_generators``)."""
    from cultiv._construction import _packed_realisation as pr
    from cultiv._construction import _surface_finish as sf
    comp = pr.escape_body(d, c)['compiler']
    esc_idx = {pr._to_key(c, z): i for z, i in comp.q2i.items()}
    measured = {}
    for flow in comp.open_flows.values():
        if flow == 'discard' or flow.obs_key is not None:
            continue
        measured[ci.pauli((pr._to_key(c, q), b) for q, b in flow.end.qubits.items())] = tuple(sorted(flow.measurement_indices))
    hf = sf._harness_free_prefix_body(d, c)
    tracking = {sf._pk(g['pauli']): {'b': g.get('b'), 'records': tuple(sorted(g.get('records_prefix_numbering') or ()))}
                for g in sf.signed_extra_generators(d, c)['generators']}
    return {'escape': {'circuit': comp.circuit.copy(), 'index': esc_idx, 'n': max(comp.circuit.num_qubits, len(esc_idx)),
                       'numbering': 'escape_body (mpp_init harness records, then the Escape body; compiler absolute)'},
            'h_esc': {'circuit': hf['circuit'], 'index': {k: i for i, k in enumerate(hf['names']) if k is not None}, 'n': hf['n'],
                      'numbering': 'H_esc prefix (code1a tile MPPs, then the Escape body)'},
            'measured': measured, 'tracking': tracking}


def signed_inputs(d: int, c: int) -> dict[tuple, dict[str, Any]]:
    """Claimed relation g = (-1)^(b xor sum rec[R]) of every S_act generator on its producer circuit.  W_c tiles:
    R = open-flow records, b = 'derive' (exact derivation on use); g_c: the existing signed b and records."""
    p = _producers(d, c)
    out = {g: {'kind': 'measured', 'producer': 'escape', 'records': r, 'b': 'derive'} for g, r in p['measured'].items()}
    out.update({g: {'kind': 'tracking', 'producer': 'h_esc', 'records': v['records'], 'b': v['b']} for g, v in p['tracking'].items()})
    return out


@functools.lru_cache(maxsize=None)
def _sign_bit(d: int, c: int, producer: str, pauli: tuple, records: tuple) -> int | None:
    from cultiv._construction import _exact_flow as ef
    src = _producers(d, c)[producer]
    ps = stim.PauliString(src['n'])
    for q, b in pauli:
        if q not in src['index']:
            return None
        ps[src['index'][q]] = b
    return ef.exact_sign_bit(src['circuit'], ps, records)


def _reset_relation(src: dict[str, Any], inp: tuple, out: tuple, added: list, b: int) -> dict[str, Any]:
    """Exact backward propagation of (-1)^b out through the reset layer of the added qubits (appended after the
    producer; a qubit unknown to the producer gets a fresh index): the start must be (-1)^b inp exactly."""
    from cultiv._construction import _exact_flow as ef
    idx = dict(src['index'])
    n = src['n']
    circ = stim.Circuit()
    for q, bb in added:
        if q not in idx:
            idx[q] = n
            n += 1
        circ.append({'X': 'RX', 'Y': 'RY', 'Z': 'R'}[bb], [idx[q]])
    o = stim.PauliString(n)
    want = stim.PauliString(n)
    for q, bb in out:
        o[idx[q]] = bb
    for q, bb in inp:
        if q not in idx:
            return {'holds': False, 'reason': f'input qubit {q} unknown to the producer'}
        want[idx[q]] = bb
    if b:
        o, want = -o, -want
    res = ef.backward(circ, o, [])
    if res['start'] is None:
        return {'holds': False, 'reason': res['reason']}
    s = res['start']
    return {'holds': s == want, 'reason': None if s == want else 'start differs from the signed input generator'}


def _new_reset_rule(s_act: ci.Code, theta: dict[str, int]) -> Any:
    tbl = side_table(s_act)
    beta = {s: tbl[s]['beta'] for s in SIDES}
    ints = [q for q in s_act.data if q[0] == int(q[0]) and q[1] == int(q[1])]
    u0, u1 = int(min(q[0] for q in ints)), int(max(q[0] for q in ints))
    v0, v1 = int(min(q[1] for q in ints)), int(max(q[1] for q in ints))
    th = {s: theta.get(s, 0) for s in SIDES}
    rect = (u0 - th['W'], u1 + th['E'], v0 - th['S'], v1 + th['N'])

    def rule(q):
        u, v = q
        out_of = [s for s, cond in (('N', v > v1), ('S', v < v0), ('E', u > u1), ('W', u < u0)) if cond and th[s]]
        if not out_of:
            return None
        if len(out_of) == 1:
            return beta[out_of[0]]
        dist = {'W': u - rect[0], 'S': v - rect[2], 'E': rect[1] - u, 'N': rect[3] - v}
        m = min(dist[s] for s in out_of)
        return beta[next(s for s in _GROW_TIE if s in out_of and dist[s] == m)]
    return rule, rect


def validate(d: int, c: int, s_act: ci.Code, gp: dict[str, Any], claims: dict | None = None) -> dict[str, Any]:
    """Checks 0 and signed span of a constructed G_pad, recomputed from its returned data:
    * reset layer: every new qubit reset exactly once, never an S_act data qubit (double initialisation), inside the
      padding rectangle of theta (padding boundary), in the basis of the strip rule beta_s / GROW_E (strip basis);
    * coverage: every S_act generator (W_c tile and g_c) has exactly one extension row whose output is a G_pad
      generator; a row without added qubits is the unchanged input (internal change);
    * signed span: for every g_c row and every W_c row with added qubits, the claimed relation (1 -> (-1)^b output, records) holds exactly
      on producer + reset layer (``_reset_relation`` then the exact sign bit of the input on its producer, the
      composition of the two backward propagations); logical rows: the reset-layer relation with b = 0;
    * k = 1, commuting.  Returns problems and the signed map (input / output / added / producer / records / b)."""
    claims = signed_inputs(d, c) if claims is None else claims
    probs: list[str] = []
    code = gp['code']
    data = set(s_act.data)
    rule0, rect = _new_reset_rule(s_act, {s: v for s, v in gp['theta'].items() if s in SIDES})
    gs = gp.get('grafted_strip')
    if gs:
        # grafted strip (plan-21 D4): its sites are recomputed from (side, rows, lateral, holes); a qubit added to a
        # completed tile must be reset in that tile's basis, every other strip qubit in beta_g
        ax, _ = _OUT[gs['side']]
        g_sites = set()
        for r_ in gs['rows']:
            for l_ in range(gs['lateral'][0], gs['lateral'][1] + 1):
                q_ = [0, 0]
                q_[ax], q_[1 - ax] = r_, l_
                g_sites.add(tuple(q_))
        g_sites -= set(map(tuple, gs['holes']))
        added_basis = {q: b for e in gp['extension'] if e['kind'] == 'measured' for q, b in e['added'] if q in g_sites}
        rule = lambda q: (added_basis.get(q, gp['beta_grafted']) if q in g_sites else rule0(q))
        bc_g = boundary_classification(s_act)[gs['side']]
        if gp.get('beta_grafted') != bc_g['beta'] or not bc_g['grafted']:
            probs.append(f'grafted side {gs["side"]}: declared beta {gp.get("beta_grafted")} != recomputed D1 beta {bc_g["beta"]}')
    else:
        rule = rule0
    from collections import Counter
    seen = Counter(q for q, _ in gp['resets'])
    rb = dict(gp['resets'])
    dup = sorted(q for q, k in seen.items() if k > 1)
    on_data = sorted(q for q in seen if q in data)
    if dup or on_data:
        probs.append(f'double initialisation: {len(dup)} qubit(s) reset twice, {len(on_data)} S_act data qubit(s) reset')
    if set(seen) != set(code.data) - data:
        probs.append('reset layer differs from the new qubits of G_pad')
    in_g = (lambda q: q in g_sites) if gs else (lambda q: False)
    outside = [q for q in seen if not in_g(q) and (not (rect[0] <= q[0] <= rect[1] and rect[2] <= q[1] <= rect[3]) or rule(q) is None)]
    if outside or list(gp['rect']) != list(rect):
        probs.append(f'padding boundary: {len(outside)} new qubit(s) outside the theta strips; rect {gp["rect"]} vs {list(rect)}')
    wrong = [q for q, b in gp['resets'] if rule(q) is not None and b != rule(q)]
    if wrong:
        probs.append(f'strip basis: {len(wrong)} new qubit(s) not reset in beta_s / GROW_E')
    gens = {t.pauli for t in code.tiles}
    rows = {}
    for e in gp['extension']:
        if e['input'] in rows:
            probs.append('two extension rows for one input generator')
        rows[e['input']] = e
    inputs = [t.pauli for t in s_act.tiles]
    missing = [p for p in inputs if p not in rows]
    if missing:
        probs.append(f'{len(missing)} S_act generator(s) without an extension row (e.g. weight {len(missing[0])}; g_c omitted '
                     f'{sum(1 for p in missing if claims.get(p, {}).get("kind") == "tracking")})')
    smap = []
    for p, e in rows.items():
        if e['kind'].startswith('logical'):
            rel = _reset_relation(_producers(d, c)['escape'], e['input'], e['output'], e['added'], 0)
            if not rel['holds']:
                probs.append(f'{e["kind"]}: reset-layer relation fails ({rel["reason"]})')
            smap.append({'kind': e['kind'], 'input': ci.pj(p), 'output': ci.pj(e['output']), 'added': [[*ci.qj(q), b] for q, b in e['added']],
                         'relation': rel['holds']})
            continue
        if e['output'] not in gens:
            probs.append(f'{e["kind"]} generator output not in G_pad (weight {len(e["output"])})')
        bad_add = [q for q, b in e['added'] if rb.get(q) != b]
        if bad_add:
            probs.append(f'{e["kind"]} row: {len(bad_add)} added qubit(s) not reset in the stated basis')
        if not e['added'] and e['output'] != p:
            probs.append(f'internal change: kept {e["kind"]} generator altered (weight {len(p)} -> {len(e["output"])})')
        if not e['added'] and e['kind'] != 'tracking':
            continue                           # an unchanged W_c tile: identity map, records carried
        # every g_c relation is decided (its b is an independent claim), every changed W_c tile too
        cl = claims.get(p)
        if cl is None:
            probs.append(f'{e["kind"]} generator without a producer relation')
            continue
        src = _producers(d, c)[cl['producer']]
        b_true = _sign_bit(d, c, cl['producer'], p, tuple(sorted(cl['records'])))
        b = b_true if cl['b'] == 'derive' else cl['b']
        rel = _reset_relation(src, p, e['output'], e['added'], b if b is not None else 0)
        holds = rel['holds'] and b_true is not None and b == b_true
        if not holds:
            why = rel['reason'] or ('records do not fix the input generator (no flow)' if b_true is None else f'claimed b {b} != exact {b_true}')
            probs.append(f'{e["kind"]} generator: signed relation fails ({why})')
        smap.append({'kind': e['kind'], 'input': ci.pj(p), 'output': ci.pj(e['output']), 'added': [[*ci.qj(q), bb] for q, bb in e['added']],
                     'producer': cl['producer'], 'numbering': src['numbering'], 'records': sorted(cl['records']), 'b': b,
                     'b_exact': b_true, 'relation': holds})
    chk = ci.code_check(code)
    if chk['k'] != 1 or chk['noncommuting_pairs']:
        probs.append(f'k {chk["k"]}, {chk["noncommuting_pairs"]} non-commuting pairs')
    return {'problems': probs, 'signed_map': smap, 'n_rows': len(rows), 'n_changed': len(smap),
            'digest': ci._sha(str(sorted((r['kind'], str(r['input']), str(r['output']), str(r.get('records')), r.get('b')) for r in smap)))}


TAMPERS = ('flip_b_g_c', 'omit_g_c', 'internal_change', 'double_init', 'strip_basis', 'padding_boundary', 'drop_record', 'swap_records')


def record_oracle(d: int, c: int, producer: str, pauli: tuple, records: tuple) -> dict[str, Any]:
    """The exact decision of both signs of ``1 -> (-1)^b g xor rec[records]`` on the producer circuit together with
    stim's probabilistic ``has_flow`` of both signs (``_exact_flow.cross_check``)."""
    from cultiv._construction import _exact_flow as ef
    src = _producers(d, c)[producer]
    ps = stim.PauliString(src['n'])
    for q, b in pauli:
        if q not in src['index']:
            return {'exact_holds': None, 'exact_opposite': None, 'has_flow': None, 'has_flow_opposite': None, 'agree': False,
                    'reason': f'qubit {q} unknown to the producer'}
        ps[src['index'][q]] = b
    cc = ef.cross_check(src['circuit'], stim.PauliString(src['n']), ps, sorted(records))
    return {'exact_holds': bool(cc['exact']['holds']), 'exact_opposite': bool(cc['exact']['opposite_holds']),
            'has_flow': cc['has_flow_cross_check']['signed'], 'has_flow_opposite': cc['has_flow_cross_check']['opposite'], 'agree': cc['agree']}


def _no_flow(o: dict[str, Any]) -> bool:
    return o.get('exact_holds') is False and o.get('exact_opposite') is False and o.get('agree') is True


NEGATIVE_REASONS = {'flip_b_g_c': 'claimed b', 'omit_g_c': 'without an extension row', 'internal_change': 'internal change',
                    'double_init': 'double initialisation', 'strip_basis': 'strip basis', 'padding_boundary': 'padding boundary',
                    'drop_record': 'records do not fix the input generator (no flow)',
                    'swap_records': 'records do not fix the input generator (no flow)'}


def negative_detail(d: int, c: int, gp: dict[str, Any], claims: dict, kind: str) -> dict[str, Any]:
    """plan-28 N1: the deterministic target of a record negative.  drop_record: the changed W_c rows with records in
    extension order, each record in sorted order -- the first (row, record) whose removal leaves a record set for which
    the oracle decides NO flow of either sign (exact) and has_flow agrees; swap_records: the ordered row pairs (i, j)
    with different records -- the first one where row i with records_j satisfies the same condition.  Other kinds keep
    their fixed target.  ``unconstructible`` when no such tamper exists (a failure, never a pass)."""
    rows = [e for e in gp['extension'] if e['kind'] == 'measured' and e['added'] and (claims.get(e['input']) or {}).get('records')]
    if kind == 'drop_record':
        for i, e in enumerate(rows):
            cl = claims[e['input']]
            recs = tuple(sorted(cl['records']))
            for r in recs:
                after = tuple(x for x in recs if x != r)
                o = record_oracle(d, c, cl['producer'], e['input'], after)
                if _no_flow(o):
                    return {'kind': kind, 'rule': 'first changed W_c row (extension order) x record (sorted) whose removal leaves no flow of '
                                                  'either sign', 'row_index': i, 'row_input': ci.pj(e['input']), 'records_before': list(recs),
                            'records_after': list(after), 'oracle': o}
        return {'kind': kind, 'unconstructible': True, 'rows_scanned': len(rows)}
    if kind == 'swap_records':
        for i, ei in enumerate(rows):
            for j, ej in enumerate(rows):
                ri, rj = tuple(sorted(claims[ei['input']]['records'])), tuple(sorted(claims[ej['input']]['records']))
                if i == j or ri == rj:
                    continue
                o = record_oracle(d, c, claims[ei['input']]['producer'], ei['input'], rj)
                if _no_flow(o):
                    return {'kind': kind, 'rule': 'first ordered pair (i, j) of changed W_c rows with different records where row i with '
                                                  'records_j has no flow of either sign', 'row_index': i, 'source_row_index': j,
                            'row_input': ci.pj(ei['input']), 'records_before': list(ri), 'records_after': list(rj), 'oracle': o}
        return {'kind': kind, 'unconstructible': True, 'rows_scanned': len(rows)}
    if kind == 'flip_b_g_c':
        trk = next((e for e in gp['extension'] if e['kind'] == 'tracking'), None)
        if trk is None or trk['input'] not in claims:
            return {'kind': kind, 'unconstructible': True}
        cl = claims[trk['input']]
        o = record_oracle(d, c, cl['producer'], trk['input'], tuple(sorted(cl['records'])))
        return {'kind': kind, 'rule': 'the g_c claim with its b flipped', 'b_claimed': cl['b'], 'b_flipped': cl['b'] ^ 1, 'oracle': o,
                'original_sign_holds': (o['exact_holds'] if cl['b'] == 0 else o['exact_opposite']) is True,
                'flipped_sign_fails': (o['exact_opposite'] if cl['b'] == 0 else o['exact_holds']) is False}
    return {'kind': kind, 'rule': 'fixed target (unchanged)'}


def tamper(gp: dict[str, Any], claims: dict, kind: str, *, d: int | None = None, c: int | None = None,
           detail: dict | None = None) -> tuple[dict[str, Any], dict]:
    """A negative control: a copy of (G_pad, claims) with one defect of the given kind (every kind must be rejected
    by ``validate``).  The record kinds need (d, c) or a precomputed ``negative_detail``."""
    if kind in ('drop_record', 'swap_records') and detail is None:
        if d is None or c is None:
            raise ValueError(f'{kind} needs (d, c) for its oracle-selected target')
        detail = negative_detail(d, c, gp, claims, kind)
    gp = dict(gp, extension=copy.deepcopy(gp['extension']), resets=list(gp['resets']))
    claims = copy.deepcopy(claims)
    code = gp['code']
    tiles = list(code.tiles)
    data = list(code.data)
    rows = gp['extension']
    trk = next((e for e in rows if e['kind'] == 'tracking'), None)
    done = [e for e in rows if e['kind'] == 'measured' and e['added']]
    if kind == 'flip_b_g_c':
        claims[trk['input']]['b'] ^= 1
    elif kind == 'omit_g_c':
        rows.remove(trk)
        tiles = [t for t in tiles if t.pauli != trk['output']]
    elif kind == 'internal_change':
        e = next(e for e in rows if e['kind'] == 'measured' and not e['added'] and len(e['input']) == 4)
        t = next(t for t in tiles if t.pauli == e['output'])
        e['output'] = e['output'][:3]
        tiles[tiles.index(t)] = ci.Tile(e['output'], t.measure)
    elif kind == 'double_init':
        gp['resets'].append(gp['resets'][0])
    elif kind == 'strip_basis':
        q, b = next((q, b) for e in done for q, b in e['added'])
        nb = 'X' if b == 'Z' else 'Z'
        gp['resets'] = [(qq, nb if qq == q else bb) for qq, bb in gp['resets']]
        for e in rows:
            e['added'] = [(qq, nb if qq == q else bb) for qq, bb in e['added']]
    elif kind == 'padding_boundary':
        U0, U1, V0, V1 = gp['rect']
        q = (U0 - 1, V0) if gp['theta'].get('W') else (U1 + 1, V0) if gp['theta'].get('E') else (U0, V1 + 1) if gp['theta'].get('N') else (U0, V0 - 1)
        data.append(q)
        gp['resets'].append((q, 'Z'))
    elif kind in ('drop_record', 'swap_records'):
        # plan-28 N1: the oracle-selected record relation (``negative_detail``); unconstructible leaves the claims
        # unchanged (a no-op, which the negative check reports as a failure)
        if not detail.get('unconstructible'):
            inp = next(e['input'] for e in rows if ci.pj(e['input']) == detail['row_input'])
            claims[inp]['records'] = tuple(detail['records_after'])
    else:
        raise ValueError(kind)
    gp['code'] = ci.Code(code.name, tuple(sorted(data)), tuple(tiles), code.logical_x, code.logical_z, code.rect)
    return gp, claims


# ── check 4: the C_pre window from B_prep ──────────────────────────────────

R_PAD = (2, 15)
WINDOW_START = 'H_conv@B_prep'


def measured_code(code: ci.Code) -> ci.Code:
    """The tiles a physical round measures (tracking-only generators are never measured)."""
    return ci.Code(code.name, code.data, tuple(t for t in code.tiles if t.measure is not None), code.logical_x, code.logical_z, code.rect)


def pad_stages(gp: dict[str, Any], r: int) -> list[dict[str, Any]]:
    """The G_pad body: the reset layer, then r rounds of the measured G_pad tiles."""
    from cultiv._construction import _pheno_window as pw
    return [ci.stage_r(gp['resets'])] + pw.rounds_stages(measured_code(gp['code']), r, tag='pad')


def occupancy(d: int, c: int, s_act: ci.Code, gp: dict[str, Any], r: int) -> dict[str, Any]:
    """Check 2 (R14 occupancy of the centre-ancilla compilation, ``resource_violations``): the S_act centres take
    precedence, then the G_pad centres; blocking = an ancilla that is live data, reused in a stage, or a non-unit
    edge outside the production round edges."""
    from cultiv import _packed_contract as pc
    from cultiv._construction import _packed_realisation as pr
    from cultiv._construction import _surface_finish as sf
    meas = measured_code(gp['code'])
    centres = sf.segment_centres([s_act, meas])
    viol = pr.resource_violations(s_act.data, pad_stages(gp, r), centres)
    prod_edges = pc.winner_round_edges(d, c)
    blocking = [v for v in viol if v['kind'] in ('ancilla_is_live_data', 'ancilla_reused_in_stage')
                or (v['kind'] == 'non_unit_edge' and frozenset(tuple(x) for x in v['edge']) not in prod_edges)]
    kinds: dict[str, int] = {}
    for v in viol:
        kinds[v['kind']] = kinds.get(v['kind'], 0) + 1
    return {'ok': not blocking, 'n_violations': len(viol), 'by_kind': kinds, 'n_blocking': len(blocking), 'examples': blocking[:3]}


# ── check 2 (plan-21 D2): hardware realisation of one G_pad round ─────────

REALISATION_VARIANTS = ('artificial_edge', 'closure_gate_missing', 'ancilla_on_data', 'layer_conflict', 'cx_direction', 'sign_error')


_H_GATE = {'R': 'RX', 'RX': 'R', 'RZ': 'RX', 'M': 'MX', 'MX': 'M', 'MZ': 'MX', 'MR': 'MRX', 'MRX': 'MR', 'MRZ': 'MRX', 'H': 'H'}


def _h_conjugate(circ: stim.Circuit) -> stim.Circuit:
    """The circuit conjugated by H on every qubit (the BA frame P^H): CX targets reversed, R <-> RX, M <-> MX, MPP
    letters swapped; the same edges and layers."""
    out = stim.Circuit()
    for inst in circ.flattened():
        name, tg, args = inst.name, inst.targets_copy(), inst.gate_args_copy()
        if name in ('CX', 'CNOT', 'ZCX'):
            out.append('CX', [t for a, b in zip(tg[::2], tg[1::2]) for t in (b, a)], args)
        elif name == 'CZ':
            raise ci.ToolError('CZ in a production round is not handled by the BA frame')
        elif name in _H_GATE:
            out.append(_H_GATE[name], tg, args)
        elif name == 'MPP':
            out.append('MPP', [t if t.is_combiner else (stim.target_z(t.value, t.is_inverted_result_target) if t.is_x_target
                                                     else stim.target_x(t.value, t.is_inverted_result_target) if t.is_z_target else t)
                               for t in tg], args)
        else:
            gd = stim.gate_data(name)
            if gd.is_unitary and not gd.is_two_qubit_gate and name not in ('I',):
                raise ci.ToolError(f'single-qubit gate {name} in a production round is not handled by the BA frame')
            out.append(inst)
    return out


@functools.lru_cache(maxsize=None)
def _chunk_view(d: int, c: int, h: bool = False) -> dict[str, Any]:
    """The actual production round (``code3_round_chunk``): units, records, (u, v) keys, and every tile flow with
    the sign the chunk realises (exact).  ``h``: the BA frame P^H (the round conjugated by H on every qubit, flows
    with X <-> Z)."""
    from cultiv._construction import _exact_flow as ef
    from cultiv._construction import _packed_realisation as pr
    ch = pr.code3_round_chunk(d, c)
    circ = _h_conjugate(ch.circuit) if h else ch.circuit
    nq = circ.num_qubits
    sw = (lambda b: {'X': 'Z', 'Z': 'X', 'Y': 'Y'}[b]) if h else (lambda b: b)
    i2k = {i: pr._to_key(c, z) for z, i in ch.q2i.items()}
    units = pr._circuit_units(circ)
    recq = pr._record_qubits(circ)
    flows, data = [], set()
    for f in ch.flows:
        for q in list(f.start.qubits) + list(f.end.qubits):
            data.add(ch.q2i[q])
        if f.obs_key is not None or not f.measurement_indices:
            continue
        inp, outp = pr._flow_paulis(ch, f, nq)
        if h:
            inp, outp = _swap_ps(inp), _swap_ps(outp)
        ex = ef.exact_flow(circ, inp, outp, list(f.measurement_indices))
        if ex['status'] == 'no_flow':
            raise ci.ToolError(f'production round flow {f} is not an exact flow of its own chunk (h={h})')
        flows.append({'start': ci.pauli((pr._to_key(c, q), sw(b)) for q, b in f.start.qubits.items()),
                      'end': ci.pauli((pr._to_key(c, q), sw(b)) for q, b in f.end.qubits.items()),
                      'ms': tuple(f.measurement_indices), 'sign': 0 if ex['holds'] else 1,
                      'superdense': any('superdense' in x for x in f.flags)})
    return {'units': units, 'recq': recq, 'i2k': i2k, 'flows': flows, 'data': data, 'nq': nq, 'h': h}


def _swap_ps(p: stim.PauliString) -> stim.PauliString:
    out = stim.PauliString(len(p))
    for i in range(len(p)):
        if p[i]:
            out[i] = {1: 'Z', 2: 'Y', 3: 'X'}[p[i]]
    return out if p.sign == 1 else -out


def _pair_ancilla_keys(d: int, c: int, pauli: tuple, h: bool = False) -> set:
    """(u, v) keys of the production pair ancillas measuring ``pauli`` (closed under ancilla-ancilla gates)."""
    cv = _chunk_view(d, c, h)
    pair = {cv['recq'][m] for f in cv['flows'] if pauli in (f['start'], f['end']) for m in f['ms']}
    grown = True
    while grown:
        grown = False
        for _, _, tg, k in cv['units']:
            if len(tg) == 2 and k is None:
                for x, y in ((tg[0], tg[1]), (tg[1], tg[0])):
                    if x in pair and y not in cv['data'] and y not in pair:
                        pair.add(y)
                        grown = True
    return {cv['i2k'][q] for q in pair}


def _unit_qubits(u: tuple) -> list[int]:
    return [q for q, _ in u[2]] if u[1] == 'MPP' else list(u[2])


def round_circuit(d: int, c: int, gp: dict[str, Any], *, variant: str | None = None, search_base: bool = False) -> dict[str, Any]:
    """One G_pad round as a gate circuit (plan-21 D2): the actual production round with the measurement circuits of
    the changed tiles removed (every unit touching their superdense pair ancillas, closed under ancilla-ancilla
    gates), then one centre-ancilla primitive per new / changed tile and per unchanged tile whose production
    measurement was removed with a pair (R/RX a; one CX per layer; M/MX a).  Returns the circuit, the qubit keys,
    the kept production flows (records remapped) and the primitive records."""
    from cultiv._construction import _packed_realisation as pr
    cv = _chunk_view(d, c, bool(gp.get('h_frame')))
    units, recq, i2k = cv['units'], cv['recq'], cv['i2k']
    code = gp['code']
    measured = [t for t in code.tiles if t.measure is not None]
    from cultiv._construction import _exact_flow as ef
    data = set(code.data)
    rows = [e for e in gp['extension'] if e['kind'] == 'measured' and e['added']]
    out_of = {e['input']: e['output'] for e in rows}
    added_of = {e['input']: e['added'] for e in rows}
    changed = set(out_of)
    old = {e['input'] for e in gp['extension'] if e['kind'] == 'measured'}
    centre_of = {t.pauli: t.measure for t in measured}

    def pair_of(tiles: set) -> set[int]:
        """Superdense pair ancillas of the given (old) tiles, closed under ancilla-ancilla gates."""
        pair = set()
        for f in cv['flows']:
            if f['start'] in tiles or f['end'] in tiles:
                pair |= {recq[m] for m in f['ms']}
        grown = True
        while grown:
            grown = False
            for _, _, tg, k in units:
                if len(tg) == 2 and k is None:
                    for x, y in ((tg[0], tg[1]), (tg[1], tg[0])):
                        if x in pair and y not in cv['data'] and y not in pair:
                            pair.add(y)
                            grown = True
        return pair

    def prim_ok(p: tuple) -> bool:
        a = centre_of.get(p)
        return a is not None and a not in data and all(pr.is_unit_edge(a, q) for q, _ in p)
    # changed tiles whose completion has no unit-diagonal centre are realised by closure extension (plan-21 D4): their
    # production pair is kept (with every changed tile sharing it); the other changed tiles drop their pair
    ext_old = {o for o in changed if not prim_ok(out_of[o])}
    while True:
        kp = pair_of(ext_old)
        more = {o for o in changed - ext_old if pair_of({o}) & kp}
        if not more:
            break
        ext_old |= more
    keep_pair = pair_of(ext_old)
    # production tiles without an extension row are no longer stabilisers of the round (e.g. the facing slots a merge
    # replaces): their production measurement is removed with its pair (partners re-measured by primitives)
    prod_tiles = {p for f in cv['flows'] for p in (f['start'], f['end']) if p}
    removed = prod_tiles - old
    pair = pair_of((changed - ext_old) | removed) - keep_pair
    keep = [i for i, u in enumerate(units) if not any(q in pair for q in _unit_qubits(u))]
    if variant == 'closure_gate_missing':
        drop = next(i for i in keep if len(units[i][2]) == 2 and units[i][3] is None)
        keep.remove(drop)
    k2i = {k: i for i, k in i2k.items()}
    n = cv['nq']
    for q in sorted(code.data):
        if q not in k2i:
            k2i[q] = n
            n += 1
    seq: list[tuple] = [('u', i) for i in keep]

    def build(seq_):
        cc = stim.Circuit()
        rm: dict[int, int] = {}
        last = None
        for j, ent in enumerate(seq_):
            if ent[0] == 'u':
                li, name, tg, k = units[ent[1]]
            else:
                li, name, tg, k = ('x', j), 'CX', ent[1], None
            if last is not None and li != last:
                cc.append('TICK')
            last = li
            if name == 'MPP':
                pts = []
                for q, b in tg:
                    if pts:
                        pts.append(stim.target_combiner())
                    pts.append({'X': stim.target_x, 'Y': stim.target_y, 'Z': stim.target_z}[b](q))
                cc.append('MPP', pts)
            else:
                cc.append(name, list(tg))
            if k is not None:
                rm[k] = len(rm)
        cc.append('TICK')
        return cc, rm
    # closure extension: for every added qubit of an extended tile, a CX with a unit-adjacent pair ancilla inserted
    # after one of that ancilla's operations (both directions tried); accepted when every flow of the pair holds exactly
    cur = {o: o for o in ext_old}
    ext_new = {out_of[o] for o in ext_old}
    ext_fail, ext_rows = [], []
    if search_base:
        # base of the complete schedule search (plan-24 E2): no greedy insertion; the extended tiles are judged by their
        # FINAL completed Pauli (the search inserts the CX gates)
        cur = {o: out_of[o] for o in ext_old}
    for o in (sorted(ext_old) if not search_base else []):
        anc = sorted(pair_of({o}) & keep_pair)
        po = pair_of({o})
        pair_recs = {m for m, q in enumerate(recq) if q in po}       # every flow using a record of the pair is re-checked
        for q, b in added_of[o]:
            target = ci.pauli(list(cur[o]) + [(q, b)])
            done = False
            for a in anc:
                if not pr.is_unit_edge(i2k[a], q):
                    continue
                pos = [j for j, ent in enumerate(seq) if ent[0] == 'u' and a in _unit_qubits(units[ent[1]])]
                for j in pos:
                    for pair_ in ((k2i[q], a), (a, k2i[q])):
                        trial = seq[:j + 1] + [('x', pair_)] + seq[j + 1:]
                        cc, rm = build(trial)
                        nn = max(cc.num_qubits, n)
                        trial_cur = dict(cur)
                        trial_cur[o] = target
                        ok = True
                        for f in cv['flows']:
                            if not set(f['ms']) & pair_recs or not all(m in rm for m in f['ms']):
                                continue
                            st = trial_cur.get(f['start'], f['start'])
                            en = trial_cur.get(f['end'], f['end'])
                            out = _ps_keys(en, k2i, nn)
                            ex = ef.exact_flow(cc, _ps_keys(st, k2i, nn), -out if f['sign'] else out, [rm[m] for m in f['ms']])
                            if not ex['holds']:
                                ok = False
                                break
                        # hooks onto the ancilla through other tiles containing q can cancel only once every added
                        # qubit is inserted, so they are decided by the final round check (``realisation``)
                        if ok:
                            seq, cur[o], done = trial, target, True
                            ext_rows.append({'tile': list(centre_of.get(out_of[o]) or []), 'qubit': list(q), 'ancilla': list(i2k[a]),
                                             'direction': 'q->a' if pair_[0] == k2i[q] else 'a->q'})
                            break
                    if done:
                        break
                if done:
                    break
            if not done:
                ext_fail.append({'tile': ci.pj(o), 'qubit': list(q)})
                break
    circ, rec_map = build(seq)
    kept_flows = []
    for f in cv['flows']:
        if all(m in rec_map for m in f['ms']):
            kept_flows.append(dict(f, start=cur.get(f['start'], f['start']), end=cur.get(f['end'], f['end'])))
    covered = {f['start'] for f in kept_flows} | {f['end'] for f in kept_flows}
    prim = sorted((t for t in measured if t.pauli not in covered), key=lambda t: (t.measure, t.pauli))
    prim_rows, rho_cells = [], []
    prod_keys = {i2k[q] for i in keep for q in _unit_qubits(units[i]) if q not in cv['data']}
    for j, t in enumerate(prim):
        a = t.measure
        if search_base and variant is None and a in prod_keys:
            # a primitive on a production ancilla (time-shared connection cell): a rho variable of the schedule search
            # (plan-24 E3); its greedy position is right after the measurement count reached here
            rho_cells.append({'tile': t.pauli, 'ancilla': a, 'basis': t.basis, 'anchor_m': circ.num_measurements})
            continue
        if variant == 'ancilla_on_data' and j == 0:
            a = next(q for q in sorted(code.data) if q not in t.support)     # a live data qubit outside the tile
        if a not in k2i:
            k2i[a] = n
            n += 1
        ai, b = k2i[a], t.basis
        if not (variant == 'reset_missing' and j == 0):        # negative: a time-shared ancilla reused without a reset
            circ.append({'X': 'RX', 'Z': 'R'}[b], [ai])
        circ.append('TICK')
        for m, (q, _) in enumerate(t.pauli):
            pair_ = [ai, k2i[q]] if b == 'X' else [k2i[q], ai]
            if variant == 'cx_direction' and j == 0 and m == 0:
                pair_ = pair_[::-1]
            circ.append('CX', pair_)
            if not (variant == 'layer_conflict' and j == 0 and m == 0):
                circ.append('TICK')
        circ.append({'X': 'MX', 'Z': 'M'}[b], [ai])
        if variant == 'sign_error' and j == 0:
            circ.append({'X': 'Z', 'Z': 'X'}[b], [k2i[t.pauli[0][0]]])
        circ.append('TICK')
        prim_rows.append({'tile': t.pauli, 'ancilla': a, 'record': circ.num_measurements - 1})
    if variant == 'pair_layer_overlap':
        # negative: a gate on a production pair ancilla placed in the layer where the production round already uses it
        flat = list(circ.flattened())
        k = next(i for i, inst in enumerate(flat) if inst.name == 'CX')
        a0 = flat[k].targets_copy()[1].value
        other = next(q for q in range(circ.num_qubits) if q != a0 and all(t.value != q for t in flat[k].targets_copy()))
        new = stim.Circuit()
        for i, inst in enumerate(flat):
            new.append(inst)
            if i == k:
                new.append('CX', [other, a0])
        circ = new
    if variant == 'artificial_edge':
        u, v = sorted(q for q in code.data if float(q[0]).is_integer() and float(q[1]).is_integer())[0]
        circ.append('CX', [k2i[(u, v)], k2i[(u + 1, v)] if (u + 1, v) in k2i else k2i[(u, v + 1)]])
        circ.append('TICK')
    i2k_all = {i: k for k, i in k2i.items()}
    prod_anc = {i2k[q] for i in keep for q in _unit_qubits(units[i]) if q not in cv['data']}
    return {'circuit': circ, 'i2k': i2k_all, 'k2i': k2i, 'kept_flows': kept_flows, 'rec_map': rec_map, 'primitives': prim_rows,
            'rho_cells': rho_cells, 'production_ancillas': prod_anc, 'extension_rows': ext_rows, 'extension_failures': ext_fail, 'n_removed_tiles': len(removed),
            'ext': {'tiles': sorted(ext_old), 'out_of': {o: out_of[o] for o in ext_old}, 'added_of': {o: added_of[o] for o in ext_old},
                    'pairs': {o: sorted(pair_of({o}) & keep_pair) for o in ext_old}},
            'pair_ancillas': {i2k[q] for q in pair}, 'n_removed_units': len(units) - len(keep)}


def scheduled_rc(sp_: dict, assign: dict) -> dict[str, Any]:
    """The round of one schedule as ``realisation`` reads it: the built circuit, the production record map and the
    primitive rows re-indexed to the records of that circuit, and one primitive row per rho cell."""
    base, variables = sp_['base'], sp_['variables']
    recs: dict = {}
    circ = _sched_build(sp_['units'], variables, assign, records=recs)
    prims = [dict(p, record=recs[('u', p['record'])]) for p in base['primitives']]
    for i, v in enumerate(variables):
        if v.get('kind') == 'rho' and i in recs:
            cell = base['rho_cells'][v['cell']]
            gates, _ = v['domain'][assign[i]]
            prims.append({'tile': cell['tile'], 'ancilla': base['i2k'][gates[-1][1][0]], 'record': recs[i]})
    return dict(base, circuit=circ, primitives=prims, rec_map={m: recs[('u', r)] for m, r in base['rec_map'].items()})


def realisation_search(d: int, c: int, gp: dict[str, Any], *, budget: int = 20000, prune: bool = True, greedy_first: bool = True,
                       first: bool = True, resume: dict | None = None) -> dict[str, Any]:
    """plan-24 E2: the realisation of a round with closure-extended tiles.  The greedy ``round_circuit`` result is a
    sound fast path when it passes the final check; otherwise (or on its ext_fail) the complete search over sigma =
    (pair-ancilla subset of size 1-2 with an allowed edge to q, CX direction set by the tile basis, absolute slot after an
    operation of the first ancilla) per (extended tile, added qubit), and rho (anchor, sub-layer, reset) per connection
    cell (``search_space``), with the closed pruning rules only.  Status 'accepted' (first accepted schedule: its
    assignment, circuit digest and check; with ``first`` the search stops there), 'finite_family_failure' (full
    coverage, none accepted, legal manifest) or 'unresolved' (budget or an illegal manifest)."""
    greedy = realisation(d, c, gp)
    if greedy['ok'] and greedy_first and resume is None:
        return {'status': 'accepted', 'path': 'greedy', 'check': greedy, 'manifest': None, 'digest': greedy['digest']}
    sp_ = search_space(d, c, gp)
    base, units, variables, flows, n, excluded = (sp_[k] for k in ('base', 'units', 'variables', 'flows', 'n', 'excluded'))

    def accept(circ, assign):
        return realisation(d, c, gp, rc=scheduled_rc(sp_, assign))['ok']
    res = schedule_search(units, variables, flows, accept, nq=n, budget=budget, diagnostics=False, prune=prune, first=first, resume=resume)
    man = dict(res['manifest'], excluded_edges=excluded, n_variables=len(variables), n_rho=sum(1 for v in variables if v.get('kind') == 'rho'),
               centre_primitive=sp_['centre_primitive'], rho_excluded_ancillas=sp_['rho_excluded_ancillas'], k_max=sp_['k_max'])
    legal = check_manifest(units, variables, flows, res['manifest'], nq=n,
                           claimed_status='accepted' if res['accepted'] else ('unresolved' if man['truncated'] else 'finite_family_failure'))
    man['legality_problems'] = legal
    out = {'path': 'search', 'manifest': man, 'greedy_problems': greedy['problems'], 'accepted_digests': sorted(a['digest'] for a in res['accepted']),
           'variables': [{'name': v['name'], 'kind': v.get('kind'), 'domain_size': len(v['domain'])} for v in variables]}
    if res['accepted']:
        acc = res['accepted'][0]
        return dict(out, status='accepted', assignment=acc['assignment'], digest=acc['digest'],
                    check=realisation(d, c, gp, rc=scheduled_rc(sp_, acc['assignment'])))
    return dict(out, status='unresolved' if (man['truncated'] or legal) else 'finite_family_failure')


PAD_SEARCH_BUDGET = 5000


def _realise_ckpt_path(d: int, c: int, gp: dict[str, Any], directory):
    from pathlib import Path
    from cultiv._outer import _store
    key = {'d': d, 'c': c, 'code': ci._sha(str((gp['code'].data, gp['code'].tiles))), 'extension': ci._sha(str(gp.get('extension'))),
           'h': bool(gp.get('h_frame')), 'source': _store.source_fingerprint('four_patch')['combined']}
    return Path(directory) / f'realise-{_store.sha(key)[:20]}.json', key


def realise_checkpoint_dir():
    """The worktree's checkpoint directory of the padding schedule searches (plan-28 F2)."""
    from cultiv._outer import REPO_ROOT
    return REPO_ROOT / 'code' / '.outer_locks' / 'realise'


def realise(d: int, c: int, gp: dict[str, Any], *, budget: int = PAD_SEARCH_BUDGET, checkpoint_dir=None,
            max_units: int | None = None) -> dict[str, Any]:
    """The realisation used by every candidate path (review F37): the greedy round when it passes (the first leaf of
    the complete search); otherwise the complete schedule search (``realisation_search``) -- a greedy failure is never
    a failure by itself.  plan-28 F2: the search runs in units of ``budget`` nodes; a truncated unit is continued with
    ``resume=`` (with ``checkpoint_dir`` the truncated manifest is saved atomically after every unit and a later call
    resumes from it) until it ends, or ``max_units`` units (then 'unresolved').  Returns the ``realisation`` result of
    the adopted round with 'path', the search summary ('status' accepted / finite_family_failure / unresolved, manifest
    summary, units) and the greedy diagnostics."""
    rz = realisation(d, c, gp)
    if rz['ok']:
        return dict(rz, path='greedy', search_status='accepted', search=None, greedy_extension_failures=[])
    state, path, key = None, None, None
    if checkpoint_dir is not None:
        path, key = _realise_ckpt_path(d, c, gp, checkpoint_dir)
        try:
            obj = json.loads(path.read_text())
            if obj.get('key') == json.loads(json.dumps(key)):
                state = obj['manifest']
        except (OSError, ValueError):
            state = None
    units = 0
    while True:
        rs = realisation_search(d, c, gp, budget=budget, greedy_first=False, resume=state)
        units += 1
        man_ = rs.get('manifest') or {}
        if not (rs['status'] == 'unresolved' and man_.get('truncated')):
            break
        state = json.loads(json.dumps({k: man_.get(k) for k in ('domain_sizes', 'total', 'prunes', 'pruned_weight', 'k3_evidence', 'pruned',
                                                                  'leaf_assignments', 'diagnostics', 'leaves', 'accepted_leaves', 'truncated',
                                                                  'resume_prefix', 'accepted_records', 'nodes_total', 'nodes')}, default=str))
        if path is not None:
            import os
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
            with open(tmp, 'w') as f:
                f.write(json.dumps({'key': key, 'manifest': state}) + '\n')
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        if max_units is not None and units >= max_units:
            break
    man = rs.get('manifest') or {}
    summary = {'status': rs['status'], 'assignment': rs.get('assignment'), 'digest': rs.get('digest'), 'variables': rs.get('variables'),
               'manifest': {k: man.get(k) for k in ('domain_sizes', 'total', 'prunes', 'pruned_weight', 'leaves', 'accepted', 'truncated',
                                                    'stopped_at_first', 'nodes', 'resume_prefix', 'coverage_ok', 'coverage_digest',
                                                    'legality_problems', 'n_rho', 'excluded_edges')}, 'units': units}
    if checkpoint_dir is not None and man:
        # code-review F40: the full manifest of a completed search (every prune / leaf, the evidence ``check_manifest``
        # re-derives), keyed by its patch input, kept content-addressed by its coverage digest (fsync + atomic replace;
        # the same name with other bytes is refused) and referenced from the summary
        summary['manifest_file'] = store_padding_manifest(checkpoint_dir, key, man)
    diag = {'greedy_problems': rz['problems'], 'greedy_extension_failures': rz['extension_failures']}
    if rs['status'] == 'accepted':
        return dict(rs['check'], path='search', search_status='accepted', search=summary, **diag)
    return dict(rz, ok=False, path='search', search_status=rs['status'], search=summary,
                problems=rz['problems'] + [f'complete schedule search: {rs["status"]}'], **diag)


MANIFEST_EVIDENCE_KEYS = ('domain_sizes', 'total', 'prunes', 'pruned_weight', 'k3_evidence', 'pruned', 'leaf_assignments', 'leaves', 'accepted',
                          'accepted_leaves', 'accepted_digests', 'truncated', 'stopped_at_first', 'coverage_ok', 'coverage_digest')


def _manifest_name(coverage_digest, key: dict) -> str:
    from cultiv._outer import _store
    return f'{coverage_digest}-{_store.sha(json.loads(json.dumps(key, default=str)))[:16]}.json'


def store_padding_manifest(directory, key: dict, man: dict) -> str:
    """Write the evidence part of a schedule-search manifest with its patch-input key to
    ``<directory>/manifests/<coverage_digest>-<key sha[:16]>.json`` (fsync, atomic replace); an existing file with other
    bytes is refused (RuntimeError).  Returns the file name."""
    import os
    from pathlib import Path
    md = Path(directory) / 'manifests'
    md.mkdir(parents=True, exist_ok=True)
    body = json.dumps({'key': json.loads(json.dumps(key, default=str)),
                       'manifest': json.loads(json.dumps({k: man.get(k) for k in MANIFEST_EVIDENCE_KEYS}, default=str))}, sort_keys=True) + '\n'
    mpath = md / _manifest_name(man.get('coverage_digest'), key)
    if mpath.exists():
        if mpath.read_text() != body:
            raise RuntimeError(f'padding manifest {mpath.name}: the same name holds other bytes (refused)')
        return mpath.name
    tmp = mpath.with_name(f'.{mpath.name}.{os.getpid()}.tmp')
    with open(tmp, 'w') as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, mpath)
    return mpath.name


def verify_padding_manifest(d: int, c: int, gp: dict[str, Any], summary: dict | None, directory) -> list[str]:
    """code-review F40 / plan-28: the kept manifest of one try re-verified: the file exists and parses; its key equals
    the current try's patch input (d, c, patch code digest, extension, frame, source); its coverage digest equals the
    summary's and the file name; ``check_manifest`` on the re-derived ``search_space`` with the summary's status finds
    no problem; the summary fields equal the file's.  Returns the problems (empty = verified)."""
    from pathlib import Path
    summary = summary or {}
    name = summary.get('manifest_file')
    if not name:
        return ['no manifest file referenced']
    path = Path(directory) / 'manifests' / name
    try:
        obj = json.loads(path.read_text())
    except OSError:
        return [f'manifest file {name} missing']
    except ValueError:
        return [f'manifest file {name} does not parse']
    man = obj.get('manifest') or {}
    probs = []
    _, key = _realise_ckpt_path(d, c, gp, directory)
    if obj.get('key') != json.loads(json.dumps(key, default=str)):
        probs.append('manifest key differs from the current try (patch input)')
    sm = summary.get('manifest') or {}
    if not (man.get('coverage_digest') == sm.get('coverage_digest') and name == _manifest_name(man.get('coverage_digest'), key)):
        probs.append('coverage digest differs between file, file name and summary')
    for k in ('domain_sizes', 'total', 'prunes', 'pruned_weight', 'leaves', 'accepted', 'truncated', 'coverage_ok'):
        if json.loads(json.dumps(sm.get(k), default=str)) != man.get(k):
            probs.append(f'summary field {k} differs from the manifest file')
    if probs:
        return probs
    sp_ = search_space(d, c, gp)
    status = summary.get('status')
    claimed = 'accepted' if status == 'accepted' else ('unresolved' if man.get('truncated') else 'finite_family_failure')
    probs += [f'check_manifest: {x}' for x in check_manifest(sp_['units'], sp_['variables'], sp_['flows'], man, nq=sp_['n'], claimed_status=claimed)]
    return probs


def search_space(d: int, c: int, gp: dict[str, Any], *, base: dict | None = None) -> dict[str, Any]:
    """The schedule space of ``realisation_search`` (deterministic): the base round without insertions, its units, the
    sigma and rho variables (static edge exclusions counted per kind) and the flows the K3 rule may close.  ``base``
    (a ``round_circuit(search_base=True)`` result) may be given, e.g. with injected rho cells (minimal production-chunk
    configuration of the tests)."""
    from cultiv import _packed_contract as pc
    from cultiv._construction import _packed_realisation as pr
    base = round_circuit(d, c, gp, search_base=True) if base is None else base
    circ0, i2k, k2i = base['circuit'], base['i2k'], base['k2i']
    units = pr._circuit_units(circ0)
    prod = pc.winner_round_edges(d, c)
    ok_edge = lambda a, b: pr.is_unit_edge(a, b) or frozenset((a, b)) in prod
    variables, excluded = [], 0
    ext = base['ext']
    data = set(gp['code'].data)
    centre_of = {t.pauli: t.measure for t in gp['code'].tiles if t.measure is not None}
    # sigma centre-primitive values (review F35): a completed tile measured by a primitive on its own centre ancilla
    # (R, CX per qubit, M at an absolute post-round slot) is allowed only with every edge a unit diagonal of G_hw and the
    # centre off the data.  An extended tile is by definition a changed tile whose centre primitive fails exactly this
    # rule (``round_circuit``: ext = changed tiles without ``prim_ok``), so its centre-primitive values are excluded
    # statically; the count and the reason are recorded (a changed tile passing the rule is realised by that primitive).
    centre_primitive = {'candidates': 0, 'allowed': 0, 'excluded': {}}
    for o in ext['tiles']:
        centre_primitive['candidates'] += 1
        a = centre_of.get(ext['out_of'][o])
        why = ('no centre' if a is None else 'centre on data' if a in data else
               'non-unit edge' if not all(pr.is_unit_edge(a, q) for q, _ in ext['out_of'][o]) else None)
        if why is None:
            centre_primitive['allowed'] += 1
        else:
            centre_primitive['excluded'][why] = centre_primitive['excluded'].get(why, 0) + 1
    for o in ext['tiles']:
        for q, b in ext['added_of'][o]:
            qi = k2i[q]
            cand = []
            for a in ext['pairs'][o]:
                if ok_edge(i2k[a], q):
                    cand.append(a)
                else:
                    excluded += 1
            subsets = [(a,) for a in cand] + [(a1, a2) for i_, a1 in enumerate(cand) for a2 in cand[i_ + 1:]]
            dom = []
            for sub in subsets:
                gates = tuple(('CX', (qi, a) if b == 'Z' else (a, qi)) for a in sub)
                for j, u in enumerate(units):
                    if sub[0] in (_unit_qubits(u) if u[1] != 'MPP' else [x for x, _ in u[2]]):
                        dom.append((gates, j))
            variables.append({'name': f'{ci.pj(o)[:2]}|{list(q)}', 'kind': 'sigma', 'domain': dom})
    # rho (plan-24 E3): one variable per connection cell (a primitive on a production ancilla).  Value = (anchor: after
    # the measurement unit where the greedy round places a primitive, or after the last unit; sub-layer 1..K_max with
    # K_max = number of cells (recorded); reset before the first gate or none).  The greedy position (own anchor, own
    # rank, reset) is the first value, so the greedy round is the first leaf of the rho part.
    rho = base['rho_cells']
    unit_of_m = {u[3]: j for j, u in enumerate(units) if u[3] is not None}
    anchor_of = [unit_of_m.get(cell['anchor_m'] - 1, len(units) - 1) for cell in rho]
    k_max = len(rho)
    anchors = sorted(set(anchor_of) | {len(units) - 1})
    rank = [sum(1 for k in range(r) if anchor_of[k] == anchor_of[r]) + 1 for r in range(len(rho))]
    # rho ancilla choice (review F35): the cell's own production ancilla first, then every other kept production
    # ancilla with a unit-diagonal edge to every qubit of the cell (the others are excluded statically and counted)
    prod_keys = sorted(base.get('production_ancillas') or [], key=str)
    rho_excluded = 0
    for r, cell in enumerate(rho):
        b = cell['basis']
        own = cell['ancilla']
        others = []
        for a in prod_keys:
            if a == own or a not in k2i:
                continue
            if all(pr.is_unit_edge(a, q) for q, _ in cell['tile']):
                others.append(a)
            else:
                rho_excluded += 1
        dom = []
        for akey in [own] + others:
            ai = k2i[akey]
            cxs = tuple(('CX', (ai, k2i[q]) if b == 'X' else (k2i[q], ai)) for q, _ in cell['tile'])
            meas = (({'X': 'MX', 'Z': 'M'}[b], (ai,)),)
            for anc in [anchor_of[r]] + [x for x in anchors if x != anchor_of[r]]:
                for s in [rank[r]] + [x for x in range(1, k_max + 1) if x != rank[r]]:
                    for reset in (True, False):
                        dom.append(((((({'X': 'RX', 'Z': 'R'}[b], (ai,)),) if reset else ()) + cxs + meas), (anc, s)))
        variables.append({'name': f'rho|{list(own)}', 'kind': 'rho', 'ancilla': k2i[own], 'cell': r, 'domain': dom,
                          'ancilla_choices': [list(own)] + [list(a) for a in others]})
    n = circ0.num_qubits
    flows = []
    for f in base['kept_flows']:
        if f['start'] in set(ext['out_of'].values()) or f['end'] in set(ext['out_of'].values()):
            out = _ps_keys(f['end'], k2i, n)
            flows.append({'name': f'prod:{len(flows)}', 'start': _ps_keys(f['start'], k2i, n), 'end': -out if f['sign'] else out,
                          'records': [base['rec_map'][m] for m in f['ms']]})
    added = {q for o in ext['tiles'] for q, _ in ext['added_of'][o]}
    for p_ in base['primitives']:
        if any(q in added for q, _ in p_['tile']):
            t = _ps_keys(p_['tile'], k2i, n)
            flows.append({'name': f'nd:{len(flows)}', 'start': t, 'end': t, 'records': []})
    for cell in rho:
        t = _ps_keys(cell['tile'], k2i, n)
        flows.append({'name': f'rho_nd:{len(flows)}', 'start': t, 'end': t, 'records': []})
    return {'base': base, 'units': units, 'variables': variables, 'flows': flows, 'n': n, 'excluded': excluded,
            'centre_primitive': centre_primitive, 'rho_excluded_ancillas': rho_excluded, 'k_max': k_max}


def realisation(d: int, c: int, gp: dict[str, Any], *, variant: str | None = None, rc: dict | None = None) -> dict[str, Any]:
    """Check 2 (plan-21 D2) on one round circuit: every two-qubit gate on a unit diagonal of G_hw or an actual
    production round edge (``winner_round_edges``; no whitelisted artificial edge), no qubit used twice in one layer,
    no ancilla (primitive centre or production ancilla) on a G_pad data qubit, every kept production flow exact with
    its own sign (records remapped), every primitive tile's signed measure (T -> T xor rec) and prepare (1 -> T xor
    rec) flow exact, the extended logicals preserved (L -> L), and every measured G_pad tile realised."""
    from cultiv import _packed_contract as pc
    from cultiv._construction import _exact_flow as ef
    from cultiv._construction import _packed_realisation as pr
    rc = rc if rc is not None else round_circuit(d, c, gp, variant=variant)
    circ, i2k, k2i = rc['circuit'], rc['i2k'], rc['k2i']
    code = gp['code']
    data = set(code.data)
    prod = pc.winner_round_edges(d, c)
    probs: list[str] = []
    bad_edges, conflicts = [], 0
    used: set[int] = set()
    touched: set[int] = set()
    for inst in circ.flattened():
        if inst.name == 'TICK':
            used = set()
            continue
        if inst.name in ('QUBIT_COORDS', 'DETECTOR', 'OBSERVABLE_INCLUDE', 'SHIFT_COORDS'):
            continue
        qs = [t.value for t in inst.targets_copy() if t.is_qubit_target or t.is_x_target or t.is_z_target or t.is_y_target]
        touched.update(qs)
        for q in qs:
            if q in used:
                conflicts += 1
            used.add(q)
        if stim.gate_data(inst.name).is_two_qubit_gate:
            for a, b in zip(qs[::2], qs[1::2]):
                ka, kb = i2k[a], i2k[b]
                if not pr.is_unit_edge(ka, kb) and frozenset((ka, kb)) not in prod:
                    bad_edges.append([list(ka), list(kb)])
    if rc['extension_failures']:
        probs.append(f'{len(rc["extension_failures"])} completed tile(s) without a closure-extension realisation (finite family)')
    if bad_edges:
        probs.append(f'{len(bad_edges)} two-qubit gate(s) on neither a unit diagonal nor a production round edge')
    if conflicts:
        probs.append(f'{conflicts} qubit use(s) twice in one layer')
    anc_on_data = [p['ancilla'] for p in rc['primitives'] if p['ancilla'] in data]
    if anc_on_data:
        probs.append(f'{len(anc_on_data)} primitive ancilla(s) on G_pad data')
    prod_on_data = sorted(k for k in rc['production_ancillas'] if k in data)
    if prod_on_data:
        probs.append(f'{len(prod_on_data)} production-round ancilla(s) on G_pad data (e.g. {list(prod_on_data[0])})')
    n = circ.num_qubits
    ps = lambda p: _ps_keys(p, k2i, n)
    flow_fail = 0
    for f in rc['kept_flows']:
        out = ps(f['end'])
        ex = ef.exact_flow(circ, ps(f['start']), -out if f['sign'] else out, [rc['rec_map'][m] for m in f['ms']])
        flow_fail += 0 if ex['holds'] else 1
    if flow_fail:
        probs.append(f'{flow_fail} production round flow(s) not reproduced with their sign')
    prim_fail = 0
    one = stim.PauliString(n)
    for p in rc['primitives']:
        t = ps(p['tile'])
        m = ef.exact_flow(circ, t, one, [p['record']])           # measure: T -> 1 xor rec
        pre = ef.exact_flow(circ, one, t, [p['record']])         # prepare: 1 -> T xor rec
        nd = ef.exact_flow(circ, t, t, [])                       # non-destructive: T -> T
        prim_fail += 0 if (m['holds'] and pre['holds'] and nd['holds']) else 1
    if prim_fail:
        probs.append(f'{prim_fail} primitive tile(s) without the signed measure / prepare flow')
    covered = {f['start'] for f in rc['kept_flows']} | {f['end'] for f in rc['kept_flows']} | {p['tile'] for p in rc['primitives']}
    unreal = [t.pauli for t in code.tiles if t.measure is not None and t.pauli not in covered]
    if unreal:
        probs.append(f'{len(unreal)} measured G_pad tile(s) not realised')
    log_fail = [nm for nm, L in (('X', code.logical_x), ('Z', code.logical_z))
                if L is not None and not ef.exact_flow(circ, ps(L), ps(L), [])['holds']]
    if log_fail:
        probs.append(f'logical(s) {log_fail} not preserved by the round')
    return {'ok': not probs, 'problems': probs, 'n_bad_edges': len(bad_edges), 'bad_edge_examples': bad_edges[:3],
            'layer_conflicts': conflicts, 'n_kept_production_flows': len(rc['kept_flows']), 'n_primitives': len(rc['primitives']),
            'n_removed_units': rc['n_removed_units'], 'n_pair_ancillas_removed': len(rc['pair_ancillas']),
            'unrealised_examples': [ci.pj(p) for p in unreal[:2]], 'closure_extensions': rc['extension_rows'],
            'extension_failures': rc['extension_failures'][:4],
            'support_keys': sorted({i2k[q] for q in touched} | data, key=lambda q: (float(q[0]), float(q[1]))),
            'digest': ci._sha(str(rc['circuit']))}


def _ps_keys(p: tuple, k2i: dict, n: int) -> stim.PauliString:
    out = stim.PauliString(n)
    for q, b in p:
        out[k2i[q]] = b
    return out


def identity(s_act: ci.Code, gp: dict[str, Any], r: int) -> dict[str, Any]:
    """Check 3: the ideal conditional identity (CssState Choi, the existing ``identity_certificate``) of S_act ->
    G_pad (measured tiles, extended logicals) over the G_pad body."""
    from cultiv._construction import _surface_finish as sf
    rec = sf.identity_certificate(s_act, pad_stages(gp, r), measured_code(gp['code']))
    return {'identity': bool(rec.get('identity')), 'status': rec.get('status'), 'classification': rec.get('classification'),
            'reason': rec.get('reason')}


def c_pre_window(s_act: ci.Code, gp: dict[str, Any], r: int) -> dict[str, Any]:
    """The distance packaging window of G_pad (same convention as the existing C_pre): noiseless preparation of
    S_act (every tile and g_c, reference pair) at B_prep = the Escape end (``H_conv@B_prep``), the G_pad reset layer,
    r noisy rounds of the measured G_pad tiles; terminal X_R X_L, Z_R Z_L of the extended logicals.  The B_open
    window (internal prefix) is diagnostic only and never used here."""
    from cultiv._construction import _packed_certification as cert
    from cultiv._construction import _pheno_window as pw
    code = gp['code']
    meas = measured_code(code)
    stages = pad_stages(gp, r)
    prog = [pw.prep(s_act, [(cert.REF, s_act.logical_x, s_act.logical_z)], WINDOW_START), pw.body(stages, 'G_pad')]
    term = [('X', pw.ref_pauli(cert.REF, 'X', code.logical_x)), ('Z', pw.ref_pauli(cert.REF, 'Z', code.logical_z))]
    return {'program': prog, 'final_codes': [meas], 'terminal': term, 'window_start': WINDOW_START, 'r': r}


def c_pre(s_act: ci.Code, gp: dict[str, Any], r: int, *, required: int = 15) -> dict[str, Any]:
    """Check 4: the circuit-level (phenomenological, ``_pheno_window``) distances of ``c_pre_window`` per terminal
    observable; passes only with exact / certified values >= required for both observables."""
    from cultiv._construction import _pheno_window as pw
    w = c_pre_window(s_act, gp, r)
    ev = pw.evaluate(w['program'], final_codes=w['final_codes'], terminal=w['terminal'], required=required,
                     both_endpoints=True, search=False)
    obs = {str(k): {kk: v.get(kk) for kk in ('status', 'value', 'L', 'U', 'passes', 'method')} for k, v in (ev.get('observables') or {}).items()}
    summ = ev.get('summary') or {}
    return {'status': ev.get('status'), 'window_start': w['window_start'], 'r': r, 'observables': obs, 'all_pass': bool(ev.get('all_pass')),
            'endpoint': ev.get('endpoint'), 'logical_only': ev.get('logical_only'),
            'noiseless_zero': ev.get('noiseless_zero'), 'n_detectors': summ.get('n_detectors'), 'n_records': summ.get('n_records'),
            'boundaries': [b['label'] for b in summ.get('boundaries') or []], 'reason': ev.get('reason')}


# ── common footprint ──────────────────────────────────────────────────────

def footprint(gp: dict[str, Any], rz: dict[str, Any], graft: str | None) -> dict[str, Any]:
    """Corner-frame footprint of the ACTUAL support (review F31): the bounding box of every qubit the realised round
    uses -- data (graft protrusion and strips included), production / closure-extension / primitive ancillas -- with
    its extents along / across the grafted side ``graft`` and the data / support counts."""
    keys = list(rz['support_keys'])
    us, vs = [q[0] for q in keys], [q[1] for q in keys]
    w, h = max(us) - min(us) + 1, max(vs) - min(vs) + 1
    along_v = graft in ('E', 'W')
    return {'along_graft': h if along_v else w, 'across_graft': w if along_v else h, 'n_data': len(gp['code'].data),
            'n_support': len(keys), 'support_rect': [min(us), max(us), min(vs), max(vs)], 'grafted_side': graft}


def footprint_problems(fp: dict[str, Any] | None, gp: dict[str, Any], rz: dict[str, Any]) -> list[str]:
    """A footprint must cover every data qubit (protrusions included) and every qubit of the realised round."""
    if not fp:
        return ['footprint missing']
    u0, u1, v0, v1 = fp['support_rect']
    inside = lambda q: u0 <= q[0] <= u1 and v0 <= q[1] <= v1
    out = [q for q in list(gp['code'].data) + list(rz['support_keys']) if not inside(q)]
    probs = [f'{len(out)} data / ancilla qubit(s) outside the footprint (e.g. {list(out[0])})'] if out else []
    if fp.get('n_support') != len(rz['support_keys']) or fp.get('n_data') != len(gp['code'].data):
        probs.append('footprint counts differ from the realised round')
    return probs


def candidate_keys() -> list[tuple[int, int]]:
    """(theta on the pure sides, theta_g on the grafted side) in the approved objective order: fewest added rows
    first, then the smaller grafted padding."""
    return sorted(((th, tg) for th in THETAS for tg in (0,) + THETA_G), key=lambda x: (x[0] + x[1], x[1]))


def candidate_patch(d: int, c: int, th: int | dict, tg: int = 0) -> dict[str, Any]:
    """The G_pad of one candidate: theta on the pure sides, then (tg > 0) the accepted grafted-side member
    (``grafted_candidate``, its exclusions and order reproduced)."""
    from cultiv._construction import _surface_finish as sf
    s_act = sf.actual_input_code(d, c)
    pure = [s for s in SIDES if side_table(s_act)[s]['beta'] in ('X', 'Z')]
    gp = g_pad(s_act, dict(th) if isinstance(th, dict) else {s: (th if s in pure else 0) for s in SIDES})
    if gp['status'] != 'constructed' or not tg:
        return gp
    cand = grafted_member(d, c, gp, tg)
    if not cand['accepted']:
        return {'status': f'grafted_{cand["padding_status"]}', 'padding_status': cand['padding_status'], 'orders': cand.get('orders'),
                'order_rules': cand.get('order_rules'),
                'reason': cand.get('reason') or (cand.get('realisation') or {}).get('problems'), 'theta': gp['theta']}
    return _pad_grafted_excl(d, c, gp, tg, cand['order'], [tuple(q) for q in cand['excluded']])


def corner_candidate(d: int, c: int, th: int, tg: int = 0, *, rounds=R_PAD, required: int = 15, with_window: bool = True) -> dict[str, Any]:
    """Checks 0-5 of one candidate of one corner (theta on every pure side or a theta vector; theta_g on the grafted
    side): 0 construction + ``validate`` (signed span, reset layer), 1 k = 1, 2 hardware realisation of the round
    (plan-21 D2, ``realisation``; every r repeats the same round circuit), 3 identity per r, 5 exact static
    distances, 4 C_pre per r (evaluated only after 0-3 and 5 pass; a failed check is a candidate result); the
    footprint of the actual realised support.  The centre-ancilla-only ``occupancy`` is a historical diagnostic."""
    from cultiv._construction import _surface_finish as sf
    s_act = sf.actual_input_code(d, c)
    gp = candidate_patch(d, c, th, tg)
    row: dict[str, Any] = {'status': gp['status'], 'reason': gp.get('reason'), 'accepted': False, 'theta': gp.get('theta'), 'theta_g': tg}
    if gp['status'] != 'constructed':
        return row
    v = validate(d, c, s_act, gp)
    sd = static_distance(gp['code'])
    rz = realise(d, c, gp, checkpoint_dir=realise_checkpoint_dir())
    if rz.get('search') is not None:                    # plan-28 F40: the kept manifest re-verified
        vp = verify_padding_manifest(d, c, gp, rz['search'], realise_checkpoint_dir())
        rz = dict(rz, search=dict(rz['search'], manifest_verified=not vp, manifest_problems=vp[:5]))
    row.update(problems=v['problems'], signed_digest=v['digest'], k=gp['k'], static=sd,
               footprint=footprint(gp, rz, grafted_side(s_act)), grafted_strip=gp.get('grafted_strip'), order=gp.get('order'))
    row['footprint_problems'] = footprint_problems(row['footprint'], gp, rz)
    row['realisation'] = {str(r): {k: v_ for k, v_ in rz.items() if k != 'support_keys'} for r in rounds}
    row['occupancy_centre_ancilla_diagnostic'] = {str(r): occupancy(d, c, s_act, gp, r)['n_blocking'] for r in rounds}
    row['identity'] = {str(r): identity(s_act, gp, r) for r in rounds}
    good = (not v['problems'] and gp['k'] == 1 and all(o['ok'] for o in row['realisation'].values()) and not row['footprint_problems']
            and all(i['identity'] for i in row['identity'].values())
            and all(sd[b]['status'] == 'exact' and (sd[b]['value'] or 0) >= required for b in 'XZ'))
    if good and with_window:
        row['c_pre'] = {str(r): c_pre(s_act, gp, r, required=required) for r in rounds}
        good = all(x['all_pass'] for x in row['c_pre'].values())
    row['accepted'] = good
    return row


def common_footprint(d: int, *, thetas=None, rounds=R_PAD, required: int = 15) -> dict[str, Any]:
    """The smallest uniform theta whose candidates pass checks 0-5 (validate, exact static dX / dZ >= required,
    hardware realisation, identity, C_pre >= required for every r) at all four corners with one common footprint.
    Every corner x theta is evaluated to the end (plan-21 D3: no early stop).  None = no candidate in this finite
    family (never an impossibility)."""
    from cultiv._outer import CELLS
    keys = candidate_keys() if thetas is None else [(th, 0) for th in thetas]
    tried, sel = [], None
    for th, tg in keys:
        rows = {str(c): corner_candidate(d, c, th, tg, rounds=rounds, required=required) for dd, c in CELLS if dd == d}
        fps = {fp_signature(r.get('footprint')) for r in rows.values()}
        acc = len(rows) == 4 and all(r['accepted'] for r in rows.values()) and len(fps) == 1
        tried.append({'theta': th, 'theta_g': tg, 'corners': rows, 'same_footprint': len(fps) == 1, 'accepted': acc})
        if acc and sel is None:
            sel = (th, tg, next(iter(rows.values()))['footprint'])
    # plan-28 F4: selection / construction certification / minimality as separate fields (same selection rule)
    fsel = select_footprint({c: {f'{t["theta"]}/{t["theta_g"]}': t['corners'][c] for t in tried} for c in (tried[0]['corners'] if tried else {})},
                            keys=[f'{th}/{tg}' for th, tg in keys], required=required)
    return {'selected_theta': sel[0] if sel else None, 'selected_theta_g': sel[1] if sel else None,
            'footprint': sel[2] if sel else None, 'tried': tried, 'construction_certified': fsel['construction_certified'],
            'minimality': fsel['minimality'], 'family_failure': fsel['family_failure'],
            'candidate_states': {k: v['states'] for k, v in fsel['per_candidate'].items()}}


def fp_signature(fp: dict[str, Any] | None) -> str:
    """The corner-independent part of a footprint (the corners are mirror images: extents and counts)."""
    if not fp:
        return 'none'
    return str({k: fp.get(k) for k in ('along_graft', 'across_graft', 'n_data', 'n_support')})


# ── stored records (kind four_patch) and their judge ──────────────────────

THETAS = (0, 1, 2)            # approved objective order: fewest added rows first (theta 0 = S_act itself)
PATCH_NEGATIVES = ('flip_b_g_c', 'omit_g_c', 'internal_change', 'double_init', 'strip_basis', 'padding_boundary', 'drop_record', 'swap_records')


def required_negatives(d: int, c: int) -> tuple[str, ...]:
    """g_c negatives apply where S_act has a signed extra generator (d5); every other negative everywhere."""
    from cultiv._construction import _surface_finish as sf
    has_gc = any(t.measure is None for t in sf.actual_input_code(d, c).tiles)
    return tuple(x for x in PATCH_NEGATIVES if has_gc or not x.endswith('g_c'))


def negative_controls(d: int, c: int, th: int = 1) -> dict[str, Any]:
    from cultiv._construction import _surface_finish as sf
    s_act = sf.actual_input_code(d, c)
    pure = [s for s in SIDES if side_table(s_act)[s]['beta'] in ('X', 'Z')]
    gp = g_pad(s_act, {s: (th if s in pure else 0) for s in SIDES})
    claims = signed_inputs(d, c)
    out: dict[str, Any] = {'theta': th, 'positive_accepted': not validate(d, c, s_act, gp, claims)['problems'], 'details': {}}
    for kind in required_negatives(d, c):
        ev = negative_evidence(d, c, s_act, gp, claims, kind)
        out['details'][kind] = ev
        out[kind] = ev['passes']
    return out


def _tamper_changed(gp: dict, claims: dict, g2: dict, c2: dict) -> bool:
    a = (gp['code'].data, gp['code'].tiles, gp['resets'], gp['extension'], sorted(claims.items(), key=lambda kv: str(kv[0])))
    b = (g2['code'].data, g2['code'].tiles, g2['resets'], g2['extension'], sorted(c2.items(), key=lambda kv: str(kv[0])))
    return str(a) != str(b)


def negative_evidence(d: int, c: int, s_act: ci.Code, gp: dict[str, Any], claims: dict, kind: str) -> dict[str, Any]:
    """plan-28 N1 / F42: one required negative with its evidence: (i) the tamper changes something (not a no-op),
    (ii) ``validate`` rejects it, (iii) a rejection reason is the kind's existing reason (``NEGATIVE_REASONS``).  The record
    kinds additionally carry the oracle selection (no flow of either sign, has_flow agreeing); flip_b_g_c carries the
    exact decision of the original sign (holds) and the flipped sign (fails).  'passes' only with all of it."""
    det = negative_detail(d, c, gp, claims, kind)
    g2, c2 = tamper(gp, claims, kind, d=d, c=c, detail=det)
    changed = _tamper_changed(gp, claims, g2, c2)
    pv = validate(d, c, s_act, g2, c2)['problems']
    reason_ok = any(NEGATIVE_REASONS[kind] in p for p in pv)
    extra = True
    if kind in ('drop_record', 'swap_records'):
        extra = not det.get('unconstructible') and _no_flow(det.get('oracle') or {})
    elif kind == 'flip_b_g_c':
        extra = bool(det.get('original_sign_holds') and det.get('flipped_sign_fails') and (det.get('oracle') or {}).get('agree'))
    return {'detail': det, 'not_noop': changed, 'rejected': bool(pv), 'reason_matches': reason_ok, 'kind_evidence': extra,
            'problems': pv[:3], 'passes': bool(changed and pv and reason_ok and extra)}


def accepted_from_checks(row: dict[str, Any], required: int = 15) -> bool:
    """The acceptance of a stored candidate row, derived from its check fields (never from the stored flag)."""
    if row.get('status') != 'constructed':
        return False
    sd = row.get('static') or {}
    return (not row.get('problems') and row.get('k') == 1 and not row.get('footprint_problems', ['missing'])
            and bool(row.get('realisation')) and all(o.get('ok') for o in row['realisation'].values())
            and all(i.get('identity') for i in (row.get('identity') or {'-': {}}).values())
            and all((sd.get(b) or {}).get('status') == 'exact' and ((sd.get(b) or {}).get('value') or 0) >= required for b in 'XZ')
            and bool(row.get('c_pre')) and all(w.get('all_pass') and w.get('window_start') == WINDOW_START for w in row['c_pre'].values())
            and sorted(int(r) for r in row['c_pre']) == sorted(R_PAD))


def patch_node(st, d: int, c: int) -> dict[str, Any]:
    key = {'d': d, 'c': c}
    old = st.get('four_patch', key)
    if old is not None:
        return {'resumed': True}
    t = corner_table(d, c)
    from cultiv._construction import _surface_finish as sf
    payload = {'d': d, 'c': c, 'rounds': list(R_PAD), 'window_start': WINDOW_START, 'candidate_keys': [f'{a}/{b}' for a, b in candidate_keys()],
               'beta': {s: t[s]['beta'] for s in SIDES}, 'n_tracking_only': len(t['tracking_only']),
               'classification': {s: {k: v for k, v in r.items() if k in ('beta', 'slot_bases', 'logical_along', 'grafted', 'max_protrusion')}
                                  for s, r in boundary_classification(sf.actual_input_code(d, c)).items()},
               'candidates': {f'{th}/{tg}': corner_candidate(d, c, th, tg) for th, tg in candidate_keys()},
               'negatives': negative_controls(d, c)}
    st.put('four_patch', key, payload)
    return {'accepted': [th for th, r in payload['candidates'].items() if r['accepted']]}


def patch_entry(d: int, c: int) -> dict[str, Any]:
    from cultiv._outer import _store
    return patch_node(_store.current(writes={'four_patch'}), d, c)


def footprint_node(st, d: int) -> dict[str, Any]:
    """The common footprint of dcolor d from the four current corner records (their digests are this record's
    inputs): the smallest theta accepted (derived from the check fields) at every corner with one footprint."""
    from cultiv._outer import CELLS
    key = {'d': d, 'footprint': 'common'}
    if st.get('four_patch', key) is not None:
        return {'resumed': True}
    corners = {c: st.get('four_patch', {'d': d, 'c': c}) for dd, c in CELLS if dd == d}
    missing = [c for c, p in corners.items() if p is None]
    if missing:
        raise RuntimeError(f'd{d}: four_patch corner records {missing} not current; run test_four_patch first')
    fsel = select_footprint({str(c): p['candidates'] for c, p in corners.items()})
    sel = fsel['selection']['selected']
    payload = {'d': d, 'selected': sel, 'footprint': fsel['selection']['footprint'], 'per_candidate': fsel['per_candidate'],
               'selection': fsel['selection'], 'construction_certified': fsel['construction_certified'], 'minimality': fsel['minimality'],
               'family_failure': fsel['family_failure'],
               'rule': 'first (theta, theta_g) in the objective order accepted at all four corners with one actual-support footprint; '
                       'construction certification from its own checks only; minimality established only when every earlier '
                       'candidate is decisively not accepted; none = a finite-family result only when every candidate is decided'}
    st.put('four_patch', key, payload)
    return {'selected': sel, 'minimality': fsel['minimality']['status']}


DECISIVE_REJECTIONS = ('construction_rejected', 'padding_family_failure', 'checked_failure')


def candidate_state(row: dict[str, Any], required: int = 15) -> str:
    """plan-28 F2/F4: the state of one stored corner candidate (pure, from its fields): 'accepted' (``accepted_from_checks``),
    'construction_rejected' (G_pad or grafted construction rule), 'padding_family_failure', 'checked_failure' (constructed,
    a deterministic check fails: signed validation, k, footprint, an exact distance below ``required``, a complete legal
    schedule search, an exact C_pre value below ``required``), 'padding_unresolved' / 'unresolved' (truncated, inexact),
    'padding_unverified' / 'unverified' (retry limit, missing evidence, anything not decided)."""
    if not row:
        return 'unverified'
    if accepted_from_checks(row, required):
        return 'accepted'
    st = str(row.get('status'))
    if st == 'construction_invalid' or st == 'grafted_construction_rejected':
        return 'construction_rejected'
    if st.startswith('grafted_'):
        return {'grafted_padding_family_failure': 'padding_family_failure', 'grafted_padding_unresolved': 'padding_unresolved',
                'grafted_padding_unverified': 'padding_unverified'}.get(st, 'unverified')
    if st != 'constructed':
        return 'unverified'
    if row.get('problems') or row.get('k') != 1 or row.get('footprint_problems'):
        return 'checked_failure'
    real = list((row.get('realisation') or {}).values())
    if not real:
        return 'unverified'
    if not all(o.get('ok') for o in real):
        sts = {o.get('search_status') for o in real if not o.get('ok')}
        srch = [(o.get('search') or {}) for o in real if not o.get('ok')]
        if sts == {'finite_family_failure'} and all((s.get('manifest') or {}).get('coverage_ok') is True
                                                    and (s.get('manifest') or {}).get('legality_problems') == [] and s.get('manifest_file')
                                                    and s.get('manifest_verified') is True for s in srch):
            return 'checked_failure'
        return 'unresolved' if 'unresolved' in sts else 'unverified'
    if not all(i.get('identity') for i in (row.get('identity') or {'-': {}}).values()):
        return 'unverified'
    sd = row.get('static') or {}
    if any((sd.get(b) or {}).get('status') != 'exact' for b in 'XZ'):
        return 'unresolved'
    if any(((sd.get(b) or {}).get('value') or 0) < required for b in 'XZ'):
        return 'checked_failure'
    for w in (row.get('c_pre') or {}).values():
        if any(o.get('status') == 'exact' and o.get('value') is not None and o['value'] < required for o in (w.get('observables') or {}).values()):
            return 'checked_failure'
    return 'unverified'


def select_footprint(corners: dict[str, dict], *, keys=None, required: int = 15) -> dict[str, Any]:
    """plan-28 R2 / F4 (pure): ``corners`` = corner -> {candidate key -> stored candidate row}.  Three separate fields:
    'selection' -- the first candidate of the objective order accepted (``accepted_from_checks``) at all four corners with
    one footprint (the unchanged rule), with every earlier candidate's corner states; 'construction_certified' -- the
    selected candidate meets the existing conditions by its own evidence (independent of earlier candidates; no new
    condition); 'minimality' -- 'established' when every earlier candidate is decisively not accepted at some corner
    (construction rejected, padding family failure or a fully evaluated failing check) or has more than one footprint
    with every corner decided, else 'undetermined' (no minimum-footprint or area-minimality claim then).  Without a
    selection a family failure is claimed only when every candidate is decided."""
    keys = [f'{a}/{b}' for a, b in candidate_keys()] if keys is None else list(keys)
    per, sel = {}, None
    for ck in keys:
        rows = {c: (cs.get(ck) or {}) for c, cs in corners.items()}
        states = {c: candidate_state(r, required) for c, r in rows.items()}
        fps = {fp_signature(r.get('footprint')) for r in rows.values()}
        acc = {c: s == 'accepted' for c, s in states.items()}
        all_acc = len(rows) == 4 and all(acc.values())
        if all_acc and len(fps) == 1:
            decided = 'accepted'
        elif any(s in DECISIVE_REJECTIONS for s in states.values()):
            decided = 'rejected'
        elif all_acc and len(fps) > 1:
            decided = 'rejected'                         # every corner decided; two footprints (the unchanged rule)
        elif any(s.endswith('unresolved') for s in states.values()):
            decided = 'unresolved'
        else:
            decided = 'unverified'
        per[ck] = {'accepted': acc, 'states': states, 'n_footprints': len(fps), 'footprint': next(iter(rows.values()), {}).get('footprint'),
                   'decided': decided}
        if sel is None and decided == 'accepted':
            sel = ck
    earlier = keys[:keys.index(sel)] if sel is not None else keys
    open_ = [k for k in earlier if per[k]['decided'] in ('unresolved', 'unverified')]
    certified = bool(sel is not None and all(accepted_from_checks(corners[c].get(sel) or {}, required) for c in corners)
                     and len(corners) == 4 and per[sel]['n_footprints'] == 1)
    minimality = {'status': 'established' if (sel is not None and not open_) else ('undetermined' if sel is not None else 'not_applicable'),
                  'open_earlier_candidates': open_,
                  'claim_allowed': bool(sel is not None and not open_)}
    fam = {'claimed': sel is None and not open_, 'open_candidates': open_ if sel is None else [],
           'status': ('family_failure' if (sel is None and not open_) else
                      ('unresolved' if sel is None and any(per[k]['decided'] == 'unresolved' for k in open_) else
                       ('unverified' if sel is None else 'not_applicable')))}
    return {'selection': {'selected': sel, 'footprint': per[sel]['footprint'] if sel else None,
                          'earlier': {k: per[k]['states'] for k in earlier}},
            'construction_certified': certified, 'minimality': minimality, 'family_failure': fam, 'per_candidate': per}


def footprint_entry(d: int) -> dict[str, Any]:
    from cultiv._outer import _store
    return footprint_node(_store.current(writes={'four_patch'}), d)


def patch_problems(payload: dict[str, Any]) -> list[str]:
    """Judge of a corner record: the construction and the signed map are recomputed (digest, footprint, k), the
    acceptance of every candidate is re-derived from its check fields, every required negative is rejected, and
    at least one candidate is accepted."""
    from cultiv._construction import _surface_finish as sf
    d, c = payload['d'], payload['c']
    probs = []
    if payload.get('window_start') != WINDOW_START or sorted(payload.get('rounds') or []) != sorted(R_PAD):
        probs.append('window start / rounds differ from the approved C_pre (B_prep, r in {2, 15})')
    s_act = sf.actual_input_code(d, c)
    bc = boundary_classification(s_act)
    stored_cls = payload.get('classification') or {}
    if any((stored_cls.get(s) or {}).get('beta') != bc[s]['beta'] for s in SIDES):
        probs.append('stored D1 classification differs from the recomputation')
    for th, tg in candidate_keys():
        ck = f'{th}/{tg}'
        row = (payload.get('candidates') or {}).get(ck)
        if row is None:
            probs.append(f'candidate {ck} missing')
            continue
        gp = candidate_patch(d, c, th, tg)
        if gp['status'] != row.get('status'):
            probs.append(f'candidate {ck}: construction status {gp["status"]} vs stored {row.get("status")}')
            continue
        if gp['status'] == 'constructed':
            v = validate(d, c, s_act, gp)
            if v['digest'] != row.get('signed_digest') or v['problems'] != row.get('problems') or gp['k'] != row.get('k'):
                probs.append(f'candidate {ck}: signed map / validation / k differs from the recomputation')
            if accepted_from_checks(row):
                # the footprint of an accepted candidate is recomputed from its realised round (actual support)
                rz = realise(d, c, gp, checkpoint_dir=realise_checkpoint_dir())
                if footprint(gp, rz, grafted_side(s_act)) != row.get('footprint') or footprint_problems(row.get('footprint'), gp, rz):
                    probs.append(f'candidate {ck}: footprint differs from the realised support')
        if accepted_from_checks(row) != bool(row.get('accepted')):
            probs.append(f'candidate {ck}: stored acceptance differs from the check fields')
    neg = payload.get('negatives') or {}
    if not neg.get('positive_accepted'):
        probs.append('negative-control positive (untampered G_pad) not accepted')
    probs += [f'negative {x} {"missing" if x not in neg else "not rejected"}' for x in required_negatives(d, c) if neg.get(x) is not True]
    # plan-28 N1: the stored negative details (oracle-selected targets and evidence) re-generated and compared
    redo = negative_controls(d, c)
    if json.loads(json.dumps(redo.get('details'), default=str)) != json.loads(json.dumps(neg.get('details'), default=str)):
        probs.append('stored negative details differ from the re-generated ones')
    if not any(accepted_from_checks(r) for r in (payload.get('candidates') or {}).values()):
        probs.append('no candidate passes checks 0-5 (finite family; never an impossibility)')
    return probs


# ── static distances ──────────────────────────────────────────────────────

MILP_TIME_LIMIT = 900.0


def milp_distance(code: ci.Code, lt: str, *, time_limit: float = MILP_TIME_LIMIT) -> dict[str, Any]:
    """Exact minimum weight of a type-``lt`` logical by integer programming (HiGHS via ``scipy.optimize.milp``):
    binary x_q, integer slack y_r, sum_{q in check r} x_q = 2 y_r for every opposite-type check and
    sum_{q in L_opp} x_q = 2 y + 1; minimise sum x.  'exact' only when the solver proves optimality with relative
    gap 0 (dual bound rounded up = value) and the witness re-verifies; otherwise the best witness is an upper bound."""
    import math

    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix
    cm = ci.css_masks(code)
    if cm is None:
        return {'status': 'not_applicable', 'reason': 'non_css', 'value': None}
    idx, hx, hz = cm
    checks = hz if lt == 'X' else hx
    other = ci._pure_mask(code.logical_z if lt == 'X' else code.logical_x, idx, 'Z' if lt == 'X' else 'X')
    if other is None:
        return {'status': 'not_applicable', 'reason': 'no pure opposite logical', 'value': None}
    n = len(code.data)
    rows = [m for m in checks if m] + [other]
    m = len(rows)
    a = lil_matrix((m, n + m))
    ub = np.ones(n + m)
    for r, mask in enumerate(rows):
        bits = ci._bits(mask)
        for i in bits:
            a[r, i] = 1
        a[r, n + r] = -2
        ub[n + r] = len(bits) // 2
    rhs = np.zeros(m)
    rhs[-1] = 1
    res = milp(np.concatenate([np.ones(n), np.zeros(m)]), constraints=LinearConstraint(a.tocsr(), rhs, rhs),
               integrality=np.ones(n + m), bounds=Bounds(np.zeros(n + m), ub),
               options={'time_limit': time_limit, 'mip_rel_gap': 0.0, 'disp': False})
    if res.x is None:
        return {'status': 'unresolved', 'value': None, 'reason': str(res.message)[:200], 'method': 'milp_highs'}
    sup = [code.data[i] for i in range(n) if res.x[i] > 0.5]
    ver = ci.verify_logical_witness(code, lt, sup)
    if not ver['ok']:
        raise ci.ToolError(f'MILP witness failed re-verification: {ver}')
    dual = getattr(res, 'mip_dual_bound', None)
    lb = None if dual is None else math.ceil(dual - 1e-6)
    exact = res.status == 0 and (lb is None or lb >= len(sup))
    return {'status': 'exact' if exact else 'upper_bound_only', 'value': len(sup) if exact else None, 'upper_bound': len(sup),
            'lower_bound': len(sup) if exact else lb, 'method': 'milp_highs_proven_optimal' if exact else 'milp_highs_time_limit',
            'solver_status': int(res.status), 'mip_dual_bound': dual, 'mip_gap': getattr(res, 'mip_gap', None),
            'witness': [ci.qj(q) for q in sorted(sup)], 'witness_verified': True}


MAX_HYPER = 24
MAX_DEFECTS = 22


def split_distance(code: ci.Code, lt: str, *, max_hyper: int = MAX_HYPER, max_defects: int = MAX_DEFECTS) -> dict[str, Any]:
    """Exact minimum weight of a type-``lt`` logical when only a few qubits H lie in > 2 opposite-type checks.

    x = x_H + x_G.  For a fixed S = x_H the rest is a T-join with parity in the check graph G (qubits outside H are
    edges, the boundary node absorbs any degree, edge parity = membership in the opposite logical): T = checks of odd
    S-syndrome, required parity 1 + |S n L_opp|.  Every T-join decomposes into edge-disjoint walks pairing T (or a
    defect with the boundary) plus closed walks; even closed walks can be dropped, one odd closed walk (weight >= the
    shortest odd cycle d_G of G) is enough, and every walk is at least the parity-BFS distance -- a lower bound; the
    XOR of the chosen shortest walks is feasible with weight <= the same sum -- an upper bound.  So
    d = min_S |S| + min over pairings / parities (+ optional odd cycle), exact.  S is enumerated by size with the
    bound |S| + ceil(|T| / 2) >= best; a defect set above ``max_defects`` that is not pruned leaves the result
    unresolved.  The witness is rebuilt from the BFS parents and re-verified (its weight must equal the value)."""
    from itertools import combinations
    cm = ci.css_masks(code)
    if cm is None:
        return {'status': 'not_applicable', 'reason': 'non_css', 'value': None}
    idx, hx, hz = cm
    checks = [m for m in (hz if lt == 'X' else hx) if m]
    other = ci._pure_mask(code.logical_z if lt == 'X' else code.logical_x, idx, 'Z' if lt == 'X' else 'X')
    if other is None:
        return {'status': 'not_applicable', 'reason': 'no pure opposite logical', 'value': None}
    n, R = len(code.data), len(checks)
    B = R
    qchecks: list[list[int]] = [[] for _ in range(n)]
    for r, m in enumerate(checks):
        for q in ci._bits(m):
            qchecks[q].append(r)
    H = [q for q in range(n) if len(qchecks[q]) > 2]
    if len(H) > max_hyper:
        return {'status': 'unresolved', 'value': None, 'reason': f'{len(H)} non-graphlike qubits > {max_hyper}', 'method': 'hyper_split'}
    adj: list[list[tuple[int, int, int]]] = [[] for _ in range(R + 1)]
    for q in range(n):
        if q in H:
            continue
        a, b = (qchecks[q] + [B, B])[:2]
        par = (other >> q) & 1
        adj[a].append((b, q, par))
        if a != b:
            adj[b].append((a, q, par))
    bfs_cache: dict[int, tuple[dict, dict]] = {}

    def bfs(s: int):
        if s not in bfs_cache:
            dist, parent = {(s, 0): 0}, {}
            frontier = [(s, 0)]
            while frontier:
                nxt = []
                for node in frontier:
                    for w, q, par in adj[node[0]]:
                        stt = (w, node[1] ^ par)
                        if stt not in dist:
                            dist[stt] = dist[node] + 1
                            parent[stt] = (node, q)
                            nxt.append(stt)
                frontier = nxt
            bfs_cache[s] = (dist, parent)
        return bfs_cache[s]

    def walk(s: int, t: int, p: int) -> list[int]:
        _, parent = bfs(s)
        out, stt = [], (t, p)
        while stt != (s, 0):
            stt, q = parent[stt]
            out.append(q)
        return out

    INF = float('inf')
    # S = {}: the shortest odd closed walk of G (restricted graphlike distance)
    d_g, cyc_node = INF, None
    for s in range(R + 1):
        if adj[s]:
            dd = bfs(s)[0].get((s, 1), INF)
            if dd < d_g:
                d_g, cyc_node = dd, s
    best, arg = d_g, ('cycle',)
    col = [sum(1 << r for r in qchecks[q]) for q in range(n)]
    unresolved = 0
    for size in range(1, len(H) + 1):
        if size >= best:
            break
        for S in combinations(H, size):
            tm, pi = 0, 0
            for q in S:
                tm ^= col[q]
                pi ^= (other >> q) & 1
            T = ci._bits(tm)
            if size + (len(T) + 1) // 2 >= best:
                continue
            if len(T) > max_defects:
                unresolved += 1
                continue
            memo: dict[int, dict[int, tuple]] = {}

            def f(mask: int) -> dict[int, tuple]:
                """par -> (cost, choices) pairing every defect in mask (to another defect or the boundary)."""
                if mask == 0:
                    return {0: (0, ())}
                if mask in memo:
                    return memo[mask]
                i = (mask & -mask).bit_length() - 1
                rest = mask ^ (1 << i)
                di = bfs(T[i])[0]
                res: dict[int, tuple] = {}
                opts = [(B, None, rest)] + [(T[j], j, rest ^ (1 << j)) for j in ci._bits(rest)]
                for tgt, j, rm in opts:
                    sub = f(rm)
                    for p in (0, 1):
                        dp = di.get((tgt, p))
                        if dp is None:
                            continue
                        for sp, (sc, sch) in sub.items():
                            tot = dp + sc
                            key = p ^ sp
                            if key not in res or tot < res[key][0]:
                                res[key] = (tot, ((T[i], tgt, p),) + sch)
                memo[mask] = res
                return res
            pairs = f((1 << len(T)) - 1)
            need = 1 ^ pi
            for par, (cost, ch) in pairs.items():
                tot = size + cost + (0 if par == need else d_g)
                if tot < best:
                    best, arg = tot, ('split', S, ch, par != need)
    if best == INF:
        return {'status': 'not_applicable', 'reason': 'no logical of this type', 'value': None, 'method': 'hyper_split'}
    x = 0
    if arg[0] == 'cycle':
        for q in walk(cyc_node, cyc_node, 1):
            x ^= 1 << q
    else:
        _, S, ch, with_cycle = arg
        for q in S:
            x ^= 1 << q
        for s, t, p in ch:
            for q in walk(s, t, p):
                x ^= 1 << q
        if with_cycle:
            for q in walk(cyc_node, cyc_node, 1):
                x ^= 1 << q
    sup = [code.data[i] for i in ci._bits(x)]
    ver = ci.verify_logical_witness(code, lt, sup)
    if not ver['ok'] or ver['weight'] != best:
        raise ci.ToolError(f'hyper-split witness failed re-verification: weight {ver["weight"]} vs {best}, {ver}')
    if unresolved:
        return {'status': 'upper_bound_only', 'value': None, 'upper_bound': best, 'method': 'hyper_split',
                'reason': f'{unresolved} defect set(s) above {max_defects} not pruned', 'n_hyper': len(H)}
    return {'status': 'exact', 'value': best, 'lower_bound': best, 'upper_bound': best, 'method': 'hyper_split_exact_tjoin',
            'n_hyper': len(H), 'restricted_graphlike': None if d_g == INF else d_g, 'witness_verified': True}


# ── plan-21 D4: padding of the grafted side (native finite family) ────────

THETA_G = (1, 2, 3)


def grafted_side(code: ci.Code) -> str | None:
    bc = boundary_classification(code)
    g = [s for s in SIDES if bc[s]['grafted']]
    return g[0] if len(g) == 1 else None


GRAFT_ORDERS = ('asc', 'desc')
MAX_GRAFT_RETRIES = 4


def grafted_candidate(d: int, c: int, base: dict[str, Any], theta_g: int, order: str = 'asc', *, required: int = 15) -> dict[str, Any]:
    """One grafted-side family member, evaluated to the end: construction (``pad_grafted``), signed ``validate``,
    hardware ``realisation`` and exact static distances.  When a completed tile has no closure-extension
    realisation, its strip qubit becomes a hole and the member is rebuilt (at most MAX_GRAFT_RETRIES times; every
    exclusion recorded).  plan-28 F2 outcome ('padding_status', ``padding_status``): 'accepted'; 'construction_rejected'
    (a deterministic construction / check rule, recorded); 'padding_family_failure' (every try's schedule search legal,
    full coverage, ended by the rule); 'padding_unresolved' (a truncated / illegal search or an inexact distance);
    'padding_unverified' (MAX_GRAFT_RETRIES reached -- a declared family limit, unchanged -- or missing evidence).
    Never an impossibility."""
    from cultiv._construction import _surface_finish as sf
    s_act = sf.actual_input_code(d, c)
    excl: list = []
    tries = []
    retries_exhausted = True
    for _ in range(MAX_GRAFT_RETRIES + 1):
        gp = pad_grafted(d, c, base, theta_g, order=order) if not excl else _pad_grafted_excl(d, c, base, theta_g, order, excl)
        row: dict[str, Any] = {k: gp.get(k) for k in ('status', 'reason', 'grafted_side', 'grafted_strip', 'n_completed', 'n_new_tiles', 'k',
                                                      'pruned', 'uncovered', 'order')}
        row['excluded'] = list(excl)
        if gp['status'] != 'constructed':
            tries.append(row)
            retries_exhausted = False
            break
        v = validate(d, c, s_act, gp)
        rz = realise(d, c, gp, checkpoint_dir=realise_checkpoint_dir())
        # plan-28 F40: the try's patch input and the re-verification of its kept search manifest (a decision needs it)
        row['patch_input'] = _realise_ckpt_path(d, c, gp, realise_checkpoint_dir())[1]
        if rz.get('search') is not None:
            vp = verify_padding_manifest(d, c, gp, rz['search'], realise_checkpoint_dir())
            rz = dict(rz, search=dict(rz['search'], manifest_verified=not vp, manifest_problems=vp[:5]))
        row.update(signed_problems=v['problems'], signed_digest=v['digest'],
                   realisation={k: rz.get(k) for k in ('ok', 'problems', 'n_primitives', 'closure_extensions', 'extension_failures',
                                                       'n_bad_edges', 'bad_edge_examples', 'digest', 'path', 'search_status', 'search',
                                                       'greedy_extension_failures')})
        tries.append(row)
        # the adaptive holes (E4) follow the greedy diagnostics only to choose the next family member; the member itself
        # is decided by the complete search
        fails = [tuple(f['qubit']) for f in rz['greedy_extension_failures']]
        if rz['ok'] or not fails or set(fails) <= set(excl):
            row['static'] = static_distance(gp['code'])
            retries_exhausted = False
            break
        excl += [q for q in fails if q not in excl]
    last = tries[-1]
    sd = last.get('static') or {}
    ok = (last['status'] == 'constructed' and not last.get('signed_problems') and (last.get('realisation') or {}).get('ok')
          and all((sd.get(b) or {}).get('status') == 'exact' and ((sd.get(b) or {}).get('value') or 0) >= required for b in 'XZ'))
    pst, rule = padding_status(tries, ok, retries_exhausted, required)
    return dict(last, accepted=bool(ok), outcome='accepted' if ok else pst, padding_status=pst, padding_rule=rule, n_tries=len(tries),
                tries=[{k: t.get(k) for k in ('status', 'reason', 'excluded')} | {'realisation_problems': (t.get('realisation') or {}).get('problems'),
                       'search_status': (t.get('realisation') or {}).get('search_status'),
                       # code-review F40: each try's search evidence (manifest summary and the full-manifest reference)
                       'search': (t.get('realisation') or {}).get('search')} for t in tries])


PADDING_STATES = ('accepted', 'construction_rejected', 'padding_family_failure', 'padding_unresolved', 'padding_unverified')


def padding_status(tries: list, ok: bool, retries_exhausted: bool, required: int = 15) -> tuple[str, str]:
    """plan-28 F2: the status of one grafted-padding family member from its tries (pure function).  A try's schedule
    search counts as decided only with a legal manifest, full coverage and status finite_family_failure; any truncated /
    illegal search is unresolved; the retry limit or a missing search summary is unverified."""
    if ok:
        return 'accepted', 'all checks pass'
    last = tries[-1] if tries else {}
    for t in tries:
        rz = t.get('realisation') or {}
        if rz.get('search_status') == 'unresolved':
            return 'padding_unresolved', 'a schedule search was truncated or its manifest illegal'
    if retries_exhausted:
        return 'padding_unverified', f'MAX_GRAFT_RETRIES ({MAX_GRAFT_RETRIES}) reached (declared family limit)'

    def decided(rz: dict) -> bool:
        """A failed realisation counts as decided only with a complete legal search manifest whose full evidence is kept."""
        srch = rz.get('search') or {}
        man = srch.get('manifest') or {}
        return (rz.get('search_status') == 'finite_family_failure' and man.get('coverage_ok') is True and man.get('legality_problems') == []
                and bool(srch.get('manifest_file')) and srch.get('manifest_verified') is True)
    # code-review F40: EVERY try whose round was not realised (each earlier try led to the next member through its
    # adaptive holes) needs its own complete legal search; one missing / illegal / incomplete manifest blocks a decision
    for i, t in enumerate(tries[:-1]):
        rz = t.get('realisation') or {}
        if t.get('status') == 'constructed' and not rz.get('ok') and not decided(rz):
            return 'padding_unverified', f'try {i}: realisation failure without a complete legal search manifest'
    if last.get('status') != 'constructed':
        return 'construction_rejected', f'pad_grafted: {last.get("status")}: {last.get("reason")}'
    if last.get('signed_problems'):
        return 'construction_rejected', 'signed validation (validate) fails'
    rz = last.get('realisation') or {}
    if not rz.get('ok'):
        if decided(rz):
            return 'padding_family_failure', 'complete schedule search on every try: legal, full coverage, none accepted'
        return 'padding_unverified', 'realisation failure without a complete legal search manifest'
    sd = last.get('static') or {}
    if any((sd.get(b) or {}).get('status') != 'exact' for b in 'XZ'):
        return 'padding_unresolved', 'static distance not exact'
    return 'construction_rejected', f'exact static distance below {required}'


def grafted_member(d: int, c: int, base: dict[str, Any], theta_g: int, *, required: int = 15) -> dict[str, Any]:
    """The grafted-padding member of theta_g over every declared order (``GRAFT_ORDERS``, plan-28 F2: no declared
    value left unevaluated): the first accepted order; otherwise the combined status (unresolved > unverified >
    family failure > construction rejected) with every order's result recorded."""
    rows = {}
    for order in GRAFT_ORDERS:
        r = grafted_candidate(d, c, base, theta_g, order, required=required)
        rows[order] = r
        if r['accepted']:
            return dict(r, orders={o: x.get('padding_status') for o, x in rows.items()})
    sts = [r['padding_status'] for r in rows.values()]
    for s in ('padding_unresolved', 'padding_unverified', 'padding_family_failure', 'construction_rejected'):
        if s in sts:
            pst = s
            break
    first = rows[GRAFT_ORDERS[0]]
    return dict(first, accepted=False, outcome=pst, padding_status=pst, orders={o: x.get('padding_status') for o, x in rows.items()},
                order_rules={o: x.get('padding_rule') for o, x in rows.items()})


def _pad_grafted_excl(d: int, c: int, base: dict[str, Any], theta_g: int, order: str, excl: list) -> dict[str, Any]:
    removed = list(excl)
    for _ in range(12):
        r = pad_grafted_once(d, c, base, theta_g, exclude=frozenset(removed), order=order)
        if r['status'] == 'constructed' or not r.get('uncovered'):
            return dict(r, pruned=sorted(set(removed) - set(excl)))
        removed += r['uncovered']
    return r


def pad_grafted(d: int, c: int, gp: dict[str, Any], theta_g: int, *, name: str = 'G_pad', max_prune: int = 12,
                order: str = 'asc') -> dict[str, Any]:
    """``pad_grafted_once`` with the strip shape adapted to its holes: a strip qubit left in no X tile or no Z tile
    (around the production-ancilla holes and the graft centres) carries an unconstrained degree of freedom and is
    removed; repeated until stable (every removal recorded).  ``order``: the order in which the boundary tiles take
    their completions (a family parameter: two tiles may compete for one strip qubit in different bases)."""
    removed: list = []
    for _ in range(max_prune):
        r = pad_grafted_once(d, c, gp, theta_g, name=name, exclude=frozenset(removed), order=order)
        if r['status'] == 'constructed' or not r.get('uncovered'):
            return dict(r, pruned=sorted(removed))
        removed += r['uncovered']
    return dict(r, pruned=sorted(removed), reason=(r.get('reason') or '') + '; pruning limit')


def merge_grafted(d: int, c: int, p: ci.Code, n: ci.Code, gap: int, band: dict[int, str], *, exclude: frozenset = frozenset(),
                  order: str = 'asc', name: str = 'M', h: bool = False, side: str | None = None) -> dict[str, Any]:
    """plan-21 R3 seam on the grafted side (native finite family; the early exclusion of ``seam_case`` replaced):
    P's grafted side is joined to the neighbour N (placed ``gap`` empty integer rows beyond the first integer row
    past the graft protrusion, facing row parallel to the side).  Strip sites: the ``gap`` rows over N's lateral range
    minus production ancilla positions and ``exclude``; N keeps every tile except its facing slots; band cells (region
    rule, colouring per cell row ``band`` else the bulk colouring) on every cell touching a strip site, never centred on
    a graft qubit or a production ancilla; P's boundary tiles of the side (regular slots and graft tiles) are completed
    by GF(2) through strip qubits in realisability order (as ``pad_grafted_once``).  Returns the merged code (k / commuting
    recorded), the extension rows of P's tiles (input -> output, added strip qubits) and the strip, or
    construction_invalid with the reason."""
    from cultiv import _packed_contract as pc
    from cultiv._construction import _packed_realisation as pr
    from cultiv._construction import _surface_finish_circuit as sfc
    side = side or grafted_side(p)
    if side is None:
        return {'status': 'construction_invalid', 'reason': 'no grafted side given or found'}
    prod_anc = set(pc.winner_ancillas(d, c))
    bc = boundary_classification(p, production_ancillas=prod_anc)[side]
    ax, sg = _OUT[side]
    lat = 1 - ax
    e = bc['edge']
    first = int(e + sg * (int(bc['max_protrusion']) + 1))
    rows = [first + sg * t for t in range(gap)]
    n_edge = first + sg * gap
    if any((q[ax] - n_edge) * sg < 0 for q in n.data):
        return {'status': 'construction_invalid', 'reason': 'neighbour not beyond the strip'}
    nl = sorted({int(q[lat]) for q in n.data if q[ax] == n_edge})
    strip, holes = set(), []
    for r in rows:
        for l in range(nl[0], nl[-1] + 1):
            q = [0, 0]
            q[ax], q[lat] = r, l
            q = tuple(q)
            (holes.append(q) if (q in prod_anc or q in exclude) else strip.add(q))
    data = set(p.data) | set(n.data)
    sites = data | strip
    graft_data = set(map(tuple, bc['graft_data']))
    col = bulk_colouring(p)['colouring']

    def at(x, y):
        q = [0, 0]
        q[ax], q[lat] = x, y
        return tuple(q)
    band_tiles = []
    for a in range(int(min(rows + [e, n_edge])) - 1, int(max(rows + [e, n_edge])) + 1):
        for l in range(nl[0] - 1, nl[-1] + 1):
            corners = [at(a, l), at(a + 1, l), at(a, l + 1), at(a + 1, l + 1)]
            inside = [q for q in corners if q in sites]
            if not any(q in strip for q in inside) or len(inside) < 2:
                continue
            centre = tuple(x + .5 for x in at(a, l))
            if centre in graft_data or centre in prod_anc or centre in data:
                continue
            basis = ci.colour_basis(centre[0], centre[1], band.get(a, col))
            if len(inside) >= 3:
                band_tiles.append(ci.Tile(ci.pauli((q, basis) for q in inside), centre))
                continue
            x, y = inside
            face = 'Z' if x[lat] == y[lat] else 'X'          # draft rule in the seam frame: an edge across the seam -> Z
            if basis == face:
                band_tiles.append(ci.Tile(ci.pauli([(x, basis), (y, basis)]), centre))
    # N's facing slots are replaced by band cells only where a strip site lies below them (next to a hole they stay)
    def faces_strip(t):
        return any(at(q[ax] - sg, q[lat] + dl) in strip for q, _ in t.pauli for dl in (-1, 0, 1))
    n_keep = [t for t in n.tiles if not (t.measure is not None and (t.measure[ax] - n_edge) * sg < 0 and faces_strip(t))]
    outer = {q for q in p.data if (_is_int(q) and q[ax] == e) or q in graft_data}
    boundary = [t for t in p.tiles if t.measure is not None and (t.measure[ax] - e) * sg > 0 and any(q in outer for q, _ in t.pauli)]
    p_keep = [t for t in p.tiles if t not in boundary]
    d_sorted = tuple(sorted(sites))
    sp = ci.Space(d_sorted)
    fvecs = [sp.vec(t.pauli) for t in p_keep + n_keep + band_tiles]
    extension = [{'kind': 'measured' if t.measure is not None else 'tracking', 'input': t.pauli, 'output': t.pauli, 'added': []}
                 for t in p_keep]
    completed, probs, reset_of, blocked = [], [], {}, []
    for t in sorted(boundary, key=lambda x: (x.measure, x.pauli), reverse=order == 'desc'):
        box = [s for s in sorted(strip) if any(abs(s[0] - q[0]) <= 1 and abs(s[1] - q[1]) <= 1 for q, _ in t.pauli)
               and reset_of.get(s, t.basis) == t.basis]
        pk = _pair_ancilla_keys(d, c, t.pauli, h)
        box2 = [s for s in sorted(strip) if any(abs(s[0] - q[0]) <= 2 and abs(s[1] - q[1]) <= 2 for q, _ in t.pauli)
                and reset_of.get(s, t.basis) == t.basis]
        # last stage: the strip cells within two cells of the tile (a graft tile whose adjacent cells cannot close it)
        stages = [[s for s in box if pr.is_unit_edge(t.measure, s)], [s for s in box if any(pr.is_unit_edge(a, s) for a in pk)], box, box2]
        others = fvecs + [sp.vec(x.pauli) for x in completed]
        tv = sp.vec(t.pauli)
        target = sum(1 << i for i, v in enumerate(others) if not sp.commute(tv, v))
        sol, nb = None, []
        for nb in stages:
            cols = [sum(1 << i for i, v in enumerate(others) if not sp.commute(sp.vec(ci.pauli([(s, t.basis)])), v)) for s in nb]
            sol = sfc._gf2_solve(cols, target) if target else []
            if sol is not None:
                break
        if sol is None:
            probs.append(f'boundary tile {t.measure} ({t.basis}, weight {len(t.pauli)}) has no completion')
            blocked.extend(box)
            continue
        add = [nb[i] for i in sol]
        for s in add:
            reset_of[s] = t.basis
        ext = ci.Tile(ci.pauli(list(t.pauli) + [(s, t.basis) for s in add]), t.measure)
        completed.append(ext)
        extension.append({'kind': 'measured', 'input': t.pauli, 'output': ext.pauli, 'added': [(s, t.basis) for s in add]})
    tiles = p_keep + n_keep + band_tiles + completed
    lx, lz = ci.auto_css_logicals(d_sorted, [t for t in tiles])
    m = ci.Code(name, d_sorted, tuple(sorted(tiles, key=lambda t: (t.measure is None, () if t.measure is None else t.measure, t.pauli))),
                lx, lz, None)
    chk = ci.code_check(m)
    if chk['k'] != 1 or chk['noncommuting_pairs']:
        probs.append(f'k {chk["k"]}, {chk["noncommuting_pairs"]} non-commuting pairs')
    cover = {q: set() for q in strip}
    for t in m.tiles:
        for q, b in t.pauli:
            if q in cover:
                cover[q].add(b)
    res = {'side': side, 'strip': sorted(strip), 'holes': sorted(holes), 'rows': rows, 'n_edge': n_edge, 'k': chk['k'],
           'noncommuting_pairs': chk['noncommuting_pairs'], 'n_completed': len(completed), 'n_band_tiles': len(band_tiles),
           'extension': extension, 'resets': sorted((s, reset_of.get(s, 'X')) for s in strip),
           'uncovered': sorted(q for q, bs in cover.items() if not {'X', 'Z'} <= bs), 'blocked': sorted(set(blocked))}
    res['structure'] = grafted_structure(p, n, m, strip=set(strip), boundary=boundary, n_removed=[t for t in n.tiles if t not in n_keep])
    if probs:
        return dict(res, status='construction_invalid', reason='; '.join(probs[:4]), code=m)
    return dict(res, status='constructed', code=m)


def grafted_structure(p: ci.Code, n: ci.Code, m: ci.Code, *, strip: set, boundary: list, n_removed: list) -> dict[str, Any]:
    """Structural certificate of a grafted-side seam (review F34; the counterpart of the regular merge certificate and
    split): K kept (every tile of P except its completed boundary tiles, and every tile of N except its replaced facing
    slots, is a tile of M), seam complete (every strip qubit in an X and a Z tile of M; M with k = 1 and commuting
    tiles), and split restored (removing the strip data and every tile touching it, then re-measuring P's original
    boundary tiles and N's facing slots, gives back P and N exactly: data partition and tiles)."""
    mt = set(m.tiles)
    k_p = [t for t in p.tiles if t not in set(boundary)]
    k_n = [t for t in n.tiles if t not in set(n_removed)]
    k_kept = set(k_p) <= mt and set(k_n) <= mt
    cover = {q: set() for q in strip}
    for t in m.tiles:
        for q, b in t.pauli:
            if q in cover:
                cover[q].add(b)
    chk = ci.code_check(m)
    seam_complete = all({'X', 'Z'} <= bs for bs in cover.values()) and chk['k'] == 1 and chk['noncommuting_pairs'] == 0
    left = {t for t in m.tiles if not any(q in strip for q, _ in t.pauli)}
    restored = left | set(boundary) | set(n_removed)
    pd, nd = set(p.data), set(n.data)
    rp = {t for t in restored if all(q in pd for q, _ in t.pauli)}
    rn = {t for t in restored if all(q in nd for q, _ in t.pauli)}
    data_left = set(m.data) - strip
    split_restored = rp == set(p.tiles) and rn == set(n.tiles) and not (restored - rp - rn) and data_left == pd | nd
    return {'k_kept': k_kept, 'seam_complete': seam_complete, 'split_restored': split_restored,
            'ok': bool(k_kept and seam_complete and split_restored), 'n_strip': len(strip),
            'digest': ci._sha(str((sorted(map(str, m.tiles)), sorted(map(str, strip)))))}


def pad_grafted_once(d: int, c: int, gp: dict[str, Any], theta_g: int, *, name: str = 'G_pad',
                     exclude: frozenset = frozenset(), order: str = 'asc', skip_completion: bool = False) -> dict[str, Any]:
    """Pad the grafted side of a constructed G_pad (pure sides already padded or theta 0) by ``theta_g`` integer
    rows starting at the first integer row beyond the maximal graft protrusion, over the lateral range of the side's
    regular edge row.  Strip sites that are actual production ancilla positions are left empty (the unchanged
    production round keeps using them); a cell whose centre is a graft data qubit or a production ancilla is never a
    tile.  New cells follow the region rule with the bulk colouring (outer edge: beta_g slots, beta_g = the D1 type;
    lateral ends: the adjacent pure side's type).  Every boundary tile of the side (regular slots and graft tiles) is
    completed by strip qubits adjacent to its support in its own basis, found by GF(2) so that it commutes with
    every new tile and every other completion (the tracking-only generators and the logicals likewise); the added
    qubits are reset in the completing tile's basis, the other strip qubits in beta_g.  Returns a G_pad-like dict
    (code, resets, extension rows, grafted strip description) or construction_invalid with the reason."""
    from cultiv import _packed_contract as pc
    from cultiv._construction import _surface_finish_circuit as sfc
    code = gp['code']
    side = grafted_side(code)
    if side is None:
        return {'status': 'construction_invalid', 'reason': 'no unique grafted side'}
    prod_anc = set(pc.winner_ancillas(d, c))
    bc = boundary_classification(code, production_ancillas=prod_anc)[side]
    beta_g = bc['beta']
    if beta_g not in ('X', 'Z'):
        return {'status': 'construction_invalid', 'reason': f'grafted side {side}: D1 beta {beta_g}'}
    ax, sg = _OUT[side]
    lat = 1 - ax
    e = bc['edge']
    first = int(e + sg * (int(bc['max_protrusion']) + 1))
    rows = [first + sg * t for t in range(theta_g)]
    lats = sorted(int(q[lat]) for q in code.data if _is_int(q) and q[ax] == e)
    strip, holes = set(), []
    for r in rows:
        for l in range(lats[0], lats[-1] + 1):
            q = [0, 0]
            q[ax], q[lat] = r, l
            q = tuple(q)
            if q in prod_anc or q in exclude:
                holes.append(q)
            else:
                strip.add(q)
    data = set(code.data)
    sites = data | strip
    graft_data = set(map(tuple, bc['graft_data']))
    col = bulk_colouring(code)['colouring']
    edge_beta = {s: boundary_classification(code)[s]['beta'] for s in SIDES}
    # new strip tiles (region rule on integer cells touching the strip)
    lo = min(rows + [e]) - 1
    hi = max(rows + [e]) + 1
    new_tiles = []
    for a in range(int(lo), int(hi)):
        for l in range(lats[0] - 1, lats[-1] + 1):
            def at(x, y):
                q = [0, 0]
                q[ax], q[lat] = x, y
                return tuple(q)
            corners = [at(a, l), at(a + 1, l), at(a, l + 1), at(a + 1, l + 1)]
            inside = [q for q in corners if q in sites]
            if not any(q in strip for q in inside) or len(inside) < 2:
                continue
            centre = tuple(x + .5 for x in at(a, l))
            if centre in graft_data or centre in prod_anc or centre in data:
                continue
            basis = ci.colour_basis(centre[0], centre[1], col)
            if len(inside) >= 3:
                new_tiles.append(ci.Tile(ci.pauli((q, basis) for q in inside), centre))
                continue
            x, y = inside
            if x[ax] == y[ax]:                      # edge along the side: the outer edge of the strip
                want = beta_g
            else:                                   # edge across: a lateral end, continue the adjacent side's type
                end = ('N' if lat == 1 else 'E') if max(x[lat], y[lat]) >= lats[-1] else ('S' if lat == 1 else 'W')
                want = edge_beta.get(end) if edge_beta.get(end) in ('X', 'Z') else None
            if want is not None and basis == want:
                new_tiles.append(ci.Tile(ci.pauli([(x, basis), (y, basis)]), centre))
    # boundary tiles of the side and their GF(2) completions
    outer = {q for q in data if (_is_int(q) and q[ax] == e) or q in graft_data}
    boundary = [t for t in code.tiles if t.measure is not None and (t.measure[ax] - e) * sg > 0 and any(q in outer for q, _ in t.pauli)]
    keep = [t for t in code.tiles if t not in boundary]
    d_sorted = tuple(sorted(sites))
    sp = ci.Space(d_sorted)
    fixed = keep + new_tiles
    fvecs = [sp.vec(t.pauli) for t in fixed if t.measure is not None]
    extension, completed, probs = [], [], []
    for t in keep:
        if t.measure is not None:
            extension.append({'kind': 'measured', 'input': t.pauli, 'output': t.pauli, 'added': []})
    reset_of: dict[tuple, str] = {}
    from cultiv._construction import _packed_realisation as pr
    for t in sorted(boundary, key=lambda x: (x.measure, x.pauli), reverse=order == 'desc'):
        box = sorted(s for s in strip if any(abs(s[0] - q[0]) <= 1 and abs(s[1] - q[1]) <= 1 for q, _ in t.pauli))
        box = [s for s in box if reset_of.get(s, t.basis) == t.basis]
        pair_keys = _pair_ancilla_keys(d, c, t.pauli)
        # candidate sets in realisability order: unit-adjacent to the tile centre (primitive), to one of its production
        # pair ancillas (closure extension), then the whole neighbourhood
        stages = [[s for s in box if pr.is_unit_edge(t.measure, s)], [s for s in box if any(pr.is_unit_edge(a, s) for a in pair_keys)], box]
        others = fvecs + [sp.vec(x.pauli) for x in completed]
        tv = sp.vec(t.pauli)
        target = sum(1 << i for i, v in enumerate(others) if not sp.commute(tv, v))
        sol, nb = None, []
        if skip_completion:                     # negative control: the guard removed without the completion step
            stages = [[]]
            target = 0
        for nb in stages:
            cols = [sum(1 << i for i, v in enumerate(others) if not sp.commute(sp.vec(ci.pauli([(s, t.basis)])), v)) for s in nb]
            sol = sfc._gf2_solve(cols, target) if target else []
            if sol is not None:
                break
        if sol is None:
            probs.append(f'boundary tile {t.measure} ({t.basis}, weight {len(t.pauli)}) has no completion by adjacent strip qubits')
            continue
        add = [nb[i] for i in sol]
        for s in add:
            reset_of[s] = t.basis
        ext = ci.Tile(ci.pauli(list(t.pauli) + [(s, t.basis) for s in add]), t.measure)
        completed.append(ext)
        extension.append({'kind': 'measured', 'input': t.pauli, 'output': ext.pauli, 'added': [(s, t.basis) for s in add]})
    resets = sorted((s, reset_of.get(s, beta_g)) for s in strip)
    rb = dict(resets)
    tiles = [t for t in keep if t.measure is not None] + new_tiles + completed
    mvecs = [sp.vec(t.pauli) for t in tiles]
    # tracking-only generators and logicals: GF(2) extension through strip qubits reset in their own basis
    track_rows = [e_ for e_ in gp['extension'] if e_['kind'] == 'tracking']
    for t in [x for x in keep if x.measure is None]:
        tv = sp.vec(t.pauli)
        target = sum(1 << i for i, v in enumerate(mvecs) if not sp.commute(tv, v))
        cand = sorted(s for s in strip if rb[s] == t.basis)
        cols = [sum(1 << i for i, v in enumerate(mvecs) if not sp.commute(sp.vec(ci.pauli([(s, t.basis)])), v)) for s in cand]
        sol = sfc._gf2_solve(cols, target) if target else []
        if sol is None:
            probs.append('tracking-only generator has no extension')
            tiles.append(t)
            continue
        ext = ci.Tile(ci.pauli(list(t.pauli) + [(cand[i], t.basis) for i in sol]), None)
        tiles.append(ext)
        prior = next((r for r in track_rows if r['output'] == t.pauli), None)
        extension.append({'kind': 'tracking', 'input': prior['input'] if prior else t.pauli, 'output': ext.pauli,
                          'added': (prior['added'] if prior else []) + [(cand[i], t.basis) for i in sol]})
    out_code = ci.Code(name, d_sorted, tuple(sorted(tiles, key=lambda t: (t.measure is None, () if t.measure is None else t.measure, t.pauli))),
                       None, None, gp['rect'])
    chk = ci.code_check(out_code)
    if chk['k'] != 1 or chk['noncommuting_pairs']:
        probs.append(f'k {chk["k"]}, {chk["noncommuting_pairs"]} non-commuting pairs')
    sp2 = ci.Space(d_sorted)
    tvecs = [sp2.vec(t.pauli) for t in out_code.tiles]
    ext_l = {}
    for L, nm in ((code.logical_x, 'X'), (code.logical_z, 'Z')):
        lv = sp2.vec(L)
        target = sum(1 << i for i, v in enumerate(tvecs) if not sp2.commute(lv, v))
        cand = sorted(s for s in strip if rb[s] == nm)
        cols = [sum(1 << i for i, v in enumerate(tvecs) if not sp2.commute(sp2.vec(ci.pauli([(s, nm)])), v)) for s in cand]
        sol = sfc._gf2_solve(cols, target) if target else []
        if sol is None:
            probs.append(f'logical {nm} has no extension')
            continue
        ext_l[nm] = ci.pauli(list(L) + [(cand[i], nm) for i in sol])
    # earlier (pure-side) extension rows of the logicals compose with this step
    for nm in ext_l:
        prior = next((r for r in gp['extension'] if r['kind'] == f'logical_{nm}'), None)
        added = [(q, b) for q, b in ext_l[nm] if q in strip]
        extension.append({'kind': f'logical_{nm}', 'input': prior['input'] if prior else (code.logical_x if nm == 'X' else code.logical_z),
                          'output': ext_l[nm], 'added': (prior['added'] if prior else []) + added})
    # changed rows compose with the pure-side extension of the same input
    by_out = {r['output']: r for r in gp['extension'] if r['kind'] == 'measured'}
    for r in extension:
        if r['kind'] == 'measured' and r['input'] in by_out:
            prior = by_out[r['input']]
            r['input'], r['added'] = prior['input'], prior['added'] + r['added']
    res = {'theta': dict(gp['theta'], **{f'{side}_grafted': theta_g}), 'colouring': col, 'beta': dict(gp['beta'], **{side: beta_g}),
           'order': order,
           'grafted_side': side, 'grafted_strip': {'side': side, 'rows': rows, 'lateral': [lats[0], lats[-1]], 'holes': sorted(holes)},
           'n_new': len(gp['resets']) + len(strip), 'n_completed': len(completed), 'n_new_tiles': len(new_tiles), 'k': chk['k'],
           'noncommuting_pairs': chk['noncommuting_pairs'], 'rect': gp['rect'], 'resets': sorted(list(gp['resets']) + resets),
           'extension': extension, 'grafted_sides': [], 'beta_grafted': beta_g}
    cover = {q: set() for q in strip}
    for t in out_code.tiles:
        for q, b in t.pauli:
            if q in cover:
                cover[q].add(b)
    res['uncovered'] = sorted(q for q, bs in cover.items() if not {'X', 'Z'} <= bs)
    if probs or len(ext_l) != 2 or sp2.commute(sp2.vec(ext_l['X']), sp2.vec(ext_l['Z'])):
        return dict(res, status='construction_invalid', reason='; '.join(probs[:4]) or 'no logical pair', problems=probs)
    return dict(res, status='constructed', code=ci.Code(name, d_sorted, out_code.tiles, ext_l['X'], ext_l['Z'], gp['rect']))


def static_distance(code: ci.Code, *, milp_fallback: bool = True, cross_milp: bool = False) -> dict[str, Any]:
    """Exact static dX / dZ: graphlike BFS (exact on graphlike checks); a non-graphlike type uses ``split_distance``
    (exact T-join split), with ``milp_distance`` as the fallback when the split is unresolved and as an independent
    cross-check when ``cross_milp`` (two exact values that differ are a tool error)."""
    d = ci.code_distances(code, brute=False, stim_cross=False)
    out = {k: {kk: d[k].get(kk) for kk in ('status', 'value')} for k in 'XZ'}
    for k in 'XZ':
        if out[k]['status'] != 'upper_bound_only' or not milp_fallback:
            out[k]['method'] = d[k].get('method')
            continue
        row = split_distance(code, k)
        if row['status'] != 'exact' or cross_milp:
            m = {kk: v for kk, v in milp_distance(code, k).items() if kk != 'witness'}
            if row['status'] == 'exact' and m['status'] == 'exact' and m['value'] != row['value']:
                raise ci.ToolError(f'{k}: split distance {row["value"]} != MILP {m["value"]}')
            row = dict(m, split=row) if row['status'] != 'exact' else dict(row, milp_cross_check={kk: m.get(kk) for kk in ('status', 'value', 'method')})
        out[k] = row
    return out


# ── G_ext E1: completion solutions of the boundary tiles (plan-24) ──────────
#
# Variables y_{t,q}: strip qubit q added to boundary tile t in t's basis.  For a fixed basis map beta(q) in
# {X, Z, unused}, y_{t,q} exists only when beta(q) = b_t, so two completed tiles of different bases never share an
# added qubit; a strip qubit is not in any original tile.  Hence the commutation of a completed tile with every fixed
# tile is linear in y_t and two completed tiles commute iff their originals do -- the systems decouple per tile.
# ``e1_solutions`` enumerates, per tile, the whole affine solution space with every candidate allowed, and combines
# tiles by backtracking under beta consistency: exactly the union over beta of the beta-branch solution sets (the
# toy oracle ``e1_oracle`` enumerates beta and y exhaustively with the full, non-linear commutation check).

E1_RADIUS = 2


def _gf2_kernel(cols: list[int], nrows: int) -> list[int]:
    """Basis of {x : sum_i x_i cols[i] = 0} (x as an int over the column indices)."""
    piv: dict[int, tuple[int, int]] = {}         # row bit -> (vector, combination)
    kernel = []
    for i, v in enumerate(cols):
        comb = 1 << i
        while v:
            b = v.bit_length() - 1
            if b not in piv:
                piv[b] = (v, comb)
                break
            pv, pc_ = piv[b]
            v ^= pv
            comb ^= pc_
        if not v:
            kernel.append(comb)
    return kernel


def e1_tile_space(sp: ci.Space, t: ci.Tile, fixed_vecs: list, cand: list) -> dict[str, Any]:
    """The affine space of completions of tile t through ``cand`` (in t's basis) commuting with every fixed tile:
    particular solution + kernel basis (both as subsets of ``cand``), or None."""
    from cultiv._construction import _surface_finish_circuit as sfc
    tv = sp.vec(t.pauli)
    target = sum(1 << i for i, v in enumerate(fixed_vecs) if not sp.commute(tv, v))
    cols = [sum(1 << i for i, v in enumerate(fixed_vecs) if not sp.commute(sp.vec(ci.pauli([(q, t.basis)])), v)) for q in cand]
    sol = sfc._gf2_solve(cols, target) if target else []
    if sol is None:
        return {'solvable': False, 'dim': None}
    part = sum(1 << i for i in sol)
    kernel = _gf2_kernel(cols, len(fixed_vecs))
    # split the kernel into W = {w : the Pauli of w lies in span(fixed)} and a complement C.  Adding w in W to the
    # tile multiplies it by fixed tiles: the generated group (hence k, commutation, D1 and distances) is unchanged
    kv = [sp.vec(ci.pauli([(cand[j], t.basis) for j in ci._bits(k)])) for k in kernel]
    nf = len(fixed_vecs)
    w_basis = []
    for comb in _gf2_kernel(list(fixed_vecs) + kv, 0):
        w = 0
        for i in ci._bits(comb >> nf):
            w ^= kernel[i]
        if w:
            w_basis.append(w)
    piv: dict[int, int] = {}

    def reduce(v):
        while v:
            b = v.bit_length() - 1
            if b not in piv:
                return v
            v ^= piv[b]
        return 0
    for w in w_basis:
        r = reduce(w)
        if r:
            piv[r.bit_length() - 1] = r
    complement = []
    for k in kernel:
        r = reduce(k)
        if r:
            piv[r.bit_length() - 1] = r
            complement.append(k)
    return {'solvable': True, 'particular': part, 'kernel': kernel, 'dim': len(kernel), 'complement': complement,
            'fixed_span': _independent(w_basis), 'dim_complement': len(complement)}


def _gf2_insert(piv: dict[int, int], v: int) -> bool:
    """Reduce v by the pivot rows and add it when independent (True)."""
    while v:
        b = v.bit_length() - 1
        if b not in piv:
            piv[b] = v
            return True
        v ^= piv[b]
    return False


def _independent(vs: list[int]) -> list[int]:
    piv: dict[int, int] = {}
    out = []
    for v in vs:
        r = v
        while r and (r.bit_length() - 1) in piv:
            r ^= piv[r.bit_length() - 1]
        if r:
            piv[r.bit_length() - 1] = r
            out.append(v)
    return out


def _space_members(sp_: dict, limit: int) -> tuple[list[int], bool]:
    """Every element of an affine space (particular xor any kernel combination), truncated at ``limit``."""
    out, ker = [], sp_['kernel']
    if 2 ** len(ker) > limit:
        return [], True
    for m in range(2 ** len(ker)):
        x = sp_['particular']
        for i, k in enumerate(ker):
            if (m >> i) & 1:
                x ^= k
        out.append(x)
    return out, False


def e1_solutions(boundary: list, fixed: list, strip: list, *, radius: int = E1_RADIUS, limit: int = 4096,
                 data: tuple | None = None) -> dict[str, Any]:
    """All E1 completion solutions: per boundary tile the candidates are the strip qubits within ``radius`` cells of
    its support; a solution assigns a subset to every tile with no strip qubit used by tiles of different bases
    (beta consistency).  Returns the solutions (tuples of (tile index, added qubits)), the per-tile space sizes, the
    prune records (rule 'E1-unsolvable': a tile with no completion even when every candidate is allowed -- a
    necessary condition; 'E1-beta-conflict': two tiles of different bases on one qubit) and 'truncated' when a budget
    was hit (the result is then unresolved, never a failure)."""
    allq = sorted(set(data or ()) | {q for t in boundary + fixed for q, _ in t.pauli} | set(strip))
    sp = ci.Space(tuple(allq))
    fvecs = [sp.vec(t.pauli) for t in fixed]
    cands, spaces, members = [], [], []
    prunes = {'E1-unsolvable': 0, 'E1-beta-conflict': 0}
    truncated = False
    for t in boundary:
        cand = [s for s in sorted(strip) if any(abs(s[0] - q[0]) <= radius and abs(s[1] - q[1]) <= radius for q, _ in t.pauli)]
        sp_ = e1_tile_space(sp, t, fvecs, cand)
        cands.append(cand)
        spaces.append(sp_)
        if not sp_['solvable']:
            prunes['E1-unsolvable'] += 1
            return {'solutions': [], 'cands': cands, 'prunes': prunes, 'truncated': False,
                    'unsolvable_tile': {'centre': None if t.measure is None else list(t.measure), 'basis': t.basis,
                                        'n_cand': len(cand)}}
        mem, tr = _space_members(sp_, limit)
        truncated |= tr
        members.append(mem)
    sols: list[tuple] = []

    def rec(i: int, used: dict, acc: list) -> None:
        nonlocal truncated
        if truncated:
            return
        if i == len(boundary):
            sols.append(tuple(acc))
            if len(sols) > limit:
                truncated = True
            return
        b = boundary[i].basis
        for x in members[i]:
            qs = [cands[i][j] for j in ci._bits(x)]
            if any(used.get(q, b) != b for q in qs):
                prunes['E1-beta-conflict'] += 1
                continue
            nu = dict(used)
            nu.update({q: b for q in qs})
            rec(i + 1, nu, acc + [(i, tuple(qs))])
    if not truncated:
        rec(0, {}, [])
    return {'solutions': sols, 'cands': cands, 'prunes': prunes, 'truncated': truncated,
            'space_sizes': [len(m) for m in members]}


def fixed_noncommuting(groups: dict[str, list]) -> dict[str, Any]:
    """Anticommuting pairs inside the fixed tile set of a G_ext mode (P tiles kept, N tiles kept, band tiles), by
    group pair.  E1 only adds qubits to the boundary tiles, so such a pair is present in every member of the mode:
    a nonzero count decides check (a) for the whole mode at once (exact, not a heuristic prune)."""
    tagged = [(g, t) for g, ts in groups.items() for t in ts]
    sp = ci.Space(tuple(sorted({q for _, t in tagged for q, _ in t.pauli})))
    vecs = [sp.vec(t.pauli) for _, t in tagged]
    by: dict[str, int] = {}
    examples = []
    for i in range(len(tagged)):
        for j in range(i + 1, len(tagged)):
            if not sp.commute(vecs[i], vecs[j]):
                key = '-'.join(sorted((tagged[i][0], tagged[j][0])))
                by[key] = by.get(key, 0) + 1
                if len(examples) < 6:
                    examples.append([key] + [None if t.measure is None else list(t.measure) for t in (tagged[i][1], tagged[j][1])])
    return {'count': sum(by.values()), 'by_groups': by, 'examples': examples}


def e1_classes(boundary: list, fixed: list, strip: list, *, radius: int = E1_RADIUS, limit: int = 4096) -> dict[str, Any]:
    """E1 solutions grouped by the stabiliser group they generate: per tile the class representatives are
    particular + span(complement) (``e1_tile_space``); every E1 solution has the same group as exactly one
    combination of representatives up to the fixed-span parts, so (a), D1 and the static distances -- functions of the
    group -- are decided once per class.  ``e1_variants`` expands a class into its beta-consistent solutions (the
    generator choices the structure check and the realisation see).  Prunes: 'E1-unsolvable' only; more than ``limit``
    classes is a truncation (unresolved)."""
    allq = sorted({q for t in boundary + fixed for q, _ in t.pauli} | set(strip))
    sp = ci.Space(tuple(allq))
    fvecs = [sp.vec(t.pauli) for t in fixed]
    cands, spaces, reps = [], [], []
    truncated = False
    for t in boundary:
        cand = [s for s in sorted(strip) if any(abs(s[0] - q[0]) <= radius and abs(s[1] - q[1]) <= radius for q, _ in t.pauli)]
        sp_ = e1_tile_space(sp, t, fvecs, cand)
        cands.append(cand)
        spaces.append(sp_)
        if not sp_['solvable']:
            return {'classes': [], 'cands': cands, 'spaces': spaces, 'prunes': {'E1-unsolvable': 1}, 'truncated': False,
                    'unsolvable_tile': {'centre': None if t.measure is None else list(t.measure), 'basis': t.basis, 'n_cand': len(cand)}}
        mem, tr = _space_members({'particular': sp_['particular'], 'kernel': sp_['complement']}, limit)
        truncated |= tr
        reps.append(mem)
    n_classes = 1
    for m in reps:
        n_classes *= len(m)
    if truncated or n_classes > limit:
        return {'classes': [], 'cands': cands, 'spaces': spaces, 'prunes': {'E1-unsolvable': 0}, 'truncated': True, 'n_classes': n_classes}
    import itertools
    classes = [tuple(zip(range(len(boundary)), combo)) for combo in itertools.product(*reps)]
    return {'classes': classes, 'cands': cands, 'spaces': spaces, 'prunes': {'E1-unsolvable': 0}, 'truncated': False,
            'n_classes': n_classes, 'class_dims': [s['dim_complement'] for s in spaces], 'variant_dims': [len(s['fixed_span']) for s in spaces]}


def e1_class_domain(boundary: list, fixed: list, strip: list, *, radius: int = E1_RADIUS) -> dict[str, Any]:
    """The class domain of a mode without any truncation (plan-28 D3): per boundary tile its candidates and affine
    completion space (``e1_tile_space``); the class representatives of tile i are particular xor span(complement)
    in the order of ``_space_members`` (choice m: bit j adds complement j), so the class number in mixed radix (tile 0
    most significant) is the index of ``e1_classes``' list.  'solvable' False carries the unsolvable tile."""
    allq = sorted({q for t in boundary + fixed for q, _ in t.pauli} | set(strip))
    sp = ci.Space(tuple(allq))
    fvecs = [sp.vec(t.pauli) for t in fixed]
    cands, spaces = [], []
    for t in boundary:
        cand = [s for s in sorted(strip) if any(abs(s[0] - q[0]) <= radius and abs(s[1] - q[1]) <= radius for q, _ in t.pauli)]
        sp_ = e1_tile_space(sp, t, fvecs, cand)
        cands.append(cand)
        spaces.append(sp_)
        if not sp_['solvable']:
            return {'solvable': False, 'cands': cands, 'spaces': spaces,
                    'unsolvable_tile': {'centre': None if t.measure is None else list(t.measure), 'basis': t.basis, 'n_cand': len(cand)}}
    sizes = [2 ** s['dim_complement'] for s in spaces]
    total = 1
    for s_ in sizes:
        total *= s_
    return {'solvable': True, 'cands': cands, 'spaces': spaces, 'sizes': sizes, 'total': total}


def _class_member(space: dict, m: int) -> int:
    x = space['particular']
    for j, k in enumerate(space['complement']):
        if (m >> j) & 1:
            x ^= k
    return x


E1_STREAM_BUDGET = 200000


def e1_class_stream(boundary: list, fixed: list, strip: list, k_of, *, dom: dict | None = None, radius: int = E1_RADIUS,
                    budget: int | None = None, resume: dict | None = None) -> dict[str, Any]:
    """plan-28 D3 / D4: every class of the mode, lazily, by a depth-first search over the representatives in class
    number order.  A prefix whose newest completed tile anticommutes with an earlier one is pruned: every class
    extending it has that anticommuting pair, i.e. is non-commuting under ``class_commutes``' pairwise definition.  The
    evidence is an ordered list of intervals of class numbers covering [0, total): 'pruned' (prefix digits, the
    anticommuting pair (j, i), [a, b)) or 'leaves' (consecutive commuting classes [a, b) with their k = ``k_of``).
    ``budget`` visited nodes per call: a stop is 'budget_stop' with the state (next class number, intervals, nodes) and
    a later call with ``resume`` continues at the end of the last interval (no class counted twice or skipped).
    Returns 'complete' with the manifest (domain sizes, total, intervals, counts, digest) or 'budget_stop'."""
    import hashlib
    dom = dom if dom is not None else e1_class_domain(boundary, fixed, strip, radius=radius)
    if not dom['solvable']:
        return {'status': 'unsolvable', 'unsolvable_tile': dom['unsolvable_tile']}
    sizes, spaces, cands = dom['sizes'], dom['spaces'], dom['cands']
    nb = len(boundary)
    w = [1] * nb
    for i in range(nb - 2, -1, -1):
        w[i] = w[i + 1] * sizes[i + 1]
    total = dom['total']
    allq = sorted({q for t in boundary + fixed for q, _ in t.pauli} | set(strip))
    sp = ci.Space(tuple(allq))
    cache: dict[tuple, int] = {}

    def vec(i: int, ch: int) -> int:
        key = (i, ch)
        if key not in cache:
            x = _class_member(spaces[i], ch)
            t = boundary[i]
            cache[key] = sp.vec(ci.pauli(list(t.pauli) + [(cands[i][j], t.basis) for j in ci._bits(x)]))
        return cache[key]
    st = json.loads(json.dumps(resume)) if resume else {'next': 0, 'intervals': [], 'nodes': 0}
    start = int(st['next'])
    intervals = st['intervals']
    used = 0
    sdig = [(start // w[i]) % sizes[i] for i in range(nb)] if nb and start < total else [0] * nb

    class _Stop(Exception):
        pass

    def emit_leaf(idx: int, k: int) -> None:
        if intervals and intervals[-1]['t'] == 'leaves' and intervals[-1]['b'] == idx:
            intervals[-1]['b'] = idx + 1
            intervals[-1]['k'].append(k)
        else:
            intervals.append({'t': 'leaves', 'a': idx, 'b': idx + 1, 'k': [k]})

    def rec(level: int, digits: list, base: int, tight: bool) -> None:
        nonlocal used
        if level == nb:
            sol = tuple((i, tuple(cands[i][j] for j in ci._bits(_class_member(spaces[i], digits[i])))) for i in range(nb))
            emit_leaf(base, int(k_of(sol)))
            return
        lo = sdig[level] if tight else 0
        for ch in range(lo, sizes[level]):
            t_ = tight and ch == lo
            a = base + ch * w[level]
            # stop only at an interval boundary and after progress (on the tight path to the resume point nothing
            # has been emitted yet, so a stop there never happens): every class number below ``a`` is covered
            if budget is not None and used >= budget and intervals_added():
                raise _Stop(a)
            used += 1
            v = vec(level, ch)
            bad = next((j for j in range(level) if not sp.commute(v, vec(j, digits[j]))), None)
            if bad is not None:
                if t_ and a != start:
                    raise AssertionError('resume point inside a pruned subtree')
                intervals.append({'t': 'pruned', 'a': a, 'b': a + w[level], 'prefix': digits + [ch], 'pair': [bad, level]})
                continue
            rec(level + 1, digits + [ch], a, t_)
    def intervals_added() -> bool:
        # progress = classes newly covered in this call (code-review F41: consecutive leaves extend the last interval,
        # so the interval count is not a progress measure); then a stop needs at most ``nb`` further nodes
        return bool(intervals) and int(intervals[-1]['b']) > start
    status = 'complete'
    nxt = total
    if start < total:
        try:
            rec(0, [], 0, start > 0)
        except _Stop as s:
            status, nxt = 'budget_stop', int(s.args[0])
    st = {'next': nxt, 'intervals': intervals, 'nodes': int(st['nodes']) + used}
    if status == 'budget_stop':
        return {'status': status, 'state': st, 'nodes_used': used}
    leaves = [(x, k) for iv in intervals if iv['t'] == 'leaves' for x, k in zip(range(iv['a'], iv['b']), iv['k'])]
    k_hist: dict[str, int] = {}
    for _, k in leaves:
        k_hist[str(k)] = k_hist.get(str(k), 0) + 1
    pruned_weight = sum(iv['b'] - iv['a'] for iv in intervals if iv['t'] == 'pruned')
    man = {'domain_sizes': list(sizes), 'total': total, 'intervals': intervals,
           'counts': {'leaves': len(leaves), 'commuting': len(leaves), 'pruned_weight': pruned_weight, 'pruned': sum(1 for iv in intervals if iv['t'] == 'pruned'),
                      'k_hist': k_hist}, 'nodes': st['nodes']}
    man['digest'] = hashlib.sha256(json.dumps({'domain_sizes': man['domain_sizes'], 'total': total, 'intervals': intervals},
                                              sort_keys=True).encode()).hexdigest()
    return {'status': 'complete', 'manifest': man, 'leaves': leaves, 'nodes_used': used, 'state': st}


def check_e1_manifest(boundary: list, fixed: list, strip: list, manifest: dict, *, n_data: int, radius: int = E1_RADIUS) -> list[str]:
    """Independent verifier of an E1 class manifest (plan-28 D3).  Shares only ``complete_tiles``, ``Space`` and
    ``e1_tile_space`` with the search: the domain is recomputed from the inputs; the intervals must be sorted,
    non-overlapping, gap-free and cover [0, total) exactly; a pruned interval is recomputed from its prefix (its bounds)
    and its pair must anticommute; every leaf is decoded, its pairwise commutation and k = n - rank recomputed; the counts
    and the digest are recomputed.  Returns the problems (empty = legal and complete)."""
    import hashlib
    probs: list[str] = []
    allq = sorted({q for t in boundary + fixed for q, _ in t.pauli} | set(strip))
    sp = ci.Space(tuple(allq))
    fvecs = [sp.vec(t.pauli) for t in fixed]
    spaces, cands = [], []
    for t in boundary:
        cand = [s for s in sorted(strip) if any(abs(s[0] - q[0]) <= radius and abs(s[1] - q[1]) <= radius for q, _ in t.pauli)]
        s_ = e1_tile_space(sp, t, fvecs, cand)
        if not s_['solvable']:
            return ['domain: a boundary tile has no completion (the mode is E1-unsolvable, not enumerable)']
        spaces.append(s_)
        cands.append(cand)
    sizes = [2 ** len(s_['complement']) for s_ in spaces]
    total = 1
    for x in sizes:
        total *= x
    if list(manifest.get('domain_sizes') or []) != sizes or manifest.get('total') != total:
        return [f'domain: stated sizes / total differ from the recomputation ({manifest.get("total")} vs {total})']
    radix = []
    acc = 1
    for x in reversed(sizes):
        radix.insert(0, acc)
        acc *= x

    def decode(idx: int) -> list[int]:
        return [(idx // radix[i]) % sizes[i] for i in range(len(sizes))]

    def tile_of(i: int, digit: int) -> ci.Tile:
        x = spaces[i]['particular']
        for j in range(len(spaces[i]['complement'])):
            if (digit >> j) & 1:
                x ^= spaces[i]['complement'][j]
        sol = ((0, tuple(cands[i][j] for j in range(len(cands[i])) if (x >> j) & 1)),)
        return complete_tiles([boundary[i]], sol)[0]

    def anti(t1: ci.Tile, t2: ci.Tile) -> bool:
        return not sp.commute(sp.vec(t1.pauli), sp.vec(t2.pauli))
    fixed_rows: list[int] = []
    for t in fixed:
        fixed_rows.append(sp.vec(t.pauli))

    def rank(rows: list[int]) -> int:
        basis: dict[int, int] = {}
        for r in rows:
            while r:
                top = r.bit_length() - 1
                if top in basis:
                    r ^= basis[top]
                else:
                    basis[top] = r
                    break
        return len(basis)
    pos, n_leaves, pruned_w, n_pruned, k_hist = 0, 0, 0, 0, {}
    for iv in manifest.get('intervals') or []:
        a, b = int(iv.get('a', -1)), int(iv.get('b', -1))
        if a != pos or b <= a:
            probs.append(f'interval [{a}, {b}) does not continue the cover at {pos} (gap, overlap or empty)')
            return probs
        pos = b
        if iv.get('t') == 'pruned':
            pre = [int(x) for x in iv.get('prefix') or []]
            lv = len(pre) - 1
            if lv < 0 or lv >= len(sizes) or any(not 0 <= pre[i] < sizes[i] for i in range(len(pre))):
                probs.append(f'pruned [{a}, {b}): prefix outside the domain')
                continue
            a2 = sum(pre[i] * radix[i] for i in range(len(pre)))
            if (a2, a2 + radix[lv]) != (a, b):
                probs.append(f'pruned [{a}, {b}): bounds differ from its prefix ({a2}, {a2 + radix[lv]})')
                continue
            j, i = (int(x) for x in iv.get('pair') or [-1, -1])
            if not (0 <= j < i <= lv) or not anti(tile_of(j, pre[j]), tile_of(i, pre[i])):
                probs.append(f'pruned [{a}, {b}): the stated pair does not anticommute (a commuting prefix was pruned)')
                continue
            pruned_w += b - a
            n_pruned += 1
        elif iv.get('t') == 'leaves':
            ks = list(iv.get('k') or [])
            if len(ks) != b - a:
                probs.append(f'leaves [{a}, {b}): {len(ks)} k values')
                continue
            for idx, k in zip(range(a, b), ks):
                dg = decode(idx)
                tiles = [tile_of(i, dg[i]) for i in range(len(sizes))]
                if any(anti(tiles[x], tiles[y]) for x in range(len(tiles)) for y in range(x)):
                    probs.append(f'leaf {idx}: stated commuting, recomputed non-commuting')
                    continue
                k2 = n_data - rank(fixed_rows + [sp.vec(t.pauli) for t in tiles])
                if k2 != int(k):
                    probs.append(f'leaf {idx}: k {k} vs recomputed {k2}')
                n_leaves += 1
                k_hist[str(k2)] = k_hist.get(str(k2), 0) + 1
        else:
            probs.append(f'interval [{a}, {b}): unknown type {iv.get("t")!r}')
    if pos != total:
        probs.append(f'cover ends at {pos} of {total} (incomplete)')
    cnt = manifest.get('counts') or {}
    if (cnt.get('leaves'), cnt.get('pruned_weight'), cnt.get('pruned'), cnt.get('k_hist')) != (n_leaves, pruned_w, n_pruned, k_hist):
        probs.append('stated counts differ from the recomputation')
    dg_ = hashlib.sha256(json.dumps({'domain_sizes': sizes, 'total': total, 'intervals': manifest.get('intervals')},
                                    sort_keys=True).encode()).hexdigest()
    if dg_ != manifest.get('digest'):
        probs.append('digest differs from the recomputation')
    return probs


def e1_class_solution(boundary: list, cands: list, cls: tuple) -> tuple:
    """A class (tile index, member int) as an E1 solution (tile index, added qubits) -- used for the group checks."""
    return tuple((i, tuple(cands[i][j] for j in ci._bits(x))) for i, x in cls)


def e1_variants(boundary: list, cands: list, spaces: list, cls: tuple, prunes: dict):
    """Every beta-consistent E1 solution of a class (member + any fixed-span combination per tile), lazily in a
    deterministic order; beta conflicts are counted in ``prunes['E1-beta-conflict']``."""
    opts = []
    for i, x in cls:
        ws = spaces[i]['fixed_span']
        opts.append([x ^ _xor_bits(ws, m) for m in range(2 ** len(ws))])

    def rec(i, used, acc):
        if i == len(cls):
            yield tuple(acc)
            return
        b = boundary[i].basis
        for x in opts[i]:
            qs = tuple(cands[i][j] for j in ci._bits(x))
            if any(used.get(q, b) != b for q in qs):
                prunes['E1-beta-conflict'] = prunes.get('E1-beta-conflict', 0) + 1
                continue
            nu = dict(used)
            nu.update({q: b for q in qs})
            yield from rec(i + 1, nu, acc + [(i, qs)])
    yield from rec(0, {}, [])


def _xor_bits(vs: list[int], m: int) -> int:
    x = 0
    for i, v in enumerate(vs):
        if (m >> i) & 1:
            x ^= v
    return x


GEXT_DELTAS = (0, -1, 1)
GEXT_LATERAL = ('neighbour', 'p_edge', 'union')


MAX_GEXT_HOLE_ROUNDS = 12


def gext_construct(d: int, c: int, p: ci.Code, n: ci.Code, side: str, gap: int, band: dict[int, str], *, delta: int = 0,
                   lateral: str = 'neighbour', e3: bool = False, exclude: frozenset = frozenset(), limit: int = 4096,
                   lazy: bool = False, adaptive: bool = True) -> dict[str, Any]:
    """E4 adaptive holes (``adaptive``; the rule of ``pad_grafted``): a strip qubit that no band tile and no E1
    completion can put in both an X and a Z tile is uncovered in EVERY member (fails the seam completeness of (b) and
    leaves a free qubit), so it becomes a hole and the mode is rebuilt, deterministically, until no such qubit is left
    (at most MAX_GEXT_HOLE_ROUNDS rounds; the holes are recorded)."""
    ex = frozenset(exclude)
    added: list = []
    for _ in range(MAX_GEXT_HOLE_ROUNDS + 1):
        r = _gext_construct(d, c, p, n, side, gap, band, delta=delta, lateral=lateral, e3=e3, exclude=ex, limit=limit, lazy=lazy)
        if r['status'] == 'enumerated' and not r['strip']:
            # no strip site left: P and N are not joined (a degenerate mode, never a member)
            return dict({k: v for k, v in r.items() if k not in ('members', 'solutions', 'classes')}, adaptive_holes=sorted(added),
                        status='construction_invalid', reason='no strip site left')
        if not adaptive or r['status'] != 'enumerated':
            return dict(r, adaptive_holes=sorted(added))
        unc = _potential_uncovered(r)
        if not unc:
            return dict(r, adaptive_holes=sorted(added))
        added += unc
        ex = ex | frozenset(unc)
    return dict(r, adaptive_holes=sorted(added), status='construction_invalid', reason='adaptive holes did not converge')


def _potential_uncovered(r: dict[str, Any]) -> list:
    """Strip qubits with no possible X or no possible Z cover: bases of the fixed tiles containing them plus the basis
    of every boundary tile that may add them (within the E1 radius)."""
    cover = {q: set() for q in r['strip']}
    for t in r['fixed']:
        for q, b in t.pauli:
            if q in cover:
                cover[q].add(b)
    for t in r['boundary']:
        for q in cover:
            if any(abs(q[0] - x[0]) <= E1_RADIUS and abs(q[1] - x[1]) <= E1_RADIUS for x, _ in t.pauli):
                cover[q].add(t.basis)
    return sorted(q for q, bs in cover.items() if not {'X', 'Z'} <= bs)


def _gext_construct(d: int, c: int, p: ci.Code, n: ci.Code, side: str, gap: int, band: dict[int, str], *, delta: int = 0,
                    lateral: str = 'neighbour', e3: bool = False, exclude: frozenset = frozenset(), limit: int = 4096,
                    lazy: bool = False) -> dict[str, Any]:
    """plan-24 G_ext construction of one mode: the grafted side of P joined to the neighbour N.
    E4: strip rows start at the first integer row beyond the graft protrusion shifted by ``delta`` (sites on data or on
    a production ancilla never become strip data), over the lateral range ``lateral`` (N's, P's regular edge row's,
    or their union); N sits ``gap`` rows beyond the strip start.  E3 (``e3``): band cells centred on a production
    ancilla are allowed as connection cells (time-shared with the production round; never centred on a graft qubit).
    Band cells follow the region rule (colouring per cell row ``band``).  E1: every boundary tile of the side gets its
    completion from ``e1_solutions`` (all solutions, beta consistent).  Returns the fixed parts and, per solution,
    the merged code with its checks (a) k = 1 / commuting and (b) ``grafted_structure``."""
    from cultiv import _packed_contract as pc
    prod_anc = set(pc.winner_ancillas(d, c))
    bc = boundary_classification(p, production_ancillas=prod_anc)[side]
    ax, sg = _OUT[side]
    lat = 1 - ax
    e = bc['edge']
    first = int(e + sg * (int(bc['max_protrusion']) + 1)) + sg * delta
    rows = [first + sg * t for t in range(gap)]
    n_edge = int(e + sg * (int(bc['max_protrusion']) + 1)) + sg * gap
    if any((q[ax] - n_edge) * sg < 0 for q in n.data):
        return {'status': 'construction_invalid', 'reason': 'neighbour not beyond the strip'}
    nl = sorted({int(q[lat]) for q in n.data if q[ax] == n_edge})
    pl = sorted({int(q[lat]) for q in p.data if _is_int(q) and q[ax] == e})
    lo, hi = {'neighbour': (nl[0], nl[-1]), 'p_edge': (pl[0], pl[-1]), 'union': (min(nl[0], pl[0]), max(nl[-1], pl[-1]))}[lateral]
    data = set(p.data) | set(n.data)

    def at(x, y):
        q = [0, 0]
        q[ax], q[lat] = x, y
        return tuple(q)
    strip, holes = set(), []
    for r in rows:
        for l in range(lo, hi + 1):
            q = at(r, l)
            if q in data or q in prod_anc or q in exclude:
                holes.append(q)
            else:
                strip.add(q)
    if any((q[ax] - n_edge) * sg >= 0 for q in strip):
        return {'status': 'construction_invalid', 'reason': 'strip reaches the neighbour'}
    sites = data | strip
    graft_data = set(map(tuple, bc['graft_data']))
    col = bulk_colouring(p)['colouring']

    def faces_strip(t):
        return any(at(q[ax] - sg, q[lat] + dl) in strip for q, _ in t.pauli for dl in (-1, 0, 1))
    n_keep = [t for t in n.tiles if not (t.measure is not None and (t.measure[ax] - n_edge) * sg < 0 and faces_strip(t))]
    n_removed = [t for t in n.tiles if t not in n_keep]
    # one tile per centre (the region rule of ``pad_grafted_once``): the cell of a P tile (kept or completed by E1)
    # or of a kept N tile is never a second (band) tile
    have_centres = {t.measure for t in list(p.tiles) + n_keep if t.measure is not None}
    band_tiles, conn = [], []
    for a in range(int(min(rows + [e, n_edge])) - 1, int(max(rows + [e, n_edge])) + 1):
        for l in range(lo - 1, hi + 1):
            corners = [at(a, l), at(a + 1, l), at(a, l + 1), at(a + 1, l + 1)]
            inside = [q for q in corners if q in sites]
            if not any(q in strip for q in inside) or len(inside) < 2:
                continue
            centre = tuple(x + .5 for x in at(a, l))
            if centre in graft_data or centre in data or centre in have_centres:
                continue
            if centre in prod_anc and not e3:
                continue
            basis = ci.colour_basis(centre[0], centre[1], band.get(a, col))
            if len(inside) >= 3:
                tile = ci.Tile(ci.pauli((q, basis) for q in inside), centre)
            else:
                x, y = inside
                # the weight-2 face rule of the native seam is stated in its work frame, whose facing boundary is X
                # (an edge across the seam -> Z); with a Z facing boundary (physical frame, no relabel) the letters
                # swap (plan-26 V1: the unswapped rule dropped every face tile of the Z-facing sides)
                face = 'Z' if x[lat] == y[lat] else 'X'
                if bc['beta'] == 'Z':
                    face = 'X' if face == 'Z' else 'Z'
                if basis != face:
                    continue
                tile = ci.Tile(ci.pauli([(x, basis), (y, basis)]), centre)
            band_tiles.append(tile)
            if centre in prod_anc:
                conn.append(tile)
    outer ={q for q in p.data if (_is_int(q) and q[ax] == e) or q in graft_data}
    boundary = [t for t in p.tiles if t.measure is not None and (t.measure[ax] - e) * sg > 0 and any(q in outer for q, _ in t.pauli)]
    p_keep = [t for t in p.tiles if t not in boundary]
    fixed = [t for t in p_keep + n_keep + band_tiles]
    fixed_nc = fixed_noncommuting({'p_keep': p_keep, 'n_keep': n_keep, 'band': band_tiles})
    d_sorted = tuple(sorted(sites))
    if lazy:
        # group classes first (plan-28 D3: the untruncated class domain, enumerated by ``e1_class_stream``; the class
        # list is materialised only up to ``limit`` for the diagnostics that index it); their beta-consistent variants
        # are expanded only for classes passing the group-level checks
        if fixed_nc['count']:
            dom = None
            e1c = {'classes': [], 'cands': [], 'spaces': [], 'prunes': {}, 'truncated': False, 'skipped': 'fixed set not commuting'}
        else:
            dom = e1_class_domain(boundary, fixed, sorted(strip))
            if not dom['solvable']:
                e1c = {'classes': [], 'cands': dom['cands'], 'spaces': dom['spaces'], 'prunes': {'E1-unsolvable': 1}, 'truncated': False,
                       'unsolvable': True, 'unsolvable_tile': dom['unsolvable_tile']}
            else:
                import itertools
                reps = [[_class_member(s_, m) for m in range(2 ** s_['dim_complement'])] if dom['total'] <= limit else []
                        for s_ in dom['spaces']]
                e1c = {'classes': [tuple(zip(range(len(boundary)), combo)) for combo in itertools.product(*reps)] if dom['total'] <= limit else [],
                       'cands': dom['cands'], 'spaces': dom['spaces'], 'prunes': {'E1-unsolvable': 0}, 'unsolvable': False,
                       'truncated': dom['total'] > limit, 'materialised': dom['total'] <= limit, 'n_classes': dom['total'],
                       'class_dims': [s_['dim_complement'] for s_ in dom['spaces']], 'variant_dims': [len(s_['fixed_span']) for s_ in dom['spaces']]}
    elif fixed_nc['count']:
        e1 = {'solutions': [], 'prunes': {}, 'truncated': False, 'skipped': 'fixed set not commuting'}
    else:
        e1 = e1_solutions(boundary, fixed, sorted(strip), data=tuple(sorted(sites)), limit=limit)

    def build_member(sol):
        completed = complete_tiles(boundary, sol)
        tiles = p_keep + n_keep + band_tiles + completed
        m = ci.Code('M', d_sorted, tuple(sorted(tiles, key=lambda t: (t.measure is None, () if t.measure is None else t.measure, t.pauli))),
                    *ci.auto_css_logicals(d_sorted, tiles), None)
        chk = ci.code_check(m)
        st = grafted_structure(p, n, m, strip=set(strip), boundary=boundary, n_removed=n_removed)
        return {'solution': sol, 'code': m, 'k': chk['k'], 'noncommuting_pairs': chk['noncommuting_pairs'],
                'structure': st, 'ok_a': chk['k'] == 1 and chk['noncommuting_pairs'] == 0,
                'extension': [{'kind': 'measured' if t.measure is not None else 'tracking', 'input': t.pauli, 'output': t.pauli, 'added': []}
                              for t in p_keep]
                + [{'kind': 'measured', 'input': boundary[i].pauli, 'output': ct.pauli, 'added': [(q, boundary[i].basis) for q in qs]}
                   for (i, qs), ct in zip(sol, completed)]}
    out = {'status': 'enumerated', 'strip': sorted(strip), 'holes': sorted(holes), 'rows': rows, 'n_edge': n_edge,
           'n_connection_cells': len(conn), 'connection_cells': [list(t.measure) for t in conn], 'n_band_tiles': len(band_tiles),
           'boundary': boundary, 'fixed': fixed, 'fixed_noncommuting': fixed_nc}
    if lazy:
        cands, spaces = e1c['cands'], e1c['spaces']
        # k of a class from the group rank alone: the fixed set commutes (checked) and every E1 completion commutes
        # with it and with the other completions, so (a) <=> k = n - rank = 1 (the same k as ``ci.code_check``)
        sp_all = ci.Space(d_sorted)
        fixed_piv: dict[int, int] = {}
        for t in fixed:
            _gf2_insert(fixed_piv, sp_all.vec(t.pauli))

        def class_k(sol):
            piv = dict(fixed_piv)
            for t in complete_tiles(boundary, sol):
                _gf2_insert(piv, sp_all.vec(t.pauli))
            return len(d_sorted) - len(piv)

        def class_commutes(sol):
            """V3: the completed tiles of a class representative commute pairwise (each commutes with the fixed set by
            E1); a representative ignores beta, so completions of different bases may share a strip qubit."""
            vs = [sp_all.vec(t.pauli) for t in complete_tiles(boundary, sol)]
            return all(sp_all.commute(vs[i], vs[j]) for i in range(len(vs)) for j in range(i))
        def class_at(idx):
            """The class of number ``idx`` (mixed radix, tile 0 most significant; the index of the materialised list)."""
            sizes = dom['sizes']
            out_, rest = [], int(idx)
            for i in range(len(sizes) - 1, -1, -1):
                out_.append((i, _class_member(spaces[i], rest % sizes[i])))
                rest //= sizes[i]
            return tuple(reversed(out_))

        def class_stream(budget=None, resume=None):
            return e1_class_stream(boundary, fixed, sorted(strip), class_k, dom=dom, budget=budget, resume=resume)

        def check_manifest_(man):
            return check_e1_manifest(boundary, fixed, sorted(strip), man, n_data=len(d_sorted))
        return dict(out, e1={k: v for k, v in e1c.items() if k not in ('classes', 'cands', 'spaces')}, classes=e1c['classes'],
                    class_k=class_k, class_commutes=class_commutes, class_solution=lambda cls: e1_class_solution(boundary, cands, cls),
                    variants=lambda cls, prunes: e1_variants(boundary, cands, spaces, cls, prunes), build_member=build_member,
                    class_at=class_at if dom is not None and dom['solvable'] else None,
                    class_stream=class_stream if dom is not None and dom['solvable'] else None,
                    check_e1_manifest=check_manifest_ if dom is not None and dom['solvable'] else None,
                    n_classes=dom['total'] if dom is not None and dom['solvable'] else 0)
    return dict(out, e1={k: v for k, v in e1.items() if k != 'solutions'}, n_solutions=len(e1['solutions']),
                members=[build_member(sol) for sol in e1['solutions']])


# ── G_ext E2 / E3: complete search over realisation schedules (plan-24 P2) ──
#
# A schedule assigns every variable a value = (gates, slot): one or two two-qubit gates inserted right after base unit
# ``slot`` (absolute; later choices never shift earlier gates).  Gates of different variables at the same slot share
# a layer (first gates in one layer, second gates in the next).  Early pruning is allowed ONLY by:
#   K1 layer conflict -- two committed gates on one qubit in one shared layer; gates are only ever added, so no
#      completion can remove the conflict;
#   K2 missing reset  -- a value whose ancilla is reused without a reset (decided by that value alone);
#   K3 closed flow    -- the backward light cone of flow f in the upper-approximation circuit (committed gates plus
#      every candidate gate of every unassigned variable) contains no candidate gate of an unassigned variable: no
#      completion can change f's exact result, so a failure prunes the subtree (the cone and the unassigned set are
#      recorded as evidence).
# Every other partial flow failure is a diagnostic only.  Acceptance is decided on complete schedules only.

ALLOWED_PRUNE_RULES = ('E1-unsolvable', 'E1-beta-conflict', 'K1', 'K2', 'K3')


def _slot_key(slot) -> tuple[int, int]:
    """A slot is an int j (sigma: right after unit j) or (j, s) (rho: sub-layer s >= 1 after unit j and its sigma
    insertions); groups run in (j, s) order, values in one group in parallel, one gate per depth layer."""
    return (slot, 0) if isinstance(slot, int) else (int(slot[0]), int(slot[1]))


def _slot_groups(variables: list, assign: dict, all_values: bool = False) -> dict[tuple, list]:
    out: dict[tuple, list] = {}
    for i, v in enumerate(variables):
        vals = [v['domain'][assign[i]]] if i in assign else (v['domain'] if all_values else [])
        for gates, slot in vals:
            out.setdefault(_slot_key(slot), []).append((i, gates))
    return out


def _sched_build(units: list, variables: list, assign: dict, records: dict | None = None) -> stim.Circuit:
    """Base units in order with the assigned insertions after their slots (TICK whenever the layer changes).
    ``records`` (when given) receives the new record index of every base measurement (key ('u', k)) and of the last
    measurement of every assigned variable (key: variable index)."""
    groups = _slot_groups(variables, assign)
    by_unit: dict[int, list] = {}
    for key in sorted(groups):
        by_unit.setdefault(key[0], []).append(key)
    circ = stim.Circuit()
    last = None

    def emit(li, name, tg, owner=None):
        nonlocal last
        if last is not None and li != last:
            circ.append('TICK')
        last = li
        circ.append(name, list(tg))
        if owner is not None and records is not None and name in ('M', 'MX', 'MY', 'MR', 'MRX'):
            records[owner] = circ.num_measurements - 1

    def insert(j):
        for key in by_unit.get(j, []):
            group = groups[key]
            for depth in range(max(len(g) for _, g in group)):
                for owner, gates in group:
                    if depth < len(gates):
                        emit(('ins', key, depth), gates[depth][0], gates[depth][1], owner)
    for j, (li, name, tg, k) in enumerate(units):
        if name == 'MPP':
            if last is not None and li != last:
                circ.append('TICK')
            last = li
            pts = []
            for q, b in tg:
                if pts:
                    pts.append(stim.target_combiner())
                pts.append({'X': stim.target_x, 'Y': stim.target_y, 'Z': stim.target_z}[b](q))
            circ.append('MPP', pts)
        else:
            emit(li, name, tg)
        if k is not None and records is not None:
            records[('u', k)] = circ.num_measurements - 1
        insert(j)
    circ.append('TICK')
    return circ


def _sched_k1(variables: list, assign: dict) -> bool:
    """True when two assigned insertions share a qubit in one shared layer (same slot, same depth)."""
    used: dict[tuple, set] = {}
    for i, a in assign.items():
        gates, slot = variables[i]['domain'][a]
        for depth, (_, tg) in enumerate(gates):
            key = (_slot_key(slot), depth)
            s = used.setdefault(key, set())
            if s & set(tg):
                return True
            s |= set(tg)
    return False


def _sched_cone(units: list, variables: list, assign: dict, flow: dict) -> dict[str, Any]:
    """Backward light cone of ``flow`` in the upper-approximation circuit; ``open`` = a candidate gate of an
    unassigned variable touches it (so the flow is not yet decided)."""
    cone = {q for q in range(len(flow['end'])) if flow['end'][q]}
    recs = set(flow['records'])
    groups = _slot_groups(variables, assign, all_values=True)
    by_unit: dict[int, list] = {}
    for key in sorted(groups, reverse=True):
        by_unit.setdefault(key[0], []).append(key)
    touching: set[int] = set()
    for j in range(len(units) - 1, -1, -1):
        # the insertion groups after unit j (latest sub-layer first); inside a group the gates are closed to a fixpoint
        # (an upper approximation independent of their depth order)
        for key in by_unit.get(j, []):
            grown = True
            while grown:
                grown = False
                for i, gates in groups[key]:
                    for _, tg in gates:
                        if cone & set(tg):
                            if not set(tg) <= cone:
                                cone |= set(tg)
                                grown = True
                            if i not in assign:
                                touching.add(i)
        li, name, tg, rec = units[j]
        qs = [q for q, _ in tg] if name == 'MPP' else list(tg)
        if rec is not None and rec in recs:
            cone |= set(qs)
        if len(qs) == 2 and rec is None and cone & set(qs):
            cone |= set(qs)
    return {'open': bool(touching), 'touching': sorted(touching), 'cone_size': len(cone)}


def layer_conflicts(circ: stim.Circuit) -> int:
    """Qubit uses beyond one per TICK layer (the D2 condition every accepted schedule must meet; K1 prunes exactly the
    partial schedules that already violate it)."""
    n, used = 0, set()
    for inst in circ.flattened():
        if inst.name == 'TICK':
            used = set()
            continue
        if inst.name in ('QUBIT_COORDS', 'DETECTOR', 'OBSERVABLE_INCLUDE', 'SHIFT_COORDS'):
            continue
        for t in inst.targets_copy():
            if t.is_combiner or t.is_measurement_record_target:
                continue
            if t.value in used:
                n += 1
            used.add(t.value)
    return n


def _flow_holds(circ: stim.Circuit, flow: dict, nq: int) -> bool:
    from cultiv._construction import _exact_flow as ef
    n = max(nq, circ.num_qubits)
    st, en = flow['start'], flow['end']
    return ef.exact_flow(circ, _pad_ps(st, n), _pad_ps(en, n), list(flow['records']))['holds']


def _pad_ps(p: stim.PauliString, n: int) -> stim.PauliString:
    if len(p) >= n:
        return p
    out = stim.PauliString(n)
    for i in range(len(p)):
        if p[i]:
            out[i] = 'IXYZ'[p[i]]
    return out if p.sign == 1 else -out


def schedule_search(units: list, variables: list, flows: list, accept, *, nq: int, budget: int = 10000, prune: bool = True,
                    diagnostics: bool = True, first: bool = False, resume: dict | None = None) -> dict[str, Any]:
    """Complete search over the schedules of ``variables`` (deterministic order) with the closed pruning rules K1 / K2 /
    K3 only.  ``accept(circuit)`` decides a complete schedule (exact signed / non-destructive flows and the round-wide
    D2 check).  Returns the accepted schedules (assignment, circuit digest; duplicate digests removed) and the
    manifest: domain sizes, prunes per rule with their pruned-subtree sizes and K3 evidence, diagnostics, leaves,
    coverage (evaluated leaves + pruned subtree sizes must equal the product of the domain sizes) and 'truncated'.
    ``resume`` (a truncated manifest of the same space, review F36): every stored prune / leaf / acceptance is kept and
    the depth-first search continues at its ``resume_prefix`` (the first unexplored branch); the ancestors on that path
    were already decided and are not re-counted, so a truncated-then-resumed search ends with the same evidence and
    coverage digest as a single run."""
    sizes = [len(v['domain']) for v in variables]
    total = 1
    for s_ in sizes:
        total *= s_
    man: dict[str, Any] = {'domain_sizes': sizes, 'total': total, 'prunes': {r: 0 for r in ('K1', 'K2', 'K3')}, 'pruned_weight': 0,
                           'k3_evidence': [], 'pruned': [], 'leaf_assignments': [], 'diagnostics': 0, 'leaves': 0, 'accepted': 0,
                           'accepted_leaves': [], 'truncated': False, 'nodes': 0, 'resume_prefix': None, 'stopped_at_first': False,
                           'accepted_records': [], 'resumed_from': None, 'nodes_total': 0}
    accepted: dict[str, dict] = {}
    start: list | None = None
    if resume is not None:
        if list(resume.get('domain_sizes') or []) != sizes or not resume.get('truncated') or resume.get('resume_prefix') is None:
            raise ValueError('resume manifest does not belong to this (truncated) schedule space')
        for k in ('prunes', 'pruned_weight', 'k3_evidence', 'pruned', 'leaf_assignments', 'diagnostics', 'leaves', 'accepted_leaves'):
            man[k] = json.loads(json.dumps(resume[k]))
        man['nodes_total'] = int(resume.get('nodes_total') or resume.get('nodes') or 0)
        for a_ in resume.get('accepted_records') or []:
            accepted[a_['digest']] = {'assignment': {int(k): int(v) for k, v in a_['assignment'].items()}, 'digest': a_['digest']}
        start = [int(x) for x in resume['resume_prefix']]
        man['resumed_from'] = list(start)

    def rec(i: int, assign: dict, path: bool = False) -> None:
        if man['truncated'] or man['stopped_at_first']:
            return
        if path and i < len(start):
            # an ancestor of the resume point: already decided in the earlier run; only the branches from the resume
            # point on are explored
            for a in range(start[i], sizes[i]):
                rec(i + 1, {**assign, i: a}, a == start[i])
            return
        man['nodes'] += 1
        if man['nodes'] > budget:
            man['truncated'] = True
            man['resume_prefix'] = [assign[j] for j in range(i)]      # the first unexplored branch (resume point)
            return
        prefix = [assign[j] for j in range(i)]
        if prune and assign:
            # every prune is stored in full (rule, prefix, flow) so that ``check_manifest`` re-derives it and recomputes
            # the coverage from the evidence alone (review F36)
            if _sched_k1(variables, assign):
                man['prunes']['K1'] += 1
                man['pruned_weight'] += _rest_weight(sizes, i)
                man['pruned'].append({'rule': 'K1', 'prefix': prefix})
                return
            if _sched_k2(units, variables, assign, i - 1):
                man['prunes']['K2'] += 1
                man['pruned_weight'] += _rest_weight(sizes, i)
                man['pruned'].append({'rule': 'K2', 'prefix': prefix})
                return
            circ = None
            for f in flows:
                cone = _sched_cone(units, variables, assign, f)
                if cone['open']:
                    continue
                circ = circ or _sched_build(units, variables, assign)
                if not _flow_holds(circ, f, nq):
                    man['prunes']['K3'] += 1
                    man['pruned_weight'] += _rest_weight(sizes, i)
                    man['pruned'].append({'rule': 'K3', 'prefix': prefix, 'flow': f['name']})
                    man['k3_evidence'].append({'flow': f['name'], 'assigned': dict(assign), 'unassigned': list(range(i, len(variables))),
                                               'cone_size': cone['cone_size']})
                    return
        if diagnostics and assign and i < len(variables):
            circ = _sched_build(units, variables, assign)
            man['diagnostics'] += sum(1 for f in flows if not _flow_holds(circ, f, nq))
        if i == len(variables):
            man['leaves'] += 1
            man['leaf_assignments'].append(prefix)
            circ = _sched_build(units, variables, assign)
            if accept(circ, dict(assign)):
                dg = ci._sha(str(circ))
                man['accepted_leaves'].append(prefix)
                if dg not in accepted:
                    accepted[dg] = {'assignment': dict(assign), 'digest': dg}
                if first:
                    # adoption needs one accepted schedule; the rest of the space is left unexplored (never used as a
                    # failure or coverage claim)
                    man['stopped_at_first'] = True
            return
        for a in range(sizes[i]):
            rec(i + 1, {**assign, i: a})
    rec(0, {}, start is not None)
    man['nodes_total'] += man['nodes']
    man['accepted'] = len(accepted)
    man['accepted_digests'] = sorted(accepted)
    man['accepted_records'] = [{'assignment': {str(k): v for k, v in a_['assignment'].items()}, 'digest': dg} for dg, a_ in accepted.items()]
    man['coverage_ok'] = (not man['truncated']) and (not man['stopped_at_first']) and man['leaves'] + man['pruned_weight'] == total
    man['coverage_digest'] = _coverage_digest(sizes, man['pruned'], man['leaf_assignments'], sorted(accepted))
    return {'accepted': list(accepted.values()), 'manifest': man}


def _rest_weight(sizes: list, i: int) -> int:
    w = 1
    for s_ in sizes[i:]:
        w *= s_
    return w


def _coverage_digest(sizes: list, pruned: list, leaves: list, accepted_digests: list) -> str:
    return ci._sha(str((list(sizes), sorted((p['rule'], tuple(p['prefix']), p.get('flow')) for p in pruned),
                        sorted(tuple(x) for x in leaves), sorted(accepted_digests))))


def _sched_k2(units: list, variables: list, assign: dict, i: int) -> bool:
    """K2 (reuse without reset; decided by the value of variable i alone): a rho value that re-uses a production
    ancilla after its last operation in the base round was a measurement, without a reset of its own before its first
    gate.  Sigma values are CX only, and every other rho value on the same (chosen) ancilla ends with its own measurement,
    so in every completion the last operation on the ancilla before this cell is a measurement: the cell's outcome is
    not its tile parity alone and its signed measure flow fails whatever is chosen later.  The ancilla is the one the
    value measures (rho ancilla choice).  The toy marker 'NORESET' (a rho value whose stated reset position is absent)
    is the same condition."""
    v = variables[i]
    gates, slot = v['domain'][assign[i]]
    if any(g[0] == 'NORESET' for g in gates):
        return True
    if v.get('kind') != 'rho':
        return False
    a = gates[-1][1][0] if gates and gates[-1][0] in ('M', 'MX') else v['ancilla']
    if gates and gates[0][0] in ('R', 'RX'):
        return False
    last = None
    for j in range(min(_slot_key(slot)[0], len(units) - 1), -1, -1):
        qs = [q for q, _ in units[j][2]] if units[j][1] == 'MPP' else list(units[j][2])
        if a in qs:
            last = units[j][1]
            break
    return last in ('M', 'MX', 'MY', 'MPP')


def check_manifest(units: list, variables: list, flows: list, manifest: dict, *, nq: int, claimed_status: str) -> list[str]:
    """Legality of a stored search manifest: only the closed rules prune, every K3 record is re-derived (the cone of
    its flow under its assignment must touch no unassigned variable's candidate gate, and the flow must fail), the
    coverage adds up, and 'finite_family_failure' is claimed only with full coverage, no truncation and 0 accepted."""
    probs = []
    sizes = [len(v['domain']) for v in variables]                   # the ACTUAL domains, never the stored sizes
    if list(manifest.get('domain_sizes') or []) != sizes:
        probs.append(f'stored domain sizes {manifest.get("domain_sizes")} differ from the actual domains {sizes}')
    total = _rest_weight(sizes, 0)
    for r, k in (manifest.get('prunes') or {}).items():
        if r not in ALLOWED_PRUNE_RULES and k:
            probs.append(f'prune rule {r} is not in the closed list')
    pruned = manifest.get('pruned')
    leaves = [tuple(x) for x in manifest.get('leaf_assignments') or []]
    if pruned is None:
        probs.append('prune evidence missing (coverage cannot be recomputed)')
        pruned = []
    by_rule: dict[str, int] = {}
    weight = 0
    for p in pruned:
        r, pre = p.get('rule'), list(p.get('prefix') or [])
        by_rule[r] = by_rule.get(r, 0) + 1
        if r not in ALLOWED_PRUNE_RULES:
            probs.append(f'prune rule {r} is not in the closed list')
            continue
        if not pre or len(pre) > len(sizes) or any(not 0 <= a < s_ for a, s_ in zip(pre, sizes)):
            probs.append(f'{r} prune with an invalid prefix {pre}')
            continue
        assign = dict(enumerate(pre))
        weight += _rest_weight(sizes, len(pre))
        if r == 'K1' and not _sched_k1(variables, assign):
            probs.append(f'K1 prune of {pre} without a layer conflict')
        elif r == 'K2' and not _sched_k2(units, variables, assign, len(pre) - 1):
            probs.append(f'K2 prune of {pre} without a missing reset')
        elif r == 'K3':
            f = next((x for x in flows if x['name'] == p.get('flow')), None)
            if f is None:
                probs.append(f'K3 evidence for an unknown flow {p.get("flow")}')
                continue
            cone = _sched_cone(units, variables, assign, f)
            if cone['open']:
                probs.append(f'K3 prune of {f["name"]} while unassigned variables {cone["touching"]} touch its light cone')
            elif _flow_holds(_sched_build(units, variables, assign), f, nq):
                probs.append(f'K3 prune of {f["name"]} although the closed flow holds')
    for r, k in (manifest.get('prunes') or {}).items():
        if k != by_rule.get(r, 0):
            probs.append(f'{r}: {k} prunes stated, {by_rule.get(r, 0)} evidenced')
    if weight != manifest.get('pruned_weight', 0):
        probs.append('pruned weight does not match the evidence')
    # the pruned prefixes and the leaves must be pairwise disjoint branches (prefix-free) and the leaves complete
    pres = sorted({tuple(p['prefix']) for p in pruned if p.get('prefix')})
    if len(pres) != len(pruned) or len(set(leaves)) != len(leaves):
        probs.append('duplicate pruned branch or leaf')
    if any(len(x) != len(sizes) for x in leaves):
        probs.append('incomplete leaf assignment')
    # review F36: every leaf value inside its actual domain; a leaf equal to a full-length pruned prefix overlaps it
    if any(len(x) == len(sizes) and any(not 0 <= int(a) < s_ for a, s_ in zip(x, sizes)) for x in leaves):
        probs.append('leaf assignment outside the actual domains')
    pset = set(pres)
    for x in pres:
        if any(x[:k] in pset for k in range(1, len(x))):
            probs.append(f'branch {list(x)} lies inside a pruned branch')
            break
    for x in leaves:
        if any(x[:k] in pset for k in range(1, len(x) + 1)):
            probs.append(f'leaf {list(x)} lies inside (or equals) a pruned branch')
            break
    if len(leaves) != manifest.get('leaves', 0):
        probs.append('leaf count does not match the stored leaves')
    covered = weight + len(leaves)
    partial = manifest.get('truncated') or manifest.get('stopped_at_first')
    if manifest.get('stopped_at_first') and (claimed_status != 'accepted' or not manifest.get('accepted_leaves')):
        probs.append('search stopped at an acceptance that is not claimed / not evidenced')
    if not partial and covered != total:
        probs.append('coverage does not add up to the schedule space')
    if manifest.get('coverage_digest') != _coverage_digest(sizes, pruned, leaves, manifest.get('accepted_digests') or []):
        probs.append('coverage digest does not match the evidence')
    if claimed_status == 'finite_family_failure' and (manifest.get('truncated') or manifest.get('accepted') or
                                                      manifest.get('accepted_leaves') or covered != total):
        probs.append('finite_family_failure claimed without full coverage / with accepted schedules')
    return probs


def e1_check_solution(boundary: list, fixed: list, strip: list, sol: tuple, *, radius: int = E1_RADIUS) -> list[str]:
    """Independent check of one E1 solution: beta consistency (no strip qubit used by tiles of different bases), the
    completion radius, strip membership, and the full commutation of the completed tiles with the fixed tiles and
    with each other."""
    probs, used = [], {}
    strip_s = set(strip)
    for i, qs in sol:
        t = boundary[i]
        for q in qs:
            if q not in strip_s:
                probs.append(f'tile {i}: {q} is not a strip qubit')
            if not any(abs(q[0] - x[0]) <= radius and abs(q[1] - x[1]) <= radius for x, _ in t.pauli):
                probs.append(f'tile {i}: {q} beyond the completion radius')
            if used.get(q, t.basis) != t.basis:
                probs.append(f'beta conflict on {q}')
            used[q] = t.basis
    if probs:
        return probs
    allq = sorted({q for t in boundary + fixed for q, _ in t.pauli} | strip_s)
    sp = ci.Space(tuple(allq))
    vs = [sp.vec(t.pauli) for t in complete_tiles(boundary, sol)]
    fv = [sp.vec(t.pauli) for t in fixed]
    if not (all(sp.commute(a, b) for a in vs for b in fv) and all(sp.commute(a, b) for a in vs for b in vs)):
        probs.append('completed tiles do not commute')
    return probs


def gext_member_problems(strip: list, connection_cells: list, *, data: set, production_ancillas: set, graft_data: set) -> list[str]:
    """E3 / E4 legality of a member: no strip site on a data qubit or a production ancilla (a delta = -1 strip must use
    only the empty integer sites), no connection cell centred on a graft data qubit."""
    probs = []
    bad = [q for q in strip if q in data or q in production_ancillas]
    if bad:
        probs.append(f'{len(bad)} strip site(s) on data / production ancillas (e.g. {list(bad[0])})')
    badc = [c_ for c_ in connection_cells if tuple(c_) in graft_data]
    if badc:
        probs.append(f'{len(badc)} connection cell(s) centred on graft data')
    return probs


def complete_tiles(boundary: list, solution: tuple) -> list:
    out = []
    for i, qs in solution:
        t = boundary[i]
        out.append(ci.Tile(ci.pauli(list(t.pauli) + [(q, t.basis) for q in qs]), t.measure))
    return out


def e1_oracle(boundary: list, fixed: list, strip: list, *, radius: int = E1_RADIUS) -> set:
    """Toy oracle: every beta in {X, Z, unused}^Q and every y with beta(q) = b_t, decided by the FULL commutation
    check of the completed tiles with the fixed tiles and with each other (no linearity assumed).  Returns the set of
    solutions in the ``e1_solutions`` format."""
    import itertools
    allq = sorted({q for t in boundary + fixed for q, _ in t.pauli} | set(strip))
    sp = ci.Space(tuple(allq))
    cands = [[s for s in sorted(strip) if any(abs(s[0] - q[0]) <= radius and abs(s[1] - q[1]) <= radius for q, _ in t.pauli)]
             for t in boundary]
    Q = sorted({q for c_ in cands for q in c_})
    out = set()
    fvecs = [sp.vec(t.pauli) for t in fixed]
    for beta in itertools.product(('X', 'Z', None), repeat=len(Q)):
        bq = dict(zip(Q, beta))
        pairs = [(i, q) for i, t in enumerate(boundary) for q in cands[i] if bq[q] == t.basis]
        for mask in range(2 ** len(pairs)):
            chosen = [pairs[j] for j in range(len(pairs)) if (mask >> j) & 1]
            sol = tuple((i, tuple(sorted(q for ii, q in chosen if ii == i))) for i in range(len(boundary)))
            tiles = complete_tiles(boundary, sol)
            vecs = [sp.vec(t.pauli) for t in tiles]
            if all(sp.commute(v, f) for v in vecs for f in fvecs) and all(sp.commute(a, b) for a in vecs for b in vecs):
                out.add(sol)
    return out


def corner_table(d: int, c: int) -> dict[str, Any]:
    from cultiv import _packed_contract as pc
    from cultiv._construction import _surface_finish as sf
    w = pc.winner_code(d, c)
    s_act = sf.actual_input_code(d, c)
    chk_w = ci.code_check(w)
    chk = ci.code_check(s_act)
    t = side_table(s_act)
    # the measured tiles alone may leave gauge freedom (k_W > 1, e.g. d5); the signed extra generators (tracking
    # only, never measured) complete S_act to k = 1: G_pad must keep them in its signed span
    t['w_c'] = {'name': w.name, 'n_data': len(w.data), 'n_tiles': len(w.tiles), 'k_measured_only': chk_w['k'],
                'k_s_act': chk['k'], 'noncommuting_pairs': chk['noncommuting_pairs'], 'rect': list(w.rect) if w.rect else None}
    t['n_signed_extra'] = len(s_act.tiles) - len(w.tiles)
    if chk['k'] != 1 or chk['noncommuting_pairs']:
        t['problems'].append(f'S_act d{d} c{c}: k {chk["k"]}, {chk["noncommuting_pairs"]} non-commuting pairs')
    if t['n_signed_extra'] != len(t['tracking_only']):
        t['problems'].append('tracking-only tiles differ from the signed extra generators')
    return t
