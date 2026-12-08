"""Stage-1 candidate normalisation channels and per-cell candidate validation (plan-09 R3, R8, R9).

Every channel starts from the winner's own post-Escape code W_c at its own corner (the original
grafted Escape is never changed or moved) and ends on the common output P*(E).  Language: stages
M (MPP of CSS products; single-qubit measurements are weight-1 products) and R (fresh resets).

Families (plan-04 R3, kept by plan-09)
--------------------------------------
* ``REG(base, order, width, rho_sigma)``: positions to reset = target data that are not base data
  (classes (d)/(b)); positions to measure out = base data that are not target data (class (c),
  containing (a)).  Layer of a position = ceil(Chebyshev distance to the winner's tip in (u, v)).
  Windows: one layer (``width=1``) or all layers (``width=all``), ascending (``tip_first``) or
  descending (``tip_last``).  Per window: R(rho) on its reset positions, M(sigma) on its removal
  positions, then every target tile not in the base that is ready (its changed positions processed
  and its centre layer processed).  rho/sigma in {nb, Z, X}: (nb,nb), (Z,Z), (X,X), (Z,X), (X,Z); nb =
  type of the nearest side of the target rectangle (ties L, B, R, T).
* ``GROW(schedule)``: new data of the grown rectangle reset in the basis of the side they extend
  (the crossing logical's basis; ``opposite`` = negative control); corners: ``sim`` nb rule,
  ``seq`` the first processed side (L, T, R, B).  ``sim``: all resets then all new tiles; ``seq``:
  per side resets then the tiles of the cumulative rectangle code.
* ``GROW_deferred(schedule)``: from W15, new positions that are W data or W ancillas are deferred;
  only target tiles supported on (data(W) ∩ data(T15)) ∪ reset positions are measured; the result
  W_grown is completed by ``REG(W_grown -> P_c(E))``.
* ``BR(direction, schedule, odd_rule)`` (colouring A) / ``BR_B`` (colouring B): perimeter slots
  numbered clockwise from the BL corner, four cuts at the corners with alternating arc types;
  exchanged -> standard by moving every cut to the next (CW) or previous (CCW) corner, 2 slots per
  step (an odd distance moves 1 slot once at the first or last step), ``sync`` or ``seq`` (cut 0..3).
  Every step measures the new configuration (``rect_code`` run construction; a violation makes the
  variant invalid).
* ``DIRECT(C -> P*)``: one stage measuring every P* tile not in C.

Paths and counts: c0: A1 = REG(W15)->GROW (40), A2 = GROW_deferred->REG(W_grown) (40) = 80; c1: A1 x
{BR before GROW (8), BR after GROW (8), DIRECT} + A2 x {BR after (8), DIRECT} = 1040; c2/c3:
(A1|A2) x {DIRECT, BR_B (8) -> DIRECT} = 720.  h2/h3, alpha and gamma are not paths.

Membership: ``A`` (only REG/GROW/GROW_deferred), ``D`` (BR or a boundary-only DIRECT), ``D_bulk``
(BR_B or a bulk-changing DIRECT); recomputed by regenerating the declared path id and comparing the
stage list exactly (same stages, operators, order).  Membership is a family label only, never a
no-transfer argument.
"""

from __future__ import annotations

import copy
import functools
import itertools
import math
from typing import Any, Iterable, Sequence

from cultiv import _ic_packing as geo
from cultiv import _packed_contract as pc
from cultiv import _stage1_artifacts as sa
from cultiv._construction import _common_interface as ci
from cultiv._construction import _packed_certification as cert

ORDERS = ('tip_first', 'tip_last')
WIDTHS = ('1', 'all')
RHO_SIGMA = (('nb', 'nb'), ('Z', 'Z'), ('X', 'X'), ('Z', 'X'), ('X', 'Z'))
REG_VARIANTS = tuple((o, w, rs) for o in ORDERS for w in WIDTHS for rs in RHO_SIGMA)
GROW_SCHEDULES = ('sim', 'seq')
BR_VARIANTS = tuple(itertools.product(('CW', 'CCW'), ('sync', 'seq'), ('first', 'last')))
SIDE_ORDER_NB = ('L', 'B', 'R', 'T')
GROW_SIDE_ORDER = ('L', 'T', 'R', 'B')
EXPECTED_PATH_COUNTS = {0: 80, 1: 1040, 2: 720, 3: 720}
MEMBERSHIPS = ('A', 'D', 'D_bulk', 'alpha_comparison', 'none')


# ── helpers ───────────────────────────────────────────────────────────────

def tip_uv(c: int) -> tuple[float, float]:
    return geo.uv(geo.corner_tip(c, pc.pp.DSURFACE))


def layer(c: int, q: tuple) -> int:
    tu, tv = tip_uv(c)
    return int(math.ceil(max(abs(q[0] - tu), abs(q[1] - tv)) - 1e-9))


def nearest_side(q: tuple, rect: tuple[int, int, int, int]) -> str:
    u0, u1, v0, v1 = rect
    d = {'L': abs(q[0] - u0), 'B': abs(q[1] - v0), 'R': abs(q[0] - u1), 'T': abs(q[1] - v1)}
    best = min(d.values())
    return next(s for s in SIDE_ORDER_NB if d[s] == best)


def nb_basis(q: tuple, rect: tuple[int, int, int, int], side_type: str) -> str:
    return ci.SIDE_TYPES[side_type][nearest_side(q, rect)]


def code_type(code: ci.Code) -> tuple[str, str]:
    typ = pc.pp.classify_type(((t.measure, t.basis, len(t.pauli)) for t in code.tiles), code.rect)
    return typ['colouring'], typ['side_type']


def _sorted_tiles(tiles: Iterable[ci.Tile]) -> tuple:
    return tuple(sorted(tiles, key=lambda t: (str(t.measure), t.pauli)))


def make_code(name: str, data: Iterable[Any], tiles: Iterable[ci.Tile], ref: ci.Code, rect=None) -> ci.Code:
    return ci.Code(name, tuple(sorted(set(data))), _sorted_tiles(tiles), ref.logical_x, ref.logical_z,
                   rect if rect is not None else ref.rect)


def _seg(name: str, variant: Any, steps: list[dict[str, Any]], c_from: ci.Code, c_to: ci.Code,
         **extra) -> dict[str, Any]:
    return {'segment': name, 'variant': variant, 'steps': steps, 'from': c_from, 'to': c_to, **extra}


def _tile_order(paulis: Iterable[tuple]) -> list[tuple]:
    return sorted(set(paulis), key=lambda p: (ci.p_basis(p) != 'Z', p))


# ── REG ───────────────────────────────────────────────────────────────────

def reg(base: ci.Code, base_anc: Iterable[tuple], target: ci.Code, c: int, variant: tuple,
        name: str = 'REG') -> dict[str, Any]:
    order, width, (rho, sigma) = variant
    _, side_t = code_type(target)
    rect = target.rect
    bd, td = set(base.data), set(target.data)
    resets = sorted(td - bd)
    removes = sorted(bd - td)
    base_tiles = {t.pauli for t in base.tiles}
    new_tiles = [t for t in target.tiles if t.pauli not in base_tiles]
    changed = set(resets) | set(removes)
    lay = {q: layer(c, q) for q in changed}
    layers = sorted(set(lay.values()) | {layer(c, t.measure) for t in new_tiles})
    if order == 'tip_last':
        layers = layers[::-1]
    windows = [layers] if width == 'all' else [[x] for x in layers]
    rb = lambda q: nb_basis(q, rect, side_t) if rho == 'nb' else rho
    sb = lambda q: nb_basis(q, rect, side_t) if sigma == 'nb' else sigma
    done_pos: set = set()
    done_layers: set = set()
    measured: list[ci.Tile] = []
    pending = list(new_tiles)
    steps = []
    base_anc = set(base_anc)
    tile_anc = {t.pauli: t.measure for t in base.tiles}
    for w in windows:
        stages = []
        rs = [q for q in resets if lay[q] in w]
        ms = [q for q in removes if lay[q] in w]
        if rs:
            stages.append(ci.stage_r([(q, rb(q)) for q in rs]))
        if ms:
            stages.append(ci.stage_m([ci.pauli([(q, sb(q))]) for q in ms]))
        done_pos |= set(rs) | set(ms)
        done_layers |= set(w)
        ready = [t for t in pending if (t.support & changed) <= done_pos and layer(c, t.measure) in done_layers
                 and (t.measure not in bd or t.measure in done_pos)]
        if ready:
            stages.append(ci.stage_m(_tile_order(t.pauli for t in ready)))
            measured += ready
            pending = [t for t in pending if t not in ready]
        if not stages:
            continue
        keep = []
        mvecs = [t.pauli for t in measured]
        mset = set(mvecs)
        centres = {t.measure for t in measured}
        for t in base.tiles:
            if t.pauli in mset:
                continue
            if t.support & done_pos or tile_anc.get(t.pauli) in done_pos or t.measure in centres:
                continue
            if any(not _commute(t.pauli, m) for m in mvecs):
                continue
            keep.append(t)
        data = (bd | {q for q in resets if q in done_pos}) - {q for q in removes if q in done_pos}
        code = make_code(f'{name}:{len(steps)}', data, keep + measured, target, rect)
        steps.append({'label': f'{name}:w{",".join(map(str, w))}', 'stages': stages, 'code': code})
    if pending:
        raise ci.ToolError(f'REG left {len(pending)} target tiles unmeasured')
    steps[-1]['code'] = target
    return _seg(name, variant, steps, base, target, resets=resets, removes=removes)


def _commute(a: tuple, b: tuple) -> bool:
    da = dict(a)
    n = 0
    for q, pb in b:
        pa = da.get(q)
        if pa is not None and pa != pb:
            n += 1
    return n % 2 == 0


# ── GROW ──────────────────────────────────────────────────────────────────

def _side_of_new(q: tuple, rect: tuple[int, int, int, int]) -> list[str]:
    u0, u1, v0, v1 = rect
    out = []
    if q[0] < u0:
        out.append('L')
    if q[0] > u1:
        out.append('R')
    if q[1] < v0:
        out.append('B')
    if q[1] > v1:
        out.append('T')
    return out


def grow_bases(base_rect, target: ci.Code, schedule: str, side_t: str, opposite: bool = False) -> dict[tuple, str]:
    new = sorted(set(target.data) - {(u, v) for u in range(base_rect[0], base_rect[1] + 1)
                                     for v in range(base_rect[2], base_rect[3] + 1)})
    out = {}
    for q in new:
        sides = _side_of_new(q, base_rect)
        if schedule == 'seq':
            s = next(x for x in GROW_SIDE_ORDER if x in sides)
        else:
            d = {'L': base_rect[0] - q[0], 'B': base_rect[2] - q[1], 'R': q[0] - base_rect[1], 'T': q[1] - base_rect[3]}
            cand = [x for x in sides]
            best = min(d[x] for x in cand)
            s = next(x for x in SIDE_ORDER_NB if x in cand and d[x] == best)
        b = ci.SIDE_TYPES[side_t][s]
        out[q] = ({'X': 'Z', 'Z': 'X'}[b] if opposite else b, s)
    return out


def grow(base: ci.Code, target: ci.Code, schedule: str, *, opposite: bool = False, name: str = 'GROW') -> dict[str, Any]:
    col, side_t = code_type(target)
    br = base.rect
    bases = grow_bases(br, target, schedule, side_t, opposite)
    tr = target.rect
    base_tiles = {t.pauli for t in base.tiles}
    steps = []
    if schedule == 'sim':
        stages = [ci.stage_r([(q, b) for q, (b, _) in sorted(bases.items())]),
                  ci.stage_m(_tile_order(t.pauli for t in target.tiles if t.pauli not in base_tiles))]
        steps.append({'label': f'{name}:sim', 'stages': stages, 'code': target})
    else:
        cur = list(br)
        prev = base
        for s in GROW_SIDE_ORDER:
            qs = sorted(q for q, (_, side) in bases.items() if side == s)
            if not qs:
                continue
            if s == 'L':
                cur[0] = tr[0]
            elif s == 'R':
                cur[1] = tr[1]
            elif s == 'B':
                cur[2] = tr[2]
            else:
                cur[3] = tr[3]
            code = ci.rect_code(*cur, col, side_t, name=f'{name}:{s}')
            pt = {t.pauli for t in prev.tiles}
            stages = [ci.stage_r([(q, bases[q][0]) for q in qs]),
                      ci.stage_m(_tile_order(t.pauli for t in code.tiles if t.pauli not in pt))]
            steps.append({'label': f'{name}:{s}', 'stages': stages, 'code': code})
            prev = code
        if prev.tile_paulis != target.tile_paulis:
            raise ci.ToolError('GROW seq did not reach the target')
        steps[-1]['code'] = target
    return _seg(name, schedule + ('/opposite' if opposite else ''), steps, base, target,
                resets=sorted(bases), reset_bases={str(k): v[0] for k, v in bases.items()})


def grow_deferred(w: ci.Code, w_anc: Iterable[tuple], target: ci.Code, schedule: str) -> dict[str, Any]:
    """W15 -> W_grown(E): defer new positions that are W data/ancillas; measure only clean tiles."""
    col, side_t = code_type(target)
    sq = pc.SQUARE
    bases = grow_bases(sq, target, schedule, side_t)
    wd = set(w.data)
    wa = set(w_anc)
    t15 = {(u, v) for u in range(sq[0], sq[1] + 1) for v in range(sq[2], sq[3] + 1)}
    deferred = {q for q in bases if q in wd or q in wa}
    w_tiles = {t.pauli for t in w.tiles}
    extra_anc = wa - {t.measure for t in w.tiles}     # superdense partners / grafted-region ancillas
    while True:
        # only reset new positions that a measurable target tile actually uses (fixpoint); a target
        # tile may take over the centre of a W boundary tile it replaces, never a W data/ancilla site
        new_ok = {q: b for q, b in bases.items() if q not in deferred}
        allowed = (wd & t15) | set(new_ok)
        cand = [t for t in target.tiles if t.pauli not in w_tiles and t.support <= allowed
                and t.measure not in wd and t.measure not in extra_anc]
        used = set().union(*(t.support for t in cand)) if cand else set()
        idle = {q for q in new_ok if q not in used}
        if not idle:
            break
        deferred |= idle
    deferred = sorted(deferred)
    steps = []
    if schedule == 'sim':
        groups = [('sim', sorted(new_ok))]
    else:
        groups = [(s, sorted(q for q, (_, side) in new_ok.items() if side == s)) for s in GROW_SIDE_ORDER]
        groups = [g for g in groups if g[1]]
    measured: list[ci.Tile] = []
    reset_done: set = set()
    old = wd & t15
    for label, qs in groups:
        stages = [ci.stage_r([(q, new_ok[q][0]) for q in qs])]
        reset_done |= set(qs)
        ts = [t for t in cand if t not in measured and t.support - old <= reset_done]
        if ts:
            stages.append(ci.stage_m(_tile_order(t.pauli for t in ts)))
        measured += ts
        centres = {m.measure for m in measured}
        keep = [t for t in w.tiles if all(_commute(t.pauli, m.pauli) for m in measured)
                and t.pauli not in {m.pauli for m in measured} and t.measure not in centres]
        code = make_code(f'W_grown:{label}', wd | reset_done, keep + measured, w, None)
        steps.append({'label': f'GROW_deferred:{label}', 'stages': stages, 'code': code})
    w_grown = steps[-1]['code']
    logs = cert.tracked_logicals(w, [st for s in steps for st in s['stages']], monitored=w_grown)
    if logs is None:
        raise ci.ToolError('GROW_deferred lost the logical (no valid W_grown representative)')
    w_grown = ci.Code('W_grown', w_grown.data, w_grown.tiles, logs[0], logs[1], target.rect)
    steps[-1]['code'] = w_grown
    return _seg('GROW_deferred', schedule, steps, w, w_grown, deferred=deferred, resets=sorted(new_ok),
                reset_bases={str(k): v[0] for k, v in new_ok.items()})


# ── BR / DIRECT ───────────────────────────────────────────────────────────

def _perimeter(rect: tuple[int, int, int, int]) -> tuple[list, list[str], dict[str, int]]:
    slots = ci.side_slots(*rect)
    flat, side_of = [], []
    for s in ci.SIDES:
        for sl in slots[s]:
            flat.append(sl)
            side_of.append(s)
    lens = {s: len(slots[s]) for s in ci.SIDES}
    return flat, side_of, lens


def _spec_from_cuts(rect, cuts: list[int], types: list[str]) -> dict[str, list[str]]:
    """Arc j (type types[j]) covers the slots from cut j (inclusive) clockwise to cut j+1."""
    flat, side_of, lens = _perimeter(rect)
    p = len(flat)
    arc: list[str | None] = [None] * p
    lengths = [cuts[1] - cuts[0], cuts[2] - cuts[1], cuts[3] - cuts[2], cuts[0] + p - cuts[3]]
    if any(x < 0 for x in lengths) or sum(lengths) != p:
        raise ci.ToolError(f'BR cuts crossed: {cuts}')
    for j in range(4):
        for k in range(lengths[j]):
            arc[(cuts[j] + k) % p] = types[j]
    spec: dict[str, list[str]] = {s: [] for s in ci.SIDES}
    for k in range(p):
        spec[side_of[k]].append(arc[k])
    return spec


def br_codes(rect, colouring: str, variant: tuple) -> list[dict[str, Any]]:
    """Cut schedule exchanged -> standard; returns per-step {'cuts', 'spec'} (step 0 = start)."""
    direction, schedule, odd = variant
    _, _, lens = _perimeter(rect)
    start = [0, lens['L'], lens['L'] + lens['T'], lens['L'] + lens['T'] + lens['R']]
    types = ['X', 'Z', 'X', 'Z']          # exchanged: L X, T Z, R X, B Z
    sign = 1 if direction == 'CW' else -1
    dist = [start[(j + 1) % 4] - start[j] if direction == 'CW' else
            start[j] - start[(j - 1) % 4] for j in range(4)]
    dist = [d % sum(lens.values()) for d in dist]

    def moves(d: int) -> list[int]:
        if d % 2 == 0:
            return [2] * (d // 2)
        return ([1] + [2] * (d // 2)) if odd == 'first' else ([2] * (d // 2) + [1])

    mv = [moves(d) for d in dist]
    cur = list(start)
    out = [{'cuts': list(cur)}]
    if schedule == 'sync':
        for t in range(max(len(m) for m in mv)):
            for j in range(4):
                if t < len(mv[j]):
                    cur[j] += sign * mv[j][t]
            out.append({'cuts': list(cur)})
    else:
        for j in range(4):
            for m in mv[j]:
                cur[j] += sign * m
                out.append({'cuts': list(cur)})
    for row in out:
        # arcs keep their types; arc j runs from cut j to cut j+1 (clockwise)
        row['spec'] = _spec_from_cuts(rect, row['cuts'], types)
    return out


def br(base: ci.Code, colouring: str, variant: tuple, name: str = 'BR') -> dict[str, Any]:
    rect = base.rect
    rows = br_codes(rect, colouring, variant)
    target = ci.rect_code(*rect, colouring, 'standard', name=f'{name}:end')
    steps = []
    prev = base
    invalid = None
    for t, row in enumerate(rows[1:], 1):
        try:
            code = ci.rect_code(*rect, colouring, boundary=row['spec'], name=f'{name}:t{t}')
        except ci.RunConstructionError as ex:
            invalid = {'step': t, 'violation': str(ex)}
            break
        code = ci.Code(code.name, code.data, code.tiles, base.logical_x, base.logical_z, rect)
        pt = prev.tile_paulis
        new = [p for p in (x.pauli for x in code.tiles) if p not in pt]
        if new:
            steps.append({'label': f'{name}:t{t}', 'stages': [ci.stage_m(_tile_order(new))], 'code': code})
        prev = code
    if invalid is None and prev.tile_paulis != target.tile_paulis:
        invalid = {'step': len(rows) - 1, 'violation': 'end configuration differs from (colouring, standard)'}
    if invalid is None:
        steps[-1]['code'] = target
    return _seg(name, variant, steps, base, target, invalid=invalid, cuts=[r['cuts'] for r in rows])


def direct(base: ci.Code, target: ci.Code, name: str = 'DIRECT') -> dict[str, Any]:
    pt = base.tile_paulis
    stages = [ci.stage_m(_tile_order(t.pauli for t in target.tiles if t.pauli not in pt))]
    return _seg(name, None, [{'label': name, 'stages': stages, 'code': target}], base, target)


# ── paths ─────────────────────────────────────────────────────────────────

def tails(c: int) -> tuple[list, list]:
    """(tails after A1, tails after A2) as path-id components."""
    if c == 0:
        return [('none',)], [('none',)]
    if c == 1:
        brs = [('BR_before',) + v for v in BR_VARIANTS] + [('BR_after',) + v for v in BR_VARIANTS] + [('DIRECT',)]
        return brs, [('BR_after',) + v for v in BR_VARIANTS] + [('DIRECT',)]
    t = [('DIRECT',)] + [('BR_B',) + v for v in BR_VARIANTS]
    return t, list(t)


def path_ids(c: int) -> list[tuple]:
    t1, t2 = tails(c)
    out = []
    for rv in REG_VARIANTS:
        for gs in GROW_SCHEDULES:
            for t in t1:
                out.append(('A1', rv, gs, t))
    for gs in GROW_SCHEDULES:
        for rv in REG_VARIANTS:
            for t in t2:
                out.append(('A2', rv, gs, t))
    return out


class Cell:
    """Codes and cached segments of one (dcolor, envelope, corner) cell."""

    def __init__(self, d: int, env: str, c: int):
        self.d, self.env, self.c = d, env, c
        self.w = pc.winner_code(d, c)
        self.w_anc = pc.winner_ancillas(d, c)
        self.col, self.side = pc.corner_type(c)
        self.t15 = pc.t15(c)
        self.pce = pc.pc_env(env, c)
        self.pstar = pc.pstar(env)
        self.rect_e = pc.rect_of(pc.ENVELOPES[env])
        self.t15_std = ci.rect_code(*pc.SQUARE, self.col, 'standard', name='T15_std')
        self.pe_std = ci.rect_code(*self.rect_e, self.col, 'standard', name='P_std(E)')

    @functools.lru_cache(maxsize=None)
    def segment(self, key: tuple) -> dict[str, Any]:
        kind = key[0]
        if kind == 'REG_W15':
            return reg(self.w, self.w_anc, self.t15, self.c, key[1], name='REG')
        if kind == 'GROW':
            base = self.t15 if key[2] == 'from_T15' else self.t15_std
            target = self.pce if key[2] == 'from_T15' else self.pstar
            return grow(base, target, key[1], opposite=len(key) > 3 and key[3] == 'opposite')
        if kind == 'GROW_deferred':
            return grow_deferred(self.w, self.w_anc, self.pce, key[1])
        if kind == 'REG_Wgrown':
            wg = self.segment(('GROW_deferred', key[2]))['to']
            return reg(wg, self.w_anc, self.pce, self.c, key[1], name='REG_g')
        if kind == 'BR_T15':
            return br(self.t15, self.col, key[1], name='BR')
        if kind == 'BR_PE':
            return br(self.pce, self.col, key[1], name='BR')
        if kind == 'BR_B':
            return br(self.pce, self.col, key[1], name='BR_B')
        if kind == 'DIRECT':
            return direct(self.pce if key[1] == 'P_c' else self.pe_std, self.pstar)
        raise ValueError(key)

    def path_segments(self, pid: tuple) -> list[tuple]:
        a, rv, gs, t = pid
        segs: list[tuple] = []
        if a == 'A1':
            segs.append(('REG_W15', rv))
            if t[0] == 'BR_before':
                segs.append(('BR_T15', t[1:]))
                segs.append(('GROW', gs, 'from_T15_std'))
            else:
                segs.append(('GROW', gs, 'from_T15'))
        else:
            segs.append(('GROW_deferred', gs))
            segs.append(('REG_Wgrown', rv, gs))
        if t[0] == 'BR_after':
            segs.append(('BR_PE', t[1:]))
        elif t[0] == 'DIRECT':
            segs.append(('DIRECT', 'P_c'))
        elif t[0] == 'BR_B':
            segs.append(('BR_B', t[1:]))
            segs.append(('DIRECT', 'P_std'))
        return segs

    def path_stages(self, pid: tuple) -> list[dict[str, Any]]:
        return [st for key in self.path_segments(pid) for step in self.segment(key)['steps'] for st in step['stages']]

    def path_steps(self, pid: tuple) -> list[dict[str, Any]]:
        return [step for key in self.path_segments(pid) for step in self.segment(key)['steps']]

    def path_schedule(self, pid: tuple) -> dict[str, Any]:
        """S_cand of a path (plan-12 R3): every step's R/M stages then r_mid/r_end explicit tile rounds.
        It equals the concatenation of the segments' S_cand (r_mid = r_end), which is checked."""
        stages = cert.scand_from_steps(self.path_steps(pid))
        joined = [st for key in self.path_segments(pid) for st in cert.scand_from_steps(self.segment(key)['steps'])]
        meta = cert.schedule_meta(stages)
        if cert.schedule_meta(joined) != meta:
            raise ci.ToolError('path S_cand differs from the concatenated segment S_cand')
        return {'stages': stages, 'meta': meta}

    def path_membership(self, pid: tuple) -> str:
        t = pid[3]
        if t[0] == 'none':
            return 'A'
        if t[0] in ('BR_before', 'BR_after'):
            return 'D'
        if t[0] == 'BR_B':
            return 'D_bulk'
        if t[0] == 'DIRECT':
            base = self.pce
            bulk_changed = any(len(x.pauli) == 4 and x.pauli not in base.tile_paulis for x in self.pstar.tiles)
            return 'D_bulk' if bulk_changed else 'D'
        return 'none'


def stage_signature(stages: Sequence[dict[str, Any]]) -> list:
    return [ci.stage_json(s) for s in stages]


def membership(cell: Cell, pid: tuple, stages: Sequence[dict[str, Any]]) -> str:
    """Regenerate the declared path id and compare the stage lists exactly."""
    try:
        regen = cell.path_stages(pid)
    except (ValueError, ci.ToolError):
        return 'none'
    if stage_signature(regen) != stage_signature(stages):
        return 'none'
    return cell.path_membership(pid)


def stages_sha(stages: Sequence[dict[str, Any]]) -> str:
    return pc.sha(stage_signature(stages))


def pid_str(pid: tuple) -> str:
    a, (o, w, (r, s)), gs, t = pid
    return f'{a}|REG:{o},{w},{r}{s}|GROW:{gs}|' + ','.join(t)


def pid_parse(s: str) -> tuple:
    a, regp, growp, tail = s.split('|')
    o, w, rs = regp[4:].split(',')
    rho, sigma = (rs[:2], rs[2:]) if rs.startswith('nb') else (rs[0], rs[1:])
    t = tuple(tail.split(','))
    return (a, (o, w, (rho, sigma)), growp[5:], t)


# ── per-cell candidate validation (R2, R4–R6, R9) ─────────────────────────

TECHNICAL_PRIORITY = ('tool_failure', 'not_evaluated:input_contract', 'fail:R4', 'fail:R5', 'fail:R6', 'fail:R14',
                      'fail:R15', 'fail:R2', 'fail:Pa', 'not_determined', 'pass')
CELL_STATUSES = ('candidate_validated', 'candidate_failed_within_family', 'unresolved', 'unresolved:input_contract')
ADOPTION = {'A': 'not_adopted_pending_certification', 'D': 'pending_user', 'D_bulk': 'pending_user',
            'alpha_comparison': 'pending_user'}


def seg_scand(seg: dict[str, Any]) -> list[dict[str, Any]]:
    return cert.scand_from_steps(seg['steps'])


def window_record(rec: dict[str, Any]) -> dict[str, Any]:
    """JSON evidence of an analysed window (circuit objects dropped; m3 evidence kept)."""
    out = {k: v for k, v in rec.items() if k not in ('terminal_group',)}
    tg = rec.get('terminal_group')
    if tg is not None:
        out['R5_terminal'] = tg
    return out


def p3_static(c_prev: ci.Code, stages: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """(p3): every qubit outside data(c_prev) used by the operation list is reset before its first use."""
    inside = set(c_prev.data)
    seen: set = set()
    viol = []
    for i, st in enumerate(stages):
        if st['type'] == 'R':
            for q, _ in st['resets']:
                seen.add(q)
            continue
        for q in ci.stage_support(st):
            if q not in inside and q not in seen:
                viol.append({'stage': i, 'qubit': ci.qj(q)})
                seen.add(q)
    return {'ok': not viol, 'violations': viol[:5], 'n_violations': len(viol)}


def p2_state(st: cert.CssState, c_prev: ci.Code) -> dict[str, Any]:
    """(p2) at a segment start (signs ignored): the actual tracked group restricted to data(c_prev) + R
    equals <tiles(c_prev), X_R X_prev, Z_R Z_prev> and the state is a product across that cut (no
    cross generators: rank(S) = rank(S|inside) + rank(S|outside) in each CSS sector)."""
    exp = [t.pauli for t in c_prev.tiles] + [cert.ref_pauli('X', c_prev.logical_x), cert.ref_pauli('Z', c_prev.logical_z)]
    all_in = all(st.in_group(p) for p in exp)
    inside = st.mask(c_prev.data) | st.protected
    ok = all_in
    ranks = {}
    for b in 'XZ':
        masks = [row[0] for row in st.gens[b].values()]
        r_all = ci.gf2_rank(masks)
        r_in, _ = cert._restricted_rank(masks, inside)
        r_out, _ = cert._restricted_rank(masks, ~inside & ((1 << len(st.qubits)) - 1))
        r_exp = ci.gf2_rank(st.pmask(p)[1] for p in exp if ci.p_basis(p) == b)
        ranks[b] = {'S': r_all, 'inside': r_in, 'outside': r_out, 'expected': r_exp}
        ok = ok and r_in == r_exp and r_all == r_in + r_out
    return {'ok': ok, 'expected_in_group': all_in, 'ranks': ranks}


def unit_key(unit: Sequence[tuple]) -> str:
    return '+'.join(json_key(k) for k in unit)


def path_units(cell: Cell, pid: tuple) -> list[tuple]:
    """Window units of a path: consecutive segments, merged across a boundary code with k != 1 (the
    Choi harness needs a k = 1 input; e.g. W_grown of GROW_deferred keeps deferred gauge positions)."""
    units: list[list[tuple]] = []
    for k in cell.path_segments(pid):
        seg = cell.segment(k)
        if units and not seg.get('invalid') and not _k1(seg['from']):
            units[-1].append(k)
        else:
            units.append([k])
    return [tuple(u) for u in units]


PARALLEL_WORKERS = 8               # spawned worker processes for per-unit / per-path evaluations
_WORKER_CELLS: dict[tuple, 'Cell'] = {}


def _worker_cell(d: int, env: str, c: int) -> 'Cell':
    """Cell of a spawned worker process (lives only as long as that worker's pool)."""
    if (d, env, c) not in _WORKER_CELLS:
        _WORKER_CELLS[(d, env, c)] = Cell(d, env, c)
    return _WORKER_CELLS[(d, env, c)]


def _segment_record_job(job: tuple) -> dict[str, Any]:
    d, env, c, unit, b = job
    return segment_record(_worker_cell(d, env, c), unit, b)


def _opp_row_job(job: tuple) -> dict[str, Any]:
    d, env, c, pid = job
    return _opp_row(_worker_cell(d, env, c), pid)


def _slice_job(job: tuple) -> list[dict[str, Any]]:
    d, env, c, unit = job
    return _unit_slices(_worker_cell(d, env, c), unit)


def unit_map(cell: Cell) -> dict[str, tuple]:
    """unit_key -> window unit over every path of the cell (built once per Cell object)."""
    um = getattr(cell, '_unit_map', None)
    if um is None:
        um = {}
        for pid in path_ids(cell.c):
            for u in path_units(cell, pid):
                um.setdefault(unit_key(u), u)
        cell._unit_map = um
    return um


def deep_check_job(job: tuple) -> list[str]:
    """Independent recomputation of one stored evidence item (verifier, plan-16 review F1/F3):
    ('m3_segment', d, env, c, unit_key, m3_evidence) and ('m3_path', d, env, c, path_id, m3_evidence) re-check
    the absent-flow certificate rows and the signed present flows against the actual window circuit;
    ('opp', d, env, c, path_id, evidence) recomputes the path's OPP evidence on its S_cand and compares
    every field.  Returns the problems (empty = verified)."""
    kind, d, env, c, ref, ev = job
    try:
        cell = _worker_cell(d, env, c)
        if kind == 'm3_segment':
            unit = unit_map(cell).get(ref)
            if unit is None:
                return [f'segment {ref} is not a window unit of the cell']
            segs = [cell.segment(k) for k in unit]
            stages = [st for s in segs for st in seg_scand(s)]
            built = cert.run_window(segs[0]['from'], stages, segs[-1]['to'], noise=None)
            return cert.verify_m3_evidence(built, ev)
        if kind == 'm3_path':
            built = cert.run_window(cell.w, cell.path_schedule(pid_parse(ref))['stages'], cell.pstar, noise=None)
            return cert.verify_m3_evidence(built, ev)
        if kind == 'opp':
            return cert.verify_opp_evidence(cell.w, ev, stages=cell.path_schedule(pid_parse(ref))['stages'],
                                            c_out=cell.pstar)
        return [f'unknown deep check {kind!r}']
    except Exception as ex:  # a recomputation that cannot run is a verification problem, never a pass
        return [f'recomputation raised {type(ex).__name__}: {str(ex)[:200]}']


def escape_output_job(job: tuple) -> dict[str, Any]:
    from cultiv._construction import _packed_realisation as pr
    d, c = job
    return pr.escape_output_record(d, c)


def output_contract_job(job: tuple) -> dict[str, Any]:
    env, d = job
    return pc.output_contract(env, d)


def parallel_map(fn, jobs: Sequence[tuple]) -> list[Any]:
    """``[fn(j) for j in jobs]`` evaluated in fresh spawned processes (results in job order).  Every
    job is a deterministic function of its arguments and the sources; nothing is cached across calls."""
    import concurrent.futures
    import multiprocessing
    import os
    n = min(PARALLEL_WORKERS, os.cpu_count() or 1, len(jobs))
    if n <= 1:
        return [fn(j) for j in jobs]
    chunk = max(1, len(jobs) // (4 * n))
    with concurrent.futures.ProcessPoolExecutor(max_workers=n, mp_context=multiprocessing.get_context('spawn')) as ex:
        return list(ex.map(fn, jobs, chunksize=chunk))


_K1_CACHE: dict[tuple, bool] = {}


def _k1(code: ci.Code) -> bool:
    key = (code.name, code.data, tuple(t.pauli for t in code.tiles))
    if key not in _K1_CACHE:
        _K1_CACHE[key] = ci.code_check(code)['k'] == 1
    return _K1_CACHE[key]


def segment_record(cell: Cell, unit: Sequence[tuple], b: dict[str, int]) -> dict[str, Any]:
    """Window of one unit (one segment, or segments merged across a k != 1 boundary) on its S_cand:
    G_tool, C/S(R) classification, G_lp, G_obs, d_win; (p3) static."""
    rec: dict[str, Any] = {'key': unit_key(unit), 'segments': [json_key(k) for k in unit]}
    try:
        segs = [cell.segment(k) for k in unit]
    except ci.ToolError as ex:
        rec.update(status='tool_failure', reason=str(ex)[:300])
        return rec
    rec['variant'] = [s['variant'] if not isinstance(s['variant'], tuple) else list(s['variant']) for s in segs]
    bad = next((s for s in segs if s.get('invalid')), None)
    if bad is not None:
        rec.update(status='invalid', reason='construction_invalid', invalid=bad['invalid'])
        return rec
    c_from, c_to = segs[0]['from'], segs[-1]['to']
    stages = [st for s in segs for st in seg_scand(s)]
    rec['n_steps'] = sum(len(s['steps']) for s in segs)
    rec['schedule'] = cert.schedule_meta(stages)
    rec['resets'] = sum(len(st['resets']) for st in stages if st['type'] == 'R')
    rec['p3'] = p3_static(c_from, stages)
    try:
        built = cert.run_window(c_from, stages, c_to)
    except (ci.ToolError, cert.ToolMismatch) as ex:
        rec.update(status='tool_failure', reason=str(ex)[:300])
        return rec
    rec.update(window_record(cert.analyse_window(built, b, verify=False)))
    return rec


def role_timeline(cell: Cell, steps: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Declared roles per step: data = code data, ancilla = tile centres; a role change data <->
    ancilla needs an M (data out) or an R (data in) in that step; every position inside E."""
    env_sites = pc.pp.envelope_sites(pc.ENVELOPES[cell.env])
    viol = []
    prev_data = set(cell.w.data)
    prev_anc = set(cell.w_anc)
    for si, s in enumerate(steps):
        code = s['code']
        data = set(code.data)
        anc = {t.measure for t in code.tiles if t.measure is not None}
        resets = {q for st in s['stages'] if st['type'] == 'R' for q, _ in st['resets']}
        singles = {p[0][0] for st in s['stages'] if st['type'] == 'M' for p in st['paulis'] if len(p) == 1}
        both = data & anc
        if both:
            viol.append({'step': si, 'kind': 'data_and_ancilla', 'n': len(both), 'example': sorted(both)[:3]})
        became_data = (data - prev_data)
        if became_data - resets:
            viol.append({'step': si, 'kind': 'data_without_reset', 'n': len(became_data - resets),
                         'example': sorted(became_data - resets)[:3]})
        became_anc = (anc & prev_data) - singles - (prev_data - data)
        if became_anc:
            viol.append({'step': si, 'kind': 'ancilla_on_live_data', 'n': len(became_anc),
                         'example': sorted(became_anc)[:3]})
        outside = {q for q in data | anc if (float(q[0]), float(q[1])) not in env_sites}
        if outside:
            viol.append({'step': si, 'kind': 'outside_E', 'n': len(outside), 'example': sorted(outside)[:3]})
        prev_data, prev_anc = data, anc
    return {'violations': viol, 'n_violations': len(viol)}


def input_contract_cell(d: int, env: str, c: int, r2: dict[str, Any]) -> dict[str, Any]:
    """A cell whose actual Escape output violates the k = 1 contract (plan-12 R2): no path is classified."""
    cell = Cell(d, env, c)
    pids = path_ids(c)
    rows = [{'id': pid_str(pid), 'segments': [json_key(k) for k in cell.path_segments(pid)],
             'membership': cell.path_membership(pid), 'technical': 'not_evaluated:input_contract',
             'transfer_cert': cert.TRANSFER_CERT, 'adoption': ADOPTION.get(cell.path_membership(pid), 'pending_user'),
             'overall_goal': 'not_achieved'} for pid in pids]
    return {'cell': {'dcolor': d, 'envelope': env, 'corner': c, 'winner_type': list(pc.corner_type(c))},
            'input_contract': 'violated', 'R2': r2, 'paths': rows, 'path_count': len(rows), 'b': None,
            'cell_status': {'status': 'unresolved:input_contract',
                            'technical_counts': {'not_evaluated:input_contract': len(rows)},
                            'reason': 'actual Escape output does not satisfy k_tile = 1 and S_act = S_tile; '
                                      'contract amendment pending the user decision',
                            'scope': 'within the approved candidate family only; not a general impossibility',
                            'transfer_cert': cert.TRANSFER_CERT, 'adoption': 'none', 'overall_goal': 'not_achieved'},
            'transfer_cert': cert.TRANSFER_CERT, 'overall_goal': 'not_achieved',
            'integration': 'final', 'integration_path': 'input_contract_not_applicable',
            'integration_reason': INTEGRATION_REASON_INPUT_CONTRACT, 'integrated_best_generation_id': None}


INTEGRATION_REASON_INPUT_CONTRACT = ('R2: k_tile/S_act contract violated; no path evaluated; '
                                     'best evidence not applicable')


def _prefix_state(cell: Cell, keys: tuple, ctx: dict[str, Any]) -> cert.CssState:
    """Ideal tracker after the harness preparation of W_c and the S_cand of the given segment prefix."""
    cache = ctx['prefix']
    if keys in cache:
        return cache[keys]
    if not keys:
        st = cert.CssState(cert._qubit_order(_cell_qubits(cell), [cert.REF]), protected=[cert.REF])
        for p in cert._tile_paulis(cell.w):
            st.measure(p)
        st.measure(cert.ref_pauli('X', cell.w.logical_x))
        st.measure(cert.ref_pauli('Z', cell.w.logical_z))
    else:
        st = _prefix_state(cell, keys[:-1], ctx).copy()
        for k in keys[-1]:
            for stg in seg_scand(cell.segment(k)):
                st.run_stage(stg)
    cache[keys] = st
    return st


def propagation(cell: Cell, sk: Sequence[tuple], segs: dict[tuple, dict[str, Any]], b: dict[str, int],
                ctx: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Segment -> path propagation (plan-12 R6, plan-14 multi): every candidate unit (information_loss,
    or a verified below-baseline witness on a G_lp/G_obs window) before the first invalid / tool-failed
    unit is screened with (p1) G_tool, (p2) the actual group at its start and (p3) reset-before-first-use.
    Returns (all propagating items, segment_screen of the candidates that do not propagate)."""
    from cultiv import _stage1_artifacts as sa
    items: list[dict[str, Any]] = []
    screen: list[dict[str, Any]] = []
    for i, k in enumerate(sk):
        r = segs[k]
        if r.get('status') not in ('ok', 'fail_R4') or sa.window_record_errors(r, 'segment'):
            break
        loss = r.get('classification') == 'information_loss'
        if not (loss or sa._r6_ok(r, b)):
            continue
        p2 = p2_state(_prefix_state(cell, tuple(sk[:i]), ctx), cell.segment(k[0])['from'])
        p3 = r['p3']
        if p2['ok'] and p3['ok']:
            ev = {'source': 'segment_propagation', 'segment': r['key'], 'p1': True, 'p2': p2, 'p3': p3}
            if loss:
                items.append(dict(ev, technical='fail:R4', classification='information_loss', C=r['C'], S_R=r['S_R'],
                                  m3_certificates=_certificates(r)))
            else:
                items.append(dict(ev, technical='fail:R6', below_baseline=r['below_baseline'],
                                  d_win={o: {kk: r['d_win'][o].get(kk) for kk in ('status', 'value', 'witness_verified',
                                                                                   'witness')} for o in 'XZ'}))
        else:
            screen.append({'segment': r['key'], 'kind': 'information_loss' if loss else 'R6_witness',
                           'p2_ok': bool(p2['ok']), 'p3_ok': bool(p3['ok'])})
    return items, screen


def _certificates(win: dict[str, Any]) -> dict[str, Any]:
    ev = win.get('G_tool', {}).get('vi_C_S_R', {}).get('m3_evidence', {})
    return {k: v.get('certificate') for k, v in ev.items() if v.get('exists') is False}


def required_full_checks(cell: Cell, rows: list[dict[str, Any]], segs_by_key: dict[str, Any], b: dict[str, int],
                         seg_errs: dict[str, Any]) -> dict[str, Any]:
    """Full checks of the paths without any segment-level evidence (window first, then everything), per class
    in ``order_key`` order.  Elapsed time never skips a required check: a path is skipped only when it has
    segment evidence (or evidence errors) or follows the first passing path of its class."""
    checked: dict[str, Any] = {}
    for cls in sorted({r['membership'] for r in rows}):
        selected = None
        for r in sorted((r for r in rows if r['membership'] == cls), key=order_key):
            pre = sa.derive_row(r, segs_by_key, None, b, None, seg_errs=seg_errs)
            if pre['evidence_errors'] or any(it['source'] in ('segment_construction', 'segment_propagation')
                                             for it in pre['evidence']):
                continue
            if selected is not None:
                r['full_checks_skipped'] = 'full checks not run after the first passing path'
                continue
            chk = full_checks(cell, pid_parse(r['id']), b, stage='window')
            if chk['verdict'] == 'pass':
                chk = full_checks(cell, pid_parse(r['id']), b, stage='all', window=chk)
            checked[r['id']] = chk
            if sa.derive_row(r, segs_by_key, chk, b, lambda r=r: path_ctx(cell, pid_parse(r['id'])),
                             seg_errs=seg_errs)['technical'] == 'pass':
                selected = r['id']
    return checked


def evaluate_cell(d: int, env: str, c: int, *, r2: dict[str, Any] | None = None) -> dict[str, Any]:
    """plan-12 R9: per-path technical verdicts from evidence (priority order TECHNICAL_PRIORITY)."""
    import time
    t0 = time.time()
    if r2 is not None and not r2.get('contract_evaluable'):
        return input_contract_cell(d, env, c, r2)
    cell = Cell(d, env, c)
    wck = ci.code_check(cell.w)
    if wck['k'] != 1:
        raise ci.ToolError('static k != 1 cell reached the path evaluation')
    bd = ci.code_distances(cell.w, brute=False, stim_cross=True)
    b = {'X': bd['X']['value'], 'Z': bd['Z']['value']}
    base_stages = cert.scand_from_steps([{'stages': [], 'code': cell.w}])
    base = cert.analyse_window(cert.run_window(cell.w, base_stages, cell.w), b, verify=True)
    out: dict[str, Any] = {
        'cell': {'dcolor': d, 'envelope': env, 'corner': c, 'winner_type': list(pc.corner_type(c))},
        'input_contract': 'satisfied', 'R2': r2,
        'baseline': {'b': b, 'b_source': 'exact static distance of W_c (graphlike BFS, witness re-verified, Stim)',
                     'W_c_k': wck['k'], 'W_c_rank': wck['rank'], 'W_c_n': wck['n'],
                     'W_c_static': {k: {kk: bd[k].get(kk) for kk in ('status', 'value', 'graphlike', 'stim_graphlike')}
                                    for k in 'XZ'},
                     'baseline_window': {o: {kk: base.get('d_win', {}).get(o, {}).get(kk)
                                             for kk in ('status', 'value', 'witness_verified')} for o in 'XZ'},
                     'criterion': 'd_win(X_L) >= b_Z and d_win(Z_L) >= b_X (M2 window, not circuit-level)'},
    }
    if base.get('protection') != 'protected' or base.get('margin') != 0:
        raise cert.ToolMismatch(f'baseline window differs from the static distances {b}')
    pids = path_ids(c)
    if len(pids) != EXPECTED_PATH_COUNTS[c]:
        raise ci.ToolError(f'path count {len(pids)} != {EXPECTED_PATH_COUNTS[c]}')
    keys: dict[tuple, None] = {}
    units: dict[tuple, None] = {}
    for pid in pids:
        for k in cell.path_segments(pid):
            keys[k] = None
        for u in path_units(cell, pid):
            units[u] = None
    cell.seg_keys = list(keys)
    unit_list = list(units)
    segs = dict(zip(unit_list, parallel_map(_segment_record_job, [(d, env, c, u, b) for u in unit_list])))
    out['segments'] = {unit_key(u): v for u, v in segs.items()}
    out['timing'] = {'segments_s': round(time.time() - t0, 1)}
    t1 = time.time()
    category_c = set(cell.w.data) - set(cell.pstar.data)
    pa_cache: dict[frozenset, dict] = {}
    ctx: dict[str, Any] = {'prefix': {}}
    rows = []
    for pid in pids:
        sk = path_units(cell, pid)
        srecs = [segs[u] for u in sk]
        row: dict[str, Any] = {'id': pid_str(pid), 'segments': [unit_key(u) for u in sk],
                               'membership': cell.path_membership(pid), 'n_steps': sum(r.get('n_steps', 0) for r in srecs)}
        invalid = [r for r in srecs if r.get('status') == 'invalid']
        tool = [r for r in srecs if r.get('status') == 'tool_failure']
        if not invalid:
            sched = cell.path_schedule(pid)
            row['schedule'] = sched['meta']
            sets = cert.derive_sets(cell.w.data, sched['stages'])
            g = frozenset(sets['Q0'] - sets['K'])
            if g not in pa_cache:
                pa_cache[g] = cert.erasure_correctable(cell.w, g)
            corr = pa_cache[g]
            row['Pa'] = {'G_size': len(g), 'G_in_category_c': g <= category_c,
                         'erasure_correctable': corr['correctable'], 'multi_qubit_U': sets['multi_qubit_U'],
                         'pa': corr['correctable'] and g <= category_c and not sets['multi_qubit_U']}
            row['new_activations'] = len(sets['T_R'])
            row['roles'] = role_timeline(cell, cell.path_steps(pid))['n_violations']
        margins = [r.get('margin') for r in srecs if r.get('margin') is not None]
        row['segment_margin_min'] = min(margins) if margins and len(margins) == len(srecs) else None
        row['propagation'], row['segment_screen'] = propagation(cell, sk, segs, b, ctx)
        row['transfer_cert'] = cert.TRANSFER_CERT
        row['adoption'] = ADOPTION.get(row['membership'], 'pending_user')
        row['overall_goal'] = 'not_achieved'
        rows.append(row)
    out['timing']['paths_s'] = round(time.time() - t1, 1)
    out['paths'] = rows
    out['path_count'] = len(rows)
    out['b'] = b
    t2 = time.time()
    segs_by_key = out['segments']
    seg_errs = {k: sa.window_record_errors(s, 'segment') for k, s in segs_by_key.items()}
    checked = required_full_checks(cell, rows, segs_by_key, b, seg_errs)
    # the full window of every class best path (plan-14 F2), whatever its segment evidence
    best_ids = [r['id'] for r in class_best(rows).values() if r['id'] not in checked and 'schedule' in r]
    for pid_s, chk in zip(best_ids, parallel_map(_full_checks_job, [(d, env, c, p, b, 'window', None) for p in best_ids])):
        checked[pid_s] = chk
    for r in rows:
        r.update(sa.derive_row(r, segs_by_key, checked.get(r['id']), b,
                               lambda r=r: path_ctx(cell, pid_parse(r['id'])), seg_errs=seg_errs))
    out['full_checks'] = {k: checked[k] for k in sorted(checked)}
    out['timing']['full_checks_s'] = round(time.time() - t2, 1)
    out['classes'] = class_summary(rows)
    out['cell_status'] = cell_status(rows, out['classes'])
    out['transfer_cert'] = cert.TRANSFER_CERT
    out['overall_goal'] = 'not_achieved'
    out.update(integration='pending_best', integration_path=None, integrated_best_generation_id=None)
    return out


def path_ctx(cell: Cell, pid: tuple) -> dict[str, Any]:
    """S_cand, its schedule meta, the centre map, the envelope sites and the winner input data of a path
    (shared by the generator and the verifier)."""
    from cultiv._construction import _packed_realisation as pr
    sched = cell.path_schedule(pid)
    return {'stages': sched['stages'], 'meta': sched['meta'], 'centres': pr.centre_map(path_codes(cell, pid)),
            'env_sites': pc.pp.envelope_sites(pc.ENVELOPES[cell.env]), 'initial_live_data': cell.w.data}


def _full_checks_job(job: tuple) -> dict[str, Any]:
    d, env, c, pid_s, b, stage, window = job
    return full_checks(_worker_cell(d, env, c), pid_parse(pid_s), b, stage=stage, window=window)


def class_best(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per membership class the best path: the first path in order_key order whose segments are all
    constructible (it has an S_cand); ordered[0] if none is."""
    out = {}
    for cls in sorted({r['membership'] for r in rows}):
        ordered = sorted((r for r in rows if r['membership'] == cls), key=order_key)
        out[cls] = next((r for r in ordered if 'schedule' in r), ordered[0])
    return out


def class_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Per membership class: best path (``class_best``), counts, the best path's verdict and the first
    passing path in order."""
    out = {}
    bests = class_best(rows)
    for cls in sorted(bests):
        ordered = sorted((r for r in rows if r['membership'] == cls), key=order_key)
        best = bests[cls]
        out[cls] = {'n_paths': len(ordered), 'best_path': best['id'], 'best_technical': best['technical'],
                    'technical_counts': dict(sorted(_count(r['technical'] for r in ordered).items())),
                    'selected_pass': next((r['id'] for r in ordered if r['technical'] == 'pass'), None)}
    return out


def full_checks(cell: Cell, pid: tuple, b: dict[str, int], *, stage: str,
                window: dict[str, Any] | None = None) -> dict[str, Any]:
    """Full-window G_tool/G_lp/G_obs/d_win + R5 on the path S_cand (stage 'window'); then R14, R15, R10,
    R3 schedule comparison and slice diagnostics (stage 'all').  Every consumer reports its schedule."""
    from cultiv._construction import _packed_realisation as pr
    pctx = path_ctx(cell, pid)
    S, meta, centres, env_sites = pctx['stages'], pctx['meta'], pctx['centres'], pctx['env_sites']
    out: dict[str, Any] = {'path': pid_str(pid), 'path_schedule': meta, 'stage': stage}
    if window is not None and 'window' in window:
        out['window'] = window['window']
    else:
        try:
            built = cert.run_window(cell.w, S, cell.pstar)
            out['window'] = window_record(cert.analyse_window(built, b, verify=True))
        except (ci.ToolError, cert.ToolMismatch) as ex:
            out['window'] = {'status': 'tool_failure', 'reason': str(ex)[:300]}
    w = out['window']
    if stage == 'all' and w.get('status') in ('ok', 'fail_R4'):
        cls = w['classification']
        try:
            out['R14'] = pr.r14_full(cell.w, S, cell.pstar, centres, env_sites, classification=cls)
        except (ci.ToolError, ValueError) as ex:
            out['R14'] = {'ok': False, 'status': 'tool_failure', 'reason': str(ex)[:300]}
        try:
            out['R15'] = pr.junction_checks(cell.d, cell.env, cell.c, S, cell.pstar, centres, classification=cls)
            if out['R15'].get('status') is None:
                out['R15']['flows'] = pr.junction_flows(cell.d, cell.env, cell.c, S, cell.pstar, centres,
                                                        classification=cls)
                out['R15']['schedule'] = cert.schedule_meta(S)
        except (ci.ToolError, ValueError, cert.ToolMismatch) as ex:
            out['R15'] = {'ok': False, 'status': 'tool_failure', 'reason': str(ex)[:300]}
        out['R10'] = pc.activation_ledger(cell.d, cell.env, cell.c, S, centres)
        consumers = {'R4_R6_window': w.get('schedule'), 'R14': out['R14'].get('schedule')}
        if cls == 'identity':
            consumers['R15'] = out['R15'].get('schedule')
        out['R3'] = schedule_consistency(meta, consumers)
        if w.get('G_lp'):
            out['slice_diagnostics'] = cert.slice_diagnostics(cell.w, S, cell.pstar)
    der = sa.derive_full_verdict(out, b, lambda: pctx)
    out['verdict'] = der['verdict']
    out['evidence_errors'] = der['evidence_errors']
    return out


def schedule_consistency(path_meta: dict[str, Any], consumers: dict[str, Any]) -> dict[str, Any]:
    """R3: every consumer's (hash, n_meas) equals path_schedule; a mismatch is an R3 mismatch only."""
    rows = {k: {'sha256': (v or {}).get('sha256'), 'n_meas': (v or {}).get('n_meas'),
                'match': v is not None and v.get('sha256') == path_meta['sha256'] and v.get('n_meas') == path_meta['n_meas']}
            for k, v in consumers.items()}
    return {'path': path_meta, 'consumers': rows, 'ok': all(r['match'] for r in rows.values()),
            'mismatches': sorted(k for k, r in rows.items() if not r['match'])}


def _count(xs) -> dict:
    out: dict = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return out


def order_key(r: dict[str, Any]) -> tuple:
    """Plan-04 order: segment minimum (margin to b) descending, steps, new activations, id."""
    m = r.get('segment_margin_min')
    return (0 if m is not None else 1, -(m if m is not None else 0), r.get('n_steps', 0),
            r.get('new_activations', 10 ** 6), r['id'])


def cell_status(rows: Sequence[dict[str, Any]], classes: dict[str, Any] | None = None) -> dict[str, Any]:
    """candidate_validated: a pass; candidate_failed_within_family: every path an evidence-based fail;
    unresolved otherwise.  Aggregates (all recomputed from the rows): technical counts over all paths,
    fail:R4 per classification and source, paths whose representative verdict is a propagated segment
    result, and per class the secondary verdicts of the class best path."""
    tech = [r['technical'] for r in rows]
    if any(t == 'pass' for t in tech):
        status = 'candidate_validated'
    elif all(t.startswith('fail:') for t in tech):
        status = 'candidate_failed_within_family'
    else:
        status = 'unresolved'
    r4 = _count(f"{r['technical_reason'].get('classification')}:{r['technical_reason'].get('source')}"
                for r in rows if r['technical'] == 'fail:R4')
    by_id = {r['id']: r for r in rows}
    bps = {cls: dict(sorted(_count(f"{it['technical']}:{it['source']}" for it in by_id[v['best_path']].get('secondary', [])
                                   ).items())) for cls, v in (classes or {}).items()}
    return {'status': status, 'technical_counts': dict(sorted(_count(tech).items())),
            'fail_R4_by_classification_and_source': dict(sorted(r4.items())),
            'propagated': sum(1 for r in rows if isinstance(r.get('technical_reason'), dict)
                              and r['technical_reason'].get('source') == 'segment_propagation'),
            'best_path_secondary': bps,
            'tool_failure_paths': sum(1 for t in tech if t == 'tool_failure'),
            'scope': 'within the approved candidate family only; not a general impossibility',
            'transfer_cert': cert.TRANSFER_CERT, 'adoption': 'none', 'overall_goal': 'not_achieved'}


def _gen_code(g, c: int, name: str) -> ci.Code:
    tip = geo.corner_tip(c, pc.pp.DSURFACE)
    tiles = []
    for t in g.tiles:
        if not t.data_set:
            continue
        tiles.append(ci.Tile(ci.pauli((pc.key(q + tip), t.basis) for q in t.data_set),
                             pc.key(t.measure_qubit + tip) if t.measure_qubit is not None else None))
    lx, lz = g.logicals[0]
    f = lambda m: ci.pauli((pc.key(q + tip), b) for q, b in m.qubits.items())
    return ci.Code(name, tuple(sorted({pc.key(q + tip) for q in g.data_set})), _sorted_tiles(tiles), f(lx), f(lz))


def escape_growth_comparison(d: int, c: int) -> dict[str, Any]:
    """User Q2 comparison (never a criterion): the original Escape growth transition colour code ->
    hybrid code (new qubits reset with the Escape's own init-basis rule, then the hybrid tiles) in the
    same M2 window model."""
    from cultiv._construction._color_code import make_color_code
    from cultiv._construction._escape_stage import make_hybrid_color_surface_code
    qt = lambda q: geo.corner_linear(c, q)
    g1 = make_color_code(d, obs_location='x-top-z-bottom-right').with_transformed_coords(qt)
    g2 = make_hybrid_color_surface_code(dcolor=d, dsurface=pc.pp.DSURFACE, obs_location='transition').with_transformed_coords(qt)
    c1 = _gen_code(g1, c, f'colour[d{d}]')
    c2 = _gen_code(g2, c, f'hybrid[d{d}]')
    tip = geo.corner_tip(c, pc.pp.DSURFACE)
    z_dir = qt(-1j).conjugate()
    new = sorted(set(g2.stabilizers.data_set) - set(g1.stabilizers.data_set), key=lambda q: (q.real, q.imag))
    resets = [(pc.key(q + tip), 'XZ'[(q * z_dir).real > 0]) for q in new]
    stages = [ci.stage_r(resets), ci.stage_m(_tile_order(t.pauli for t in c2.tiles if t.pauli not in c1.tile_paulis))]
    logs = cert.tracked_logicals(c1, stages, monitored=c2)
    out: dict[str, Any] = {'dcolor': d, 'corner': c, 'scope': 'comparison measurement only (user Q2); not a criterion',
                           'n_new_qubits': len(new), 'n_new_tiles': len(stages[1]['paulis'])}
    if logs is None:
        out['status'] = 'information_loss'
        return out
    c2l = ci.Code(c2.name, c2.data, c2.tiles, logs[0], logs[1])
    win = cert.build_window(c1, [{'label': 'escape_growth', 'stages': stages, 'code': c2l}])
    dist = cert.window_distances(win, verify=True)
    s1 = ci.code_distances(c1, brute=False, stim_cross=False)
    out.update(status='completed', k_steps=[s['k'] for s in win['steps']], graphlike=dist['graphlike'],
               d_win={o: {k: dist[o].get(k) for k in ('status', 'value', 'witness_verified')} for o in 'XZ'},
               static_colour_code={k: s1[k].get('value') for k in 'XZ'})
    return out


def alpha_comparison(d: int) -> dict[str, Any]:
    """User Q1 comparison (adoption deferred): a transversal H on the colour code before the Escape
    implements the logical H (signed flows), not the identity required for state preservation."""
    import stim
    from cultiv._construction._color_code import make_color_code
    g = make_color_code(d, obs_location='all')
    code = _gen_code(g, 0, f'colour[d{d}]')
    sp = cert.Space(cert._qubit_order(code.data))
    circ = stim.Circuit()
    for p in cert._tile_paulis(code):
        circ.append('MPP', sp.targets(p))
        circ.append('TICK')
    circ.append('H', list(range(sp.n)))
    lx, lz = sp.ps(code.logical_x), sp.ps(code.logical_z)
    hx = lx.after(stim.Circuit(f'H {" ".join(map(str, range(sp.n)))}'))
    hz = lz.after(stim.Circuit(f'H {" ".join(map(str, range(sp.n)))}'))
    zx_rep_ok = bool(circ.has_flow(stim.Flow(input=lx, output=hx, measurements=[]), unsigned=False))
    xz_rep_ok = bool(circ.has_flow(stim.Flow(input=lz, output=hz, measurements=[]), unsigned=False))
    ident_x = bool(circ.has_flow(stim.Flow(input=lx, output=lx, measurements=[]), unsigned=True))
    return {'dcolor': d, 'X_maps_to_Z_type_operator': zx_rep_ok and hx.weight == lx.weight,
            'Z_maps_to_X_type_operator': xz_rep_ok, 'X_to_X_identity_flow': ident_x,
            'logical_map': 'H (X<->Z)' if zx_rep_ok and xz_rep_ok and not ident_x else 'unexpected',
            'adoption': 'deferred_by_user', 'scope': 'comparison only (user Q1); not a candidate path'}


def path_codes(cell: Cell, pid: tuple) -> list[ci.Code]:
    codes = [cell.pstar, cell.pce, cell.t15, cell.t15_std, cell.pe_std]
    for step in cell.path_steps(pid):
        codes.append(step['code'])
    return codes


def _cell_qubits(cell: Cell) -> set:
    qs = set(cell.w.data) | set(cell.pstar.data) | set(cell.pce.data)
    for k in list(cell.seg_keys):
        try:
            seg = cell.segment(k)
        except ci.ToolError:
            continue
        for s in seg['steps']:
            qs |= cert.stage_qubits(s['stages']) | set(s['code'].data)
    return qs


def fixture_propagation(c0: ci.Code, segments: Sequence[tuple[ci.Code, list, ci.Code]]) -> dict[str, Any]:
    """Propagation rule on hand fixtures (plan-12 R6): per segment window classification, (p2) on the
    actual prefix state, (p3) static, propagated verdict; and the full-window classification."""
    qs = set(c0.data)
    for a, st, z in segments:
        qs |= set(a.data) | set(z.data) | cert.stage_qubits(st)
    state = cert.CssState(cert._qubit_order(qs, [cert.REF]), protected=[cert.REF])
    for p in cert._tile_paulis(c0):
        state.measure(p)
    state.measure(cert.ref_pauli('X', c0.logical_x))
    state.measure(cert.ref_pauli('Z', c0.logical_z))
    rows, propagated = [], None
    for a, st, z in segments:
        w = cert.analyse_window(cert.run_window(a, st, z, noise=None), None)
        p2, p3 = p2_state(state, a), p3_static(a, st)
        prop = (w.get('G_tool', {}).get('ok') and w.get('classification') == 'information_loss' and p2['ok'] and p3['ok'])
        rows.append({'classification': w.get('classification'), 'status': w.get('status'), 'p2': p2['ok'],
                     'p3': p3['ok'], 'propagates': bool(prop)})
        if prop and propagated is None:
            propagated = len(rows) - 1
        for stg in st:
            state.run_stage(stg)
    all_st = [x for _, st, _ in segments for x in st]
    full = cert.analyse_window(cert.run_window(c0, all_st, segments[-1][2], noise=None), None)
    return {'segments': rows, 'propagated_from': propagated, 'full_window_classification': full.get('classification'),
            'full_window_status': full.get('status')}


def fixture_multi_propagation(b: dict[str, int] | None = None) -> dict[str, Any]:
    """Multi-propagation regression (plan-14 R6): a 2-step path on the 2-qubit code (tile Z_aZ_b,
    X = X_aX_b, Z = Z_a) whose first segment M(Z_aZ_b) is an R6 candidate (noisy M2 window, b set above
    its distance) and whose second segment M(Z_a) loses the logical; both items must be returned."""
    b = b or {'X': 5, 'Z': 5}
    two = cert._C('2q', [0, 1], [[(0, 'Z'), (1, 'Z')]], [(0, 'X'), (1, 'X')], [(0, 'Z')])
    segments = [('R6_candidate', [ci.stage_m([ci.pauli([(0, 'Z'), (1, 'Z')])])]),
                ('information_loss', [ci.stage_m([ci.pauli([(0, 'Z')])])])]
    state = cert.CssState(cert._qubit_order(set(two.data), [cert.REF]), protected=[cert.REF])
    for p in cert._tile_paulis(two):
        state.measure(p)
    state.measure(cert.ref_pauli('X', two.logical_x))
    state.measure(cert.ref_pauli('Z', two.logical_z))
    items, screen, recs = [], [], []
    for key, st in segments:
        w = window_record(cert.analyse_window(cert.run_window(two, st, two), b, verify=True))
        w.update(key=key, p3=p3_static(two, st))
        p2 = p2_state(state, two)
        loss = w.get('classification') == 'information_loss'
        valid = w.get('status') in ('ok', 'fail_R4') and not sa.window_record_errors(w, 'segment')
        if valid and (loss or sa._r6_ok(w, b)):
            if p2['ok'] and w['p3']['ok']:
                items.append({'segment': key, 'technical': 'fail:R4' if loss else 'fail:R6'})
            else:
                screen.append({'segment': key, 'p2_ok': p2['ok'], 'p3_ok': w['p3']['ok']})
        recs.append({'key': key, 'status': w.get('status'), 'classification': w.get('classification'),
                     'protection': w.get('protection'), 'below_baseline': w.get('below_baseline'),
                     'd_win': {o: (w.get('d_win', {}).get(o) or {}).get('value') for o in 'XZ'},
                     'p2': p2['ok'], 'p3': w['p3']['ok'], 'record_errors': sa.window_record_errors(w, 'segment')})
        for stg in st:
            state.run_stage(stg)
    return {'b': b, 'segments': recs, 'propagated': items, 'screen': screen,
            'ok': [it['technical'] for it in items] == ['fail:R6', 'fail:R4']}


def _best_jobs(d: int, env: str, c: int, pending: dict[str, Any]) -> list[tuple]:
    jobs = []
    for cls in sorted(pending['classes']):
        bp = pending['classes'][cls]['best_path']
        prev = pending.get('full_checks', {}).get(bp)
        if prev is not None and prev.get('stage') == 'all':
            jobs.append(('reuse', prev))
        elif prev is not None:
            jobs.append((d, env, c, bp, pending['b'], 'all', prev))
    return jobs


def _run_best_jobs(jobs: Sequence[tuple]) -> list[dict[str, Any]]:
    todo = [j for j in jobs if j[0] != 'reuse']
    done = iter(parallel_map(_full_checks_job, todo))
    return [j[1] if j[0] == 'reuse' else next(done) for j in jobs]


def best_path_evidence(d: int, env: str, c: int, pending: dict[str, Any]) -> dict[str, Any]:
    """Full checks with every consumer (window, R5, R14, R15, R10, R3, slices) of each class's best path,
    reusing the pending cell's window (or its stage-'all' record).  Classes run in parallel."""
    if pending.get('integration') != 'pending_best':
        raise ci.ToolError('best evidence needs a pending_best cell')
    jobs = _best_jobs(d, env, c, pending)
    recs = _run_best_jobs(jobs)
    return _best_payload(pending, recs)


def _best_payload(pending: dict[str, Any], recs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_path = {r['path']: r for r in recs}
    classes = {cls: by_path[v['best_path']] for cls, v in sorted(pending['classes'].items()) if v['best_path'] in by_path}
    return {'cell': pending['cell'], 'classes': classes, 'transfer_cert': cert.TRANSFER_CERT}


def integrate_cell(pending: dict[str, Any], best: dict[str, Any], best_generation_id: str | None) -> dict[str, Any]:
    """Pure integration of the best evidence into the pending cell (plan-15/16 R9): the class best paths'
    stage-'all' records replace their full checks, every row is re-derived (two stages), the classes and
    aggregates are recomputed; integration = 'final', integration_path = 'best_integrated'."""
    if pending.get('integration') != 'pending_best':
        raise ci.ToolError('integration needs a pending_best cell')
    out = copy.deepcopy(pending)
    d, env, c = out['cell']['dcolor'], out['cell']['envelope'], out['cell']['corner']
    for chk in best['classes'].values():
        out['full_checks'][chk['path']] = copy.deepcopy(chk)
    out['full_checks'] = {k: out['full_checks'][k] for k in sorted(out['full_checks'])}
    segs, b = out['segments'], out['b']
    seg_errs = {k: sa.window_record_errors(s, 'segment') for k, s in segs.items()}
    ctxf = sa._cell_ctx(d, env, c)
    for r in out['paths']:
        r.update(sa.derive_row(r, segs, out['full_checks'].get(r['id']), b, ctxf(r['id']), seg_errs=seg_errs))
    out['classes'] = class_summary(out['paths'])
    out['cell_status'] = cell_status(out['paths'], out['classes'])
    out.update(integration='final', integration_path='best_integrated', integrated_best_generation_id=best_generation_id)
    return out


def final_cell_pipelines(jobs: Sequence[tuple]) -> list[tuple[dict[str, Any], dict[str, Any] | None]]:
    """Pure regeneration of final cells (and their best evidence) for (d, env, c, r2) jobs: evaluate_cell;
    for an evaluable cell best_path_evidence (all classes of all cells in one parallel batch) and
    integrate_cell with no generation id; an input_contract cell is already final and has no best."""
    pend = [evaluate_cell(d, env, c, r2=r2) for d, env, c, r2 in jobs]
    best_jobs = [_best_jobs(d, env, c, p) if p.get('integration') == 'pending_best' else []
                 for (d, env, c, _), p in zip(jobs, pend)]
    flat = [j for js in best_jobs for j in js]
    recs = iter(_run_best_jobs(flat))
    out = []
    for p, js in zip(pend, best_jobs):
        if p.get('integration') != 'pending_best':
            out.append((p, None))
            continue
        best = _best_payload(p, [next(recs) for _ in js])
        out.append((integrate_cell(p, best, None), best))
    return out


def final_cell_pipeline(d: int, env: str, c: int, r2: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    return final_cell_pipelines([(d, env, c, r2)])[0]


def r6_source_units(cell_data: dict[str, Any]) -> list[str]:
    """Segment units that are the source of a propagated fail:R6 item (representative or secondary)."""
    out = set()
    for r in cell_data['paths']:
        for it in r.get('evidence', []):
            if it.get('source') == 'segment_propagation' and it.get('technical') == 'fail:R6':
                out.add(it['segment'])
    return sorted(out)


def unit_slice_diagnostics(d: int, env: str, c: int, unit_keys: Sequence[str]) -> dict[str, Any]:
    """Slice diagnostics (recorded only) of the given window units (the fail:R6 source windows)."""
    cell = Cell(d, env, c)
    units = {}
    for pid in path_ids(c):
        for u in path_units(cell, pid):
            units.setdefault(unit_key(u), u)
    keys = list(unit_keys)
    return dict(zip(keys, parallel_map(_slice_job, [(d, env, c, units[k]) for k in keys])))


def _unit_slices(cell: Cell, unit: Sequence[tuple]) -> list[dict[str, Any]]:
    segs = [cell.segment(x) for x in unit]
    stages = [st for s in segs for st in seg_scand(s)]
    return cert.slice_diagnostics(segs[0]['from'], stages, segs[-1]['to'])


def _opp_row(cell: Cell, pid: tuple) -> dict[str, Any]:
    """R7 evidence of one path (sets still inline; ``opp_records`` moves them to the table)."""
    row: dict[str, Any] = {'id': pid_str(pid)}
    try:
        if any(cell.segment(k).get('invalid') for k in cell.path_segments(pid)):
            row['status'] = 'not_evaluated_invalid_segment'
            return row
        ev = cert.opp_path_evidence(cell.w, cell.path_schedule(pid)['stages'], cell.pstar)
    except (ci.ToolError, cert.ToolMismatch) as ex:
        row.update(status='tool_failure', reason=str(ex)[:300])
        return row
    row.update(ev, status='completed')
    return row


def opp_records(d: int, env: str, c: int, pids: Sequence[tuple] | None = None) -> dict[str, Any]:
    """Per-path R7 evidence (plan-12) on the path S_cand; coordinate sets are stored once per distinct
    value (``sets_table``) and referenced by sha from the path rows.  Diagnostic only."""
    pids = path_ids(c) if pids is None else pids
    table: dict[str, list] = {}
    rows = []
    for row in parallel_map(_opp_row_job, [(d, env, c, pid) for pid in pids]):
        if row.get('status') == 'completed':
            refs = {}
            for k, v in row.pop('sets').items():
                h = pc.sha(v)[:16]
                table.setdefault(h, v)
                refs[k] = h
            status = row.pop('status')
            row.update(sets_ref=refs, status=status)
        rows.append(row)
    return {'cell': {'dcolor': d, 'envelope': env, 'corner': c}, 'paths': rows, 'sets_table': table,
            'transfer_cert': cert.TRANSFER_CERT,
            'statement': 'OPP proves only that the product O_L = L_K ⊗ F_L keeps the input logical value without '
                         'records; it does not certify no-transfer (CE1/CE2)'}


def json_key(key: tuple) -> str:
    def f(x):
        if isinstance(x, tuple):
            return '(' + ','.join(f(y) for y in x) + ')'
        return str(x)
    return f(key)
