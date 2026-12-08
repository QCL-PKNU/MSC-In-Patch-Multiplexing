"""Normalisation of exchanged winners by rotation (plan-26 R9, section 7).

Exchanged winners (c1: (A, exchanged), c2/c3: (B, exchanged)) have a vertical Z logical, so the upper ZZ
merge needs a standard-type patch: ``ROT = GROW_E -> BR_E -> CUT -> (RECOLOUR)``.

* GROW_E: the W x H patch P grows into a workspace E_dir (N/S: W x (2H+1) with P at the bottom/top; W/E:
  (2W+1) x H with P at the east/west); every new data qubit is reset in the type of the nearest extension
  face (ties in the order L, B, R, T); the grown code is ``rect_code(E_dir, colouring, boundary=spec)`` with
  the start cuts of the case; every tile not in P is measured; the tracked logicals of P must survive
  (``construction_invalid`` otherwise).
* BR_E: generalised ``br_codes(rect, start_cuts, end_cuts, types, variant)``, ``variant = (sched, sense, odd)``.
  Sense ``CW``: every cut moves clockwise to the next rectangle corner (the plan's ``_end`` cuts); ``CCW``:
  every cut moves counter-clockwise to the previous corner (same final boundary types).  Walk of one cut
  (Stage-1 BR definition, ``_packed_normalisation.br_codes``): with ``d`` the slot distance in the chosen
  sense, an even ``d`` is d/2 moves of 2 slots; an odd ``d`` has exactly one 1-slot move, placed at the
  first step (``odd = first``) or at the last step (``odd = last``), the other moves 2 slots.  Every walk
  position must satisfy the local slot-colour run rule (``local_cut_ok``: no adjacent active slots of
  different bases within one side); a violation makes the variant ``construction_invalid`` with its reason
  (odd rule, cut, position) -- the walk is never re-routed through colour-forced positions.  A
  configuration keeps k = 1 iff ``D(c1) + D(c3) == D(c0) + D(c2)`` where ``D(i)`` = (#X - #Z slot colours
  before slot i) (exact: the active slot count equals p/2 iff this holds); 2-slot moves preserve D within a
  side, 1-slot moves change it by +-1 and must be paired.  ``sync``: shortest schedule over the walk indices
  (BFS; every step advances a non-empty subset of cuts by one walk position, preference: more cuts first);
  ``seq``: one cut at a time in index order 0..3, a lone move that breaks the criterion paired with the
  next single move of a later cut; a schedule that cannot keep k = 1 is ``construction_invalid``.  Every
  step is built with ``rect_code`` (run rule), checked k = 1, and its new tiles are measured; r_mid rounds
  per step.  Variants whose stage lists coincide (``first`` / ``last`` when every distance is even, or
  ``sync`` / ``seq`` with one moving cut) are merged by their stage SHA-256 in the bundle's D2
  (``dedup_of``).  The former colour-forced walk (``cut_walk``, the 384 domain without the odd axis) is
  kept only for the non-adopted diagnostic comparison ``legacy_comparison``.
* CUT: the extension data are measured out singly (N/S in X, W/E in Z); the result is
  ``rect_code(P, colouring, 'standard')`` at P's own origin (no ALIGN / MOVE in this search).
* RECOLOUR (optional): one stage measuring every tile of the other colouring's standard code + r_mid rounds.

Perimeter convention (``side_slots``): clockwise from the bottom-left corner L (v up), T (u right), R (v
down), B (u left); p = 2(w-1) + 2(h-1).  Straddle slots (between P and the extension) nominally belong to
P's arc and only move through delta / delta'.  Case tables (general formulas, plan-24 section 7; H = P
height, W = P width): see ``CASES``.  delta / delta' rule: the straddle cuts take the first value pair in
the order [0, -1, +1] (delta outer, delta' inner) whose configuration satisfies the local slot-colour rule
at every cut, builds with ``rect_code`` and keeps k = 1 (the D condition above); no value ->
``construction_invalid``; chosen values and the tried order are recorded.  Excluded per direction: the 2-arc and the
6-arc face-type combinations (recorded with the reason).

Domain: 4 directions x 6 cases x 8 BR_E variants (sync/seq x CW/CCW x first/last) x 2 r_mid x 2 RECOLOUR
= 768 (D0) -> D1 (validity per variant with its reason + occupancy: a workspace intersecting N_T / gap / seam
is removed with its reason; the N direction under a fixed upper neighbour) -> D2 (stage-SHA de-duplication
with ``dedup_of``; certification per chain in the bundle search).

Rotation ids: the 5-tuple ``(direction, case, variant, r_mid, recolour)`` with ``variant = (sched, sense,
odd)``; string form (four pipe fields) ``{dir}{case}|BR:{sched},{sense},{odd}|r{r_mid}|{recolour|keep}``.  The workspace is an additional-space proposal (physical
reason: in-place boundary rotation showed < 15 witnesses in Stage 1); adoption and size are search results.

Exact memoisation (R13; no change of domain, order, reasons, classification or judgement):
* m1: the slot geometry / colours / D prefix of a rectangle (``_flat_slots``, ``slot_colours``, ``d_prefix``) are
  pure functions of ``(rect, colouring)`` and are cached as tuples (LRU 256); the public functions still return
  fresh lists.
* m2: inside one ``br_codes`` call the k = 1 criterion of a walk state is evaluated once (the BFS reaches a
  state from several parents).
* m3: the ROT prefix after the occupancy check (delta rule, GROW_E, BR_E, CUT) depends only on the full
  signature of P (name, rect, colouring, data, tiles with their measure positions, logical X / Z) and on
  ``(direction, case, variant, legacy_walk)``; it is cached (LRU ``PREFIX_CACHE_SIZE``) including the
  ``construction_invalid`` results with their reason / step (unexpected exceptions are not cached) and
  returned as a deep copy.  RECOLOUR, ``scand_from_steps(r_mid)``, schedule and stage SHA are recomputed per
  call.
``memo_disabled()`` runs the uncached code path; ``memo_stats()`` reports hits / misses.  Equivalence is
tested against the frozen pre-edit reference ``_surface_finish_normalise_ref.py``.
"""

from __future__ import annotations

import collections
import contextlib
import copy
import functools
import itertools
from typing import Any, Iterable, Sequence

from cultiv._construction import _common_interface as ci
from cultiv._construction import _packed_certification as cert
from cultiv._construction import _pheno_window as pw

DIRECTIONS = ('N', 'S', 'W', 'E')
CASE_NAMES = ('e', 'a', 'b', 'c', 'd', 'f')
SCHEDULES = ('sync', 'seq')
SENSES = ('CW', 'CCW')
ODD_RULES = ('first', 'last')
BR_VARIANTS = tuple(itertools.product(SCHEDULES, SENSES, ODD_RULES))
R_MID = (2, 15)
RECOLOUR = (False, True)
D0 = len(DIRECTIONS) * len(CASE_NAMES) * len(BR_VARIANTS) * len(R_MID) * len(RECOLOUR)
D0_FORMULA = '4 directions x 6 cases x 8 BR_E (sync/seq x CW/CCW x first/last) x 2 r_mid x 2 RECOLOUR = 768'
DELTA_ORDER = (0, -1, 1)
TYPES_XZXZ = ('X', 'Z', 'X', 'Z')
TYPES_ZXZX = ('Z', 'X', 'Z', 'X')
SIDE_ORDER_NB = ('L', 'B', 'R', 'T')
GEOMETRY_CACHE_SIZE = 256
PREFIX_CACHE_SIZE = 64          # bounded memory per worker; the size does not affect any result


# ── exact memoisation (R13) ───────────────────────────────────────────────

_MEMO = {'enabled': True}
_PREFIX_CACHE: collections.OrderedDict = collections.OrderedDict()
_STATS = collections.Counter()


@contextlib.contextmanager
def memo_disabled():
    """Run the uncached code path (equivalence tests; nesting allowed)."""
    prev = _MEMO['enabled']
    _MEMO['enabled'] = False
    try:
        yield
    finally:
        _MEMO['enabled'] = prev


def memo_clear() -> None:
    for f in (_flat_slots_cached, _slot_colours_cached, _d_prefix_cached):
        f.cache_clear()
    _PREFIX_CACHE.clear()
    _STATS.clear()


def memo_stats() -> dict[str, Any]:
    out = {f.__name__: f.cache_info()._asdict() for f in (_flat_slots_cached, _slot_colours_cached, _d_prefix_cached)}
    out['rot_prefix'] = {'hits': _STATS['prefix_hits'], 'misses': _STATS['prefix_misses'], 'currsize': len(_PREFIX_CACHE),
                         'maxsize': PREFIX_CACHE_SIZE}
    out['br_valid'] = {'evaluations': _STATS['valid_evaluations'], 'reuses': _STATS['valid_reuses']}
    out['enabled'] = _MEMO['enabled']
    return out


# ── case tables ───────────────────────────────────────────────────────────

def perimeter_params(direction: str, w: int, h: int) -> dict[str, int]:
    if direction in ('N', 'S'):
        return {'r0': 2 * h + w - 1, 'b0': 4 * h + w - 1, 'p': 2 * w + 4 * h - 2}
    r = h - 1 + 2 * w
    b0 = 2 * h - 2 + 2 * w
    p = 2 * h - 2 + 4 * w
    return {'r': r, 'b0': b0, 'p': p, 'l': p, 't': p + h - 1, 't0': h - 1, 'r0': r}


def case_table(direction: str, w: int, h: int) -> dict[str, dict[str, Any]]:
    """name -> {'ext': face types, 'types': arc types, 'cuts': [c0, c1, c2, c3] with 'd' / 'dp' markers}."""
    q = perimeter_params(direction, w, h)
    D, DP = 'd', 'dp'            # positions carrying delta / delta'
    if direction == 'N':
        r0, b0 = q['r0'], q['b0']
        m = 3 * h + w - 1
        return {
            'e': {'ext': ('Z', 'Z', 'Z'), 'types': TYPES_XZXZ, 'cuts': [0, (h, D), (m, DP), b0]},
            'a': {'ext': ('X', 'Z', 'Z'), 'types': TYPES_XZXZ, 'cuts': [0, 2 * h, (m, DP), b0]},
            'b': {'ext': ('Z', 'Z', 'X'), 'types': TYPES_XZXZ, 'cuts': [0, (h, D), r0, b0]},
            'c': {'ext': ('Z', 'X', 'X'), 'types': TYPES_XZXZ, 'cuts': [0, (h, D), 2 * h, b0]},
            'd': {'ext': ('X', 'X', 'Z'), 'types': TYPES_XZXZ, 'cuts': [0, r0, (m, DP), b0]},
            'f': {'ext': ('X', 'Z', 'X'), 'types': TYPES_XZXZ, 'cuts': [0, 2 * h, r0, b0]},
            '_end': {'types': TYPES_XZXZ, 'cuts': [2 * h, r0, b0, q['p']]},
            '_end_zxzx': {'types': TYPES_ZXZX, 'cuts': [r0, b0, q['p'], q['p'] + 2 * h]},
            '_excluded': {'(Z,X,Z)': '6 arcs', '(X,X,X)': '2 arcs'}, '_ext_faces': ('L-upper', 'T', 'R-upper')}
    if direction == 'S':
        r0, b0 = q['r0'], q['b0']
        m = r0 + h - 1
        return {
            'e': {'ext': ('Z', 'Z', 'Z'), 'types': TYPES_XZXZ, 'cuts': [(h, D), 2 * h, r0, (m, DP)]},
            'a': {'ext': ('X', 'Z', 'Z'), 'types': TYPES_XZXZ, 'cuts': [0, 2 * h, r0, (m, DP)]},
            'b': {'ext': ('Z', 'Z', 'X'), 'types': TYPES_XZXZ, 'cuts': [(h, D), 2 * h, r0, b0]},
            'c': {'ext': ('Z', 'X', 'X'), 'types': TYPES_ZXZX, 'cuts': [0, (h, D), 2 * h, r0]},
            'd': {'ext': ('X', 'X', 'Z'), 'types': TYPES_ZXZX, 'cuts': [2 * h, r0, (m, DP), b0]},
            'f': {'ext': ('X', 'Z', 'X'), 'types': TYPES_XZXZ, 'cuts': [0, 2 * h, r0, b0]},
            '_end': {'types': TYPES_XZXZ, 'cuts': [2 * h, r0, b0, q['p']]},
            '_end_zxzx': {'types': TYPES_ZXZX, 'cuts': [r0, b0, q['p'], q['p'] + 2 * h]},
            '_excluded': {'(Z,X,Z)': '6 arcs', '(X,X,X)': '2 arcs'}, '_ext_faces': ('L-lower', 'B', 'R-lower')}
    if direction == 'W':
        r, b0, l, t = q['r'], q['b0'], q['l'], q['t']
        return {
            'e': {'ext': ('X', 'X', 'X'), 'types': TYPES_XZXZ, 'cuts': [r, b0, (b0 + w, D), (t + w, DP)]},
            'a': {'ext': ('Z', 'X', 'X'), 'types': TYPES_XZXZ, 'cuts': [r, b0, l, (t + w, DP)]},
            'b': {'ext': ('X', 'X', 'Z'), 'types': TYPES_XZXZ, 'cuts': [r, b0, (b0 + w, D), t]},
            'c': {'ext': ('X', 'Z', 'Z'), 'types': TYPES_XZXZ, 'cuts': [r, b0, (b0 + w, D), l]},
            'd': {'ext': ('Z', 'Z', 'X'), 'types': TYPES_XZXZ, 'cuts': [r, b0, t, (t + w, DP)]},
            'f': {'ext': ('Z', 'X', 'Z'), 'types': TYPES_XZXZ, 'cuts': [r, b0, l, t]},
            '_end': {'types': TYPES_XZXZ, 'cuts': [b0, l, t, q['p'] + r]},
            '_excluded': {'(X,Z,X)': '6 arcs', '(Z,Z,Z)': '2 arcs'}, '_ext_faces': ('B-west', 'L', 'T-west')}
    if direction == 'E':
        t0, r0, b0 = q['t0'], q['r0'], q['b0']
        return {
            'e': {'ext': ('X', 'X', 'X'), 'types': TYPES_XZXZ, 'cuts': [0, t0, (t0 + w, D), (b0 + w, DP)]},
            'a': {'ext': ('Z', 'X', 'X'), 'types': TYPES_XZXZ, 'cuts': [0, t0, r0, (b0 + w, DP)]},
            'b': {'ext': ('X', 'X', 'Z'), 'types': TYPES_XZXZ, 'cuts': [0, t0, (t0 + w, D), b0]},
            'c': {'ext': ('X', 'Z', 'Z'), 'types': TYPES_XZXZ, 'cuts': [0, t0, (t0 + w, D), r0]},
            'd': {'ext': ('Z', 'Z', 'X'), 'types': TYPES_XZXZ, 'cuts': [0, t0, b0, (b0 + w, DP)]},
            'f': {'ext': ('Z', 'X', 'Z'), 'types': TYPES_XZXZ, 'cuts': [0, t0, r0, b0]},
            '_end': {'types': TYPES_XZXZ, 'cuts': [t0, r0, b0, q['p']]},
            '_excluded': {'(X,Z,X)': '6 arcs', '(Z,Z,Z)': '2 arcs'}, '_ext_faces': ('T-east', 'R', 'B-east')}
    raise ValueError(direction)


def workspace_rect(direction: str, rect: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    u0, u1, v0, v1 = rect
    w, h = u1 - u0 + 1, v1 - v0 + 1
    return {'N': (u0, u1, v0, v0 + 2 * h), 'S': (u0, u1, v1 - 2 * h, v1),
            'W': (u1 - 2 * w, u1, v0, v1), 'E': (u0, u0 + 2 * w, v0, v1)}[direction]


def cut_formula_string(direction: str, case: str) -> str:
    """The plan's hand formula of a case as a string (W = width, H = height)."""
    return str(case_table(direction, 0, 0)[case]['cuts']) if False else f'{direction}:{case}'


# ── cyclic cut specs ──────────────────────────────────────────────────────

def _flat_slots_uncached(rect):
    slots = ci.side_slots(*rect)
    flat, side_of = [], []
    for s in ci.SIDES:
        for sl in slots[s]:
            flat.append(sl)
            side_of.append(s)
    return flat, side_of


@functools.lru_cache(maxsize=GEOMETRY_CACHE_SIZE)
def _flat_slots_cached(rect: tuple) -> tuple[tuple, tuple]:
    flat, side_of = _flat_slots_uncached(rect)
    return tuple(flat), tuple(side_of)


def _slots_ro(rect):
    """Read-only slot geometry (cached tuples when memoisation is enabled)."""
    if _MEMO['enabled']:
        return _flat_slots_cached(tuple(rect))
    return _flat_slots_uncached(rect)


def _flat_slots(rect):
    flat, side_of = _slots_ro(rect)
    return list(flat), list(side_of)


def spec_from_cyclic_cuts(rect, cuts: Sequence[int], types: Sequence[str]) -> dict[str, list[str]]:
    """Arc j covers the slots from cuts[j] (inclusive) clockwise to cuts[j+1] (cyclic, modulo p)."""
    flat, side_of = _slots_ro(rect)
    p = len(flat)
    cs = [c % p for c in cuts]
    arc: list[str | None] = [None] * p
    for j in range(4):
        start, end = cs[j], cs[(j + 1) % 4]
        length = (end - start) % p
        if length == 0 and j < 3 and cs[j] != cs[(j + 1) % 4]:
            length = p
        for k in range(length):
            arc[(start + k) % p] = types[j]
    if any(a is None for a in arc):
        raise ci.ToolError(f'cyclic cuts do not cover the perimeter: {cuts}')
    spec: dict[str, list[str]] = {s: [] for s in ci.SIDES}
    for k in range(p):
        spec[side_of[k]].append(arc[k])
    return spec


def local_cut_ok(rect, colouring: str, s: int, t_before: str, t_after: str) -> bool:
    """A cut at slot s (arc t_before ends at s-1, arc t_after starts at s): no adjacent active slots of
    different bases within one side (corner cuts are always fine)."""
    flat, side_of = _slots_ro(rect)
    p = len(flat)
    s = s % p
    a, b = (s - 1) % p, s
    if side_of[a] != side_of[b]:
        return True
    ca = ci.colour_basis(*flat[a][0], colouring)
    cb = ci.colour_basis(*flat[b][0], colouring)
    return not (ca == t_before and cb == t_after)


def _slot_colours_uncached(rect, colouring: str) -> list[str]:
    flat, _ = _slots_ro(rect)
    return [ci.colour_basis(*c, colouring) for c, _ in flat]


@functools.lru_cache(maxsize=GEOMETRY_CACHE_SIZE)
def _slot_colours_cached(rect: tuple, colouring: str) -> tuple:
    return tuple(_slot_colours_uncached(rect, colouring))


def slot_colours(rect, colouring: str) -> list[str]:
    if _MEMO['enabled']:
        return list(_slot_colours_cached(tuple(rect), colouring))
    return _slot_colours_uncached(rect, colouring)


def _d_prefix_uncached(rect, colouring: str) -> list[int]:
    cols = slot_colours(rect, colouring)
    out = [0]
    for c in cols:
        out.append(out[-1] + (1 if c == 'X' else -1))
    return out


@functools.lru_cache(maxsize=GEOMETRY_CACHE_SIZE)
def _d_prefix_cached(rect: tuple, colouring: str) -> tuple:
    return tuple(_d_prefix_uncached(rect, colouring))


def _d_prefix_ro(rect, colouring: str):
    if _MEMO['enabled']:
        return _d_prefix_cached(tuple(rect), colouring)
    return _d_prefix_uncached(rect, colouring)


def d_prefix(rect, colouring: str) -> list[int]:
    """D(i) = #X - #Z among the slot colours before slot i (i = 0..p; D(p) = 0 on a balanced perimeter)."""
    return list(_d_prefix_ro(rect, colouring))


def k1_condition(rect, colouring: str, cuts: Sequence[int]) -> bool:
    """Exact k = 1 criterion of a 4-arc (X Z X Z or Z X Z X) rectangle: the active boundary-slot count equals
    p/2 iff D(c1) + D(c3) == D(c0) + D(c2) (cuts in clockwise order, strictly increasing modulo p)."""
    dp = _d_prefix_ro(rect, colouring)
    p = len(dp) - 1
    if dp[p] != 0:
        raise ci.ToolError('unbalanced perimeter colouring')
    cs = [c % p for c in cuts]
    # strictly increasing cyclic order (four non-empty arcs)
    rel = [(c - cs[0]) % p for c in cs]
    if len(set(rel)) != 4 or rel != sorted(rel):
        return False
    return dp[cs[1]] + dp[cs[3]] == dp[cs[0]] + dp[cs[2]]


def cut_config_valid(rect, colouring: str, cuts: Sequence[int], types: Sequence[str]) -> tuple[bool, str | None]:
    """Run rule at every cut, four non-empty arcs, k = 1 (D condition) and rect_code builds."""
    p = perimeter_len(rect)
    for j in range(4):
        if not local_cut_ok(rect, colouring, cuts[j], types[(j - 1) % 4], types[j]):
            return False, f'run rule at cut {j}'
    if not k1_condition(rect, colouring, cuts):
        return False, 'k != 1 (D condition)'
    try:
        ci.rect_code(*rect, colouring, boundary=spec_from_cyclic_cuts(rect, cuts, types))
    except (ci.RunConstructionError, ci.ToolError, ValueError) as ex:
        return False, f'{type(ex).__name__}: {str(ex)[:80]}'
    return True, None


def resolve_cuts(rect, colouring: str, row: dict[str, Any]) -> dict[str, Any]:
    """delta / delta' rule: the straddle cuts take the first value pair (order DELTA_ORDER, outer = delta,
    inner = delta') whose configuration satisfies the run rule at every cut, keeps k = 1 and builds."""
    types = list(row['types'])
    marked = [(j, c[0], c[1]) for j, c in enumerate(row['cuts']) if isinstance(c, tuple)]
    base_cuts = [c[0] if isinstance(c, tuple) else c for c in row['cuts']]
    tried: list[dict[str, Any]] = []
    for deltas in itertools.product(DELTA_ORDER, repeat=len(marked)):
        cuts = list(base_cuts)
        for (j, base, _), delta in zip(marked, deltas):
            cuts[j] = base + delta
        ok, why = cut_config_valid(rect, colouring, cuts, types)
        tried.append({'deltas': list(deltas), 'ok': ok, 'reason': why})
        if ok:
            choices = [{'cut': j, 'marker': mark, 'base': base, 'chosen': delta,
                        'tried': [[t['deltas'][i], t['ok']] for t in tried]}
                       for i, ((j, base, mark), delta) in enumerate(zip(marked, deltas))]
            return {'valid': True, 'cuts': cuts, 'types': types, 'choices': choices, 'tried': tried}
    return {'valid': False, 'reason': 'no delta pair keeps the run rule and k = 1', 'choices': [], 'tried': tried,
            'cuts': base_cuts}


def arc_count(ext: Sequence[str], direction: str) -> int:
    """Number of arcs of the perimeter when the extension faces take the given types (P faces fixed)."""
    if direction == 'N':
        seq = ['X', ext[0], ext[1], ext[2], 'X', 'Z']            # L-lower, L-upper, T, R-upper, R-lower, B
    elif direction == 'S':
        seq = [ext[0], 'X', 'Z', 'X', ext[2], ext[1]]            # L-lower, L-upper, T, R-upper, R-lower, B
    elif direction == 'W':
        seq = [ext[1], ext[2], 'Z', 'X', 'Z', ext[0]]            # L, T-west, T-east, R, B-east, B-west
    else:
        seq = ['X', 'Z', ext[0], ext[1], ext[2], 'Z']            # L, T-west, T-east, R, B-east, B-west
    n = sum(1 for i in range(6) if seq[i] != seq[i - 1])
    return n


def excluded_combinations(direction: str) -> dict[str, int]:
    table = case_table(direction, 15, 15)
    present = {tuple(v['ext']) for k, v in table.items() if not k.startswith('_')}
    out = {}
    for ext in itertools.product('XZ', repeat=3):
        if ext not in present:
            out['(' + ','.join(ext) + ')'] = arc_count(ext, direction)
    return out


# ── BR_E ──────────────────────────────────────────────────────────────────

def walk_distance(p: int, start: int, end: int, sense: str) -> int:
    return ((end - start) if sense == 'CW' else (start - end)) % p


def odd_moves(d: int, odd: str) -> list[int]:
    """Stage-1 BR move list of one cut over ``d`` slots: 2-slot moves; an odd ``d`` has one 1-slot move at the
    first (``odd = first``) or the last (``odd = last``) step."""
    if odd not in ODD_RULES:
        raise ValueError(f'odd rule {odd!r}')
    if d % 2 == 0:
        return [2] * (d // 2)
    return ([1] + [2] * (d // 2)) if odd == 'first' else ([2] * (d // 2) + [1])


def odd_walk(rect, colouring: str, start: int, end: int, t_before: str, t_after: str, sense: str,
             odd: str) -> tuple[list[int], list[tuple[int, int]]]:
    """Positions (modulo p) of one cut following ``odd_moves`` from ``start`` towards ``end`` in ``sense``, and
    the run-rule violations ``[(walk index, position)]`` (empty when every position satisfies ``local_cut_ok``)."""
    p = perimeter_len(rect)
    step = 1 if sense == 'CW' else -1
    d = walk_distance(p, start, end, sense)
    path = [start % p]
    cur = start
    for m in odd_moves(d, odd):
        cur += step * m
        path.append(cur % p)
    if path[-1] != end % p:
        raise ci.ToolError(f'walk does not end at {end}: {path}')
    bad = [(i, s) for i, s in enumerate(path) if not local_cut_ok(rect, colouring, s, t_before, t_after)]
    return path, bad


def cut_walk(rect, colouring: str, start: int, end: int, t_before: str, t_after: str, sense: str = 'CW') -> list[int]:
    """LEGACY (diagnostic comparison only, not part of the 768 domain): colour-forced positions of one cut from
    ``start`` to ``end`` (clockwise for ``CW``, counter-clockwise for ``CCW``): every interior position that
    satisfies the local slot-colour rule; start and end are always included.  Positions modulo p."""
    p = perimeter_len(rect)
    step = 1 if sense == 'CW' else -1
    d = ((end - start) if sense == 'CW' else (start - end)) % p
    path = [start % p]
    for k in range(1, d):
        s = (start + step * k) % p
        if local_cut_ok(rect, colouring, s, t_before, t_after):
            path.append(s)
    if d:
        path.append(end % p)
    return path


def end_cuts_for_sense(end_cw: Sequence[int], sense: str, p: int) -> list[int]:
    """CW: cut j -> corner j+1 (the table's ``_end``); CCW: cut j -> corner j-1 = ``_end[(j - 2) % 4]``."""
    if sense == 'CW':
        return [c % p for c in end_cw]
    return [end_cw[(j - 2) % 4] % p for j in range(4)]


class ScheduleInvalid(ValueError):
    """No cut schedule of the requested variant keeps every intermediate configuration at k = 1."""


def br_codes(rect, colouring: str, start_cuts: Sequence[int], end_cuts: Sequence[int], types: Sequence[str],
             variant: tuple[str, str, str], *, legacy_walk: bool = False) -> list[dict[str, Any]]:
    """Cut schedule start -> end (in the variant's sense) along the Stage-1 walks (``odd_walk``; ``variant =
    (sched, sense, odd)``) such that every intermediate configuration satisfies the exact k = 1 criterion
    (``k1_condition``).  A walk position violating the run rule raises ``ScheduleInvalid`` with its reason.

    ``sync``: breadth-first search over the walk indices (a step advances a non-empty subset of cuts by one
    walk position); shortest schedule; transitions are tried with more cuts first.  ``seq``: cuts move one
    at a time in the order 0..3; a lone move that breaks the criterion is paired with the next single move
    of a later cut when that restores it.  ``ScheduleInvalid`` when no schedule exists.  Every row carries
    its ``rect_code`` boundary spec.  ``legacy_walk=True`` (diagnostic only) uses the colour-forced
    ``cut_walk`` and ignores ``odd``."""
    schedule, sense, odd = variant
    if schedule not in SCHEDULES or sense not in SENSES or odd not in ODD_RULES:
        raise ValueError(f'BR_E variant {variant!r}')
    p = perimeter_len(rect)
    ends = end_cuts_for_sense(end_cuts, sense, p)
    if legacy_walk:
        walks = [cut_walk(rect, colouring, start_cuts[j], ends[j], types[(j - 1) % 4], types[j], sense) for j in range(4)]
    else:
        walks = []
        for j in range(4):
            path, bad = odd_walk(rect, colouring, start_cuts[j], ends[j], types[(j - 1) % 4], types[j], sense, odd)
            if bad:
                i, s = bad[0]
                raise ScheduleInvalid(f'run rule: odd={odd} cut {j} pos {s} (walk index {i}, sense {sense})')
            walks.append(path)
    goal = tuple(len(w) - 1 for w in walks)
    pos = lambda st: [walks[j][st[j]] for j in range(4)]
    if _MEMO['enabled']:
        # m2: the criterion of a walk state is a pure function of the state within this call
        seen: dict[tuple, bool] = {}

        def valid(st):
            st = tuple(st)
            if st in seen:
                _STATS['valid_reuses'] += 1
                return seen[st]
            _STATS['valid_evaluations'] += 1
            seen[st] = k1_condition(rect, colouring, pos(st))
            return seen[st]
    else:
        valid = lambda st: k1_condition(rect, colouring, pos(st))
    start_state = (0, 0, 0, 0)
    if not valid(start_state):
        raise ScheduleInvalid('start configuration has k != 1')
    if schedule == 'sync':
        subsets = [s for r in range(4, 0, -1) for s in itertools.combinations(range(4), r)]
        parent = {start_state: None}
        frontier = [start_state]
        found = None
        while frontier and found is None:
            nxt = []
            for st in frontier:
                for sub in subsets:
                    if any(st[j] >= goal[j] for j in sub):
                        continue
                    ns = tuple(st[j] + (1 if j in sub else 0) for j in range(4))
                    if ns in parent or not valid(ns):
                        continue
                    parent[ns] = st
                    if ns == goal:
                        found = ns
                        break
                    nxt.append(ns)
                if found is not None:
                    break
            frontier = nxt
        if found is None:
            raise ScheduleInvalid('no synchronous schedule keeps k = 1')
        path = []
        st = found
        while st is not None:
            path.append(st)
            st = parent[st]
        states = path[::-1]
    else:
        js = list(range(4))
        st = list(start_state)
        states = [tuple(st)]
        for k, j in enumerate(js):
            while st[j] < goal[j]:
                st[j] += 1
                if valid(tuple(st)):
                    states.append(tuple(st))
                    continue
                # pair with the next single move of a later cut
                paired = False
                for j2 in js[k + 1:]:
                    if st[j2] < goal[j2]:
                        st[j2] += 1
                        if valid(tuple(st)):
                            states.append(tuple(st))
                            paired = True
                            break
                        st[j2] -= 1
                if not paired:
                    raise ScheduleInvalid(f'sequential schedule: cut {j} cannot move at walk index {st[j]}')
    out = []
    for st in states:
        cuts = pos(st)
        out.append({'cuts': list(cuts), 'spec': spec_from_cyclic_cuts(rect, cuts, types), 'walk_index': list(st)})
    return out


def perimeter_len(rect) -> int:
    u0, u1, v0, v1 = rect
    return 2 * (u1 - u0) + 2 * (v1 - v0)


# ── ROT construction ──────────────────────────────────────────────────────

def _check_rid(rid: tuple) -> tuple:
    if not (isinstance(rid, tuple) and len(rid) == 5):
        raise ValueError(f'rotation id must be a 5-tuple: {rid!r}')
    direction, case, variant, r_mid, recolour = rid
    if not (isinstance(variant, tuple) and len(variant) == 3):
        raise ValueError(f'BR_E variant must be (sched, sense, odd): {variant!r}')
    if (direction not in DIRECTIONS or case not in CASE_NAMES or tuple(variant) not in BR_VARIANTS
            or r_mid not in R_MID or recolour not in RECOLOUR):
        raise ValueError(f'rotation id outside the domain: {rid!r}')
    return rid


def rot_id_str(rid: tuple) -> str:
    direction, case, (sched, sense, odd), r_mid, recolour = _check_rid(rid)
    return f'{direction}{case}|BR:{sched},{sense},{odd}|r{r_mid}|{"recolour" if recolour else "keep"}'


def rot_id_parse(s: str) -> tuple:
    """Inverse of ``rot_id_str``; ``ValueError`` unless exactly four pipe fields, exactly three BR tokens
    (the former two-token ``BR:sync,CW`` form is rejected) and every value inside the domain."""
    fields = s.split('|')
    if len(fields) != 4:
        raise ValueError(f'rotation id needs 4 pipe fields: {s!r}')
    dc, br, r, rc = fields
    if len(dc) != 2 or not br.startswith('BR:') or not r.startswith('r') or rc not in ('recolour', 'keep'):
        raise ValueError(f'malformed rotation id: {s!r}')
    toks = br[3:].split(',')
    if len(toks) != 3:
        raise ValueError(f'BR field needs exactly 3 tokens (sched, sense, odd): {s!r}')
    try:
        r_mid = int(r[1:])
    except ValueError as ex:
        raise ValueError(f'malformed r_mid: {s!r}') from ex
    rid = (dc[0], dc[1], tuple(toks), r_mid, rc == 'recolour')
    _check_rid(rid)
    if rot_id_str(rid) != s:
        raise ValueError(f'non-canonical rotation id: {s!r}')
    return rid


def rot_ids() -> list[tuple]:
    return [(d, c, v, r, rc) for d in DIRECTIONS for c in CASE_NAMES for v in BR_VARIANTS for r in R_MID for rc in RECOLOUR]


def _nearest_ext_face(q: tuple, erect, direction: str, case_ext: Sequence[str]) -> str:
    """Type of the nearest extension face for a new qubit (ties L, B, R, T)."""
    u0, u1, v0, v1 = erect
    faces = {'N': ('L', 'T', 'R'), 'S': ('L', 'B', 'R'), 'W': ('B', 'L', 'T'), 'E': ('T', 'R', 'B')}[direction]
    types = dict(zip(faces, case_ext))
    dist = {'L': q[0] - u0, 'R': u1 - q[0], 'B': q[1] - v0, 'T': v1 - q[1]}
    best = min(dist[f] for f in faces)
    for f in SIDE_ORDER_NB:
        if f in faces and dist[f] == best:
            return types[f]
    raise ci.ToolError('no face')


def rot_segments(p: ci.Code, rid: tuple, *, occupied: Iterable[tuple] = (), legacy_walk: bool = False) -> dict[str, Any]:
    """ROT steps for an exchanged rectangle code P; returns steps (label, stages, code) and the final code.
    ``legacy_walk`` (diagnostic comparison only) uses the former colour-forced BR_E walk."""
    direction, case, variant, r_mid, recolour = _check_rid(rid)
    col = _colouring(p)
    rect = p.rect
    erect = workspace_rect(direction, rect)
    out: dict[str, Any] = {'rid': rot_id_str(rid), 'direction': direction, 'case': case, 'variant': list(variant),
                           'workspace': list(erect)}
    occ = set(occupied)
    e_sites = {(u, v) for u in range(erect[0], erect[1] + 1) for v in range(erect[2], erect[3] + 1)}
    e_sites |= {(u + .5, v + .5) for u in range(erect[0] - 1, erect[1] + 1) for v in range(erect[2] - 1, erect[3] + 1)}
    clash = sorted(e_sites & occ)
    if clash:
        out.update(status='occupancy_rejected', reason=f'workspace intersects the fixed neighbour / gap / seam region ({len(clash)} sites)',
                   clash_example=[list(x) for x in clash[:3]])
        return out
    pre = _rot_prefix(p, direction, case, tuple(variant), legacy_walk)
    out.update(pre['fields'])
    if not pre['constructed']:
        return out
    steps, final, new, resets, rows, cut_basis = pre['steps'], pre['final'], pre['new'], pre['resets'], pre['rows'], pre['cut_basis']
    if recolour:
        other = 'B' if col == 'A' else 'A'
        rec_code = ci.rect_code(*rect, other, 'standard', name=f'O:{direction}{case}:recolour')
        steps.append({'label': 'RECOLOUR', 'stages': [ci.stage_m(pn_tile_order(t.pauli for t in rec_code.tiles))], 'code': rec_code})
        final = rec_code
    out.update(status='constructed', steps=steps, final=final, n_steps=len(steps), n_new=len(new),
               cut_basis=cut_basis, reset_bases={str(q): b for q, b in resets}, br_cuts=[r['cuts'] for r in rows])
    out['stages'] = cert.scand_from_steps(steps, r_mid=r_mid, r_end=r_mid)
    out['schedule'] = cert.schedule_meta(out['stages'])
    out['stage_sha'] = stage_sha(out)
    return out


def _p_signature(p: ci.Code) -> tuple:
    """Every attribute of P read by the ROT prefix: name, rect, colouring, data order, tiles (Pauli and measure
    position, in order) and the logical X / Z."""
    return (p.name, tuple(p.rect), _colouring(p), tuple(p.data), tuple((t.pauli, t.measure) for t in p.tiles),
            p.logical_x, p.logical_z)


def _rot_prefix(p: ci.Code, direction: str, case: str, variant: tuple, legacy_walk: bool) -> dict[str, Any]:
    """m3: the cached ROT prefix (deep copy on every return; uncached under ``memo_disabled``)."""
    if not _MEMO['enabled']:
        return _rot_prefix_compute(p, direction, case, variant, legacy_walk)
    key = (_p_signature(p), direction, case, tuple(variant), bool(legacy_walk))
    hit = _PREFIX_CACHE.get(key)
    if hit is not None:
        _STATS['prefix_hits'] += 1
        _PREFIX_CACHE.move_to_end(key)
        return copy.deepcopy(hit)
    _STATS['prefix_misses'] += 1
    val = _rot_prefix_compute(p, direction, case, variant, legacy_walk)
    _PREFIX_CACHE[key] = val
    while len(_PREFIX_CACHE) > PREFIX_CACHE_SIZE:
        _PREFIX_CACHE.popitem(last=False)
    return copy.deepcopy(val)


def _rot_prefix_compute(p: ci.Code, direction: str, case: str, variant: tuple, legacy_walk: bool) -> dict[str, Any]:
    """delta rule, GROW_E, BR_E and CUT of ``rot_segments`` (unchanged operations and order).  ``fields``: the
    output fields in the original insertion order (including ``status`` / ``reason`` / ``step`` of an
    invalid construction)."""
    col = _colouring(p)
    rect = p.rect
    u0, u1, v0, v1 = rect
    w, h = u1 - u0 + 1, v1 - v0 + 1
    erect = workspace_rect(direction, rect)
    out: dict[str, Any] = {}
    invalid = lambda: {'constructed': False, 'fields': out}
    table = case_table(direction, w, h)
    row = table[case]
    res = resolve_cuts(erect, col, row)
    out['delta'] = res.get('choices')
    if not res['valid']:
        out.update(status='construction_invalid', reason=res['reason'])
        return invalid()
    start, types = res['cuts'], res['types']
    end = table['_end_zxzx']['cuts'] if tuple(types) == TYPES_ZXZX else table['_end']['cuts']
    out['start_cuts'] = start
    out['end_cuts'] = list(end)
    pe = perimeter_len(erect)
    ends_s = end_cuts_for_sense(end, variant[1], pe)
    out['walk_distances'] = [walk_distance(pe, start[j], ends_s[j], variant[1]) for j in range(4)]
    out['types'] = types
    out['ext_face_types'] = list(row['ext'])
    # GROW_E
    try:
        grown = ci.rect_code(*erect, col, boundary=spec_from_cyclic_cuts(erect, start, types), name=f'GROW_E:{direction}{case}')
    except (ci.RunConstructionError, ValueError) as ex:
        out.update(status='construction_invalid', reason=f'GROW_E: {str(ex)[:120]}')
        return invalid()
    new = sorted(set(grown.data) - set(p.data))
    resets = [(q, _nearest_ext_face(q, erect, direction, row['ext'])) for q in new]
    g_stages = [ci.stage_r(resets), ci.stage_m(pn_tile_order(t.pauli for t in grown.tiles if t.pauli not in p.tile_paulis))]
    logs = cert.tracked_logicals(p, g_stages, monitored=grown)
    if logs is None:
        out.update(status='construction_invalid', reason='GROW_E lost a logical')
        return invalid()
    grown = ci.Code(grown.name, grown.data, grown.tiles, logs[0], logs[1], erect)
    steps = [{'label': f'GROW_E:{direction}{case}', 'stages': g_stages, 'code': grown}]
    # BR_E
    try:
        rows = br_codes(erect, col, start, end, types, variant, legacy_walk=legacy_walk)
    except (ci.ToolError, ValueError) as ex:
        out.update(status='construction_invalid', reason=f'BR_E: {str(ex)[:120]}')
        return invalid()
    prev = grown
    all_stages = list(g_stages)
    for t, r in enumerate(rows[1:], 1):
        try:
            code = ci.rect_code(*erect, col, boundary=r['spec'], name=f'BR_E:t{t}')
        except (ci.RunConstructionError, ValueError) as ex:
            out.update(status='construction_invalid', reason=f'BR_E step {t}: {str(ex)[:120]}', step=t)
            return invalid()
        new_tiles = [x.pauli for x in code.tiles if x.pauli not in prev.tile_paulis]
        if ci.code_check(code)['k'] != 1:
            out.update(status='construction_invalid', reason=f'BR_E step {t}: k != 1', step=t)
            return invalid()
        if new_tiles:
            stages = [ci.stage_m(pn_tile_order(new_tiles))]
            all_stages += stages
            logs = cert.tracked_logicals(p, all_stages, monitored=code)
            if logs is None:
                out.update(status='construction_invalid', reason=f'BR_E step {t} lost a logical')
                return invalid()
            code = ci.Code(code.name, code.data, code.tiles, logs[0], logs[1], erect)
            steps.append({'label': f'BR_E:t{t}', 'stages': stages, 'code': code})
        prev = code
    standard = ci.rect_code(*erect, col, 'standard')
    if prev.tile_paulis != standard.tile_paulis:
        out.update(status='construction_invalid', reason='BR_E end differs from (colouring, standard) on the workspace')
        return invalid()
    # CUT
    cut_basis = 'X' if direction in ('N', 'S') else 'Z'
    cut = ci.stage_m([ci.pauli([(q, cut_basis)]) for q in new])
    final = ci.rect_code(*rect, col, 'standard', name=f'O:{direction}{case}')
    steps.append({'label': 'CUT', 'stages': [cut], 'code': final})
    return {'constructed': True, 'fields': out, 'steps': steps, 'final': final, 'new': new, 'resets': resets, 'rows': rows,
            'cut_basis': cut_basis}


def stage_sha(seg: dict[str, Any]) -> str:
    """D2 de-duplication / cache key of a constructed ROT: SHA-256 of its full operation list (stages with
    round indices), the per-step code stabilisers and the final code (rect, colouring tiles, logicals).  Two
    rotation ids share it iff they execute the same operations and end on the same code."""
    sig = {'schedule': seg['schedule']['sha256'],
           'steps': [[s['label'], sorted(map(str, s['code'].tile_paulis))] for s in seg['steps']],
           'final': [list(seg['final'].rect), sorted(map(str, seg['final'].tile_paulis)),
                     str(seg['final'].logical_x), str(seg['final'].logical_z)]}
    return ci._sha(str(sig))


def dedup_by_stage_sha(segs: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Keep the first constructed segment (in the given order) of every stage SHA; ``dedup_of`` maps every
    merged rotation id to the kept one."""
    kept: list[dict[str, Any]] = []
    first: dict[str, str] = {}
    dedup_of: dict[str, str] = {}
    for s in segs:
        key = s['stage_sha']
        if key in first:
            dedup_of[s['rid']] = first[key]
        else:
            first[key] = s['rid']
            kept.append(s)
    return kept, dedup_of


def pn_tile_order(paulis: Iterable[tuple]) -> list[tuple]:
    return sorted(set(paulis), key=lambda p: (ci.p_basis(p) != 'Z', p))


def _colouring(code: ci.Code) -> str:
    for t in code.tiles:
        if len(t.pauli) == 4 and t.measure is not None:
            return 'A' if t.basis == ci.colour_basis(t.measure[0], t.measure[1], 'A') else 'B'
    raise ci.ToolError('no bulk tile')


def step_static_distances(steps: Sequence[dict[str, Any]], *, required: int) -> dict[str, Any]:
    rows = []
    ok = True
    for s in steps:
        chk = ci.code_check(s['code'])
        if not chk['valid_k1']:
            rows.append({'label': s['label'], 'k': chk['k'], 'status': 'not_k1'})
            ok = False
            continue
        d = ci.code_distances(s['code'], brute=False, stim_cross=False)
        row = {'label': s['label'], 'dX': d['X'].get('value'), 'dZ': d['Z'].get('value'),
               'status': {k: d[k].get('status') for k in 'XZ'}}
        rows.append(row)
        if not all(d[k].get('status') == 'exact' and (d[k].get('value') or 0) >= required for k in 'XZ'):
            ok = False
    return {'rows': rows, 'all_exact_ge_required': ok, 'required': required}


def evaluate_rot(p: ci.Code, rid: tuple, *, required: int, occupied: Iterable[tuple] = (), with_window: bool = True) -> dict[str, Any]:
    """D1 validity (+ occupancy) then P1 per step, identity certificate and the P2 window of the ROT."""
    seg = rot_segments(p, rid, occupied=occupied)
    if seg['status'] != 'constructed':
        return seg
    seg['p1_steps'] = step_static_distances(seg['steps'], required=required)
    final = seg['final']
    stages = seg['stages']
    if with_window:
        prog = [pw.prep(p, [(cert.REF, p.logical_x, p.logical_z)], 'P'), pw.body(stages, 'rot')]
        term = [('X', pw.ref_pauli(cert.REF, 'X', final.logical_x)), ('Z', pw.ref_pauli(cert.REF, 'Z', final.logical_z))]
        ev = pw.evaluate(prog, final_codes=[final], terminal=term, required=required, both_endpoints=False, search=False)
        seg['window'] = {k: v for k, v in ev.items() if k != 'summary'}
        try:
            built = cert.run_window(p, stages, final, noise=None)
            idr = cert.analyse_window(built, None, verify=False, with_m3=True)
            seg['identity'] = {'status': idr.get('status'), 'classification': idr.get('classification'), 'C': idr.get('C'),
                               'S_R': idr.get('S_R'), 'G_tool_ok': idr.get('G_tool', {}).get('ok')}
        except (ci.ToolError, cert.ToolMismatch, ValueError) as ex:
            seg['identity'] = {'status': 'tool_failure', 'reason': str(ex)[:200]}
        passes = ev.get('all_pass', False) and seg['p1_steps']['all_exact_ge_required'] and seg['identity'].get('classification') == 'identity'
        if ev.get('status') == 'information_loss' or seg['identity'].get('classification') not in ('identity', None):
            seg['result'] = 'failed'
        elif passes:
            seg['result'] = 'pass'
        elif any(v.get('status') == 'failed' for v in ev.get('observables', {}).values()) or not seg['p1_steps']['all_exact_ge_required']:
            seg['result'] = 'failed'
        else:
            seg['result'] = 'unresolved'
    seg.pop('steps', None)
    seg.pop('final', None)
    seg.pop('stages', None)
    return seg


def domain_counts(p: ci.Code, *, occupied: Iterable[tuple] = (), required: int = 15) -> dict[str, Any]:
    """D0 formula, D1 after validity and occupancy (with reasons, per BR_E variant), D2 = stage-SHA
    de-duplication with ``dedup_of`` (certification is left to the bundle search)."""
    ids = rot_ids()
    d1 = 0
    reasons: dict[str, int] = {}
    per_direction: dict[str, int] = {}
    per_variant: dict[str, dict[str, int]] = {}
    constructed = []
    for rid in ids:
        seg = rot_segments(p, rid, occupied=occupied)
        st = seg['status']
        vkey = ','.join(rid[2])
        pv = per_variant.setdefault(vkey, {'constructed': 0, 'construction_invalid': 0, 'occupancy_rejected': 0})
        pv[st] = pv.get(st, 0) + 1
        if st == 'constructed':
            d1 += 1
            per_direction[rid[0]] = per_direction.get(rid[0], 0) + 1
            constructed.append(seg)
        else:
            key = f"{st}:{seg.get('reason', '')[:40]}"
            reasons[key] = reasons.get(key, 0) + 1
    kept, dedup_of = dedup_by_stage_sha(constructed)
    return {'D0': len(ids), 'D0_formula': D0_FORMULA, 'D1_valid': d1, 'D1_per_direction': per_direction,
            'D1_per_variant': per_variant, 'rejections': reasons, 'D2_distinct': len(kept), 'dedup_of': dedup_of}


def legacy_comparison(p: ci.Code, *, occupied: Iterable[tuple] = ()) -> dict[str, Any]:
    """NON-ADOPTED diagnostic: per (direction, case, sched, sense) at r_mid = 2 without RECOLOUR (the BR_E
    constructibility does not depend on r_mid / RECOLOUR), the former colour-forced walk (384 domain) against
    the Stage-1 first / last walks.  ``lost``: the legacy walk constructed, neither first nor last does;
    ``gained``: the legacy walk did not construct, first or last does; ``changed_path``: both construct with
    different cut paths.  Never used to adopt or reject a candidate."""
    rows = []
    for direction in DIRECTIONS:
        for case in CASE_NAMES:
            for sched in SCHEDULES:
                for sense in SENSES:
                    leg = rot_segments(p, (direction, case, (sched, sense, 'first'), 2, False), occupied=occupied, legacy_walk=True)
                    new = {odd: rot_segments(p, (direction, case, (sched, sense, odd), 2, False), occupied=occupied) for odd in ODD_RULES}
                    row = {'key': f'{direction}{case}|{sched},{sense}', 'legacy': leg['status'],
                           'legacy_reason': None if leg['status'] == 'constructed' else str(leg.get('reason'))[:120]}
                    for odd, s in new.items():
                        row[odd] = s['status']
                        row[f'{odd}_reason'] = None if s['status'] == 'constructed' else str(s.get('reason'))[:120]
                        row[f'{odd}_cuts'] = s.get('br_cuts')
                    row['legacy_cuts'] = leg.get('br_cuts')
                    any_new = any(new[o]['status'] == 'constructed' for o in ODD_RULES)
                    row['lost'] = leg['status'] == 'constructed' and not any_new
                    row['gained'] = leg['status'] != 'constructed' and any_new
                    row['first_last_differ'] = (all(new[o]['status'] == 'constructed' for o in ODD_RULES)
                                                and new['first']['stage_sha'] != new['last']['stage_sha'])
                    row['changed_path'] = (leg['status'] == 'constructed' and any_new
                                           and all(new[o].get('br_cuts') != leg.get('br_cuts') for o in ODD_RULES
                                                   if new[o]['status'] == 'constructed'))
                    rows.append(row)
    summ = {k: sum(1 for r in rows if r[k]) for k in ('lost', 'gained', 'first_last_differ', 'changed_path')}
    summ['legacy_constructed'] = sum(1 for r in rows if r['legacy'] == 'constructed')
    summ['new_constructed'] = {o: sum(1 for r in rows if r[o] == 'constructed') for o in ODD_RULES}
    return {'use': 'diagnostic_not_adopted', 'rect': list(p.rect), 'colouring': _colouring(p), 'rows': rows, 'summary': summ}


# ── fixtures ──────────────────────────────────────────────────────────────

PLAN_REDUCED = {   # plan-24 section 7 hand values (p = 16); 'd' / 'dp' mark delta / delta'
    'N': {'e': [0, ('d', 3), ('dp', 11), 14], 'a': [0, 6, ('dp', 11), 14], 'b': [0, ('d', 3), 8, 14], 'c': [0, ('d', 3), 6, 14],
          'd': [0, 8, ('dp', 11), 14], 'f': [0, 6, 8, 14], '_end': [6, 8, 14, 16]},
    'S': {'e': [('d', 3), 6, 8, ('dp', 10)], 'a': [0, 6, 8, ('dp', 10)], 'b': [('d', 3), 6, 8, 14], 'c': [0, ('d', 3), 6, 8],
          'd': [6, 8, ('dp', 10), 14], 'f': [0, 6, 8, 14], '_end': [6, 8, 14, 16]},
    'W': {'e': [8, 10, ('d', 13), ('dp', 21)], 'a': [8, 10, 16, ('dp', 21)], 'b': [8, 10, ('d', 13), 18], 'c': [8, 10, ('d', 13), 16],
          'd': [8, 10, 18, ('dp', 21)], 'f': [8, 10, 16, 18], '_end': [10, 16, 18, 24]},
    'E': {'e': [0, 2, ('d', 5), ('dp', 13)], 'a': [0, 2, 8, ('dp', 13)], 'b': [0, 2, ('d', 5), 10], 'c': [0, 2, ('d', 5), 8],
          'd': [0, 2, 10, ('dp', 13)], 'f': [0, 2, 8, 10], '_end': [2, 8, 10, 16]},
}
PLAN_FULL = {'N': {'e': [0, ('d', 15), ('dp', 59), 74], '_end': [30, 44, 74, 88]},
             'W': {'d': [44, 58, 102, ('dp', 117)], '_end': [58, 88, 102, 132]}}


def _norm(cuts) -> list:
    """Cut list with delta markers in a canonical ``[marker, base]`` form (markers are the str element)."""
    out = []
    for c in cuts:
        if isinstance(c, tuple):
            mark = next(x for x in c if isinstance(x, str))
            base = next(x for x in c if not isinstance(x, str))
            out.append([mark, base])
        else:
            out.append(c)
    return out


def fixtures() -> dict[str, Any]:
    """Reduced 3x7 (N/S) and 7x3 (W/E) hand tables, the 15x15 spot checks, exclusions, delta rule, RECOLOUR
    2x3, domain counts, occupancy rejection, CUT origin kept, negatives (H map, logical loss, colour rule,
    wrong end cuts)."""
    out: dict[str, Any] = {}
    rows = {}
    ok_tables = True
    for direction in DIRECTIONS:
        w, h = (3, 3)
        tab = case_table(direction, w, h)
        got = {k: _norm(v['cuts']) for k, v in tab.items() if not k.startswith('_')}
        got['_end'] = list(tab['_end']['cuts'])
        want = {k: _norm(v) if k != '_end' else v for k, v in PLAN_REDUCED[direction].items()}
        rows[direction] = {'got': got, 'want': want, 'equal': got == want, 'p': perimeter_len(workspace_rect(direction, (0, 2, 0, 2)))}
        ok_tables &= got == want and rows[direction]['p'] == 16
    out['reduced_tables'] = rows
    full = {}
    for direction, cases in PLAN_FULL.items():
        tab = case_table(direction, 15, 15)
        got = {k: (_norm(tab[k]['cuts']) if k != '_end' else list(tab['_end']['cuts'])) for k in cases}
        want = {k: (_norm(v) if k != '_end' else v) for k, v in cases.items()}
        full[direction] = {'got': got, 'want': want, 'equal': got == want}
        ok_tables &= got == want
    out['full_spot_checks'] = full
    out['excluded'] = {d: excluded_combinations(d) for d in DIRECTIONS}
    ok_excl = all(sorted(v.values()) == [2, 6] for v in out['excluded'].values())
    # delta rule on the 3x3 exchanged A patch: the first value pair in DELTA_ORDER that keeps the run rule
    # and k = 1 is chosen (order recorded); cases without any valid pair are recorded as invalid
    p = ci.rect_code(0, 2, 0, 2, 'A', 'exchanged', name='P')
    delta_rows = {}
    for direction in DIRECTIONS:
        for case in CASE_NAMES:
            row = case_table(direction, 3, 3)[case]
            if not any(isinstance(cc, tuple) for cc in row['cuts']):
                continue
            res = resolve_cuts(workspace_rect(direction, p.rect), 'A', row)
            delta_rows[f'{direction}{case}'] = {'valid': res['valid'], 'cuts': res.get('cuts'), 'chosen': [c['chosen'] for c in res.get('choices', [])],
                                                'tried': [t['deltas'] for t in res['tried']][:3], 'reason': res.get('reason')}
    out['delta_rule'] = delta_rows
    valid_delta = [v for v in delta_rows.values() if v['valid']]
    ok_delta = bool(valid_delta) and all(all(x == 0 for x in v['tried'][0]) for v in delta_rows.values()) \
        and all(cut_config_valid(workspace_rect(k[0], p.rect), 'A', v['cuts'], case_table(k[0], 3, 3)[k[1]]['types'])[0]
                for k, v in delta_rows.items() if v['valid'])
    # reduced construction: every direction / case / sense / odd rule at r_mid 2 without recolour (sync and
    # seq); statuses, reasons, cuts, walk distances and stage SHA
    red = {}
    red_segs = {}
    for direction in DIRECTIONS:
        for case in CASE_NAMES:
            for sched in SCHEDULES:
                for sense in SENSES:
                    for odd in ODD_RULES:
                        seg = rot_segments(p, (direction, case, (sched, sense, odd), 2, False))
                        key = f'{direction}{case}|{sched},{sense},{odd}'
                        red_segs[key] = seg
                        red[key] = {'status': seg['status'], 'reason': seg.get('reason'), 'n_steps': seg.get('n_steps'),
                                    'start': seg.get('start_cuts'), 'end': seg.get('end_cuts'), 'walk_distances': seg.get('walk_distances'),
                                    'br_cuts': seg.get('br_cuts'), 'stage_sha': seg.get('stage_sha')}
    out['reduced_constructions'] = red
    out['odd_axis'] = odd_axis_report(red)
    ok_odd = out['odd_axis']['ok']
    out['odd_semantics'] = {'implementation': check_odd_semantics(odd_walk), 'label_only_negative': check_odd_semantics(_label_only_walk)}
    ok_odd_sem = out['odd_semantics']['implementation']['ok'] and not out['odd_semantics']['label_only_negative']['ok']
    # rotation-id grammar: round trip for all 768 ids; former / malformed forms rejected
    out['rid_grammar'] = rid_grammar_check()
    ok_rid = out['rid_grammar']['ok']
    # exact k = 1 criterion vs code_check on every run-rule-valid 4-cut configuration of the 3x7 / 7x3 workspaces
    out['k1_criterion_exhaustive'] = {d_: k1_criterion_exhaustive(workspace_rect(d_, p.rect), 'A') for d_ in ('N', 'W')}
    ok_k1 = all(v['agreement'] for v in out['k1_criterion_exhaustive'].values())
    # reduced ROT certification (sync, r_mid 2): every constructed sense/case keeps k = 1 on every step and an
    # identity logical map; the per-step static distances and the window values are recorded (the toy's
    # 3-wide workspace cannot keep its distance through the rotation; values are results, not a gate)
    cert_rows = {}
    seen_sha = set()
    for key, seg in red_segs.items():
        if seg['status'] != 'constructed' or not key.split('|')[1].startswith('sync,') or seg['stage_sha'] in seen_sha:
            continue
        seen_sha.add(seg['stage_sha'])
        ev = evaluate_rot(p, rot_id_parse(seg['rid']), required=2)
        cert_rows[key] = {'result': ev.get('result'), 'identity': ev.get('identity', {}).get('classification'),
                          'p1': ev.get('p1_steps', {}).get('all_exact_ge_required'),
                          'p1_rows': [{k: r.get(k) for k in ('label', 'k', 'dX', 'dZ')} for r in ev.get('p1_steps', {}).get('rows', [])],
                          'window': {k: [v.get('status'), v.get('value')] for k, v in ev.get('window', {}).get('observables', {}).items()}}
    out['reduced_certification'] = cert_rows
    out['cw_constructed'] = sorted(k for k in red if ',CW,' in k and red[k]['status'] == 'constructed')
    ok_cert = (bool(cert_rows) and all(v['identity'] == 'identity' for v in cert_rows.values())
               and all(all(r.get('k') in (None, 1) for r in v['p1_rows']) for v in cert_rows.values())
               and not out['cw_constructed'])
    # RECOLOUR 2x3 hand fixture: A standard -> B standard keeps X/Z (identity), 2x3 has distances (3, 2)
    small = ci.rect_code(0, 1, 0, 2, 'A', 'standard', name='2x3A')
    other = ci.rect_code(0, 1, 0, 2, 'B', 'standard', name='2x3B')
    st_rc = [ci.stage_m(pn_tile_order(t.pauli for t in other.tiles))]
    fl = cert.logical_flows(small, st_rc, other)
    out['recolour_2x3'] = {'logical_map': fl.get('logical_map'), 'n_tiles_measured': len(st_rc[0]['paulis']),
                           'distances_A': {k: ci.code_distances(small)[k].get('value') for k in 'XZ'},
                           'distances_B': {k: ci.code_distances(other)[k].get('value') for k in 'XZ'}}
    ok_rec = out['recolour_2x3']['logical_map'] == {'X': 'X', 'Z': 'Z', 'Y': 'Y'}
    # domain counts and occupancy rejection (an upper neighbour occupying the rows above P)
    occ = {(u, v) for u in range(-1, 4) for v in range(4, 12)}
    dc = domain_counts(p, occupied=occ, required=3)
    out['domain_counts'] = dc
    ok_dom = dc['D0'] == 768 == D0 and 'N' not in dc['D1_per_direction'] and dc['D1_valid'] > 0 \
        and any(k.startswith('occupancy_rejected') for k in dc['rejections']) \
        and set(dc['D1_per_variant']) == {','.join(v) for v in BR_VARIANTS} \
        and dc['D2_distinct'] + len(dc['dedup_of']) == dc['D1_valid'] \
        and all(k != v and v not in dc['dedup_of'] for k, v in dc['dedup_of'].items())
    # CUT keeps the origin: final rect == P rect (the first constructed case)
    seg = next((s for s in red_segs.values() if s['status'] == 'constructed'), {'status': 'none'})
    out['cut_origin'] = {'status': seg['status'], 'rid': seg.get('rid'), 'final_rect': list(seg['final'].rect) if seg['status'] == 'constructed' else None,
                         'ok': seg['status'] == 'constructed' and seg['final'].rect == p.rect}
    # negatives: (1) H map is not identity; (2) logical loss (measure a logical) -> information_loss;
    # (3) colour-rule violation -> RunConstructionError; (4) wrong end cuts -> end differs from standard
    std = ci.rect_code(0, 2, 0, 2, 'A', 'standard')
    tr = ci.channel_certificate(std, [ci.stage_u([('H', list(std.data))])], ci.xz_flip(std))
    tr.pop('_tracker')
    neg: dict[str, Any] = {'H_map': {'map': tr['logical_map'], 'rejected': tr['logical_map'] != {'X': 'X', 'Z': 'Z', 'Y': 'Y'}}}
    loss = cert.tracked_logicals(p, [ci.stage_m([p.logical_z])])
    neg['logical_loss'] = {'rejected': loss is None}
    try:
        ci.rect_code(0, 2, 0, 6, 'A', boundary=spec_from_cyclic_cuts((0, 2, 0, 6), [0, 3, 8, 14], TYPES_XZXZ))
        neg['colour_rule'] = {'rejected': False}
    except ci.RunConstructionError:
        neg['colour_rule'] = {'rejected': True}
    good_seg = seg if seg['status'] == 'constructed' else None
    if good_seg is None:
        neg['wrong_end_cuts'] = {'rejected': False, 'reason': 'no constructed case to derive the fixture from'}
    else:
        wrect = workspace_rect(good_seg['direction'], p.rect)
        wrong_end = [c + 1 for c in good_seg['end_cuts']]          # end cuts shifted by one slot (not corners)
        try:
            rows_w = br_codes(wrect, 'A', good_seg['start_cuts'], wrong_end, good_seg['types'], tuple(good_seg['variant']))
            last = ci.rect_code(*wrect, 'A', boundary=rows_w[-1]['spec']) if _spec_ok(wrect, rows_w[-1]['spec']) else None
            rejected = last is None or last.tile_paulis != ci.rect_code(*wrect, 'A', 'standard').tile_paulis
        except ScheduleInvalid:
            rejected = True
        neg['wrong_end_cuts'] = {'rejected': rejected, 'case': good_seg['rid'], 'end_cuts': wrong_end}
    # (5) a k != 1 configuration (one cut moved by a single slot) fails the exact criterion and code_check
    if good_seg is not None:
        wrect = workspace_rect(good_seg['direction'], p.rect)
        bad_cuts = list(good_seg['start_cuts'])
        bad_cuts[1] += 1
        try:
            code_bad = ci.rect_code(*wrect, 'A', boundary=spec_from_cyclic_cuts(wrect, bad_cuts, good_seg['types']))
            k_bad = ci.code_check(code_bad)['k']
        except (ci.RunConstructionError, ci.ToolError, ValueError):
            k_bad = None
        neg['k1_criterion'] = {'rejected': not k1_condition(wrect, 'A', bad_cuts) and k_bad != 1, 'k': k_bad,
                               'criterion_on_start': k1_condition(wrect, 'A', good_seg['start_cuts'])}
    out['negatives'] = neg
    ok_neg = all(v['rejected'] for v in neg.values())
    out['ok'] = (ok_tables and ok_excl and ok_delta and ok_cert and ok_rec and ok_dom and out['cut_origin']['ok'] and ok_neg
                 and ok_k1 and ok_odd and ok_odd_sem and ok_rid)
    out['checks'] = {'tables': ok_tables, 'exclusions': ok_excl, 'delta': ok_delta, 'certification': ok_cert, 'recolour': ok_rec,
                     'domain': ok_dom, 'cut_origin': out['cut_origin']['ok'], 'negatives': ok_neg, 'k1_criterion': ok_k1,
                     'odd_axis': ok_odd, 'odd_semantics': ok_odd_sem, 'rid_grammar': ok_rid}
    return out


def odd_axis_report(red: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Consistency of the odd axis over constructions keyed ``{dir}{case}|{sched},{sense},{odd}``:
    * every invalid variant carries a reason; a run-rule rejection names its odd rule;
    * when every walk distance is even, first and last have the same stage SHA (merged by D2);
    * when first and last both construct with different cut paths, their stage SHAs differ (the cache /
      de-duplication key reflects the odd rule);
    * ``exactly_one`` lists the pairs where exactly one odd rule constructs and the other is rejected by the run
      rule (the colour-matching side only).  It is a recorded result, not a requirement: in the reduced 3x3
      family every odd-distance start already fails the delta / start rule, so it may be empty (the walk-level
      first / last behaviour is checked by the hand fixture of the test)."""
    pairs: dict[str, dict[str, Any]] = {}
    for key, row in red.items():
        head, var = key.split('|')
        sched, sense, odd = var.split(',')
        pairs.setdefault(f'{head}|{sched},{sense}', {})[odd] = row
    problems, exactly_one, even_merged, differ = [], [], [], []
    for k, pr in pairs.items():
        f, l = pr['first'], pr['last']
        for odd, row in (('first', f), ('last', l)):
            if row['status'] != 'constructed' and not row.get('reason'):
                problems.append(f'{k}/{odd}: invalid without reason')
            if row['status'] != 'constructed' and 'run rule: odd=' in str(row.get('reason')) and f'odd={odd}' not in str(row.get('reason')):
                problems.append(f'{k}/{odd}: run-rule reason names the wrong odd rule')
        dist = f.get('walk_distances') or l.get('walk_distances')
        if dist is not None and all(x % 2 == 0 for x in dist):
            if f['status'] != l['status'] or (f['status'] == 'constructed' and f['stage_sha'] != l['stage_sha']):
                problems.append(f'{k}: even distances but first / last differ')
            elif f['status'] == 'constructed':
                even_merged.append(k)
        if f['status'] == l['status'] == 'constructed' and f['br_cuts'] != l['br_cuts']:
            if f['stage_sha'] == l['stage_sha']:
                problems.append(f'{k}: different cut paths share a stage SHA')
            differ.append(k)
        sts = {o: pr[o]['status'] for o in ODD_RULES}
        if sorted(sts.values()) == ['construction_invalid', 'constructed']:
            bad = next(o for o in ODD_RULES if sts[o] != 'constructed')
            if f'run rule: odd={bad}' in str(pr[bad].get('reason')):
                exactly_one.append(k)
    return {'pairs': len(pairs), 'problems': problems, 'exactly_one_by_run_rule': exactly_one, 'even_distance_merged': even_merged,
            'first_last_differ': differ, 'ok': not problems and bool(even_merged)}


ODD_SEMANTICS_CASES = (
    # (start, end, sense, d, expected first walk, expected last walk) on the p = 40 perimeter; hand values
    (1, 6, 'CW', 5, [1, 2, 4, 6], [1, 3, 5, 6]),
    (5, 0, 'CCW', 5, [5, 4, 2, 0], [5, 3, 1, 0]),
    (2, 8, 'CW', 6, [2, 4, 6, 8], [2, 4, 6, 8]),
    (38, 3, 'CW', 5, [38, 39, 1, 3], [38, 0, 2, 3]),
)


def check_odd_semantics(walk_fn) -> dict[str, Any]:
    """Hand cases of the Stage-1 odd rule on an 11 x 11 workspace (p = 40): ``walk_fn(rect, colouring, start,
    end, t_before, t_after, sense, odd)`` must return the hand walk for first and last (positions modulo p;
    the run-rule check is not part of this fixture).  A label-only implementation (first == last for an odd
    distance) fails."""
    rect = (0, 10, 0, 10)
    rows, ok = [], perimeter_len(rect) == 40
    for start, end, sense, d, want_f, want_l in ODD_SEMANTICS_CASES:
        got = {}
        for odd in ODD_RULES:
            try:
                got[odd] = list(walk_fn(rect, 'A', start, end, 'X', 'Z', sense, odd)[0])
            except Exception as ex:          # noqa: BLE001 -- any failure of the walk under test is a mismatch
                got[odd] = f'{type(ex).__name__}: {ex}'
        good = got['first'] == want_f and got['last'] == want_l and (d % 2 == 0 or got['first'] != got['last'])
        rows.append({'start': start, 'end': end, 'sense': sense, 'd': d, 'got': got, 'want': {'first': want_f, 'last': want_l},
                     'ok': good})
        ok &= good
    return {'rows': rows, 'ok': ok}


def _label_only_walk(rect, colouring, start, end, t_before, t_after, sense, odd):
    """NEGATIVE CONTROL: a variant that carries the odd label but ignores it (always ``last``)."""
    return odd_walk(rect, colouring, start, end, t_before, t_after, sense, 'last')


def rid_grammar_check() -> dict[str, Any]:
    ids = rot_ids()
    strs = [rot_id_str(r) for r in ids]
    roundtrip = all(rot_id_parse(s) == r for s, r in zip(strs, ids)) and all(rot_id_str(rot_id_parse(s)) == s for s in strs)
    bad_forms = ['Ne|BR:sync,CW|r2|keep', 'Ne|BR:sync,CW,first,x|r2|keep', 'Ne|BR:sync,CW,middle|r2|keep',
                 'Ne|BR:sync,UP,first|r2|keep', 'Ne|BR:sync,CW,first|r3|keep', 'Xe|BR:sync,CW,first|r2|keep',
                 'Ne|BR:sync,CW,first|r2', 'Ne|BR:sync,CW,first|r2|keep|x', 'Ne|BR:sync,CW,first|r2|maybe']
    rejected = {}
    for s in bad_forms:
        try:
            rot_id_parse(s)
            rejected[s] = False
        except ValueError:
            rejected[s] = True
    return {'n_ids': len(ids), 'unique': len(set(strs)) == len(strs) == D0, 'roundtrip': roundtrip, 'rejected': rejected,
            'ok': len(ids) == D0 == 768 and len(set(strs)) == len(strs) and roundtrip and all(rejected.values())}


def k1_criterion_exhaustive(rect, colouring: str) -> dict[str, Any]:
    """Every 4-cut configuration (c0 < c1 < c2 < c3 < p, both type patterns) that satisfies the run rule and
    builds: ``k1_condition`` must equal ``code_check(k) == 1``."""
    p = perimeter_len(rect)
    n_cfg = n_k1 = n_disagree = 0
    interior_k1 = 0
    corners = set(_corner_positions(rect))
    for types in (TYPES_XZXZ, TYPES_ZXZX):
        for cuts in itertools.combinations(range(p), 4):
            if not all(local_cut_ok(rect, colouring, cuts[j], types[(j - 1) % 4], types[j]) for j in range(4)):
                continue
            try:
                code = ci.rect_code(*rect, colouring, boundary=spec_from_cyclic_cuts(rect, list(cuts), types))
            except (ci.RunConstructionError, ci.ToolError, ValueError):
                continue
            n_cfg += 1
            k = ci.code_check(code)['k']
            crit = k1_condition(rect, colouring, cuts)
            if k == 1:
                n_k1 += 1
                if any(c not in corners for c in cuts):
                    interior_k1 += 1
            if crit != (k == 1):
                n_disagree += 1
    return {'p': p, 'configurations': n_cfg, 'k1': n_k1, 'k1_with_interior_cut': interior_k1, 'disagreements': n_disagree,
            'agreement': n_disagree == 0 and n_cfg > 0}


def _corner_positions(rect) -> list[int]:
    slots = ci.side_slots(*rect)
    out, k = [], 0
    for s in ci.SIDES:
        out.append(k)
        k += len(slots[s])
    return out


def _spec_ok(rect, spec) -> bool:
    try:
        ci.rect_code(*rect, 'A', boundary=spec)
        return True
    except (ci.RunConstructionError, ValueError):
        return False
