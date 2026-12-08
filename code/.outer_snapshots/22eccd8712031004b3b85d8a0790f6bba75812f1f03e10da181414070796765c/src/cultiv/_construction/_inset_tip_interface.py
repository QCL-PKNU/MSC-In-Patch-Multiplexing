"""Static grafted-interface search for the inward IC placement (plan R15, Phase I).

This module investigates, at the STABILIZER level only, whether the
non-shingle part ``R`` of the paper hybrid code
``make_hybrid_color_surface_code(dcolor, 15, 'right')`` can be translated by
an inward shift ``s`` into the fixed d=15 surface-code patch ``P`` and
re-stitched to ``P`` by re-choosing the patch tiles around the moved region.
It does NOT build circuits, schedules, flows, noise models or decoders; a
``found`` result is a stabilizer-level candidate and a Phase-II circuit design
is still required for the original objective.  Search limits reached mean
"unresolved", never "impossible".

Definitions (plan section 2; all sets are order independent)
----------------------------------------------------------
P      patch code (``make_surface_code(15,15)``; parity ``P15p`` swaps X<->Z of
       every patch tile).  D_P = patch data sites, A_P = patch measure sites.
R      tiles of H without ``cycle=shingle`` / ``cycle=shingle-boundary`` flags.
R+s    R translated by the physical shift ``s``.  data(R+s), anc_full(R+s)
       (measure sites of data-carrying tiles), anc_ph(R+s) (measure sites of
       ``data_qubits=[None]`` placeholders), sites(R+s) = all of them.
C_a    = D_P ∩ anc(R+s) (patch data now used as ancilla);
C_d    = A_P ∩ data(R+s).
N1     = {p ∈ D_P ∪ A_P : p ∉ sites(R+s), Chebyshev (u,v) distance ≤ 1 to
       some site of R+s};  sliver S = N1 ∩ D_P.
Drop   = {t ∈ P : m(t) ∈ sites(R+s)}
Q_patch= {t ∈ P : m(t) ∈ N1} ∪ {t ∈ P : data(t) ∩ C_a ≠ ∅}
Q_eff  = Q_patch minus Drop;  F_patch = P minus Q_eff minus Drop;  F = R+s(data) ∪ F_patch
D_univ = data(R+s) ∪ (D_P minus anc(R+s));  A_fixed = anc_full(R+s) ∪ m(F_patch)
M      = (N1 ∩ A_P) ∪ anc_ph(R+s)           (replaceable measurement sites)
E_H    = standard P15 measure-data edges ∪ actual two-qubit gate edges of the
       four paper-layout E2E circuits (unshifted);  N_H(m) = E_H neighbours.

Candidate grammar (plan 2.6, shared by generator, verifier and artifact
verification): per measurement site 'none' or exactly one tile.
  S: m ∈ M, support ⊆ D_univ ∩ N_H(m), |support| ∈ [2, 4].
  B: X@m and Z@m+b (b = bell direction, +1 for corner 0), m and m+b ∈ M and
     free, {m, m+b} ∈ E_H, each support ⊆ D_univ ∩ (N_H(m) ∪ N_H(m+b)),
     |support| ∈ [2, 6]; the two supports are independent.
Dedup key = (measure sites, Bell pairing, bases, supports).

Search (plan 2.7): DFS over M in (u, v) lexicographic order; a node is one
candidate placement attempt ('none' included, counted before the commutation
check); only anticommutation with F or already-placed tiles prunes; complete
assignments are checked D1 (every sliver site covered by ≥1 X-type and ≥1
Z-type tile) → k = |D_univ| - rank = 1 → intended logicals commute.
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import itertools
from typing import Any, Iterable, Literal

import stim

import gen
from gen import PauliMap, Tile, Patch, StabilizerCode

from cultiv import _ic_packing as geo
from cultiv._construction._surface_code import make_surface_code
from cultiv._construction._escape_stage import (
    make_hybrid_color_surface_code,
    make_post_escape_matchable_code,
)

DSURFACE = 15
SHIFTS_UV: dict[str, tuple[int, int]] = {'P1': (1, 0), 'P2': (1, 1)}
PARITIES = ('P15', 'P15p')
INSTANCE_LABELS = (
    'd3-P1-P15', 'd3-P1-P15p', 'd3-P2-P15',
    'd5-P1-P15', 'd5-P1-P15p', 'd5-P2-P15',
)
SEARCH_LIMITS = {'max_complete': 5000, 'max_nodes': 500_000}
S_SIZE = (2, 4)
B_SIZE = (2, 6)
SHINGLE_FLAGS = frozenset({'cycle=shingle', 'cycle=shingle-boundary'})
STATUSES = ('fixed_set_inconsistent', 'found', 'exhaustive_no_solution', 'candidate_limit',
            'node_limit', 'error', 'not_run')
# Statuses of a COMPLETED investigation (plan 2.8).  ``not_run`` and ``error`` are
# serialisable states that distinguish "never attempted" from "tool failure"; neither
# counts as a completed Phase-I search and the final artifact verification rejects both.
COMPLETED_STATUSES = ('fixed_set_inconsistent', 'found', 'exhaustive_no_solution', 'candidate_limit', 'node_limit')
REASONS = ('measure_not_in_M', 'ancilla_occupied', 'invalid_basis', 'support_not_data', 'support_size',
           'support_outside_neighbourhood', 'bell_partner_not_in_M', 'bell_edge_missing', 'bell_pair_shape',
           'support_not_sorted_unique')

WITNESS_INPUTS = {
    'noise': 1e-3,
    'dont_explore_edges_with_degree_above': 3,
    'dont_explore_detection_event_sets_with_size_above': 3,
    'dont_explore_edges_increasing_symptom_degree': False,
    'canonicalize_circuit_errors': True,
    'bases': ['X', 'Z'],
}
WITNESS_CODES: dict[str, tuple[int, int, str]] = {
    'hybrid_right_d3_ds15': (3, 15, 'hybrid_right'),
    'hybrid_right_d5_ds15': (5, 15, 'hybrid_right'),
    'matchable_d3_ds15': (3, 15, 'post_escape_matchable'),
    'matchable_d5_ds15': (5, 15, 'post_escape_matchable'),
    'hybrid_right_d3_ds14': (3, 14, 'hybrid_right'),
    'hybrid_right_d5_ds14': (5, 14, 'hybrid_right'),
    'matchable_d3_ds14': (3, 14, 'post_escape_matchable'),
    'matchable_d5_ds14': (5, 14, 'post_escape_matchable'),
}

canon = geo.canon
xy = geo.xy
uv = geo.uv
ckey = geo.ckey


def uvkey(q: complex) -> tuple[float, float]:
    return geo.uv(q)


def parse_label(label: str) -> tuple[int, str, str]:
    d, shift_key, parity = label.split('-')
    assert d in ('d3', 'd5') and shift_key in SHIFTS_UV and parity in PARITIES, label
    return int(d[1]), shift_key, parity


def instance_inputs(label: str) -> dict[str, Any]:
    dcolor, shift_key, parity = parse_label(label)
    su, sv = SHIFTS_UV[shift_key]
    return {
        'label': label, 'dcolor': dcolor, 'dsurface': DSURFACE, 'corner': 0,
        'shift_key': shift_key, 'shift_uv': [su, sv], 'shift_xy': xy(geo.physical(su, sv)),
        'parity': parity, 'limits': dict(SEARCH_LIMITS), 'stop_at_first': False,
        's_size': list(S_SIZE), 'b_size': list(B_SIZE), 'families_passes': [['S'], ['S', 'B']],
        'edge_set': 'standard P15 measure-data edges ∪ four paper-layout E2E two-qubit gate edges',
    }


def witness_inputs(code: str) -> dict[str, Any]:
    dcolor, ds, kind = WITNESS_CODES[code]
    return {'code': code, 'dcolor': dcolor, 'dsurface': ds, 'kind': kind, **WITNESS_INPUTS}


def candidate_witness_inputs(label: str) -> dict[str, Any]:
    return {'label': label, 'solution_index': 0, **WITNESS_INPUTS}


# ── candidate tiles / options ─────────────────────────────────────────────

@dataclasses.dataclass(frozen=True)
class CandidateTile:
    measure: complex
    basis: str
    support: tuple[complex, ...]
    family: str                      # 'S' | 'B'
    bell_partner: complex | None = None

    def pauli(self) -> PauliMap:
        return PauliMap({q: self.basis for q in self.support})

    def to_tile(self) -> Tile:
        flags = {f'basis={self.basis}', f'family={self.family}'}
        if self.family == 'B':
            flags.add('cycle=superdense')
        return Tile(bases=self.basis, data_qubits=list(self.support), measure_qubit=self.measure, flags=flags)

    def key(self) -> tuple:
        return (ckey(self.measure), None if self.bell_partner is None else ckey(self.bell_partner),
                self.basis, tuple(ckey(q) for q in self.support))

    def to_json(self) -> dict[str, Any]:
        return {'family': self.family, 'measure_xy': xy(self.measure), 'measure_uv': list(uv(self.measure)),
                'basis': self.basis, 'support_xy': [xy(q) for q in self.support],
                'bell_partner_xy': None if self.bell_partner is None else xy(self.bell_partner)}

    @staticmethod
    def from_json(row: dict[str, Any]) -> 'CandidateTile':
        bp = row.get('bell_partner_xy')
        return CandidateTile(
            measure=canon(complex(*row['measure_xy'])), basis=row['basis'],
            support=tuple(sorted((canon(complex(*q)) for q in row['support_xy']), key=ckey)),
            family=row['family'], bell_partner=None if bp is None else canon(complex(*bp)))


@dataclasses.dataclass(frozen=True)
class Option:
    kind: str                         # 'none' | 'S' | 'B'
    tiles: tuple[CandidateTile, ...]

    def key(self) -> tuple:
        return tuple(sorted(t.key() for t in self.tiles))

    def sites(self) -> tuple[complex, ...]:
        return tuple(t.measure for t in self.tiles)


NONE_OPTION = Option('none', ())


# ── search context ────────────────────────────────────────────────────────

@dataclasses.dataclass
class SearchContext:
    fixed: tuple[Tile, ...]
    sites: tuple[complex, ...]
    data_univ: frozenset[complex]
    edges: frozenset[frozenset[complex]]
    sliver: frozenset[complex]
    logical_x: PauliMap
    logical_z: PauliMap
    bell_dir: complex = 1 + 0j
    s_size: tuple[int, int] = S_SIZE
    b_size: tuple[int, int] = B_SIZE

    def __post_init__(self):
        self.sites = tuple(sorted((canon(m) for m in self.sites), key=uvkey))
        self.data_univ = frozenset(canon(q) for q in self.data_univ)
        self.sliver = frozenset(canon(q) for q in self.sliver)
        self.edges = frozenset(frozenset(canon(q) for q in e) for e in self.edges)
        nbrs: dict[complex, set[complex]] = collections.defaultdict(set)
        for e in self.edges:
            if len(e) != 2:
                continue
            a, b = tuple(e)
            nbrs[a].add(b)
            nbrs[b].add(a)
        self._nbrs = {k: frozenset(v) for k, v in nbrs.items()}
        self._site_set = frozenset(self.sites)
        self.fixed_paulis: tuple[PauliMap, ...] = tuple(t.to_data_pauli_string() for t in self.fixed)
        idx: dict[complex, list[tuple[int, str]]] = collections.defaultdict(list)
        for i, p in enumerate(self.fixed_paulis):
            for q, b in p.items():
                idx[canon(q)].append((i, b))
        self._fixed_index = dict(idx)
        order = sorted(self.data_univ, key=ckey)
        self._qindex = {q: k for k, q in enumerate(order)}
        self._n = len(order)
        self._fixed_pivots = _reduce([self.row(p) for p in self.fixed_paulis])
        cov_x: set[complex] = set()
        cov_z: set[complex] = set()
        for p in self.fixed_paulis:
            for q, b in p.items():
                (cov_x if b == 'X' else cov_z if b == 'Z' else cov_x).add(canon(q))
                if b == 'Y':
                    cov_z.add(canon(q))
        self._fixed_cov_x = frozenset(cov_x)
        self._fixed_cov_z = frozenset(cov_z)

    # neighbourhood / membership
    def neighbours(self, m: complex) -> frozenset[complex]:
        return self._nbrs.get(canon(m), frozenset())

    def data_neighbours(self, m: complex) -> list[complex]:
        return sorted(self.neighbours(m) & self.data_univ, key=ckey)

    def is_site(self, m: complex) -> bool:
        return canon(m) in self._site_set

    # algebra
    def row(self, p: PauliMap) -> int:
        r = 0
        n = self._n
        for q, b in p.items():
            k = self._qindex[canon(q)]
            if b in ('X', 'Y'):
                r |= 1 << k
            if b in ('Z', 'Y'):
                r |= 1 << (k + n)
        return r

    def anticommutes_fixed(self, p: PauliMap) -> list[int]:
        """Indices of fixed tiles anticommuting with ``p``."""
        counts: dict[int, int] = collections.Counter()
        for q, b in p.items():
            for i, fb in self._fixed_index.get(canon(q), ()):
                if fb != b:
                    counts[i] += 1
        return sorted(i for i, c in counts.items() if c % 2 == 1)

    def fixed_anticommuting_pairs(self) -> list[tuple[int, int]]:
        out = []
        for i, p in enumerate(self.fixed_paulis):
            for j in self.anticommutes_fixed(p):
                if j > i:
                    out.append((i, j))
        return out


def _reduce(rows: Iterable[int]) -> dict[int, int]:
    pivots: dict[int, int] = {}
    for r in rows:
        while r:
            p = r.bit_length() - 1
            if p not in pivots:
                pivots[p] = r
                break
            r ^= pivots[p]
    return pivots


def gf2_rank(rows: Iterable[int]) -> int:
    return len(_reduce(rows))


# ── grammar: validation shared by generator / verifier / artifact verify ────

def _support_ok_shape(support: tuple[complex, ...]) -> bool:
    return list(support) == sorted(set(support), key=ckey)


def validate_option(option: Option, ctx: SearchContext, occupied: Iterable[complex] = ()) -> str | None:
    """Return None if the option obeys the grammar, else a reason code from REASONS."""
    occ = {canon(q) for q in occupied}
    if option.kind == 'none':
        return None if not option.tiles else 'bell_pair_shape'
    if option.kind == 'S':
        if len(option.tiles) != 1 or option.tiles[0].family != 'S' or option.tiles[0].bell_partner is not None:
            return 'bell_pair_shape'
        t = option.tiles[0]
        if not ctx.is_site(t.measure):
            return 'measure_not_in_M'
        if canon(t.measure) in occ:
            return 'ancilla_occupied'
        if t.basis not in ('X', 'Z'):
            return 'invalid_basis'
        if not _support_ok_shape(t.support):
            return 'support_not_sorted_unique'
        if not set(t.support) <= ctx.data_univ:
            return 'support_not_data'
        if not (ctx.s_size[0] <= len(t.support) <= ctx.s_size[1]):
            return 'support_size'
        if not set(t.support) <= ctx.neighbours(t.measure):
            return 'support_outside_neighbourhood'
        return None
    if option.kind == 'B':
        if len(option.tiles) != 2:
            return 'bell_pair_shape'
        tx, tz = option.tiles
        if tx.family != 'B' or tz.family != 'B' or tx.basis != 'X' or tz.basis != 'Z':
            return 'bell_pair_shape'
        m, partner = canon(tx.measure), canon(tz.measure)
        if canon(m + ctx.bell_dir) != partner or tx.bell_partner != partner or tz.bell_partner != m:
            return 'bell_pair_shape'
        if not ctx.is_site(m):
            return 'measure_not_in_M'
        if not ctx.is_site(partner):
            return 'bell_partner_not_in_M'
        if m in occ or partner in occ:
            return 'ancilla_occupied'
        if frozenset((m, partner)) not in ctx.edges:
            return 'bell_edge_missing'
        union = (ctx.neighbours(m) | ctx.neighbours(partner)) & ctx.data_univ
        for t in (tx, tz):
            if not _support_ok_shape(t.support):
                return 'support_not_sorted_unique'
            if not set(t.support) <= ctx.data_univ:
                return 'support_not_data'
            if not (ctx.b_size[0] <= len(t.support) <= ctx.b_size[1]):
                return 'support_size'
            if not set(t.support) <= union:
                return 'support_outside_neighbourhood'
        return None
    return 'bell_pair_shape'


def check_occupancy(option: Option, occupied: Iterable[complex]) -> str | None:
    """Isolated occupancy check (plan 2.9 (f4)): every measurement site of the option must be free."""
    occ = {canon(q) for q in occupied}
    for t in option.tiles:
        if canon(t.measure) in occ:
            return 'ancilla_occupied'
    return None


def enumerate_options(ctx: SearchContext, m: complex, occupied: Iterable[complex] = (),
                      families: Iterable[str] = ('S',)) -> list[Option]:
    """Grammar-valid options at site ``m`` in the plan's deterministic order.

    'none' < S-X supports < S-Z supports (size ascending, lexicographic within
    a size) < B pairs (X support, then Z support, same order).  Every produced
    option passes ``validate_option``; duplicates (dedup key) are removed.
    """
    m = canon(m)
    occ = frozenset(canon(q) for q in occupied)
    families = tuple(families)
    options: list[Option] = [NONE_OPTION]
    seen = {NONE_OPTION.key()}
    nbrs = ctx.data_neighbours(m)
    if 'S' in families:
        for basis in ('X', 'Z'):
            for size in range(ctx.s_size[0], ctx.s_size[1] + 1):
                for combo in itertools.combinations(nbrs, size):
                    opt = Option('S', (CandidateTile(m, basis, tuple(combo), 'S'),))
                    if validate_option(opt, ctx, occ) is None and opt.key() not in seen:
                        seen.add(opt.key())
                        options.append(opt)
    if 'B' in families:
        partner = canon(m + ctx.bell_dir)
        if ctx.is_site(partner) and partner not in occ and frozenset((m, partner)) in ctx.edges:
            union = sorted((ctx.neighbours(m) | ctx.neighbours(partner)) & ctx.data_univ, key=ckey)
            sizes = range(ctx.b_size[0], ctx.b_size[1] + 1)
            supports = [combo for size in sizes for combo in itertools.combinations(union, size)]
            for s1 in supports:
                for s2 in supports:
                    opt = Option('B', (CandidateTile(m, 'X', tuple(s1), 'B', partner),
                                       CandidateTile(partner, 'Z', tuple(s2), 'B', m)))
                    if validate_option(opt, ctx, occ) is None and opt.key() not in seen:
                        seen.add(opt.key())
                        options.append(opt)
    return options


# ── search ────────────────────────────────────────────────────────────────

class _Stop(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclasses.dataclass
class SearchResult:
    status: str
    termination_reason: str
    families: tuple[str, ...]
    solutions: list[tuple[CandidateTile, ...]]
    solutions_found: int
    complete_evaluated: int
    nodes_visited: int
    rejected_d1: int
    rejected_k: int
    rejected_logical: int
    pruned_anticommute: int
    limits: dict[str, int]
    stop_at_first: bool
    first_solution_complete_index: int | None = None

    def to_json(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d['solutions'] = [[t.to_json() for t in sol] for sol in self.solutions]
        d['families'] = list(self.families)
        return d


def _anticommutes_assigned(p: PauliMap, assigned: Iterable[CandidateTile]) -> bool:
    return any(p.anticommutes(t.pauli()) for t in assigned)


def search(ctx: SearchContext, *, families: Iterable[str] = ('S',), max_complete: int = SEARCH_LIMITS['max_complete'],
           max_nodes: int = SEARCH_LIMITS['max_nodes'], stop_at_first: bool = False) -> SearchResult:
    families = tuple(families)
    res = SearchResult(status='not_run', termination_reason='', families=families, solutions=[],
                       solutions_found=0, complete_evaluated=0, nodes_visited=0, rejected_d1=0,
                       rejected_k=0, rejected_logical=0, pruned_anticommute=0,
                       limits={'max_complete': max_complete, 'max_nodes': max_nodes}, stop_at_first=stop_at_first)
    pairs = ctx.fixed_anticommuting_pairs()
    if pairs:
        res.status = 'fixed_set_inconsistent'
        res.termination_reason = f'{len(pairs)} anticommuting fixed pairs'
        return res
    assigned: list[CandidateTile] = []
    occupied: set[complex] = set()
    sites = ctx.sites

    def evaluate_complete() -> None:
        if res.complete_evaluated >= max_complete:
            raise _Stop('candidate_limit')
        res.complete_evaluated += 1
        # D1
        cov_x = set(ctx._fixed_cov_x)
        cov_z = set(ctx._fixed_cov_z)
        for t in assigned:
            (cov_x if t.basis == 'X' else cov_z).update(t.support)
        if any(q not in cov_x or q not in cov_z for q in ctx.sliver):
            res.rejected_d1 += 1
            return
        # k
        pivots = dict(ctx._fixed_pivots)
        for t in assigned:
            r = ctx.row(t.pauli())
            while r:
                p = r.bit_length() - 1
                if p not in pivots:
                    pivots[p] = r
                    break
                r ^= pivots[p]
        k = ctx._n - len(pivots)
        if k != 1:
            res.rejected_k += 1
            return
        # logical
        if any(not (ctx.logical_x.commutes(t.pauli()) and ctx.logical_z.commutes(t.pauli())) for t in assigned):
            res.rejected_logical += 1
            return
        res.solutions.append(tuple(assigned))
        res.solutions_found += 1
        if res.first_solution_complete_index is None:
            res.first_solution_complete_index = res.complete_evaluated
        if stop_at_first:
            raise _Stop('first_solution')

    def visit(i: int) -> None:
        while i < len(sites) and sites[i] in occupied:
            i += 1
        if i == len(sites):
            evaluate_complete()
            return
        m = sites[i]
        for opt in enumerate_options(ctx, m, occupied, families):
            res.nodes_visited += 1
            if res.nodes_visited > max_nodes:
                raise _Stop('node_limit')
            ok = True
            for t in opt.tiles:
                p = t.pauli()
                if ctx.anticommutes_fixed(p) or _anticommutes_assigned(p, assigned):
                    ok = False
                    break
            if ok and opt.kind == 'B' and opt.tiles[0].pauli().anticommutes(opt.tiles[1].pauli()):
                ok = False
            if not ok:
                res.pruned_anticommute += 1
                continue
            for t in opt.tiles:
                assigned.append(t)
                occupied.add(t.measure)
            try:
                visit(i + 1)
            finally:
                for t in opt.tiles:
                    assigned.pop()
                    occupied.discard(t.measure)

    try:
        visit(0)
    except _Stop as stop:
        res.termination_reason = stop.reason
        res.status = 'found' if stop.reason == 'first_solution' else stop.reason
        return res
    res.termination_reason = 'exhausted'
    res.status = 'found' if res.solutions_found else 'exhaustive_no_solution'
    return res


def search_two_pass(ctx: SearchContext, **kw) -> tuple[list[SearchResult], SearchResult]:
    """Plan 2.6: family S first; only if that pass is exhaustive without a solution, S ∪ B."""
    first = search(ctx, families=('S',), **kw)
    passes = [first]
    final = first
    if first.status == 'exhaustive_no_solution':
        second = search(ctx, families=('S', 'B'), **kw)
        passes.append(second)
        final = second
    return passes, final


# ── instance construction ────────────────────────────────────────────────

def _chebyshev_uv(a: complex, b: complex) -> float:
    ua, va = uv(a)
    ub, vb = uv(b)
    return max(abs(ua - ub), abs(va - vb))


def patch_code(parity: str) -> StabilizerCode:
    code = make_surface_code(DSURFACE, DSURFACE)
    if parity == 'P15':
        return code
    if parity == 'P15p':
        return code.with_xz_flipped()
    raise ValueError(parity)


def intended_logicals(patch: StabilizerCode, parity: str) -> tuple[PauliMap, PauliMap]:
    """Right-boundary logicals of the hybrid 'right' convention (swapped for P15p)."""
    import sinter
    right = [max(group, key=lambda e: e.real)
             for group in sinter.group_by(patch.stabilizers.data_set, key=lambda e: e.imag).values()]
    lower = [q for q in right if q.imag <= 0]
    upper = [q for q in right if q.imag >= 0]
    if parity == 'P15':
        return PauliMap(xs=lower), PauliMap(zs=upper)
    return PauliMap(xs=upper), PauliMap(zs=lower)


@dataclasses.dataclass
class Instance:
    label: str
    dcolor: int
    shift_key: str
    shift_uv: tuple[int, int]
    shift_phys: complex
    parity: str
    patch: StabilizerCode
    hybrid: StabilizerCode
    region_tiles: tuple[Tile, ...]          # R+s tiles with data
    placeholder_sites: frozenset[complex]   # anc_ph(R+s)
    sets: dict[str, frozenset[complex]]
    tile_classes: dict[str, frozenset[complex]]   # measure sites of Drop / Q_patch / Q_eff / F_patch
    context: SearchContext
    fixed_pairs: list[tuple[int, int]]
    invariants: dict[str, bool]
    precheck_ok: bool
    logical_ok: bool
    logical_problem: str | None
    operator_def_collisions: dict[str, Any]

    def to_json(self) -> dict[str, Any]:
        sets = {k: geo.sorted_xy(v) for k, v in self.sets.items()}
        sets['D_univ_size'] = len(self.sets['D_univ'])
        return {
            'label': self.label, 'dcolor': self.dcolor, 'shift_key': self.shift_key,
            'shift_uv': list(self.shift_uv), 'shift_xy': xy(self.shift_phys), 'parity': self.parity,
            'region_tiles': [_tile_json(t) for t in self.region_tiles],
            'placeholder_sites_xy': geo.sorted_xy(self.placeholder_sites),
            'sets': sets,
            'tile_classes': {k: geo.sorted_xy(v) for k, v in self.tile_classes.items()},
            'counts': {k: len(v) for k, v in self.sets.items()} | {f'tiles_{k}': len(v) for k, v in self.tile_classes.items()},
            'fixed_tiles': [_tile_json(t) for t in self.context.fixed],
            'sites_M_ordered_xy': [xy(m) for m in self.context.sites],
            'edges_xy': sorted([sorted(xy(q) for q in e) for e in self.context.edges]),
            'logical_x_xy': [xy(q) for q in self.context.logical_x.keys()],
            'logical_z_xy': [xy(q) for q in self.context.logical_z.keys()],
            'bell_dir_xy': xy(self.context.bell_dir),
            'fixed_anticommuting_pairs': [
                {'i': i, 'j': j, 'tile_i': _tile_json(self.context.fixed[i]), 'tile_j': _tile_json(self.context.fixed[j])}
                for i, j in self.fixed_pairs],
            'invariants': self.invariants,
            'precheck_ok': self.precheck_ok,
            'logical_ok': self.logical_ok,
            'logical_problem': self.logical_problem,
            'operator_def_collisions': self.operator_def_collisions,
        }


def _tile_json(t: Tile) -> dict[str, Any]:
    return {'measure_xy': None if t.measure_qubit is None else xy(t.measure_qubit),
            'bases': t.bases, 'data_xy': [None if q is None else xy(q) for q in t.data_qubits],
            'flags': sorted(t.flags)}


def _tile_from_json(row: dict[str, Any]) -> Tile:
    return Tile(bases=row['bases'],
                data_qubits=[None if q is None else canon(complex(*q)) for q in row['data_xy']],
                measure_qubit=None if row['measure_xy'] is None else canon(complex(*row['measure_xy'])),
                flags=row['flags'])


def region_tiles(dcolor: int) -> tuple[Tile, ...]:
    hybrid = make_hybrid_color_surface_code(dcolor=dcolor, dsurface=DSURFACE, obs_location='right')
    return tuple(t for t in hybrid.tiles if not (t.flags & SHINGLE_FLAGS))


def operator_definition_collisions(moved: Iterable[Tile], patch: StabilizerCode) -> dict[str, Any]:
    """Operator probe definition (reported, not asserted): moved R tiles beside unchanged patch tiles
    whose measure site is not in the moved used-set; count opposite-basis odd-overlap pairs and
    patch-data/graft-ancilla role conflicts."""
    moved = list(moved)
    region_used = set().union(*(set(canon(q) for q in t.used_set) for t in moved))
    region_measure = {canon(t.measure_qubit) for t in moved}
    standard = [t for t in patch.tiles if canon(t.measure_qubit) not in region_used]
    pairs = []
    for a in moved:
        for b in standard:
            common = {canon(q) for q in a.data_set} & {canon(q) for q in b.data_set}
            if a.basis != b.basis and len(common) % 2 == 1:
                pairs.append({'graft': _tile_json(a), 'standard': _tile_json(b), 'overlap_xy': geo.sorted_xy(common)})
    roles = []
    for b in standard:
        common = {canon(q) for q in b.data_set} & region_measure
        if common:
            roles.append({'standard': _tile_json(b), 'graft_ancilla_used_as_data_xy': geo.sorted_xy(common)})
    return {'definition': 'operator-graft-collision-probe-20261027 (comparison only)',
            'graft_tiles': len(moved), 'standard_tiles_kept': len(standard),
            'anticommuting_pairs': len(pairs), 'role_conflicts': len(roles), 'pairs': pairs, 'role_examples': roles}


@functools.lru_cache(maxsize=None)
def edge_set(dcolor: int) -> frozenset[frozenset[complex]]:
    std_sites, std_edges = geo.standard_patch(DSURFACE)
    _, e2e_edges = geo.h4e2e(dcolor)
    return frozenset(std_edges | e2e_edges)


def build_instance(label: str, *, edges: frozenset[frozenset[complex]] | None = None) -> Instance:
    dcolor, shift_key, parity = parse_label(label)
    su, sv = SHIFTS_UV[shift_key]
    shift = geo.physical(su, sv)
    patch = patch_code(parity)
    hybrid = make_hybrid_color_surface_code(dcolor=dcolor, dsurface=DSURFACE, obs_location='right')
    region = [t.with_transformed_coords(lambda q: canon(q + shift)) for t in region_tiles(dcolor)]
    data_tiles = tuple(t for t in region if t.data_set)
    placeholders = tuple(t for t in region if not t.data_set)

    data_R = frozenset(canon(q) for t in data_tiles for q in t.data_set)
    anc_full = frozenset(canon(t.measure_qubit) for t in data_tiles)
    anc_ph = frozenset(canon(t.measure_qubit) for t in placeholders)
    anc_R = anc_full | anc_ph
    sites_R = data_R | anc_R
    precheck_ok = not (data_R & anc_R)

    D_P = frozenset(canon(q) for q in patch.stabilizers.data_set)
    A_P = frozenset(canon(q) for q in patch.stabilizers.measure_set)
    C_a = D_P & anc_R
    C_d = A_P & data_R
    N1 = frozenset(p for p in (D_P | A_P) if p not in sites_R and any(_chebyshev_uv(p, r) <= 1 for r in sites_R))
    sliver = N1 & D_P

    drop, q_patch, q_eff, f_patch = set(), set(), set(), set()
    f_patch_tiles = []
    for t in patch.tiles:
        m = canon(t.measure_qubit)
        data = {canon(q) for q in t.data_set}
        in_drop = m in sites_R
        in_q = (m in N1) or bool(data & C_a)
        if in_drop:
            drop.add(m)
        if in_q:
            q_patch.add(m)
        if in_q and not in_drop:
            q_eff.add(m)
        if not in_q and not in_drop:
            f_patch.add(m)
            f_patch_tiles.append(t)
    D_univ = data_R | (D_P - anc_R)
    A_fixed = anc_full | frozenset(f_patch)
    M = (N1 & A_P) | anc_ph
    fixed = tuple(data_tiles) + tuple(f_patch_tiles)

    invariants = {
        'partition_P': (len(drop) + len(q_eff) + len(f_patch) == len(patch.tiles)
                        and not (drop & q_eff) and not (drop & f_patch) and not (q_eff & f_patch)),
        'q_eff_measures_in_M': q_eff <= M,
        'M_disjoint_A_fixed': not (M & A_fixed),
        'D_univ_disjoint_ancillas': not (D_univ & (A_fixed | M)),
        'placeholders_in_M': anc_ph <= M,
        'data_anc_precheck': precheck_ok,
    }
    lx, lz = intended_logicals(patch, parity)
    ctx = SearchContext(fixed=fixed, sites=tuple(M), data_univ=D_univ, edges=edges if edges is not None else edge_set(dcolor),
                        sliver=sliver, logical_x=lx, logical_z=lz, bell_dir=1 + 0j)
    pairs = ctx.fixed_anticommuting_pairs()
    logical_problem = None
    if lx.commutes(lz):
        logical_problem = 'intended logicals commute'
    else:
        bad = [i for i, p in enumerate(ctx.fixed_paulis) if not (p.commutes(lx) and p.commutes(lz))]
        if bad:
            logical_problem = f'{len(bad)} fixed tiles anticommute with the intended logicals'
        elif not (set(lx.keys()) | set(lz.keys())) <= D_univ:
            logical_problem = 'intended logicals leave D_univ'
    sets = {'data_R': data_R, 'anc_full_R': anc_full, 'anc_ph_R': anc_ph, 'sites_R': sites_R, 'D_P': D_P, 'A_P': A_P,
            'C_a': C_a, 'C_d': C_d, 'N1': N1, 'S': sliver, 'D_univ': D_univ, 'A_fixed': A_fixed, 'M': M}
    classes = {'Drop': frozenset(drop), 'Q_patch': frozenset(q_patch), 'Q_eff': frozenset(q_eff), 'F_patch': frozenset(f_patch)}
    return Instance(label=label, dcolor=dcolor, shift_key=shift_key, shift_uv=(su, sv), shift_phys=shift, parity=parity,
                    patch=patch, hybrid=hybrid, region_tiles=data_tiles, placeholder_sites=anc_ph, sets=sets,
                    tile_classes=classes, context=ctx, fixed_pairs=pairs, invariants=invariants, precheck_ok=precheck_ok,
                    logical_ok=logical_problem is None, logical_problem=logical_problem,
                    operator_def_collisions=operator_definition_collisions(region, patch))


_INSTANCE_CACHE: dict[str, Instance] = {}


def cached_instance(label: str) -> Instance:
    if label not in _INSTANCE_CACHE:
        _INSTANCE_CACHE[label] = build_instance(label)
    return _INSTANCE_CACHE[label]


def run_instance(label: str, **search_kw) -> dict[str, Any]:
    """Artifact data for one Phase-I instance (plan 2.2–2.8).  Never adopts a candidate."""
    inst = cached_instance(label)
    data: dict[str, Any] = {'instance': inst.to_json()}
    if not inst.precheck_ok or not all(inst.invariants.values()):
        data['search'] = {'status': 'error', 'termination_reason': 'precheck/invariant failure', 'solutions_found': 0,
                          'solutions': [], 'passes': []}
        return data
    if not inst.logical_ok:
        data['search'] = {'status': 'error', 'termination_reason': inst.logical_problem, 'solutions_found': 0,
                          'solutions': [], 'passes': []}
        return data
    kw = dict(SEARCH_LIMITS)
    kw.update(search_kw)
    passes, final = search_two_pass(inst.context, **kw)
    search_json = final.to_json()
    search_json['passes'] = [p.to_json() for p in passes]
    search_json['solutions'] = [
        {'tiles': [t.to_json() for t in sol],
         'occupies_placeholder': any(canon(t.measure) in inst.placeholder_sites for t in sol),
         'families': sorted({t.family for t in sol})}
        for sol in final.solutions]
    data['search'] = search_json
    return data


# ── independent re-check of recorded solutions ────────────────────────────

def verify_solution(inst: Instance, tiles: Iterable[CandidateTile]) -> list[str]:
    """Family-specific grammar + occupancy + role + D1 + commutation + rank + logical re-check."""
    tiles = list(tiles)
    ctx = inst.context
    problems: list[str] = []
    measures = [canon(t.measure) for t in tiles]
    if len(set(measures)) != len(measures):
        problems.append('duplicate measurement site in solution')
    for t in tiles:
        if not ctx.is_site(t.measure):
            problems.append(f'measure {xy(t.measure)} not in M')
        if canon(t.measure) in ctx.data_univ:
            problems.append(f'measure {xy(t.measure)} is a data site')
        if not set(t.support) <= ctx.data_univ:
            problems.append(f'support of {xy(t.measure)} leaves D_univ')
        if set(t.support) & (set(measures) | inst.sets['A_fixed']):
            problems.append(f'support of {xy(t.measure)} contains an ancilla site')
    by_measure = {canon(t.measure): t for t in tiles}
    for t in tiles:
        others = [m for m in measures if m != canon(t.measure)]
        if t.family == 'S':
            opt = Option('S', (t,))
            reason = validate_option(opt, ctx, others)
        elif t.family == 'B':
            if t.basis == 'X':
                partner = by_measure.get(canon(t.measure + ctx.bell_dir))
                if partner is None or partner.family != 'B' or partner.basis != 'Z':
                    problems.append(f'B tile {xy(t.measure)} has no Z partner in the solution')
                    continue
                opt = Option('B', (t, partner))
                reason = validate_option(opt, ctx, [m for m in measures if m not in (canon(t.measure), canon(partner.measure))])
            else:
                continue  # checked with its X partner
        else:
            reason = 'bell_pair_shape'
        if reason is not None:
            problems.append(f'{t.family} tile at {xy(t.measure)} violates grammar: {reason}')
    # pairwise and fixed commutation
    paulis = [t.pauli() for t in tiles]
    for i, p in enumerate(paulis):
        if ctx.anticommutes_fixed(p):
            problems.append(f'tile {i} anticommutes with fixed tiles {ctx.anticommutes_fixed(p)}')
        for j in range(i + 1, len(paulis)):
            if p.anticommutes(paulis[j]):
                problems.append(f'tiles {i} and {j} anticommute')
    # D1
    cov_x = set(ctx._fixed_cov_x)
    cov_z = set(ctx._fixed_cov_z)
    for t in tiles:
        (cov_x if t.basis == 'X' else cov_z).update(t.support)
    missing = [xy(q) for q in sorted(ctx.sliver, key=ckey) if q not in cov_x or q not in cov_z]
    if missing:
        problems.append(f'D1 fails at sliver sites {missing}')
    # rank
    k = ctx._n - gf2_rank([ctx.row(p) for p in ctx.fixed_paulis] + [ctx.row(p) for p in paulis])
    if k != 1:
        problems.append(f'k = {k} != 1')
    for p in paulis:
        if not (ctx.logical_x.commutes(p) and ctx.logical_z.commutes(p)):
            problems.append('a solution tile anticommutes with an intended logical')
    return problems


def verify_search_artifact(payload: dict[str, Any]) -> list[str]:
    label = payload['inputs']['label']
    inst = cached_instance(label)
    data = payload.get('data', {})
    problems: list[str] = []
    recorded = data.get('instance', {})
    fresh = inst.to_json()
    for key in ('sets', 'tile_classes', 'invariants', 'precheck_ok', 'logical_ok', 'fixed_anticommuting_pairs',
                'sites_M_ordered_xy', 'logical_x_xy', 'logical_z_xy'):
        if recorded.get(key) != fresh.get(key):
            problems.append(f'instance field {key} differs from a fresh rebuild')
    search = data.get('search', {})
    status = search.get('status')
    if status not in STATUSES:
        problems.append(f'unknown search status {status!r}')
    if status not in COMPLETED_STATUSES:
        problems.append(f'search not completed: status {status!r} (not_run/error are not completed investigations)')
    # termination reason and counters must be consistent with the status
    reason = search.get('termination_reason')
    limits = search.get('limits', {})
    if status == 'found' and reason not in ('exhausted', 'first_solution'):
        problems.append(f'status found with termination_reason {reason!r}')
    if status == 'exhaustive_no_solution' and reason != 'exhausted':
        problems.append(f'status exhaustive_no_solution with termination_reason {reason!r}')
    if status == 'candidate_limit' and (reason != 'candidate_limit' or search.get('complete_evaluated') != limits.get('max_complete')):
        problems.append('status candidate_limit inconsistent with termination_reason / complete_evaluated')
    if status == 'node_limit' and (reason != 'node_limit' or not (search.get('nodes_visited', 0) > limits.get('max_nodes', -1))):
        problems.append('status node_limit inconsistent with termination_reason / nodes_visited')
    if status in COMPLETED_STATUSES and status != 'fixed_set_inconsistent':
        total = (search.get('solutions_found', 0) + search.get('rejected_d1', 0) + search.get('rejected_k', 0)
                 + search.get('rejected_logical', 0))
        if total != search.get('complete_evaluated'):
            problems.append('complete_evaluated != solutions + rejections')
        passes = search.get('passes', [])
        if not passes or passes[-1].get('status') != status:
            problems.append('passes list missing or its last status differs from the final status')
        if search.get('limits') != dict(SEARCH_LIMITS):
            problems.append(f'search limits {search.get("limits")} differ from the plan limits {SEARCH_LIMITS}')
    sols = search.get('solutions', [])
    if len(sols) != search.get('solutions_found', -1):
        problems.append('solutions_found differs from the number of recorded solutions')
    for i, sol in enumerate(sols):
        tiles = [CandidateTile.from_json(r) for r in sol['tiles']]
        problems.extend(f'solution {i}: {p}' for p in verify_solution(inst, tiles))
        occ = any(canon(t.measure) in inst.placeholder_sites for t in tiles)
        if sol.get('occupies_placeholder') != occ:
            problems.append(f'solution {i}: occupies_placeholder flag differs')
    if search.get('status') == 'fixed_set_inconsistent' and not inst.fixed_pairs:
        problems.append('status fixed_set_inconsistent but the fresh fixed set commutes')
    if search.get('status') != 'fixed_set_inconsistent' and inst.fixed_pairs and search.get('status') != 'error':
        problems.append('fresh fixed set has anticommuting pairs but status is not fixed_set_inconsistent')
    return problems


# ── witnesses (plan section 3) ────────────────────────────────────────────

def make_witness_code(code: str) -> StabilizerCode:
    dcolor, ds, kind = WITNESS_CODES[code]
    if kind == 'hybrid_right':
        return make_hybrid_color_surface_code(dcolor=dcolor, dsurface=ds, obs_location='right')
    if kind == 'post_escape_matchable':
        return make_post_escape_matchable_code(dcolor=dcolor, dsurface=ds)
    raise ValueError(kind)


def candidate_code(inst: Instance, tiles: Iterable[CandidateTile]) -> StabilizerCode:
    stabilizers = list(inst.context.fixed) + [t.to_tile() for t in tiles]
    return StabilizerCode(stabilizers=Patch(stabilizers), logicals=[(inst.context.logical_x, inst.context.logical_z)])


def reconstruct_pauli(errors: list[stim.ExplainedError]) -> PauliMap:
    """Physical Pauli of a witness: product over the first circuit location of every explained error."""
    pauli = PauliMap()
    for err in errors:
        loc = err.circuit_error_locations[0]
        for part in loc.flipped_pauli_product:
            pauli = pauli * PauliMap({canon(complex(*part.coords[:2])): part.gate_target.pauli_type})
    return pauli


def verify_witness_pauli(code: StabilizerCode, basis: str, pauli: PauliMap) -> tuple[bool, bool]:
    obs = code.with_observables_from_basis(basis).logicals[0]
    commutes = all(pauli.commutes(t.to_data_pauli_string()) for t in code.tiles if t.data_set)
    return commutes, pauli.anticommutes(obs)


def witness_search(code: StabilizerCode, basis: str) -> dict[str, Any]:
    """Validated upper-bound witness (or explicit unknown) for one basis.  No numeric acceptance gate."""
    row: dict[str, Any] = {'basis': basis, 'inputs': dict(WITNESS_INPUTS)}
    try:
        code.verify()
        bcode = code.with_observables_from_basis(basis)
        circuit = bcode.make_code_capacity_circuit(noise=WITNESS_INPUTS['noise'])
        row['code_capacity_circuit_sha256'] = _sha(str(circuit))
        try:
            errors = circuit.search_for_undetectable_logical_errors(
                dont_explore_edges_with_degree_above=WITNESS_INPUTS['dont_explore_edges_with_degree_above'],
                dont_explore_detection_event_sets_with_size_above=WITNESS_INPUTS['dont_explore_detection_event_sets_with_size_above'],
                dont_explore_edges_increasing_symptom_degree=WITNESS_INPUTS['dont_explore_edges_increasing_symptom_degree'],
                canonicalize_circuit_errors=WITNESS_INPUTS['canonicalize_circuit_errors'])
        except ValueError as ex:
            row.update(status='unknown_within_limits', message=str(ex)[:400], weight=None, pauli_xy=None)
            return row
        pauli = reconstruct_pauli(errors)
        commutes, anti = verify_witness_pauli(code, basis, pauli)
        row.update(reported_locations=len(errors), pauli_xy=[[*xy(q), p] for q, p in pauli.items()],
                   commutes_all_stabilizers=commutes, anticommutes_observable=anti)
        if commutes and anti:
            row.update(status='found_verified', weight=len(pauli), meaning='validated upper bound; not an exact distance')
        else:
            row.update(status='error', weight=None, message='reconstructed Pauli is not a logical error')
        return row
    except Exception as ex:  # tool/serialisation error: explicit, never success
        row.update(status='error', message=f'{type(ex).__name__}: {str(ex)[:400]}', weight=None, pauli_xy=None)
        return row


def _sha(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


def run_witness(code_name: str) -> dict[str, Any]:
    code = make_witness_code(code_name)
    return {'code': code_name, 'n_data': len(code.data_set), 'n_tiles': len(code.tiles),
            'witness': {b: witness_search(code, b) for b in ('X', 'Z')}}


def candidate_witness_from_search(label: str, search_payload: dict[str, Any], solution_index: int = 0) -> dict[str, Any]:
    inst = cached_instance(label)
    sol = search_payload['data']['search']['solutions'][solution_index]
    tiles = [CandidateTile.from_json(r) for r in sol['tiles']]
    problems = verify_solution(inst, tiles)
    code = candidate_code(inst, tiles)
    return {'label': label, 'solution_index': solution_index, 'solution': sol,
            'solution_recheck_problems': problems, 'n_data': len(code.data_set), 'n_tiles': len(code.tiles),
            'witness': {b: witness_search(code, b) for b in ('X', 'Z')}}


def verify_witness_artifact(payload: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    data = payload.get('data', {})
    if payload.get('artifact') == 'witness':
        code = make_witness_code(payload['inputs']['code'])
    else:
        label = payload['inputs']['label']
        inst = cached_instance(label)
        tiles = [CandidateTile.from_json(r) for r in data['solution']['tiles']]
        problems.extend(f'candidate solution: {p}' for p in verify_solution(inst, tiles))
        code = candidate_code(inst, tiles)
    for basis in ('X', 'Z'):
        row = data.get('witness', {}).get(basis)
        if row is None:
            problems.append(f'basis {basis} missing')
            continue
        if row.get('status') == 'found_verified':
            pauli = PauliMap({canon(complex(x, y)): p for x, y, p in row['pauli_xy']})
            commutes, anti = verify_witness_pauli(code, basis, pauli)
            if not (commutes and anti):
                problems.append(f'basis {basis}: recorded witness is not a logical error on a fresh rebuild')
            if row.get('weight') != len(pauli):
                problems.append(f'basis {basis}: recorded weight differs from |supp|')
        elif row.get('status') != 'unknown_within_limits':
            problems.append(f'basis {basis}: status {row.get("status")!r}')
    return problems
