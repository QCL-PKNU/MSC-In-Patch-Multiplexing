"""Stage-0 common-interface candidate tools (plan-10 R4–R7; investigation only).

Nothing in this module builds a production circuit, adopts a candidate, or
claims a physical-circuit fault distance.  It provides static stabilizer-code
and ideal-channel tools whose results are recorded (whatever their scientific
value) by ``_common_interface_run_test.py`` and re-checked from the current
sources by ``_common_interface_gate_test.py`` / ``cultiv._packing_artifacts``.

Coordinates
-----------
Gate instances use surface-code lattice coordinates ``(u, v)``: data qubits at
integer points, measure positions at half-integer points
(``u = (x - y) / 2``, ``v = (x + y) / 2`` as in ``cultiv._ic_packing``).  Fixtures
of plan R7 use small integer qubit labels.

Rectangular codes (R4)
----------------------
``rect_code(u0, u1, v0, v1, colouring, sides)``: data ``[u0,u1]x[v0,v1]``.  Bulk
tile with centre ``(u+.5, v+.5)``: colouring ``A`` gives basis Z iff
``floor(cu)+floor(cv)`` is even (``make_surface_code`` convention), ``B`` the
opposite.  Every boundary slot (two-body, centre on a side) has the basis of
its colouring; a side of type ``t`` activates exactly the slots whose basis is
``t``.  ``standard`` = u-sides (L, R) Z / v-sides (T, B) X; ``exchanged`` the
reverse.  Mixed sides ("run construction") assign an arc type to every slot;
two neighbouring active slots of opposite basis are rejected
(``RunConstructionError``).  Sides in clockwise order (u to the right, v up):
L (going up), T (going right), R (going down), B (going left).

Exact distances (R4)
--------------------
``dX`` = minimum weight of an X-type logical (commutes with every Z tile and is
not in the X-stabilizer span), ``dZ`` likewise.  Graphlike precondition: every
data qubit lies in at most two checks of the detecting basis.  Under it the
shortest odd-parity cycle of the check graph (boundary node unconstrained,
edge parity = overlap with the opposite logical) is the exact distance
(lower bound = upper bound); the witness is rebuilt and re-verified.  n <= 16
codes are additionally enumerated exhaustively (all 2^n operators of the type)
and every code is cross-checked against ``stim.Circuit.shortest_graphlike_error``.

Ideal channels (R5 G3)
----------------------
Stages: ``M`` (list of Pauli measurements P_j, MPP), ``R`` (fresh single-qubit
reset to the +1 eigenstate), ``U`` (single-/two-qubit Clifford gates).  The
tracker is a Heisenberg-picture Gottesman–Knill evolution: the input code's
tiles are measured first (records 0..m0-1, the ``a`` exponents), every
anticommuting update multiplies by a stabilizer flow and every factor is
logged in order.  The result per input logical is a signed flow
``input -> sign * output`` with measurement set ``R`` (``a`` = input tiles,
``b`` = stage measurements, ``c`` = reset factors), checked independently
with ``stim.Circuit.has_flow(unsigned=False)`` and by an ordered replay of the
logged factors in the final frame (U·P·U† for unitary stages).

Fields (R5 G4)
--------------
``execution_status`` {completed, tool_error, not_run} — only completed counts;
``channel_validity`` {valid, information_loss, algebraically_invalid};
``distance_status`` {exact, upper_bound_only, unknown_within_limits,
not_applicable(code not k=1)}; ``protection_comparison`` {degraded,
baseline_equal_or_better, not_determined_within_limits, not_applicable,
not_scheduled, in_protection_artifact}; ``spatial_confinement``
{confined, region_violation}; ``transfer_certification`` {certified,
out_of_scope}; ``non_localization_diagnostic`` (recorded only).

Transfer certification (R7)
---------------------------
``judge_transfer`` takes the actual input stabilizers, the operation list, the
region and the computed channel validity — no declared codes, removal sets or
labels.  ``certified`` only for compositions of F_U (transversal single-qubit
Clifford layer on the input qubits) and F_S (every measured operator lies in
the propagated actual stabilizer group S_t, by GF(2)/sign computation).
Everything else is ``out_of_scope`` (not verified), never a pass.  This is not
a general no-transfer theorem and does not generalise to Stage 1/2 paths.
Derived sets: ``touched`` (support of every operation), ``Q_reset`` (reset
targets), ``Q_removed`` (every single-qubit measurement target); a non-empty
``Q_reset``/``Q_removed`` is ``footprint_changing``.  Declarations are only
compared with these derived sets (a mismatch is rejected by the verifier).
The F_S evidence (records, reset factors, sign) is re-checked without the tracker:
(a) the recorded factors, moved through the actual unitary stages, sum (GF(2)) to the
measured operator, and (b) ``has_flow(I -> sign*P, measurements=records)`` holds on the
actual ideal prefix circuit while the sign-flipped flow does not (an identity-input flow
holds for every input state, so a logical that is only deterministic in |0...0> fails);
(c) a ``stim.TableauSimulator`` expectation check is an auxiliary cross-check only.

S_sync schedules
----------------
``s_sync`` is the parity-aware alternative (``parity_aware_valid_cuts``) which the user
approved only as a Stage-0 comparison investigation candidate; ``literal_schedule``
evaluates the approved literal formula and every BR record carries the comparison
(positions / K / T / intermediate measurements / logical map / distances).  Neither
schedule is adopted and neither carries a no-transfer certification.

Protection window (R5 G5)
-------------------------
Per channel and basis B: (a) noiseless MPP L_B^in -> r_in; (b) 2 noiseless
C_from tile rounds; (c) one DEPOLARIZE1(p) layer on the data; (d) the channel;
(e) 2 C_to tile rounds; (f) noiseless MPP of the certified signed image ->
r_out.  Detectors come only from code-tile syndrome relations (tracker starts
from the empty group, logical MPPs never enter it); r_in, r_out and the
certificate frame form observable 0 only.  Before any search: noiseless
determinism, verified-logical injection at (c) (no detector, observable
flips), single-qubit syndrome injection between the two (b) rounds (exactly
the expected (b)-round-2 detectors fire), and baseline graphlike distance ==
static BFS distance.  These are ideal-MPP, single-layer code-capacity
statements, not physical-schedule fault distances.
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
import math
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import stim

# ── constants ─────────────────────────────────────────────────────────────

GATE_SIZES: dict[str, tuple[int, int]] = {
    '3x3': (3, 3), '3x5': (3, 5), '4x3': (4, 3), '4x4': (4, 4), '5x5': (5, 5),
    '5x7': (5, 7), '6x6': (6, 6), '6x7': (6, 7), '7x7': (7, 7),
}
CANDIDATE_SIZES = ('5x5', '5x7', '6x7', '7x7')
PROTECTION_SIZES = ('5x5', '5x7')
CANDIDATES = ('BR_c1', 'BR_fwd', 'H1', 'D1')
PROTECTION_CHANNELS = ('D1', 'BR_c1', 'H1')
NOT_EVALUATED_CANDIDATES = {
    'D2': 'unexplored (plan G1; no construction defined)',
    'C0': 'optional static composition not run in Stage 0 (requires explicit user approval to adopt)',
}
BRUTE_FORCE_MAX_N = 16
SIDES = ('L', 'T', 'R', 'B')                      # clockwise
SIDE_TYPES = {
    'standard': {'L': 'Z', 'R': 'Z', 'T': 'X', 'B': 'X'},
    'exchanged': {'L': 'X', 'R': 'X', 'T': 'Z', 'B': 'Z'},
}
CODE_TYPES = (('A', 'standard'), ('A', 'exchanged'), ('B', 'exchanged'), ('B', 'standard'))
SINGLE_QUBIT_CLIFFORDS = frozenset({'I', 'H', 'S', 'S_DAG', 'SQRT_X', 'SQRT_X_DAG', 'SQRT_Y',
                                    'SQRT_Y_DAG', 'X', 'Y', 'Z', 'H_XY', 'H_YZ', 'C_XYZ', 'C_ZYX'})

EXECUTION_STATUSES = ('completed', 'tool_error', 'not_run')
CHANNEL_VALIDITIES = ('valid', 'information_loss', 'algebraically_invalid')
DISTANCE_STATUSES = ('exact', 'upper_bound_only', 'unknown_within_limits', 'not_applicable')
PROTECTION_COMPARISONS = ('degraded', 'baseline_equal_or_better', 'not_determined_within_limits',
                          'not_applicable', 'not_scheduled', 'in_protection_artifact')
SPATIAL_CONFINEMENT = ('confined', 'region_violation')
TRANSFER_CERTIFICATION = ('certified', 'out_of_scope')
TRANSFER_REASONS = ('code_changing_measurement_not_certified', 'footprint_changing', 'non_whitelisted_op',
                    'channel_not_valid', 'spatial_confinement_violation')
# A bounded unknown is a completed investigation only with one of these reasons AND evidence.
ALLOWED_UNKNOWN_REASONS = ('non_graphlike', 'search_limit')

WITNESS_INPUTS = {          # identical limits to the Phase-I witnesses (cultiv._construction._inset_tip_interface)
    'noise': 1e-3,
    'dont_explore_edges_with_degree_above': 3,
    'dont_explore_detection_event_sets_with_size_above': 3,
    'dont_explore_edges_increasing_symptom_degree': False,
    'canonicalize_circuit_errors': True,
}
G5_INPUTS = {
    'noise': 1e-3, 'noise_channel': 'DEPOLARIZE1', 'rounds_from': 2, 'rounds_to': 2,
    'baseline_rounds_after_noise': 2, 'tableau_shots': 16, 'tableau_seed0': 0,
    'syndrome_injection': 'single-qubit Pauli between the two C_from rounds (b1|b2)',
    'logical_injection': 'verified minimum C_from logical of the anticommuting type at layer (c)',
    'witness_inputs': dict(WITNESS_INPUTS),
}


def gate_inputs(size: str) -> dict[str, Any]:
    w, h = GATE_SIZES[size]
    return {'size': size, 'W': w, 'H': h, 'origin_uv': [0, 0], 'code_types': [list(t) for t in CODE_TYPES],
            'brute_force_max_n': BRUTE_FORCE_MAX_N, 's_sync': {'BR_c1': ['A', 'exchanged', 'standard'],
                                                              'BR_fwd': ['A', 'standard', 'exchanged']}}


def candidate_inputs(size: str) -> dict[str, Any]:
    return {**gate_inputs(size), 'candidates': list(CANDIDATES), 'not_evaluated': dict(NOT_EVALUATED_CANDIDATES)}


def protection_inputs(size: str) -> dict[str, Any]:
    return {**gate_inputs(size), 'channels': list(PROTECTION_CHANNELS), 'g5': dict(G5_INPUTS)}


def negatives_inputs() -> dict[str, Any]:
    return {'fixtures': 'plan-10 R5 G3/G5 and R7 fixtures', 'g5': dict(G5_INPUTS)}


def required_analyses() -> list[str]:
    """Analysis keys that must each be present exactly once with execution_status == completed."""
    keys = [f'gate/{s}' for s in GATE_SIZES]
    keys += [f'candidates/{s}/{c}' for s in CANDIDATE_SIZES for c in CANDIDATES]
    keys += [f'protection/{s}/{c}' for s in PROTECTION_SIZES for c in PROTECTION_CHANNELS]
    keys += ['negatives/g3', 'negatives/slot_swap_probe', 'negatives/r7', 'negatives/g5']
    return keys


class ToolError(RuntimeError):
    """An internal inconsistency of the tools (never a scientific outcome)."""


class RunConstructionError(ValueError):
    """Two neighbouring active boundary slots of opposite basis (run rule violated)."""


# ── qubits / Paulis ───────────────────────────────────────────────────────

def pauli(items: Iterable[tuple[Any, str]]) -> tuple:
    d: dict[Any, str] = {}
    for q, b in items:
        if b not in ('X', 'Y', 'Z'):
            raise ValueError(b)
        if q in d:
            raise ValueError(f'duplicate qubit {q}')
        d[q] = b
    return tuple(sorted(d.items()))


def p_support(p: tuple) -> frozenset:
    return frozenset(q for q, _ in p)


def p_basis(p: tuple) -> str:
    bs = {b for _, b in p}
    return bs.pop() if len(bs) == 1 else 'mixed'


def qj(q) -> list:
    return [*q] if isinstance(q, tuple) else [q]


def qk(x: list):
    return tuple(x) if len(x) > 1 else x[0]


def pj(p: tuple) -> list:
    return [[*qj(q), b] for q, b in p]


def pk(x: list) -> tuple:
    return pauli((qk(e[:-1]), e[-1]) for e in x)


@dataclasses.dataclass(frozen=True)
class Tile:
    pauli: tuple
    measure: Any = None

    @property
    def basis(self) -> str:
        return p_basis(self.pauli)

    @property
    def support(self) -> frozenset:
        return p_support(self.pauli)


@dataclasses.dataclass(frozen=True)
class Code:
    name: str
    data: tuple
    tiles: tuple
    logical_x: tuple | None
    logical_z: tuple | None
    rect: tuple | None = None

    @functools.cached_property
    def tile_paulis(self) -> frozenset:
        return frozenset(t.pauli for t in self.tiles)


def code_json(code: Code) -> dict[str, Any]:
    return {
        'name': code.name, 'rect': list(code.rect) if code.rect else None,
        'data': [qj(q) for q in code.data],
        'tiles': [{'m': qj(t.measure) if t.measure is not None else None, 'p': pj(t.pauli)} for t in code.tiles],
        'lx': pj(code.logical_x) if code.logical_x else None,
        'lz': pj(code.logical_z) if code.logical_z else None,
    }


class Space:
    """Index map + symplectic GF(2) vectors (x bits 0..n-1, z bits n..2n-1)."""

    def __init__(self, qubits: Iterable[Any]):
        self.qubits = tuple(sorted(set(qubits)))
        self.idx = {q: i for i, q in enumerate(self.qubits)}
        self.n = len(self.qubits)
        self.mask = (1 << self.n) - 1

    def ps(self, p: tuple, sign: int = 1) -> stim.PauliString:
        out = stim.PauliString(self.n)
        for q, b in p:
            out[self.idx[q]] = b
        return out if sign == 1 else -out

    def vec(self, p: tuple) -> int:
        v = 0
        for q, b in p:
            i = self.idx[q]
            if b in 'XY':
                v |= 1 << i
            if b in 'YZ':
                v |= 1 << (i + self.n)
        return v

    def ps_vec(self, ps: stim.PauliString) -> int:
        xs, zs = ps.to_numpy()
        v = 0
        for i in np.flatnonzero(xs):
            v |= 1 << int(i)
        for i in np.flatnonzero(zs):
            v |= 1 << (int(i) + self.n)
        return v

    def pauli_of(self, ps: stim.PauliString) -> tuple[tuple, complex]:
        items = []
        for i in range(self.n):
            k = ps[i]
            if k:
                items.append((self.qubits[i], '_XYZ'[k]))
        return pauli(items), ps.sign

    def commute(self, a: int, b: int) -> bool:
        n, m = self.n, self.mask
        return (((a & m) & (b >> n)) ^ ((a >> n) & (b & m))).bit_count() % 2 == 0

    def mpp_targets(self, p: tuple) -> list:
        out = []
        for k, (q, b) in enumerate(p):
            if k:
                out.append(stim.target_combiner())
            out.append({'X': stim.target_x, 'Y': stim.target_y, 'Z': stim.target_z}[b](self.idx[q]))
        return out

    def coords(self, q) -> list[float]:
        return [float(x) for x in q] if isinstance(q, tuple) else [float(q), 0.0]


# ── GF(2) ─────────────────────────────────────────────────────────────────

class GF2Basis:
    """Incremental echelon basis with combination tracking (combo = bitmask over added rows)."""

    def __init__(self):
        self._rows: dict[int, tuple[int, int]] = {}

    def reduce(self, v: int, combo: int = 0) -> tuple[int, int]:
        while v:
            r = self._rows.get(v.bit_length() - 1)
            if r is None:
                return v, combo
            v ^= r[0]
            combo ^= r[1]
        return 0, combo

    def add(self, v: int, combo: int) -> bool:
        v, combo = self.reduce(v, combo)
        if not v:
            return False
        self._rows[v.bit_length() - 1] = (v, combo)
        return True

    def __len__(self) -> int:
        return len(self._rows)


def gf2_rank(vecs: Iterable[int]) -> int:
    b = GF2Basis()
    for v in vecs:
        b.add(v, 0)
    return len(b)


def gf2_nullspace(rows: Sequence[int], n: int) -> list[int]:
    """Basis of {v in GF(2)^n : popcount(v & r) even for every row r}."""
    rref: list[int] = []
    pivcols: list[int] = []
    for r in rows:
        for pc, pr in zip(pivcols, rref):
            if (r >> pc) & 1:
                r ^= pr
        if r:
            pc = (r & -r).bit_length() - 1
            for i in range(len(rref)):
                if (rref[i] >> pc) & 1:
                    rref[i] ^= r
            rref.append(r)
            pivcols.append(pc)
    pivset = set(pivcols)
    out = []
    for f in range(n):
        if f in pivset:
            continue
        v = 1 << f
        for pc, pr in zip(pivcols, rref):
            if (pr >> f) & 1:
                v |= 1 << pc
        out.append(v)
    return out


def _bits(v: int) -> list[int]:
    out = []
    while v:
        low = v & -v
        out.append(low.bit_length() - 1)
        v ^= low
    return out


# ── rectangular codes ─────────────────────────────────────────────────────

def colour_basis(cu: float, cv: float, colouring: str) -> str:
    f = math.floor(cu) + math.floor(cv)
    z = f % 2 == 0
    if colouring == 'B':
        z = not z
    elif colouring != 'A':
        raise ValueError(colouring)
    return 'Z' if z else 'X'


def side_slots(u0: int, u1: int, v0: int, v1: int) -> dict[str, list[tuple[tuple, tuple]]]:
    """Boundary slots per side in clockwise traversal order: (centre, (data_a, data_b))."""
    return {
        'L': [((u0 - .5, v + .5), ((u0, v), (u0, v + 1))) for v in range(v0, v1)],
        'T': [((u + .5, v1 + .5), ((u, v1), (u + 1, v1))) for u in range(u0, u1)],
        'R': [((u1 + .5, v + .5), ((u1, v + 1), (u1, v))) for v in range(v1 - 1, v0 - 1, -1)],
        'B': [((u + .5, v0 - .5), ((u + 1, v0), (u, v0))) for u in range(u1 - 1, u0 - 1, -1)],
    }


def side_data(u0: int, u1: int, v0: int, v1: int) -> dict[str, frozenset]:
    return {
        'L': frozenset((u0, v) for v in range(v0, v1 + 1)),
        'R': frozenset((u1, v) for v in range(v0, v1 + 1)),
        'B': frozenset((u, v0) for u in range(u0, u1 + 1)),
        'T': frozenset((u, v1) for u in range(u0, u1 + 1)),
    }


def css_masks(code: Code) -> tuple[dict, list[int], list[int]] | None:
    idx = {q: i for i, q in enumerate(code.data)}
    hx, hz = [], []
    for t in code.tiles:
        m = 0
        for q in t.support:
            m |= 1 << idx[q]
        if t.basis == 'X':
            hx.append(m)
        elif t.basis == 'Z':
            hz.append(m)
        else:
            return None
    return idx, hx, hz


def _pure_mask(p: tuple, idx: dict, letter: str) -> int | None:
    if p is None or any(b != letter for _, b in p):
        return None
    m = 0
    for q, _ in p:
        m |= 1 << idx[q]
    return m


def auto_css_logicals(data: tuple, tiles: Sequence[Tile]) -> tuple[tuple | None, tuple | None]:
    tmp = Code('tmp', data, tuple(tiles), None, None)
    cm = css_masks(tmp)
    if cm is None:
        return None, None
    idx, hx, hz = cm
    n = len(data)
    sx, sz = GF2Basis(), GF2Basis()
    for v in hx:
        sx.add(v, 0)
    for v in hz:
        sz.add(v, 0)
    lx = next((v for v in gf2_nullspace(hz, n) if sx.reduce(v)[0]), None)
    lz = next((v for v in gf2_nullspace(hx, n) if sz.reduce(v)[0]), None)
    mk = lambda v, b: None if v is None else pauli((data[i], b) for i in _bits(v))
    return mk(lx, 'X'), mk(lz, 'Z')


def rect_code(u0: int, u1: int, v0: int, v1: int, colouring: str = 'A', sides: str | dict = 'standard', *,
              boundary: dict[str, list[str]] | None = None, name: str | None = None) -> Code:
    side_types = SIDE_TYPES[sides] if isinstance(sides, str) else dict(sides)
    slots = side_slots(u0, u1, v0, v1)
    spec = boundary if boundary is not None else {s: [side_types[s]] * len(slots[s]) for s in SIDES}
    data = tuple((u, v) for u in range(u0, u1 + 1) for v in range(v0, v1 + 1))
    tiles = []
    for u in range(u0, u1):
        for v in range(v0, v1):
            b = colour_basis(u + .5, v + .5, colouring)
            tiles.append(Tile(pauli(((u, v), b) for (u, v) in [(u, v), (u + 1, v), (u, v + 1), (u + 1, v + 1)]),
                              (u + .5, v + .5)))
    for s in SIDES:
        if len(spec[s]) != len(slots[s]):
            raise ValueError(f'side {s}: {len(spec[s])} slot types for {len(slots[s])} slots')
        prev = None
        for i, (centre, (a, b2)) in enumerate(slots[s]):
            col = colour_basis(*centre, colouring)
            active = col == spec[s][i]
            if active:
                if prev is not None and prev != col:
                    raise RunConstructionError(f'side {s}: slots {i - 1},{i} active with bases {prev},{col}')
                tiles.append(Tile(pauli([(a, col), (b2, col)]), centre))
            prev = col if active else None
    pure = boundary is None or all(len(set(spec[s])) <= 1 for s in SIDES)
    types = {s: (spec[s][0] if spec[s] else None) for s in SIDES} if pure else None
    if types and types['L'] == types['R'] == 'Z' and types['T'] == types['B'] == 'X':
        lx = pauli(((u0, v), 'X') for v in range(v0, v1 + 1))
        lz = pauli(((u, v0), 'Z') for u in range(u0, u1 + 1))
    elif types and types['L'] == types['R'] == 'X' and types['T'] == types['B'] == 'Z':
        lx = pauli(((u, v0), 'X') for u in range(u0, u1 + 1))
        lz = pauli(((u0, v), 'Z') for v in range(v0, v1 + 1))
    else:
        lx, lz = auto_css_logicals(data, tiles)
    label = name or f'rect[{u0},{u1}]x[{v0},{v1}]:{colouring}/{sides if isinstance(sides, str) else "custom"}'
    return Code(label, data, tuple(sorted(tiles, key=lambda t: (t.measure, t.pauli))), lx, lz, (u0, u1, v0, v1))


def typed_code(w: int, h: int, colouring: str, sides: str, u0: int = 0, v0: int = 0) -> Code:
    return rect_code(u0, u0 + w - 1, v0, v0 + h - 1, colouring, sides, name=f'{w}x{h}:{colouring}/{sides}')


def xz_flip(code: Code) -> Code:
    flip = {'X': 'Z', 'Z': 'X', 'Y': 'Y'}
    f = lambda p: None if p is None else pauli((q, flip[b]) for q, b in p)
    return Code(code.name + ':xzflip', code.data, tuple(sorted((Tile(f(t.pauli), t.measure) for t in code.tiles),
                                                               key=lambda t: (t.measure, t.pauli))),
                f(code.logical_z), f(code.logical_x), code.rect)


def code_check(code: Code) -> dict[str, Any]:
    sp = Space(code.data)
    vecs = [sp.vec(t.pauli) for t in code.tiles]
    nc = sum(1 for i in range(len(vecs)) for j in range(i) if not sp.commute(vecs[i], vecs[j]))
    basis = GF2Basis()
    for v in vecs:
        basis.add(v, 0)
    rank = len(basis)
    out = {'n': sp.n, 'n_tiles': len(vecs), 'noncommuting_pairs': nc, 'rank': rank, 'k': sp.n - rank}
    probs = []
    if code.logical_x is None or code.logical_z is None:
        probs.append('logical representative missing')
    else:
        lx, lz = sp.vec(code.logical_x), sp.vec(code.logical_z)
        if not all(sp.commute(lx, v) for v in vecs):
            probs.append('X_L anticommutes with a tile')
        if not all(sp.commute(lz, v) for v in vecs):
            probs.append('Z_L anticommutes with a tile')
        if sp.commute(lx, lz):
            probs.append('X_L commutes with Z_L')
        if not basis.reduce(lx)[0] or not basis.reduce(lz)[0]:
            probs.append('logical in stabilizer span')
    out['logical_problems'] = probs
    out['valid_k1'] = nc == 0 and out['k'] == 1 and not probs
    return out


# ── exact distances ───────────────────────────────────────────────────────

def graphlike_distance(checks: Sequence[int], n: int, logical_other: int) -> dict[str, Any]:
    """Shortest odd-parity cycle of the check graph (exact under the graphlike precondition)."""
    qchecks: list[list[int]] = [[] for _ in range(n)]
    for ci, h in enumerate(checks):
        for q in _bits(h):
            qchecks[q].append(ci)
    maxdeg = max((len(c) for c in qchecks), default=0)
    if maxdeg > 2:
        return {'graphlike': False, 'max_checks_per_qubit': maxdeg}
    bnd = len(checks)
    adj: list[list[tuple[int, int, int]]] = [[] for _ in range(bnd + 1)]
    for q, cs in enumerate(qchecks):
        a, b = (cs + [bnd, bnd])[:2]
        par = (logical_other >> q) & 1
        adj[a].append((b, q, par))
        if a != b:
            adj[b].append((a, q, par))
    best: tuple[int, list[int]] | None = None
    for s in range(bnd + 1):
        if not adj[s]:
            continue
        dist = {(s, 0): 0}
        parent: dict[tuple[int, int], tuple[tuple[int, int], int]] = {}
        frontier = [(s, 0)]
        hit = None
        level = 0
        while frontier and hit is None:
            level += 1
            if best is not None and level >= best[0]:
                break
            nxt = []
            for node in frontier:
                for w, q, par in adj[node[0]]:
                    st = (w, node[1] ^ par)
                    if st in dist:
                        continue
                    dist[st] = level
                    parent[st] = (node, q)
                    if st == (s, 1):
                        hit = st
                        break
                    nxt.append(st)
                if hit is not None:
                    break
            frontier = nxt
        if hit is not None:
            qs = []
            st = hit
            while st != (s, 0):
                st, q = parent[st]
                qs.append(q)
            if best is None or len(qs) < best[0]:
                best = (len(qs), qs)
    if best is None:
        return {'graphlike': True, 'max_checks_per_qubit': maxdeg, 'distance': None}
    mask = 0
    for q in best[1]:
        mask ^= 1 << q
    if mask.bit_count() != best[0]:
        raise ToolError('shortest odd cycle reduced under XOR')
    return {'graphlike': True, 'max_checks_per_qubit': maxdeg, 'distance': best[0], 'witness_mask': mask}


_POP16: np.ndarray | None = None


def _pop16() -> np.ndarray:
    global _POP16
    if _POP16 is None:
        a = np.arange(1 << 16, dtype=np.uint32)
        t = np.zeros(1 << 16, dtype=np.uint8)
        for b in range(16):
            t += ((a >> b) & 1).astype(np.uint8)
        _POP16 = t
    return _POP16


def brute_force_distance(checks: Sequence[int], same_stabs: Sequence[int], n: int) -> int | None:
    """Exhaustive enumeration of all 2^n operators of one type (n <= 16)."""
    if n > BRUTE_FORCE_MAX_N:
        raise ValueError(n)
    pop = _pop16()
    arr = np.arange(1 << n, dtype=np.uint32)
    ok = np.ones(1 << n, dtype=bool)
    for h in checks:
        ok &= (pop[arr & np.uint32(h)] & 1) == 0
    span = {0}
    for s in same_stabs:
        span |= {x ^ s for x in span}
    ok &= ~np.isin(arr, np.fromiter(span, dtype=np.uint32))
    if not ok.any():
        return None
    return int(pop[arr[ok]].min())


def stim_graphlike_distance(code: Code, logical_type: str) -> int | None:
    """Cross-check: shortest graphlike error of a code-capacity circuit for one logical type."""
    sp = Space(code.data)
    err, reset, det_basis = ('X_ERROR', 'R', 'Z') if logical_type == 'X' else ('Z_ERROR', 'RX', 'X')
    obs = code.logical_z if logical_type == 'X' else code.logical_x
    c = stim.Circuit()
    c.append(reset, range(sp.n))
    c.append(err, range(sp.n), WITNESS_INPUTS['noise'])
    for t in code.tiles:
        if t.basis == det_basis:
            c.append('MPP', sp.mpp_targets(t.pauli))
            c.append('DETECTOR', [stim.target_rec(-1)])
    c.append('MPP', sp.mpp_targets(obs))
    c.append('OBSERVABLE_INCLUDE', [stim.target_rec(-1)], 0)
    try:
        return len(c.shortest_graphlike_error())
    except ValueError:
        return None


def verify_logical_witness(code: Code, logical_type: str, support: Iterable[Any]) -> dict[str, Any]:
    sp = Space(code.data)
    w = pauli((q, logical_type) for q in support)
    wv = sp.vec(w)
    commutes = all(sp.commute(wv, sp.vec(t.pauli)) for t in code.tiles)
    other = code.logical_z if logical_type == 'X' else code.logical_x
    anti = not sp.commute(wv, sp.vec(other))
    return {'commutes_all_tiles': commutes, 'anticommutes_opposite_logical': anti, 'weight': len(w),
            'ok': commutes and anti}


def code_distances(code: Code, *, brute: bool | None = None, stim_cross: bool = True) -> dict[str, Any]:
    """Exact dX/dZ (graphlike BFS) with witness re-verification and oracle cross-checks."""
    cm = css_masks(code)
    if cm is None:
        return {t: {'status': 'not_applicable', 'reason': 'non_css'} for t in ('X', 'Z')}
    idx, hx, hz = cm
    n = len(code.data)
    brute = n <= BRUTE_FORCE_MAX_N if brute is None else brute
    out = {}
    for lt in ('X', 'Z'):
        checks, same = (hz, hx) if lt == 'X' else (hx, hz)
        other = _pure_mask(code.logical_z if lt == 'X' else code.logical_x, idx, 'Z' if lt == 'X' else 'X')
        if other is None:
            out[lt] = {'status': 'not_applicable', 'reason': 'no pure opposite logical'}
            continue
        g = graphlike_distance(checks, n, other)
        row: dict[str, Any] = {'max_checks_per_qubit': g['max_checks_per_qubit'], 'graphlike': g['graphlike']}
        if g['graphlike'] and g.get('distance') is not None:
            sup = [code.data[i] for i in _bits(g['witness_mask'])]
            ver = verify_logical_witness(code, lt, sup)
            if not ver['ok'] or ver['weight'] != g['distance']:
                raise ToolError(f'BFS witness failed re-verification: {ver}')
            row.update(status='exact', value=g['distance'], lower_bound=g['distance'], upper_bound=g['distance'],
                       method='graphlike_bfs_shortest_odd_cycle', witness=[qj(q) for q in sorted(sup)],
                       witness_verified=True)
        elif g['graphlike']:
            row.update(status='not_applicable', reason='no logical of this type', value=None)
        else:
            row.update(status='upper_bound_only', reason='non_graphlike', value=None,
                       evidence={'max_checks_per_qubit': g['max_checks_per_qubit']})
        if brute:
            bf = brute_force_distance(checks, same, n)
            row['brute_force'] = bf
            if row.get('status') == 'upper_bound_only' and bf is not None:
                row.update(status='exact', value=bf, lower_bound=bf, upper_bound=bf, method='brute_force')
        if stim_cross:
            row['stim_graphlike'] = stim_graphlike_distance(code, lt)
        out[lt] = row
    return out


# ── S_sync (synchronous run-boundary schedule) ────────────────────────────

_NEXT = {'L': 'T', 'T': 'R', 'R': 'B', 'B': 'L'}
_PREV = {v: k for k, v in _NEXT.items()}


SCHEDULE_LABEL = 'parity_aware_valid_cuts'
SCHEDULE_USER_SCOPE = 'stage0_comparison_investigation_only'


def _boundary_spec(plan: dict[str, Any], slots: dict[str, list], cuts: dict[str, int]) -> dict[str, list[str]]:
    spec = {}
    for s in SIDES:
        n = len(slots[s])
        if not plan[s]['changes']:
            spec[s] = [plan[s]['type']] * n
        else:
            arr = [None] * n
            for p, i in enumerate(plan[s]['order']):
                arr[i] = plan[s]['grow'] if p < cuts[s] else plan[s]['shrink']
            spec[s] = arr
    return spec


def s_sync(w: int, h: int, colouring: str, frm: str, to: str, u0: int = 0, v0: int = 0) -> dict[str, Any]:
    """Parity-aware run-boundary schedule C_from -> C_to (``parity_aware_valid_cuts``).

    This is NOT the approved literal formula of plan G2 (``literal_schedule``); the user
    approved it only as a Stage-0 comparison investigation candidate (not adopted, no
    no-transfer certification).  Per side with a type change, the growing run has the C_to
    type and starts at the end adjacent to the clockwise-next side when that side's C_from
    type equals the growing type (else the clockwise-previous side).  The valid run
    boundaries (cut m = number of grown slots, counted from that end) are 0, n and interior
    m whose last grown slot has the shrinking colour; interior consecutive boundaries differ
    by 2 slots and the endpoints are parity-aware so that t = T reaches C_to exactly.
    K_s = (#valid boundaries - 1), T = max K_s, m_s(t) = P_s[floor(t·K_s/T)].
    """
    u1, v1 = u0 + w - 1, v0 + h - 1
    ft, tt = SIDE_TYPES[frm], SIDE_TYPES[to]
    slots = side_slots(u0, u1, v0, v1)
    plan: dict[str, Any] = {}
    for s in SIDES:
        n = len(slots[s])
        cols = [colour_basis(*c, colouring) for c, _ in slots[s]]
        if ft[s] == tt[s]:
            plan[s] = {'changes': False, 'type': ft[s], 'positions': [0], 'order': list(range(n)), 'start': None}
            continue
        g, sh = tt[s], ft[s]
        if ft[_NEXT[s]] == g:
            order, start = list(range(n - 1, -1, -1)), f'end adjacent to clockwise-next side {_NEXT[s]}'
        elif ft[_PREV[s]] == g:
            order, start = list(range(n)), f'end adjacent to clockwise-previous side {_PREV[s]}'
        else:
            order, start = list(range(n)), 'first slot (no adjacent side of the growing type)'
        pos = [0] + [m for m in range(1, n) if cols[order[m - 1]] == sh] + ([n] if n else [])
        plan[s] = {'changes': True, 'grow': g, 'shrink': sh, 'positions': pos, 'order': order, 'start': start}
    ks = {s: len(plan[s]['positions']) - 1 for s in SIDES}
    big_t = max(ks.values())
    steps = []
    for t in range(big_t + 1):
        cuts = {s: (plan[s]['positions'][(t * ks[s]) // big_t] if big_t else 0) for s in SIDES}
        steps.append({'t': t, 'cuts': cuts, 'boundary': _boundary_spec(plan, slots, cuts)})
    return {'W': w, 'H': h, 'colouring': colouring, 'from': frm, 'to': to, 'rect': [u0, u1, v0, v1],
            'plan': {s: {k: v for k, v in plan[s].items()} for s in SIDES}, 'K': ks, 'T': big_t, 'steps': steps}


LITERAL_FORMULA = 'c_s(t) = c_s^from + sign*2*floor(t*K_s/T), K_s = |Delta_s|/2, T = max_s K_s'
LITERAL_CLASSES = ('identical', 'literal_valid_but_different', 'literal_undefined_odd_delta',
                   'literal_run_rule_violation')


def _schedule_channel_summary(codes: list[Code], c_from: Code, c_to: Code) -> dict[str, Any]:
    """Intermediate measurements, logical preservation and distances of a run-boundary schedule."""
    codes = [c_from, *codes[1:-1], c_to]
    stages = [stage_m([t.pauli for t in codes[k].tiles if t.pauli not in codes[k - 1].tile_paulis])
              for k in range(1, len(codes))]
    cert = channel_certificate(codes[0], stages, codes[-1])
    cert.pop('_tracker')
    cls = classify_channel(codes, cert)
    steps, mins = [], {'X': [], 'Z': []}
    for k, (c, ch) in enumerate(zip(codes, cls['code_checks'])):
        row: dict[str, Any] = {'t': k, 'k': ch['k'], 'noncommuting_pairs': ch['noncommuting_pairs']}
        if k:
            row['tiles_added'] = len(c.tile_paulis - codes[k - 1].tile_paulis)
            row['tiles_removed'] = len(codes[k - 1].tile_paulis - c.tile_paulis)
        if ch['valid_k1']:
            d = code_distances(c)
            row['dX'], row['dZ'] = d['X'].get('value'), d['Z'].get('value')
            row['dX_status'], row['dZ_status'] = d['X']['status'], d['Z']['status']
            for lt in 'XZ':
                mins[lt].append(d[lt].get('value') if d[lt]['status'] == 'exact' else None)
        else:
            row['distance_status'] = 'not_applicable'
            mins['X'].append(None)
            mins['Z'].append(None)
        steps.append(row)
    exact = all(v is not None for lt in 'XZ' for v in mins[lt])
    return {'T': len(codes) - 1, 'steps': steps, 'channel_validity': cls['channel_validity'],
            'validity_reasons': cls['validity_reasons'], 'logical_map': cert['logical_map'],
            'min_dX': min(mins['X']) if exact else None, 'min_dZ': min(mins['Z']) if exact else None,
            'distance_status': 'exact' if exact else 'not_applicable'}


def literal_schedule(w: int, h: int, colouring: str, frm: str, to: str, u0: int = 0, v0: int = 0) -> dict[str, Any]:
    """The approved literal formula of plan G2, evaluated for comparison with ``s_sync`` only.

    Per changing side the run boundary is the number of grown slots counted from the same growing
    end as ``s_sync``: c^from = 0, c^to = n (all n slots), Delta = n, sign = +1, K_s = Delta/2
    (undefined for odd Delta), T = max K_s, c_s(t) = 2*floor(t*K_s/T).  A cut fits the run rule iff
    it is one of ``s_sync``'s valid boundaries (no two neighbouring active slots of opposite basis);
    every step is additionally built with ``rect_code`` (RunConstructionError = violation)."""
    u1, v1 = u0 + w - 1, v0 + h - 1
    alt = s_sync(w, h, colouring, frm, to, u0, v0)
    slots = side_slots(u0, u1, v0, v1)
    sides: dict[str, Any] = {}
    ks: dict[str, int | None] = {}
    for s in SIDES:
        p = alt['plan'][s]
        n = len(slots[s])
        if not p['changes']:
            sides[s] = {'changes': False, 'n_slots': n, 'delta': 0, 'K_literal': 0, 'literal_cuts': [0],
                        'literal_cuts_fit_run_rule': [True], 'alt_positions': [0], 'K_alt': 0}
            ks[s] = 0
            continue
        row = {'changes': True, 'n_slots': n, 'delta': n, 'alt_positions': list(p['positions']),
               'K_alt': len(p['positions']) - 1}
        if n % 2:
            row.update(K_literal='undefined_odd_delta', literal_cuts=None, literal_cuts_fit_run_rule=None)
            ks[s] = None
        else:
            ks[s] = n // 2
            cuts = [2 * m for m in range(ks[s] + 1)]
            row.update(K_literal=ks[s], literal_cuts=cuts,
                       literal_cuts_fit_run_rule=[c in set(p['positions']) for c in cuts])
        sides[s] = row
    out: dict[str, Any] = {'formula': LITERAL_FORMULA, 'sides': sides, 'T_alt': alt['T'],
                           'alt_schedule': SCHEDULE_LABEL,
                           'scope': 'comparison investigation only (user decision): neither schedule is adopted; '
                                    'no no-transfer certification'}
    if any(k is None for k in ks.values()):
        out.update(T_literal=None, literal_steps=None, classification='literal_undefined_odd_delta',
                   literal_channel={'not_evaluated': 'K_s = Delta/2 is not an integer on '
                                    + ','.join(s for s in SIDES if ks[s] is None)})
    else:
        big_t = max(ks.values())
        steps, codes, violation = [], [], False
        for t in range(big_t + 1):
            cuts = {s: (2 * ((t * ks[s]) // big_t) if big_t else 0) for s in SIDES}
            try:
                codes.append(rect_code(u0, u1, v0, v1, colouring, boundary=_boundary_spec(alt['plan'], slots, cuts),
                                       name=f'literal[{frm}->{to}] t={t}'))
                steps.append({'t': t, 'cuts': cuts, 'run_rule_ok': True})
            except RunConstructionError as ex:
                steps.append({'t': t, 'cuts': cuts, 'run_rule_ok': False, 'violation': str(ex)})
                violation = True
        out.update(T_literal=big_t, literal_steps=steps)
        if violation:
            out.update(classification='literal_run_rule_violation',
                       literal_channel={'not_evaluated': 'run rule violated at a literal step'})
        else:
            same = [st['cuts'] for st in steps] == [st['cuts'] for st in alt['steps']]
            out['classification'] = 'identical' if same else 'literal_valid_but_different'
            out['literal_channel'] = _schedule_channel_summary(
                codes, typed_code(w, h, colouring, frm, u0, v0), typed_code(w, h, colouring, to, u0, v0))
    out['alt_channel'] = _schedule_channel_summary(
        s_sync_codes(alt), typed_code(w, h, colouring, frm, u0, v0), typed_code(w, h, colouring, to, u0, v0))
    return out


def s_sync_codes(sched: dict[str, Any]) -> list[Code]:
    u0, u1, v0, v1 = sched['rect']
    return [rect_code(u0, u1, v0, v1, sched['colouring'], boundary=st['boundary'],
                      name=f"S_sync[{sched['from']}->{sched['to']}] t={st['t']}") for st in sched['steps']]


# ── channels ──────────────────────────────────────────────────────────────

def stage_m(paulis: Iterable[tuple]) -> dict[str, Any]:
    return {'type': 'M', 'paulis': [tuple(p) for p in paulis]}


def stage_r(resets: Iterable[tuple[Any, str]]) -> dict[str, Any]:
    return {'type': 'R', 'resets': [tuple(r) for r in resets]}


def stage_u(gates: Iterable[tuple[str, Sequence[Any]]]) -> dict[str, Any]:
    return {'type': 'U', 'gates': [(g, tuple(qs)) for g, qs in gates]}


def stage_json(st: dict[str, Any]) -> dict[str, Any]:
    if st['type'] == 'M':
        return {'type': 'M', 'paulis': [pj(p) for p in st['paulis']]}
    if st['type'] == 'R':
        return {'type': 'R', 'resets': [[*qj(q), b] for q, b in st['resets']]}
    return {'type': 'U', 'gates': [[g, [qj(q) for q in qs]] for g, qs in st['gates']]}


def stage_support(st: dict[str, Any]) -> frozenset:
    if st['type'] == 'M':
        return frozenset().union(*(p_support(p) for p in st['paulis'])) if st['paulis'] else frozenset()
    if st['type'] == 'R':
        return frozenset(q for q, _ in st['resets'])
    return frozenset(q for _, qs in st['gates'] for q in qs)


@dataclasses.dataclass
class _F:
    inp: stim.PauliString
    out: stim.PauliString
    recs: frozenset
    expr: tuple

    def __mul__(self, o: '_F') -> '_F':
        return _F(self.inp * o.inp, self.out * o.out, self.recs ^ o.recs, self.expr + o.expr)


class Tracker:
    """Heisenberg-picture stabilizer/logical flow tracker over an ideal MPP/R/U circuit."""

    def __init__(self, qubits: Iterable[Any], input_tiles: Sequence[tuple], tracked: dict[str, tuple]):
        self.sp = Space(qubits)
        n = self.sp.n
        self.ident = stim.PauliString(n)
        self.circuit = stim.Circuit()
        for q, i in self.sp.idx.items():
            self.circuit.append('QUBIT_COORDS', [i], self.sp.coords(q))
        self.n_meas = 0
        self.meas: list[dict[str, Any]] = []
        self.gens: list[_F] = []
        self.logicals: dict[str, _F] = {}
        for name, p in tracked.items():
            ps = self.sp.ps(p)
            self.logicals[name] = _F(ps, ps.copy(), frozenset(), (('in', name),))
        self.lost: list[dict[str, Any]] = []
        self.unitary_stages: list[tuple[int, stim.Circuit]] = []
        self.n_prefix = len(input_tiles)
        for i, t in enumerate(input_tiles):
            self.measure(t, -1, i)

    # -- group helpers
    def _basis(self) -> GF2Basis:
        b = GF2Basis()
        for k, g in enumerate(self.gens):
            b.add(self.sp.ps_vec(g.out), 1 << k)
        return b

    def _combo_product(self, combo: int) -> _F:
        f = _F(self.ident.copy(), self.ident.copy(), frozenset(), ())
        for k in _bits(combo):
            f = f * self.gens[k]
        return f

    def relation(self, ps: stim.PauliString) -> dict[str, Any] | None:
        """If ±ps is in the current group: {'records', 'sign'} with value(ps) = sign*(-1)^{sum records}."""
        r, combo = self._basis().reduce(self.sp.ps_vec(ps))
        if r:
            return None
        f = self._combo_product(combo)
        if f.out == ps:
            sign = 1
        elif f.out == -ps:
            sign = -1
        else:
            raise ToolError('group product differs from the measured operator beyond a sign')
        return {'records': sorted(f.recs, key=str), 'sign': sign, 'expr': f.expr}

    def _eliminate(self, ps: stim.PauliString) -> str:
        anti = [k for k, g in enumerate(self.gens) if not g.out.commutes(ps)]
        if anti:
            piv = self.gens[anti[0]]
            for k in anti[1:]:
                self.gens[k] = self.gens[k] * piv
            for name in list(self.logicals):
                if not self.logicals[name].out.commutes(ps):
                    self.logicals[name] = self.logicals[name] * piv
            del self.gens[anti[0]]
            return 'random_stabilizer_update'
        anti_l = [name for name, f in self.logicals.items() if not f.out.commutes(ps)]
        if anti_l:
            pname = anti_l[0]
            piv = self.logicals.pop(pname)
            for name in anti_l[1:]:
                self.logicals[f'{name}*{pname}'] = self.logicals.pop(name) * piv
            self.lost.append({'logical': pname, 'cause': 'measured'})
            return 'logical_measurement'
        return 'commuting'

    # -- operations
    def measure(self, p: tuple, stage: int, local: int) -> dict[str, Any]:
        ps = self.sp.ps(p)
        j = self.n_meas
        self.n_meas += 1
        self.circuit.append('MPP', self.sp.mpp_targets(p))
        info = {'record': j, 'stage': stage, 'local': local, 'pauli': p}
        kind = self._eliminate(ps)
        if kind == 'commuting':
            rel = self.relation(ps)
            if rel is not None:
                info.update(kind='deterministic', relation={'records': rel['records'], 'sign': rel['sign'],
                                                            'resets': _reset_factors(rel['expr'])})
                self.meas.append(info)
                return info
            kind = 'random_independent'
        self.gens.append(_F(self.ident.copy(), ps, frozenset({j}), (('m', j),)))
        info['kind'] = kind
        self.meas.append(info)
        return info

    def reset(self, q: Any, basis: str, stage: int) -> None:
        i = self.sp.idx[q]
        self.circuit.append({'X': 'RX', 'Y': 'RY', 'Z': 'R'}[basis], [i])
        ps = self.sp.ps(((q, basis),))
        virt = ('virt', stage, *qj(q))
        self._eliminate(ps)
        vg = _F(self.ident.copy(), ps, frozenset({virt}), ())
        for k, g in enumerate(self.gens):
            if g.out[i]:
                self.gens[k] = g * vg
        for name in list(self.logicals):
            if self.logicals[name].out[i]:
                self.logicals[name] = self.logicals[name] * vg
        self.gens = [g for g in self.gens if self.sp.ps_vec(g.out)]
        self.gens.append(_F(self.ident.copy(), ps, frozenset(), (('r', stage, *qj(q), basis),)))
        for name in list(self.logicals):
            if any(isinstance(r, tuple) for r in self.logicals[name].recs):
                self.logicals.pop(name)
                self.lost.append({'logical': name, 'cause': 'unrecorded_reset_frame'})

    def unitary(self, gates: Sequence[tuple[str, Sequence[Any]]], stage: int) -> None:
        u = stim.Circuit()
        for g, qs in gates:
            u.append(g, [self.sp.idx[q] for q in qs])
        self.circuit += u
        self.unitary_stages.append((stage, u))
        for k, g in enumerate(self.gens):
            self.gens[k] = _F(g.inp, g.out.after(u), g.recs, g.expr)
        for name, f in list(self.logicals.items()):
            self.logicals[name] = _F(f.inp, f.out.after(u), f.recs, f.expr)

    def run_stage(self, st: dict[str, Any], s: int) -> list[dict[str, Any]]:
        if st['type'] == 'M':
            return [self.measure(p, s, j) for j, p in enumerate(st['paulis'])]
        if st['type'] == 'R':
            for q, b in st['resets']:
                self.reset(q, b, s)
            return []
        if st['type'] == 'U':
            self.unitary(st['gates'], s)
            return []
        raise ValueError(st['type'])

    def run(self, stages: Sequence[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        return [self.run_stage(st, s) for s, st in enumerate(stages)]


def _target_ps(sp: Space, a: int, b: int, lx: tuple, lz: tuple) -> stim.PauliString:
    x, z = sp.ps(lx), sp.ps(lz)
    if a and b:
        return (x * z) * 1j
    return x if a else z


def _flow_ok(circuit: stim.Circuit, inp: stim.PauliString, out: stim.PauliString, recs: Iterable[int]) -> bool:
    return bool(circuit.has_flow(stim.Flow(input=inp, output=out, measurements=sorted(recs)), unsigned=False))


def _final_frame(sp: Space, p_ps: stim.PauliString, after_stage: int,
                 unitaries: Sequence[tuple[int, stim.Circuit]]) -> stim.PauliString:
    out = p_ps
    for s, u in unitaries:
        if s > after_stage:
            out = out.after(u)
    return out


def replay_expr(sp: Space, expr: Sequence, inputs: dict[str, tuple], meas_paulis: dict[int, tuple[int, tuple]],
                unitaries: Sequence[tuple[int, stim.Circuit]]) -> stim.PauliString:
    """Ordered product of the logged factors, each moved to the final frame (U·P·U† for later unitary stages)."""
    acc = stim.PauliString(sp.n)
    for e in expr:
        if e[0] == 'in':
            f = _final_frame(sp, sp.ps(inputs[e[1]]), -2, unitaries)
        elif e[0] == 'm':
            stage, p = meas_paulis[e[1]]
            f = _final_frame(sp, sp.ps(p), stage, unitaries)
        elif e[0] == 'r':
            stage, q, b = e[1], qk(list(e[2:-1])), e[-1]
            f = _final_frame(sp, sp.ps(((q, b),)), stage, unitaries)
        else:
            raise ValueError(e)
        acc = acc * f
    return acc


def channel_certificate(c0: Code, stages: Sequence[dict[str, Any]], ct: Code,
                        extra_qubits: Iterable[Any] = ()) -> dict[str, Any]:
    """Track X_L/Z_L of c0 through the ideal channel and express them in ct's logical basis."""
    qubits = set(c0.data) | set(ct.data) | set(extra_qubits)
    for st in stages:
        qubits |= stage_support(st)
    tr = Tracker(qubits, [t.pauli for t in c0.tiles], {'X': c0.logical_x, 'Z': c0.logical_z})
    log = tr.run(stages)
    sp = tr.sp
    basis = tr._basis()
    out: dict[str, Any] = {'n_prefix_records': tr.n_prefix, 'n_records': tr.n_meas,
                           'preserved_logical_dimension': len(tr.logicals), 'lost': tr.lost,
                           'measurement_kinds': [[m['kind'] for m in st] for st in log]}
    # output stabilizer sign certificates
    missing = []
    out_stabs = []
    for t in ct.tiles:
        rel = tr.relation(sp.ps(t.pauli))
        if rel is None:
            missing.append(pj(t.pauli))
        else:
            out_stabs.append({'tile': pj(t.pauli), 'sign': rel['sign'],
                              'records': [r for r in rel['records'] if isinstance(r, int)],
                              'unrecorded': any(not isinstance(r, int) for r in rel['records'])})
    out['output_tiles_not_established'] = missing
    out['output_stabilizer_signs'] = out_stabs
    xv, zv = sp.vec(ct.logical_x), sp.vec(ct.logical_z)
    flows: dict[str, _F] = {}
    certs: dict[str, Any] = {}
    meas_paulis = {m['record']: (m['stage'], m['pauli']) for m in tr.meas}
    inputs = {'X': c0.logical_x, 'Z': c0.logical_z}
    mismatch = []
    for name in ('X', 'Z'):
        f = tr.logicals.get(name)
        if f is None:
            continue
        v = sp.ps_vec(f.out)
        sols = []
        for a, b in ((1, 0), (0, 1), (1, 1)):
            r, combo = basis.reduce(v ^ (xv if a else 0) ^ (zv if b else 0))
            if not r:
                sols.append((a, b, combo))
        if len(sols) != 1:
            mismatch.append({'logical': name, 'solutions': [[a, b] for a, b, _ in sols]})
            continue
        a, b, combo = sols[0]
        f2 = f
        for k in _bits(combo):
            f2 = f2 * tr.gens[k]
        target = _target_ps(sp, a, b, ct.logical_x, ct.logical_z)
        if f2.out == target:
            sign = 1
        elif f2.out == -target:
            sign = -1
        else:
            raise ToolError(f'logical {name}: tracked output differs from target beyond a sign')
        flows[name] = _F(f2.inp, f2.out, f2.recs, f2.expr)
        recs = f2.recs
        unrecorded = any(not isinstance(r, int) for r in recs)
        ints = sorted(r for r in recs if isinstance(r, int))
        replay = replay_expr(sp, f2.expr, inputs, meas_paulis, tr.unitary_stages)
        c_res: dict[str, int] = {}
        for e in f2.expr:
            if e[0] == 'r':
                key = '|'.join(map(str, e[1:]))
                c_res[key] = c_res.get(key, 0) ^ 1
        certs[name] = {
            'input': name, 'input_pauli': pj(inputs[name]),
            'output_class': [a, b], 'output_pauli': pj(sp.pauli_of(target)[0]), 'sign': sign,
            'measurements': ints,
            'a_input_tiles': [r for r in ints if r < tr.n_prefix],
            'b_stage_measurements': [[meas_paulis[r][0], next(m['local'] for m in tr.meas if m['record'] == r)]
                                     for r in ints if r >= tr.n_prefix],
            'c_resets': sorted(k for k, v in c_res.items() if v),
            'unrecorded_frame': unrecorded,
            'factor_count': len(f2.expr),
            'replay_matches_signed_output': replay == f2.out,
            'has_flow': (not unrecorded) and _flow_ok(tr.circuit, f2.inp, f2.out, ints),
            'has_flow_sign_flipped': (not unrecorded) and _flow_ok(tr.circuit, f2.inp, -f2.out, ints),
            'expr': [list(e) for e in f2.expr],
        }
    if 'X' in flows and 'Z' in flows:
        fy = flows['X'] * flows['Z']
        inp, o = fy.inp * 1j, fy.out * 1j
        if inp.sign not in (1, -1) or o.sign not in (1, -1):
            raise ToolError('Y flow phase not real')
        if inp.sign == -1:
            inp, o = -inp, -o
        ints = sorted(r for r in fy.recs if isinstance(r, int))
        ay = certs['X']['output_class'][0] ^ certs['Z']['output_class'][0]
        by = certs['X']['output_class'][1] ^ certs['Z']['output_class'][1]
        target = _target_ps(sp, ay, by, ct.logical_x, ct.logical_z)
        ysign = 1 if o == target else (-1 if o == -target else 0)
        certs['Y'] = {'input': 'Y', 'output_class': [ay, by], 'sign': ysign, 'measurements': ints,
                      'has_flow': _flow_ok(tr.circuit, inp, o, ints),
                      'has_flow_sign_flipped': _flow_ok(tr.circuit, inp, -o, ints)}
    out['output_logical_mismatch'] = mismatch
    out['certificates'] = certs
    out['logical_map'] = {k: _map_label(v['output_class'], v['sign']) for k, v in certs.items()}
    out['ideal_circuit_sha256'] = _sha(str(tr.circuit))
    out['_tracker'] = tr
    return out


def _map_label(cls: Sequence[int], sign: int) -> str:
    name = {(1, 0): 'X', (0, 1): 'Z', (1, 1): 'Y'}[tuple(cls)]
    return ('-' if sign == -1 else '') + name


def _sha(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


def classify_channel(codes: Sequence[Code], cert: dict[str, Any]) -> dict[str, Any]:
    """channel_validity from declared code checks + the tracker certificate (tool errors raise)."""
    checks = [code_check(c) for c in codes]
    reasons = []
    for i, ch in enumerate(checks):
        if ch['noncommuting_pairs']:
            reasons.append(f'code {i}: {ch["noncommuting_pairs"]} anticommuting tile pairs')
        if ch['k'] != 1:
            reasons.append(f'code {i}: k={ch["k"]}')
        if ch['logical_problems'] and ch['k'] == 1 and not ch['noncommuting_pairs']:
            reasons.append(f'code {i}: {ch["logical_problems"]}')
    if reasons:
        validity = 'algebraically_invalid'
    elif cert['preserved_logical_dimension'] < 2 or any(c.get('unrecorded_frame') for c in cert['certificates'].values()):
        validity = 'information_loss'
        reasons.append(f'preserved logical dimension {cert["preserved_logical_dimension"]} < 2; lost={cert["lost"]}')
    elif cert['output_tiles_not_established'] or cert['output_logical_mismatch']:
        validity = 'algebraically_invalid'
        reasons.append('declared output code not established by the channel')
    else:
        validity = 'valid'
        for k, c in cert['certificates'].items():
            if not c['has_flow'] or c['has_flow_sign_flipped'] or (k != 'Y' and not c['replay_matches_signed_output']):
                raise ToolError(f'valid channel but certificate {k} failed independent stim/replay check: {c}')
    return {'channel_validity': validity, 'validity_reasons': reasons, 'code_checks': checks}


# ── transfer certification (R7) ───────────────────────────────────────────

def judge_transfer(input_tiles: Sequence[tuple], stages: Sequence[dict[str, Any]], region: Iterable[Any],
                   channel_validity: str) -> dict[str, Any]:
    """Spatial confinement + no-transfer certification from the ACTUAL operations only.

    Declared intermediate codes, declared removal/reset sets and operation labels
    are deliberately not parameters: the families are decided by computed GF(2)
    membership in the propagated input stabilizer group.
    """
    region = frozenset(region)
    qubits = set(region).union(*(p_support(p) for p in input_tiles)) if input_tiles else set(region)
    for st in stages:
        qubits |= stage_support(st)
    input_qubits = frozenset().union(*(p_support(p) for p in input_tiles)) if input_tiles else frozenset()
    tr = Tracker(qubits, input_tiles, {})
    touched: set = set()
    q_reset: set = set()
    q_removed: set = set()
    reasons: set[str] = set()
    per_stage = []
    for s, st in enumerate(stages):
        sup = stage_support(st)
        touched |= sup
        row: dict[str, Any] = {'stage': s, 'type': st['type']}
        if st['type'] == 'U':
            names = [g for g, _ in st['gates']]
            qs = [q for _, qlist in st['gates'] for q in qlist]
            single = all(g in SINGLE_QUBIT_CLIFFORDS for g in names)
            ok = single and len(qs) == len(set(qs)) and set(qs) <= input_qubits | set(region)
            row['family'] = 'F_U' if ok else None
            if not ok:
                reasons.add('non_whitelisted_op')
                row['reason'] = 'non_whitelisted_op'
            tr.unitary(st['gates'], s)
        elif st['type'] == 'M':
            infos = [tr.measure(p, s, j) for j, p in enumerate(st['paulis'])]
            det = [i['kind'] == 'deterministic' for i in infos]
            for p in st['paulis']:
                if len(p) == 1:          # every single-qubit measurement target counts as measured out
                    q_removed.add(p[0][0])
            row['memberships'] = [{'pauli': pj(i['pauli']), 'in_S_t': i['kind'] == 'deterministic',
                                   'records': [r for r in i['relation']['records']] if 'relation' in i else None,
                                   'resets': i['relation']['resets'] if 'relation' in i else None,
                                   'sign': i['relation']['sign'] if 'relation' in i else None,
                                   'record': i['record']} for i in infos]
            if all(det):
                row['family'] = 'F_S'
            else:
                row['family'] = None
                row['reason'] = 'code_changing_measurement_not_certified'
                reasons.add('code_changing_measurement_not_certified')
        elif st['type'] == 'R':
            for q, b in st['resets']:
                q_reset.add(q)
                tr.reset(q, b, s)
            row['family'] = None
            row['reason'] = 'footprint_changing'
            reasons.add('footprint_changing')
        else:
            row['family'] = None
            row['reason'] = 'non_whitelisted_op'
            reasons.add('non_whitelisted_op')
        per_stage.append(row)
    if q_removed:
        reasons.add('footprint_changing')
    sc = 'confined' if touched <= region else 'region_violation'
    if sc != 'confined':
        reasons.add('spatial_confinement_violation')
    if channel_validity != 'valid':
        reasons.add('channel_not_valid')
    tc = 'certified' if not reasons else 'out_of_scope'
    srt = lambda xs: [qj(q) for q in sorted(xs)]
    return {
        'spatial_confinement': sc, 'transfer_certification': tc, 'reasons': sorted(reasons),
        'per_stage': per_stage,
        'derived': {'touched': srt(touched), 'q_reset': srt(q_reset), 'q_removed': srt(q_removed),
                    'outside_region': srt(touched - region)},
        'n_prefix_records': tr.n_prefix,
        'scope_note': 'certified only for F_U/F_S compositions; out_of_scope means not verified, never a pass',
    }


FS_EVIDENCE_SEEDS = tuple(range(8))
_RESET_GATES = {'X': 'RX', 'Y': 'RY', 'Z': 'R'}


def _reset_factors(expr: Sequence) -> list[list]:
    """Reset (preparation) factors of odd multiplicity in a logged product: ``[stage, *qubit, basis]``."""
    par: dict[tuple, int] = {}
    for e in expr:
        if e[0] == 'r':
            par[tuple(e[1:])] = par.get(tuple(e[1:]), 0) ^ 1
    return [list(k) for k in sorted((k for k, v in par.items() if v), key=str)]


def _fs_space(input_tiles: Sequence[tuple], stages: Sequence[dict[str, Any]], region: Iterable[Any]) -> Space:
    qubits = set(region).union(*(p_support(p) for p in input_tiles)) if input_tiles else set(region)
    for st in stages:
        qubits |= stage_support(st)
    return Space(qubits)


def _stage_unitary(sp: Space, st: dict[str, Any]) -> stim.Circuit:
    u = stim.Circuit()
    for g, qs in st['gates']:
        u.append(g, [sp.idx[q] for q in qs])
    return u


def _fs_prefix(sp: Space, input_tiles: Sequence[tuple], stages: Sequence[dict[str, Any]], t: int, j: int) -> stim.Circuit:
    """Ideal circuit up to (excluding) measurement j of stage t: input tile MPPs, then the actual operations."""
    c = stim.Circuit()
    c.append('I', list(range(sp.n)))
    for p in input_tiles:
        c.append('MPP', sp.mpp_targets(p))
    for s, st in enumerate(stages[:t + 1]):
        if st['type'] == 'M':
            for p in (st['paulis'] if s < t else st['paulis'][:j]):
                c.append('MPP', sp.mpp_targets(p))
        elif s == t:
            break
        elif st['type'] == 'R':
            for q, b in st['resets']:
                c.append(_RESET_GATES[b], [sp.idx[q]])
        else:
            c += _stage_unitary(sp, st)
    return c


def _record_table(input_tiles: Sequence[tuple], stages: Sequence[dict[str, Any]]) -> dict[int, tuple[int, int, tuple]]:
    """record index -> (stage, local index, measured operator); input tiles have stage -1."""
    out = {i: (-1, i, tuple(p)) for i, p in enumerate(input_tiles)}
    k = len(input_tiles)
    for s, st in enumerate(stages):
        if st['type'] == 'M':
            for j, p in enumerate(st['paulis']):
                out[k] = (s, j, tuple(p))
                k += 1
    return out


def _fs_gf2_problem(sp: Space, input_tiles: Sequence[tuple], stages: Sequence[dict[str, Any]], t: int, j: int,
                    mem: dict[str, Any]) -> str | None:
    """(a) The recorded factors, each moved to the start of measurement (t, j) through the actual unitary
    stages, must sum (symplectically) to the measured operator; a factor overwritten by a later reset or
    a value that is not a record measured earlier is not evidence."""
    table = _record_table(input_tiles, stages)
    factors: list[tuple[int, tuple]] = []
    for r in mem.get('records') or []:
        if not isinstance(r, int) or r not in table:
            return f'references an unrecorded value {r!r}'
        s_r, j_r, p = table[r]
        if (s_r, j_r) >= (t, j):
            return f'references record {r}, not measured before the operator'
        factors.append((s_r, p))
    for f in mem.get('resets') or []:
        s_f, q, b = f[0], qk(list(f[1:-1])), f[-1]
        if not (isinstance(s_f, int) and 0 <= s_f < t) or stages[s_f]['type'] != 'R' \
                or (q, b) not in [tuple(x) for x in stages[s_f]['resets']]:
            return f'reset factor {f} is not an actual reset before stage {t}'
        factors.append((s_f, ((q, b),)))
    acc = 0
    for s0, p in factors:
        ps = sp.ps(p)
        for s in range(s0 + 1, t):
            st = stages[s]
            if st['type'] == 'U':
                ps = ps.after(_stage_unitary(sp, st))
            elif st['type'] == 'R':
                xs, zs = ps.to_numpy()
                sup = {sp.qubits[i] for i in np.flatnonzero(xs | zs)}
                if sup & {q for q, _ in st['resets']}:
                    return f'factor from stage {s0} is overwritten by a reset at stage {s}'
        acc ^= sp.ps_vec(ps)
    if acc != sp.vec(pk(mem['pauli'])):
        return 'sum of the recorded factors differs from the measured operator'
    return None


def fs_membership_checks(input_tiles: Sequence[tuple], stages: Sequence[dict[str, Any]], t: int, j: int,
                         mem: dict[str, Any], region: Iterable[Any] = ()) -> dict[str, Any]:
    """Independent checks of one recorded F_S membership {pauli P, records R, resets, sign s} of
    measurement j of stage t (none uses the tracker):

    (a) GF(2) coefficients (``_fs_gf2_problem``);
    (b) signed membership: ``has_flow(I -> s*P, measurements=R, unsigned=False)`` holds and the
        sign-flipped flow does not, on the actual ideal prefix circuit.  A flow from the identity
        holds for every input state, so a logical Pauli that is merely deterministic in the default
        |0...0> state is rejected;
    (c) auxiliary only: TableauSimulator expectation == s*(-1)^(sum of R) for every seed (default state).
    (a) and (b) are the evidence; (c) alone never certifies membership."""
    sp = _fs_space(input_tiles, stages, region)
    out: dict[str, Any] = {'t': t, 'j': j}
    if not mem.get('in_S_t') or mem.get('records') is None or mem.get('sign') not in (1, -1):
        out.update(evidenced=False, gf2_problem='membership not evidenced', gf2_coefficients=False,
                   signed_has_flow_membership=False, tableau_auxiliary=False, tableau_expectations=[])
        return out
    out['evidenced'] = True
    out['gf2_problem'] = _fs_gf2_problem(sp, input_tiles, stages, t, j, mem)
    out['gf2_coefficients'] = out['gf2_problem'] is None
    prefix = _fs_prefix(sp, input_tiles, stages, t, j)
    recs = [r for r in mem['records'] if isinstance(r, int)]
    target = sp.ps(pk(mem['pauli'])) * mem['sign']
    ident = stim.PauliString(sp.n)
    try:
        flow = (len(recs) == len(mem['records']) and _flow_ok(prefix, ident, target, recs)
                and not _flow_ok(prefix, ident, -target, recs))
    except (ValueError, IndexError):
        flow = False
    out['signed_has_flow_membership'] = flow
    exps = []
    tab = len(recs) == len(mem['records'])
    for seed in FS_EVIDENCE_SEEDS:
        sim = stim.TableauSimulator(seed=seed)
        sim.do_circuit(prefix)
        rec = sim.current_measurement_record()
        if not tab or any(r >= len(rec) for r in recs):
            tab = False
            break
        got = sim.peek_observable_expectation(sp.ps(pk(mem['pauli'])))
        exps.append(got)
        if got != mem['sign'] * (-1) ** (sum(rec[r] for r in recs) % 2):
            tab = False
    out['tableau_auxiliary'] = tab
    out['tableau_expectations'] = exps
    return out


def verify_fs_evidence(input_tiles: Sequence[tuple], stages: Sequence[dict[str, Any]], judgment: dict[str, Any],
                       region: Iterable[Any] = ()) -> list[str]:
    """Independent check of every stage recorded as F_S: the memberships must list exactly the actual
    measured operators and each must pass (a) GF(2) coefficients and (b) the signed has_flow membership;
    the TableauSimulator expectation (c) is an auxiliary cross-check (reported, never sufficient)."""
    problems = []
    fs_rows = [row for row in judgment.get('per_stage', []) if row.get('family') == 'F_S']
    for row in fs_rows:
        s = row.get('stage')
        if not isinstance(s, int) or not (0 <= s < len(stages)) or stages[s]['type'] != 'M':
            problems.append(f'F_S stage {s}: not an actual measurement stage')
            continue
        mems = row.get('memberships') or []
        actual = list(stages[s]['paulis'])
        if len(mems) != len(actual) or any(pk(m['pauli']) != tuple(p) for m, p in zip(mems, actual)):
            problems.append(f'F_S stage {s}: recorded memberships do not list the actual measured operators')
        for j, mem in enumerate(mems):
            r = mem.get('record')
            chk = fs_membership_checks(input_tiles, stages, s, j, mem, region)
            if not chk['evidenced']:
                problems.append(f'F_S stage {s} record {r}: membership not evidenced')
                continue
            if not chk['gf2_coefficients']:
                problems.append(f'F_S stage {s} record {r}: (a) GF(2) coefficient check failed: {chk["gf2_problem"]}')
            if not chk['signed_has_flow_membership']:
                problems.append(f'F_S stage {s} record {r}: (b) signed has_flow membership I -> s*P failed')
            if not chk['tableau_auxiliary']:
                problems.append(f'F_S stage {s} record {r}: (c) auxiliary simulator expectation '
                                f'{chk["tableau_expectations"]} differs from the recorded relation')
    return sorted(set(problems))


def judge_transfer_signature_ok() -> bool:
    params = set(inspect.signature(judge_transfer).parameters)
    return params == {'input_tiles', 'stages', 'region', 'channel_validity'}


def legacy_plan09_ffix(codes: Sequence[Code], stages: Sequence[dict[str, Any]], region: Iterable[Any]) -> bool:
    """Plan-09 F_fix predicate, recomputed for the report comparison only (never used as a verdict)."""
    region = frozenset(region)
    datasets = {frozenset(c.data) for c in codes}
    if len(datasets) != 1:
        return False
    tiles = set().union(*(c.tile_paulis for c in codes))
    for st in stages:
        if st['type'] == 'R':
            return False
        if st['type'] == 'U' and any(stim.gate_data(g).is_two_qubit_gate for g, _ in st['gates']):
            return False
        if st['type'] == 'M' and any(p not in tiles for p in st['paulis']):
            return False
        if not stage_support(st) <= region:
            return False
    return True


def non_localization(tr_snapshots: Sequence[list[stim.PauliString]], sp: Space, data: Sequence[Any],
                     sides: dict[str, frozenset]) -> list[dict[str, int]]:
    """g_t(S) = dim{P on data\\S in N(S_t)} - dim{P on data\\S in S_t} per step and side (recorded only)."""
    out = []
    for gens in tr_snapshots:
        vecs = [sp.ps_vec(g) for g in gens]
        rank_all = gf2_rank(vecs)
        row = {}
        for s, sset in sides.items():
            a = [q for q in data if q not in sset]
            amask = 0
            for q in a:
                i = sp.idx[q]
                amask |= (1 << i) | (1 << (i + sp.n))
            full = (1 << (2 * sp.n)) - 1
            r_a = gf2_rank(v & amask for v in vecs)
            r_c = gf2_rank(v & (full ^ amask) for v in vecs)
            row[s] = (2 * len(a) - r_a) - (rank_all - r_c)
        out.append(row)
    return out


# ── candidate channels ────────────────────────────────────────────────────

def candidate_channel(size: str, name: str) -> dict[str, Any]:
    w, h = GATE_SIZES[size]
    if name in ('BR_c1', 'BR_fwd'):
        frm, to = ('exchanged', 'standard') if name == 'BR_c1' else ('standard', 'exchanged')
        sched = s_sync(w, h, 'A', frm, to)
        codes = s_sync_codes(sched)
        stages = [stage_m([tile.pauli for tile in codes[step].tiles if tile.pauli not in codes[step - 1].tile_paulis])
                  for step in range(1, len(codes))]
        c_from, c_to = typed_code(w, h, 'A', frm), typed_code(w, h, 'A', to)
        if codes[0].tile_paulis != c_from.tile_paulis or codes[-1].tile_paulis != c_to.tile_paulis:
            raise ToolError('S_sync endpoints differ from C_from/C_to')
        codes[0], codes[-1] = c_from, c_to
        return {'name': name, 'codes': codes, 'stages': stages, 'schedule': sched}
    c_from = typed_code(w, h, 'B', 'exchanged')
    c_to = typed_code(w, h, 'A', 'standard')
    if name == 'H1':
        return {'name': name, 'codes': [c_from, c_to], 'stages': [stage_u([('H', list(c_from.data))])]}
    if name == 'D1':
        return {'name': name, 'codes': [c_from, c_to], 'stages': [stage_m([t.pauli for t in c_to.tiles])]}
    raise ValueError(name)


def instance_region(w: int, h: int) -> frozenset:
    return frozenset((u, v) for u in range(w) for v in range(h))


def analyse_channel(chan: dict[str, Any], region: Iterable[Any], *, rect: tuple | None,
                    declared: dict[str, list] | None = None, distances: bool = True) -> dict[str, Any]:
    codes = chan['codes']
    stages = chan['stages']
    cert = channel_certificate(codes[0], stages, codes[-1])
    tr: Tracker = cert.pop('_tracker')
    cls = classify_channel(codes, cert)
    judgment = judge_transfer([t.pauli for t in codes[0].tiles], stages, region, cls['channel_validity'])
    fs_problems = verify_fs_evidence([t.pauli for t in codes[0].tiles], stages, judgment)
    if fs_problems:
        raise ToolError(f'F_S evidence failed its independent check: {fs_problems}')
    rec: dict[str, Any] = {
        'channel': chan['name'], 'codes': [code_json(c) for c in codes],
        'stages': [stage_json(s) for s in stages],
        'certificate': cert, **cls,
        'spatial_confinement': judgment['spatial_confinement'],
        'transfer_certification': judgment['transfer_certification'],
        'transfer': judgment,
        'declared': declared if declared is not None else {'q_reset': [], 'q_removed': []},
        'legacy_plan09_ffix': legacy_plan09_ffix(codes, stages, region),
    }
    if distances:
        drows = []
        for c, ch in zip(codes, cls['code_checks']):
            if ch['valid_k1']:
                d = code_distances(c)
                drows.append({'code': c.name, 'dX': d['X'], 'dZ': d['Z']})
            else:
                drows.append({'code': c.name, 'status': 'not_applicable',
                              'reason': f'k={ch["k"]}, noncommuting={ch["noncommuting_pairs"]}'})
        rec['step_distances'] = drows
        exact = [r for r in drows if 'dX' in r]
        if exact and len(exact) == len(drows) and all(r['dX']['status'] == 'exact' and r['dZ']['status'] == 'exact'
                                                     for r in exact):
            rec['distance_status'] = 'exact'
            rec['min_dX'] = min(r['dX']['value'] for r in exact)
            rec['min_dZ'] = min(r['dZ']['value'] for r in exact)
        elif any(r.get('status') == 'not_applicable' for r in drows):
            rec['distance_status'] = 'not_applicable'
            rec['distance_reason'] = 'some declared step code is not a commuting k=1 code'
        else:
            rec['distance_status'] = 'upper_bound_only'
            rec['distance_reason'] = 'non_graphlike'
            rec['distance_evidence'] = [r for r in drows if 'dX' in r]
    rec['non_localization_diagnostic'] = nd_record(codes[0], stages, rect)
    return rec


def nd_record(c0: Code, stages: Sequence[dict[str, Any]], rect: tuple | None) -> Any:
    """Non-localization diagnostic g_t(S) of the actual propagated group (t = 0 is the input group)."""
    if rect is None:
        return 'not_applicable'
    qubits = set(c0.data).union(*(stage_support(s) for s in stages)) if stages else set(c0.data)
    tr = Tracker(qubits, [t.pauli for t in c0.tiles], {})
    snaps = [[g.out for g in tr.gens]]
    for s, st in enumerate(stages):
        tr.run_stage(st, s)
        snaps.append([g.out for g in tr.gens])
    return {'scope': 'recorded only; not a certification',
            'g_t_S': non_localization(snaps, tr.sp, c0.data, side_data(*rect))}


# ── G5 protection window ──────────────────────────────────────────────────

class _SynTracker:
    """Detector tracker: starts from the EMPTY group; only code-tile measurements enter it."""

    def __init__(self, sp: Space):
        self.sp = sp
        self.gens: list[tuple[stim.PauliString, frozenset]] = []

    def tile(self, ps: stim.PauliString, rec: int) -> tuple[frozenset, int] | None:
        anti = [k for k, (g, _) in enumerate(self.gens) if not g.commutes(ps)]
        if not anti:
            b = GF2Basis()
            for k, (g, _) in enumerate(self.gens):
                b.add(self.sp.ps_vec(g), 1 << k)
            r, combo = b.reduce(self.sp.ps_vec(ps))
            if not r:
                prod = stim.PauliString(self.sp.n)
                recs: frozenset = frozenset()
                for k in _bits(combo):
                    prod = prod * self.gens[k][0]
                    recs = recs ^ self.gens[k][1]
                if prod == ps:
                    expect = 0
                elif prod == -ps:
                    expect = 1
                else:
                    raise ToolError('syndrome product mismatch')
                # the latest record replaces one generator of the combination (same span), so the next
                # repetition is compared with this measurement rather than with an older round
                ks = _bits(combo)
                same = [k for k in ks if self.gens[k][0] == ps or self.gens[k][0] == -ps]
                self.gens[(same or ks)[-1]] = (ps, frozenset({rec}))
                return recs ^ {rec}, expect
            self.gens.append((ps, frozenset({rec})))
            return None
        pg, pr = self.gens[anti[0]]
        for k in anti[1:]:
            g, r = self.gens[k]
            self.gens[k] = (g * pg, r ^ pr)
        del self.gens[anti[0]]
        self.gens.append((ps, frozenset({rec})))
        return None

    def logical(self, ps: stim.PauliString) -> None:
        if any(not g.commutes(ps) for g, _ in self.gens):
            raise ToolError('logical MPP anticommutes with a syndrome generator')

    def unitary(self, u: stim.Circuit) -> None:
        self.gens = [(g.after(u), r) for g, r in self.gens]

    def reset(self, ps: stim.PauliString) -> None:
        anti = [k for k, (g, _) in enumerate(self.gens) if not g.commutes(ps)]
        if anti:
            pg, pr = self.gens[anti[0]]
            for k in anti[1:]:
                g, r = self.gens[k]
                self.gens[k] = (g * pg, r ^ pr)
            del self.gens[anti[0]]


def build_g5(chan: dict[str, Any], cert: dict[str, Any] | None, basis: str, *, baseline: bool = False,
             layer_c: str | tuple = 'noise', inject_b: tuple | None = None,
             variant: str | None = None) -> dict[str, Any]:
    """Protection-window circuit (plan G5).  layer_c: 'noise' | 'none' | ('pauli', pauli_tuple)."""
    codes, stages = chan['codes'], chan['stages']
    c_from, c_to = codes[0], codes[-1]
    qubits = set(c_from.data) | set(c_to.data)
    for st in stages:
        qubits |= stage_support(st)
    sp = Space(qubits)
    circ = stim.Circuit()
    for q, i in sp.idx.items():
        circ.append('QUBIT_COORDS', [i], sp.coords(q))
    syn = _SynTracker(sp)
    state = {'n': 0}
    detectors: list[dict[str, Any]] = []
    tile_round_rec: dict[tuple[int, int], int] = {}
    stage_rec: dict[tuple[int, int], int] = {}

    def mpp(p: tuple) -> int:
        circ.append('MPP', sp.mpp_targets(p))
        state['n'] += 1
        return state['n'] - 1

    def tile_measure(p: tuple, label: str) -> int:
        r = mpp(p)
        d = syn.tile(sp.ps(p), r)
        if d is not None:
            recs, expect = d
            circ.append('DETECTOR', [stim.target_rec(x - state['n']) for x in sorted(recs)],
                        [len(detectors)])
            detectors.append({'records': sorted(recs), 'expect': expect, 'label': label})
        return r

    l_in = c_from.logical_x if basis == 'X' else c_from.logical_z
    r_in = None
    if variant != 'drop_input':
        r_in = mpp(l_in)
        syn.logical(sp.ps(l_in))
    for rnd in range(G5_INPUTS['rounds_from']):
        for i, t in enumerate(c_from.tiles):
            tile_round_rec[(rnd, i)] = tile_measure(t.pauli, f'b{rnd + 1}:{i}')
        circ.append('TICK')
        if rnd == 0 and inject_b is not None:
            _append_pauli(circ, sp, inject_b)
    if layer_c == 'noise':
        circ.append(G5_INPUTS['noise_channel'], [sp.idx[q] for q in sorted(c_from.data)], G5_INPUTS['noise'])
    elif isinstance(layer_c, tuple) and layer_c[0] == 'pauli':
        _append_pauli(circ, sp, layer_c[1])
    circ.append('TICK')
    if baseline:
        target_code = c_from
        for rnd in range(G5_INPUTS['baseline_rounds_after_noise']):
            for i, t in enumerate(c_from.tiles):
                tile_measure(t.pauli, f'base{rnd + 1}:{i}')
            circ.append('TICK')
        out_pauli, sign, frame = l_in, 1, []
    else:
        target_code = c_to
        for s, st in enumerate(stages):
            if st['type'] == 'M':
                for j, p in enumerate(st['paulis']):
                    stage_rec[(s, j)] = tile_measure(p, f'd{s}:{j}')
            elif st['type'] == 'U':
                u = stim.Circuit()
                for g, qs in st['gates']:
                    u.append(g, [sp.idx[q] for q in qs])
                circ += u
                syn.unitary(u)
            elif st['type'] == 'R':
                for q, b in st['resets']:
                    circ.append({'X': 'RX', 'Y': 'RY', 'Z': 'R'}[b], [sp.idx[q]])
                    syn.reset(sp.ps(((q, b),)))
            circ.append('TICK')
        for rnd in range(G5_INPUTS['rounds_to']):
            for i, t in enumerate(c_to.tiles):
                tile_measure(t.pauli, f'e{rnd + 1}:{i}')
            circ.append('TICK')
        c = cert['certificates'][basis]
        out_pauli, sign = pk(c['output_pauli']), c['sign']
        last = G5_INPUTS['rounds_from'] - 1
        frame = [tile_round_rec[(last, i)] for i in c['a_input_tiles']]
        frame += [stage_rec[(s, j)] for s, j in c['b_stage_measurements']]
        if c['c_resets'] or c['unrecorded_frame']:
            raise ToolError('reset/unrecorded frame factors are not supported by the G5 builder')
    r_out = mpp(out_pauli)
    syn.logical(sp.ps(out_pauli))
    obs = set(frame) if variant != 'drop_frame' else set()
    for r in (r_in, r_out):
        if r is not None:
            obs ^= {r}
    circ.append('OBSERVABLE_INCLUDE', [stim.target_rec(x - state['n']) for x in sorted(obs)], 0)
    if variant == 'dup_logical_detector':
        circ.append('DETECTOR', [stim.target_rec(x - state['n']) for x in sorted(obs)], [len(detectors)])
        detectors.append({'records': sorted(obs), 'expect': 1 if sign == -1 else 0, 'label': 'dup_logical'})
    logical_recs = {r for r in (r_in, r_out) if r is not None}
    return {'circuit': circ, 'detectors': detectors, 'observable': sorted(obs),
            'observable_expect': 1 if sign == -1 else 0, 'r_in': r_in, 'r_out': r_out,
            'logical_records_in_detectors': sorted(logical_recs & set().union(*(set(d['records']) for d in detectors)))
            if detectors else [],
            'tile_round_rec': tile_round_rec, 'n_records': state['n'], 'space': sp, 'target_code': target_code,
            'c_from': c_from, 'basis': basis}


def _append_pauli(circ: stim.Circuit, sp: Space, p: tuple) -> None:
    for q, b in p:
        circ.append(b, [sp.idx[q]])


def _tableau_eval(built: dict[str, Any]) -> list[dict[str, Any]]:
    circ = built['circuit']
    out = []
    for k in range(G5_INPUTS['tableau_shots']):
        sim = stim.TableauSimulator(seed=G5_INPUTS['tableau_seed0'] + k)
        sim.do_circuit(circ)
        rec = sim.current_measurement_record()
        fired = [i for i, d in enumerate(built['detectors'])
                 if (sum(rec[r] for r in d['records']) % 2) != d['expect']]
        obs = sum(rec[r] for r in built['observable']) % 2
        out.append({'fired': fired, 'observable_flip': obs != built['observable_expect']})
    return out


def g5_checks(chan: dict[str, Any], cert: dict[str, Any], basis: str, from_distances: dict[str, Any]) -> dict[str, Any]:
    """Checks (1)-(4) before any search; failures raise ToolError (hard failure)."""
    c_from = chan['codes'][0]
    res: dict[str, Any] = {}
    noisy = build_g5(chan, cert, basis)
    if noisy['logical_records_in_detectors']:
        raise ToolError('logical record inside a detector')
    try:
        noisy['circuit'].detector_error_model()
    except ValueError as ex:
        raise ToolError(f'(1) DEM generation failed: {str(ex)[:300]}')
    ideal = _tableau_eval(build_g5(chan, cert, basis, layer_c='none'))
    det_ok = all(not r['fired'] and not r['observable_flip'] for r in ideal)
    res['check1_noiseless_determinism'] = {'ok': det_ok, 'shots': len(ideal)}
    # (2) logical injection: anticommuting-type minimum logical of C_from
    wtype = 'Z' if basis == 'X' else 'X'
    wrow = from_distances[wtype]
    witness = pauli((qk(q), wtype) for q in wrow['witness'])
    inj = _tableau_eval(build_g5(chan, cert, basis, layer_c=('pauli', witness)))
    inj_ok = all(not r['fired'] and r['observable_flip'] for r in inj)
    res['check2_logical_injection'] = {'ok': inj_ok, 'witness': pj(witness), 'weight': len(witness)}
    # (3) syndrome injection between the two C_from rounds
    q0 = sorted(c_from.data)[0]
    err = ((q0, 'X' if basis == 'X' else 'Z'),)
    built3 = build_g5(chan, cert, basis, layer_c='none', inject_b=err)
    sp = built3['space']
    eps = sp.ps(err)
    second = {r for (rnd, _), r in built3['tile_round_rec'].items() if rnd == 1}
    expected = sorted(i for i, d in enumerate(built3['detectors'])
                      if d['label'].startswith('b2:')
                      and not sp.ps(c_from.tiles[int(d['label'].split(':')[1])].pauli).commutes(eps))
    syn = _tableau_eval(built3)
    syn_ok = bool(expected) and all(r['fired'] == expected for r in syn) and all(
        set(built3['detectors'][i]['records']) & second for i in expected)
    res['check3_syndrome_injection'] = {'ok': syn_ok, 'pauli': pj(err), 'position': 'between b1 and b2',
                                        'expected_detectors': expected,
                                        'basis_of_expectation': 'b2 detectors of C_from tiles anticommuting with the Pauli'}
    info_c = _tableau_eval(build_g5(chan, cert, basis, layer_c=('pauli', err)))
    res['info_syndrome_injection_at_c'] = {'fired': info_c[0]['fired'], 'note': 'recorded only (no pass/fail)'}
    # (4) baseline
    base = build_g5(chan, cert, basis, baseline=True)
    base_ideal = _tableau_eval(build_g5(chan, cert, basis, baseline=True, layer_c='none'))
    base_det = all(not r['fired'] and not r['observable_flip'] for r in base_ideal)
    g, msg = _shortest_graphlike(base['circuit'])
    static = from_distances[wtype]['value']
    res['check4_baseline'] = {'ok': base_det and g == static, 'graphlike_shortest': g, 'static_bfs': static,
                              'noiseless_determinism': base_det, 'message': msg}
    for k in ('check1_noiseless_determinism', 'check2_logical_injection', 'check3_syndrome_injection', 'check4_baseline'):
        if not res[k]['ok']:
            raise ToolError(f'G5 {k} failed: {res[k]}')
    res['detectors'] = len(noisy['detectors'])
    res['detector_records'] = [d['records'] for d in noisy['detectors']]
    res['observable_records'] = noisy['observable']
    res['r_in'], res['r_out'] = noisy['r_in'], noisy['r_out']
    res['circuit_sha256'] = _sha(str(noisy['circuit']))
    res['_noisy'] = noisy
    return res


def _shortest_graphlike(circ: stim.Circuit) -> tuple[int | None, str | None]:
    try:
        return len(circ.shortest_graphlike_error()), None
    except ValueError as ex:
        return None, str(ex)[:300]


def g5_search(built: dict[str, Any]) -> dict[str, Any]:
    circ = built['circuit']
    row: dict[str, Any] = {'inputs': dict(WITNESS_INPUTS)}
    try:
        errors = circ.search_for_undetectable_logical_errors(
            dont_explore_edges_with_degree_above=WITNESS_INPUTS['dont_explore_edges_with_degree_above'],
            dont_explore_detection_event_sets_with_size_above=WITNESS_INPUTS['dont_explore_detection_event_sets_with_size_above'],
            dont_explore_edges_increasing_symptom_degree=WITNESS_INPUTS['dont_explore_edges_increasing_symptom_degree'],
            canonicalize_circuit_errors=WITNESS_INPUTS['canonicalize_circuit_errors'])
    except ValueError as ex:
        row.update(status='unknown_within_limits', reason='search_limit', weight=None,
                   evidence={'message': str(ex)[:300], 'limits': dict(WITNESS_INPUTS)})
        return row
    sp: Space = built['space']
    acc: dict[Any, stim.PauliString] = {}
    ps = stim.PauliString(sp.n)
    for e in errors:
        for part in e.circuit_error_locations[0].flipped_pauli_product:
            t = part.gate_target
            single = stim.PauliString(sp.n)
            single[t.qubit_value] = t.pauli_type
            ps = ps * single
    w, _ = sp.pauli_of(ps)
    row['witness'] = pj(w)
    row['weight'] = len(w)
    row['reported_errors'] = len(errors)
    return row


def verify_g5_witness(chan: dict[str, Any], cert: dict[str, Any] | None, basis: str, witness: tuple,
                      baseline: bool = False) -> bool:
    ev = _tableau_eval(build_g5(chan, cert, basis, baseline=baseline, layer_c=('pauli', witness)))
    return all(not r['fired'] and r['observable_flip'] for r in ev)


def analyse_protection(size: str, name: str) -> dict[str, Any]:
    chan = candidate_channel(size, name)
    w, h = GATE_SIZES[size]
    cert = channel_certificate(chan['codes'][0], chan['stages'], chan['codes'][-1])
    cert.pop('_tracker')
    cls = classify_channel(chan['codes'], cert)
    rec: dict[str, Any] = {'channel': name, 'channel_validity': cls['channel_validity'],
                           'stages': [stage_json(s) for s in chan['stages']]}
    if 'schedule' in chan:
        rec['schedule'], rec['user_scope'] = SCHEDULE_LABEL, SCHEDULE_USER_SCOPE
    if cls['channel_validity'] != 'valid':
        rec.update(protection_comparison='not_applicable', reason='channel_not_valid', bases={})
        return rec
    from_d = code_distances(chan['codes'][0], brute=False, stim_cross=False)
    bases = {}
    degraded = False
    for basis in ('X', 'Z'):
        chk = g5_checks(chan, cert, basis, from_d)
        noisy = chk.pop('_noisy')
        found = g5_search(noisy)
        if 'witness' in found:
            ok = verify_g5_witness(chan, cert, basis, pk(found['witness']))
            if not ok:
                raise ToolError(f'G5 transition witness failed re-verification: {found}')
            found['status'] = 'found_verified'
            found['meaning'] = 'validated upper bound of the transition-window fault distance (ideal MPP, single layer)'
        wtype = 'Z' if basis == 'X' else 'X'
        lb = from_d[wtype]['value']
        sg, _ = _shortest_graphlike(noisy['circuit'])
        cmp = 'not_determined_within_limits'
        if found.get('status') == 'found_verified' and found['weight'] < lb:
            cmp = 'degraded'
            degraded = True
        bases[basis] = {'checks': chk, 'search': found, 'static_distance_from': lb,
                        'static_distance_type': wtype, 'transition_graphlike_shortest': sg,
                        'comparison': cmp,
                        'comparison_evidence': {'baseline_certified_lower_bound': lb,
                                                'transition_upper_bound': found.get('weight'),
                                                'limits': dict(WITNESS_INPUTS)}}
    rec['bases'] = bases
    rec['protection_comparison'] = 'degraded' if degraded else 'not_determined_within_limits'
    rec['static_distance_columns'] = {'C_from': {k: from_d[k]['value'] for k in 'XZ'}}
    to_d = code_distances(chan['codes'][-1], brute=False, stim_cross=False)
    rec['static_distance_columns']['C_to'] = {k: to_d[k]['value'] for k in 'XZ'}
    return rec


# ── analyses (generator payloads; deterministic) ──────────────────────────

def _code_record(code: Code, *, brute: bool | None = None) -> dict[str, Any]:
    ch = code_check(code)
    rec = {'name': code.name, 'check': ch, 'n_tiles': len(code.tiles)}
    rec['distances'] = code_distances(code, brute=brute) if ch['valid_k1'] else 'not_applicable'
    return rec


def make_surface_code_equivalence(w: int, h: int) -> dict[str, Any]:
    from cultiv._construction._surface_code import make_surface_code
    ref = make_surface_code(w, h)

    def uvf(c):
        x, y = c.real, c.imag
        u, v = (x - y) / 2, (x + y) / 2
        return (int(u) if u == int(u) else u, int(v) if v == int(v) else v)
    a = {(uvf(t.measure_qubit), t.basis, frozenset(uvf(q) for q in t.data_set)) for t in ref.tiles}
    mine = typed_code(w, h, 'A', 'standard')
    b = {(t.measure, t.basis, t.support) for t in mine.tiles}
    return {'equal': a == b, 'make_surface_code_tiles': len(a), 'rect_code_tiles': len(b)}


def common_pair(w: int, h: int) -> dict[str, Any]:
    a, b = typed_code(w, h, 'A', 'standard'), typed_code(w, h, 'B', 'exchanged')
    sp = Space(a.data)
    xd = sp.vec(pauli((q, 'X') for q in a.data))
    zd = sp.vec(pauli((q, 'Z') for q in a.data))
    out = {'odd_by_odd': w % 2 == 1 and h % 2 == 1, 'X_D_Z_D_anticommute': not sp.commute(xd, zd)}
    for label, code in (('A_standard', a), ('B_exchanged', b)):
        vecs = [sp.vec(t.pauli) for t in code.tiles]
        bs = GF2Basis()
        for v in vecs:
            bs.add(v, 0)
        out[label] = {'X_D_commutes_all': all(sp.commute(xd, v) for v in vecs),
                      'Z_D_commutes_all': all(sp.commute(zd, v) for v in vecs),
                      'X_D_nontrivial': bool(bs.reduce(xd)[0]), 'Z_D_nontrivial': bool(bs.reduce(zd)[0])}
    out['common_logical_pair'] = (out['X_D_Z_D_anticommute'] and all(
        out[k][f] for k in ('A_standard', 'B_exchanged')
        for f in ('X_D_commutes_all', 'Z_D_commutes_all', 'X_D_nontrivial', 'Z_D_nontrivial')))
    out['oracle_expectation'] = 'odd x odd => common pair (Codex review-05 F1); even dims: computed value recorded'
    return out


def schedule_record(sched: dict[str, Any], c_from: Code, c_to: Code) -> dict[str, Any]:
    codes = s_sync_codes(sched)
    w, h = sched['W'], sched['H']
    region_ok = all(0 <= q[0] < w and 0 <= q[1] < h for c in codes for q in c.data) and all(
        -0.5 <= t.measure[0] <= w - 0.5 and -0.5 <= t.measure[1] <= h - 0.5 for c in codes for t in c.tiles)
    steps = []
    for t, c in enumerate(codes):
        ch = code_check(c)
        row = {'t': t, 'cuts': sched['steps'][t]['cuts'], 'n_tiles': len(c.tiles), 'check': ch}
        if t:
            prev = codes[t - 1].tile_paulis
            row['tiles_added'] = len(c.tile_paulis - prev)
            row['tiles_removed'] = len(prev - c.tile_paulis)
        row['distances'] = code_distances(c) if ch['valid_k1'] else 'not_applicable'
        steps.append(row)
    return {'schedule': {k: v for k, v in sched.items() if k != 'steps'},
            'schedule_label': SCHEDULE_LABEL, 'user_scope': SCHEDULE_USER_SCOPE,
            'T': sched['T'], 'K': sched['K'],
            'endpoint_from_equal': codes[0].tile_paulis == c_from.tile_paulis,
            'endpoint_to_equal': codes[-1].tile_paulis == c_to.tile_paulis,
            'within_region': region_ok, 'steps': steps,
            'all_steps_commuting_k1': all(s['check']['valid_k1'] for s in steps),
            'literal_formula_comparison': literal_schedule(w, h, sched['colouring'], sched['from'], sched['to'],
                                                           sched['rect'][0], sched['rect'][2])}


def analyse_gate(size: str) -> dict[str, Any]:
    w, h = GATE_SIZES[size]
    codes = {f'{c}/{s}': typed_code(w, h, c, s) for c, s in CODE_TYPES}
    rec: dict[str, Any] = {'size': size, 'W': w, 'H': h, 'n': w * h,
                           'codes': {k: _code_record(c) for k, c in codes.items()}}
    rec['make_surface_code_equivalence'] = make_surface_code_equivalence(w, h)
    flip = xz_flip(codes['A/standard'])
    rec['xz_flip_identity'] = {'B_exchanged_equals_xzflip_A_standard':
                               flip.tile_paulis == codes['B/exchanged'].tile_paulis,
                               'tiles': len(flip.tiles)}
    rec['common_pair'] = common_pair(w, h)
    rec['s_sync'] = {
        'BR_c1': schedule_record(s_sync(w, h, 'A', 'exchanged', 'standard'), codes['A/exchanged'], codes['A/standard']),
        'BR_fwd': schedule_record(s_sync(w, h, 'A', 'standard', 'exchanged'), codes['A/standard'], codes['A/exchanged']),
    }
    h1 = candidate_channel(size, 'H1')
    cert = channel_certificate(h1['codes'][0], h1['stages'], h1['codes'][-1])
    cert.pop('_tracker')
    rec['h1_map'] = {'logical_map': cert['logical_map'],
                     'expected': {'X': 'Z', 'Z': 'X', 'Y': '-Y'},
                     'reproduced': cert['logical_map'] == {'X': 'Z', 'Z': 'X', 'Y': '-Y'}}
    return rec


def analyse_candidate(size: str, name: str) -> dict[str, Any]:
    w, h = GATE_SIZES[size]
    chan = candidate_channel(size, name)
    rec = analyse_channel(chan, instance_region(w, h), rect=(0, w - 1, 0, h - 1))
    rec['size'] = size
    rec['derived'] = rec['transfer']['derived']
    rec['protection_comparison'] = ('in_protection_artifact' if size in PROTECTION_SIZES and name in PROTECTION_CHANNELS
                                    else 'not_scheduled')
    if 'schedule' in chan:
        sched = chan['schedule']
        rec['schedule_T'] = sched['T']
        rec['schedule'] = SCHEDULE_LABEL
        rec['user_scope'] = SCHEDULE_USER_SCOPE
        rec['literal_formula_comparison'] = literal_schedule(w, h, sched['colouring'], sched['from'], sched['to'])
    return rec


def run_keyed(key: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """execution_status wrapper: exceptions become explicit tool_error records (never success)."""
    try:
        data = fn()
        return {'key': key, 'execution_status': 'completed', **data}
    except Exception as ex:  # noqa: BLE001 - recorded, rejected by the final verifier
        return {'key': key, 'execution_status': 'tool_error', 'error': f'{type(ex).__name__}: {str(ex)[:600]}'}


def gate_payload(size: str) -> dict[str, Any]:
    return {'records': [run_keyed(f'gate/{size}', lambda: analyse_gate(size))]}


def candidates_payload(size: str) -> dict[str, Any]:
    return {'records': [run_keyed(f'candidates/{size}/{c}', lambda c=c: analyse_candidate(size, c))
                        for c in CANDIDATES],
            'not_evaluated': dict(NOT_EVALUATED_CANDIDATES)}


def protection_payload(size: str) -> dict[str, Any]:
    return {'records': [run_keyed(f'protection/{size}/{c}', lambda c=c: analyse_protection(size, c))
                        for c in PROTECTION_CHANNELS]}


# ── fixtures (R5 G3, G5 negatives, R7) ────────────────────────────────────

def _code(name: str, data: Iterable[Any], tiles: Iterable[tuple], lx: tuple, lz: tuple) -> Code:
    return Code(name, tuple(sorted(set(data))), tuple(Tile(t) for t in tiles), lx, lz)


def _P(*items) -> tuple:
    return pauli(items)


def g3_fixtures() -> dict[str, Any]:
    out: dict[str, Any] = {}
    one = _code('1q', [0], [], _P((0, 'X')), _P((0, 'Z')))
    c = channel_certificate(one, [stage_u([('H', [0])])], one)
    c.pop('_tracker')
    out['single_qubit_H'] = {'logical_map': c['logical_map'], 'expected': {'X': 'Z', 'Z': 'X', 'Y': '-Y'},
                             'y_plus_rejected': not c['certificates']['Y']['has_flow_sign_flipped'],
                             'pass': c['logical_map'] == {'X': 'Z', 'Z': 'X', 'Y': '-Y'}
                             and not c['certificates']['Y']['has_flow_sign_flipped']}
    std = typed_code(3, 3, 'A', 'standard')
    c = channel_certificate(std, [stage_u([('H', list(std.data))])], xz_flip(std))
    c.pop('_tracker')
    out['transversal_H_3x3'] = {'logical_map': c['logical_map'],
                                'pass': c['logical_map'] == {'X': 'Z', 'Z': 'X', 'Y': '-Y'}}
    right = Code('3x3 right-column X_L', std.data, std.tiles, pauli(((2, v), 'X') for v in range(3)), std.logical_z)
    maps = {}
    for label, target in (('left', std), ('right', right)):
        c = channel_certificate(std, [stage_m([t.pauli for t in std.tiles])], target)
        c.pop('_tracker')
        maps[label] = c['logical_map']
    out['representative_change_3x3'] = {'maps': maps, 'pass': maps['left'] == maps['right'] == {'X': 'X', 'Z': 'Z', 'Y': 'Y'}}
    # MPP Z0Z1 preserves X0X1; MZ0, MZ1 do not
    res = {}
    for label, st in (('mpp_ZZ', stage_m([_P((0, 'Z'), (1, 'Z'))])),
                      ('separate_MZ', stage_m([_P((0, 'Z')), _P((1, 'Z'))]))):
        tr = Tracker([0, 1], [], {'XX': _P((0, 'X'), (1, 'X'))})
        tr.run([st])
        xx = tr.sp.ps(_P((0, 'X'), (1, 'X')))
        res[label] = {'preserved': 'XX' in tr.logicals,
                      'has_flow_XX_to_XX': _flow_ok(tr.circuit, xx, xx, [])}
    out['mpp_zz_preserves_xx'] = {**res, 'pass': res['mpp_ZZ']['preserved'] and res['mpp_ZZ']['has_flow_XX_to_XX']
                                  and not res['separate_MZ']['preserved'] and not res['separate_MZ']['has_flow_XX_to_XX']}
    # sign tamper and frame removal on the 3x3 D1 certificate
    d1 = candidate_channel('3x3', 'D1')
    c = channel_certificate(d1['codes'][0], d1['stages'], d1['codes'][-1])
    tr: Tracker = c.pop('_tracker')
    x = c['certificates']['X']
    sp = tr.sp
    inp = sp.ps(pk(x['input_pauli']))
    outp = sp.ps(pk(x['output_pauli'])) * x['sign']
    out['sign_tamper'] = {'genuine': _flow_ok(tr.circuit, inp, outp, x['measurements']),
                          'tampered': _flow_ok(tr.circuit, inp, -outp, x['measurements'])}
    out['sign_tamper']['pass'] = out['sign_tamper']['genuine'] and not out['sign_tamper']['tampered']
    without = _flow_ok(tr.circuit, inp, outp, []) or _flow_ok(tr.circuit, inp, -outp, [])
    out['frame_removal'] = {'frame_size': len(x['measurements']), 'flow_holds_without_frame': without,
                            'pass': bool(x['measurements']) and not without}
    return out


SLOT_SWAP_PROBE_EXPECTED = {'standard': (3, 3), 'left_slot_replaced': (1, 3), 'fully_swapped': (3, 3)}


def slot_swap_probe() -> dict[str, Any]:
    """Literal reproduction of the operator's plan-03 3x3 hand example (operator-slot-swap-probe.json)."""
    pts = lambda *xs: frozenset(xs)
    bx = [pts((1, 0), (2, 0), (1, 1), (2, 1)), pts((0, 1), (1, 1), (0, 2), (1, 2))]
    bz = [pts((0, 0), (1, 0), (0, 1), (1, 1)), pts((1, 1), (2, 1), (1, 2), (2, 2))]
    old = [('Z', pts((0, 1), (0, 2))), ('Z', pts((2, 0), (2, 1))), ('X', pts((0, 0), (1, 0))), ('X', pts((1, 2), (2, 2)))]
    new = [('X', pts((0, 0), (0, 1))), ('X', pts((2, 1), (2, 2))), ('Z', pts((1, 0), (2, 0))), ('Z', pts((0, 2), (1, 2)))]
    data = [(u, v) for u in range(3) for v in range(3)]
    rows = {}
    for label, slots in (('standard', old), ('left_slot_replaced', [new[0], *old[1:]]), ('fully_swapped', new)):
        tiles = [pauli((q, 'X') for q in s) for s in bx] + [pauli((q, 'Z') for q in s) for s in bz]
        tiles += [pauli((q, b) for q in s) for b, s in slots]
        lx, lz = auto_css_logicals(tuple(data), [Tile(t) for t in tiles])
        code = _code(label, data, tiles, lx, lz)
        ch = code_check(code)
        d = code_distances(code)
        rows[label] = {'k': ch['k'], 'commuting': ch['noncommuting_pairs'] == 0, 'dX': d['X']['value'],
                       'dZ': d['Z']['value'], 'brute_dX': d['X'].get('brute_force'), 'brute_dZ': d['Z'].get('brute_force')}
    ok = all((rows[k]['dX'], rows[k]['dZ']) == v and (rows[k]['brute_dX'], rows[k]['brute_dZ']) == v
             for k, v in SLOT_SWAP_PROBE_EXPECTED.items())
    return {'rows': rows, 'expected': {k: list(v) for k, v in SLOT_SWAP_PROBE_EXPECTED.items()},
            'reproduces_operator_probe': ok,
            'negative_verdict': 'single-slot replacement drops dX to 1: not a distance-preserving S_sync step'}


def r7_fixture_channels() -> dict[str, dict[str, Any]]:
    """R7 fixtures as channels: codes (declared), input tiles, stages, region, declared sets."""
    fx: dict[str, dict[str, Any]] = {}
    std = typed_code(3, 3, 'A', 'standard')
    reg33 = instance_region(3, 3)
    fx['pos_transversal_H_3x3'] = {'codes': [std, xz_flip(std)], 'stages': [stage_u([('H', list(std.data))])],
                                   'region': reg33, 'expect': ('confined', 'certified'), 'rect': (0, 2, 0, 2)}
    right = Code('3x3 right-column X_L', std.data, std.tiles, pauli(((2, v), 'X') for v in range(3)), std.logical_z)
    fx['pos_representative_change_3x3'] = {'codes': [std, right], 'stages': [stage_m([t.pauli for t in std.tiles])],
                                           'region': reg33, 'expect': ('confined', 'certified'), 'rect': (0, 2, 0, 2)}
    bell = _code('bell-resource', [0, 1, 2], [_P((1, 'X'), (2, 'X')), _P((1, 'Z'), (2, 'Z'))], _P((0, 'X')), _P((0, 'Z')))
    fx['pos_bell_resource_remeasure'] = {'codes': [bell, bell], 'stages': [stage_m([_P((1, 'X'), (2, 'X')),
                                                                                   _P((1, 'Z'), (2, 'Z'))])],
                                         'region': {0, 1, 2}, 'expect': ('confined', 'certified')}
    s1 = _code('codex-S1', [0, 1, 2], [_P((0, 'X'), (1, 'X')), _P((1, 'X'), (2, 'X'))],
               _P((2, 'X')), _P((0, 'Z'), (1, 'Z'), (2, 'Z')))
    s2 = _code('codex-S2', [0, 1, 2], [_P((0, 'X'), (1, 'X')), _P((0, 'Z'), (1, 'Z'))], _P((2, 'X')), _P((2, 'Z')))
    codex_stages = [stage_m([_P((0, 'X'), (1, 'X'))]), stage_m([_P((0, 'Z'), (1, 'Z'))])]
    fx['codex_fixed_data_teleport'] = {'codes': [bell, s1, s2], 'stages': codex_stages, 'region': {0, 1, 2},
                                       'expect': ('confined', 'out_of_scope'),
                                       'expect_reasons': ['code_changing_measurement_not_certified']}
    relabel0 = _code('codex-relabelled-input', [0, 1, 2], [_P((1, 'X'), (2, 'X')), _P((1, 'Z'), (2, 'Z'))],
                     _P((0, 'X')), _P((0, 'Z')))
    fx['codex_tile_declared_variant'] = {'codes': [relabel0, s1, s2], 'stages': codex_stages, 'region': {0, 1, 2},
                                         'declared': {'measurement_labels': ['tile of C_1', 'tile of C_2']},
                                         'expect': ('confined', 'out_of_scope'),
                                         'expect_reasons': ['code_changing_measurement_not_certified']}
    grown = rect_code(0, 3, 0, 2, 'A', 'standard', name='3x4 grown')
    final = rect_code(1, 3, 0, 2, 'A', 'standard', name='shifted 3x3')
    col3 = [(3, v) for v in range(3)]
    col0 = [(0, v) for v in range(3)]
    gr_stages = [stage_r([(q, 'Z') for q in col3]), stage_m([t.pauli for t in grown.tiles]),
                 stage_m([_P((q, 'Z')) for q in col0]), stage_m([t.pauli for t in final.tiles])]
    reg_gr = frozenset((u, v) for u in range(4) for v in range(3))
    truthful = {'q_reset': [qj(q) for q in col3], 'q_removed': [qj(q) for q in col0]}
    for label, decl in (('none', None), ('truthful', truthful),
                        ('false_empty', {'q_reset': [], 'q_removed': []}),
                        ('false_relabelled', {'q_reset': [], 'q_removed': [],
                                              'measurement_labels': ['tile'] * 4})):
        fx[f'growth_removal_decl_{label}'] = {'codes': [std, grown, final], 'stages': gr_stages, 'region': reg_gr,
                                              'declared': decl, 'expect': ('confined', 'out_of_scope'),
                                              'expect_reasons': ['code_changing_measurement_not_certified',
                                                                 'footprint_changing'],
                                              'expect_declaration_consistent': label in ('none', 'truthful')}
    tel_in = _code('teleport-in', [0, 1], [_P((1, 'X'))], _P((0, 'X')), _P((0, 'Z')))
    tel_out = _code('teleport-out', [1], [], _P((1, 'X')), _P((1, 'Z')))
    fx['zz_merge_teleport_other_patch'] = {'codes': [tel_in, tel_out],
                                           'stages': [stage_m([_P((0, 'Z'), (1, 'Z'))]), stage_m([_P((0, 'X'))])],
                                           'region': {0}, 'expect': ('region_violation', 'out_of_scope'),
                                           'extra_qubits': [0]}
    bp_in = _code('bellprep-in', [0], [], _P((0, 'X')), _P((0, 'Z')))
    bp_out = _code('bellprep-out', [2], [], _P((2, 'X')), _P((2, 'Z')))
    fx['band_bell_prep_transfer'] = {'codes': [bp_in, bp_out],
                                     'stages': [stage_r([(1, 'Z'), (2, 'Z')]), stage_u([('H', [1])]),
                                                stage_u([('CX', [1, 2])]),
                                                stage_m([_P((0, 'X'), (1, 'X'))]), stage_m([_P((0, 'Z'), (1, 'Z'))])],
                                     'region': {0, 1, 2}, 'expect': ('confined', 'out_of_scope'),
                                     'extra_qubits': [0, 1]}
    sw_in = _code('swap-in', [0, 1], [_P((1, 'Z'))], _P((0, 'X')), _P((0, 'Z')))
    sw_out = _code('swap-out', [0, 1], [_P((0, 'Z'))], _P((1, 'X')), _P((1, 'Z')))
    fx['swap_inside_region'] = {'codes': [sw_in, sw_out], 'stages': [stage_u([('SWAP', [0, 1])])],
                                'region': {0, 1}, 'expect': ('confined', 'out_of_scope'),
                                'expect_reasons': ['non_whitelisted_op']}
    return fx


def declaration_consistent(declared: dict[str, Any] | None, derived: dict[str, list]) -> bool:
    """Declared reset/removal sets must equal the sets derived from the operations (labels are ignored)."""
    if declared is None:
        return True
    return all(sorted(map(tuple, declared[k])) == sorted(map(tuple, derived[k]))
               for k in ('q_reset', 'q_removed') if k in declared)


def analyse_r7_fixture(name: str, fx: dict[str, Any]) -> dict[str, Any]:
    codes = fx['codes']
    cert = channel_certificate(codes[0], fx['stages'], codes[-1], extra_qubits=fx.get('extra_qubits', ()))
    cert.pop('_tracker')
    cls = classify_channel(codes, cert)
    j = judge_transfer([t.pauli for t in codes[0].tiles], fx['stages'], fx['region'], cls['channel_validity'])
    fs = verify_fs_evidence([t.pauli for t in codes[0].tiles], fx['stages'], j)
    nd = nd_record(codes[0], fx['stages'], fx.get('rect'))
    consistent = declaration_consistent(fx.get('declared'), j['derived'])
    got = (j['spatial_confinement'], j['transfer_certification'])
    ok = got == tuple(fx['expect']) and not fs
    if 'expect_reasons' in fx:
        ok = ok and all(r in j['reasons'] for r in fx['expect_reasons'])
    if 'expect_declaration_consistent' in fx:
        ok = ok and consistent == fx['expect_declaration_consistent']
    return {'fixture': name, 'channel_validity': cls['channel_validity'], 'logical_map': cert['logical_map'],
            'stages': [stage_json(s) for s in fx['stages']], 'input_tiles': [pj(t.pauli) for t in codes[0].tiles],
            'region': [qj(q) for q in sorted(fx['region'])],
            'spatial_confinement': j['spatial_confinement'], 'transfer_certification': j['transfer_certification'],
            'reasons': j['reasons'], 'per_stage': j['per_stage'], 'derived': j['derived'],
            'declared': fx.get('declared'), 'declaration_consistent': consistent,
            'non_localization_diagnostic': nd, 'fs_evidence_problems': fs,
            'legacy_plan09_ffix': legacy_plan09_ffix(codes, fx['stages'], fx['region']),
            'expected': {'sc_tc': list(fx['expect']), 'reasons': fx.get('expect_reasons'),
                         'declaration_consistent': fx.get('expect_declaration_consistent')},
            'matches_expectation': ok}


def fs_forgery_negative() -> dict[str, Any]:
    """S = <Z1>: the logical Z0 is +1 in the default |00> state but is not in the code stabilizer group.
    A forged F_S membership of M(Z0) with records=[] and sign=+1 passes the auxiliary tableau
    expectation and must be rejected by (a) GF(2) coefficients and (b) the signed has_flow membership."""
    tiles = [_P((1, 'Z'))]
    stages = [stage_m([_P((0, 'Z'))])]
    genuine = judge_transfer(tiles, stages, {0, 1}, 'valid')
    mem = {'pauli': pj(_P((0, 'Z'))), 'in_S_t': True, 'records': [], 'resets': [], 'sign': 1, 'record': 1}
    forged = {'per_stage': [{'stage': 0, 'type': 'M', 'family': 'F_S', 'memberships': [mem]}]}
    chk = fs_membership_checks(tiles, stages, 0, 0, mem)
    problems = verify_fs_evidence(tiles, stages, forged)
    out = {'input_tiles': [pj(p) for p in tiles], 'stages': [stage_json(s) for s in stages], 'forged_membership': mem,
           'genuine_family': genuine['per_stage'][0]['family'], 'genuine_tc': genuine['transfer_certification'],
           'checks': chk, 'problems': problems,
           'tableau_alone_passes': chk['tableau_auxiliary'],
           'rejected_by_gf2': not chk['gf2_coefficients'],
           'rejected_by_has_flow': not chk['signed_has_flow_membership'],
           'verifier_rejects': any('(b) signed has_flow membership' in p for p in problems)}
    out['pass'] = (out['tableau_alone_passes'] and out['rejected_by_gf2'] and out['rejected_by_has_flow']
                   and out['verifier_rejects'] and out['genuine_family'] is None)
    return out


def r7_fixtures() -> dict[str, Any]:
    rows = {name: analyse_r7_fixture(name, fx) for name, fx in r7_fixture_channels().items()}
    forgery = fs_forgery_negative()
    return {'fixtures': rows, 'signature_has_no_declaration_parameters': judge_transfer_signature_ok(),
            'fs_forgery_negative': forgery,
            'all_match': all(r['matches_expectation'] for r in rows.values()) and judge_transfer_signature_ok()
            and forgery['pass']}


def g5_negatives() -> dict[str, Any]:
    chan = candidate_channel('3x3', 'D1')
    cert = channel_certificate(chan['codes'][0], chan['stages'], chan['codes'][-1])
    cert.pop('_tracker')
    from_d = code_distances(chan['codes'][0], brute=False, stim_cross=False)
    out: dict[str, Any] = {}
    basis = 'X'
    genuine = g5_checks(chan, cert, basis, from_d)
    genuine.pop('_noisy')
    out['genuine_passes'] = all(genuine[k]['ok'] for k in ('check1_noiseless_determinism', 'check2_logical_injection',
                                                              'check3_syndrome_injection', 'check4_baseline'))
    for variant in ('drop_input', 'drop_frame'):
        b = build_g5(chan, cert, basis, variant=variant)
        try:
            b['circuit'].detector_error_model()
            dem_ok = True
        except ValueError:
            dem_ok = False
        ev = _tableau_eval(build_g5(chan, cert, basis, layer_c='none', variant=variant))
        flips = {r['observable_flip'] for r in ev}
        out[variant] = {'dem_generated': dem_ok, 'observable_values_seen': sorted(flips),
                        'rejected': (not dem_ok) or len(flips) > 1}
    wit = pauli((qk(q), 'Z') for q in from_d['Z']['witness'])
    ev = _tableau_eval(build_g5(chan, cert, basis, layer_c=('pauli', wit), variant='dup_logical_detector'))
    fired = any(r['fired'] for r in ev)
    out['dup_logical_detector'] = {'detector_fired_on_logical_injection': fired, 'rejected': fired}
    out['all_rejected'] = all(out[k]['rejected'] for k in ('drop_input', 'drop_frame', 'dup_logical_detector'))
    return out


def negatives_payload() -> dict[str, Any]:
    return {'records': [
        run_keyed('negatives/g3', lambda: {'g3': g3_fixtures()}),
        run_keyed('negatives/slot_swap_probe', lambda: {'probe': slot_swap_probe()}),
        run_keyed('negatives/r7', lambda: {'r7': r7_fixtures()}),
        run_keyed('negatives/g5', lambda: {'g5': g5_negatives()}),
    ]}
