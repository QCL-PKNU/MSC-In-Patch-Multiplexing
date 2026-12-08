"""R2: single-IC open output -> outer patch connection certificate (two sections).

Harness H (test only, noiseless; removing every H operation gives the production circuit, op for op and layer
for layer)
---------------------------------------------------------------------------------------------------------
* t = 0 (one inserted layer): ``R`` on every qubit (stim's implicit |0> made explicit) except ref_B, ``RX``
  on ref_B (so that neither h_B record is deterministic), MPP of every N_T tile,
  ``h_BX = MPP X_B X_N`` and ``h_BZ = MPP Z_B Z_N`` (ref_B Bell-paired with the N_T logical).
* B_open (one inserted layer after the merged IC prefix): ``h_AX = MPP X_A X_in``, ``h_AZ = MPP Z_A Z_in``
  where X_in / Z_in are the transversal signed logicals of IC c's open colour-code output (not stabilisers);
  the support is the IC output data and ref_A only.
* sigma: production record j -> harness record (order preserving bijection onto the non-H records).

Record contract: for every flow L the record set is ``r = r_H xor sigma(r_prod)`` with ``r_H == c_L`` exactly
(table ``C_L``); r_prod holds production records only; the N_T tile harness records are eliminated with
measurement-only flows of the circuit (never kept); the production correction is expressed by r_prod only.
Signs: Y_P := i X_P Z_P (stim product phase) for every pair, the products below are stim Pauli products, so
the sign constants come from the Pauli algebra and never from a table.

Section 1 (B_open -> B_prep -> B_conv -> B_if; B_if = after merge_wait, before the strip reset)
  (a) every output tile has a deterministic signed value, k_out = 1;
  (b) X_A X_out, Z_A Z_out, Y_A Y_out (Y solved separately) hold exactly with their c_L; the opposite sign fails;
  (c) the derived (b, r_prod) equals the production's declared correction table (relation equivalence) and
      nothing leaks: X_A, Z_A, Y_A alone are not determined (tableau, exact)  =>  logical identity.
  Frame composition on the production circuit without harness: R_open = (Y_in, b_open, r_open) at B_open and
  R_if_direct = (Y_out, b_if, r_if) at B_if are solved independently; with kappa = the harness sign of
  Y_A Y_in at B_open and (s_Y, r_prod,Y) the harness Y flow,
      R_if_pred = (Y_out, b_open xor kappa xor s_Y, r_open xor r_prod,Y)  must be equivalent to R_if_direct.
  B_prep connection: the same prediction at B_prep must be equivalent to the compiler frame
  ``compiler_y_frame o g_of`` (draft builder ``y_frame``).  The draft Y readout ``relx xor relz xor y_frame``
  is only a cross-check on the interface = False production path.
Section 2 (B_if -> B_out, the IF-3 joint instrument)
  O1 = Z_A Z_out, O2 = Z_B Z_N, O3 = X_A X_B X_out X_N, O4 = Z_A Z_B hold with their c_L; the ZZ parity
  Z_out Z_N = (-1)^b rec[r_prod]; O_Y = Y_A Y_B Y_out Y_N is solved independently and must equal the product
  O3 * O1 * O2 (records and sign).  A single Y_A Y_out after IF-3 anticommutes with Z_out Z_N and is NOT
  required (recorded as not determined).

Methods: the record sets are solved by GF(2) elimination over ``stim.Circuit.flow_generators`` (unsigned flow
existence is exact); the primary signed decision is the exact backward propagation of ``_exact_flow``; stim
``has_flow`` (probabilistic) and two seeded tableau runs are cross-checks.  For section 1 the record sets may be
solved on a reduced circuit without operations on qubits that never interact with the block before B_if
(N_T, ref_B); the reduction is verified (no mixed operation) and the verdict is always the exact flow on the
full harnessed circuit.
"""

from __future__ import annotations

import dataclasses
import time
from typing import Any, Iterable, Sequence

import numpy as np
import stim

from cultiv import _ic_internal_packing as ip
from cultiv._construction import _exact_flow as ef

H_NAMES = ('h_AX', 'h_AZ', 'h_BX', 'h_BZ')
C_L: dict[str, frozenset] = {
    'X': frozenset({'h_AX'}), 'Z': frozenset({'h_AZ'}), 'Y': frozenset({'h_AX', 'h_AZ'}),
    'O1': frozenset({'h_AZ'}), 'O2': frozenset({'h_BZ'}), 'O3': frozenset({'h_AX', 'h_BX'}),
    'O4': frozenset({'h_AZ', 'h_BZ'}), 'O_Y': frozenset(H_NAMES), 'ZZ': frozenset(),
    'Y_single_after_IF3': frozenset({'h_AX', 'h_AZ'})}      # probe only: must NOT be determined after IF-3
SECTION1 = ('X', 'Z', 'Y')
SECTION2 = ('O1', 'O2', 'O3', 'O4', 'O_Y', 'ZZ')
NOT_REQUIRED = 'Y_A Y_out after IF-3: anticommutes with Z_out Z_N, not determined, not required'


class CertificateError(RuntimeError):
    """Malformed certificate input (never converted into a pass)."""


# ── Paulis ────────────────────────────────────────────────────────────────

def pauli(n: int, items: Iterable[tuple[int, str]]) -> stim.PauliString:
    p = stim.PauliString(n)
    for q, b in items:
        s = stim.PauliString(n)
        s[q] = b
        p *= s
    return p


def y_pair(n: int, xs: Sequence[int], zs: Sequence[int]) -> stim.PauliString:
    y = 1j * (pauli(n, ((q, 'X') for q in xs)) * pauli(n, ((q, 'Z') for q in zs)))
    if y.sign not in (1, -1):
        raise CertificateError('Y = i X Z is not Hermitian (even X/Z overlap)')
    return y


def _bits(p: stim.PauliString, n: int) -> int:
    xs, zs = p.to_numpy()
    v = np.zeros(2 * n, dtype=bool)
    v[:len(xs)] = xs
    v[n:n + len(zs)] = zs
    return int.from_bytes(np.packbits(v, bitorder='little').tobytes(), 'little') if v.any() else 0


def _mask(recs: Iterable[int]) -> int:
    m = 0
    for r in recs:
        m ^= 1 << r
    return m


def _list(mask: int) -> list[int]:
    out, k = [], 0
    while mask:
        if mask & 1:
            out.append(k)
        mask >>= 1
        k += 1
    return out


# ── solver ────────────────────────────────────────────────────────────────

class FlowSolver:
    """GF(2) span of the circuit's flow generators; measurement-only flows kept (K) for record elimination."""

    def __init__(self, circ: stim.Circuit, n: int | None = None):
        self.n = max(circ.num_qubits, n or 0)
        nm = circ.num_measurements
        self.piv: dict[int, tuple[int, int]] = {}
        self.K: list[int] = []
        for f in circ.flow_generators():
            v = _bits(f.input_copy(), self.n) | (_bits(f.output_copy(), self.n) << (2 * self.n))
            ms = _mask((m if m >= 0 else nm + m) for m in f.measurements_copy())
            while v:
                hb = v.bit_length() - 1
                row = self.piv.get(hb)
                if row is None:
                    self.piv[hb] = (v, ms)
                    break
                v ^= row[0]
                ms ^= row[1]
            if not v and ms:
                self.K.append(ms)

    def solve(self, out: stim.PauliString, inp: stim.PauliString | None = None) -> int | None:
        v = _bits(out, self.n) << (2 * self.n)
        if inp is not None:
            v |= _bits(inp, self.n)
        ms = 0
        while v:
            row = self.piv.get(v.bit_length() - 1)
            if row is None:
                return None
            v ^= row[0]
            ms ^= row[1]
        return ms

    def fix(self, r: int, hmask: int, cmask: int) -> int | None:
        """r + (measurement-only flows) with (r & hmask) == cmask, or None."""
        piv: dict[int, int] = {}
        for k in self.K:
            v = k
            while v & hmask:
                hb = (v & hmask).bit_length() - 1
                if hb not in piv:
                    piv[hb] = v
                    break
                v ^= piv[hb]
        t = (r & hmask) ^ cmask
        while t:
            hb = t.bit_length() - 1
            if hb not in piv:
                return None
            r ^= piv[hb]
            t = (r & hmask) ^ cmask
        return r

    def k_projection_rank(self, mask: int) -> int:
        rows = []
        for k in self.K:
            v = k & mask
            for r in rows:
                v = min(v, v ^ r)
            if v:
                rows.append(v)
        return len(rows)


def tableau_signs(circ: stim.Circuit, targets: dict[str, tuple[stim.PauliString, int]], seeds: Sequence[int] = (0, 1),
                  alone: dict[str, stim.PauliString] | None = None) -> dict[str, Any]:
    """Exact signs from noiseless tableau runs: b = parity(record[r]) xor (<P> == -1); a relation that holds
    gives the same b for every seed; ``alone`` Paulis must have expectation 0 (not determined)."""
    out: dict[str, Any] = {k: [] for k in targets}
    alone_out: dict[str, list[int]] = {k: [] for k in (alone or {})}
    for s in seeds:
        sim = stim.TableauSimulator(seed=s)
        sim.do_circuit(circ)
        rec = sim.current_measurement_record()
        for k, (p, r) in targets.items():
            e = sim.peek_observable_expectation(p)
            par = sum(rec[i] for i in _list(r)) % 2
            out[k].append(None if e == 0 else int(par ^ (e == -1)))
        for k, p in (alone or {}).items():
            alone_out[k].append(int(sim.peek_observable_expectation(p)))
    res = {k: {'b': v[0] if len(set(v)) == 1 else None, 'per_seed': v} for k, v in out.items()}
    return {'signs': res, 'alone': alone_out, 'seeds': list(seeds)}


# ── spec / harness ────────────────────────────────────────────────────────

@dataclasses.dataclass
class Spec:
    name: str
    layers: list[list[stim.CircuitInstruction]]        # production, noiseless, gate ops only
    num_qubits: int
    boundaries: dict[str, int]                         # B_open, B_if, B_out (+ B_prep) in production layers
    x_in: list[int]
    z_in: list[int]
    out_x: list[int]
    out_z: list[int]
    nt_x: list[int]
    nt_z: list[int]
    nt_tiles: list[list[tuple[int, str]]] = dataclasses.field(default_factory=list)
    out_tiles: list[list[tuple[int, str]]] = dataclasses.field(default_factory=list)
    out_k: int | None = None
    declared: dict[str, tuple[int, list[int]]] = dataclasses.field(default_factory=dict)   # L -> (b, r_prod)
    annotations: list[list[tuple[str, list[int], list[float]]]] = dataclasses.field(default_factory=list)
    reducible: frozenset = frozenset()                 # qubits never coupled to the block before B_if
    prep: dict[str, Any] | None = None                 # {'x': [...], 'z': [...], 'frame': records} at B_prep
    time_maps: dict[str, dict[str, Any]] = dataclasses.field(default_factory=dict)
    interface: dict[str, Any] = dataclasses.field(default_factory=lambda: {'built': True})
    # production correction contract (what the production consumes at B_out): the tracker's record relations of
    # Z_P Z_N (IF-3 parity, 'zz_records') and of REF_prod Z_out ('z_ref_out_records', REF bound to Z_in at B_prep)
    tracker: dict[str, Any] | None = None


def _records_of(insts: Sequence[stim.CircuitInstruction]) -> int:
    return sum(ip._count_meas(i) for i in insts)


def _mpp(n: int, items: Sequence[tuple[int, str]]) -> stim.CircuitInstruction:
    tg = []
    for k, (q, b) in enumerate(items):
        if k:
            tg.append(stim.target_combiner())
        tg.append({'X': stim.target_x, 'Y': stim.target_y, 'Z': stim.target_z}[b](q))
    return stim.CircuitInstruction('MPP', tg)


def build_harness(spec: Spec, *, extra_h0: Sequence[stim.CircuitInstruction] = (),
                  open_override: Sequence[stim.CircuitInstruction] | None = None) -> dict[str, Any]:
    n = spec.num_qubits
    ref_a, ref_b = n, n + 1
    # ref_B starts in |+>: with ref_B in |0> the N_T start state |0..0> would make h_BZ a deterministic record
    # (Z_B Z_N = +1) and its harness coefficient ambiguous; with |+> both h_B records are random.
    h0 = [stim.CircuitInstruction('R', [stim.GateTarget(q) for q in range(n + 1)]),
          stim.CircuitInstruction('RX', [stim.GateTarget(ref_b)])]
    # every harness MPP is a separate instruction (an identity gate on ref_A between them prevents stim from
    # fusing them into one MPP; with the fused instruction the flow-generator solver produced measurement-only
    # rows that the exact check refutes)
    sep = stim.CircuitInstruction('I', [stim.GateTarget(ref_a)])
    for t in spec.nt_tiles:
        h0 += [_mpp(n + 2, t), sep]
    h0 += [_mpp(n + 2, [(ref_b, 'X')] + [(q, 'X') for q in spec.nt_x]), sep,
           _mpp(n + 2, [(ref_b, 'Z')] + [(q, 'Z') for q in spec.nt_z])]
    h0 += list(extra_h0)
    hopen = list(open_override) if open_override is not None else [
        _mpp(n + 2, [(ref_a, 'X')] + [(q, 'X') for q in spec.x_in]),
        _mpp(n + 2, [(ref_a, 'Z')] + [(q, 'Z') for q in spec.z_in])]
    bo = spec.boundaries['B_open']
    layers = [h0] + spec.layers[:bo] + [hopen] + spec.layers[bo:]
    n_t = sum(_records_of([_mpp(n + 2, t)]) for t in spec.nt_tiles)
    if n_t != len(spec.nt_tiles):
        raise CertificateError(f'{len(spec.nt_tiles) - n_t} empty N_T tiles')
    n_h0 = _records_of(h0)
    r_open_prod = sum(_records_of(L) for L in spec.layers[:bo])
    n_prod = sum(_records_of(L) for L in spec.layers)
    sigma = [j + n_h0 if j < r_open_prod else j + n_h0 + _records_of(hopen) for j in range(n_prod)]
    h_index = {'h_BX': n_t, 'h_BZ': n_t + 1, 'h_AX': n_h0 + r_open_prod, 'h_AZ': n_h0 + r_open_prod + 1}
    h_all = set(range(n_h0)) | {n_h0 + r_open_prod + k for k in range(_records_of(hopen))}
    return {'layers': layers, 'sigma': sigma, 'h_index': h_index, 'h_records': sorted(h_all), 'tile_records': list(range(n_t)),
            'ref_a': ref_a, 'ref_b': ref_b, 'n': n + 2, 'h_layers': (0, bo + 1)}


def harness_layer(spec: Spec, prod_layer: int) -> int:
    """Number of harness layers that end at production layer ``prod_layer`` (exclusive)."""
    return prod_layer + (2 if prod_layer >= spec.boundaries['B_open'] else 1)


def to_circuit(layers: Sequence[Sequence[stim.CircuitInstruction]], *, drop: frozenset = frozenset()) -> tuple[stim.Circuit, list[int | None]]:
    """Layers -> circuit; with ``drop``, target groups entirely on dropped qubits are removed (a group touching
    both sets raises).  Returns the circuit and, per original record, its index in the result (None = dropped)."""
    circ = stim.Circuit()
    rmap: list[int | None] = []
    kept = 0
    for li, layer in enumerate(layers):
        for inst in layer:
            if not drop:
                circ.append(inst)
                k = ip._count_meas(inst)
                rmap.extend(range(kept, kept + k))
                kept += k
                continue
            groups = ip._groups(inst.name, inst.targets_copy())
            keep_t = []
            for g in groups:
                qs = {t.qubit_value for t in g if not t.is_combiner and not t.is_measurement_record_target}
                inside = qs & drop
                if inside and inside != qs:
                    raise CertificateError(f'mixed operation {inst.name} on reduced and kept qubits in layer {li}')
                meas = stim.gate_data(inst.name).produces_measurements
                if inside:
                    if meas:
                        rmap.append(None)
                    continue
                keep_t.append(g)
                if meas:
                    rmap.append(kept)
                    kept += 1
            if keep_t:
                tg = []
                for g in keep_t:
                    if inst.name in ip.PRODUCT_GATES:
                        for k, t in enumerate(g):
                            if k:
                                tg.append(stim.target_combiner())
                            tg.append(t)
                    else:
                        tg.extend(g)
                circ.append(stim.CircuitInstruction(inst.name, tg, inst.gate_args_copy()))
        if li < len(layers) - 1:
            circ.append('TICK')
    return circ, rmap


def strip_harness(hl: Sequence[Sequence[stim.CircuitInstruction]], h_layers: tuple[int, int]) -> list[list[stim.CircuitInstruction]]:
    return [list(L) for i, L in enumerate(hl) if i not in h_layers]


def sigma_problems(spec: Spec, har: dict[str, Any], sigma: Sequence[int] | None = None) -> list[str]:
    sigma = har['sigma'] if sigma is None else sigma
    probs = []
    back = strip_harness(har['layers'], har['h_layers'])
    if [[str(i) for i in L] for L in back] != [[str(i) for i in L] for L in spec.layers]:
        probs.append('removing H does not give the production circuit (ops / layers differ)')
    if any(b <= a for a, b in zip(sigma, sigma[1:])):
        probs.append('sigma is not order preserving')
    if set(sigma) & set(har['h_records']):
        probs.append('sigma maps a production record onto a harness record')
    total = sum(_records_of(L) for L in har['layers'])
    if len(sigma) + len(har['h_records']) != total or sorted(set(sigma) | set(har['h_records'])) != list(range(total)):
        probs.append('sigma and H do not partition the harness records')
    # op identity at every mapped record
    hcirc, _ = to_circuit(har['layers'])
    pcirc, _ = to_circuit(spec.layers)
    hm = _meas_ops(hcirc)
    pm = _meas_ops(pcirc)
    bad = sum(1 for j, g in enumerate(sigma) if j < len(pm) and g < len(hm) and pm[j] != hm[g])
    if bad:
        probs.append(f'sigma maps {bad} records onto different measurement operations')
    refs = {'h_AX': (har['ref_a'], 'X'), 'h_AZ': (har['ref_a'], 'Z'), 'h_BX': (har['ref_b'], 'X'), 'h_BZ': (har['ref_b'], 'Z')}
    for name, (q, b) in refs.items():
        op = hm[har['h_index'][name]] if har['h_index'][name] < len(hm) else ''
        if not op.startswith('MPP') or f'stim.target_{b.lower()}({q})' not in op:
            probs.append(f'{name}: harness record index does not point at MPP {b}_ref ({op[:60]})')
    return probs


def _meas_ops(circ: stim.Circuit) -> list[str]:
    out = []
    for inst in circ.flattened():
        if inst.name in ip.ANNOTATIONS or not stim.gate_data(inst.name).produces_measurements:
            continue
        for g in ip._groups(inst.name, inst.targets_copy()):
            out.append(f'{inst.name}:{",".join(str(t) for t in g)}')
    return out


def annotation_problems(spec: Spec, har: dict[str, Any], extra: Sequence[tuple[str, list[int]]] = ()) -> list[str]:
    """Production DETECTOR / OBSERVABLE / decoder input mapped by sigma never reference an H record; ``extra``
    are harness-numbered annotations (negative controls)."""
    h = set(har['h_records'])
    probs = []
    for L in spec.annotations:
        for name, recs, _ in L:
            if any(r >= len(har['sigma']) for r in recs):
                probs.append(f'{name}: record outside the production')
            elif {har['sigma'][r] for r in recs} & h:
                probs.append(f'{name}: references a harness record')
    for name, recs in extra:
        if set(recs) & h:
            probs.append(f'{name}: references a harness record')
    return probs


# ── flows ─────────────────────────────────────────────────────────────────

def flow_paulis(spec: Spec, har: dict[str, Any]) -> dict[str, stim.PauliString]:
    n = har['n']
    a, b = har['ref_a'], har['ref_b']
    X = lambda qs: pauli(n, ((q, 'X') for q in qs))
    Z = lambda qs: pauli(n, ((q, 'Z') for q in qs))
    ya, yb = y_pair(n, [a], [a]), y_pair(n, [b], [b])
    yout, yn = y_pair(n, spec.out_x, spec.out_z), y_pair(n, spec.nt_x, spec.nt_z)
    return {'X': X([a]) * X(spec.out_x), 'Z': Z([a]) * Z(spec.out_z), 'Y': ya * yout,
            'O1': Z([a]) * Z(spec.out_z), 'O2': Z([b]) * Z(spec.nt_z), 'O3': X([a, b]) * X(spec.out_x) * X(spec.nt_x),
            'O4': Z([a, b]), 'O_Y': ya * yb * yout * yn, 'ZZ': Z(spec.out_z) * Z(spec.nt_z),
            'Y_single_after_IF3': ya * yout,
            'Y_in_open': ya * y_pair(n, spec.x_in, spec.z_in)}


def _solve_section(spec: Spec, har: dict[str, Any], prod_layer: int, names: Sequence[str], paulis: dict[str, stim.PauliString],
                   *, reduce: bool, c_table: dict[str, frozenset] = C_L) -> dict[str, Any]:
    hl = har['layers'][:harness_layer(spec, prod_layer)]
    full, _ = to_circuit(hl)
    drop = frozenset(spec.reducible | {har['ref_b']}) if reduce else frozenset()
    red, rmap, note = _reduced(hl, full, drop)
    drop = drop if note is None else frozenset()
    inv = {v: k for k, v in enumerate(rmap) if v is not None}
    t0 = time.time()
    solver = FlowSolver(red, har['n'])
    t_solver = time.time() - t0
    hset = [h for h in har['h_records'] if h < full.num_measurements]
    hmask_full = _mask(hset)
    hmask_red = _mask(rmap[h] for h in hset if rmap[h] is not None)
    rows: dict[str, Any] = {}
    sol: dict[str, int] = {}
    for L in names:
        need = c_table[L]
        if any(har['h_index'][h] >= full.num_measurements for h in need):
            rows[L] = {'status': 'harness_record_missing'}
            continue
        r = solver.solve(paulis[L])
        if r is None:
            rows[L] = {'status': 'no_flow', 'reason': 'Pauli not in the span of the circuit flows'}
            continue
        cmask = _mask(rmap[har['h_index'][h]] for h in need)
        fixed = solver.fix(r, hmask_red, cmask)
        if fixed is None:
            got = sorted(nm for nm, i in har['h_index'].items() if rmap[i] is not None and (r >> rmap[i]) & 1)
            n_tiles = sum(1 for t in har['tile_records'] if rmap[t] is not None and (r >> rmap[t]) & 1)
            rows[L] = {'status': 'r_H_differs_from_c_L', 'r_H': got, 'c_L': sorted(need), 'tile_records_left': n_tiles}
            continue
        full_r = _mask(inv[k] for k in _list(fixed))
        sol[L] = full_r
        rows[L] = {'status': 'solved'}
    # uniqueness of the logical harness coefficients: every solver measurement-only row touching h_* is checked
    # exactly; a genuine one makes the coefficient ambiguous, a spurious one (not an exact flow) is counted
    hlog = _mask(rmap[har['h_index'][h]] for h in H_NAMES if har['h_index'][h] < full.num_measurements and rmap[har['h_index'][h]] is not None)
    genuine = spurious = 0
    for k in solver.K:
        if k & hlog:
            recs = [inv[x] for x in _list(k)]
            if ef.exact_sign_bit(full, stim.PauliString(full.num_qubits), recs) is None:
                spurious += 1
            else:
                genuine += 1
    return {'circuit': full, 'solutions': sol, 'rows': rows, 'hmask': hmask_full,
            'h_coefficient_ambiguity_rank': genuine, 'spurious_solver_rows_touching_h': spurious,
            'solver_seconds': round(t_solver, 2), 'reduced': bool(drop), 'reduction_unavailable': note,
            'n_records': full.num_measurements}


def _reduced(layers, full: stim.Circuit, drop: frozenset) -> tuple[stim.Circuit, list[int | None], str | None]:
    """The reduced circuit for record solving, or the full circuit with the reason when an operation couples a
    reducible qubit (N_T / ref_B) with the block (the verdict is always the exact flow on the full circuit)."""
    if not drop:
        return full, list(range(full.num_measurements)), None
    try:
        red, rmap = to_circuit(layers, drop=drop)
        return red, rmap, None
    except CertificateError as ex:
        return full, list(range(full.num_measurements)), str(ex)


def _verify(circ: stim.Circuit, p: stim.PauliString, r: int, *, cross: bool = True) -> dict[str, Any]:
    n = max(circ.num_qubits, len(p))
    recs = _list(r)
    if cross:
        cc = ef.cross_check(circ, stim.PauliString(n), p, recs)
        ex, agree = cc['exact'], cc['agree']
    else:
        ex, agree = ef.exact_flow(circ, stim.PauliString(n), p, recs), None
    return {'status': ex['status'], 'b': {'holds': 0, 'opposite_sign': 1}.get(ex['status']),
            'opposite_sign_fails': ex['holds'] != ex['opposite_holds'],       # exactly one sign holds
            'has_flow_agrees': agree, 'reason': ex.get('reason')}


def relations_equivalent(circ: stim.Circuit, p: stim.PauliString, rel1: tuple[int | None, int], rel2: tuple[int | None, int]) -> dict[str, Any]:
    """(b1, r1) ~ (b2, r2) for the same signed P: Delta = r1 xor r2 is a measurement-only flow with sign b1 xor b2."""
    b1, r1 = rel1
    b2, r2 = rel2
    if b1 is None or b2 is None:
        return {'equivalent': False, 'reason': 'a relation does not hold for either sign'}
    n = max(circ.num_qubits, len(p))
    c = ef.exact_sign_bit(circ, stim.PauliString(n), _list(r1 ^ r2))
    if c is None:
        return {'equivalent': False, 'reason': 'Delta is not a deterministic measurement-only flow', 'delta_size': bin(r1 ^ r2).count('1')}
    return {'equivalent': c == (b1 ^ b2), 'reason': None if c == (b1 ^ b2) else 'sign differs', 'delta_size': bin(r1 ^ r2).count('1')}


def _prod_relation(spec: Spec, prod_layer: int, p: stim.PauliString, *, reduce: bool, given: int | None = None) -> dict[str, Any]:
    """(P, b, r) on the production circuit without harness, cut at ``prod_layer`` (r solved independently
    unless ``given``).  stim's implicit |0> start is made explicit (``R`` on every qubit, no records)."""
    start = [[stim.CircuitInstruction('R', [stim.GateTarget(q) for q in range(spec.num_qubits)])]]
    full, _ = to_circuit(start + spec.layers[:prod_layer])
    if given is None:
        red, rmap, _ = _reduced(start + spec.layers[:prod_layer], full, frozenset(spec.reducible) if reduce else frozenset())
        inv = {v: k for k, v in enumerate(rmap) if v is not None}
        r = FlowSolver(red, len(p)).solve(p)
        if r is None:
            return {'circuit': full, 'b': None, 'r': None, 'status': 'not_fixed'}
        r = _mask(inv[k] for k in _list(r))
    else:
        r = given
    b = ef.exact_sign_bit(full, p, _list(r))
    return {'circuit': full, 'b': b, 'r': r, 'status': 'ok' if b is not None else 'no_exact_flow'}


def _ps_prod(p: stim.PauliString, n: int) -> stim.PauliString:
    out = stim.PauliString(n)
    for i in range(min(len(p), n)):
        if p[i]:
            out[i] = '_XYZ'[p[i]]
    return out if p.sign == 1 else -out


def certificate(spec: Spec, *, cross: bool = True, interface_false_crosscheck: dict[str, Any] | None = None,
                c_table: dict[str, frozenset] | None = None, forge: dict[str, Any] | None = None,
                sigma_override: Sequence[int] | None = None, extra_annotations: Sequence[tuple[str, list[int]]] = ()) -> dict[str, Any]:
    """Both sections; ``c_table`` / ``forge`` / ``sigma_override`` / ``extra_annotations`` exist for negative
    controls only (the production verdict always uses ``C_L`` and the derived sigma)."""
    C = dict(C_L if c_table is None else {**C_L, **c_table})
    forge = forge or {}
    t0 = time.time()
    har = build_harness(spec)
    P = flow_paulis(spec, har)
    n = har['n']
    out: dict[str, Any] = {'name': spec.name, 'boundaries': dict(spec.boundaries), 'problems': [], 'notes': []}
    probs = out['problems']
    probs += sigma_problems(spec, har, sigma_override)
    probs += annotation_problems(spec, har, extra_annotations)
    bif, bout = spec.boundaries['B_if'], spec.boundaries['B_out']

    def sec(names, layer, reduce):
        s = _solve_section(spec, har, layer, names, P, reduce=reduce, c_table=C)
        rows = {}
        for L in names:
            row = dict(s['rows'][L])
            if L in s['solutions']:
                r = s['solutions'][L]
                hpart = sorted(nm for nm, i in har['h_index'].items() if (r >> i) & 1)
                r_prod_h = r & ~s['hmask']
                inv_sigma = {g: j for j, g in enumerate(har['sigma'])}
                r_prod = sorted(inv_sigma[g] for g in _list(r_prod_h))
                v = _verify(s['circuit'], P[L], r, cross=cross)
                row.update({'r_H': hpart, 'c_L': sorted(C[L]), 'r_H_equals_c_L': set(hpart) == set(C[L]),
                            'n_r_prod': len(r_prod), 'r_prod': r_prod, **v, 'mask': r})
                if v['status'] != 'holds' and v['status'] != 'opposite_sign':
                    probs.append(f'{L}: exact flow {v["status"]} ({v["reason"]})')
                if not v['opposite_sign_fails']:
                    probs.append(f'{L}: both signs hold')
                if cross and v['has_flow_agrees'] is False:
                    probs.append(f'{L}: has_flow cross-check disagrees')
                if not row['r_H_equals_c_L']:
                    probs.append(f'{L}: r_H {hpart} != c_L {sorted(C_L[L])}')
            else:
                probs.append(f'{L}: {row.get("status")}')
            rows[L] = row
        return s, rows

    # ── section 1 at B_if ──
    s1, rows1 = sec(SECTION1, bif, True)
    out['section1'] = {L: {k: v for k, v in r.items() if k != 'mask'} for L, r in rows1.items()}
    out['section1_meta'] = {'solver_seconds': s1['solver_seconds'], 'reduced': s1['reduced'], 'n_records': s1['n_records'],
                            'h_coefficient_ambiguity_rank': s1['h_coefficient_ambiguity_rank'],
                            'spurious_solver_rows_touching_h': s1['spurious_solver_rows_touching_h'],
                            'reduction_unavailable': s1['reduction_unavailable']}
    if s1['reduction_unavailable']:
        out['notes'].append(f'N_T (or ref_B) is coupled to the block before B_if: {s1["reduction_unavailable"]} '
                            f'(record sets solved on the full circuit; retry premise P5 fails)')
    if s1['h_coefficient_ambiguity_rank']:
        probs.append('section 1: a measurement-only flow touches h_* (harness coefficients not unique)')
    # Y consistency: Y set == X xor Z set up to measurement-only flows, sign from the Pauli algebra
    if all('mask' in rows1[L] for L in SECTION1):
        yx = relations_equivalent(s1['circuit'], P['Y'], (rows1['Y']['b'], rows1['Y']['mask']),
                                  (_y_sign_from_xz(P, rows1), rows1['X']['mask'] ^ rows1['Z']['mask']))
        out['y_from_xz'] = yx
        if not yx['equivalent']:
            probs.append(f'Y relation differs from the X xor Z composition: {yx["reason"]}')
    # declared correction table
    decl = {}
    for L, (b_d, r_d) in spec.declared.items():
        if L not in rows1 or 'mask' not in rows1[L]:
            continue
        rm = _mask(har['h_index'][h] for h in C_L[L]) ^ _mask(har['sigma'][j] for j in r_d)
        eq = relations_equivalent(s1['circuit'], P[L], (rows1[L]['b'], rows1[L]['mask']), (b_d, rm))
        decl[L] = eq
        if not eq['equivalent']:
            probs.append(f'{L}: derived frame differs from the declared correction table ({eq["reason"]})')
    out['declared_table'] = decl
    # leakage + output tiles (tableau, exact; two seeds)
    a = har['ref_a']
    alone = {'X_A': pauli(n, [(a, 'X')]), 'Z_A': pauli(n, [(a, 'Z')]), 'Y_A': pauli(n, [(a, 'Y')])}
    tiles = {f't{i}': (pauli(n, t), 0) for i, t in enumerate(spec.out_tiles)}
    tb = tableau_signs(s1['circuit'], tiles, alone=alone)
    leaked = [k for k, v in tb['alone'].items() if any(v)]
    nondet = [k for k, v in tb['signs'].items() if any(x is None for x in v['per_seed'])]
    out['leakage'] = {'determined_alone': leaked, 'tableau_seeds': tb['seeds']}
    out['output_tiles'] = {'n': len(tiles), 'not_deterministic': nondet[:10], 'k_out': spec.out_k}
    if leaked:
        probs.append(f'logical information leaked: {leaked} determined without the output')
    if nondet:
        probs.append(f'{len(nondet)} output tiles not deterministic at B_if')
    if spec.out_k is not None and spec.out_k != 1:
        probs.append(f'k_out = {spec.out_k}')
    # tableau cross-check of the section-1 signs
    tsg = tableau_signs(s1['circuit'], {L: (P[L], rows1[L]['mask']) for L in SECTION1 if 'mask' in rows1[L]})
    for L, v in tsg['signs'].items():
        if v['b'] != rows1[L]['b']:
            probs.append(f'{L}: tableau sign {v["per_seed"]} != exact {rows1[L]["b"]}')
    # frame composition on the production circuit without harness
    out['composition'] = _composition(spec, har, P, rows1, s1, probs, forge)
    # ── section 2 at B_out ──
    out['interface'] = dict(spec.interface)
    if spec.interface.get('built', True):
        s2, rows2 = _section2(spec, har, P, bout, SECTION2 + ('Y_single_after_IF3',), cross, probs, C)
    else:
        s2, rows2 = {'masks': {}, 'circuit': None}, {'not_applicable': 'IF-3 not built'}
        probs.append(f'IF-3 interface not built for this chain ({spec.interface}); section 1 evaluated at B_conv only')
    out['section2'] = rows2
    if spec.interface.get('built', True) and not forge.get('skip_contract'):
        out['production_contract'] = contract_check(spec, har, P, s2, rows2, probs, forge.get('contract'))
    out['_internal'] = {'har': har, 'P': P, 'masks1': {L: r['mask'] for L, r in rows1.items() if 'mask' in r},
                        'masks2': s2['masks'], 'circuit1': s1['circuit'], 'circuit2': s2['circuit']}
    if interface_false_crosscheck is not None:
        out['interface_false_crosscheck'] = interface_false_crosscheck
        if not interface_false_crosscheck.get('ok'):
            probs.append(f'interface=False draft Y readout cross-check: {interface_false_crosscheck.get("reason")}')
    out['time_maps'] = _time_map_rows(spec, probs)
    out['seconds'] = round(time.time() - t0, 1)
    out['ok'] = not probs
    return out


def product_phase(a: stim.PauliString, b: stim.PauliString, want: stim.PauliString) -> int:
    """phi with a * b = (-1)^phi want (stim product phase); CertificateError if they differ as Paulis."""
    prod = a * b
    if prod == want:
        return 0
    if prod == -want:
        return 1
    raise CertificateError('product is not the wanted Pauli up to a sign')


def _y_sign_from_xz(P: dict[str, stim.PauliString], rows1: dict[str, Any]) -> int | None:
    """Sign of Y_A Y_out implied by the X and Z relations: P_Y = (-1)^phi P_X P_Z, so b_Y = b_X ^ b_Z ^ phi."""
    if rows1['X']['b'] is None or rows1['Z']['b'] is None:
        return None
    return rows1['X']['b'] ^ rows1['Z']['b'] ^ product_phase(P['X'], P['Z'], P['Y'])


def _section2(spec, har, P, bout, names, cross, probs, C=C_L):
    rows = {}
    s = _solve_section(spec, har, bout, names, P, reduce=False, c_table=C)
    inv_sigma = {g: j for j, g in enumerate(har['sigma'])}
    for L in names:
        row = dict(s['rows'][L])
        if L in s['solutions']:
            r = s['solutions'][L]
            v = _verify(s['circuit'], P[L], r, cross=cross)
            hpart = sorted(nm for nm, i in har['h_index'].items() if (r >> i) & 1)
            row.update({'r_H': hpart, 'c_L': sorted(C[L]), 'r_H_equals_c_L': set(hpart) == set(C[L]),
                        'r_prod': sorted(inv_sigma[g] for g in _list(r & ~s['hmask'])), **v, 'mask': r})
        rows[L] = row
    single = rows.pop('Y_single_after_IF3')
    rows_out = {L: {k: v for k, v in r.items() if k != 'mask'} for L, r in rows.items()}
    rows_out['Y_single_after_IF3'] = {'status': single.get('status'), 'required': False, 'note': NOT_REQUIRED,
                                      'determined': single.get('status') in ('holds', 'opposite_sign')}
    for L in SECTION2:
        r = rows[L]
        if r.get('status') not in ('holds', 'opposite_sign'):
            probs.append(f'{L}: {r.get("status")} {r.get("reason", "")}')
            continue
        if not r['r_H_equals_c_L']:
            probs.append(f'{L}: r_H {r["r_H"]} != c_L {r["c_L"]}')
        if not r['opposite_sign_fails']:
            probs.append(f'{L}: both signs hold')
        if cross and r['has_flow_agrees'] is False:
            probs.append(f'{L}: has_flow cross-check disagrees')
    if all(rows[L].get('status') in ('holds', 'opposite_sign') for L in ('O1', 'O2', 'O3', 'O_Y')):
        prod = P['O3'] * P['O1'] * P['O2']
        b = rows['O3']['b'] ^ rows['O1']['b'] ^ rows['O2']['b'] ^ (1 if prod == -P['O_Y'] else 0)
        rows_out['O_Y']['product_phase_O3_O1_O2'] = 1 if prod == -P['O_Y'] else 0
        if prod != P['O_Y'] and prod != -P['O_Y']:
            probs.append('O_Y is not the product O3 O1 O2 (Pauli algebra)')
        else:
            eq = relations_equivalent(s['circuit'], P['O_Y'], (rows['O_Y']['b'], rows['O_Y']['mask']),
                                      (b, rows['O3']['mask'] ^ rows['O1']['mask'] ^ rows['O2']['mask']))
            rows_out['O_Y']['product_O3_O1_O2'] = eq
            if not eq['equivalent']:
                probs.append(f'O_Y differs from O3 O1 O2: {eq["reason"]}')
    if single.get('status') in ('holds', 'opposite_sign'):
        probs.append('Y_A Y_out is determined after IF-3 (the joint instrument did not measure Z_out Z_N)')
    for L, (b_d, r_d) in spec.declared.items():
        if L in SECTION2 and 'mask' in rows.get(L, {}):
            rm = _mask(har['h_index'][h] for h in C_L[L]) ^ _mask(har['sigma'][j] for j in r_d)
            eq = relations_equivalent(s['circuit'], P[L], (rows[L]['b'], rows[L]['mask']), (b_d, rm))
            rows_out[L]['declared'] = eq
            if not eq['equivalent']:
                probs.append(f'{L}: derived frame differs from the declared table ({eq["reason"]})')
    rows_out['meta'] = {'solver_seconds': s['solver_seconds'], 'n_records': s['n_records'],
                        'h_coefficient_ambiguity_rank': s['h_coefficient_ambiguity_rank']}
    if s['h_coefficient_ambiguity_rank']:
        probs.append('section 2: a measurement-only flow touches h_* (harness coefficients not unique)')
    s['masks'] = {L: r['mask'] for L, r in rows.items() if 'mask' in r}
    return s, rows_out


def _composition(spec: Spec, har: dict[str, Any], P: dict[str, stim.PauliString], rows1: dict[str, Any], s1: dict[str, Any],
                 probs: list[str], forge: dict[str, Any] | None = None) -> dict[str, Any]:
    forge = forge or {}
    n0 = spec.num_qubits
    y_in = y_pair(n0, spec.x_in, spec.z_in)
    y_out = y_pair(n0, spec.out_x, spec.out_z)
    bo, bif = spec.boundaries['B_open'], spec.boundaries['B_if']
    out: dict[str, Any] = {}
    # kappa: harness sign of Y_A Y_in at B_open (records c_Y only)
    hc, _ = to_circuit(har['layers'][:harness_layer(spec, bo)])
    rk = _mask(har['h_index'][h] for h in C_L['Y'])
    kappa = ef.exact_sign_bit(hc, P['Y_in_open'], _list(rk))
    out['kappa'] = kappa
    if kappa is None:
        probs.append('kappa: Y_A Y_in is not fixed by h_AX, h_AZ at B_open')
        return out
    ro = _prod_relation(spec, bo, y_in, reduce=True)
    rif = _prod_relation(spec, bif, y_out, reduce=True)
    out['R_open'] = {'b': ro['b'], 'n_r': None if ro['r'] is None else bin(ro['r']).count('1'), 'status': ro['status']}
    out['R_if_direct'] = {'b': rif['b'], 'n_r': None if rif['r'] is None else bin(rif['r']).count('1'), 'status': rif['status']}
    if ro['b'] is None or rif['b'] is None or 'mask' not in rows1.get('Y', {}):
        probs.append(f'composition: R_open {ro["status"]} / R_if_direct {rif["status"]} / Y flow missing')
        return out
    r_y = _mask(rows1['Y']['r_prod'])
    if forge.get('R_open_sign_flip'):
        ro = dict(ro, b=ro['b'] ^ 1)
    pred = (ro['b'] ^ kappa ^ rows1['Y']['b'], ro['r'] ^ r_y)
    eq = relations_equivalent(rif['circuit'], y_out, pred, (rif['b'], rif['r']))
    out['R_if_pred_equiv_direct'] = eq
    if not eq['equivalent']:
        probs.append(f'R_if_pred != R_if_direct: {eq["reason"]}')
    out['_R_open'] = (ro['b'], ro['r'])
    # B_prep connection to the compiler frame
    if spec.prep is not None and 'B_prep' in spec.boundaries:
        bp = spec.boundaries['B_prep']
        y_prep = y_pair(n0, spec.prep['x'], spec.prep['z'])
        hl = har['layers'][:harness_layer(spec, bp)]
        full, _ = to_circuit(hl)
        red, rmap, _ = _reduced(hl, full, frozenset(spec.reducible | {har['ref_b']}))
        inv = {v: k for k, v in enumerate(rmap) if v is not None}
        solver = FlowSolver(red, har['n'])
        py = y_pair(har['n'], [har['ref_a']], [har['ref_a']]) * _ps_prod(y_prep, har['n'])
        r = solver.solve(py)
        row: dict[str, Any] = {}
        if r is None:
            probs.append('B_prep: Y_A Y_prep not fixed')
        else:
            hm_red = _mask(rmap[h] for h in har['h_records'] if h < full.num_measurements and rmap[h] is not None)
            cm = _mask(rmap[har['h_index'][h]] for h in C_L['Y'])
            fixed = solver.fix(r, hm_red, cm)
            if fixed is None:
                probs.append('B_prep: r_H != c_Y')
            else:
                fr = _mask(inv[k] for k in _list(fixed))
                s_prep = ef.exact_sign_bit(full, py, _list(fr))
                inv_sigma = {g: j for j, g in enumerate(har['sigma'])}
                r_prod = _mask(inv_sigma[g] for g in _list(fr & ~_mask(har['h_records'])))
                pc = _prod_relation(spec, bp, y_prep, reduce=False, given=_mask(spec.prep['frame']))
                pred_p = (None if s_prep is None else ro['b'] ^ kappa ^ s_prep, ro['r'] ^ r_prod)
                eqp = relations_equivalent(pc['circuit'], y_prep, pred_p, (pc['b'], pc['r']))
                row = {'s_prep': s_prep, 'compiler_frame_b': pc['b'], 'equivalent': eqp}
                if not eqp['equivalent']:
                    probs.append(f'B_prep: carried frame != compiler_y_frame o g_of ({eqp["reason"]})')
        out['B_prep_connection'] = row
    return out


def harness_frame(spec: Spec, har: dict[str, Any], prod_layer: int, p: stim.PauliString, need: frozenset) -> tuple[int | None, int | None]:
    """(b, harness-numbered record mask) of the harness flow 1 -> p at ``prod_layer`` with r_H == need."""
    hl = har['layers'][:harness_layer(spec, prod_layer)]
    full, _ = to_circuit(hl)
    red, rmap, _ = _reduced(hl, full, frozenset(spec.reducible | {har['ref_b']}))
    inv = {v: k for k, v in enumerate(rmap) if v is not None}
    solver = FlowSolver(red, har['n'])
    r = solver.solve(p)
    if r is None:
        return None, None
    hm = _mask(rmap[h] for h in har['h_records'] if h < full.num_measurements and rmap[h] is not None)
    fixed = solver.fix(r, hm, _mask(rmap[har['h_index'][h]] for h in need))
    if fixed is None:
        return None, None
    fr = _mask(inv[k] for k in _list(fixed))
    return ef.exact_sign_bit(full, p, _list(fr)), fr


def contract_check(spec: Spec, har: dict[str, Any], P: dict[str, stim.PauliString], s2: dict[str, Any], rows2: dict[str, Any],
                   probs: list[str], forge: dict[str, Any] | None = None) -> dict[str, Any]:
    """The production correction contract must reproduce the derived section-2 relations (relation equivalence on
    the harnessed circuit): ZZ parity = (+, tracker Z_P Z_N records); O1 = harness Z_A Z_in frame at B_prep composed
    with the tracker REF_prod Z_out records.  A missing contract fails the certificate."""
    forge = forge or {}
    t = spec.tracker
    if t is None:
        probs.append('production correction contract (tracker frames) missing')
        return {'present': False}
    circ, m, sig = s2['circuit'], s2['masks'], har['sigma']
    out: dict[str, Any] = {'present': True}
    zz = list(t.get('zz_records') or [])
    if forge.get('drop_zz_record') is not None and forge.get('drop_zz_record') is not False and zz:
        zz.remove(forge['drop_zz_record'] if forge['drop_zz_record'] in zz else zz[-1])
    if 'ZZ' not in m or t.get('zz_records') is None:
        probs.append('contract: ZZ relation unavailable')
    else:
        eq = relations_equivalent(circ, P['ZZ'], (rows2['ZZ']['b'], m['ZZ']), (0, _mask(sig[r] for r in zz)))
        out['ZZ'] = eq
        if not eq['equivalent']:
            probs.append(f'contract: tracker ZZ parity differs from the circuit ({eq["reason"]})')
    n = har['n']
    pz = pauli(n, [(har['ref_a'], 'Z')] + [(q, 'Z') for q in t['z_in']])
    b0, r0 = harness_frame(spec, har, t['b_prep_layer'], pz, C_L['O1'])
    out['Z_in_frame_at_B_prep'] = {'b': b0, 'found': r0 is not None}
    if r0 is None or b0 is None or 'O1' not in m or t.get('z_ref_out_records') is None:
        probs.append('contract: O1 composition unavailable (Z_in frame at B_prep or tracker REF Z_out relation)')
        return out
    zr = list(t['z_ref_out_records'])
    if forge.get('drop_zref_record') is not None and forge.get('drop_zref_record') is not False and zr:
        zr.remove(forge['drop_zref_record'] if forge['drop_zref_record'] in zr else zr[-1])
    decl = (b0 ^ (1 if forge.get('flip_o1_sign') else 0), r0 ^ _mask(sig[r] for r in zr))
    eq = relations_equivalent(circ, P['O1'], (rows2['O1']['b'], m['O1']), decl)
    out['O1'] = eq
    if not eq['equivalent']:
        probs.append(f'contract: tracker Z_out frame composed with the B_prep frame differs from O1 ({eq["reason"]})')
    return out


def _time_map_rows(spec: Spec, probs: list[str]) -> dict[str, Any]:
    from cultiv._construction import _surface_finish_interface as sfi
    rows = {}
    for b, tm in spec.time_maps.items():
        if tm is None or b not in spec.boundaries:
            continue
        exp = sfi.TimeMap(spec.boundaries[b], tm.get('wait_layers_failed_attempts', 0))   # boundary layers are absolute
        got = sfi.TimeMap(tm['layers'], tm.get('wait_layers_failed_attempts', 0))
        ok = sfi.time_map_consistent(exp, got)
        rows[b] = {'layers': tm['layers'], 'phase': got.phase, 'ok': ok}
        if not ok:
            probs.append(f'{b}: N_T TimeMap {tm} inconsistent with the boundary layer {spec.boundaries[b]}')
    return rows


def public(x: Any) -> Any:
    """JSON payload: keys starting with '_' (internal circuits / masks) removed recursively."""
    if isinstance(x, dict):
        return {k: public(v) for k, v in x.items() if not (isinstance(k, str) and k.startswith('_'))}
    if isinstance(x, (list, tuple)):
        return [public(v) for v in x]
    return x


# ── rejected rules (recorded as rules that reject a valid path) ───────────

def rule_correction_equals_input_frame(cert: dict[str, Any]) -> bool:
    """REJECTED RULE: 'the correction parity must equal the input frame'.  Returns the rule's verdict."""
    ro = cert['composition'].get('_R_open')
    if ro is None:
        return False
    return all(_mask(cert['section1'][L]['r_prod']) == ro[1] for L in ('Y',))


def rule_single_y_after_if3(cert: dict[str, Any]) -> bool:
    """REJECTED RULE: 'Y_A Y_out must be preserved at B_out'.  Returns the rule's verdict."""
    return bool(cert['section2']['Y_single_after_IF3']['determined'])


# ── toy fixtures ──────────────────────────────────────────────────────────

def _L(text: str) -> list[list[stim.CircuitInstruction]]:
    out: list[list[stim.CircuitInstruction]] = [[]]
    for inst in stim.Circuit(text).flattened():
        if inst.name == 'TICK':
            out.append([])
        else:
            out[-1].append(inst)
    return out


_TOY_IC = 'R 0 1 3 4\nTICK\nH 1\nTICK\nCX 1 0\nTICK\nMX 1\nTICK\nS 0\nTICK\n'      # Y_in frame = record 0 (nontrivial)
_TOY_BODY = {
    'identity': ('TICK\nTICK\n', 0),
    'teleport': ('H 3\nTICK\nCX 3 4\nTICK\nCX 0 3\nTICK\nH 0\nTICK\nM 0 3\nTICK\n', 4),
    'y_double': ('RX 3\nTICK\nCY 3 0\nTICK\nM 3\nTICK\n', 0),
}


def toy_spec(kind: str, *, mutate: str | None = None) -> Spec:
    """Toy IC (qubits 0, 1) with a nontrivial input frame, N_T = qubit 2, IF-3 = MPP Z_out Z_N."""
    body, out_q = _TOY_BODY[kind]
    pre = ''
    if mutate == 'H_insert':
        pre = f'H {out_q}\nTICK\n'
    elif mutate == 'logical_measurement':
        pre = f'MX {out_q}\nTICK\n'
    elif mutate == 'sign_flip':
        pre = f'X {out_q}\nTICK\n'
    elif mutate == 'info_only_in_test_records':
        pre = f'R {out_q}\nTICK\n'
    elif mutate == 'N_T_reinit':
        pre = 'R 2\nTICK\n'
    if_op = f'MPP X{out_q}*X2' if mutate == 'XX' else f'MPP Z{out_q}*Z2'
    text = _TOY_IC + (body + pre if kind != 'identity' else pre + body) + if_op
    layers = _L(text)
    b_open = 5
    b_if = len(layers) - 1
    nrec = sum(_records_of(L) for L in layers)
    declared = {}
    if kind == 'identity':
        declared = {'X': (0, []), 'Z': (0, [])}
    elif kind == 'teleport':
        declared = {'X': (0, [1]), 'Z': (0, [2])}
    elif kind == 'y_double':
        declared = {'X': (0, [1]), 'Z': (0, [1])}
    declared['ZZ'] = (0, [nrec - 1])
    # the toy production's correction contract: Z_out = Z_in(B_open) xor these records; the IF-3 parity record
    z_ref = {'identity': [], 'teleport': [2], 'y_double': [1]}[kind]
    tracker = {'zz_records': [nrec - 1], 'z_ref_out_records': z_ref, 'z_in': [0], 'b_prep_layer': b_open}
    return Spec(name=f'toy_{kind}' + (f'_{mutate}' if mutate else ''), layers=layers, num_qubits=5,
                boundaries={'B_open': b_open, 'B_if': b_if, 'B_out': len(layers)}, x_in=[0], z_in=[0], out_x=[out_q], out_z=[out_q],
                nt_x=[2], nt_z=[2], out_k=1, declared=declared, reducible=frozenset({2}), tracker=tracker)


def toy_fixtures() -> dict[str, Any]:
    rows: dict[str, Any] = {}
    pos = {}
    for kind in ('identity', 'teleport', 'y_double'):
        c = certificate(toy_spec(kind))
        pos[kind] = c
        row = {'ok': c['ok'], 'problems': c['problems'][:5], 'y_r_prod': c['section1']['Y'].get('r_prod'),
               'single_y_after_if3': c['section2']['Y_single_after_IF3']}
        if kind == 'y_double':
            row['y_record_cancelled'] = c['section1']['Y'].get('r_prod') == [] and c['section1']['X'].get('r_prod') == [1]
        if kind == 'identity':
            row['zz_instrument'] = {L: c['section2'][L].get('status') for L in SECTION2}
            row['single_y_not_determined_recorded'] = not c['section2']['Y_single_after_IF3']['determined']
        rows[f'positive_{kind}'] = row
    positives_ok = all(r['ok'] for r in rows.values()) and rows['positive_y_double']['y_record_cancelled'] \
        and rows['positive_identity']['single_y_not_determined_recorded']
    neg: dict[str, Any] = {}

    def rejected(name, cert, needle=None):
        hit = (not cert['ok']) and (needle is None or any(needle in p for p in cert['problems']))
        neg[name] = {'rejected': hit, 'problems': cert['problems'][:3]}

    for m in ('H_insert', 'logical_measurement', 'sign_flip', 'info_only_in_test_records', 'N_T_reinit', 'XX'):
        rejected(m, certificate(toy_spec('identity', mutate=m)))
    rejected('c_L_violation', certificate(toy_spec('identity'), c_table={'X': frozenset({'h_AX', 'h_AZ'})}), 'X:')
    rejected('input_frame_forgery', certificate(toy_spec('identity'), forge={'R_open_sign_flip': True}), 'R_if_pred')
    s = toy_spec('identity')
    s.declared['O_Y'] = (1 ^ (pos['identity']['section2']['O_Y'].get('b') or 0), [])
    rejected('O_Y_sign_forgery', certificate(s), 'O_Y')
    s = toy_spec('y_double')
    s.declared['Y'] = (pos['y_double']['section1']['Y'].get('b'), [1])      # OR instead of XOR of the X / Z records
    rejected('y_double_count_wrong', certificate(s), 'Y:')
    rejected('contract_missing', certificate(dataclasses.replace(toy_spec('identity'), tracker=None)), 'contract')
    rejected('contract_zz_record_dropped', certificate(toy_spec('teleport'), forge={'contract': {'drop_zz_record': True}}), 'contract')
    rejected('contract_z_frame_record_dropped', certificate(toy_spec('teleport'), forge={'contract': {'drop_zref_record': True}}), 'contract')
    rejected('contract_o1_sign_flipped', certificate(toy_spec('identity'), forge={'contract': {'flip_o1_sign': True}}), 'contract')
    har = build_harness(toy_spec('identity'))
    rejected('H_leak', certificate(toy_spec('identity'), extra_annotations=[('DETECTOR', [har['h_index']['h_AX']])]), 'harness record')
    sig = list(har['sigma'])
    sig = [g + 1 for g in sig]
    rejected('sigma_shift', certificate(toy_spec('identity'), sigma_override=sig), 'sigma')
    for name, layers in (('pending_deletion', -3), ('rounding', +2)):
        s = toy_spec('identity')
        s.time_maps = {'B_if': {'layers': s.boundaries['B_if'] + layers, 'wait_layers_failed_attempts': 0}}
        rejected(name, certificate(s), 'TimeMap')
    # rejected rules: each must reject a VALID path (recorded as a rejected rule)
    rules = {'correction_equals_input_frame': not rule_correction_equals_input_frame(pos['identity']),
             'B_out_single_Y_preserved': not rule_single_y_after_if3(pos['identity'])}
    for k, v in rules.items():
        neg[f'rule_{k}'] = {'rejected': v, 'note': 'rule rejects the valid toy path -> rule rejected'}
    return {'rows': rows, 'negatives': neg, 'positives_ok': positives_ok,
            'misses': [k for k, v in neg.items() if not v['rejected']]}


# ── actual production spec ────────────────────────────────────────────────

def production_spec(d: int, c: int, chain: dict[str, Any] | None = None, *, layered: dict[str, Any] | None = None,
                    built: dict[str, Any] | None = None) -> Spec:
    from cultiv._construction import _common_interface as ci
    from cultiv._outer import _production as prd
    built = built or prd.build(d, c, chain)
    lay = layered or prd.layered(built)
    q2i = built['q2i']
    comp = built['components']
    final, nt = comp['norm']['final'], comp['nt']
    logic = prd.ic_output_logicals(d, c)
    chk = ci.code_check(final)
    nt_q = set(built['roles']['N_T'])
    tm = {}
    for b, mark in (('B_prep', 'B_prep'), ('B_conv', 'B_conv'), ('B_if', 'merge')):
        if mark in built['boundaries'] and built['boundaries'][mark].get('time_map'):
            tm[b] = built['boundaries'][mark]['time_map']
    tracker = production_contract(built, lay['boundaries'])
    bounds = {k: v for k, v in lay['boundaries'].items() if k in ('B_open', 'B_prep', 'B_conv', 'B_if', 'B_out')}
    iface = {'built': bool(built['interface_built']), 'seam_status': comp['seam'].get('status'),
             'normalisation_status': (chain or {}).get('normalisation_status'), 'rid': (chain or {}).get('rid')}
    if not iface['built']:
        bounds['B_if'] = bounds['B_conv']
    return Spec(name=f'd{d}_c{c}', layers=lay['layers'], num_qubits=max(lay['num_qubits'], max(q2i.values()) + 1),
                boundaries=bounds, interface=iface,
                x_in=logic['X'], z_in=logic['Z'],
                out_x=sorted(q2i[q] for q, _ in final.logical_x), out_z=sorted(q2i[q] for q, _ in final.logical_z),
                nt_x=sorted(q2i[q] for q, _ in nt.logical_x), nt_z=sorted(q2i[q] for q, _ in nt.logical_z),
                nt_tiles=[[(q2i[q], b) for q, b in t.pauli] for t in nt.tiles],
                out_tiles=[[(q2i[q], b) for q, b in t.pauli] for t in final.tiles], out_k=chk['k'],
                annotations=lay['annotations'], reducible=frozenset(nt_q), tracker=tracker,
                prep={'x': sorted(q2i[q] for q, _ in built['logical_in']['X']), 'z': sorted(q2i[q] for q, _ in built['logical_in']['Z']),
                      'frame': _list(built['y_frame'])},
                time_maps=tm)


def production_contract(built: dict[str, Any], bounds: dict[str, int]) -> dict[str, Any] | None:
    """The production tracker's record relations at the end of the stream (global production records): the IF-3
    parity Z_P Z_N and REF_prod Z_out, where REF_prod is bound to the Escape output Z_in at B_prep.  None when IF-3
    is not built (section 2 does not apply)."""
    from cultiv._construction import _common_interface as ci
    from cultiv._construction import _packed_certification as cert
    from cultiv._construction import _surface_finish_circuit as sfc
    if not built['interface_built']:
        return None
    st, prod = built['state'], built['prod']
    final, nt = built['components']['norm']['final'], built['components']['nt']

    def glob(rel):
        if rel is None:
            return None
        return sorted(prod.symmap[r] if r >= sfc.SYM_BASE else r for r in cert._bits(rel[0]))
    zz = ci.pauli(list(final.logical_z) + list(nt.logical_z))
    q2i = built['q2i']
    return {'zz_records': glob(st.relation('Z', st.pmask(zz)[1])),
            'z_ref_out_records': glob(st.relation('Z', st.pmask(built['ref_pauli']('Z', final.logical_z))[1])),
            'z_in': sorted(q2i[q] for q, _ in built['logical_in']['Z']), 'b_prep_layer': bounds['B_prep'],
            'source': 'draft production tracker (CssState) relations at the end of the stream'}


def interface_false_contract(d: int, c: int, chain: dict[str, Any] | None = None) -> dict[str, Any]:
    """Section-1 X / Z production contract on the interface = False production path (identical to the IF-3 path
    up to B_conv): the draft tracker's REF_prod X_out / Z_out relations at the end of the stream, composed with the
    harness X_A X_in / Z_A Z_in frames at B_prep, must equal the derived X_A X_out / Z_A Z_out relations (relation
    equivalence on the harnessed circuit).  Negatives: a logical Z (resp. X) on the output patch inserted at B_conv
    keeps the contract but flips the X (resp. Z) relation and must be rejected."""
    from cultiv._construction import _common_interface as ci
    from cultiv._construction import _packed_certification as cert
    from cultiv._construction import _surface_finish_circuit as sfc
    from cultiv._outer import _production as prd
    b = prd.build(d, c, chain, interface=False)
    spec = production_spec(d, c, chain, built=b)
    st, prod = b['state'], b['prod']
    final = b['components']['norm']['final']
    har = build_harness(spec)
    n = har['n']
    a = har['ref_a']
    bp, bout = spec.boundaries['B_prep'], spec.boundaries['B_out']
    full, _ = to_circuit(har['layers'][:harness_layer(spec, bout)])
    out: dict[str, Any] = {'rows': {}, 'negatives': {}}
    probs: list[str] = []
    for lt, logical_out, logical_in in (('X', final.logical_x, b['logical_in']['X']), ('Z', final.logical_z, b['logical_in']['Z'])):
        rel = st.relation(lt, st.pmask(b['ref_pauli'](lt, logical_out))[1])
        if rel is None:
            probs.append(f'{lt}: tracker REF_prod {lt}_out relation missing')
            continue
        trk = sorted(prod.symmap[r] if r >= sfc.SYM_BASE else r for r in cert._bits(rel[0]))
        p_in = pauli(n, [(a, lt)] + [(b['q2i'][q], lt) for q, _ in logical_in])
        b0, r0 = harness_frame(spec, har, bp, p_in, C_L[lt])
        p_out = pauli(n, [(a, lt)] + [(b['q2i'][q], lt) for q, _ in logical_out])
        bd, rd = harness_frame(spec, har, bout, p_out, C_L[lt])
        if None in (b0, r0, bd, rd):
            probs.append(f'{lt}: harness frame at B_prep or B_out not found')
            continue
        decl = (b0, r0 ^ _mask(har['sigma'][r] for r in trk))
        eq = relations_equivalent(full, p_out, (bd, rd), decl)
        out['rows'][lt] = {'equivalent': eq, 'n_tracker_records': len(trk)}
        if not eq['equivalent']:
            probs.append(f'{lt}: tracker contract differs from the derived relation ({eq["reason"]})')
            continue
        # negative: the opposite logical operator inserted at B_conv (contract unchanged) must be rejected
        flip_support = final.logical_z if lt == 'X' else final.logical_x
        gate = 'Z' if lt == 'X' else 'X'
        hl = [list(L) for L in har['layers'][:harness_layer(spec, bout)]]
        hl.insert(harness_layer(spec, spec.boundaries['B_conv']),
                  [stim.CircuitInstruction(gate, [stim.GateTarget(b['q2i'][q]) for q, _ in flip_support])])
        mut, _ = to_circuit(hl)
        v = _verify(mut, p_out, rd, cross=False)
        still = v['status'] in ('holds', 'opposite_sign') and relations_equivalent(mut, p_out, (v['b'], rd), decl)['equivalent']
        out['negatives'][f'logical_{gate}_inserted_at_B_conv'] = not still
        if still:
            probs.append(f'{lt}: logical {gate} insertion not rejected by the contract')
    out['problems'] = probs
    out['ok'] = not probs and set(out['rows']) == {'X', 'Z'}
    out['scope'] = 'interface=False production path (shared with the IF-3 path up to B_conv); tracker state at B_if is not exposed'
    return out


def interface_false_crosscheck(d: int, c: int, chain: dict[str, Any] | None = None) -> dict[str, Any]:
    """The draft's Y readout formula (relx xor relz xor y_frame) on the interface = False production path,
    against an independently solved relation of the same Pauli on that circuit."""
    from cultiv._construction import _surface_finish_circuit as sfc
    b = sfc.build_production(d, c, chain, harness=True, noise=False, interface=False)
    circ = b['circuit']
    flat = list(circ.flattened())
    n = 0
    obs, last_mpp, cut = None, None, None
    for k, inst in enumerate(flat):
        if inst.name == 'OBSERVABLE_INCLUDE':
            obs = [n + t.value for t in inst.targets_copy() if t.is_measurement_record_target]
        elif inst.name == 'MPP':
            last_mpp, cut = (n, inst), k
        if inst.name not in ('DETECTOR', 'OBSERVABLE_INCLUDE'):
            n += inst.num_measurements
    if obs is None or last_mpp is None or last_mpp[0] not in obs:
        return {'ok': False, 'reason': 'draft Y readout not found'}
    nq = circ.num_qubits
    p = stim.PauliString(nq)
    for t in last_mpp[1].targets_copy():
        if not t.is_combiner:
            p[t.value] = 'X' if t.is_x_target else ('Y' if t.is_y_target else 'Z')
    body = stim.Circuit()
    body.append('R', list(range(nq)))
    for inst in flat[:cut]:
        gd = stim.gate_data(inst.name)
        if inst.name in ip.ANNOTATIONS or (gd.is_noisy_gate and not gd.produces_measurements):
            continue
        body.append(stim.CircuitInstruction(inst.name, inst.targets_copy()) if gd.produces_measurements else inst)
    r_draft = _mask(x for x in obs if x != last_mpp[0])
    b_draft = ef.exact_sign_bit(body, p, _list(r_draft))
    r_dir = FlowSolver(body).solve(p)
    if r_dir is None or b_draft is None:
        return {'ok': False, 'reason': f'draft relation b={b_draft}, independent solve {"none" if r_dir is None else "ok"}'}
    b_dir = ef.exact_sign_bit(body, p, _list(r_dir))
    eq = relations_equivalent(body, p, (b_draft, r_draft), (b_dir, r_dir))
    return {'ok': eq['equivalent'], 'reason': eq['reason'], 'b_draft': b_draft, 'b_direct': b_dir,
            'scope': 'interface=False production path only (cross-check, never the IF-3 verdict)'}


def production_negatives(spec: Spec, cert: dict[str, Any]) -> dict[str, Any]:
    """Negative controls on the actual circuit (exact flow re-checks with the solved record sets)."""
    it = cert['_internal']
    har, P, m1, m2 = it['har'], it['P'], it['masks1'], it['masks2']
    c1, c2 = it['circuit1'], it['circuit2']
    n = har['n']
    rows: dict[str, Any] = {}

    def no_flow_or_sign(circ, p, r, want_b):
        v = _verify(circ, p, r, cross=False)
        return v['status'] == 'no_flow' or v['b'] != want_b

    def insert(circ_layers_end: int, ops: Sequence[stim.CircuitInstruction], at: int) -> stim.Circuit:
        hl = [list(L) for L in har['layers'][:circ_layers_end]]
        hl.insert(at, list(ops))
        return to_circuit(hl)[0]

    lay_if = harness_layer(spec, spec.boundaries['B_if'])
    lay_out = harness_layer(spec, spec.boundaries['B_out'])
    at_conv = harness_layer(spec, spec.boundaries.get('B_conv', spec.boundaries['B_if']))
    if 'Z' in m1:
        xg = stim.CircuitInstruction('X', [stim.GateTarget(q) for q in spec.out_x])
        rows['mid_logical_insertion'] = no_flow_or_sign(insert(lay_if, [xg], at_conv), P['Z'], m1['Z'], cert['section1']['Z']['b'])
    if 'X' in m1:
        bits = _list(m1['X'] & ~_mask(har['h_records']))
        rows['record_drop'] = bool(bits) and no_flow_or_sign(c1, P['X'], m1['X'] ^ (1 << bits[-1]), cert['section1']['X']['b']) \
            if bits else 'not_applicable_no_production_record'
    if 'X' in m1 and 'Z' in m1:
        hx = _mask(har['h_index'][h] for h in C_L['X'])
        hz = _mask(har['h_index'][h] for h in C_L['Z'])
        wrong = hx ^ (m1['Z'] & ~_mask(har['h_records']))
        rows['wrong_correction_table'] = (m1['X'] & ~hx) == (m1['Z'] & ~hz) or no_flow_or_sign(c1, P['X'], wrong, cert['section1']['X']['b'])
    if 'Y' in m1:
        eq = relations_equivalent(c1, P['Y'], (cert['section1']['Y']['b'], m1['Y']), (cert['section1']['Y']['b'] ^ 1, m1['Y']))
        rows['y_sign_forgery'] = not eq['equivalent']
    if 'O1' in m2:
        xx = _mpp(n, [(q, 'X') for q in spec.out_x] + [(q, 'X') for q in spec.nt_x])
        rows['XX_instead_of_ZZ'] = no_flow_or_sign(insert(lay_out, [xx], lay_if), P['O1'], m2['O1'], cert['section2']['O1']['b'])
    if 'O2' in m2:
        rr = stim.CircuitInstruction('R', [stim.GateTarget(q) for q in sorted(set(spec.nt_z))])
        at_prep = harness_layer(spec, spec.boundaries.get('B_prep', spec.boundaries['B_if']))
        rows['N_T_reinitialisation'] = no_flow_or_sign(insert(lay_out, [rr], at_prep), P['O2'], m2['O2'], cert['section2']['O2']['b'])
    for name, dl in (('pending_deletion', -3), ('rounding', 6)):
        tm = {'B_if': {'layers': spec.boundaries['B_if'] + dl, 'wait_layers_failed_attempts': 0}}
        rows[name] = bool(_time_map_rows(dataclasses.replace(spec, time_maps=tm), []) and
                          not _time_map_rows(dataclasses.replace(spec, time_maps=tm), [])['B_if']['ok'])
    if spec.tracker is not None and 'O1' in m2 and 'ZZ' in m2:
        s2v = {'circuit': c2, 'masks': m2}
        nq = c2.num_qubits

        def informative(recs):
            """A contract record whose value is not fixed by itself (dropping it must change the relation);
            records that are deterministic on their own carry no information and are not valid forgeries."""
            for r in reversed(recs or []):
                if ef.exact_sign_bit(c2, stim.PauliString(nq), [har['sigma'][r]]) is None:
                    return r
            return None
        forgeries = [('contract_zz_record_dropped', 'drop_zz_record', informative(spec.tracker.get('zz_records'))),
                     ('contract_z_frame_record_dropped', 'drop_zref_record', informative(spec.tracker.get('z_ref_out_records'))),
                     ('contract_o1_sign_flipped', 'flip_o1_sign', True)]
        for name, key, val in forgeries:
            if val is None:
                rows[name] = 'not_applicable_no_informative_record'
                continue
            tmp: list[str] = []
            contract_check(spec, har, P, s2v, cert['section2'], tmp, {key: val})
            rows[name] = bool(tmp)
    rows['H_leak'] = bool(annotation_problems(spec, har, [('DETECTOR', [har['h_index']['h_AX']])]))
    rows['sigma_shift'] = bool(sigma_problems(spec, har, [g + 1 for g in har['sigma']]))
    misses = [k for k, v in rows.items() if v is False]
    return {'rows': rows, 'misses': misses}
