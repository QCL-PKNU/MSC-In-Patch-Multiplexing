"""plan-33 (rev 6) TCMS: target-constrained measurement synthesis of the grafted-side seam.

Parts (approved plan-33 rev 5 / rev 6, user answer 「구현해.」):

* Part 3 (§B4, G2-pre) -- the complete flow space of a circuit by two independent paths: (1) stim
  ``Circuit.flow_generators``; (2) an own forward symbolic stabiliser simulation of the Choi picture with one variable
  per measurement record (random measurement -> a new generator, deterministic measurement -> a record-only relation,
  reset -> measurement into a hidden variable, conditional correction, elimination of the hidden variable).  The two
  generating sets are compared as signed spans in both directions; completeness is checked as two separate items
  (the Pauli part = the conditional Choi stabiliser, and the record-only part = the allowed record relations, whose
  dimension must equal the number of deterministic measurements of path 2).  Fail-closed: when either path is
  unavailable or the two disagree, the snapshot is ``blocked`` and certifies nothing.  ``boundary_snapshot`` /
  ``stitch`` build on it; toy oracles validate the implementation only (never a substitute for the full-instance
  comparison of an actual circuit).
* Part 2 (§B1, L1) -- the measurement-update algebra of the seam in the work frame (target T = Z(r_P) Z(r_N)):
  A = Z_new restricted to the strip, Pi = {z_y|_{P u N} : y in leftnull(A)}, U = <S_P^Z, S_N^Z>; R-a: T in Pi + U,
  R-b: Pi in U + <T>.  The proposed lemma L1 (``code/docs/outer/tcms_lemma.md``, NOT an established theorem) predicts
  R-a and R-b <=> A2 (b), (c), (d), (f); every instance is decided independently as well (``ci.code_check`` and the
  15-element logical span of the merged code) and the two must agree.
* Part 1 (M0, diagnosis of the historical G_ext family only): the single-mode reconstruction of the recorded V4
  witness, the joint k x beta table, the C-cap certificate and the rank bound.  Never a certificate or an
  impossibility.
* Part 4 -- the seam synthesis (``tcms_case``) and Part 5 -- the common coordinates / reservation / layout and the
  store contract (five kinds).
* Part 7 (plan-33 rev 15) -- the actual instance: ``FourProduction`` (four neighbour memories, local attempt length
  A vs the global times), the prefix contract, the physical frame (``to_physical``), the assembler with its flow
  certificate and the work-frame comparison circuit C_cmp; counterexample identities and the (a) / (b) replan rule
  of the search (Part 4).
"""

from __future__ import annotations

import itertools
import json
from typing import Any, Iterable, Sequence

import stim

from cultiv._construction import _common_interface as ci


class ToolError(RuntimeError):
    pass


# ══ Part 3: the complete flow space (two independent paths) ═══════════════════════════════════════════════════════
#
# A flow is (px, pz, qx, qz, R, s): input Pauli X^px Z^pz (per qubit I/X/Y/Z, Hermitian, sign +), output Pauli
# (-1)^s X^qx Z^qz, mediated by the records of the bit mask R ("P -> (-1)^s Q xor rec[R]", stim's convention).
# Products are taken with the exact phase (the i-exponent of the input product and of the output product).

_ANNOT = frozenset({'TICK', 'QUBIT_COORDS', 'DETECTOR', 'OBSERVABLE_INCLUDE', 'SHIFT_COORDS'})
_MEAS1 = {'M': 'Z', 'MZ': 'Z', 'MX': 'X', 'MY': 'Y'}
_MR1 = {'MR': 'Z', 'MRZ': 'Z', 'MRX': 'X', 'MRY': 'Y'}
_RESET1 = {'R': 'Z', 'RZ': 'Z', 'RX': 'X', 'RY': 'Y'}
_PAIR = {'MXX': 'X', 'MYY': 'Y', 'MZZ': 'Z'}
_FIX = {'Z': 'X', 'X': 'Z', 'Y': 'Z'}              # correction anticommuting with the reset basis
_BITS = {'I': (0, 0), 'X': (1, 0), 'Y': (1, 1), 'Z': (0, 1)}


def _pc(v: int) -> int:
    return v.bit_count()


def _iexp(x1: int, z1: int, x2: int, z2: int) -> int:
    """Exponent e (mod 4) with P1 P2 = i^e P3 for Hermitian per-qubit Paulis (Aaronson-Gottesman g summed)."""
    y1, xo, zo = x1 & z1, x1 & ~z1, ~x1 & z1
    e = (_pc(y1 & z2 & ~x2) - _pc(y1 & x2 & ~z2) + _pc(xo & z2 & x2) - _pc(xo & z2 & ~x2)
         + _pc(zo & x2 & ~z2) - _pc(zo & x2 & z2))
    return e % 4


def flow_mul(f: tuple, g: tuple) -> tuple:
    px1, pz1, qx1, qz1, r1, s1 = f
    px2, pz2, qx2, qz2, r2, s2 = g
    d = (_iexp(qx1, qz1, qx2, qz2) - _iexp(px1, pz1, px2, pz2)) % 4
    if d % 2:
        raise ToolError('flow product with an odd phase difference (inconsistent flows)')
    return (px1 ^ px2, pz1 ^ pz2, qx1 ^ qx2, qz1 ^ qz2, r1 ^ r2, s1 ^ s2 ^ (d == 2))


def _anti(qx: int, qz: int, mx: int, mz: int) -> bool:
    return bool(_pc((qx & mz) ^ (qz & mx)) & 1)


def _pauli_bits(ps: stim.PauliString) -> tuple[int, int, int]:
    """(x, z, sign bit) of a Hermitian stim PauliString."""
    x = z = 0
    for i in range(len(ps)):
        k = ps[i]
        if k in (1, 2):
            x |= 1 << i
        if k in (2, 3):
            z |= 1 << i
    sg = ps.sign
    if sg not in (1, -1):
        raise ToolError(f'non-Hermitian Pauli sign {sg}')
    return x, z, int(sg == -1)


def _bits_ps(x: int, z: int, n: int) -> stim.PauliString:
    out = stim.PauliString(n)
    for i in range(n):
        b = ((x >> i) & 1, (z >> i) & 1)
        if b != (0, 0):
            out[i] = {(1, 0): 'X', (1, 1): 'Y', (0, 1): 'Z'}[b]
    return out


def flows_stim(circ: stim.Circuit) -> dict[str, Any]:
    """Path 1: stim's flow generators, normalised (input sign moved to the output)."""
    try:
        gens = circ.flow_generators()
    except Exception as ex:                      # an unavailable path is recorded, never replaced
        return {'available': False, 'reason': f'{type(ex).__name__}: {str(ex)[:200]}', 'flows': []}
    nm = circ.num_measurements
    out = []
    for fl in gens:
        px, pz, ps_ = _pauli_bits(fl.input_copy())
        qx, qz, qs_ = _pauli_bits(fl.output_copy())
        r = 0
        for m in fl.measurements_copy():
            r ^= 1 << (m if m >= 0 else nm + m)
        out.append((px, pz, qx, qz, r, ps_ ^ qs_))
    return {'available': True, 'flows': out, 'n': circ.num_qubits, 'n_records': nm}


def _gate_tableau(name: str) -> stim.Tableau:
    return stim.Tableau.from_named_gate(name)


def _conj(f: list, tab: stim.Tableau, qs: Sequence[int]) -> None:
    """Output Pauli of flow f conjugated by the gate (tableau) acting on qubits qs (in place)."""
    qx, qz = f[2], f[3]
    if not any(((qx | qz) >> q) & 1 for q in qs):
        return
    small = stim.PauliString(len(qs))
    for j, q in enumerate(qs):
        b = ((qx >> q) & 1, (qz >> q) & 1)
        if b != (0, 0):
            small[j] = {(1, 0): 'X', (1, 1): 'Y', (0, 1): 'Z'}[b]
        qx &= ~(1 << q)
        qz &= ~(1 << q)
    res = tab(small)
    sx, sz, sb = _pauli_bits(res)
    for j, q in enumerate(qs):
        if (sx >> j) & 1:
            qx |= 1 << q
        if (sz >> j) & 1:
            qz |= 1 << q
    f[2], f[3] = qx, qz
    f[5] ^= sb


def _targets_meas(inst: stim.CircuitInstruction) -> list[tuple[int, int, bool]]:
    """Measured operators of one measurement instruction: (x mask, z mask, inverted) in record order."""
    name = inst.name
    tg = inst.targets_copy()
    out = []
    if name in _MEAS1 or name in _MR1:
        b = _BITS[_MEAS1.get(name) or _MR1[name]]
        for t in tg:
            out.append((b[0] << t.value, b[1] << t.value, t.is_inverted_result_target))
    elif name in _PAIR:
        b = _BITS[_PAIR[name]]
        for a, c in zip(tg[::2], tg[1::2]):
            out.append((b[0] * ((1 << a.value) | (1 << c.value)), b[1] * ((1 << a.value) | (1 << c.value)),
                        a.is_inverted_result_target ^ c.is_inverted_result_target))
    elif name == 'MPP':
        groups, cur, join_next = [], [], False
        for t in tg:
            if t.is_combiner:
                join_next = True
                continue
            if cur and not join_next:
                groups.append(cur)
                cur = []
            cur.append(t)
            join_next = False
        if cur:
            groups.append(cur)
        for grp in groups:
            x = z = 0
            inv = False
            for t in grp:
                letter = 'X' if t.is_x_target else ('Y' if t.is_y_target else 'Z')
                bx, bz = _BITS[letter]
                if ((x | z) >> t.value) & 1:
                    raise ToolError('MPP with a repeated qubit in one product')
                x |= bx << t.value
                z |= bz << t.value
                inv ^= t.is_inverted_result_target
            out.append((x, z, inv))
    else:
        raise ToolError(f'unsupported measurement {name}')
    return out


class _Sym:
    """Path 2: forward symbolic simulation (see the module docstring)."""

    def __init__(self, n: int):
        self.n = n
        self.g: list[list] = []                 # [px, pz, qx, qz, R, s, H] (H: hidden variables)
        for q in range(n):
            self.g.append([1 << q, 0, 1 << q, 0, 0, 0, 0])
            self.g.append([0, 1 << q, 0, 1 << q, 0, 0, 0])
        self.rec = 0
        self.hidden = 0
        self.deterministic = 0
        self.random = 0

    @staticmethod
    def _mul(a: list, b: list) -> list:
        f = flow_mul(tuple(a[:6]), tuple(b[:6]))
        return list(f) + [a[6] ^ b[6]]

    def _in_span_output(self, mx: int, mz: int) -> list | None:
        """A product of generators equal to (I -> +-m) (Pauli part), or None."""
        piv: dict[int, tuple[int, int]] = {}
        nn = self.n
        vecs = []
        for i, f in enumerate(self.g):
            vecs.append((f[0] | (f[1] << nn) | (f[2] << 2 * nn) | (f[3] << 3 * nn), 1 << i))
        for v, c in vecs:
            while v:
                b = v.bit_length() - 1
                if b not in piv:
                    piv[b] = (v, c)
                    break
                v ^= piv[b][0]
                c ^= piv[b][1]
        t = (mx << 2 * nn) | (mz << 3 * nn)
        c = 0
        while t:
            b = t.bit_length() - 1
            if b not in piv:
                return None
            t ^= piv[b][0]
            c ^= piv[b][1]
        acc = [0, 0, 0, 0, 0, 0, 0]
        for i in range(len(self.g)):
            if (c >> i) & 1:
                acc = self._mul(acc, self.g[i])
        return acc

    def measure(self, mx: int, mz: int, inv: bool, var: int, hidden: bool) -> None:
        anti = [i for i, f in enumerate(self.g) if _anti(f[2], f[3], mx, mz)]
        newv = (0, var) if hidden else (var, 0)
        if anti:
            p = anti[0]
            for i in anti[1:]:
                self.g[i] = self._mul(self.g[i], self.g[p])
            self.g[p] = [0, 0, mx, mz, newv[0], int(inv), newv[1]]
            self.random += 1
            return
        comb = self._in_span_output(mx, mz)
        if comb is None:
            self.g.append([0, 0, mx, mz, newv[0], int(inv), newv[1]])
            self.random += 1
            return
        # deterministic: comb says m = (-1)^{s xor R xor H}; the outcome bit is var (xor inv)
        if comb[2] != mx or comb[3] != mz:
            raise ToolError('span solve inconsistent')
        self.g.append([0, 0, 0, 0, comb[4] ^ newv[0], comb[5] ^ int(inv), comb[6] ^ newv[1]])
        self.deterministic += 0 if hidden else 1

    def correct(self, cx: int, cz: int, var: int, hidden: bool) -> None:
        for f in self.g:
            if _anti(f[2], f[3], cx, cz):
                if hidden:
                    f[6] ^= var
                else:
                    f[4] ^= var

    def eliminate(self, hv: int) -> None:
        idx = [i for i, f in enumerate(self.g) if f[6] & hv]
        if not idx:
            return
        p = idx[0]
        for i in idx[1:]:
            self.g[i] = self._mul(self.g[i], self.g[p])
        del self.g[p]

    def unitary(self, inst: stim.CircuitInstruction) -> None:
        tab = _gate_tableau(inst.name)
        tg = [t.value for t in inst.targets_copy()]
        k = len(tab)
        for j in range(0, len(tg), k):
            qs = tg[j:j + k]
            for f in self.g:
                _conj(f, tab, qs)


def flows_symbolic(circ: stim.Circuit) -> dict[str, Any]:
    """Path 2 (independent of ``flow_generators``)."""
    n = circ.num_qubits
    sim = _Sym(n)
    ignored: dict[str, int] = {}
    try:
        for inst in circ.flattened():
            name = inst.name
            if name in _ANNOT:
                continue
            gd = stim.gate_data(name)
            if gd.is_noisy_gate and not gd.produces_measurements:
                ignored[name] = ignored.get(name, 0) + 1
                continue
            if name == 'MPAD':
                for t in inst.targets_copy():
                    sim.g.append([0, 0, 0, 0, 1 << sim.rec, t.value & 1, 0])
                    sim.rec += 1
                    sim.deterministic += 1
                continue
            if name in _RESET1:
                b = _BITS[_RESET1[name]]
                c = _BITS[_FIX[_RESET1[name]]]
                for t in inst.targets_copy():
                    q = t.value
                    hv = 1 << sim.hidden
                    sim.hidden += 1
                    sim.measure(b[0] << q, b[1] << q, False, hv, True)
                    sim.correct(c[0] << q, c[1] << q, hv, True)
                    sim.eliminate(hv)
                continue
            if name in _MEAS1 or name in _PAIR or name == 'MPP' or name in _MR1:
                ops = _targets_meas(inst)
                for j, (mx, mz, inv) in enumerate(ops):
                    rv = 1 << sim.rec
                    sim.rec += 1
                    sim.measure(mx, mz, inv, rv, False)
                    if name in _MR1:
                        q = inst.targets_copy()[j].value
                        c = _BITS[_FIX[_MR1[name]]]
                        sim.correct(c[0] << q, c[1] << q, rv, False)
                continue
            if gd.is_unitary:
                sim.unitary(inst)
                continue
            raise ToolError(f'unsupported instruction {name}')
    except ToolError as ex:
        return {'available': False, 'reason': str(ex), 'flows': []}
    if any(f[6] for f in sim.g):
        return {'available': False, 'reason': 'hidden variable left after elimination', 'flows': []}
    return {'available': True, 'flows': [tuple(f[:6]) for f in sim.g], 'n': n, 'n_records': sim.rec,
            'deterministic_measurements': sim.deterministic, 'random_measurements': sim.random, 'ignored_noise': ignored}


def _vec(f: tuple, n: int) -> int:
    return f[0] | (f[1] << n) | (f[2] << 2 * n) | (f[3] << 3 * n) | (f[4] << 4 * n)


class SpanBasis:
    """GF(2) echelon basis of flows with combination tracking (signed membership by the exact product)."""

    def __init__(self, flows: Sequence[tuple], n: int):
        self.flows, self.n = list(flows), n
        self.piv: dict[int, tuple[int, int]] = {}
        for i, f in enumerate(self.flows):
            v, c = _vec(f, n), 1 << i
            while v:
                b = v.bit_length() - 1
                if b not in self.piv:
                    self.piv[b] = (v, c)
                    break
                v ^= self.piv[b][0]
                c ^= self.piv[b][1]

    @property
    def rank(self) -> int:
        return len(self.piv)

    def product(self, combo: int) -> tuple:
        acc = (0, 0, 0, 0, 0, 0)
        for i, f in enumerate(self.flows):
            if (combo >> i) & 1:
                acc = flow_mul(acc, f)
        return acc

    def member(self, f: tuple) -> str:
        """'signed' (in the span with the same sign), 'opposite_sign', or 'absent'."""
        v, c = _vec(f, self.n), 0
        while v:
            b = v.bit_length() - 1
            if b not in self.piv:
                return 'absent'
            v ^= self.piv[b][0]
            c ^= self.piv[b][1]
        return 'signed' if self.product(c)[5] == f[5] else 'opposite_sign'


def pauli_rank(flows: Sequence[tuple], n: int) -> int:
    return ci.gf2_rank(f[0] | (f[1] << n) | (f[2] << 2 * n) | (f[3] << 3 * n) for f in flows)


def compare_flow_spaces(a: dict[str, Any], b: dict[str, Any], n: int) -> dict[str, Any]:
    """Signed span equality of two generating sets (both directions), with the Pauli / record-only ranks."""
    if not (a.get('available') and b.get('available')):
        return {'status': 'blocked', 'equal': False, 'reason': 'a flow path is unavailable: '
                + '; '.join(str(x.get('reason')) for x in (a, b) if not x.get('available'))}
    ba, bb = SpanBasis(a['flows'], n), SpanBasis(b['flows'], n)
    a_in_b = [bb.member(f) for f in a['flows']]
    b_in_a = [ba.member(f) for f in b['flows']]
    out = {'rank_a': ba.rank, 'rank_b': bb.rank, 'pauli_rank_a': pauli_rank(a['flows'], n), 'pauli_rank_b': pauli_rank(b['flows'], n),
           'a_not_in_b': sum(x != 'signed' for x in a_in_b), 'b_not_in_a': sum(x != 'signed' for x in b_in_a),
           'sign_disagreements': sum(x == 'opposite_sign' for x in a_in_b + b_in_a)}
    out['record_only_dim_a'] = out['rank_a'] - out['pauli_rank_a']
    out['record_only_dim_b'] = out['rank_b'] - out['pauli_rank_b']
    out['equal'] = out['a_not_in_b'] == 0 and out['b_not_in_a'] == 0
    out['status'] = 'agree' if out['equal'] else 'disagree'
    return out


def flow_space(circ: stim.Circuit) -> dict[str, Any]:
    """§B4 (i)-(iii): both paths and the two completeness items.  ``status``: 'complete' only when both paths are
    available and agree, the Pauli parts have the same rank (conditional Choi state item) and the record-only
    dimension equals the number of deterministic measurements of path 2 (allowed record relations item); 'blocked'
    otherwise (fail-closed)."""
    n = circ.num_qubits
    p1, p2 = flows_stim(circ), flows_symbolic(circ)
    cmp_ = compare_flow_spaces(p1, p2, n)
    items = {}
    if cmp_['status'] != 'blocked':
        items['choi_state'] = cmp_['equal'] and cmp_['pauli_rank_a'] == cmp_['pauli_rank_b']
        items['record_relations'] = cmp_['equal'] and cmp_['record_only_dim_a'] == cmp_['record_only_dim_b'] == p2['deterministic_measurements']
    ok = cmp_['status'] == 'agree' and all(items.values()) and len(items) == 2
    return {'status': 'complete' if ok else 'blocked', 'paths': {'stim_flow_generators': p1.get('available'), 'symbolic': p2.get('available')},
            'comparison': cmp_, 'completeness': items, 'n': n, 'n_records': circ.num_measurements,
            'deterministic_measurements': p2.get('deterministic_measurements'), 'flows': p2['flows'] if ok else [],
            'stim_flows': p1['flows'] if ok else [], 'reason': None if ok else (cmp_.get('reason') or 'paths disagree or incomplete')}


def flow_holds(circ: stim.Circuit, f: tuple) -> bool:
    """Validity of one signed flow by the exact backward check (``_exact_flow``; validity only, never completeness)."""
    from cultiv._construction import _exact_flow as ef
    n = circ.num_qubits
    inp = _bits_ps(f[0], f[1], n)
    out = _bits_ps(f[2], f[3], n)
    if f[5]:
        out = -out
    recs = [i for i in range(f[4].bit_length()) if (f[4] >> i) & 1]
    return bool(ef.exact_flow(circ, inp, out, recs)['holds'])


# ── boundary snapshot / stitch ──────────────────────────────────────────────

def layers(circ: stim.Circuit) -> list[stim.Circuit]:
    """The TICK-separated layers of the flattened circuit (annotations kept with their layer)."""
    out, cur = [], stim.Circuit()
    for inst in circ.flattened():
        if inst.name == 'TICK':
            out.append(cur)
            cur = stim.Circuit()
            continue
        cur.append(inst)
    if len(cur):
        out.append(cur)
    return out


def join(ls: Sequence[stim.Circuit]) -> stim.Circuit:
    out = stim.Circuit()
    for c in ls:
        out += c
        out.append('TICK')
    return out


def record_owners(circ: stim.Circuit, owner_of_qubit: dict[int, str]) -> list[str]:
    """The producer of every record (owner of the measured qubits; one owner required)."""
    out = []
    for inst in circ.flattened():
        gd = stim.gate_data(inst.name) if inst.name not in _ANNOT else None
        if gd is None or not gd.produces_measurements:
            continue
        if inst.name == 'MPAD':
            out += ['pad'] * len(inst.targets_copy())
            continue
        for mx, mz, _ in _targets_meas(inst):
            qs = [i for i in range((mx | mz).bit_length()) if ((mx | mz) >> i) & 1]
            owners = sorted({owner_of_qubit.get(q, '?') for q in qs})
            out.append(owners[0] if len(owners) == 1 else '+'.join(owners))
    return out


def boundary_snapshot(circ: stim.Circuit, t_seg0: int, t_cut: int, *, round_end: int | None = None,
                      owner_of_qubit: dict[int, str] | None = None) -> dict[str, Any]:
    """The actual state of a memory at a cut: the complete signed flow space of layers [t_seg0, t_cut) (both paths),
    the producer of every completed record, and the residual gates of the in-progress round (layers [t_cut,
    round_end)).  ``boundary_states`` (layer / phase flags) is never a substitute for this."""
    ls = layers(circ)
    pre = join(ls[t_seg0:t_cut])
    fs = flow_space(pre)
    res = join(ls[t_cut:round_end]) if round_end is not None else stim.Circuit()
    return {'t_seg0': t_seg0, 't_cut': t_cut, 'round_end': round_end, 'prefix': pre, 'residual': res, 'flow_space': fs,
            'producers': record_owners(pre, owner_of_qubit or {}), 'n_records': pre.num_measurements,
            'digest': ci._sha(str(sorted(fs['flows'])) + '|' + str(pre.num_qubits)) if fs['status'] == 'complete' else None}


def snapshot_equal(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if a['flow_space']['status'] != 'complete' or b['flow_space']['status'] != 'complete':
        return False
    n = max(a['flow_space']['n'], b['flow_space']['n'])
    return compare_flow_spaces({'available': True, 'flows': a['flow_space']['flows']},
                               {'available': True, 'flows': b['flow_space']['flows']}, n)['equal'] and a['producers'] == b['producers']


def remap_circuit(circ: stim.Circuit, qmap: dict[int, int]) -> stim.Circuit:
    """The circuit on other qubit indices (detectors / observables dropped: flows ignore them)."""
    out = stim.Circuit()
    for inst in circ.flattened():
        if inst.name in ('DETECTOR', 'OBSERVABLE_INCLUDE', 'QUBIT_COORDS', 'SHIFT_COORDS'):
            continue
        tg = []
        for t in inst.targets_copy():
            if t.is_combiner:
                tg.append(t)
            elif t.is_measurement_record_target or t.is_sweep_bit_target:
                tg.append(t)
            else:
                q = qmap[t.value]
                if t.is_x_target:
                    tg.append(stim.target_x(q, invert=t.is_inverted_result_target))
                elif t.is_y_target:
                    tg.append(stim.target_y(q, invert=t.is_inverted_result_target))
                elif t.is_z_target:
                    tg.append(stim.target_z(q, invert=t.is_inverted_result_target))
                elif t.is_inverted_result_target:
                    tg.append(stim.target_inv(q))
                else:
                    tg.append(q)
        out.append(inst.name, tg, inst.gate_args_copy())
    return out


def remap_flow(f: tuple, qmap: dict[int, int], rec_off: int) -> tuple:
    def m(v):
        o = 0
        for i in range(v.bit_length()):
            if (v >> i) & 1:
                o |= 1 << qmap[i]
        return o
    return (m(f[0]), m(f[1]), m(f[2]), m(f[3]), f[4] << rec_off, f[5])


def stitch(parts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Parts {'name', 'circuit', 'keys': [key of local qubit i]} appended in order on the union of their keys;
    records renumbered by the offsets in that order.  Returns the stitched circuit, the key map and per part its
    qubit map and record offset."""
    k2i: dict[Any, int] = {}
    for p in parts:
        for k in p['keys']:
            k2i.setdefault(k, len(k2i))
    out = stim.Circuit()
    info = []
    for p in parts:
        qmap = {i: k2i[k] for i, k in enumerate(p['keys'])}
        off = out.num_measurements
        out += remap_circuit(p['circuit'], qmap)
        out.append('TICK')
        info.append({'name': p['name'], 'qmap': qmap, 'rec_offset': off, 'n_records': p['circuit'].num_measurements})
    return {'circuit': out, 'k2i': k2i, 'parts': info}


def stitch_alpha(parts: Sequence[dict[str, Any]], st: dict[str, Any] | None = None) -> dict[str, Any]:
    """(alpha) a stitch without a joint operation: the stitched flow space equals the product of the parts' own flow
    spaces (Pauli and record-only relations), both paths on the stitched circuit agreeing."""
    st = st or stitch(parts)
    n = st['circuit'].num_qubits
    fs = flow_space(st['circuit'])
    if fs['status'] != 'complete':
        return {'ok': False, 'status': 'blocked', 'reason': fs['reason']}
    prod = []
    for p, inf in zip(parts, st['parts']):
        fp = flow_space(p['circuit'])
        if fp['status'] != 'complete':
            return {'ok': False, 'status': 'blocked', 'reason': f'part {p["name"]}: {fp["reason"]}'}
        prod += [remap_flow(f, inf['qmap'], inf['rec_offset']) for f in fp['flows']]
    # qubits of the stitch outside every part keep identity flows (none: the key union is exact)
    cmp_ = compare_flow_spaces({'available': True, 'flows': prod}, {'available': True, 'flows': fs['flows']}, n)
    return {'ok': cmp_['equal'], 'status': 'agree' if cmp_['equal'] else 'disagree', 'comparison': cmp_}


# ── toy oracles of the adapter (implementation validation only) ─────────────

def _toy_patch(rounds: int, *, reset: bool = True, basis: str = 'M') -> stim.Circuit:
    """Qubits 0, 1 data, 2 ancilla: Z0 Z1 measured ``rounds`` times."""
    c = stim.Circuit()
    for _ in range(rounds):
        if reset:
            c.append('R', [2])
        c.append('TICK')
        c.append('CX', [0, 2])
        c.append('TICK')
        c.append('CX', [1, 2])
        c.append('TICK')
        c.append(basis, [2])
        c.append('TICK')
    return c


def adapter_controls() -> dict[str, Any]:
    """§B4 (vi): two positives and ten negatives on toy circuits (each negative must be detected); the actual-input
    comparison is separate and never replaced by these."""
    pos, neg, rep = {}, {}, {}
    keys = lambda tag: [(tag, 'd0'), (tag, 'd1'), (tag, 'a')]
    full = _toy_patch(3)
    owner = {0: 'P', 1: 'P', 2: 'P'}
    # positive (b): a stitch without a merge equals the product of the parts (P, N, S)
    parts = [{'name': t, 'circuit': _toy_patch(2), 'keys': keys(t)} for t in ('P', 'N', 'S')]
    al = stitch_alpha(parts)
    pos['stitch_without_merge_equals_product'] = al['ok']
    # positive (a): toy ZZ merge of Z_P = Z(P,d0) and Z_N = Z(N,d0) with the spectator S recombined
    merge = stim.Circuit('R 0\nTICK\nCX 1 0\nTICK\nCX 2 0\nTICK\nM 0\nTICK')
    mparts = [parts[0], parts[1], parts[2],
              {'name': 'merge', 'circuit': merge, 'keys': [('m', 'a'), ('P', 'd0'), ('N', 'd0')]}]
    for t in ('P', 'N', 'S'):
        mparts.append({'name': t + '_suffix', 'circuit': _toy_patch(1), 'keys': keys(t)})
    st = stitch(mparts)
    k2i, n = st['k2i'], st['circuit'].num_qubits
    fs = flow_space(st['circuit'])
    rm = st['parts'][3]['rec_offset']

    def zz(*ks):
        z = 0
        for k in ks:
            z |= 1 << k2i[k]
        return z
    t_meas = (0, zz(('P', 'd0'), ('N', 'd0')), 0, 0, 1 << rm, 0)            # T -> rec[m]
    keep_x = (zz(('P', 'd0'), ('P', 'd1'), ('N', 'd0'), ('N', 'd1')), 0, zz(('P', 'd0'), ('P', 'd1'), ('N', 'd0'), ('N', 'd1')), 0, 0, 0)
    keep_zp = (0, zz(('P', 'd0')), 0, zz(('P', 'd0')), 0, 0)
    sp = SpanBasis(fs['flows'], n) if fs['status'] == 'complete' else None
    pos['toy_merge_instrument'] = bool(sp and sp.member(t_meas) == 'signed' and sp.member(keep_x) == 'signed'
                                       and sp.member(keep_zp) == 'signed' and flow_holds(st['circuit'], t_meas))
    # spectator identity: S's own flows (prefix + suffix) are in the stitched span
    s_full = stitch([parts[2], mparts[6]])
    sf_ = flow_space(s_full['circuit'])
    s_ok = sp is not None and sf_['status'] == 'complete'
    if s_ok:
        qm = {s_full['k2i'][k]: k2i[k] for k in s_full['k2i']}
        roff = {0: st['parts'][2]['rec_offset'], 1: st['parts'][6]['rec_offset']}
        n_s0 = s_full['parts'][1]['rec_offset']
        for f in sf_['flows']:
            r = 0
            for i in range(f[4].bit_length()):
                if (f[4] >> i) & 1:
                    r |= 1 << (roff[0] + i if i < n_s0 else roff[1] + i - n_s0)
            g = remap_flow((f[0], f[1], f[2], f[3], 0, f[5]), qm, 0)
            s_ok &= sp.member((g[0], g[1], g[2], g[3], r, g[5])) == 'signed'
    pos['spectator_recombined_identity'] = s_ok
    rep['merge_flow_space'] = {k: fs[k] for k in ('status', 'completeness', 'deterministic_measurements', 'n_records')}

    # negatives
    cut = 7                                     # inside round 2: after both CX, before its M (pending record)
    a = boundary_snapshot(full, 0, cut, round_end=8, owner_of_qubit=owner)
    pos['snapshot_complete'] = a['flow_space']['status'] == 'complete' and snapshot_equal(a, boundary_snapshot(full, 0, cut, round_end=8,
                                                                                                                owner_of_qubit=owner))
    ls = layers(full)
    alt = list(ls)
    alt[3] = stim.Circuit('MX 2')                # same layer count / phase, one completed record of another basis
    neg['pending_record_differs'] = not snapshot_equal(a, boundary_snapshot(join(alt), 0, cut, round_end=8, owner_of_qubit=owner))
    alt = list(ls)
    alt[4] = stim.Circuit('I 2')                 # same layer count / phase, the in-progress round's ancilla reset missing
    neg['ancilla_reset_differs'] = not snapshot_equal(a, boundary_snapshot(join(alt), 0, cut, round_end=8, owner_of_qubit=owner))
    forged = dict(a, producers=['N'] + a['producers'][1:])
    neg['producer_forged'] = forged['producers'] != record_owners(a['prefix'], owner)
    # residual omitted: prefix + residual minus one gate + rest differs from the uncut circuit
    whole = flow_space(join(ls))
    cut_res = [l for i, l in enumerate(ls) if i != cut - 1]
    neg['residual_gate_omitted'] = not compare_flow_spaces({'available': True, 'flows': whole['flows']},
                                                           {'available': True, 'flows': flow_space(join(cut_res))['flows']},
                                                           full.num_qubits)['equal']
    # renumbering error: P's flows shifted by one record are not in the stitched span
    bad = 0
    pp = flow_space(parts[0]['circuit'])
    for f in pp['flows']:
        g = remap_flow(f, st['parts'][0]['qmap'], st['parts'][0]['rec_offset'] + 1)
        if f[4] and sp is not None and sp.member(g) != 'signed':
            bad += 1
    neg['record_renumbering_error'] = bad > 0
    no_input = (0, 0, keep_x[2], 0, 0, 0)
    neg['relation_without_input'] = not flow_holds(st['circuit'], no_input) and (sp is None or sp.member(no_input) != 'signed')
    neg['spectator_tampered'] = _spectator_differs(parts[2], mparts[6], dict(mparts[6], circuit=stim.Circuit('H 0\nTICK') + _toy_patch(1)))
    t_flip = t_meas[:5] + (1,)
    neg['t_sign_flipped'] = not flow_holds(st['circuit'], t_flip) and (sp is None or sp.member(t_flip) == 'opposite_sign')
    # record-only relation of a repeated measurement: deleting it fails completeness, its sign tamper fails validity
    rr = stim.Circuit('H 0\nM 0\nM 0')
    fsr = flow_space(rr)
    p2 = flows_symbolic(rr)
    ro = [f for f in p2['flows'] if not (f[0] | f[1] | f[2] | f[3])]
    rep['repeated_measurement'] = {'status': fsr['status'], 'record_only': [list(f) for f in ro]}
    dele = {'available': True, 'flows': [f for f in p2['flows'] if f not in ro]}
    c1 = compare_flow_spaces(flows_stim(rr), dele, rr.num_qubits)
    neg['record_only_relation_deleted'] = bool(ro) and not c1['equal'] and c1['pauli_rank_a'] == c1['pauli_rank_b']
    tam = {'available': True, 'flows': [f if f not in ro else f[:5] + (f[5] ^ 1,) for f in p2['flows']]}
    c2 = compare_flow_spaces(flows_stim(rr), tam, rr.num_qubits)
    neg['record_only_sign_tampered'] = bool(ro) and not flow_holds(rr, ro[0][:5] + (ro[0][5] ^ 1,)) and not c2['equal'] \
        and c2['pauli_rank_a'] == c2['pauli_rank_b']
    misses = [k for k, v in {**pos, **neg}.items() if not v]
    return {'positives': pos, 'negatives': neg, 'misses': misses, 'report': rep,
            'scope': 'toy oracles validate the implementation only; never a substitute for the full-instance comparison'}


def _spectator_differs(pre: dict, suf: dict, alt: dict) -> bool:
    a = stitch([pre, suf])
    b = stitch([pre, alt])
    fa, fb = flow_space(a['circuit']), flow_space(b['circuit'])
    return not compare_flow_spaces({'available': True, 'flows': fa['flows']}, {'available': True, 'flows': fb['flows']},
                                   a['circuit'].num_qubits)['equal']


# ══ Part 2: the L1 measurement-update algebra (work frame) ═══════════════════════════════════════════════════════

def _elim_combos(rows: Sequence[int]) -> tuple[dict[int, tuple[int, int]], list[int]]:
    """Echelon form of ``rows`` with combination masks; returns the pivots and a basis of the left null space."""
    piv: dict[int, tuple[int, int]] = {}
    null = []
    for i, r in enumerate(rows):
        v, c = r, 1 << i
        while v:
            b = v.bit_length() - 1
            if b not in piv:
                piv[b] = (v, c)
                break
            v ^= piv[b][0]
            c ^= piv[b][1]
        if not v:
            null.append(c)
    return piv, null


def _reduce(piv: dict[int, tuple[int, int]], v: int) -> tuple[int, int]:
    c = 0
    while v:
        b = v.bit_length() - 1
        if b not in piv:
            return v, c
        v ^= piv[b][0]
        c ^= piv[b][1]
    return 0, c


def solve_gf2(rows: Sequence[int], rhs: int, ncols: int) -> int | None:
    """x (bit mask over ncols) with parity(rows[i] & x) = bit i of rhs for every i, or None."""
    aug = [(r, (rhs >> i) & 1) for i, r in enumerate(rows)]
    piv: list[tuple[int, int, int]] = []          # (column, row, value)
    for r, b in aug:
        for col, pr, pb in piv:
            if (r >> col) & 1:
                r ^= pr
                b ^= pb
        if not r:
            if b:
                return None
            continue
        col = r.bit_length() - 1
        piv = [(c2, pr ^ r if (pr >> col) & 1 else pr, pb ^ b if (pr >> col) & 1 else pb) for c2, pr, pb in piv]
        piv.append((col, r, b))
    x = 0
    for col, r, b in piv:
        if b:
            x |= 1 << col
    return x


def _low_weight(x: int, kernel: Sequence[int]) -> int:
    improved = True
    while improved:
        improved = False
        for k in kernel:
            if _pc(x ^ k) < _pc(x):
                x ^= k
                improved = True
    return x


LOGICAL_LABELS = [(a, b) for a in 'IXYZ' for b in 'IXYZ' if (a, b) != ('I', 'I')]


def _logical_vec(sp: ci.Space, code: ci.Code, letter: str) -> int:
    if letter == 'I':
        return 0
    if letter == 'X':
        return sp.vec(code.logical_x)
    if letter == 'Z':
        return sp.vec(code.logical_z)
    return sp.vec(code.logical_x) ^ sp.vec(code.logical_z)


def tcms_algebra(p: ci.Code, n: ci.Code, strip: Sequence, z_new: Sequence[ci.Tile], *, strip_prep: str = 'X',
                 flux_candidates: Sequence[ci.Tile] = (), name: str = 'M_tcms') -> dict[str, Any]:
    """L1 algebra of one seam design in the work frame (T = Z_L(P) Z_L(N)).  Returns R-a / R-b, the deformation of
    every X stabiliser of P / N (A x = b_g), the flux kernel, the merged code M (kept tiles, Z_new, deformed X tiles,
    flux tiles) and the independent decision (``ci.code_check`` k, commuting, the 15-element logical span: exactly
    T must be in it) with the L1 agreement.  Assumption violations (non-RX strip, non-CSS input, strip on data) are
    'construction_invalid' (A1-A3 of the lemma)."""
    strip = sorted(set(strip))
    out: dict[str, Any] = {'n_strip': len(strip), 'n_z_new': len(z_new)}
    pn = sorted(set(p.data) | set(n.data))
    if strip_prep != 'X':
        return dict(out, status='construction_invalid', reason='strip not prepared by RX (lemma assumption A1)')
    if set(strip) & set(pn):
        return dict(out, status='construction_invalid', reason='strip site on P / N data')
    if any(t.basis != 'Z' for t in z_new):
        return dict(out, status='construction_invalid', reason='Z_new not pure Z (CSS)')
    for c_ in (p, n):
        if any(t.basis not in ('X', 'Z') for t in c_.tiles) or c_.logical_z is None or any(b != 'Z' for _, b in c_.logical_z):
            return dict(out, status='construction_invalid', reason=f'{c_.name}: not CSS with a pure Z logical')
    data = sorted(set(pn) | set(strip))
    sidx = {q: i for i, q in enumerate(strip)}
    pidx = {q: i for i, q in enumerate(pn)}
    for t in z_new:
        if any(q not in sidx and q not in pidx for q, _ in t.pauli):
            return dict(out, status='construction_invalid', reason='Z_new outside strip / P / N')

    def strip_mask(t):
        return sum(1 << sidx[q] for q, _ in t.pauli if q in sidx)

    def pn_mask(pl):
        return sum(1 << pidx[q] for q, _ in pl if q in pidx)
    a_rows = [strip_mask(t) for t in z_new]
    pn_rows = [pn_mask(t.pauli) for t in z_new]
    _, null = _elim_combos(a_rows)
    pi = []
    for y in null:
        v = 0
        for i in range(len(z_new)):
            if (y >> i) & 1:
                v ^= pn_rows[i]
        pi.append(v)
    u = [pn_mask(t.pauli) for c_ in (p, n) for t in c_.tiles if t.basis == 'Z']
    tvec = pn_mask(p.logical_z) ^ pn_mask(n.logical_z)
    piv_u, _ = _elim_combos(u)
    piv_ut, _ = _elim_combos(u + [tvec])
    piv_piu, _ = _elim_combos(pi + u)
    r_a = _reduce(piv_piu, tvec)[0] == 0
    bad_pi = [i for i, v in enumerate(pi) if _reduce(piv_ut, v)[0] != 0]
    r_b = not bad_pi
    # X side: deformations g X(x_g) with A x = b_g, and the flux kernel ker A
    kernel = ci.gf2_nullspace(a_rows, len(strip))
    xg = []
    lost = []
    for c_ in (p, n):
        for t in c_.tiles:
            if t.basis != 'X':
                continue
            gm = pn_mask(t.pauli)
            b = sum(1 << i for i, r in enumerate(pn_rows) if _pc(r & gm) & 1)
            if not b:
                xg.append((t, t))
                continue
            x = solve_gf2(a_rows, b, len(strip))
            if x is None:
                lost.append(t)
                continue
            x = _low_weight(x, kernel)
            new = ci.Tile(ci.pauli(list(t.pauli) + [(strip[i], 'X') for i in range(len(strip)) if (x >> i) & 1]), t.measure)
            xg.append((t, new))
    # flux: candidate X tiles on the strip (A x = 0) chosen to span ker A; the remainder by the reduced kernel basis
    flux, fpiv = [], {}
    for t in flux_candidates:
        if t.basis != 'X' or any(q not in sidx for q, _ in t.pauli):
            continue
        x = strip_mask(t)
        if any(_pc(r & x) & 1 for r in a_rows):
            continue
        v, _ = _reduce(fpiv, x)
        if v:
            fpiv[v.bit_length() - 1] = (v, 0)
            flux.append(t)
    uncovered_kernel = []
    for k in kernel:
        v, _ = _reduce(fpiv, k)
        if v:
            fpiv[v.bit_length() - 1] = (v, 0)
            uncovered_kernel.append(_low_weight(v, kernel))
    flux_tiles = flux + [ci.Tile(ci.pauli((strip[i], 'X') for i in range(len(strip)) if (x >> i) & 1), None) for x in uncovered_kernel]
    tiles = [t for c_ in (p, n) for t in c_.tiles if t.basis == 'Z'] + list(z_new) + [nw for _, nw in xg] + flux_tiles
    lx, lz = ci.auto_css_logicals(tuple(data), tiles)
    m = ci.Code(name, tuple(data), tuple(sorted(tiles, key=lambda t: (t.measure is None, () if t.measure is None else tuple(t.measure), t.pauli))),
                lx, lz, None)
    chk = ci.code_check(m)
    sp = ci.Space(data)
    basis = ci.GF2Basis()
    for t in m.tiles:
        basis.add(sp.vec(t.pauli), 0)
    in_span = [f'{a}_P{b}_N' for a, b in LOGICAL_LABELS
               if basis.reduce(_logical_vec(sp, p, a) ^ _logical_vec(sp, n, b))[0] == 0]
    # (e) X_P X_N deformable and a logical of M; Z_P a logical of M
    bxx = sum(1 << i for i, r in enumerate(pn_rows) if _pc(r & (pn_mask(p.logical_x) ^ pn_mask(n.logical_x))) & 1)
    xxx = solve_gf2(a_rows, bxx, len(strip)) if bxx else 0
    e_ok = xxx is not None and chk['k'] == 1
    direct = bool(chk['noncommuting_pairs'] == 0 and chk['k'] == 1 and in_span == ['Z_PZ_N'] and not lost)
    pred = bool(r_a and r_b)
    out.update(status='evaluated', r_a=r_a, r_b=r_b, pi_dim=len(pi), bad_pi=len(bad_pi), kernel_dim=len(kernel), lost_x_stabilisers=len(lost),
               deformed=sum(1 for o, nw in xg if o != nw), flux_local=len(flux), flux_nonlocal=len(uncovered_kernel),
               k=chk['k'], noncommuting_pairs=chk['noncommuting_pairs'], in_span=in_span, e_complement_pair=e_ok,
               l1_prediction=pred, direct_decision=direct, l1_agrees=pred == direct, code=m,
               deformations=[(o, nw) for o, nw in xg if o != nw], flux_tiles=flux_tiles,
               flux_weights=sorted(len(t.pauli) for t in flux_tiles))
    return out


def algebra_controls() -> dict[str, Any]:
    """L1 on the matched-input regular seam (standard rect P, N above, work frame X facing slots): the native seam's
    Z band tiles as Z_new must give R-a, R-b, the same group as the native merged code, and agree with the direct
    decision; negatives: (1) a band Z tile deleted (R-a or k fails), (2) an extra Z_new measuring Z_P alone (R-b
    fails, the direct decision rejects), (3) a non-RX strip (|0>) is refused, (4) a Y-type Z_new is refused."""
    from cultiv._outer import _four_interface as fi
    from cultiv._construction import _surface_finish_interface as sfi
    pos, neg, rep = {}, {}, {}
    p, n = fi.placed(5, 1, 'N')
    band = ('A',) * len(sfi.seam_region(p, n)['band_cell_rows'])
    m0 = fi.merged_code_oriented(p, n, band, 'N')
    strip = sorted(set(m0.data) - set(p.data) - set(n.data))
    znew = [t for t in m0.tiles if t.basis == 'Z' and t not in set(p.tiles) and t not in set(n.tiles)]
    flux_c = [t for t in m0.tiles if t.basis == 'X' and all(q in set(strip) for q, _ in t.pauli)]
    r = tcms_algebra(p, n, strip, znew, flux_candidates=flux_c)
    rep['regular'] = {k: r.get(k) for k in ('r_a', 'r_b', 'k', 'in_span', 'l1_agrees', 'flux_nonlocal', 'deformed', 'noncommuting_pairs')}
    pos['regular_seam_r_a_r_b'] = bool(r.get('r_a') and r.get('r_b') and r.get('direct_decision') and r.get('l1_agrees'))
    pos['regular_seam_same_group_as_native'] = r.get('status') == 'evaluated' and fi.same_group(r['code'], ci.Code('M', m0.data, m0.tiles, None, None))
    r1 = tcms_algebra(p, n, strip, znew[1:], flux_candidates=flux_c)
    neg['band_tile_deleted'] = not r1.get('direct_decision') and r1.get('l1_agrees')
    zp = ci.Tile(ci.pauli((q, 'Z') for q, _ in p.logical_z), None)
    r2 = tcms_algebra(p, n, strip, list(znew) + [zp], flux_candidates=flux_c)
    neg['z_p_alone_measured'] = (not r2.get('r_b')) and not r2.get('direct_decision') and r2.get('l1_agrees')
    neg['non_rx_strip_refused'] = tcms_algebra(p, n, strip, znew, strip_prep='Z')['status'] == 'construction_invalid'
    yt = ci.Tile(ci.pauli([(strip[0], 'Y')]), None)
    neg['non_css_refused'] = tcms_algebra(p, n, strip, list(znew) + [yt])['status'] == 'construction_invalid'
    rep['negatives'] = {'band_tile_deleted': {k: r1.get(k) for k in ('r_a', 'r_b', 'k', 'in_span')},
                        'z_p_alone': {k: r2.get(k) for k in ('r_a', 'r_b', 'k', 'in_span', 'bad_pi')}}
    return {'positives': pos, 'negatives': neg, 'misses': [k for k, v in {**pos, **neg}.items() if not v], 'report': rep}


# ══ Part 5: common coordinates, reservation, common layout L_d (§A1b) and the store contract (§C) ═══════════════
#
# kinds: (1) four_reservation {d} <- four_patch common + corners; (2) four_layout_candidate {d, side, cand} <- (1);
# (3) four_interface_eval {d, c, side, cand} <- (2), four_patch {d, c} (terminal states only, immutable);
# (4) four_layout {d} <- (1) + the (3) consumed by the deterministic selection (made once; blocked while a needed (3)
# is missing); (5) four_interface {d, c, side} <- (4) + its (3), chain_ref 'evaluation' (the existing readers see it).

STORE_KINDS = ('four_reservation', 'four_layout_candidate', 'four_interface_eval', 'four_layout', 'four_interface')
TERMINAL_EVAL = ('evaluated', 'domain_infeasible', 'no_seam', 'layout_invalid', 'construction_invalid', 'finite_family_failure')


def common_frame(d: int) -> dict[str, Any]:
    """§A1b (1): the four corners' padded patches in one IC frame: the regular edge rows of the four sides (``D1``
    edges of ``boundary_classification``; a graft beyond its edge row -- integer at d5 -- is not part of the frame)
    must coincide (then E_c = identity); otherwise a translation-only E_c is recorded and the layout is blocked
    (reflections / rotations are never physical)."""
    from cultiv._outer import CELLS
    from cultiv._outer import _four_geometry as fg
    rects = {}
    for dd, c in CELLS:
        if dd != d:
            continue
        bc = fg.boundary_classification(fg.candidate_patch(d, c, 0, 0)['code'])
        rects[c] = (bc['W']['edge'], bc['E']['edge'], bc['S']['edge'], bc['N']['edge'])
    r0 = rects[min(rects)]
    emb = {c: (r0[0] - r[0], r0[2] - r[2]) for c, r in rects.items()}
    same = all(v == (0, 0) for v in emb.values())
    return {'rects': {str(c): list(r) for c, r in rects.items()}, 'embedding': {str(c): list(v) for c, v in emb.items()}, 'same_frame': same}


def reservation(d: int) -> dict[str, Any]:
    """§A1b (2): R_d = bounding box of the four corners' realisation support (data, tile centres, production
    ancillas); Res_s = the half-plane beyond R_d's side s clipped to R_d's lateral range (pairwise disjoint)."""
    from cultiv import _packed_contract as pc
    from cultiv._outer import CELLS
    from cultiv._outer import _four_geometry as fg
    fr = common_frame(d)
    if not fr['same_frame']:
        return {'status': 'embedding_required', 'frame': fr, 'reason': 'corners in different frames (translation recorded; layout blocked)'}
    pts = []
    for dd, c in CELLS:
        if dd != d:
            continue
        p = fg.candidate_patch(d, c, 0, 0)['code']
        pts += [_k(q) for q in p.data] + [_k(t.measure) for t in p.tiles if t.measure is not None] + [_k(a) for a in pc.winner_ancillas(d, c)]
    r = [min(q[0] for q in pts), max(q[0] for q in pts), min(q[1] for q in pts), max(q[1] for q in pts)]
    return {'status': 'ok', 'frame': fr, 'R_d': r,
            'res': {'N': f'y > {r[3]}, {r[0]} <= x <= {r[1]}', 'S': f'y < {r[2]}, {r[0]} <= x <= {r[1]}',
                    'E': f'x > {r[1]}, {r[2]} <= y <= {r[3]}', 'W': f'x < {r[0]}, {r[2]} <= y <= {r[3]}'}}


def in_r(q, r) -> bool:
    return r[0] <= q[0] <= r[1] and r[2] <= q[1] <= r[3]


def in_res(q, side: str, r) -> bool:
    if side == 'N':
        return q[1] > r[3] and r[0] <= q[0] <= r[1]
    if side == 'S':
        return q[1] < r[2] and r[0] <= q[0] <= r[1]
    if side == 'E':
        return q[0] > r[1] and r[2] <= q[1] <= r[3]
    return q[0] < r[0] and r[2] <= q[1] <= r[3]


def res_lemma(r) -> dict[str, Any]:
    """The Res lemma checked on a grid: the four slabs are pairwise disjoint and disjoint from R_d."""
    import math
    lo_x, hi_x, lo_y, hi_y = math.floor(r[0]) - 4, math.ceil(r[1]) + 4, math.floor(r[2]) - 4, math.ceil(r[3]) + 4
    bad = 0
    for i in range(2 * lo_x, 2 * hi_x + 1):
        for j in range(2 * lo_y, 2 * hi_y + 1):
            q = (i / 2, j / 2)
            hit = [s for s in 'NSEW' if in_res(q, s, r)] + (['R'] if in_r(q, r) else [])
            bad += len(hit) > 1
    return {'ok': bad == 0, 'overlaps': bad}


def layout_neighbour(d: int, side: str, cand: str, res: dict[str, Any] | None = None) -> dict[str, Any]:
    """§A1b (3): the d15 neighbour of candidate ``cand`` placed beyond R_d (facing row at ceil(a_R) + gap on the
    outward axis, lateral range [off, 14 + off]), its facing type beta_s^N fixed before the winner is known; valid
    only when every data qubit and tile centre lies in Res_s."""
    import math
    from cultiv._outer import _four_geometry as fg
    from cultiv._outer import _four_interface as fi
    res = res or reservation(d)
    if res['status'] != 'ok':
        return {'status': 'blocked', 'reason': res['status']}
    r = res['R_d']
    gap, off, kappa = parse_cand(cand)
    ax, sg = fg._OUT[side]
    a_r = {'N': r[3], 'S': -r[2], 'E': r[1], 'W': -r[0]}[side]
    facing = sg * (math.ceil(a_r) + gap)
    bn = fi.neighbour_bases(d)['beta_N'][side]
    n = fi.neighbour_at(side, bn, facing, (0 + off, 14 + off), kappa)
    if n is None:
        return {'status': 'invalid', 'reason': 'no neighbour of this colouring with the facing type', 'beta_N': bn, 'facing': facing}
    out_ = [q for q in n.data if not in_res(q, side, r)] + [t.measure for t in n.tiles if t.measure is not None and not in_res(t.measure, side, r)]
    st = 'valid' if not out_ else 'invalid'
    return {'status': st, 'n': n, 'beta_N': bn, 'facing': facing, 'lateral': [off, 14 + off], 'n_digest': ci._sha(str((n.data, n.tiles))),
            'outside_res': len(out_), 'reason': None if st == 'valid' else f'{len(out_)} neighbour sites outside Res_{side}'}


def seam_support_ok(sites: Iterable, side: str, r) -> bool:
    return all(in_res(q, side, r) or in_r(q, r) for q in sites)


def context_digest(ctx: dict[str, Any]) -> str:
    return ci._sha(json.dumps(ctx, sort_keys=True, default=str))


def tentative_context(d: int, side: str, cand: str, *, res: dict[str, Any] | None = None, get_candidate=None) -> dict[str, Any]:
    """P21: the explicit four-neighbour tuple a (3) evaluation runs against (the final L_d does not exist yet):
    ctx[side] = cand; every other side takes the first candidate in declared order whose (2) record is valid and
    that is jointly disjoint (the ``_joint_check`` rule: pairwise disjoint, outside R_d) with the sides chosen so far
    (order N, S, E, W).  ``get_candidate(side, cand)`` returns the stored (2) payload (None: computed here, used by
    the controls); the used (2) digests are returned for binding."""
    res = res or reservation(d)
    r = res['R_d']
    chosen: dict[str, str] = {side: cand}
    occ: dict[str, set] = {}

    def occupied(s, cd):
        v = layout_neighbour(d, s, cd, res)
        if v['status'] != 'valid':
            return None
        return {_k(q) for q in v['n'].data} | {_k(t.measure) for t in v['n'].tiles if t.measure is not None}
    occ[side] = occupied(side, cand) or set()
    for s in ('N', 'S', 'E', 'W'):
        if s == side:
            continue
        for cd in CANDIDATES:
            if get_candidate is not None:
                rec = get_candidate(s, cd)
                if rec is None or rec.get('status') != 'valid':
                    continue
            o = occupied(s, cd)
            if o is None or any(in_r(q, r) for q in o) or any(o & x for x in occ.values()):
                continue
            chosen[s], occ[s] = cd, o
            break
    status = 'ok' if len(chosen) == 4 else 'incomplete'
    return {'status': status, 'layout': {s: chosen.get(s) for s in ('N', 'S', 'E', 'W')},
            'rule': 'ctx[s] = cand; other sides: first valid (2) candidate in declared order, jointly disjoint and outside R_d'}


def eval_payload(d: int, c: int, side: str, cand: str, *, window: bool = True, ctx: dict[str, Any] | None = None,
                 input_digests: dict[str, str] | None = None, checkpoint_dir=None, heavy: bool = True, unit: int | None = None,
                 levels=None) -> dict[str, Any]:
    """(3): the (d, c, s) seam on candidate ``cand`` with the neighbour of the layout candidate: the regular side by
    ``seam_case`` with that neighbour fixed (only span / band chosen), the grafted side by TCMS (``tcms_case``); the
    seam workspace must lie in Res_s u R_d.  ``ctx`` (P21): the tentative four-neighbour tuple of this evaluation
    (default: ``tentative_context``), recorded with its digest and bound into the actual-instance certificates."""
    from cultiv._outer import _four_geometry as fg
    from cultiv._outer import _four_interface as fi
    res = reservation(d)
    lc = layout_neighbour(d, side, cand, res)
    ctx = ctx if ctx is not None else tentative_context(d, side, cand, res=res)
    base = {'d': d, 'c': c, 'side': side, 'cand': cand, 'grafted': fi.construction_kind(d, c, side) == 'grafted', 'theta': {s: 0 for s in fi.SIDES},
            'theta_g': 0, 'layout': {'cand': cand, 'n_digest': lc.get('n_digest'), 'R_d': res.get('R_d')},
            'ctx': ctx, 'ctx_digest': context_digest(ctx), 'ctx_inputs': dict(input_digests or {})}
    if lc['status'] != 'valid':
        return dict(base, status='layout_invalid', reason=lc.get('reason'))
    gp = fg.candidate_patch(d, c, 0, 0)
    if base['grafted']:
        row = tcms_case(d, c, side, cand, n_code=lc['n'], window=window, ctx=ctx, input_digests=input_digests, checkpoint_dir=checkpoint_dir,
                        heavy=heavy, unit=CEGAR_UNIT if unit is None else unit, **({'levels': levels} if levels is not None else {}))
        sites = [tuple(q) for q in row.get('strip') or []] + [tuple(q) for q in (row.get('design_tuple') or {}).get('z_new') or []]
    else:
        row = fi.seam_case(gp['code'], d, c, side, lc['beta_N'], instrument=True, window=window, prior=gp['extension'], n_fixed=lc['n'])
        row.pop('tried', None)
        row.pop('best_attempt', None)
        sites = [tuple(q) for q in row.get('strip_sites') or []]
    row = _public(json.loads(json.dumps(row, default=str)))
    ok_ws = seam_support_ok(sites, side, res['R_d'])
    out = dict(row, **base, seam_workspace_in_reservation=ok_ws)
    if row.get('status') == 'evaluated' and not ok_ws:
        out['status'] = 'layout_invalid'
        out['reason'] = 'seam workspace outside Res_s u R_d'
    return out


def eval_accepts(payload: dict[str, Any]) -> bool:
    from cultiv._outer import _four_interface as fi
    return payload.get('status') == 'evaluated' and fi.case_ok(payload) and bool(payload.get('seam_workspace_in_reservation'))


def select_layout(d: int, get_eval, *, res: dict[str, Any] | None = None) -> dict[str, Any]:
    """(4) the deterministic joint selection: candidates of each side in declared order (gap, offset 0 / -1 / +1,
    kappa A / B); C_s = candidates whose four corner evaluations all pass; combinations (c_N, c_S, c_E, c_W) in
    lexicographic order, each jointly re-verified (the four neighbours pairwise disjoint and outside R_d, every seam
    workspace disjoint from the other neighbours), the first passing one adopted.  ``get_eval(c, side, cand)`` returns
    the stored (3) payload or None.  A needed (3) missing or non-terminal -> 'blocked' (no (4)); every combination
    tried -> 'exhausted' (a failure of this finite layout family only)."""
    from cultiv._outer import CELLS
    corners = [c for dd, c in CELLS if dd == d]
    order = ('N', 'S', 'E', 'W')
    consumed: list = []
    cs: dict[str, list[str]] = {s: [] for s in order}
    pos = {s: 0 for s in order}

    class _Blocked(Exception):
        pass

    def nth_pass(s, i):
        """The i-th passing candidate of side s in declared order, consuming (3) records only as far as needed."""
        while len(cs[s]) <= i and pos[s] < len(CANDIDATES):
            cand = CANDIDATES[pos[s]]
            rows = []
            for c in corners:
                p = get_eval(c, s, cand)
                if p is None or p.get('status') not in TERMINAL_EVAL:
                    raise _Blocked([c, s, cand])
                consumed.append([c, s, cand])
                rows.append(p)
            pos[s] += 1
            if all(eval_accepts(p) for p in rows):
                cs[s].append(cand)
        return cs[s][i] if i < len(cs[s]) else None
    res = res or reservation(d)
    tried = []
    idx = [0, 0, 0, 0]
    try:
        for s in order:
            if nth_pass(s, 0) is None:
                return {'status': 'exhausted', 'consumed': consumed, 'candidates_per_side': cs, 'empty_side': s,
                        'scope': 'the declared finite layout family only (never an impossibility)'}
        while True:
            combo, carry = [], None
            for k, s in enumerate(order):
                cd = nth_pass(s, idx[k])
                if cd is None:
                    carry = k
                    break
                combo.append(cd)
            if carry is not None:
                if carry == 0:
                    break
                idx[carry] = 0
                idx[carry - 1] += 1
                for k2 in range(carry + 1, 4):
                    idx[k2] = 0
                continue
            lay = dict(zip(order, combo))
            idx[3] += 1
            ok_ = _joint_check(d, lay, res, tried)
            if ok_ is not None:
                return dict(ok_, consumed=consumed, candidates_per_side=cs)
    except _Blocked as ex:
        return {'status': 'blocked', 'missing': [ex.args[0]], 'consumed': consumed, 'candidates_per_side': cs}
    return {'status': 'exhausted', 'consumed': consumed, 'candidates_per_side': cs, 'tried': tried,
            'scope': 'the declared finite layout family only (never an impossibility)'}


def _joint_check(d: int, lay: dict[str, str], res: dict[str, Any], tried: list) -> dict[str, Any] | None:
    """The joint re-verification of one layout: four valid neighbours, pairwise disjoint and outside R_d."""
    ns = {s: layout_neighbour(d, s, cd, res) for s, cd in lay.items()}
    if any(v['status'] != 'valid' for v in ns.values()):
        tried.append({'layout': lay, 'invalid': [s for s, v in ns.items() if v['status'] != 'valid']})
        return None
    occ = {s: {_k(q) for q in v['n'].data} | {_k(t.measure) for t in v['n'].tiles if t.measure is not None} for s, v in ns.items()}
    clash = sum(len(occ[a] & occ[b]) for a, b in itertools.combinations(occ, 2)) + sum(1 for s in occ for q in occ[s] if in_r(q, res['R_d']))
    tried.append({'layout': lay, 'clashes': clash})
    if clash:
        return None
    return {'status': 'selected', 'layout': lay, 'tried': list(tried), 'neighbours': {s: ns[s]['n_digest'] for s in ns},
            'res_lemma': res_lemma(res['R_d'])}


# ── generator nodes (snapshot processes only) ──

def reservation_entry(d: int) -> dict[str, Any]:
    from cultiv._outer import CELLS
    from cultiv._outer import _store
    st = _store.current(writes={'four_reservation'})
    if st.get('four_reservation', {'d': d}) is not None:
        return {'resumed': True}
    if st.get('four_patch', {'d': d, 'footprint': 'common'}) is None:
        raise RuntimeError(f'd{d}: common footprint record not current')
    for dd, c in CELLS:
        if dd == d and st.get('four_patch', {'d': d, 'c': c}) is None:
            raise RuntimeError(f'd{d} c{c}: corner record not current')
    fpp = _store.footprint_parent_problems(st, d)          # plan-33 A4: footprint bound to its four current corners
    if fpp:
        raise RuntimeError(f'd{d}: {fpp[0]}')
    res = reservation(d)
    st.put('four_reservation', {'d': d}, dict(res, res_lemma=res_lemma(res['R_d']) if res['status'] == 'ok' else None))
    return {'status': res['status']}


def layout_candidate_entry(d: int, side: str, cand: str) -> dict[str, Any]:
    from cultiv._outer import _store
    st = _store.current(writes={'four_layout_candidate'})
    key = {'d': d, 'side': side, 'cand': cand}
    if st.get('four_layout_candidate', key) is not None:
        return {'resumed': True}
    if st.get('four_reservation', {'d': d}) is None:
        raise RuntimeError(f'd{d}: reservation record not current')
    lc = layout_neighbour(d, side, cand)
    st.put('four_layout_candidate', key, {k: v for k, v in lc.items() if k != 'n'})
    return {'status': lc['status']}


def eval_entry(d: int, c: int, side: str, cand: str) -> dict[str, Any]:
    from cultiv._outer import _store
    st = _store.current(writes={'four_interface_eval'})
    key = {'d': d, 'c': c, 'side': side, 'cand': cand}
    if st.get('four_interface_eval', key) is not None:
        return {'resumed': True}
    if st.get('four_layout_candidate', {'d': d, 'side': side, 'cand': cand}) is None:
        raise RuntimeError(f'{key}: layout candidate record not current')
    if st.get('four_patch', {'d': d, 'c': c}) is None or st.get('four_patch', {'d': d, 'footprint': 'common'}) is None:
        raise RuntimeError(f'{key}: patch / footprint record not current')
    from cultiv._outer import _provenance as pv
    # P21: the tentative context from the stored (2) records; their digests, the reservation and the corner / footprint
    # parents are bound into the payload, the actual-instance certificates and the TCMS checkpoint key
    get_lc = lambda s, cd: st.get('four_layout_candidate', {'d': d, 'side': s, 'cand': cd})
    ctx = tentative_context(d, side, cand, get_candidate=get_lc)
    dig = {pv.input_name('four_layout_candidate', {'d': d, 'side': s, 'cand': cd}):
           st.digest_of('four_layout_candidate', {'d': d, 'side': s, 'cand': cd}) for s, cd in ctx['layout'].items() if cd is not None}
    for k_ in ({'d': d, 'c': c}, {'d': d, 'footprint': 'common'}):
        dig[pv.input_name('four_patch', k_)] = st.digest_of('four_patch', k_)
    dig[pv.input_name('four_reservation', {'d': d})] = st.digest_of('four_reservation', {'d': d})
    p = eval_payload(d, c, side, cand, ctx=ctx, input_digests=dig, checkpoint_dir=tcms_checkpoint_dir(), heavy=True, window=True, unit=CEGAR_UNIT)
    if p.get('status') not in TERMINAL_EVAL:
        return {'status': p.get('status'), 'stored': False, 'reason': 'non-terminal (unresolved) evaluations are not stored'}
    st.put('four_interface_eval', key, p)
    return {'status': p['status'], 'stored': True}


def tcms_checkpoint_dir():
    """The worktree's TCMS search-state directory (F47; next to the G_ext checkpoints)."""
    from cultiv._outer import REPO_ROOT
    return REPO_ROOT / 'code' / '.outer_locks' / 'tcms'


def spectator_schedule_problems(code: ci.Code) -> list[str]:
    """A spectator's memory schedule: one ``sfc.NeighbourMemory`` round of its code is six layers and completes once."""
    try:
        mem, _ = neighbour_memory(code, {}, 0, 0)
        for _ in range(PERIOD):
            mem.next_layer()
    except Exception as ex:                                     # a non-six-layer schedule fails closed
        return [f'memory schedule: {type(ex).__name__}: {str(ex)[:120]}']
    return [] if mem.completions == [PERIOD] else [f'memory completions {mem.completions} != [6]']


def final_context_reverification(row: dict[str, Any], layout: dict[str, str], *, d: int, res: dict[str, Any] | None = None) -> dict[str, Any]:
    """P21 (5): when the selected L_d differs from the evaluation's tentative ctx, the spectator part of the actual
    instance is re-verified on the final tuple (the P-N part is unchanged by the decomposition): every final
    spectator neighbour valid, pairwise disjoint, outside R_d, disjoint from the P-N part's qubit keys, with a
    six-layer memory schedule.  Rows without an actual-instance certificate (regular rows) record 'not_applicable'."""
    ctx = (row.get('ctx') or {}).get('layout')
    ai = row.get('actual_instance') or {}
    if not ai:
        return {'status': 'not_applicable', 'ok': True, 'same_as_ctx': ctx == layout,
                'reason': 'no actual-instance certificate on this row (spectators not part of its evidence)'}
    if ctx == layout:
        return {'status': 'same_as_ctx', 'ok': True, 'same_as_ctx': True}
    res = res or reservation(d)
    side = row['side']
    pn = {tuple(q) for q in ai.get('pn_keys') or []}
    probs, occ = [], {}
    for s, cd in layout.items():
        if s == side:
            continue
        v = layout_neighbour(d, s, cd, res)
        if v['status'] != 'valid':
            probs.append(f'final spectator {s} {cd} invalid')
            continue
        occ[s] = {_k(q) for q in v['n'].data} | {_k(t.measure) for t in v['n'].tiles if t.measure is not None}
        sch = spectator_schedule_problems(v['n'])
        probs += [f'spectator {s}: {x}' for x in sch]
    for a, b in itertools.combinations(sorted(occ), 2):
        if occ[a] & occ[b]:
            probs.append(f'final spectators {a} / {b} share qubits')
    for s, o in occ.items():
        if o & pn:
            probs.append(f'final spectator {s} shares qubits with the P-N part')
        if any(in_r(q, res['R_d']) for q in o):
            probs.append(f'final spectator {s} inside R_d')
    return {'status': 'reverified' if not probs else 'failed', 'ok': not probs, 'same_as_ctx': False, 'problems': probs,
            'final_layout': dict(layout), 'ctx_layout': ctx}


def layout_entry(d: int) -> dict[str, Any]:
    from cultiv._outer import _store
    st = _store.current(writes={'four_layout'})
    if st.get('four_layout', {'d': d}) is not None:
        return {'resumed': True}
    if st.get('four_reservation', {'d': d}) is None:
        raise RuntimeError(f'd{d}: reservation record not current')
    sel = select_layout(d, lambda c, s, cd: st.get('four_interface_eval', {'d': d, 'c': c, 'side': s, 'cand': cd}))
    if sel['status'] == 'blocked':
        return {'status': 'blocked', 'missing': sel['missing'][:8], 'stored': False}
    st.put('four_layout', {'d': d}, sel)
    return {'status': sel['status'], 'stored': True}


def final_entry(d: int, c: int, side: str) -> dict[str, Any]:
    """(5): the four_interface row of the selected candidate (chain_ref 'evaluation'; inputs: the (4) and the (3))."""
    from cultiv._outer import _provenance as pv
    from cultiv._outer import _store
    st = _store.current(writes={'four_interface'})
    key = {'d': d, 'c': c, 'side': side}
    if st.get('four_interface', key) is not None:
        return {'resumed': True}
    lay = st.get('four_layout', {'d': d})
    if lay is None:
        raise RuntimeError(f'd{d}: layout record not current')
    if lay.get('status') != 'selected':
        payload = dict(key, status='no_common_layout', grafted=None, reason=f'layout {lay.get("status")} (finite family)')
        dig = {pv.input_name('four_layout', {'d': d}): st.digest_of('four_layout', {'d': d})}
        st.put('four_interface', key, payload, input_digests=dig)
        return {'status': payload['status']}
    cand = lay['layout'][side]
    ekey = {'d': d, 'c': c, 'side': side, 'cand': cand}
    ev = st.get('four_interface_eval', ekey)
    dig = {pv.input_name('four_layout', {'d': d}): st.digest_of('four_layout', {'d': d}),
           pv.input_name('four_interface_eval', ekey): st.digest_of('four_interface_eval', ekey)}
    fcr = final_context_reverification(ev, lay['layout'], d=d)
    pc_ = final_production_correspondence(ev)
    st.put('four_interface', key, dict(ev, layout_digest=dig[pv.input_name('four_layout', {'d': d})], final_context_reverification=fcr,
                                       production_correspondence=pc_), input_digests=dig)
    return {'status': ev.get('status'), 'final_context_reverification': fcr['status'], 'production_correspondence': pc_.get('status')}


def final_production_correspondence(ev: dict[str, Any] | None) -> dict[str, Any]:
    """Rev 27: the (5) row carries the eval row's actual-instance correspondence as computed (never made certified
    here); a row without one (e.g. a regular eval row) is pending."""
    pc_ = (ev or {}).get('production_correspondence')
    return pc_ if isinstance(pc_, dict) and pc_.get('status') else {'status': 'pending', 'reason': 'not computed for this row'}


def verify_production_correspondence(pc_: dict[str, Any]) -> list[str]:
    """The production-window correspondence verifier (rev 27): NOT implemented -- always a problem, so a certified
    label alone can never be accepted."""
    return ['production-window correspondence verifier not implemented']


def production_correspondence_problems(row: dict[str, Any]) -> list[str]:
    """Rev 27 final acceptance gate of a (5) row (fail-closed): missing -> problem; any status other than certified
    -> its status / reason; certified -> the verifier's problems (always one until it is implemented)."""
    pc_ = row.get('production_correspondence')
    if not isinstance(pc_, dict):
        return ['production_correspondence missing']
    if pc_.get('status') != 'certified':
        return [f'production_correspondence {pc_.get("status")}: {pc_.get("reason")}']
    return [f'production_correspondence: {x}' for x in verify_production_correspondence(pc_)]


def layout_problems(payload: dict[str, Any], store=None) -> list[str]:
    """Judge of a (5) row with a layout: the (4) it names must be the CURRENT layout of its d (the requested
    identity, re-derived from the current (1) / (3) by the same deterministic selection) and select this candidate;
    an ambiguous or missing (4) fails closed."""
    from cultiv._outer import _store
    st = store if store is not None else _store.current()
    d, side = payload['d'], payload['side']
    lay_d = st.digest_of('four_layout', {'d': d})
    probs = list(_store.footprint_parent_problems(st, d)) if hasattr(st, 'env') else []
    if lay_d is None:
        return probs + ['no current four_layout for this d (missing or ambiguous: fail-closed)']
    if payload.get('layout_digest') != lay_d:
        probs.append('the row names another four_layout than the current one of its d')
    lay = st.get('four_layout', {'d': d})
    redo = select_layout(d, lambda c, s, cd: st.get('four_interface_eval', {'d': d, 'c': c, 'side': s, 'cand': cd}))
    if json.loads(json.dumps(redo, default=str)) != json.loads(json.dumps(lay, default=str)):
        probs.append('the stored layout differs from the deterministic selection re-derived from the current evaluations')
    if (lay or {}).get('status') == 'selected' and (lay or {}).get('layout', {}).get(side) != (payload.get('layout') or {}).get('cand'):
        probs.append('the row is not the selected candidate of its side')
    return probs


# ══ Part 1: M0 -- diagnosis of the historical G_ext family (never a certificate or an impossibility) ═══════════

M0_TARGET = {'d': 3, 'c': 0, 'side': 'W', 'mode_index': 894, 'class_index': 0,
             'e1_digest': '4e031c5684f650649854452cdc8c40593165043605efad9bf2d7a08f0e6c9a2e'}


def _stored_side(d: int, side_key: str) -> dict[str, Any] | None:
    from cultiv._outer import REPO_ROOT
    path = REPO_ROOT / 'code' / 'docs' / 'outer' / f'gext_review_d{d}.json'
    try:
        return json.loads(path.read_text())['sides'].get(side_key)
    except (OSError, ValueError, KeyError):
        return None


def _ccap(r: dict[str, Any], p1: ci.Code, n: ci.Code) -> dict[str, Any]:
    """C-cap of one G_ext mode: V_P = span{t|_P : t in p_keep u boundary u band} (symplectic); a product L_P x L_N
    can be in S_M for some member only if L_P in V_P and L_N in V_N.  A failing side carries a dual witness w
    (symplectically orthogonal to V_P, anticommuting with L_P), re-verified."""
    pdat, ndat = set(p1.data), set(n.data)
    out = {}
    for tag, dat, code in (('P', pdat, p1), ('N', ndat, n)):
        sp = ci.Space(sorted(dat))
        rows = []
        for t in r['fixed'] + r['boundary']:
            part = [(q, b) for q, b in t.pauli if q in dat]
            if part:
                rows.append(sp.vec(ci.pauli(part)))
        piv, _ = _elim_combos(rows)
        res = {}
        for lt in 'XZ':
            L = code.logical_x if lt == 'X' else code.logical_z
            v = sp.vec(L)
            inside = _reduce(piv, v)[0] == 0
            wit = None
            if not inside:
                n2 = sp.n
                swap = lambda x: ((x & ((1 << n2) - 1)) << n2) | (x >> n2)
                for w in ci.gf2_nullspace([swap(x) for x in rows], 2 * n2):
                    if not sp.commute(w, v):
                        wit = {'weight': _pc((w | (w >> n2)) & ((1 << n2) - 1)),
                               'verified': all(sp.commute(w, x) for x in rows) and not sp.commute(w, v)}
                        break
            res[lt] = {'in_span': inside, 'dual_witness': wit}
        out[tag] = res
    out['capturable_products'] = [f'{a}_P{b}_N' for a in 'XZ' for b in 'XZ' if out['P'][a]['in_span'] and out['N'][b]['in_span']]
    return out


def m0_witness(*, crosstab: bool = True) -> dict[str, Any]:
    """M0 (§A5): single-mode reconstruction of the recorded V4 witness of d3 c0 W (mode 894, class 0) from the lazy
    constructor, its validation without a stored code digest -- (i) the mode list hash against the side's G_ext
    checkpoint keys, (ii) the mode's E1 class manifest digest (and the stored manifest file, read-only), (iii) k by rank
    and by ``code_check``, (iv) a beta-consistent variant, (v) V4 recomputed equal to the stored block -- the joint
    k x beta table of every commuting class of the side (its marginals against the stored V3), the C-cap of the
    witness mode, the rank bound k >= n - r - b, and the H1 / H2 / H4 classification.  Diagnostic of the historical
    family only."""
    from cultiv._outer import _four_interface as fi
    from cultiv._outer import _store
    t = M0_TARGET
    d, c, side = t['d'], t['c'], t['side']
    probs: list[str] = []
    gp, bn, bc, p1 = fi._side_context(d, c, side)
    modes = fi.gext_modes(d, c, gp['code'], bn, side)
    out: dict[str, Any] = {'target': t, 'n_modes': len(modes), 'scope': 'historical G_ext family diagnosis only'}
    # (i) mode list hash vs the side's checkpoint keys
    mh = ci._sha(str(modes))
    p0d = ci._sha(str((gp['code'].data, gp['code'].tiles)))
    keys = []
    for pth in sorted(fi.gext_checkpoint_dir().glob('gext-*.json')):
        try:
            k_ = json.loads(pth.read_text()).get('key') or {}
        except (OSError, ValueError):
            continue
        if k_.get('d') == d and k_.get('c') == c and k_.get('side') == side and k_.get('p0') == p0d:
            keys.append(k_.get('modes'))
    out['i_mode_hash'] = {'modes_sha': mh, 'checkpoint_keys_same_patch': len(keys), 'equal': bool(keys) and all(x == mh for x in keys)}
    if not out['i_mode_hash']['equal']:
        probs.append('(i) mode list hash differs from the side checkpoint keys (or no key)')
    stored = _stored_side(d, f'c{c}/{side}') or {}
    v4s = (stored.get('review') or {}).get('V4') or {}
    mode = modes[t['mode_index']]
    n, r = fi._mode_build(d, c, side, bn, bc, p1, mode)
    st_ = r['class_stream'](budget=None)
    man = st_['manifest']
    fpath = fi.gext_checkpoint_dir() / 'e1' / f'{man["digest"]}.json'
    file_eq = None
    if fpath.exists():
        try:
            file_eq = json.loads(fpath.read_text())['digest'] == man['digest']
        except (OSError, ValueError, KeyError):
            file_eq = False
    out['ii_e1_manifest'] = {'digest': man['digest'], 'equal_recorded': man['digest'] == t['e1_digest'], 'total': man['total'],
                             'stored_file_present': fpath.exists(), 'stored_file_agrees': file_eq,
                             'verifier_problems': r['check_e1_manifest'](man)}
    if man['digest'] != t['e1_digest'] or out['ii_e1_manifest']['verifier_problems'] or file_eq is False:
        probs.append('(ii) E1 manifest differs from the recorded digest / stored file / verifier')
    cls = r['class_at'](t['class_index'])
    sol0 = r['class_solution'](cls)
    k_rank = r['class_k'](sol0)
    k_code = r['build_member'](sol0)['k']
    var = next(r['variants'](cls, {}), None)
    out['iii_k'] = {'rank': k_rank, 'code_check': k_code, 'commutes': r['class_commutes'](sol0)}
    out['iv_beta_variant'] = var is not None
    if not (k_rank == k_code == v4s.get('k')):
        probs.append(f'(iii) k rank {k_rank} / code_check {k_code} / stored {v4s.get("k")} differ')
    if var is None:
        probs.append('(iv) no beta-consistent variant')
    mem = r['build_member'](var if var is not None else sol0)
    lq = fi.logical_quotient(mem['code'], [p1.logical_x, p1.logical_z])
    regions: dict[str, int] = {}
    for rep_ in lq['representatives']:
        for k_, v_ in fi._regions(rep_['support'], r, bc, side).items():
            regions[k_] = regions.get(k_, 0) + v_
    sq = v4s.get('quotient') or {}
    same_v4 = (mem['k'] == v4s.get('k') and {k_: lq[k_] for k_ in ('k', 'dim_extra', 'expected', 'n_keep_independent_in_centraliser')}
               == {k_: sq.get(k_) for k_ in ('k', 'dim_extra', 'expected', 'n_keep_independent_in_centraliser')}
               and [x['weight'] for x in lq['representatives']] == [x['weight'] for x in sq.get('representatives') or []]
               and [x['support'] for x in json.loads(json.dumps(lq['representatives']))] == [x['support'] for x in sq.get('representatives') or []]
               and regions == v4s.get('regions'))
    out['v_v4'] = {'equal_stored': same_v4, 'k': mem['k'], 'dim_extra': lq['dim_extra'], 'weights': [x['weight'] for x in lq['representatives']],
                   'regions': regions}
    if not same_v4:
        probs.append('(v) recomputed V4 differs from the stored block')
    # C-cap and rank bound of the witness mode
    out['c_cap'] = _ccap(r, p1, n)
    nd = len(set(p1.data) | set(n.data) | set(map(tuple, r['strip'])))
    rfix = ci.gf2_rank(ci.Space(sorted(set(p1.data) | set(n.data) | set(map(tuple, r['strip'])))).vec(x.pauli) for x in r['fixed'])
    out['rank_bound'] = {'n': nd, 'rank_fixed': rfix, 'b': len(r['boundary']), 'k_lower_bound': nd - rfix - len(r['boundary']),
                         'k_observed': k_rank, 'sound': nd - rfix - len(r['boundary']) <= k_rank,
                         'decides_d1': nd - rfix - len(r['boundary']) > 1}
    if not out['rank_bound']['sound']:
        probs.append('rank bound exceeds the observed k (tool defect)')
    # joint k x beta table over every commuting class of the side's evaluated modes (stored mode reasons)
    if crosstab:
        reasons = list(((stored.get('row') or {}).get('mode_reason')) or [])
        tab: dict[str, int] = {}
        first_k3 = None
        n_modes_cls = 0
        for mi, why in enumerate(reasons):
            if why not in ('classes_a_fail', 'beta_zero_variants', 'members_evaluated', 'classes_all_noncommuting'):
                continue
            n_modes_cls += 1
            _, rr = fi._mode_build(d, c, side, bn, bc, p1, modes[mi])
            res = rr['class_stream'](budget=None)
            for cidx, k_ in res['leaves']:
                cl = rr['class_at'](cidx)
                beta = next(rr['variants'](cl, {}), None) is not None
                key = f'k{k_}_{"beta_ok" if beta else "beta_zero"}'
                tab[key] = tab.get(key, 0) + 1
                if first_k3 is None and k_ == 3 and beta:
                    m3 = rr['build_member'](next(rr['variants'](cl, {})))
                    lq3 = fi.logical_quotient(m3['code'], [p1.logical_x, p1.logical_z])
                    reg3: dict[str, int] = {}
                    for rep_ in lq3['representatives']:
                        for k2, v2 in fi._regions(rep_['support'], rr, bc, side).items():
                            reg3[k2] = reg3.get(k2, 0) + v2
                    first_k3 = {'mode_index': mi, 'class_index': cidx, 'dim_extra': lq3['dim_extra'], 'regions': reg3,
                                'weights': [x['weight'] for x in lq3['representatives']]}
        v3 = (stored.get('review') or {}).get('V3') or {}
        khist = {str(k_): sum(v for kk, v in tab.items() if kk.startswith(f'k{k_}_')) for k_ in sorted({int(x[1:].split('_')[0]) for x in tab})}
        marg = {'classes_commuting': sum(tab.values()),
                'k_gt1_beta_ok': sum(v for kk, v in tab.items() if not kk.startswith('k1_') and kk.endswith('beta_ok')),
                'k_gt1_beta_zero': sum(v for kk, v in tab.items() if not kk.startswith('k1_') and kk.endswith('beta_zero')),
                'k1_beta_zero': tab.get('k1_beta_zero', 0)}
        stored_m = {k_: v3.get(k_) for k_ in marg}
        out['crosstab'] = {'joint': tab, 'marginals': marg, 'stored_V3': stored_m, 'k_hist': khist,
                           'stored_k_hist': v3.get('k_of_commuting_classes'), 'modes_with_classes': n_modes_cls,
                           'marginals_equal': marg == stored_m and khist == v3.get('k_of_commuting_classes'), 'first_beta_k3': first_k3}
        if not out['crosstab']['marginals_equal']:
            probs.append('joint table marginals differ from the stored V3')
        # H classification (diagnostic labels, never a proof)
        cap = out['c_cap']['capturable_products']
        out['hypotheses'] = {
            'H1_capture_obstruction': 'supported_for_witness_mode' if not cap else 'not_supported_for_witness_mode',
            'H2_band_colouring': 'see stored fixed_noncommuting.by_groups', 'H2_by_groups': ((stored.get('row') or {}).get('fixed_noncommuting') or {}).get('by_groups'),
            'H4_k3_extra': first_k3, 'scope': 'labels of the historical family only (no impossibility, no minimum-weight claim)'}
    out['problems'] = probs
    out['source'] = _store.source_fingerprint('four_interface')['combined'][:16]
    return out


M0_DOC = 'tcms_m0_d3c0W.json'


def m0_entry() -> dict[str, Any]:
    """Generator (S2, ``_four_run_test.py::test_seam_witness``): ``code/docs/outer/tcms_m0_d3c0W.json`` -- the M0
    witness evidence plus the class-capture certificates of the eight grafted sides and the six d3 regular negative
    controls (atomic replace; previous bytes archived).  Never asserts an outcome."""
    import os
    from cultiv._construction import _surface_finish as sf
    from cultiv._outer import CELLS, REPO_ROOT
    from cultiv._outer import _four_geometry as fg
    from cultiv._outer import _four_interface as fi
    out = m0_witness()
    certs = {}
    for d, c in CELLS:
        side = fg.grafted_side(sf.actual_input_code(d, c))
        certs[f'd{d}c{c}{side}'] = class_capture_certificate(d, c, side)
    for c in (0, 1):
        g = fg.grafted_side(sf.actual_input_code(3, c))
        for s in 'NSEW':
            if s != g:
                certs[f'd3c{c}{s}_regular_control'] = {k: v for k, v in class_capture_certificate(3, c, s).items() if k in ('status', 'map')}
    out['class_capture_certificates'] = certs
    path = REPO_ROOT / 'code' / 'docs' / 'outer' / M0_DOC
    if path.exists():
        fi.archive_review_outputs([path])
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(out, indent=1, default=str) + '\n')
    os.replace(tmp, path)
    return {'problems': out['problems'], 'capturable_products_witness_mode': out['c_cap']['capturable_products'],
            'certificates': {k: v.get('status') for k, v in certs.items()}}


# ══ geometry exploration (diagnostic report of the grafted sides; no decision) ═════════════════════════════════

def grafted_geometry(d: int, c: int, *, radius: float = 3.0) -> dict[str, Any]:
    from cultiv import _packed_contract as pc
    from cultiv._outer import _four_geometry as fg
    from cultiv._outer import _four_interface as fi
    gp = fg.candidate_patch(d, c, 0, 0)
    if gp['status'] != 'constructed':
        return {'status': gp['status']}
    p = gp['code']
    side = fg.grafted_side(p)
    prod = set(pc.winner_ancillas(d, c))
    bc = fg.boundary_classification(p, production_ancillas=prod)[side]
    ax, sg = fg._OUT[side]
    e = bc['edge']
    near = lambda q: (q[ax] - e) * sg > -radius
    js = lambda q: [float(q[0]), float(q[1])]
    out = {'d': d, 'c': c, 'side': side, 'rect': list(p.rect) if p.rect else None, 'n_data': len(p.data),
           'classification': {k: (v if not isinstance(v, list) else [js(x) if isinstance(x, tuple) else x for x in v])
                              for k, v in bc.items() if k != 'graft_tiles'},
           'beta_N': fi.neighbour_bases(d)['beta_N'][side],
           'near_data': [js(q) for q in sorted(p.data) if near(q)],
           'near_tiles': [{'m': None if t.measure is None else js(t.measure), 'b': t.basis, 's': [js(q) for q, _ in t.pauli]}
                          for t in p.tiles if any(near(q) for q, _ in t.pauli)],
           'near_production_ancillas': [js(a) for a in sorted(prod) if near(a)],
           'logical_x': [[*js(q), b] for q, b in p.logical_x], 'logical_z': [[*js(q), b] for q, b in p.logical_z],
           'all_data_extent': [min(q[0] for q in p.data), max(q[0] for q in p.data), min(q[1] for q in p.data), max(q[1] for q in p.data)]}
    return out


# ══ Part 4: TCMS synthesis (§B3) ════════════════════════════════════════════════════════════════════════════════
#
# Domain of one (d, c, s, candidate (gap g, offset o, neighbour colouring kappa), level):
#   region R_D = hardware sites strictly between P's outer data and N's facing row (both parities: integer sites and
#   half-integer sites), lateral range of N's facing row and P's edge / graft +- 1;
#   F_D = R_D minus data, minus tile centres of P and N, minus production ancillas (D1) -- D2 admits the production
#   ancillas as time-shared ancilla sites only (rho, approved E3 / F35);
#   roles: integer free sites are strip data (RX), half-integer free sites ancillas (pattern 'std'); the strip is
#   prepared by RX only (lemma A1);
#   Z_new candidates: Z on the unit-diagonal neighbourhood of an ancilla site restricted to strip / P / N data (at
#   least one strip qubit, weight >= 2); the X side is DERIVED (deformations A x = b_g, flux ker A) and then given a
#   local generating set (unchanged tiles, deformed tiles at their own centre when the coset has a solution inside
#   the centre's neighbourhood, full-neighbourhood X checks at the remaining free ancilla sites), required to
#   generate exactly the X part of S_f.
# Methods on the same domain and the same judge: M-A0 (checkerboard seed), M-C (gauging seed: candidates in order of
# distance from P's face), M-A (HiGHS MILP for R-a with lazy R-b superset cuts carrying their evidence, exact no-goods
# for every other failure).  Terminal states: found / domain_infeasible (R-a dual witness only) / unresolved.

LEVELS = ('D1', 'D2', 'D3')
METHODS = ('M-A0', 'M-C', 'M-A')
CEGAR_UNIT = 50
SEAM_GAPS = (1, 2, 3)
SITE_CAPACITY = {'D1': 1, 'D2': 1, 'D3': 2}          # operations per ancilla site and round (D3: two sub-rounds)
SEAM_OFFSETS = (0, -1, 1)
SEAM_KAPPAS = ('A', 'B')


_OFF_TAG = {0: '0', -1: 'm1', 1: 'p1'}


def cand_id(gap: int, off: int, kappa: str) -> str:
    return f'g{gap}o{_OFF_TAG[off]}k{kappa}'


def parse_cand(cid: str) -> tuple[int, int, str]:
    g = int(cid[1])
    o = {'0': 0, 'm1': -1, 'p1': 1}[cid[3:cid.index('k')]]
    return g, o, cid[-1]


CANDIDATES = [cand_id(g, o, k) for g in SEAM_GAPS for o in SEAM_OFFSETS for k in SEAM_KAPPAS]


def _k(q) -> tuple:
    return tuple(int(x) if float(x).is_integer() else float(x) for x in q)


def _is_int_site(q) -> bool:
    return float(q[0]).is_integer() and float(q[1]).is_integer()


def _diag(q) -> list[tuple]:
    return [_k((q[0] + dx, q[1] + dy)) for dx in (-.5, .5) for dy in (-.5, .5)]


def seam_domain(d: int, c: int, side: str, cand: str, level: str = 'D1', *, theta: int = 0, theta_g: int = 0,
                n_code: ci.Code | None = None, gp: dict[str, Any] | None = None) -> dict[str, Any]:
    """The finite domain of one (d, c, s, candidate, level) (see the section comment).  ``n_code`` overrides the
    neighbour (the common layout L_d supplies it; default: the candidate's own ``neighbour_at``); ``gp`` overrides the
    patch (default: the common-footprint candidate patch (theta, theta_g))."""
    from cultiv import _packed_contract as pc
    from cultiv._outer import _four_geometry as fg
    from cultiv._outer import _four_interface as fi
    gap, off, kappa = parse_cand(cand)
    gp = gp if gp is not None else _cached_patch(d, c, theta, theta_g)
    if 'status' not in gp:
        gp = dict(gp, status='constructed')
    base = {'d': d, 'c': c, 'side': side, 'cand': cand, 'level': level, 'theta': theta, 'theta_g': theta_g}
    if level not in LEVELS:
        raise ValueError(level)
    if gp['status'] != 'constructed':
        return dict(base, status='patch_not_constructed', reason=gp.get('status'))
    p0, prior = gp['code'], gp['extension']
    prod = {_k(a) for a in pc.winner_ancillas(d, c)}
    bc = fg.boundary_classification(p0, production_ancillas=prod)[side]
    if bc['beta'] not in ('X', 'Z'):
        return dict(base, status='construction_invalid', reason=f'D1 beta {bc["beta"]}')
    bn = _cached_bases(d)[side]
    ba = bc['beta'] != bn
    relabel = bn == 'Z'
    p1 = fi.hadamard(p0, 'P^H') if ba else p0
    res = _cached_reservation(d)
    if res['status'] != 'ok':
        return dict(base, status='reservation_blocked', reason=res['status'])
    r = res['R_d']
    if n_code is None:
        lc = layout_neighbour(d, side, cand, res)
        if lc['status'] != 'valid':
            return dict(base, status='layout_invalid', reason=lc.get('reason'))
        n_code = lc['n']
    n = n_code
    ax, sg = fg._OUT[side]
    lat = 1 - ax
    g = (lambda x: fi.hadamard(x, x.name)) if relabel else (lambda x: x)
    pw, nw = g(p1), g(n)
    pdata, ndata = {_k(q) for q in p0.data}, {_k(q) for q in n.data}
    data = pdata | ndata
    centres = {_k(t.measure) for c_ in (p0, n) for t in c_.tiles if t.measure is not None}
    # region (manifest D1): R_d (interior included) u Res_s up to (excluding) N's facing row
    a_n = min(sg * q[ax] for q in n.data)
    region = []
    xs = [r[0], r[1]]
    ys = [r[2], r[3]]
    if side in ('E', 'W'):
        xs = [min(r[0], sg * a_n), max(r[1], sg * a_n)]
    else:
        ys = [min(r[2], sg * a_n), max(r[3], sg * a_n)]
    for i in range(int(round(2 * xs[0])), int(round(2 * xs[1])) + 1):
        for j in range(int(round(2 * ys[0])), int(round(2 * ys[1])) + 1):
            if (i % 2) != (j % 2):
                continue
            q = _k((i / 2, j / 2))
            if in_r(q, r) or (in_res(q, side, r) and sg * q[ax] < a_n):
                region.append(q)
    forbid = data | centres | prod                      # a production ancilla is never strip / free (rho: ancilla only, D2+)
    free = sorted(q for q in region if q not in forbid)
    strip = list(free)                                   # role one-hot (manifest): every free site may be strip data,
    sset = set(strip)                                    # an ancilla or unused, at every level and in both classes
    anc = list(free)
    if level in ('D2', 'D3'):
        anc += sorted(q for q in region if q in prod and q not in data)     # rho: time-shared production ancillas
    # Z_new candidates S subset W(a) (plan §B3): every subset of weight >= 2 with at least one strip-capable site,
    # S never containing the ancilla site itself; the MILP / seeds enforce the role one-hot and the site capacity
    zc, xc = [], []
    for a in anc:
        nb = [q for q in _diag(a) if q in sset or q in data]
        for w in range(len(nb), 1, -1):
            for sub in itertools.combinations(nb, w):
                if not any(q in sset for q in sub):
                    continue
                zc.append(ci.Tile(ci.pauli((q, 'Z') for q in sub), a))
                xc.append(ci.Tile(ci.pauli((q, 'X') for q in sub), a))
    return dict(base, status='ok', p0=p0, prior=prior, p1=p1, pw=pw, nw=nw, n=n, ba=ba, relabel=relabel, h_eff=ba != relabel,
                beta_P=bc['beta'], beta_N=bn, graft_data=[_k(q) for q in bc['graft_data']], strip=strip, anc=anc, zc=zc, xc=xc,
                region=region, R_d=r, prod=sorted(prod & set(region)), gap=gap, offset=off, kappa=kappa, capacity=SITE_CAPACITY[level],
                pdata=sorted(pdata), ndata=sorted(ndata),
                d3_scope='D3 = D2 + lateral union (the whole R_d box is already in every level) + two sub-rounds per ancilla; '
                         'the r_P weight bound is not used by the MILP (a superset)')


_CACHE: dict[Any, Any] = {}


def _cached(key, fn):
    if key not in _CACHE:
        _CACHE[key] = fn()
    return _CACHE[key]


def _cached_patch(d: int, c: int, th: int = 0, tg: int = 0) -> dict[str, Any]:
    from cultiv._outer import _four_geometry as fg
    return _cached(('patch', d, c, th, tg), lambda: fg.candidate_patch(d, c, th, tg))


def _cached_bases(d: int) -> dict[str, str]:
    from cultiv._outer import _four_interface as fi
    return _cached(('bases', d), lambda: fi.neighbour_bases(d)['beta_N'])


def _cached_reservation(d: int) -> dict[str, Any]:
    return _cached(('reservation', d), lambda: reservation(d))


class _Alg:
    """Fast GF(2) structure of one domain for subset evaluation (Z_new rows = candidate indices)."""

    def __init__(self, dom: dict[str, Any]):
        self.dom = dom
        pw, nw = dom['pw'], dom['nw']
        self.strip = dom['strip']
        self.sidx = {q: i for i, q in enumerate(self.strip)}
        self.pn = sorted({_k(q) for q in pw.data} | {_k(q) for q in nw.data})
        self.pidx = {q: i for i, q in enumerate(self.pn)}
        self.a = [sum(1 << self.sidx[_k(q)] for q, _ in t.pauli if _k(q) in self.sidx) for t in dom['zc']]
        self.b = [sum(1 << self.pidx[_k(q)] for q, _ in t.pauli if _k(q) in self.pidx) for t in dom['zc']]
        pm = lambda pl: sum(1 << self.pidx[_k(q)] for q, _ in pl)
        self.u = [pm(t.pauli) for c_ in (pw, nw) for t in c_.tiles if t.basis == 'Z']
        self.t = pm(pw.logical_z) ^ pm(nw.logical_z)
        self.piv_ut, _ = _elim_combos(self.u + [self.t])
        self.piv_u, _ = _elim_combos(self.u)
        # roles (manifest): candidate j uses its ancilla site (role ancilla) and its strip-capable sites (role data)
        self.site_of = [_k(t.measure) for t in dom['zc']]
        self.strip_of = [tuple(_k(q) for q, _ in t.pauli if _k(q) in self.sidx) for t in dom['zc']]
        self.capacity = dom.get('capacity', 1)

    def roles_ok(self, sel: Sequence[int]) -> bool:
        """Role one-hot (no site both ancilla and strip data) and the site capacity."""
        anc: dict[tuple, int] = {}
        strip: set = set()
        for j in sel:
            anc[self.site_of[j]] = anc.get(self.site_of[j], 0) + 1
            strip |= set(self.strip_of[j])
        return all(v <= self.capacity for v in anc.values()) and not (set(anc) & strip)

    def role_violations(self, sel: Sequence[int]) -> list[list]:
        """The violated (site, role) pairs of a selection (P26 counterexample witness): sites over capacity and sites
        used both as ancilla and as strip data."""
        anc: dict[tuple, int] = {}
        strip: set = set()
        for j in sel:
            anc[self.site_of[j]] = anc.get(self.site_of[j], 0) + 1
            strip |= set(self.strip_of[j])
        out = [[list(q), 'capacity'] for q, v in anc.items() if v > self.capacity]
        out += [[list(q), 'ancilla_and_strip'] for q in set(anc) & strip]
        return sorted(out)

    def pi(self, sel: Sequence[int]) -> list[tuple[int, int]]:
        """(pi_y, y over sel positions) for a basis of leftnull(A_sel)."""
        _, null = _elim_combos([self.a[j] for j in sel])
        out = []
        for y in null:
            v = 0
            for i, j in enumerate(sel):
                if (y >> i) & 1:
                    v ^= self.b[j]
            out.append((v, y))
        return out

    def r_b_bad(self, sel: Sequence[int]) -> list[list[int]]:
        """Combinations (as candidate index lists) whose pi is not in U + <T> (the R-b violations)."""
        bad = []
        for v, y in self.pi(sel):
            if _reduce(self.piv_ut, v)[0]:
                bad.append([j for i, j in enumerate(sel) if (y >> i) & 1])
        return bad

    def r_a(self, sel: Sequence[int]) -> bool:
        piv, _ = _elim_combos([v for v, _ in self.pi(sel)] + self.u)
        return _reduce(piv, self.t)[0] == 0

    def r_a_dual_witness(self) -> dict[str, Any] | None:
        """R-a with every candidate (Pi only grows with more rows): when T is not in Pi_full + U, a vector w with
        w . v = 0 for every v in Pi_full u U and w . T = 1 certifies R-a impossible for EVERY subset of the domain."""
        full = list(range(len(self.a)))
        rows = [v for v, _ in self.pi(full)] + self.u
        if _reduce(_elim_combos(rows)[0], self.t)[0] == 0:
            return None
        for w in ci.gf2_nullspace(rows, len(self.pn)):
            if _pc(w & self.t) & 1:
                return {'w': [list(self.pn[i]) for i in range(len(self.pn)) if (w >> i) & 1],
                        'checks': {'orthogonal_to_pi_and_u': all(not (_pc(w & r) & 1) for r in rows), 'odd_on_T': True},
                        'n_pi_full': len(rows) - len(self.u)}
        return {'w': None, 'checks': {'error': 'no witness although T not in span'}}


def _greedy(alg: _Alg, order: Sequence[int]) -> list[int]:
    """Add candidates in ``order`` while R-b holds (R-b violation is monotone: a superset of a violating set
    violates), stopping as soon as R-a holds."""
    sel: list[int] = []
    for j in order:
        trial = sel + [j]
        if not alg.roles_ok(trial) or alg.r_b_bad(trial):
            continue
        sel = trial
        if alg.r_a(sel):
            break
    return sel


def _milp(alg: _Alg, cuts: list[list[int]], nogoods: list[list[int]], *, time_limit: float = 300.0) -> list[int] | None:
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix
    J, K = len(alg.a), len(alg.u)
    ns, npn = len(alg.strip), len(alg.pn)
    Q = ns + npn
    role_sites = sorted(set(alg.site_of) | set(alg.strip))
    ridx = {q: i for i, q in enumerate(role_sites)}
    NR = len(role_sites)
    nv = 2 * J + K + Q + 2 * NR                         # ... + strip role s_q, ancilla role a_q
    rows_eq = lil_matrix((Q, nv))
    rhs = np.zeros(Q)
    deg = np.zeros(Q)
    for j in range(J):
        for i in range(ns):
            if (alg.a[j] >> i) & 1:
                rows_eq[i, J + j] = 1
                deg[i] += 1
        for i in range(npn):
            if (alg.b[j] >> i) & 1:
                rows_eq[ns + i, J + j] = 1
                deg[ns + i] += 1
    for k_, uv in enumerate(alg.u):
        for i in range(npn):
            if (uv >> i) & 1:
                rows_eq[ns + i, 2 * J + k_] = 1
                deg[ns + i] += 1
    for i in range(Q):
        rows_eq[i, 2 * J + K + i] = -2
        if i >= ns and (alg.t >> (i - ns)) & 1:
            rhs[i] = 1
    cons = [LinearConstraint(rows_eq.tocsr(), rhs, rhs)]
    sites: dict[tuple, list[int]] = {}
    for j in range(J):
        sites.setdefault(alg.site_of[j], []).append(j)
    n_role = NR + J + sum(len(s) for s in alg.strip_of)
    ineq = lil_matrix((J + len(sites) + n_role + len(cuts) + len(nogoods), nv))
    lb_, ub_ = [], []
    s0, a0 = 2 * J + K + Q, 2 * J + K + Q + NR
    for j in range(J):
        ineq[j, J + j] = 1
        ineq[j, j] = -1
        lb_.append(-np.inf)
        ub_.append(0)
    r = J
    for js in sites.values():                    # site capacity (D3: two sub-rounds)
        for j in js:
            ineq[r, j] = 1
        lb_.append(-np.inf)
        ub_.append(alg.capacity)
        r += 1
    for i in range(NR):                          # role one-hot: strip data + ancilla <= 1
        ineq[r, s0 + i], ineq[r, a0 + i] = 1, 1
        lb_.append(-np.inf)
        ub_.append(1)
        r += 1
    for j in range(J):                           # z_j <= a(site), z_j <= s(q) for each strip site of j
        ineq[r, j], ineq[r, a0 + ridx[alg.site_of[j]]] = 1, -1
        lb_.append(-np.inf)
        ub_.append(0)
        r += 1
        for q in alg.strip_of[j]:
            ineq[r, j], ineq[r, s0 + ridx[q]] = 1, -1
            lb_.append(-np.inf)
            ub_.append(0)
            r += 1
    for cset in cuts:
        for j in cset:
            ineq[r, j] = 1
        lb_.append(-np.inf)
        ub_.append(len(cset) - 1)
        r += 1
    for sset in nogoods:
        ss = set(sset)
        for j in range(J):
            ineq[r, j] = -1 if j in ss else 1
        lb_.append(1 - len(ss))
        ub_.append(np.inf)
        r += 1
    cons.append(LinearConstraint(ineq.tocsr(), np.array(lb_), np.array(ub_)))
    ub = np.concatenate([np.ones(2 * J + K), np.maximum(deg // 2 + 1, 1), np.ones(2 * NR)])
    cost = np.concatenate([np.ones(J), np.zeros(J + K + Q + 2 * NR)])
    res = milp(cost, constraints=cons, integrality=np.ones(nv), bounds=Bounds(np.zeros(nv), ub),
               options={'time_limit': time_limit, 'disp': False})
    info = {'status': int(res.status), 'message': str(res.message)[:120], 'objective': None if res.fun is None else float(res.fun),
            'dual_bound': getattr(res, 'mip_dual_bound', None), 'gap': getattr(res, 'mip_gap', None), 'optimal': res.status == 0}
    if res.x is None:
        return None
    return MilpResult([j for j in range(J) if res.x[j] > 0.5], info)


class MilpResult(list):
    """A MILP assignment with its solver state (P36): status, objective, dual bound, gap; ``optimal`` only for a
    proven optimum (a time-limited incumbent is 'time_limited')."""

    def __init__(self, sel, info):
        super().__init__(sel)
        self.info = dict(info, bound_status='proven' if info.get('optimal') else 'time_limited')


def centre_load_problems(tiles: Iterable[ci.Tile], anc_sites: set, capacity: int) -> list[str]:
    """review F42: a domain ancilla site measures at most ``capacity`` distinct checks (D3: two sub-rounds, each its
    own measurement identity (centre, support)); any other centre (P / N tile centres) exactly one check."""
    load: dict[tuple, set] = {}
    for t in tiles:
        if t.measure is None:
            continue
        load.setdefault(_k(t.measure), set()).add(t.pauli)
    out = []
    for cen, ps in load.items():
        lim = capacity if cen in anc_sites else 1
        if len(ps) > lim:
            out.append(f'centre {cen}: {len(ps)} checks (limit {lim})')
    return out


def used_strip(dom: dict[str, Any], z_new: Sequence[ci.Tile]) -> list:
    """The strip data actually used by a design (role data): the strip-capable sites in its Z_new."""
    ss = set(dom['strip'])
    return sorted({_k(q) for t in z_new for q, _ in t.pauli if _k(q) in ss})


def localise(dom: dict[str, Any], z_new: list[ci.Tile], alg_row: dict[str, Any]) -> dict[str, Any]:
    """The local generating set of the X part of S_f (see the section comment) and the merged code M with local
    checks only; M must generate the same group as the algebraic M (``same_group``)."""
    from cultiv._outer import _four_interface as fi
    m_alg = alg_row['code']
    data = list(m_alg.data)
    idx = {q: i for i, q in enumerate(data)}
    xmask = lambda t: sum(1 << idx[q] for q, _ in t.pauli)
    xf_rows = [xmask(t) for t in m_alg.tiles if t.basis == 'X']
    piv_f, _ = _elim_combos(xf_rows)
    dim_f = len(piv_f)
    zcent = {_k(t.measure) for t in z_new}
    strip = set(dom['strip'])
    sidx = {q: i for i, q in enumerate(dom['strip'])}
    a_rows = [sum(1 << sidx[_k(q)] for q, _ in t.pauli if _k(q) in sidx) for t in z_new]
    pn_idx = {q: i for i, q in enumerate(sorted(set(data) - strip))}
    pn_rows = [sum(1 << pn_idx[_k(q)] for q, _ in t.pauli if _k(q) in pn_idx) for t in z_new]
    deformed = {o: nw_ for o, nw_ in alg_row['deformations']}
    chosen, why = [], []
    sel_piv: dict[int, tuple[int, int]] = {}

    def take(t, tag):
        v, _ = _reduce(sel_piv, xmask(t))
        if v:
            sel_piv[v.bit_length() - 1] = (v, 0)
        chosen.append(t)
        why.append(tag)
    # review F42: a domain ancilla site carries up to ``capacity`` operations (D3: two sub-rounds); P / N tile centres
    # (unchanged or deformed in place) carry exactly their own tile
    cap = dom.get('capacity', 1)
    load: dict[tuple, int] = {}
    for t in z_new:
        load[_k(t.measure)] = load.get(_k(t.measure), 0) + 1
    used = set()
    for c_ in (dom['pw'], dom['nw']):
        for t in c_.tiles:
            if t.basis == 'X' and t not in deformed:
                take(t, 'unchanged')
                if t.measure is not None:
                    used.add(_k(t.measure))
    local_def, nonlocal_def = 0, []
    for o, _ in alg_row['deformations']:
        cen = None if o.measure is None else _k(o.measure)
        cols = [sidx[q] for q in (_diag(cen) if cen is not None else []) if q in sidx]
        b = sum(1 << i for i, r in enumerate(pn_rows) if _pc(r & sum(1 << pn_idx[_k(q)] for q, _ in o.pauli)) & 1)
        x = None
        if cols and cen not in load:
            sub_rows = [sum(1 << k_ for k_, col in enumerate(cols) if (r >> col) & 1) for r in a_rows]
            xs = solve_gf2(sub_rows, b, len(cols))
            if xs is not None:
                x = sum(1 << cols[k_] for k_ in range(len(cols)) if (xs >> k_) & 1)
        if x is None:
            nonlocal_def.append(ci.pj(o.pauli))
            continue
        t = ci.Tile(ci.pauli(list(o.pauli) + [(dom['strip'][i], 'X') for i in range(len(dom['strip'])) if (x >> i) & 1]), o.measure)
        take(t, 'deformed_at_centre')
        used.add(cen)
        local_def += 1
    zvecs = [sum(1 << idx[_k(q)] for q, _ in t.pauli) for t in list(z_new) + [t for c_ in (dom['pw'], dom['nw']) for t in c_.tiles if t.basis == 'Z']]
    added = 0
    for t in dom['xc']:
        if len(sel_piv) >= dim_f:
            break
        cen = _k(t.measure)
        if cen in used or load.get(cen, 0) >= cap:
            continue
        v = xmask(t)
        if any(_pc(v & z) & 1 for z in zvecs) or _reduce(piv_f, v)[0]:
            continue
        r_, _ = _reduce(sel_piv, v)
        if not r_:
            continue
        take(t, 'free_site')
        load[cen] = load.get(cen, 0) + 1
        added += 1
    ok = len(sel_piv) == dim_f
    tiles = [t for c_ in (dom['pw'], dom['nw']) for t in c_.tiles if t.basis == 'Z'] + list(z_new) + chosen
    lx, lz = ci.auto_css_logicals(tuple(data), tiles)
    m = ci.Code('M_tcms', tuple(data), tuple(sorted(tiles, key=fi.tile_key)), lx, lz, None)
    same = ok and fi.same_group(m, ci.Code('M', m_alg.data, m_alg.tiles, None, None))
    return {'ok': bool(ok and same), 'dim_x': dim_f, 'rank_local': len(sel_piv), 'same_group': same, 'n_deformed_local': local_def,
            'n_deformed_nonlocal': len(nonlocal_def), 'n_free_site_x': added, 'code': m, 'x_tiles': chosen, 'x_roles': why,
            'nonlocal_supports': sorted(json.dumps(x, default=str) for x in nonlocal_def), 'missing_x_rank': dim_f - len(sel_piv)}


def split_check(m: ci.Code, pw: ci.Code, nw: ci.Code, strip: Sequence, deformations: Sequence[tuple]) -> dict[str, Any]:
    """Split: the strip measured out (MX), every tile touching it removed, the deformed originals re-measured; the
    rest must be exactly P and N (data, tiles incl. tracking-only)."""
    ss = set(strip)
    left = {t for t in m.tiles if not any(_k(q) in ss for q, _ in t.pauli)}
    restored = left | {o for o, _ in deformations}
    want = set(pw.tiles) | set(nw.tiles)
    data_ok = set(m.data) - ss == set(pw.data) | set(nw.data)
    return {'restored': restored == want and data_ok, 'missing': len(want - restored), 'extra': len(restored - want), 'data_ok': data_ok}


def evaluate_design(dom: dict[str, Any], sel: Sequence[int], *, heavy: bool = False, window: bool = True) -> dict[str, Any]:
    """The judge of one design (candidate indices of Z_new): L1 algebra with its independent decision, the local
    generating set, the structural certificate (K kept, split restored), then (``heavy``) the hardware realisation
    (``fg.realise``), the exact static distances and the signed instrument with the merge window."""
    from cultiv._outer import _four_geometry as fg
    from cultiv._outer import _four_interface as fi
    z_new = [dom['zc'][j] for j in sel]
    out: dict[str, Any] = {'sel': list(sel), 'z_new_centres': [list(_k(t.measure)) for t in z_new]}
    alg_z = _Alg(dict(dom, zc=z_new))
    if not alg_z.roles_ok(list(range(len(z_new)))):
        return dict(out, stage='roles', ok=False, reason='role one-hot / site capacity violated',
                    witness={'violations': alg_z.role_violations(list(range(len(z_new))))})
    # the design's own strip (role data) and the X candidates compatible with it (ancilla sites not strip / not Z_new)
    us = used_strip(dom, z_new)
    uset, zsites = set(us), {_k(z.measure) for z in z_new}
    ss = set(dom['strip'])
    xc = [t for t in dom['xc'] if _k(t.measure) not in uset and all(_k(q) in uset or _k(q) not in ss for q, _ in t.pauli)
          and any(_k(q) in uset for q, _ in t.pauli)]
    dom = dict(dom, strip=us, xc=xc)
    flux_c = [t for t in xc if all(_k(q) in uset for q, _ in t.pauli) and _k(t.measure) not in zsites]
    alg = tcms_algebra(dom['pw'], dom['nw'], dom['strip'], z_new, flux_candidates=flux_c)
    if alg['status'] != 'evaluated':
        return dict(out, stage='algebra', ok=False, reason=alg.get('reason'), witness={'status': alg['status'], 'reason': alg.get('reason')})
    out['algebra'] = {k: alg[k] for k in ('r_a', 'r_b', 'pi_dim', 'bad_pi', 'kernel_dim', 'lost_x_stabilisers', 'deformed', 'k',
                                          'noncommuting_pairs', 'in_span', 'e_complement_pair', 'l1_prediction', 'direct_decision', 'l1_agrees')}
    if not alg['l1_agrees']:
        return dict(out, stage='l1_disagreement', ok=False, reason='L1 prediction differs from the direct decision (tool / lemma defect)')
    if not alg['direct_decision']:
        failed = [nm for nm, good in (('k_equals_1', alg['k'] == 1), ('commuting', not alg['noncommuting_pairs']),
                                      ('span_exactly_T', alg['in_span'] == ['Z_PZ_N']), ('no_lost_x', not alg['lost_x_stabilisers'])) if not good]
        return dict(out, stage='algebra', ok=False, reason='A2 (b)/(c)/(d)/(f) not met',
                    witness={'failed': failed, 'in_span': alg['in_span'], 'k': alg['k'], 'bad_pi': alg['bad_pi'],
                             'noncommuting_pairs': alg['noncommuting_pairs'], 'lost_x': alg['lost_x_stabilisers']})
    loc = localise(dom, z_new, alg)
    out['local'] = {k: loc[k] for k in ('ok', 'dim_x', 'rank_local', 'same_group', 'n_deformed_local', 'n_deformed_nonlocal', 'n_free_site_x')}
    if not loc['ok']:
        return dict(out, stage='locality', ok=False, reason='no local generating set of the X part in the domain',
                    witness={'nonlocal_supports': loc['nonlocal_supports'], 'missing_x_rank': loc['missing_x_rank'],
                             'same_group': loc['same_group']})
    m = loc['code']
    chk = ci.code_check(m)
    sp = ci.Space(m.data)
    basis = ci.GF2Basis()
    for t in m.tiles:
        basis.add(sp.vec(t.pauli), 0)
    in_span = [f'{a}_P{b}_N' for a, b in LOGICAL_LABELS
               if basis.reduce(_logical_vec(sp, dom['pw'], a) ^ _logical_vec(sp, dom['nw'], b))[0] == 0]
    spl = split_check(m, dom['pw'], dom['nw'], dom['strip'], alg['deformations'])
    kept = {t for c_ in (dom['pw'], dom['nw']) for t in c_.tiles} - {o for o, _ in alg['deformations']}
    out['structure'] = {'k': chk['k'], 'noncommuting_pairs': chk['noncommuting_pairs'], 'in_span': in_span,
                        'k_kept': kept <= set(m.tiles), 'split_restored': spl['restored'], 'split': spl,
                        'centres_ok': not centre_load_problems(m.tiles, set(dom['anc']), dom.get('capacity', 1))}
    st = out['structure']
    if not (chk['k'] == 1 and not chk['noncommuting_pairs'] and in_span == ['Z_PZ_N'] and st['k_kept'] and st['split_restored'] and st['centres_ok']):
        sub = [nm for nm, good in (('k_equals_1', chk['k'] == 1), ('commuting', not chk['noncommuting_pairs']), ('span_exactly_T', in_span == ['Z_PZ_N']),
                                   ('k_kept', st['k_kept']), ('split_restored', st['split_restored']), ('centres_ok', st['centres_ok'])) if not good]
        tiles = sorted(json.dumps(ci.pj(t.pauli), default=str) for t in kept - set(m.tiles))
        return dict(out, stage='structure', ok=False, reason='structural certificate fails',
                    witness={'failed': sub, 'missing_kept_tiles': tiles, 'split': {k: spl[k] for k in ('missing', 'extra', 'data_ok')},
                             'centre_problems': sorted(centre_load_problems(m.tiles, set(dom['anc']), dom.get('capacity', 1)))})
    a_, b_ = 'Z', 'Z'
    if dom['relabel']:
        a_, b_ = 'X', 'X'
    if dom['ba']:
        a_ = {'X': 'Z', 'Z': 'X'}[a_]
    out['pi'] = [f'{a_}_P {b_}_N']
    out['pi_mixed'] = a_ != b_
    out['_code'] = m
    out['_deformations'] = alg['deformations']
    if not heavy:
        return dict(out, stage='algebra_local_structure', ok=True)
    rows_m = fi.frame_rows(dom['prior'], dom['p0'], dom['h_eff'], m)
    gpm = {'code': m, 'extension': rows_m, 'h_frame': dom['h_eff']}
    # P35 / F42: rows sharing an ancilla site (D3) get op_id sub-rounds; with a sub-1 row the round is the composite
    # (frozen realisation of M_0 + same-ancilla blocks), otherwise the frozen realisation itself
    ops = assign_op_ids(z_new, list(sel))
    out['op_ids'] = [[list(_k(t.measure)), ci.pj(t.pauli), o] for t, o in zip(z_new, ops)]
    sub1 = [t for t, o in zip(z_new, ops) if o == 1]
    if sub1:
        comp = d3_composite_round(dom['d'], dom['c'], gpm, sub1)
        if comp['status'] == 'blocked_adapter':
            return dict(out, stage='blocked_adapter', ok=False, reason=comp.get('reason'))
        rz = {'ok': comp['ok'], 'problems': comp['problems'], 'digest': comp['digest'], 'path': 'd3_composite', 'adoption': comp['adoption'],
              **{k: comp['check'].get(k) for k in ('n_primitives', 'n_kept_production_flows', 'n_bad_edges', 'layer_conflicts', 'bad_edge_examples',
                                                   'unrealised_examples', 'extension_failures')}}
    else:
        rz = fg.realise(dom['d'], dom['c'], gpm)
    out['realisation'] = {k: rz.get(k) for k in ('ok', 'problems', 'n_primitives', 'n_kept_production_flows', 'n_bad_edges', 'layer_conflicts',
                                                  'digest', 'path', 'search_status', 'adoption')}
    if not rz.get('ok'):
        return dict(out, stage='hardware', ok=False, reason='hardware realisation fails',
                    witness={k: rz.get(k) for k in ('problems', 'bad_edge_examples', 'unrealised_examples', 'extension_failures', 'layer_conflicts')})
    sd = fg.static_distance(m)
    out['p1'] = sd
    out['p1_ok'] = all(sd[b]['status'] == 'exact' and (sd[b]['value'] or 0) >= fi.REQUIRED for b in 'XZ')
    if not out['p1_ok']:
        return dict(out, stage='distance', ok=False, reason='static distance below 15 or not exact',
                    witness={b: {k: sd[b].get(k) for k in ('status', 'value', 'method')} for b in 'XZ'
                             if not (sd[b]['status'] == 'exact' and (sd[b]['value'] or 0) >= fi.REQUIRED)})
    ins = fi.instrument_case(dom['pw'], dom['nw'], m, dom['side'], window=window, ba=dom['ba'], relabel=dom['relabel'], strip_keys=dom['strip'])
    out['instrument'] = ins
    # §A3 gate path: the adopted round rebuilt and digest-checked, then the actual instance (plan-33 rev 15 §R3A) --
    # the physical-frame program on the production prefix with the four neighbour memories, its flow certificate
    # and the work-frame window correspondence; nothing is a constant pending any more
    rc = tcms_round_circuit(dom['d'], dom['c'], gpm, rz)
    if not rc['ok']:
        # P35: a round that cannot be rebuilt is a tool state (never an instrument no-good)
        st_ = 'blocked_adapter' if rz.get('path') == 'd3_composite' else 'blocked_round_rebuild'
        return dict(out, stage=st_, ok=False, reason=f'adopted round not rebuilt: {rc.get("reason")}')
    if not bool(ins.get('ok') and (ins.get('window_all_pass') or not window)):
        return dict(out, stage='instrument', ok=False, reason='instrument / merge window fails',
                    witness={'instrument_failed': sorted(k for k, v in ins.items() if v is False)})
    gc = design_gate_certificates(dom, m, rc, ins)
    out['gate_certificates'] = gc
    out['actual_instance'] = gc.get('_summary')
    out['production_correspondence'] = gc.get('production_correspondence')      # rev 27: carried, never judged here
    stage, wit = gate_stage(gc)
    if stage is None:
        return dict(out, stage='instrument', ok=True, reason=None)
    return dict(out, stage=stage, ok=False, reason=f'actual-instance gate path: {stage}', witness=wit)


def _order_checkerboard(dom: dict[str, Any], colouring: str) -> list[int]:
    return sorted(range(len(dom['zc'])), key=lambda j: (ci.colour_basis(dom['zc'][j].measure[0], dom['zc'][j].measure[1], colouring) != 'Z',
                                                        -len(dom['zc'][j].pauli), j))


def _order_distance(dom: dict[str, Any]) -> list[int]:
    from cultiv._outer import _four_geometry as fg
    ax, sg = fg._OUT[dom['side']]
    return sorted(range(len(dom['zc'])), key=lambda j: (sg * dom['zc'][j].measure[ax], -len(dom['zc'][j].pauli), j))


def domain_digest(dom: dict[str, Any]) -> str:
    """Identity of a domain for the search state: placement, level and the exact candidate rows."""
    return ci._sha(json.dumps([dom.get('d'), dom.get('c'), dom.get('side'), dom.get('cand'), dom.get('level'), dom.get('capacity'),
                               [[list(_k(t.measure)), ci.pj(t.pauli)] for t in dom['zc']]], default=str))


def search_state_key(dom: dict[str, Any], method: str, time_limit: float, *, heavy: bool = False, window: bool = True,
                     unit: int = CEGAR_UNIT, fingerprint: str | None = None) -> dict[str, Any]:
    """P26 / F47 / P36 / P37: the exact identity of a resumable search -- domain, method, time limit, heavy, window,
    unit, the snapshot closure fingerprint of four_interface (``V2Store().kind_fp``; 'no_snapshot' outside a snapshot
    process), the tentative neighbour context (ctx digest), the pinned domain manifest and the parent input digests;
    a state saved under any other key is never reused."""
    if fingerprint is None:
        fingerprint = window_fingerprint()['fingerprint'] or 'no_snapshot'
    return {'domain': domain_digest(dom), 'method': method, 'time_limit': time_limit, 'heavy': bool(heavy), 'window': bool(window),
            'unit': int(unit), 'source': fingerprint, 'ctx': dom.get('ctx_digest'),
            'manifest': manifest_sha256(), 'inputs': ci._sha(json.dumps(dom.get('input_digests') or {}, sort_keys=True))}


# P26: no-goods are recorded only for these judge stages (each carries a verifiable counterexample witness); a
# blocked tool path, a pending / missing artifact or an L1 disagreement never excludes an assignment
NOGOOD_STAGES = ('roles', 'algebra', 'locality', 'structure', 'hardware', 'distance', 'instrument', 'program_flow')
STAGE_DEPTH = {s: i for i, s in enumerate(NOGOOD_STAGES)}
REPLAN_UNITS = 3
REPLAN_EXACT_RATIO = 0.9


def counterexample_identity(ev: dict[str, Any]) -> str | None:
    """The normalised counterexample of a rejected design: (stage, verifiable witness); None when the stage has no
    witness (then it is not an exact no-good).  The stage name alone is a diagnostic class, never an identity."""
    if ev.get('stage') not in NOGOOD_STAGES or ev.get('witness') is None:
        return None
    return json.dumps([ev['stage'], ev['witness']], sort_keys=True, default=str)


def replan_decision(units: Sequence[dict[str, Any]], *, n: int = REPLAN_UNITS, ratio: float = REPLAN_EXACT_RATIO) -> dict[str, Any]:
    """plan-35 B3 / P26: replan after ``n`` consecutive units when (a) no new R-b cut, the MILP bound unchanged and the
    exact no-good ratio >= ``ratio`` over those units, or (b) the counterexample identity sets of the units are equal
    and nonempty.  Otherwise the search continues (different counterexamples with progress, or equal stage names
    only)."""
    last = list(units[-n:])
    if len(last) < n:
        return {'replan': False, 'rule': None, 'units': len(units)}
    n_ng = sum(u['n_nogoods'] for u in last)
    n_ex = sum(u['n_exact'] for u in last)
    # P36: 'bound unchanged' compares proven optima only; a time-limited unit never satisfies (a)
    proven = all(u.get('bound_status') == 'proven' for u in last)
    a = (all(u['new_cuts'] == 0 for u in last) and proven and len({u['bound'] for u in last}) == 1 and n_ng > 0 and n_ex / n_ng >= ratio)
    ids = [frozenset(u['identities']) for u in last]
    b = bool(ids[0]) and all(x == ids[0] for x in ids)
    return {'replan': bool(a or b), 'rule': '(a)' if a else ('(b)' if b else None), 'units': len(units),
            'a': {'no_new_cut': all(u['new_cuts'] == 0 for u in last), 'bound_unchanged': len({u['bound'] for u in last}) == 1,
                  'exact_ratio': (n_ex / n_ng) if n_ng else None},
            'b': {'identity_sets_equal_nonempty': b}}


def _state_path(directory, key: dict[str, Any]):
    from pathlib import Path
    return Path(directory) / f'tcms-{ci._sha(json.dumps(key, sort_keys=True))[:24]}.json'


def load_search_state(directory, key: dict[str, Any]) -> dict[str, Any] | None:
    """The stored search state with exactly this key (domain, method, time limit, source fingerprint); a corrupt or
    foreign state is ignored."""
    try:
        obj = json.loads(_state_path(directory, key).read_text())
    except (OSError, ValueError):
        return None
    if obj.get('key') != json.loads(json.dumps(key)) or ci._sha(json.dumps(obj.get('state'), sort_keys=True)) != obj.get('state_sha256'):
        return None
    return obj['state']


def save_search_state(directory, key: dict[str, Any], state: dict[str, Any]) -> None:
    """Atomic replace (temporary file, fsync, rename)."""
    import os
    p = _state_path(directory, key)
    p.parent.mkdir(parents=True, exist_ok=True)
    st = json.loads(json.dumps(state, default=str))
    tmp = p.with_name(f'.{p.name}.{os.getpid()}.tmp')
    with open(tmp, 'w') as f:
        f.write(json.dumps({'key': key, 'state': st, 'state_sha256': ci._sha(json.dumps(st, sort_keys=True))}) + '\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def tcms_search(dom: dict[str, Any], method: str, *, unit: int = CEGAR_UNIT, heavy: bool = False, window: bool = True,
                time_limit: float = 300.0, checkpoint_dir=None) -> dict[str, Any]:
    """One method on one domain.  Returns status found / candidate_pending_gate_certificates (every scientific check
    passed, actual-instance gate certificates not produced) / domain_infeasible (dual witness) / unresolved with the
    progress diagnostics (cuts by kind with their evidence, no-goods with their failing stage, conflict signatures,
    stagnation).  review F47: with ``checkpoint_dir`` the M-A state (cuts, no-goods, signatures, iterations) is
    restored from and saved atomically after every iteration under its exact key, so a later unit continues the
    same search without repeating an excluded assignment."""
    alg = _Alg(dom)
    wit = alg.r_a_dual_witness()
    base = {'method': method, 'n_candidates': len(dom['zc']), 'n_strip': len(dom['strip'])}
    if wit is not None:
        return dict(base, status='domain_infeasible', certificate={'kind': 'R-a dual witness', **wit},
                    scope='this finite domain only (never an impossibility of the side)')
    tried = []
    if method in ('M-A0', 'M-C'):
        orders = [('A', _order_checkerboard(dom, 'A')), ('B', _order_checkerboard(dom, 'B'))] if method == 'M-A0' else [('dist', _order_distance(dom))]
        for tag, order in orders:
            sel = _greedy(alg, order)
            if not alg.r_a(sel):
                tried.append({'seed': tag, 'stage': 'r_a', 'n_sel': len(sel)})
                continue
            ev = evaluate_design(dom, sel, heavy=heavy, window=window)
            tried.append({'seed': tag, 'stage': ev['stage'], 'ok': ev['ok'], 'reason': ev.get('reason'), 'n_sel': len(sel)})
            if ev['ok']:
                return dict(base, status='found', design=ev, tried=tried)
            halt = _halt_status(ev)
            if halt is not None:
                return dict(base, status=halt, design=ev, tried=tried)
        return dict(base, status='unresolved', tried=tried, reason='deterministic seeds did not produce a passing design')
    key = search_state_key(dom, method, time_limit, heavy=heavy, window=window, unit=unit)
    st = (load_search_state(checkpoint_dir, key) if checkpoint_dir is not None else None) or \
        {'cuts': [], 'cut_evidence': [], 'nogoods': [], 'nogood_stages': [], 'nogood_ids': [], 'iterations': 0, 'tried': [], 'units': []}
    resumed = st['iterations']
    cuts, nogoods = st['cuts'], st['nogoods']
    tried = st['tried']
    # P36: the current unit (its position, cuts, no-goods, identities, bound and its proof state) is part of the saved
    # state, so an interrupted unit resumes where it stopped and still ends after ``unit`` iterations
    cur = st.get('cur') or {'pos': 0, 'new_cuts': 0, 'bound': None, 'bound_status': None, 'n_nogoods': 0, 'n_exact': 0, 'identities': []}
    st['cur'] = cur

    def persist():
        st['remaining'] = {'n_cuts': len(cuts), 'n_excluded_assignments': len(nogoods),
                           'note': 'the rest of the domain is unproven (no claim beyond the recorded cuts / no-goods)'}
        if checkpoint_dir is not None:
            save_search_state(checkpoint_dir, key, st)

    def summary(**kw):
        return dict(base, n_cuts=len(cuts), n_nogoods=len(nogoods), iterations=st['iterations'], resumed_from=resumed, tried=tried[-8:],
                    units=st['units'][-REPLAN_UNITS:], incumbent=st.get('incumbent'), milp=st.get('milp'), key=key,
                    state={'cuts': cuts, 'cut_evidence': st['cut_evidence'], 'nogoods': nogoods, 'nogood_stages': st['nogood_stages'],
                           'nogood_ids': st['nogood_ids']}, **kw)
    while cur['pos'] < unit:
        sel = _milp(alg, cuts, nogoods, time_limit=time_limit)
        if sel is None:
            st['milp'] = {'status': 'no_solution'}
            persist()
            return summary(status='unresolved', reason='MILP infeasible / no solution under the recorded cuts (not a certificate)')
        if sorted(sel) in [sorted(x) for x in nogoods]:
            persist()
            return summary(status='unresolved', reason='tool defect: the MILP returned an excluded assignment')
        info = getattr(sel, 'info', {'status': None, 'optimal': None, 'bound_status': 'unknown'})
        st['milp'] = info
        if cur['bound'] is None:
            cur['bound'] = len(sel)                    # the unit's first MILP optimum (minimum |Z_new| under the cuts)
            cur['bound_status'] = info.get('bound_status')
        cur['pos'] += 1
        it = st['iterations']
        st['iterations'] += 1
        bad = alg.r_b_bad(sel)
        if bad:
            new = [b for b in bad if b not in cuts]
            for b in new:
                pi = 0
                for j in b:
                    pi ^= alg.b[j]
                st['cut_evidence'].append({'rows': b, 'pi_support': [list(alg.pn[i]) for i in range(len(alg.pn)) if (pi >> i) & 1],
                                           'rule': 'R-b: pi not in U + <T>; every superset of these rows keeps this left-null combination'})
            cuts += new
            cur['new_cuts'] += len(new)
            tried.append({'it': it, 'stage': 'r_b_cut', 'n_sel': len(sel), 'new_cuts': len(new)})
        else:
            try:
                ev = evaluate_design(dom, sel, heavy=heavy, window=window)
            except Exception:
                cur['pos'] -= 1                             # the interrupted iteration is redone on resume
                st['iterations'] -= 1
                persist()
                raise
            tried.append({'it': it, 'stage': ev['stage'], 'ok': ev['ok'], 'reason': ev.get('reason'), 'n_sel': len(sel)})
            depth = STAGE_DEPTH.get(ev['stage'], -1)
            if depth > (st.get('incumbent') or {}).get('depth', -2):
                st['incumbent'] = {'sel': list(sel), 'stage': ev['stage'], 'depth': depth}
            if ev['ok']:
                persist()
                return summary(status='found', design=ev)
            halt = _halt_status(ev)
            if halt is not None:
                # P26 whitelist: a blocked tool path / pending artifact / L1 disagreement is never a no-good
                persist()
                return summary(status=halt, design=ev, reason=f'stage {ev["stage"]} is not a candidate failure (no no-good recorded)')
            ident = counterexample_identity(ev)
            nogoods.append(list(sel))
            st['nogood_stages'].append(ev['stage'])
            st['nogood_ids'].append(ident)
            cur['n_nogoods'] += 1
            cur['n_exact'] += ident is not None
            if ident is not None and ident not in cur['identities']:
                cur['identities'].append(ident)
        persist()
    st['units'].append({k: v for k, v in dict(cur, identities=sorted(cur['identities'])).items() if k != 'pos'})
    st['cur'] = None
    persist()
    rp = replan_decision(st['units'])
    if rp['replan']:
        return summary(status='unresolved', reason=f'replan trigger {rp["rule"]} over {REPLAN_UNITS} consecutive units', replan_trigger=True, replan=rp)
    return summary(status='unresolved', replan=rp,
                   reason=f'CEGAR unit of {unit} iterations used (state {"saved" if checkpoint_dir else "returned"}; not a failure)')


def _halt_status(ev: dict[str, Any]) -> str | None:
    """The search status for a rejected design that is NOT a no-good (P26 whitelist): None for the whitelisted judge
    stages; 'candidate_pending_gate_certificates' for a pending artifact; 'blocked' for every other stage (blocked
    prefix map / neighbour schedule / frame / window, L1 disagreement)."""
    if ev.get('stage') in NOGOOD_STAGES:
        return None
    if ev.get('stage') == 'gate_pending' or ev.get('gate_pending'):
        return 'candidate_pending_gate_certificates'
    return 'blocked'


def _public(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _public(v) for k, v in x.items() if not str(k).startswith('_')}
    if isinstance(x, (list, tuple)):
        return [_public(v) for v in x]
    return x


def tcms_case(d: int, c: int, side: str, cand: str, *, levels=LEVELS, methods=METHODS, heavy: bool = True, window: bool = True,
              n_code: ci.Code | None = None, gp: dict[str, Any] | None = None, ctx: dict[str, Any] | None = None,
              input_digests: dict[str, str] | None = None, checkpoint_dir=None, unit: int = CEGAR_UNIT) -> dict[str, Any]:
    """The grafted (d, c, s) seam on candidate ``cand`` (neighbour fixed by the candidate / the common layout):
    levels D1 then D2, the three methods on the same domain and judge; the first design passing every check is
    adopted (with its design tuple), the per-method results are kept side by side (§B2 comparison).  ``ctx``: the
    tentative four-neighbour context of this evaluation (P21), bound with ``input_digests`` into the actual-instance
    certificates and the search checkpoint key."""
    row: dict[str, Any] = {'d': d, 'c': c, 'side': side, 'cand': cand, 'family': 'TCMS', 'grafted': True, 'levels': {}}
    row['class_capture'] = {k: v for k, v in class_capture_certificate(d, c, side).items() if k in ('status', 'verified', 'w_face_support', 'scope')} \
        if gp is None else None
    for lv in levels:
        dom = seam_domain(d, c, side, cand, lv, n_code=n_code, gp=gp)
        if dom['status'] != 'ok':
            row['levels'][lv] = {'status': dom['status'], 'reason': dom.get('reason')}
            continue
        if ctx is not None:
            dom = dict(dom, ctx=ctx, ctx_digest=context_digest(ctx), input_digests=dict(input_digests or {}))
        row.update(beta_P=dom['beta_P'], beta_N=dom['beta_N'], map='BA' if dom['ba'] else 'direct', relabel=dom['relabel'])
        res = {}
        for mth in methods:
            r = tcms_search(dom, mth, heavy=heavy, window=window, checkpoint_dir=checkpoint_dir, unit=unit)
            res[mth] = _public(r)
            if r['status'] == 'found' and 'adopted' not in row:
                ev = r['design']
                row['adopted'] = {'level': lv, 'method': mth}
                row.update(status='evaluated', d1=True, k=1, pi=ev['pi'], pi_mixed=ev['pi_mixed'], pi_work=['Z_PZ_N'],
                           strip=[list(q) for q in used_strip(dom, [dom['zc'][j] for j in ev['sel']])],
                           design_tuple={'cand': cand, 'level': lv, 'z_new': [[list(_k(dom['zc'][j].measure)), ci.pj(dom['zc'][j].pauli)]
                                                                               for j in ev['sel']],
                                         'op_ids': ev.get('op_ids'), 'adoption': (ev.get('realisation') or {}).get('adoption')},
                           grafted_structure={'k_kept': ev['structure']['k_kept'], 'seam_complete': ev['structure']['k'] == 1,
                                              'split_restored': ev['structure']['split_restored'], 'ok': True},
                           realisation=ev.get('realisation'), p1=ev.get('p1'), p1_ok=ev.get('p1_ok'), instrument=ev.get('instrument'),
                           gate_certificates=_public(ev.get('gate_certificates')), actual_instance=ev.get('actual_instance'),
                           production_correspondence=_public(ev.get('production_correspondence')),
                           ctx=ctx, ctx_digest=context_digest(ctx) if ctx is not None else None,
                           code_digest=ci._sha(str((ev['_code'].data, ev['_code'].tiles))))
        row['levels'][lv] = {'status': 'ok', 'n_strip': len(dom['strip']), 'n_candidates': len(dom['zc']), 'methods': res}
        if 'adopted' in row:
            break
    if 'adopted' not in row:
        states = [m['status'] for lv in row['levels'].values() for m in (lv.get('methods') or {}).values()]
        all_inf = bool(states) and all(s == 'domain_infeasible' for s in states)
        lv_states = {lv.get('status') for lv in row['levels'].values()}
        if 'blocked' in states:
            row.update(status='blocked', reason='a design reached a blocked actual-instance tool path (blocked_prefix_map / neighbour '
                                                'schedule / frame / window): not a candidate failure, never certified')
        elif 'candidate_pending_gate_certificates' in states:
            row.update(status='pending_gate_certificates',
                       reason='a design passed every scientific check; its actual-instance gate certificates are not produced (pending)')
        elif not states and lv_states == {'layout_invalid'}:
            row.update(status='layout_invalid', reason='the placement is outside Res_s (no domain to search)')
        else:
            row.update(status='domain_infeasible' if all_inf else 'unresolved',
                       reason='every level / method has an R-a dual witness (these finite domains only)' if all_inf
                       else 'no design found in this unit (unresolved, resumable; never a failure claim)')
    return row


def class_capture_certificate(d: int, c: int, side: str, *, theta: int = 0, theta_g: int = 0) -> dict[str, Any]:
    """Side-level obstruction certificate of the class-pure TCMS family (D1-D3: every new check is measured by one
    centre ancilla through unit-diagonal CX, so its data support lies in ONE sublattice class -- A integer sites, B
    half-integer sites -- since the unit-diagonal graph is bipartite A-B).

    Claim (proof in ``tcms_lemma.md`` §4, to be independently reviewed): let F_A be the class-A data of P adjacent to a
    site beyond its face.  If N has class-A data only and there is w (X type on P) with w . u = 0 for every Z
    stabiliser u of P, w . T_P = 1 and w = 0 on F_A, then no class-pure design satisfying R-b satisfies R-a: the
    left null space splits into class-A and class-B combinations (strip qubits of one class appear only in checks of
    that class); a class-B pi is P-only, so R-b puts it in U; a class-A pi meets P only on F_A; hence every element of
    Pi + U is orthogonal to w while T is not.  The certificate is computed and re-verified; on a regular side it must
    not exist (negative control).  Never a statement about non-class-pure circuits."""
    from cultiv._outer import _four_geometry as fg
    from cultiv._outer import _four_interface as fi
    gp = fg.candidate_patch(d, c, theta, theta_g)
    if gp['status'] != 'constructed':
        return {'status': 'patch_not_constructed'}
    p0 = gp['code']
    bc = fg.boundary_classification(p0)[side]
    bn = fi.neighbour_bases(d)['beta_N'][side]
    if bc['beta'] not in ('X', 'Z'):
        return {'status': 'construction_invalid', 'beta': bc['beta']}
    ba = bc['beta'] != bn
    p1 = fi.hadamard(p0, 'P^H') if ba else p0
    pw = fi.hadamard(p1, p1.name) if bn == 'Z' else p1
    ax, sg = fg._OUT[side]
    e = bc['edge']
    pdat = {_k(q) for q in pw.data}
    beyond = lambda s: sg * s[ax] > sg * e
    face_a = sorted(q for q in pdat if _is_int_site(q) and any(beyond(s) and s not in pdat for s in _diag(q)))
    face_b = sorted(q for q in pdat if not _is_int_site(q) and any(beyond(s) and s not in pdat for s in _diag(q)))
    if any(b != 'Z' for _, b in pw.logical_z):
        return {'status': 'not_applicable', 'reason': 'no pure Z logical in the work frame'}
    data = sorted(pdat)
    idx = {q: i for i, q in enumerate(data)}
    fa = set(face_a)
    free = [q for q in data if q not in fa]
    fidx = {q: i for i, q in enumerate(free)}
    rows = [sum(1 << fidx[_k(q)] for q, _ in t.pauli if _k(q) in fidx) for t in pw.tiles if t.basis == 'Z']
    tp = sum(1 << fidx[_k(q)] for q, _ in pw.logical_z if _k(q) in fidx)
    wit = None
    for w in ci.gf2_nullspace(rows, len(free)):
        if _pc(w & tp) & 1:
            wit = w
            break
    out = {'d': d, 'c': c, 'side': side, 'beta_P': bc['beta'], 'beta_N': bn, 'map': 'BA' if ba else 'direct',
           'n_face_a': len(face_a), 'n_face_b': len(face_b), 'face_b': [list(q) for q in face_b]}
    if wit is None:
        return dict(out, status='no_certificate', claim='class-pure capture not excluded by this certificate (TCMS search decides)')
    sup = [free[i] for i in range(len(free)) if (wit >> i) & 1]
    full = sum(1 << idx[q] for q in sup)
    u_full = [sum(1 << idx[_k(q)] for q, _ in t.pauli) for t in pw.tiles if t.basis == 'Z']
    t_full = sum(1 << idx[_k(q)] for q, _ in pw.logical_z)
    ver = {'orthogonal_to_U': all(not (_pc(full & u) & 1) for u in u_full), 'odd_on_T_P': bool(_pc(full & t_full) & 1),
           'zero_on_face_A': not (set(sup) & fa)}
    return dict(out, status='certificate' if all(ver.values()) else 'certificate_failed_verification', verified=ver,
                w=[list(q) for q in sup], w_face_support=[list(q) for q in sup if q in set(face_b)],
                scope='class-pure single-centre checks (D1-D3) only; never a statement about multi-ancilla native circuits')


# ── A1: manifest enumeration (independent path) and class-restricted coverage; A2: R-OB ──

MANIFEST_DOC = 'tcms_domain_manifest.json'


def load_domain_manifest(path=None) -> dict[str, Any]:
    from pathlib import Path
    from cultiv._outer import REPO_ROOT
    p = Path(path) if path is not None else REPO_ROOT / 'code' / 'docs' / 'outer' / MANIFEST_DOC
    try:
        man = json.loads(p.read_text())
    except (OSError, ValueError) as ex:
        raise ToolError(f'domain manifest unreadable: {ex}') from ex
    # review F45: the manifest's content is pinned in this source (part of every closure fingerprint that imports it);
    # a changed or replaced manifest file is refused, never silently read
    if man != PINNED_DOMAIN_MANIFEST:
        raise ToolError('domain manifest differs from the pinned declaration (PINNED_DOMAIN_MANIFEST); refused')
    return man


def manifest_sha256() -> str:
    return ci._sha(json.dumps(PINNED_DOMAIN_MANIFEST, sort_keys=True))


PINNED_DOMAIN_MANIFEST = {
    'title': 'plan-33 rev 10 A1: approved TCMS domain manifest (hand-declared; read by an enumeration path independent of _four_seam.seam_domain)',
    'placements': {'gaps': [1, 2, 3], 'offsets': [0, -1, 1], 'kappas': ['A', 'B'], 'id': 'g{gap}o{0|m1|p1}k{kappa}',
                   'neighbour': 'layout candidate beyond R_d: facing row at ceil(a_R) + gap, lateral [off, 14 + off], beta_s^N fixed before the winner'},
    'region': ['R_d box (interior included)', "Res_s strictly before N's facing row"],
    'sites': 'every lattice point with both coordinates integer (class A) or both half-integer (class B)',
    'forbidden': {lv: ['P data', 'N data', 'P tile centres', 'N tile centres', 'production ancillas'] for lv in ('D1', 'D2', 'D3')},
    'forbidden_note': 'forbidden for the free roles (strip / free ancilla); a production ancilla returns only as an ancilla-only site (rho) at D2 / D3',
    'roles': 'role one-hot at every level: each free site (class A or B) is strip data (RX), an ancilla or unused',
    'ancilla_only_sites': {'D1': [], 'D2': ['production ancillas in the region (rho, time-shared, K2 reset rule)'],
                           'D3': ['production ancillas in the region (rho, time-shared, K2 reset rule)']},
    'window': 'one centre ancilla a with unit-diagonal CX: support S subset of the four diagonal neighbours of a that are strip-capable sites or P / N data',
    'operation': {'min_weight': 2, 'min_strip_capable': 1, 'basis': 'Z (work frame) for Z_new; X tiles derived (deformation / flux)'},
    'capacity': {'D1': 1, 'D2': 1, 'D3': 2},
    'sigma': 'D2 / D3: deformed X tiles of P may be realised by the approved E2 closure extension (judged by fg.realise)',
    'd3_extras': ['lateral union (the R_d box already spans it at every level)', 'two sub-rounds per ancilla',
                  'r_P weight <= w_min + 4 (not a restriction of the Z_new domain; the MILP uses the superset)'],
    'not_in_domain': ['mixed-class checks (two centres, D4)', 'replacement of P Z tiles', 'REG', 'non-CSS / twist'],
}


def _site_class(q) -> str:
    return 'A' if float(q[0]).is_integer() and float(q[1]).is_integer() else 'B'


def manifest_domain(d: int, c: int, side: str, cand: str, level: str, man: dict[str, Any] | None = None) -> dict[str, Any]:
    """The domain of (d, c, s, cand, level) re-enumerated from the manifest rules by a separate code path (it never
    calls ``seam_domain``): ancilla sites, strip-capable sites and windows (ancilla, support)."""
    import math
    from cultiv import _packed_contract as pc
    man = man or load_domain_manifest()
    gap, off, kappa = parse_cand(cand)
    pl = man['placements']
    if gap not in pl['gaps'] or off not in pl['offsets'] or kappa not in pl['kappas'] or level not in man['capacity']:
        return {'status': 'outside_manifest'}
    p = _cached_patch(d, c)['code']
    res = _cached_reservation(d)
    if res['status'] != 'ok':
        return {'status': 'reservation_blocked'}
    rx0, rx1, ry0, ry1 = res['R_d']
    lc = layout_neighbour(d, side, cand, res)
    if lc['status'] != 'valid':
        return {'status': 'layout_invalid'}
    n = lc['n']
    facts = {'P data': {_k(q) for q in p.data}, 'N data': {_k(q) for q in n.data},
             'P tile centres': {_k(t.measure) for t in p.tiles if t.measure is not None},
             'N tile centres': {_k(t.measure) for t in n.tiles if t.measure is not None},
             'production ancillas': {_k(a) for a in pc.winner_ancillas(d, c)}}
    forb = set().union(*(facts[k] for k in man['forbidden'][level]))
    out_axis = {'N': (1, 1), 'S': (1, -1), 'E': (0, 1), 'W': (0, -1)}[side]
    facing = min(out_axis[1] * q[out_axis[0]] for q in facts['N data'])
    xs =[q[0] for q in facts['N data']] + [rx0, rx1]
    ys = [q[1] for q in facts['N data']] + [ry0, ry1]
    region = set()
    for i in range(math.floor(2 * min(xs)), math.ceil(2 * max(xs)) + 1):
        for j in range(math.floor(2 * min(ys)), math.ceil(2 * max(ys)) + 1):
            if (i - j) % 2:
                continue
            x, y = i / 2, j / 2
            inside_r = rx0 <= x <= rx1 and ry0 <= y <= ry1
            if side in ('N', 'S'):
                beyond = (y > ry1 if side == 'N' else y < ry0) and rx0 <= x <= rx1
                a = y * out_axis[1]
            else:
                beyond = (x > rx1 if side == 'E' else x < rx0) and ry0 <= y <= ry1
                a = x * out_axis[1]
            if inside_r or (beyond and a < facing):
                region.add(_k((x, y)))
    free = region - forb
    anc = set(free)
    if man['ancilla_only_sites'][level]:
        anc |= (facts['production ancillas'] & region) - facts['P data'] - facts['N data']
    strip = set(free)
    usable = strip | facts['P data'] | facts['N data']
    windows = set()
    mw, ms = man['operation']['min_weight'], man['operation']['min_strip_capable']
    for a in anc:
        nb = [_k((a[0] + dx, a[1] + dy)) for dx in (-.5, .5) for dy in (-.5, .5)]
        nb = [q for q in nb if q in usable]
        for w in range(mw, len(nb) + 1):
            for sub in itertools.combinations(nb, w):
                if sum(1 for q in sub if q in strip) >= ms:
                    windows.add((a, frozenset(sub)))
    return {'status': 'ok', 'anc': anc, 'strip': strip, 'windows': windows, 'p_data': facts['P data'], 'n_data': facts['N data'],
            'capacity': man['capacity'][level]}


def reach_set(d: int, c: int, side: str, man: dict[str, Any] | None = None) -> dict[str, Any]:
    """F_A^reach(Delta_max): class-A P data in a class-A row (class-B ancilla) together with a strip-capable site,
    over every placement of the manifest at D3 (the largest level); F_B^reach likewise for class-B rows."""
    man = man or load_domain_manifest()
    fa, fb, n_cls, valid = set(), set(), set(), []
    for cand in CANDIDATES:
        md = manifest_domain(d, c, side, cand, 'D3', man)
        if md['status'] != 'ok':
            continue
        valid.append(cand)
        n_cls |= {_site_class(q) for q in md['n_data']}
        for a, sub in md['windows']:
            if not any(q in md['strip'] for q in sub):
                continue
            tgt = fa if _site_class(a) == 'B' else fb
            tgt |= {q for q in sub if q in md['p_data']}
    return {'F_A_reach': sorted(q for q in fa if _site_class(q) == 'A'), 'F_B_reach': sorted(q for q in fb if _site_class(q) == 'B'),
            'n_data_classes': sorted(n_cls), 'placements': valid}


def class_capture_certificate_v2(d: int, c: int, side: str, *, reach: dict[str, Any] | None = None, forge=None) -> dict[str, Any]:
    """T-cp over Delta_max (plan-33 rev 7-10, proposed, needs independent review): w exists iff
    T_P not in span(U_P u {Z_q : q in F_A^reach}).  ``forge`` (negative controls only) replaces w before verification."""
    from cultiv._outer import _four_geometry as fg
    from cultiv._outer import _four_interface as fi
    reach = reach or reach_set(d, c, side)
    p0 = _cached_patch(d, c)['code']
    bc = fg.boundary_classification(p0)[side]
    bn = _cached_bases(d)[side]
    ba = bc['beta'] != bn
    p1 = fi.hadamard(p0, 'P^H') if ba else p0
    pw = fi.hadamard(p1, p1.name) if bn == 'Z' else p1
    data = sorted({_k(q) for q in pw.data})
    idx = {q: i for i, q in enumerate(data)}
    fa = {_k(tuple(q)) for q in reach['F_A_reach']}
    free = [q for q in data if q not in fa]
    fidx = {q: i for i, q in enumerate(free)}
    rows = [sum(1 << fidx[_k(q)] for q, _ in t.pauli if _k(q) in fidx) for t in pw.tiles if t.basis == 'Z']
    tp = sum(1 << fidx[_k(q)] for q, _ in pw.logical_z if _k(q) in fidx)
    sup = None
    for w in ci.gf2_nullspace(rows, len(free)):
        if _pc(w & tp) & 1:
            sup = [free[i] for i in range(len(free)) if (w >> i) & 1]
            break
    assumptions = {'n_data_class_A_only': reach['n_data_classes'] == ['A'],
                   'class_B_rows_without_N': reach['n_data_classes'] == ['A'],
                   'p_class_B_reached_only_graft': set(map(lambda q: _k(tuple(q)), reach['F_B_reach'])) <= {_k(q) for q in bc['graft_data']}}
    out = {'d': d, 'c': c, 'side': side, 'map': 'BA' if ba else 'direct', 'n_F_A_reach': len(fa), 'assumptions': assumptions,
           'placements': reach['placements'], 'claim': 'T-cp (proposed; independent review required)'}
    if forge is not None:
        sup = forge(sup, fa, data)
    if sup is None:
        return dict(out, status='certificate_absent')
    full = sum(1 << idx[q] for q in sup if q in idx)
    u_full = [sum(1 << idx[_k(q)] for q, _ in t.pauli) for t in pw.tiles if t.basis == 'Z']
    t_full = sum(1 << idx[_k(q)] for q, _ in pw.logical_z)
    ver = {'orthogonal_to_U': all(not (_pc(full & u) & 1) for u in u_full), 'odd_on_T_P': bool(_pc(full & t_full) & 1),
           'zero_on_F_A_reach': not (set(sup) & fa)}
    face_b = [q for q in sup if _site_class(q) == 'B']
    return dict(out, status='certificate' if all(ver.values()) else 'certificate_failed_verification', verified=ver,
                w=[list(q) for q in sup], w_class_B_support=[list(q) for q in face_b])


def coverage_problems(seam: dict[str, Any], man_dom: dict[str, Any], fa_reach: set) -> list[str]:
    """A1 (i)-(iii): the generator's domain equals the manifest enumeration; class-A rows meet P only inside
    F_A^reach; class-B rows are class-pure and never touch N."""
    probs = []
    if seam.get('status') != 'ok' or man_dom.get('status') != 'ok':
        return [f'domain status {seam.get("status")} / manifest {man_dom.get("status")}'] if seam.get('status') != man_dom.get('status') else []
    if set(seam['anc']) != man_dom['anc']:
        probs.append(f'ancilla sites differ ({len(set(seam["anc"]) ^ man_dom["anc"])})')
    if set(seam['strip']) != man_dom['strip']:
        probs.append(f'strip-capable sites differ ({len(set(seam["strip"]) ^ man_dom["strip"])})')
    win = {(_k(t.measure), frozenset(_k(q) for q, _ in t.pauli)) for t in seam['zc']}
    if win != man_dom['windows']:
        probs.append(f'windows differ ({len(win ^ man_dom["windows"])})')
    probs += row_class_problems(win, set(map(_k, man_dom['p_data'])), set(map(_k, man_dom['n_data'])), fa_reach)
    return probs


def row_class_problems(windows: Iterable, p_data: set, n_data: set, fa_reach: set) -> list[str]:
    probs = []
    for a, sub in windows:
        cls = 'A' if _site_class(a) == 'B' else 'B'           # class of the support of a row measured by a
        if any(_site_class(q) != cls for q in sub):
            probs.append(f'row at {a}: support not class-pure')
            continue
        if cls == 'A':
            out = [q for q in sub if q in p_data and q not in fa_reach]
            if out:
                probs.append(f'class-A row at {a} meets P outside F_A^reach ({out[0]})')
        elif any(q in n_data for q in sub):
            probs.append(f'class-B row at {a} supports N')
    return probs


def obstruction_review(*, sides=None, levels=LEVELS) -> dict[str, Any]:
    """A2 (R-OB): per grafted side the manifest coverage (i)-(iii) on every placement and level, F_A^reach over
    Delta_max, the certificate v2 with its assumption checks, the T-ext scope; the regular d3 sides as negative
    controls (certificate must be absent); negative controls of the review itself.  G-OB is reported as
    'pending_independent_review' when certificate + coverage + assumptions hold (Codex decides (2)), '(1)' when the
    certificate is absent, 'pending' otherwise.  Never a general impossibility."""
    from cultiv._construction import _surface_finish as sf
    from cultiv._outer import CELLS
    from cultiv._outer import _four_geometry as fg
    man = load_domain_manifest()
    out: dict[str, Any] = {'sides': {}, 'regular_controls': {}, 'negatives': {}}
    probs: list[str] = []
    todo = sides or [(d, c, fg.grafted_side(sf.actual_input_code(d, c))) for d, c in CELLS]
    for d, c, side in todo:
        reach = reach_set(d, c, side, man)
        fa = {_k(tuple(q)) for q in reach['F_A_reach']}
        cov, n_dom = [], 0
        for cand in CANDIDATES:
            for lv in levels:
                sd = seam_domain(d, c, side, cand, lv)
                md = manifest_domain(d, c, side, cand, lv, man)
                n_dom += 1
                cov += [f'{cand}/{lv}: {x}' for x in coverage_problems(sd, md, fa)]
        cert = class_capture_certificate_v2(d, c, side, reach=reach)
        if cert['status'] == 'certificate_failed_verification':
            probs.append(f'd{d}c{c}{side}: certificate fails its verification')
        probs += [f'd{d}c{c}{side} {x}' for x in cov[:20]]
        if cert['status'] == 'certificate_absent':
            gob = '(1)'
        elif cert['status'] == 'certificate' and not cov and all(cert['assumptions'][k] for k in ('n_data_class_A_only', 'class_B_rows_without_N')):
            gob = 'pending_independent_review'
        else:
            gob = 'pending'
        out['sides'][f'd{d}c{c}{side}'] = {'certificate': cert, 'coverage_problems': len(cov), 'coverage_examples': cov[:6],
                                          'domains_checked': n_dom, 'F_A_reach': len(fa), 'G_OB': gob}
    if sides is None:
        for c in (0, 1):
            g = fg.grafted_side(sf.actual_input_code(3, c))
            for s in 'NSEW':
                if s == g:
                    continue
                r = class_capture_certificate_v2(3, c, s)
                out['regular_controls'][f'd3c{c}{s}'] = r['status']
                if r['status'] != 'certificate_absent':
                    probs.append(f'd3c{c}{s} (regular): {r["status"]}')
    # negatives of the review: (1) w forged not orthogonal to U, (2) w forged non-zero on F_A^reach, (3) a class-A row
    # outside F_A^reach, (4) a class-B row on N -- each must be detected
    d, c, side = todo[0]
    reach = reach_set(d, c, side, man)
    fa = {_k(tuple(q)) for q in reach['F_A_reach']}
    any_p = sorted(_k(q) for q in _cached_patch(d, c)['code'].data if _site_class(q) == 'A' and _k(q) not in fa)
    neg = {}
    r1 = class_capture_certificate_v2(d, c, side, reach=reach, forge=lambda sup, fa_, data: (sup or []) + [any_p[0]])
    neg['w_not_orthogonal_or_odd'] = r1['status'] == 'certificate_failed_verification'
    r2 = class_capture_certificate_v2(d, c, side, reach=reach, forge=lambda sup, fa_, data: (sup or []) + sorted(fa_)[:1])
    neg['w_on_F_A_reach'] = r2['status'] == 'certificate_failed_verification'
    pd = {_k(q) for q in _cached_patch(d, c)['code'].data}
    a_bad = _k((any_p[0][0] + .5, any_p[0][1] + .5))
    neg['class_A_row_outside_reach'] = bool(row_class_problems([(a_bad, frozenset([any_p[0], _k((any_p[0][0] + 1, any_p[0][1] + 1))]))], pd, set(), fa))
    neg['class_B_row_on_N'] = bool(row_class_problems([((-3, 0), frozenset([(-3.5, 0.5), (-2.5, -0.5)]))], pd, {(-3.5, 0.5)}, fa))
    out['negatives'] = neg
    probs += [f'review negative {k} not detected' for k, v in neg.items() if not v]
    out['t_ext_scope'] = ('P Z-tile extensions u . Z(S\') are covered only when S\' lies in ONE class (the class block of y with the '
                          'extension rows is again left-null and P-only); S\' across both classes breaks the block split (not covered)')
    out['problems'] = probs
    return out


def obstruction_review_entry() -> dict[str, Any]:
    """Generator (A2, ``_four_run_test.py::test_obstruction_review``): ``code/docs/outer/tcms_obstruction_review.json``
    (atomic replace; previous bytes archived).  Never asserts an outcome."""
    import os
    from cultiv._outer import REPO_ROOT
    from cultiv._outer import _four_interface as fi
    from cultiv._outer import _store
    out = obstruction_review()
    out['source'] = _store.source_fingerprint('four_interface')['combined'][:16]
    out['manifest_sha256'] = manifest_sha256()             # review F45: the domain manifest bound to this evidence
    path = REPO_ROOT / 'code' / 'docs' / 'outer' / 'tcms_obstruction_review.json'
    if path.exists():
        fi.archive_review_outputs([path])
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(out, indent=1, default=str) + '\n')
    os.replace(tmp, path)
    return {'G_OB': {k: v['G_OB'] for k, v in out['sides'].items()}, 'problems': out['problems'][:8]}


# ══ Part 6 (A3): the actual TCMS gate-circuit path ════════════════════════════════════════════════════════════
#
# (1) ``tcms_round_circuit``: the adopted round rebuilt from the realisation summary (greedy: ``fg.round_circuit``;
#     search: ``fg.scheduled_rc(fg.search_space(...), assignment)``) and re-checked by ``fg.realisation(rc=...)``; used
#     only when its digest equals the adopted digest (P19).
# (2) ``tcms_program`` / ``verify_tcms_program``: memory prefixes, the merge segment (strip RX, rounds, strip MX) and
#     suffixes stitched (``stitch``); both full-flow paths (fail-closed), the selected pair's signed instrument (beta) and
#     the spectators' identity (alpha).
# (3) ``window_correspondence``: the approved phenomenological window W (``build_window``) is mapped onto the gate
#     circuit G: (a) time boundaries, (b) active sets, (c) the signed record map; the mechanism ledger of W (data
#     mechanisms (t, q, P) with p, measurement mechanisms j with p_m, each independent) is carried to a comparison
#     ledger C_map on G (data: the same Pauli at the mapped TICK; measurement j: the GF(2) solution F_j of M F = e_j,
#     minimum weight then lexicographic, flipped as ONE mechanism) and both ledgers are compared 1:1 by identity,
#     probability, mapped detector / observable response, duplicates and shared randomness.  Responses come from one
#     injection per mechanism (never a symptom-merged DEM).  Raw single-record flips are a diagnostic only.  C_map is
#     a comparison object: it never replaces the production noise model and is never a physical certificate; the
#     window distance stays the phenomenological distance mapped to this circuit.

def assign_op_ids(tiles: Sequence[ci.Tile], cand_index: Sequence[int]) -> list[int]:
    """F42 / P35: the sub-round of every selected row: rows on the same ancilla site get sub 0, 1 in candidate order."""
    seen: dict[tuple, int] = {}
    out = [0] * len(tiles)
    for i in sorted(range(len(tiles)), key=lambda i: cand_index[i]):
        site = _k(tiles[i].measure)
        out[i] = seen.get(site, 0)
        seen[site] = out[i] + 1
    return out


def _sub_block(rc: dict[str, Any], t: ci.Tile, *, variant: str | None = None) -> stim.Circuit:
    """One extra sub-round primitive on the tile's own (already used) centre ancilla: reset, one CX per layer, measure."""
    a = rc['k2i'][_k(t.measure)]
    blk = stim.Circuit()
    b = t.basis
    if variant != 'reset_missing':
        blk.append({'X': 'RX', 'Z': 'R'}[b], [a])
    blk.append('TICK')
    for m, (q, _) in enumerate(t.pauli):
        blk.append('CX', [a, rc['k2i'][_k(q)]] if b == 'X' else [rc['k2i'][_k(q)], a])
        if not (variant == 'same_layer' and m == 0):
            blk.append('TICK')
    blk.append({'X': 'MX', 'Z': 'M'}[b], [a])
    blk.append('TICK')
    return blk


def d3_composite_round(d: int, c: int, gpm: dict[str, Any], sub1: Sequence[ci.Tile], *, variant: str | None = None) -> dict[str, Any]:
    """P35: the D3 round of a merged code whose ancilla sites carry two checks: the frozen realisation of M_0 (M without
    the sub-1 rows) followed, per sub-1 row, by a block on the same ancilla (reset after the sub-0 measurement).  The
    composite is checked by the frozen ``fg.realisation`` on the FULL code; the adoption record stores the base path,
    every block (text, start layer, record offset, digest) and the composite digest.  Not representable: blocked_adapter."""
    from cultiv._outer import _four_geometry as fg
    try:
        s1 = set(sub1)
        m0 = ci.Code(gpm['code'].name + '_0', gpm['code'].data, tuple(t for t in gpm['code'].tiles if t not in s1),
                     gpm['code'].logical_x, gpm['code'].logical_z, gpm['code'].rect)
        gpm0 = dict(gpm, code=m0)
        rz0 = fg.realise(d, c, gpm0)
        if not rz0.get('ok'):
            return {'ok': False, 'status': 'blocked_adapter', 'reason': 'M_0 not realised', 'base_problems': rz0.get('problems')}
        base = tcms_round_circuit(d, c, gpm0, rz0)
        if not base['ok']:
            return {'ok': False, 'status': 'blocked_adapter', 'reason': f'M_0 round not rebuilt: {base.get("reason")}'}
        comp, subs = _compose_blocks(base['rc'], sub1, variant=variant)
        chk = fg.realisation(d, c, gpm, rc=comp)
    except (ci.ToolError, KeyError, ValueError, IndexError) as ex:
        return {'ok': False, 'status': 'blocked_adapter', 'reason': f'{type(ex).__name__}: {str(ex)[:160]}'}
    adoption = {'path': 'd3_composite', 'base': {'path': rz0.get('path'), 'search': rz0.get('search'), 'digest': rz0.get('digest'),
                                                 'm0_digest': ci._sha(str((m0.data, m0.tiles)))},
                'subrounds': subs, 'composite_digest': chk['digest']}
    return {'ok': bool(chk['ok']), 'status': 'realised' if chk['ok'] else 'hardware', 'rc': comp, 'check': chk, 'adoption': adoption,
            'digest': chk['digest'], 'problems': chk['problems'], 'path': 'd3_composite'}


def _compose_blocks(rc0: dict[str, Any], sub1: Sequence[ci.Tile], *, variant: str | None = None, blocks: Sequence[str] | None = None):
    circ = rc0['circuit'].copy()
    sites = {_k(t.measure) for t in sub1}
    prims = [dict(p, op_id=0) if _k(p['ancilla']) in sites else p for p in rc0['primitives']]     # base sub-round: op_id 0
    subs = []
    for i, t in enumerate(sub1):
        blk = stim.Circuit(blocks[i]) if blocks is not None else _sub_block(rc0, t, variant=variant)
        start = sum(1 for x in circ.flattened() if x.name == 'TICK')
        off = circ.num_measurements
        circ += blk
        prims.append({'tile': t.pauli, 'ancilla': _k(t.measure), 'record': circ.num_measurements - 1, 'op_id': 1})
        subs.append({'op_id': 1, 'pauli': ci.pj(t.pauli), 'ancilla': list(_k(t.measure)), 'block': str(blk), 'start_layer': start,
                     'record_offset': off, 'block_digest': ci._sha(str(blk))})
    comp = dict(rc0, circuit=circ, primitives=prims)
    return comp, subs


def d3_composite_control(d: int = 3, c: int = 0, side: str = 'W', cand: str = 'g1o0kA') -> dict[str, Any]:
    """P35 (input-preserving real-geometry control): in the D3 domain of (d, c, side, cand) the first two distinct Z
    rows R1 != R2 on the same free ancilla site with support on strip-capable free sites only; the composite = the
    adopted G_pad round (M_0 = G_pad + R1) + an op_id-1 block for R2 on the same ancilla, strip data untouched (no
    reset).  Checked: frozen ``fg.realisation`` ok on G_pad + strip + {R1, R2}, two distinct records, both signed
    measure / prepare flows, the adoption record rebuilt to the same digest, the record map per op_id with producer
    identity.  Negatives: record exchange (wrongly paired signed relation fails exactly), block missing, offset
    tampered, the two op_ids collapsed onto one record, same layer, reset missing between sub-rounds, a non-unit
    diagonal.  The prepared-state harness (strip in |0>) is a diagnostic only, never the round certificate."""
    from cultiv._construction import _exact_flow as ef
    from cultiv._outer import _four_geometry as fg
    dom = seam_domain(d, c, side, cand, 'D3')
    if dom['status'] != 'ok':
        return {'status': 'blocked', 'reason': f'domain {dom["status"]}'}
    ss = set(dom['strip'])
    by_site: dict[tuple, list[ci.Tile]] = {}
    for t in dom['zc']:
        if all(_k(q) in ss for q, _ in t.pauli):
            by_site.setdefault(_k(t.measure), []).append(t)
    pair = next(((v[0], v[1]) for k_, v in sorted(by_site.items()) if len(v) >= 2), None)
    if pair is None:
        return {'status': 'blocked', 'reason': 'no two distinct strip-only rows on one free ancilla site in this domain'}
    r1, r2 = pair
    gp = _cached_patch(d, c)
    g = gp['code']
    sdata = sorted({_k(q) for t in pair for q, _ in t.pauli})
    full = ci.Code('G_pad+R1R2', tuple(sorted(set(g.data) | set(sdata))), tuple(g.tiles) + (r1, r2), g.logical_x, g.logical_z, g.rect)
    gpm = {'code': full, 'extension': gp['extension'], 'h_frame': False}
    comp = d3_composite_round(d, c, gpm, [r2])
    out: dict[str, Any] = {'rows': [ci.pj(r1.pauli), ci.pj(r2.pauli)], 'site': list(_k(r1.measure)), 'status': comp['status'],
                           'realisation_ok': comp.get('ok'), 'problems': comp.get('problems')}
    if comp['status'] == 'blocked_adapter':
        return dict(out, reason=comp.get('reason'))
    rc = comp['rc']
    prim = {p['tile']: p for p in rc['primitives'] if p['tile'] in (r1.pauli, r2.pauli)}
    rec1, rec2 = prim[r1.pauli]['record'], prim[r2.pauli]['record']
    n = rc['circuit'].num_qubits
    ps = lambda p: fg._ps_keys(p, rc['k2i'], n)
    one = stim.PauliString(n)
    flows_ok = all(ef.exact_flow(rc['circuit'], ps(t.pauli), one, [r])['holds'] and ef.exact_flow(rc['circuit'], one, ps(t.pauli), [r])['holds']
                   for t, r in ((r1, rec1), (r2, rec2)))
    rb = tcms_round_circuit(d, c, gpm, {'path': 'd3_composite', 'adoption': comp['adoption'], 'digest': comp['digest']})
    blk = comp['adoption']['subrounds'][0]
    record_map = {'0': {'records': [rec1], 'producer': {'op_id': 0, 'pauli': ci.pj(r1.pauli)}},
                  '1': {'records': [rec2], 'producer': {'op_id': 1, 'block_digest': blk['block_digest'], 'record_offset': blk['record_offset']}}}
    rm_ok = record_map['1']['producer']['record_offset'] <= rec2 < blk['record_offset'] + stim.Circuit(blk['block']).num_measurements
    pos = {'realisation_ok': bool(comp['ok']), 'distinct_records': rec1 != rec2, 'signed_flows': flows_ok,
           'adoption_rebuilt': rb['ok'] and rb['digest'] == comp['digest'], 'record_map_producer': rm_ok}
    neg = {}
    # the exchanged map pairs R1 with rec2 (and R2 with rec1): the signed relation fails exactly with either sign
    neg['record_exchange'] = all(not ef.exact_flow(rc['circuit'], ps(t.pauli), sg, [r])['holds']
                                 for t, r in ((r1, rec2), (r2, rec1)) for sg in (one, -one))
    ad = json.loads(json.dumps(comp['adoption'], default=str))
    neg['block_missing'] = not tcms_round_circuit(d, c, gpm, {'path': 'd3_composite', 'adoption': dict(ad, subrounds=[]), 'digest': comp['digest']})['ok']
    bad = json.loads(json.dumps(ad))
    bad['subrounds'][0]['record_offset'] += 1
    neg['offset_tampered'] = not tcms_round_circuit(d, c, gpm, {'path': 'd3_composite', 'adoption': bad, 'digest': comp['digest']})['ok']
    neg['collapsed_one_record'] = not ef.exact_flow(rc['circuit'], ps(r2.pauli), one, [rec1])['holds']
    for v in ('same_layer', 'reset_missing'):
        cv = d3_composite_round(d, c, gpm, [r2], variant=v)
        neg[v] = not cv.get('ok')
    # a non-unit diagonal: the second row's ancilla moved off its unit diagonal (an extra CX on a non-unit edge)
    rc_bad = dict(rc, circuit=rc['circuit'] + stim.Circuit(f'CX {rc["k2i"][_k(r2.measure)]} {rc["k2i"][sorted(g.data)[0]]}\nTICK'))
    neg['non_unit_diagonal'] = not fg.realisation(d, c, gpm, rc=rc_bad)['ok']
    # diagnostic only: strip prepared in |0> then the composite (records deterministic); never the round certificate
    harness = stim.Circuit()
    harness.append('R', [rc['k2i'][q] for q in sdata])
    harness += rc['circuit']
    out['prepared_state_harness'] = {'role': 'diagnostic only', 'rec2_deterministic': _det_value(harness, [rec2]) is not None}
    return dict(out, positives=pos, negatives=neg, record_map=record_map, adoption=comp['adoption'],
                misses=[k for k, v in {**pos, **neg}.items() if not v])


def tcms_round_circuit(d: int, c: int, gp_m: dict[str, Any], rz: dict[str, Any]) -> dict[str, Any]:
    """The adopted round circuit from a realisation result ``rz`` (``fg.realise``), re-checked; refused unless the
    rebuilt circuit's digest equals the adopted digest.  P35: path 'd3_composite' rebuilds the base round, appends the
    stored blocks at their stored layer / record offset and re-checks the full code."""
    from cultiv._outer import _four_geometry as fg
    path = rz.get('path')
    if path == 'd3_composite':
        ad = rz.get('adoption') or {}
        try:
            subs = ad['subrounds']
            want = {ci.pk(s['pauli']) for s in subs}
            sub1 = [t for t in gp_m['code'].tiles if t.pauli in want]
            if len(sub1) != len(subs):
                return {'ok': False, 'reason': 'stored sub-round rows not in the code', 'path': path}
            sub1 = sorted(sub1, key=lambda t: [ci.pk(s['pauli']) for s in subs].index(t.pauli))
            m0 = ci.Code(gp_m['code'].name + '_0', gp_m['code'].data, tuple(t for t in gp_m['code'].tiles if t not in set(sub1)),
                         gp_m['code'].logical_x, gp_m['code'].logical_z, gp_m['code'].rect)
            base = tcms_round_circuit(d, c, dict(gp_m, code=m0), ad['base'])
            if not base['ok']:
                return {'ok': False, 'reason': f'base not rebuilt: {base.get("reason")}', 'path': path}
            comp, got = _compose_blocks(base['rc'], sub1, blocks=[s['block'] for s in subs])
            if [(s['start_layer'], s['record_offset'], s['block_digest']) for s in got] != \
                    [(s['start_layer'], s['record_offset'], s['block_digest']) for s in subs]:
                return {'ok': False, 'reason': 'stored block layer / record offset / digest not reproduced', 'path': path}
            chk = fg.realisation(d, c, gp_m, rc=comp)
        except (KeyError, ValueError, TypeError, ci.ToolError) as ex:
            return {'ok': False, 'reason': f'adoption record not usable: {type(ex).__name__}', 'path': path}
        if not chk['ok'] or chk['digest'] != ad.get('composite_digest') or chk['digest'] != rz.get('digest'):
            return {'ok': False, 'reason': 'rebuilt composite does not reproduce the adopted digest', 'digest': chk['digest'], 'path': path}
        return {'ok': True, 'rc': comp, 'digest': chk['digest'], 'path': path, 'adoption': ad}
    if path == 'greedy':
        rc = fg.round_circuit(d, c, gp_m)
    elif path == 'search':
        assign = (rz.get('search') or {}).get('assignment')
        if assign is None:
            return {'ok': False, 'reason': 'search path without its assignment'}
        rc = fg.scheduled_rc(fg.search_space(d, c, gp_m), {int(k): int(v) for k, v in assign.items()})
    else:
        return {'ok': False, 'reason': f'unknown realisation path {path}'}
    chk = fg.realisation(d, c, gp_m, rc=rc)
    if not chk['ok'] or chk['digest'] != rz.get('digest'):
        return {'ok': False, 'reason': 'rebuilt round does not reproduce the adopted digest' if chk['ok'] else 'rebuilt round fails its check',
                'digest': chk['digest'], 'adopted_digest': rz.get('digest')}
    return {'ok': True, 'rc': rc, 'digest': chk['digest'], 'path': path}


def adopted_gpad_round(d: int, c: int, gp: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The adopted G_pad round of corner ``c``: the status wrapper of ``tcms_round_circuit`` (ok checked once here;
    digest / path kept for the audit) and its round dict.  The single unwrap point of the generation path and the
    acceptance context.  Not rebuilt: blocked_gpad_round."""
    from cultiv._outer import _four_geometry as fg
    wrapper = tcms_round_circuit(d, c, gp, fg.realise(d, c, gp))
    if not wrapper['ok']:
        raise BlockedPath('blocked_gpad_round', f'adopted G_pad round not rebuilt: {wrapper.get("reason")}')
    return wrapper, _require_round(wrapper['rc'], 'adopted G_pad round')


def _require_round(rc: Any, name: str = 'rc') -> dict[str, Any]:
    """A round dict {'circuit': stim.Circuit, 'i2k': ...} (never a status wrapper {'ok', 'rc', ...}); else TypeError
    (a tool defect, propagated -- never a blocked or failed status)."""
    if not isinstance(rc, dict) or not isinstance(rc.get('circuit'), stim.Circuit) or 'i2k' not in rc:
        kind = 'status wrapper' if isinstance(rc, dict) and 'rc' in rc else type(rc).__name__
        raise TypeError(f'{name}: a round dict with circuit / i2k expected, got a {kind}')
    return rc


def _require_circuit(x: Any, name: str = 'circuit') -> stim.Circuit:
    """A ``stim.Circuit`` (never a round dict or a status wrapper); else TypeError (a tool defect)."""
    if not isinstance(x, stim.Circuit):
        kind = 'status wrapper' if isinstance(x, dict) and 'rc' in x else 'round dict' if isinstance(x, dict) else type(x).__name__
        raise TypeError(f'{name}: a stim.Circuit expected, got a {kind}')
    return x


def primitive_round(code: ci.Code, keys: list, *, ancilla_of=None) -> tuple[stim.Circuit, list]:
    """A memory round of ``code`` by centre-ancilla primitives (R/RX, one CX per layer, M/MX) on the qubit list
    ``keys`` (extended in place by the ancilla keys); returns the circuit and the measured tile per record."""
    k2i = {k: i for i, k in enumerate(keys)}
    circ, recs = stim.Circuit(), []
    for t in code.tiles:
        if t.measure is None:
            continue
        a = _k(t.measure) if ancilla_of is None else ancilla_of(t)
        if a not in k2i:
            k2i[a] = len(keys)
            keys.append(a)
        ai, b = k2i[a], t.basis
        circ.append({'X': 'RX', 'Z': 'R'}[b], [ai])
        circ.append('TICK')
        for q, _ in t.pauli:
            circ.append('CX', [ai, k2i[_k(q)]] if b == 'X' else [k2i[_k(q)], ai])
            circ.append('TICK')
        circ.append({'X': 'MX', 'Z': 'M'}[b], [ai])
        circ.append('TICK')
        recs.append(t)
    return circ, recs


def tcms_program(prefixes: Sequence[dict[str, Any]], merge: dict[str, Any], suffixes: Sequence[dict[str, Any]], *,
                 rounds: int = 15) -> dict[str, Any]:
    """The program as one stitched circuit: the prefixes (actual memory circuits up to the merge start; in-progress
    rounds finished), the merge segment -- strip RX, ``rounds`` copies of the merge round, strip MX -- and the
    suffixes (split restoration / later memory).  ``merge``: {'round': circuit, 'keys', 'strip': [keys]}."""
    seg = stim.Circuit()
    idx = {k: i for i, k in enumerate(merge['keys'])}
    seg.append('RX', [idx[q] for q in merge['strip']])
    seg.append('TICK')
    for _ in range(rounds):
        seg += merge['round']
    seg.append('MX', [idx[q] for q in merge['strip']])
    seg.append('TICK')
    parts = list(prefixes) + [{'name': 'merge', 'circuit': seg, 'keys': list(merge['keys'])}] + list(suffixes)
    st = stitch(parts)
    return {'circuit': st['circuit'], 'stitch': st, 'parts': [p['name'] for p in parts], 'rounds': rounds}


def verify_tcms_program(prog: dict[str, Any], claims: Sequence[dict[str, Any]], spectators: Sequence[tuple[dict, dict]] = (), *,
                        logicals: dict[str, tuple[int, int]] | None = None, input_stabilizers: Sequence[tuple[int, int]] = (),
                        target: str = 'Z_PZ_N') -> dict[str, Any]:
    """Both full-flow paths on the program (fail-closed), every claimed signed flow (beta: the measured target and the
    complementary channel) in the complete span AND valid by the exact backward check, and every spectator's own flow
    space (prefix + suffix) contained in the program's (alpha).  ``claims``: {'name', 'flow': (px, pz, qx, qz, R, s)}
    on the stitched indices; ``spectators``: (prefix part, suffix part) pairs."""
    fs_ = flow_space(prog['circuit'])
    out: dict[str, Any] = {'flow_space': {k: fs_[k] for k in ('status', 'completeness', 'reason')}}
    if fs_['status'] != 'complete':
        return dict(out, ok=False, status='blocked')
    sp = SpanBasis(fs_['flows'], prog['circuit'].num_qubits)
    beta = {c_['name']: sp.member(c_['flow']) == 'signed' and flow_holds(prog['circuit'], c_['flow']) for c_ in claims}
    alpha = {}
    for pre, suf in spectators:
        own = stitch([pre, suf])
        fo = flow_space(own['circuit'])
        ok = fo['status'] == 'complete'
        if ok:
            k2i = prog['stitch']['k2i']
            qm = {own['k2i'][k]: k2i[k] for k in own['k2i']}
            offs = {p['name']: p['rec_offset'] for p in prog['stitch']['parts']}
            n0 = own['parts'][1]['rec_offset']
            for f in fo['flows']:
                r = 0
                for i in range(f[4].bit_length()):
                    if (f[4] >> i) & 1:
                        r |= 1 << (offs[pre['name']] + i if i < n0 else offs[suf['name']] + i - n0)
                g = remap_flow((f[0], f[1], f[2], f[3], 0, f[5]), qm, 0)
                ok &= sp.member((g[0], g[1], g[2], g[3], r, g[5])) == 'signed'
        alpha[pre['name']] = ok
    # review F44: the required contract -- the logical pair(s) and the target are mandatory, and the logical
    # instrument of the program is compared with the ideal one over every nontrivial logical product
    contract = logical_instrument(fs_['flows'], prog['circuit'].num_qubits, logicals, input_stabilizers, target) if logicals else None
    if contract is not None:
        out['logical_instrument'] = contract
    ok = all(beta.values()) and all(alpha.values()) and bool(claims) and contract is not None and contract['ok']
    return dict(out, ok=ok, status='certified' if ok else 'failed', beta=beta, alpha=alpha)


def _proj(vecs: Sequence[int], keep_bits: int, zero_bits: int) -> dict[int, tuple[int, int]]:
    """Echelon pivots of {v & keep : v in span(vecs), v & zero == 0}: eliminate the ``zero_bits`` coordinates first."""
    piv: dict[int, tuple[int, int]] = {}
    rows = []
    zb = zero_bits
    # order the bit priority so that the zero coordinates are eliminated before the kept ones
    for v in vecs:
        rows.append(v)
    # Gaussian elimination on the zero-coordinate part
    elim: dict[int, int] = {}
    rest = []
    for v in rows:
        z = v & zb
        while z:
            b = z.bit_length() - 1
            if b not in elim:
                elim[b] = v
                break
            v ^= elim[b]
            z = v & zb
        if not (v & zb):
            rest.append(v & keep_bits)
    for v in rest:
        while v:
            b = v.bit_length() - 1
            if b not in piv:
                piv[b] = (v, 0)
                break
            v ^= piv[b][0]
    return piv


def logical_instrument(flows: Sequence[tuple], n: int, logicals: dict[str, tuple[int, int]], stabs: Sequence[tuple[int, int]],
                       target: str) -> dict[str, Any]:
    """The logical instrument of a circuit from its complete flow space (Pauli part; signs are judged by the claims):
    a logical product L is MEASURED when some flow L . s -> I xor records exists (s an input stabiliser) and
    TRANSMITTED when some flow L . s -> Q exists with Q nontrivial.  The ideal joint measurement of ``target``
    measures exactly {target} among the 15 nontrivial products of the two logical pairs ('X_P', 'Z_P', 'X_N', 'Z_N')
    and transmits every product commuting with it; anything else (e.g. Z_P and Z_N measured separately, or the
    complementary X_P X_N lost) fails."""
    nm = lambda f: f[0] | (f[1] << n)
    full = [f[0] | (f[1] << n) | (f[2] << 2 * n) | (f[3] << 3 * n) for f in flows]
    in_mask = (1 << 2 * n) - 1
    out_mask = ((1 << 2 * n) - 1) << 2 * n
    meas_piv = _proj(full, in_mask, out_mask)
    any_piv = _proj(full, in_mask, 0)
    st_piv = _proj([s[0] | (s[1] << n) for s in stabs], in_mask, 0)

    def red(piv, v):
        while v:
            b = v.bit_length() - 1
            if b not in piv:
                return v
            v ^= piv[b][0]
        return 0

    def mod_stab(v):
        return red(st_piv, v)
    meas_s = dict(meas_piv)
    for v, _ in st_piv.values():
        r = red(meas_s, v)
        if r:
            meas_s[r.bit_length() - 1] = (r, 0)
    any_s = dict(any_piv)
    for v, _ in st_piv.values():
        r = red(any_s, v)
        if r:
            any_s[r.bit_length() - 1] = (r, 0)
    letters = {'I': (0, 0)}
    xp, zp, xn, zn = (logicals[k] for k in ('X_P', 'Z_P', 'X_N', 'Z_N'))
    vec = lambda a: (a[0] | (a[1] << n))
    lp = {'I': 0, 'X': vec(xp), 'Z': vec(zp), 'Y': vec(xp) ^ vec(zp)}
    ln = {'I': 0, 'X': vec(xn), 'Z': vec(zn), 'Y': vec(xn) ^ vec(zn)}
    measured, transmitted = [], []
    for a in 'IXYZ':
        for b in 'IXYZ':
            if a == b == 'I':
                continue
            v = lp[a] ^ ln[b]
            name = f'{a}_P{b}_N'
            if red(meas_s, v) == 0 and mod_stab(v) != 0:
                measured.append(name)
            elif red(any_s, v) == 0:
                transmitted.append(name)
    sp_x = lambda u, w: _pc(((u & ((1 << n) - 1)) & (w >> n)) ^ ((u >> n) & (w & ((1 << n) - 1)))) & 1
    tv = lp[target[0]] ^ ln[target[3]]
    commuting = [f'{a}_P{b}_N' for a in 'IXYZ' for b in 'IXYZ' if (a, b) != ('I', 'I') and f'{a}_P{b}_N' != target
                 and not sp_x(lp[a] ^ ln[b], tv)]
    del letters, nm
    lost = [x for x in commuting if x not in transmitted and x not in measured]
    ok = measured == [target] and not lost
    return {'ok': ok, 'measured': measured, 'target': target, 'complement_lost': lost,
            'rule': 'exactly the target measured; every product commuting with it transmitted (ideal joint measurement)'}


# ── window correspondence (mechanism ledgers) ──

def one_record_per_instruction(circ: stim.Circuit) -> stim.Circuit:
    """The same circuit with every measurement instruction split to one record per instruction (so one record can
    be flipped alone); MPP products split the same way."""
    out = stim.Circuit()
    for inst in circ.flattened():
        gd = stim.gate_data(inst.name) if inst.name not in _ANNOT else None
        if gd is None or not gd.produces_measurements or inst.name == 'MPAD':
            out.append(inst)
            continue
        tg = inst.targets_copy()
        args = inst.gate_args_copy()
        if inst.name == 'MPP':
            grp, cur, join_next = [], [], False
            for t in tg:
                if t.is_combiner:
                    join_next = True
                    continue
                if cur and not join_next:
                    grp.append(cur)
                    cur = []
                cur.append(t)
                join_next = False
            if cur:
                grp.append(cur)
            for g_ in grp:
                ts = []
                for i, t in enumerate(g_):
                    if i:
                        ts.append(stim.target_combiner())
                    ts.append(t)
                out.append('MPP', ts, args)
        elif inst.name in _PAIR:
            for a, b in zip(tg[::2], tg[1::2]):
                out.append(inst.name, [a, b], args)
        else:
            for t in tg:
                out.append(inst.name, [t], args)
    return out


def _record_groups(inst: stim.CircuitInstruction) -> list[list]:
    """The target group of every record of one measurement instruction, in record order (stim fuses adjacent
    measurement instructions, so a record is addressed through its group, never through its instruction)."""
    tg = inst.targets_copy()
    if inst.name == 'MPP':
        groups, cur, join_next = [], [], False
        for t in tg:
            if t.is_combiner:
                join_next = True
                continue
            if cur and not join_next:
                groups.append(cur)
                cur = []
            cur.append(t)
            join_next = False
        if cur:
            groups.append(cur)
        out = []
        for g_ in groups:
            ts = []
            for i, t in enumerate(g_):
                if i:
                    ts.append(stim.target_combiner())
                ts.append(t)
            out.append(ts)
        return out
    if inst.name in _PAIR:
        return [[a, b] for a, b in zip(tg[::2], tg[1::2])]
    return [[t] for t in tg]


def _with_record_flips(circ: stim.Circuit, flips: Iterable[int]) -> stim.Circuit:
    """The noiseless circuit with each listed record flipped with probability 1 (one group per record re-emitted;
    the other records keep their instruction arguments)."""
    fl = set(flips)
    out, r = stim.Circuit(), 0
    for inst in circ.flattened():
        gd = stim.gate_data(inst.name) if inst.name not in _ANNOT else None
        if gd is not None and gd.produces_measurements and inst.name != 'MPAD':
            for grp in _record_groups(inst):
                out.append(inst.name, grp, [1.0] if r in fl else inst.gate_args_copy())
                r += 1
            continue
        if inst.name == 'MPAD':
            r += len(inst.targets_copy())
        out.append(inst)
    return out


def _with_pauli_at(circ: stim.Circuit, tick: int, qubit: int, p: str) -> stim.Circuit:
    """A probability-1 Pauli on ``qubit`` right after the ``tick``-th TICK (0: before the first TICK)."""
    out, seen, done = stim.Circuit(), 0, False
    for inst in circ.flattened():
        if not done and seen == tick:
            out.append(f'{p}_ERROR', [qubit], 1.0)
            done = True
        out.append(inst)
        if inst.name == 'TICK':
            seen += 1
    if not done and seen == tick:
        out.append(f'{p}_ERROR', [qubit], 1.0)
        done = True
    if not done:
        raise ToolError(f'TICK {tick} outside the circuit')
    return out


def _response(circ: stim.Circuit) -> tuple:
    """Flipped detectors / observables of a circuit with probability-1 errors (relative to the noiseless reference)."""
    import numpy as np
    smp = circ.compile_detector_sampler(seed=0)
    det, obs = smp.sample(1, separate_observables=True)
    return tuple(int(i) for i in np.flatnonzero(det[0])), tuple(int(i) for i in np.flatnonzero(obs[0]))


UNSUPPORTED_NOISE = frozenset({'DEPOLARIZE1', 'DEPOLARIZE2', 'PAULI_CHANNEL_1', 'PAULI_CHANNEL_2', 'E', 'CORRELATED_ERROR',
                               'ELSE_CORRELATED_ERROR', 'HERALDED_ERASE', 'HERALDED_PAULI_CHANNEL_1'})


def _jkey(q):
    return list(q) if isinstance(q, tuple) else q


def extract_window_noise(circ: stim.Circuit, keys: Sequence) -> dict[str, Any]:
    """P33 (P20 complete): one mechanism per noise instruction and target -- X_ERROR / Y_ERROR / Z_ERROR on (slice t,
    qubit key, P, ordinal of that Pauli's instruction in the slice) with the instruction's own probability, a unique
    source each -- and one measurement mechanism per record with a flip probability > 0 (noiseless prep / end / final
    records are no mechanisms; they stay in the structure, detector and observable maps).  Any other noise channel:
    ``blocked_unsupported_noise`` (fail-closed).  The active set of a slice is the union of its noise targets."""
    data, meas, active = [], {}, []
    t, rec, cur, ordinal = 0, 0, set(), {}
    for inst in circ.flattened():
        nm = inst.name
        if nm in ('X_ERROR', 'Y_ERROR', 'Z_ERROR'):
            P, p = nm[0], inst.gate_args_copy()[0]
            o = ordinal.get(P, 0)
            ordinal[P] = o + 1
            for tg in inst.targets_copy():
                q = keys[tg.value]
                data.append({'id': ['data', t, _jkey(q), P, o], 'p': p, 'tick': t, 'qubit': tg.value, 'pauli': P})
                cur.add(q)
        elif nm in UNSUPPORTED_NOISE:
            raise BlockedPath('blocked_unsupported_noise', f'{nm} in the window (only X / Y / Z_ERROR and record flips are mechanisms)')
        elif nm == 'TICK':
            active.append(sorted(map(str, cur)))
            cur, ordinal = set(), {}
            t += 1
        elif nm not in _ANNOT and stim.gate_data(nm).produces_measurements:
            for _ in _targets_meas(inst):
                a = inst.gate_args_copy()
                if a and a[0] > 0:
                    meas[rec] = a[0]
                rec += 1
    mechs = data + [{'id': ['meas', j], 'p': p, 'record': j} for j, p in sorted(meas.items())]
    for i, m in enumerate(mechs):
        m['source'] = i
    return {'mechanisms': mechs, 'active': active, 'n_slices': t}


def _det_record_sets(built: dict[str, Any], rmap: dict | None = None) -> tuple[list[set], list[tuple[int, set]]]:
    """Record sets of the window's detectors (DETECTOR order) and observables (index order), mapped through ``rmap``
    when given (C_map side)."""
    conv = (lambda recs: set(_mapped(recs, rmap))) if rmap is not None else (lambda recs: {i for i in range(recs.bit_length()) if (recs >> i) & 1})
    return [conv(d_['records']) for d_ in built['detectors']], [(k, conv(recs)) for k, recs in sorted(built['observables'].items())]


def _record_response(dets: Sequence[set], obs: Sequence[tuple[int, set]], flips: Iterable[int]) -> tuple:
    f = set(flips)
    return (tuple(i for i, s in enumerate(dets) if len(s & f) % 2), tuple(k for k, s in obs if len(s & f) % 2))


def window_mechanisms(built: dict[str, Any], *, cache=None) -> dict[str, Any]:
    """Ledger W of an approved window: the mechanisms of ``extract_window_noise`` with their responses computed
    exactly in one batch (``batched_responses`` on the noiseless window: data mechanism (t, q, P) at TICK t; a
    measurement mechanism flips the detectors / observables containing its record)."""
    circ = built['circuit']
    keys = list(built['space'].qubits)
    ex = extract_window_noise(circ, keys)
    clean = one_record_per_instruction(circ.without_noise())
    data = [m for m in ex['mechanisms'] if m['id'][0] == 'data']
    man: dict[str, Any] = {}
    resp = batched_responses(clean, [(m['tick'], m['qubit'], m['pauli']) for m in data], cache=cache, manifest_out=man, label='W')
    dets, obs = _det_record_sets(built)
    ledger = []
    di = iter(resp)
    for m in ex['mechanisms']:
        r = next(di) if m['id'][0] == 'data' else _record_response(dets, obs, [m['record']])
        ledger.append({'id': m['id'], 'p': m['p'], 'response': r, 'source': m['source']})
    return {'ledger': ledger, 'mechanisms': ex['mechanisms'], 'active': ex['active'], 'n_slices': ex['n_slices'], 'clean': clean, 'keys': keys,
            'manifests': man}


def injection_response(clean: stim.Circuit, mech: dict[str, Any], *, tick_offset: int = 1) -> tuple:
    """The independent path: one probability-1 injection into the noiseless circuit (data: after TICK number
    tick + ``tick_offset``; measurement: the record flipped)."""
    if mech['id'][0] == 'data':
        return _response(_with_pauli_at(clean, mech['tick'] + tick_offset, mech['qubit'], mech['pauli']))
    return _response(_with_record_flips(clean, mech.get('records', [mech.get('record')])))


# ── batched exact responses (P34) and the content-addressed cache / ledger store (P37) ──

CHUNK_TARGETS = 256


def window_store_root():
    from cultiv._outer import REPO_ROOT
    return REPO_ROOT / 'code' / '.outer_locks' / 'tcms_window'


def window_fingerprint() -> dict[str, Any]:
    """The computation-dependency fingerprint of the window responses / ledgers: the snapshot closure fingerprint of
    the four_interface kind (``_provenance.V2Store().kind_fp('four_interface')`` = ``_snapshot.kind_fingerprint`` over
    ``KIND_ENTRIES['four_interface']``, library versions included).  Outside a snapshot process there is none: the
    disk cache is disabled and no stored certificate is made."""
    from cultiv._outer import _provenance as pv
    try:
        return {'fingerprint': pv.V2Store().kind_fp('four_interface'), 'cache': 'snapshot'}
    except pv.ProvenanceError:
        return {'fingerprint': None, 'cache': 'disabled_no_snapshot'}


COMPUTE_FUNCTIONS = ('extract_window_noise', 'batched_responses', 'chunk_responses', 'window_mechanisms', 'window_correspondence')


def fingerprint_scope_problems(snap=None) -> list[str]:
    """P37: the closure behind the fingerprint contains the defining module of every response function and stim /
    numpy; otherwise ``blocked_fingerprint_scope``."""
    import sys
    from cultiv._outer import _provenance as pv
    from cultiv._outer import _snapshot
    from cultiv._outer import _snapshot_bootstrap as sb
    from pathlib import Path
    if snap is None:
        act = sb.active()
        if act is None:
            return ['no snapshot (fingerprint scope not checkable)']
        snap = Path(act['dir'])
    files, ext = _snapshot.closure(Path(snap), pv.KIND_ENTRIES['four_interface'])
    probs = []
    for fn in COMPUTE_FUNCTIONS:
        mod = sys.modules[globals()[fn].__module__]
        rel = 'cultiv/' + Path(mod.__file__).as_posix().split('/cultiv/')[-1]
        if rel not in files:
            probs.append(f'{fn}: module file {rel} outside the fingerprint closure')
    for lib in ('stim', 'numpy'):
        if lib not in ext:
            probs.append(f'{lib} not among the closure external modules')
    return probs


class WindowCache:
    """Content-addressed, write-once store of response chunks and final ledgers (``root``/chunks, ``root``/ledgers).
    ``fingerprint`` None: disabled (nothing read or written)."""

    def __init__(self, fingerprint: str | None, root=None):
        from pathlib import Path
        self.fp = fingerprint
        self.root = Path(root) if root is not None else window_store_root()
        self.reused, self.written = 0, 0

    @property
    def enabled(self) -> bool:
        return self.fp is not None

    def _write_once(self, path, data: bytes) -> None:
        """P41: atomic write-once -- an exclusive own temporary file (pid + uuid, O_CREAT | O_EXCL), fsync, published
        by ``os.link`` (fails atomically when the name exists); an existing name with other bytes is a conflict and
        the original is kept; only the own temporary file is removed; the directory is fsynced.  No hard links:
        ``blocked_ledger_store`` (never a fallback to replace)."""
        import os
        import uuid
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f'.{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp')
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view):]
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            os.link(tmp, path)
            self.written += 1
        except FileExistsError:
            if path.read_bytes() != data:
                raise BlockedPath('blocked_ledger_conflict', f'{path.name}: existing content differs (never overwritten)')
        except OSError as ex:
            raise BlockedPath('blocked_ledger_store', f'hard-link publication unavailable ({type(ex).__name__})')
        finally:
            os.unlink(tmp)
            dfd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)

    def required_chunks(self, circ: stim.Circuit, ticks: Sequence[int], chunk: int = 256) -> list[dict[str, Any]]:
        """P40: the required chunk specification, independent of any stored file: every detector / observable target
        of the circuit, split deterministically, each chunk with its targets and identity."""
        names = [f'D{i}' for i in range(circ.num_detectors)] + [f'L{k}' for k in range(circ.num_observables)]
        text = str(circ)
        return [{'index': i // chunk, 'targets': names[i:i + chunk], 'identity': self.chunk_identity(text, names[i:i + chunk], ticks)}
                for i in range(0, len(names), chunk)]

    def put_manifest(self, circ: stim.Circuit, ticks: Sequence[int], chunk: int, rows: Sequence[dict[str, Any]]) -> str:
        doc = {'circuit': ci._sha(str(circ)), 'fingerprint': self.fp, 'stim': stim.__version__, 'ticks': list(ticks), 'chunk': chunk,
               'chunks': list(rows)}
        ident = ci._sha(json.dumps(doc, sort_keys=True))
        if self.enabled:
            self._write_once(self.root / 'manifests' / f'{ident}.json', (json.dumps(dict(doc, identity=ident), sort_keys=True) + '\n').encode())
        return ident

    def verify_manifest(self, ident: str, required: Sequence[dict[str, Any]]) -> list[str]:
        """P40 certification mode (no recomputation): the stored manifest exists and re-hashes to its identity, lists
        exactly the required chunks (targets, identities), and every listed chunk file exists with its identity and
        data sha256."""
        p = self.root / 'manifests' / f'{ident}.json'
        if not p.exists():
            return ['incomplete_manifest: manifest file missing']
        try:
            doc = json.loads(p.read_text())
            body = {k: v for k, v in doc.items() if k != 'identity'}
            probs = [] if ci._sha(json.dumps(body, sort_keys=True)) == ident == doc.get('identity') else ['blocked_ledger_conflict: manifest tampered']
            got = [(r['index'], r['targets'], r['identity']) for r in doc['chunks']]
            if got != [(r['index'], r['targets'], r['identity']) for r in required]:
                probs.append('incomplete_manifest: chunk list differs from the required specification (missing / duplicate / range)')
            for r in doc['chunks']:
                cp = self.root / 'chunks' / f'{r["identity"]}.json'
                if not cp.exists():
                    probs.append(f'incomplete_manifest: chunk {r["index"]} missing')
                    continue
                obj = json.loads(cp.read_text())
                if obj.get('identity') != r['identity'] or ci._sha(json.dumps(obj.get('data'), sort_keys=True)) != obj.get('data_sha256') \
                        or obj.get('data_sha256') != r['data_sha256']:
                    probs.append(f'blocked_ledger_conflict: chunk {r["index"]} identity / data sha differs')
            return probs
        except (ValueError, KeyError, TypeError) as ex:
            return [f'incomplete_manifest: malformed ({type(ex).__name__})']

    def chunk_identity(self, circ_text: str, targets: Sequence[str], ticks: Sequence[int]) -> str:
        return ci._sha(json.dumps({'circuit': ci._sha(circ_text), 'fingerprint': self.fp, 'stim': stim.__version__,
                                   'targets': list(targets), 'ticks': list(ticks)}, sort_keys=True))

    def get_chunk(self, ident: str):
        if not self.enabled:
            return None
        p = self.root / 'chunks' / f'{ident}.json'
        if not p.exists():
            return None
        obj = json.loads(p.read_text())
        if obj.get('identity') != ident or ci._sha(json.dumps(obj.get('data'), sort_keys=True)) != obj.get('data_sha256'):
            raise BlockedPath('blocked_ledger_conflict', f'chunk {ident[:12]} tampered')
        self.reused += 1
        return obj['data']

    def put_chunk(self, ident: str, data) -> None:
        if self.enabled:
            body = {'identity': ident, 'data': data, 'data_sha256': ci._sha(json.dumps(data, sort_keys=True))}
            self._write_once(self.root / 'chunks' / f'{ident}.json', (json.dumps(body, sort_keys=True) + '\n').encode())

    def put_ledger(self, ident: str, doc: dict[str, Any]) -> dict[str, Any]:
        import gzip
        raw = gzip.compress((json.dumps(doc, sort_keys=True, default=str) + '\n').encode(), mtime=0)
        p = self.root / 'ledgers' / f'{ident}.json.gz'
        self._write_once(p, raw)
        return {'ledger_identity': ident, 'ledger_path': str(p), 'ledger_sha256': __import__('hashlib').sha256(raw).hexdigest()}


def chunk_responses(circ: stim.Circuit, targets: Sequence, ticks: Sequence[int]) -> dict[str, list]:
    """Sensitivity of each detector / observable target at each tick (``detecting_regions``), sparse: {target name:
    [[tick, qubit, letter 1..3], ...]}."""
    regs = circ.detecting_regions(targets=list(targets), ticks=list(ticks))
    out: dict[str, list] = {}
    for tgt, by_tick in regs.items():
        rows = []
        for tk, ps in sorted(by_tick.items()):
            try:
                idx = ps.pauli_indices()
            except AttributeError:                                  # older stim: dense scan
                idx = [q for q in range(len(ps)) if ps[q]]
            rows += [[int(tk), int(q), int(ps[q])] for q in idx]
        out[str(tgt)] = rows
    return out


def batched_responses(circ: stim.Circuit, locs: Sequence[tuple[int, int, str]], *, cache: WindowCache | None = None,
                      chunk: int = CHUNK_TARGETS, manifest_out: dict | None = None, label: str = 'responses') -> list[tuple]:
    """P34 / P40 (generation mode): the exact response of every data mechanism (tick, qubit, Pauli) at once: the
    detectors / observables whose detecting region at that tick anticommutes with the Pauli on that qubit; computed
    over the REQUIRED chunk specification (``required_chunks``), each chunk cached by its identity, then the manifest
    (every chunk's identity and data sha256) is fixed; its identity goes to ``manifest_out[label]``."""
    if not locs:
        if manifest_out is not None:
            manifest_out[label] = None
        return []
    cache = cache if cache is not None else WindowCache(None)
    ticks = sorted({int(t) for t, _, _ in locs})
    spec = cache.required_chunks(circ, ticks, chunk)
    sens: dict[tuple[int, int], list] = {}
    rows_m = []
    n_reused = n_computed = 0
    _progress_every(f'batched:{label}', 0, len(spec), reused=0, computed=0)
    for ci_, ch in enumerate(spec):
        part = [stim.DemTarget(n) for n in ch['targets']]
        data = cache.get_chunk(ch['identity'])
        if data is None:
            data = chunk_responses(circ, part, ticks)
            cache.put_chunk(ch['identity'], data)
            n_computed += 1
        else:
            n_reused += 1
        _progress_every(f'batched:{label}', ci_ + 1, len(spec), reused=n_reused, computed=n_computed)
        rows_m.append(dict(ch, data_sha256=ci._sha(json.dumps(data, sort_keys=True))))
        for name, rows in data.items():
            for tk, q, s in rows:
                sens.setdefault((tk, q), []).append((name, s))
    mid = cache.put_manifest(circ, ticks, chunk, rows_m)
    if manifest_out is not None:
        manifest_out[label] = {'identity': mid, 'ticks': ticks, 'chunk': chunk}
    letter = {'X': 1, 'Y': 2, 'Z': 3}
    out = []
    for t, q, P in locs:
        hit = [name for name, s in sens.get((int(t), int(q)), []) if s != letter[P]]
        dets = sorted(int(n[1:]) for n in hit if n.startswith('D'))
        obs = sorted(int(n[1:]) for n in hit if n.startswith('L'))
        out.append((tuple(dets), tuple(obs)))
    return out


def solve_fj(rows: Sequence[int], j: int, n_raw: int, *, max_kernel: int = 18) -> dict[str, Any]:
    """F_j: raw records with parity(rows[i] & F) = [i == j] for every window record i; minimum weight, ties broken
    lexicographically (sorted record list); exhaustive over the kernel when its dimension is at most ``max_kernel``."""
    rhs = 1 << j
    x0 = solve_gf2(rows, rhs, n_raw)
    if x0 is None:
        return {'status': 'no_solution'}
    kern = ci.gf2_nullspace(rows, n_raw)
    if len(kern) > max_kernel:
        return {'status': 'unresolved', 'reason': f'kernel dimension {len(kern)} > {max_kernel}'}
    best = None
    for m in range(1 << len(kern)):
        x = x0
        for i in range(len(kern)):
            if (m >> i) & 1:
                x ^= kern[i]
        key = (_pc(x), [i for i in range(n_raw) if (x >> i) & 1])
        if best is None or key < best:
            best = key
    return {'status': 'ok', 'records': best[1], 'weight': best[0]}


# plan-33 rev 31-33 §4: the factorised exact F_j solver (False: the original ``solve_fj`` per j; switched only after
# the operator's equivalence checks and an independent review)
FJ_SOLVER = False


class FjSolver:
    """§4 the same F_j as ``solve_fj`` for every j of one row system, factorised: the elimination (pivot rows with the
    combination of original rows they carry, the dependent rows' combinations) and the kernel
    (``ci.gf2_nullspace``, the same function) are computed ONCE.  Per j: no_solution when a dependent combination
    contains row j (checked before the kernel bound, as in ``solve_fj``); unresolved above ``max_kernel`` (same
    reason text); else the minimum of (weight, sorted record list) over the whole coset x0 + span(K) -- a total
    order, so the result does not depend on the particular solution x0.  Compressed coordinates in and out."""

    def __init__(self, rows: Sequence[int], n: int, *, max_kernel: int = 18):
        self.n, self.max_kernel = n, max_kernel
        piv: list[list[int]] = []                         # [column, row, combination]
        dep = 0                                           # union bit test: OR of the dependent combinations
        self.dependent: list[int] = []
        for i, r in enumerate(rows):
            comb = 1 << i
            for col, pr, pc in piv:
                if (r >> col) & 1:
                    r ^= pr
                    comb ^= pc
            if not r:
                self.dependent.append(comb)
                dep |= comb
                continue
            col = r.bit_length() - 1
            for p in piv:
                if (p[1] >> col) & 1:
                    p[1] ^= r
                    p[2] ^= comb
            piv.append([col, r, comb])
        self.pivots = [tuple(p) for p in piv]
        self.kernel = ci.gf2_nullspace(rows, n)

    def solve(self, j: int) -> dict[str, Any]:
        if any((c >> j) & 1 for c in self.dependent):
            return {'status': 'no_solution'}
        x0 = 0
        for col, _, comb in self.pivots:
            if (comb >> j) & 1:
                x0 |= 1 << col
        k = len(self.kernel)
        if k > self.max_kernel:
            return {'status': 'unresolved', 'reason': f'kernel dimension {k} > {self.max_kernel}'}
        best_w, best_l, x = None, None, x0
        for m in range(1 << k):
            if m:
                x ^= self.kernel[(m & -m).bit_length() - 1]      # Gray code: one kernel vector per step
            w = _pc(x)
            if best_w is not None and w > best_w:
                continue
            lst = [i for i in range(self.n) if (x >> i) & 1]
            if best_w is None or (w, lst) < (best_w, best_l):
                best_w, best_l = w, lst
        return {'status': 'ok', 'records': best_l, 'weight': best_w}


class FjSolverWalsh:
    """plan-33 rev 85-86 §30.19: the SAME F_j as ``solve_fj`` / ``FjSolver`` (minimum of (weight, sorted record list)
    over the coset x0 + span(K)), computed exactly without walking the coset.  The elimination and the kernel
    (``ci.gf2_nullspace``) are computed once, as in ``FjSolver``; U = the union of the kernel supports, each U
    coordinate c with its kernel signature v_c.  Outside U every coset member equals x0.  On U, with f(v) = n0_v - n1_v
    (coordinates of signature v where x0 is 0 / 1), weight_U(m) = n1 + (sum f - WHT(f)(m)) / 2 for every coefficient
    vector m at once (integer Walsh-Hadamard transform).  Among the minimum-weight m, the lexicographically smallest
    sorted list keeps, coordinate by ascending coordinate, the candidates holding 1 wherever they disagree (two lists of
    equal size first differ at the least element of their symmetric difference); distinct m give distinct vectors on
    U, so one remains.  no_solution (a dependent combination holding j) is decided before the kernel bound;
    above ``max_kernel`` the same unresolved dict; compressed coordinates in and out.  Used only where a caller passes
    it (``window_correspondence(fj_solver=...)``); the production default is unchanged."""

    def __init__(self, rows: Sequence[int], n: int, *, max_kernel: int = 18):
        self.n, self.max_kernel = n, max_kernel
        piv: list[list[int]] = []
        self.dependent: list[int] = []
        for i, r in enumerate(rows):
            comb = 1 << i
            for col, pr, pc in piv:
                if (r >> col) & 1:
                    r ^= pr
                    comb ^= pc
            if not r:
                self.dependent.append(comb)
                continue
            col = r.bit_length() - 1
            for p in piv:
                if (p[1] >> col) & 1:
                    p[1] ^= r
                    p[2] ^= comb
            piv.append([col, r, comb])
        self.pivots = [tuple(p) for p in piv]
        self.kernel = ci.gf2_nullspace(rows, n)
        U = 0
        for v in self.kernel:
            U |= v
        self.U = U
        self.ucols = [c for c in range(n) if (U >> c) & 1]
        k = len(self.kernel)
        self.sig = [sum(((self.kernel[i] >> c) & 1) << i for i in range(k)) for c in self.ucols]
        self.last_ties: dict[int, int] = {}

    def _tie_choose(self, T, x0: int):
        """the lexicographic choice among the minimum-weight coefficient vectors T (an int64 array)"""
        import numpy as np
        k = len(self.kernel)
        par = np.zeros(1 << k, dtype=np.uint8)
        for b in range(k):
            par[1 << b: 1 << (b + 1)] = par[: 1 << b] ^ 1
        for c, v in zip(self.ucols, self.sig):
            if len(T) == 1:
                break
            xc = par[T & v] ^ ((x0 >> c) & 1)
            ones = T[xc == 1]
            if 0 < len(ones) < len(T):
                T = ones
        return int(T[0])

    def solve(self, j: int) -> dict[str, Any]:
        import numpy as np
        if any((c >> j) & 1 for c in self.dependent):
            return {'status': 'no_solution'}
        x0 = 0
        for col, _, comb in self.pivots:
            if (comb >> j) & 1:
                x0 |= 1 << col
        k = len(self.kernel)
        if k > self.max_kernel:
            return {'status': 'unresolved', 'reason': f'kernel dimension {k} > {self.max_kernel}'}
        if not k:
            self.last_ties[j] = 1
            return {'status': 'ok', 'records': [i for i in range(self.n) if (x0 >> i) & 1], 'weight': _pc(x0)}
        size = 1 << k
        f = np.zeros(size, dtype=np.int64)
        n1 = 0
        for c, v in zip(self.ucols, self.sig):
            if (x0 >> c) & 1:
                f[v] -= 1
                n1 += 1
            else:
                f[v] += 1
        a, h = f.copy(), 1
        while h < size:                                           # in-place integer Walsh-Hadamard transform
            a = a.reshape(-1, 2, h)
            x_, y_ = a[:, 0, :].copy(), a[:, 1, :].copy()
            a[:, 0, :] = x_ + y_
            a[:, 1, :] = x_ - y_
            a = a.reshape(size)
            h <<= 1
        W = n1 + (int(f.sum()) - a) // 2
        wmin = int(W.min())
        T = np.nonzero(W == wmin)[0].astype(np.int64)
        self.last_ties[j] = int(len(T))
        m = self._tie_choose(T, x0)
        x = x0
        for i in range(k):
            if (m >> i) & 1:
                x ^= self.kernel[i]
        if _pc(x) != _pc(x0 & ~self.U) + wmin:
            raise ValueError('FjSolverWalsh: the transform weight differs from the vector weight')
        return {'status': 'ok', 'records': [i for i in range(self.n) if (x >> i) & 1], 'weight': _pc(x)}


def fj_system(built: dict[str, Any], gate: stim.Circuit, gmap: dict[str, Any], *, ledger_w: dict | None = None,
              gclean: stim.Circuit | None = None) -> dict[str, Any]:
    """§3″ the F_j row system of a window certificate, exactly the former inline construction of
    ``window_correspondence``: ``cols`` = the sorted raw records appearing in the record map (collected BEFORE the
    xor, so a cancelling record stays a zero column), ``rows[i]`` = the xor of window record i's raw records in the
    compressed coordinates (i < ``n_records``; signs never enter), ``n_solver_cols`` = len(cols) (the solver / kernel
    dimension), ``n_raw_records`` (report only), ``js`` = the measurement mechanisms of the window ledger in order,
    ``digest`` binding all of them."""
    lw = ledger_w or window_mechanisms(built)
    gc = gclean if gclean is not None else one_record_per_instruction(gate.without_noise())
    rmap = gmap['record_map']
    cols = sorted({r for rs, _ in rmap.values() for r in rs})
    cidx = {r: i for i, r in enumerate(cols)}
    rows = []
    for i in range(built['n_records']):
        rs, _ = rmap.get(i, ([], 0))
        v = 0
        for r in rs:
            v ^= 1 << cidx[r]
        rows.append(v)
    js = [e['id'][1] for e in lw['ledger'] if e['id'][0] != 'data']
    out = {'rows': rows, 'cols': cols, 'n_solver_cols': len(cols), 'n_raw_records': gc.num_measurements, 'js': js}
    out['digest'] = fj_system_digest(out)
    return out


def fj_system_digest(s: dict[str, Any]) -> str:
    return ci._sha(json.dumps({'rows': [str(r) for r in s['rows']], 'cols': list(s['cols']), 'n_solver_cols': s['n_solver_cols'],
                               'n_raw_records': s['n_raw_records'], 'js': list(s['js'])}, sort_keys=True))


def fj_to_records(sol: dict[str, Any], cols: Sequence[int]) -> dict[str, Any]:
    """The single restoration of a solver result to raw record coordinates (``cols[i]``), only for status ok; any
    other status / reason passes unchanged.  (``fj_override`` is already raw and never passes here.)"""
    if sol.get('status') != 'ok':
        return sol
    return dict(sol, records=[cols[i] for i in sol['records']])


def window_correspondence(built: dict[str, Any], gate: stim.Circuit, gmap: dict[str, Any], *, ledger_w: dict | None = None,
                          tamper: dict | None = None, verify: str = 'all', cache: 'WindowCache | None' = None,
                          merge_rounds: int | None = None, max_kernel: int = 18, fj_solver=None) -> dict[str, Any]:
    """§A3 window correspondence of the approved window ``built`` and the noiseless gate circuit ``gate`` (qubit keys
    ``gmap['keys']``), with the declared map: 'tick_of_slice' (gate TICK after which slice t's data errors act),
    'record_map' {window record j: (raw records, sign)}, 'data_keys' (gate data qubits), 'segments' [(raw start, raw
    end) per window boundary].  ``tamper`` (negative controls only): {'p_scale', 'duplicate', 'fj_override',
    'merge_sources'} applied to C_map.  Result: structure (a)-(c), the 1:1 ledger comparison (the G2 condition) and the
    raw-flip diagnostic (never a G2 condition)."""
    tamper = tamper or {}
    lw = ledger_w or window_mechanisms(built, cache=cache)
    gclean = one_record_per_instruction(gate.without_noise())
    gk2i = {k: i for i, k in enumerate(gmap['keys'])}
    nw_rec = built['n_records']
    n_raw = gclean.num_measurements
    rmap = gmap['record_map']
    probs: list[str] = []
    # (a) time boundaries
    ticks = gmap['tick_of_slice']
    a_ok = len(ticks) == lw['n_slices'] and all(x < y for x, y in zip(ticks, ticks[1:])) and \
        len(gmap['segments']) == len(built['boundaries'])
    if a_ok:
        for b, (lo, hi) in zip(built['boundaries'], gmap['segments']):
            for j in range(*b['records']):
                if any(not (lo <= r < hi) for r in rmap.get(j, ([], 0))[0]):
                    a_ok = False
    if not a_ok:
        probs.append('(a) time boundaries / round segments do not correspond')
    # (b) active sets: live gate data (reset, not destructively measured) at each slice tick
    live, seen, act_g = set(), 0, []
    data_keys = set(map(_k, gmap['data_keys']))
    inv = {i: k for k, i in gk2i.items()}
    for inst in gclean.flattened():
        if inst.name == 'TICK':
            seen += 1
            while len(act_g) < len(ticks) and ticks[len(act_g)] == seen:
                act_g.append(sorted(map(str, live)))
            continue
        if inst.name in ('R', 'RX', 'RY', 'RZ'):
            live |= {inv[t.value] for t in inst.targets_copy() if inv[t.value] in data_keys}
        elif inst.name in ('M', 'MX', 'MY', 'MZ', 'MR', 'MRX', 'MRY', 'MRZ'):
            if inst.name.startswith('MR'):
                continue
            live -= {inv[t.value] for t in inst.targets_copy()}
    b_ok = act_g == lw['active']
    if not b_ok:
        probs.append('(b) active data sets differ')
    # (c) signed record map against the deterministic relations of the window (detectors and observables)
    c_bad = 0
    w_clean = lw['clean']
    rels = [d_['records'] for d_ in built['detectors']] + list(built['observables'].values())
    _progress_every('window:relations', 0, len(rels))
    for ri, recs in enumerate(rels):
        if ri:
            _progress_every('window:relations', ri, len(rels), c_bad=c_bad)
        wr = [i for i in range(recs.bit_length()) if (recs >> i) & 1]
        wv = _det_value(w_clean, wr)
        graw, sgn = 0, 0
        for j in wr:
            rs, s = rmap.get(j, ([], 0))
            for r in rs:
                graw ^= 1 << r
            sgn ^= s
        gv = _det_value(gclean, [i for i in range(graw.bit_length()) if (graw >> i) & 1])
        if wv is None or gv is None or (gv ^ sgn) != wv:
            c_bad += 1
    if c_bad:
        probs.append(f'(c) {c_bad} deterministic relations not reproduced by the signed record map')
    # mapped detectors / observables on the gate circuit
    gmapped = gclean.copy()
    for d_ in built['detectors']:
        gmapped.append('DETECTOR', [stim.target_rec(r - n_raw) for r in _mapped(d_['records'], rmap)])
    for k, recs in sorted(built['observables'].items()):
        gmapped.append('OBSERVABLE_INCLUDE', [stim.target_rec(r - n_raw) for r in _mapped(recs, rmap)], k)
    if rels:
        _progress_every('window:relations', len(rels), len(rels), c_bad=c_bad)
    # ③ C_map ledger
    # F_j on the mapped raw columns only: a raw record outside every row never lowers the weight of a solution, so
    # the minimum-weight / lexicographic F_j is unchanged and the kernel is that of the mapped columns (§3″
    # ``fj_system``: compressed coordinates; ``fj_to_records`` restores once; ``fj_override`` is raw)
    fsys = fj_system(built, gate, gmap, ledger_w=lw, gclean=gclean)
    rows, cols = fsys['rows'], fsys['cols']
    if fj_solver is not None:                                     # rev 85-86 §30.19: an explicit solver class (callers only)
        solver = fj_solver(rows, fsys['n_solver_cols'], max_kernel=max_kernel)
    else:
        solver = FjSolver(rows, fsys['n_solver_cols'], max_kernel=max_kernel) if FJ_SOLVER else None
    n_js, done_js, n_status = len(fsys['js']), 0, {}
    _progress('window:fj_start', n_js=n_js, n_solver_cols=fsys['n_solver_cols'], n_rows=len(rows),
              solver=type(solver).__name__ if solver is not None else 'solve_fj')
    _progress_every('window:fj', 0, n_js)
    cmap, fj = [], {}
    gdets, gobs = _det_record_sets(built, rmap)
    n_ticks_g = _count_ticks(gmapped)
    locs, slots = [], []
    for e in lw['ledger']:
        if e['id'][0] == 'data':
            t, q, P = e['id'][1], e['id'][2], e['id'][3]
            qk = _k(tuple(q)) if isinstance(q, list) else q
            if qk not in gk2i:
                probs.append(f'data mechanism on {q}: qubit absent from the gate circuit')
                continue
            if t >= len(ticks) or not 1 <= ticks[t] <= n_ticks_g:
                probs.append(f'data mechanism at slice {t}: no gate TICK')
                continue
            # the same Pauli right after TICK number ticks[t] of the gate circuit (0-indexed TICK ticks[t] - 1)
            locs.append((ticks[t] - 1, gk2i[qk], P))
            slots.append(len(cmap))
            cmap.append({'id': e['id'], 'p': e['p'], 'response': None, 'source': len(cmap), 'tick': ticks[t] - 1, 'qubit': gk2i[qk], 'pauli': P})
        else:
            j = e['id'][1]
            if j in (tamper.get('fj_override') or {}):
                sol = {'status': 'ok', 'records': tamper['fj_override'][j]}
            else:
                sol = solver.solve(j) if solver is not None else solve_fj(rows, j, fsys['n_solver_cols'], max_kernel=max_kernel)
                sol = fj_to_records(sol, cols)
            fj[j] = sol
            done_js += 1
            n_status[sol['status']] = n_status.get(sol['status'], 0) + 1
            _progress_every('window:fj', done_js, n_js, n_status=dict(n_status))
            if sol['status'] != 'ok':
                probs.append(f'measurement mechanism {j}: F_j {sol["status"]} (correspondence fails, G2 pending)')
                continue
            cmap.append({'id': e['id'], 'p': e['p'], 'response': _record_response(gdets, gobs, sol['records']),
                         'source': len(cmap), 'F_j': sol['records'], 'records': sol['records']})
    man_c: dict[str, Any] = {}
    try:
        for i, r in zip(slots, batched_responses(gmapped, locs, cache=cache, manifest_out=man_c, label='C_map')):
            cmap[i]['response'] = r
    except ValueError as ex:
        # stim refuses detecting regions of a non-deterministic mapped detector: the map is wrong (never a pass)
        probs.append(f'mapped detectors / observables not deterministic on the gate circuit ({str(ex).splitlines()[0][:80]})')
    _progress('window:cmap_responses_done', n_data_mechanisms=len(locs), manifest=bool(man_c.get('C_map')))
    # P34 independent comparison: the batched responses against one injection per mechanism (all mechanisms on
    # small windows, a deterministic sample on large ones); any mismatch blocks the window tool
    tool = independent_response_check(lw, cmap, gmapped, verify=verify, round_of=measurement_rounds(built))
    _progress('window:independent_check_done', mismatches=tool.get('mismatches'), missing=tool.get('missing'))
    if tool['mismatches']:
        probs.append(f'blocked_window_tool: {tool["mismatches"]} batched / injected responses differ')
    if tamper.get('p_scale'):
        cmap[0]['p'] = cmap[0]['p'] * tamper['p_scale']
    if tamper.get('duplicate'):
        cmap.append(dict(cmap[0], source=len(cmap)))
    if tamper.get('merge_sources'):
        cmap[1]['source'] = cmap[0]['source']
    # ④ ledger comparison
    lc = compare_ledgers(lw['ledger'], cmap)
    probs += lc['problems']
    # ⑤ raw single-record flip diagnostic (never a G2 condition)
    diag = {}
    for j, (rs, _) in sorted(rmap.items()):
        if len(rs) > 1 and len(diag) < 32:
            diag[str(j)] = {str(r): _record_response(gdets, gobs, [r]) for r in rs}
    ok = not probs
    full = lambda led: [{'id': e['id'], 'p': e['p'], 'response': [list(x) for x in (e['response'] or ((), ()))], 'source': e['source'],
                         **({'F_j': e['F_j']} if 'F_j' in e else {})} for e in led]
    # review F48: the complete ledgers, the record map and the circuit digests are kept for independent re-verification
    out = {'ok': ok, 'status': 'certified' if ok else ('blocked_window_tool' if tool['mismatches'] else 'failed'), 'problems': probs,
           'structure': {'a': a_ok, 'b': b_ok, 'c_bad': c_bad},
           'ledger_w': len(lw['ledger']), 'ledger_cmap': len(cmap), 'ledger': lc, 'F_j': fj, 'raw_flip_diagnostic': diag,
           'independent_check': tool, 'ledger_w_full': full(lw['ledger']), 'ledger_cmap_full': full(cmap),
           'record_map': {str(j): [list(rs), s] for j, (rs, s) in sorted(rmap.items())}, 'tick_of_slice': list(ticks),
           'data_keys': [_jkey(q) for q in gmap['data_keys']],
           'window_digest': ci._sha(str(lw['clean'])), 'gate_digest': ci._sha(str(gclean)), 'merge_rounds': merge_rounds,
           'labels': {'distance': 'phenomenological window distance mapped to this circuit (never a gate-level physical distance)',
                      'cmap': 'comparison object only (never the production noise model, never a physical certificate)',
                      'diagnostic': 'raw single-record flips: diagnostic only, not a G2 condition'}}
    # P37: the complete ledger, content-addressed and written once (only with a snapshot fingerprint)
    store = cache if cache is not None else WindowCache(None)
    out['cache'] = 'disabled_no_snapshot' if store.fp is None else ('snapshot' if not str(store.fp).startswith('injected:') else 'injected')
    out['w_keys'] = [_jkey(q) for q in built['space'].qubits]
    out['manifests'] = {'W': (lw.get('manifests') or {}).get('W'), 'C_map': man_c.get('C_map')}
    out['fingerprint'] = store.fp
    out['record_map_digest'] = ci._sha(json.dumps(out['record_map'], sort_keys=True))
    out['producers'] = gmap.get('producers') or {}
    if fj_solver is not None:
        import inspect
        out['fj_solver'] = {'name': fj_solver.__name__, 'source_digest': ci._sha(inspect.getsource(fj_solver))}
    doc = ledger_document(built['circuit'], gate, out, store.fp)
    out['ledger_identity'] = doc['identity']
    if store.enabled:
        out.update(store.put_ledger(doc['identity'], doc))
    return out


def ledger_document(w_noisy: stim.Circuit, gate: stim.Circuit, cert: dict[str, Any], fingerprint: str | None) -> dict[str, Any]:
    """The stored ledger: the noisy W text, the C_cmp text, both full ledgers, the maps, F_j and the input
    fingerprints; its identity is the sha256 of exactly these items."""
    body = {'w_noisy': str(w_noisy), 'gate': str(gate), 'ledger_w_full': cert['ledger_w_full'], 'ledger_cmap_full': cert['ledger_cmap_full'],
            'record_map': cert['record_map'], 'tick_of_slice': cert['tick_of_slice'], 'data_keys': cert.get('data_keys'), 'w_keys': cert.get('w_keys'),
            'F_j': json.loads(json.dumps(cert['F_j'], default=str)), 'manifests': cert.get('manifests'), 'producers': cert.get('producers'),
            'inputs': {'window_digest': cert['window_digest'], 'gate_digest': cert['gate_digest'], 'fingerprint': fingerprint,
                       'merge_rounds': cert.get('merge_rounds'), 'stim': stim.__version__}}
    return dict(body, identity=ci._sha(json.dumps(body, sort_keys=True, default=str)))


def measurement_rounds(built: dict[str, Any]) -> dict[int, str]:
    """Window record -> its body round (item label and stage index from ``recmeta``), for the measured records."""
    out = {}
    for m in built.get('recmeta') or []:
        if m.get('phase') == 'body':
            out[m['record']] = m['label'].rsplit(':', 1)[0]
    return out


def independent_response_check(lw: dict[str, Any], cmap: Sequence[dict[str, Any]], gmapped: stim.Circuit, *, verify: str = 'all',
                               sample: int = 512, round_of: dict[int, str] | None = None) -> dict[str, Any]:
    """P34 / P43: batched responses vs one injection per mechanism, on W and on C_map, over ONE required id set.
    'all': every mechanism; 'sample': every data mechanism of the first / middle / last slice, EVERY measurement
    mechanism of the first and the last measured round (``round_of``), and ``sample`` more chosen with seed 0.  A
    required id without its mechanism or response is 'missing' (never skipped as a pass)."""
    import random
    if verify is None:
        return {'mode': None, 'expected': 0, 'checked': 0, 'missing': 0, 'mismatches': 0}
    led = lw['ledger']
    ids = [json.dumps(e['id']) for e in led]
    if verify == 'all':
        req = set(ids)
    else:
        data = [e['id'] for e in led if e['id'][0] == 'data']
        sl = sorted({x[1] for x in data})
        keep = {sl[0], sl[len(sl) // 2], sl[-1]} if sl else set()
        req = {json.dumps(x) for x in data if x[1] in keep}
        meas = [e['id'] for e in led if e['id'][0] == 'meas']
        rounds = sorted({(round_of or {}).get(x[1]) for x in meas if (round_of or {}).get(x[1]) is not None},
                        key=lambda r: min(j for j, rr in (round_of or {}).items() if rr == r))
        ends = {rounds[0], rounds[-1]} if rounds else set()
        req |= {json.dumps(x) for x in meas if (round_of or {}).get(x[1]) in ends}
        if not rounds:
            req |= {json.dumps(x) for x in meas[:1] + meas[-1:]}
        rest = sorted(set(ids) - req)
        req |= set(random.Random(0).sample(rest, min(sample, len(rest))))
    mech_w = {json.dumps(m['id']): m for m in lw.get('mechanisms') or []}
    w_by = {json.dumps(e['id']): e for e in led}
    c_by = {json.dumps(e['id']): e for e in cmap}
    bad, missing, n = [], [], 0
    n_req = len(req)
    _progress_every('independent', 0, n_req, mode=verify)
    for ii, k in enumerate(sorted(req)):
        if ii:
            _progress_every('independent', ii, n_req, mismatches=len(bad), missing=len(missing))
        e, m, ce = w_by.get(k), mech_w.get(k), c_by.get(k)
        if e is None or m is None or ce is None or ce.get('response') is None or e.get('response') is None:
            missing.append(k)
            continue
        n += 1
        if injection_response(lw['clean'], m) != tuple(map(tuple, e['response'])):
            bad.append(['W', k])
        if injection_response(gmapped, ce) != tuple(map(tuple, ce['response'])):
            bad.append(['C_map', k])
    if n_req:
        _progress_every('independent', n_req, n_req, mismatches=len(bad), missing=len(missing))
    return {'mode': verify, 'expected': len(req), 'checked': n, 'missing': len(missing), 'mismatches': len(bad) + len(missing),
            'examples': bad[:4], 'missing_examples': missing[:4]}


def _mapped(recs: int, rmap: dict) -> list[int]:
    v = 0
    for j in range(recs.bit_length()):
        if (recs >> j) & 1:
            for r in rmap.get(j, ([], 0))[0]:
                v ^= 1 << r
    return [i for i in range(v.bit_length()) if (v >> i) & 1]


def _det_value(circ: stim.Circuit, recs: Sequence[int]) -> int | None:
    """The noiseless value of a record parity: 0 / 1 when deterministic (exact backward flow check), None otherwise."""
    if flow_holds(circ, (0, 0, 0, 0, sum(1 << r for r in recs), 0)):
        return 0
    if flow_holds(circ, (0, 0, 0, 0, sum(1 << r for r in recs), 1)):
        return 1
    return None


def compare_ledgers(lw: Sequence[dict], lc: Sequence[dict]) -> dict[str, Any]:
    """④: identity multisets equal (no extra / missing / duplicate / merged mechanism), the same probability and the
    same mapped response per identity, and no shared randomness (one source per mechanism)."""
    key = lambda e: json.dumps(e['id'], default=str)
    probs = []
    cw, cc = {}, {}
    for e in lw:
        cw.setdefault(key(e), []).append(e)
    for e in lc:
        cc.setdefault(key(e), []).append(e)
    dup = [k for k, v in cc.items() if len(v) > 1]
    if dup:
        probs.append(f'{len(dup)} duplicated mechanisms in C_map')
    if set(cw) != set(cc):
        probs.append(f'mechanism identities differ ({len(set(cw) ^ set(cc))})')
    p_bad = sum(1 for k in set(cw) & set(cc) if cw[k][0]['p'] != cc[k][0]['p'])
    r_bad = sum(1 for k in set(cw) & set(cc) if tuple(map(tuple, cw[k][0]['response'])) != tuple(map(tuple, cc[k][0]['response'] or ((), ()))))
    if p_bad:
        probs.append(f'{p_bad} mechanisms with another probability')
    if r_bad:
        probs.append(f'{r_bad} mechanisms with another mapped response')
    srcs = [e['source'] for e in lc]
    if len(set(srcs)) != len(srcs):
        probs.append('shared randomness between mechanisms (correlated merge)')
    return {'ok': not probs, 'problems': probs, 'n_w': len(lw), 'n_cmap': len(lc), 'probability_mismatch': p_bad, 'response_mismatch': r_bad}


# ── toy validation of the A3 path (implementation only; never a substitute for the actual instance) ──

def _toy_window(rounds: int = 3, p: float = 1e-3):
    from cultiv._construction import _pheno_window as pw
    data = ((0, 0), (1, 0), (2, 0))
    tiles = (ci.Tile(ci.pauli([((0, 0), 'Z'), ((1, 0), 'Z')]), (0.5, 0.5)), ci.Tile(ci.pauli([((1, 0), 'Z'), ((2, 0), 'Z')]), (1.5, 0.5)))
    code = ci.Code('rep3', data, tiles, ci.pauli((q, 'X') for q in data), ci.pauli([((0, 0), 'Z')]), None)
    prog = [pw.prep(code, [], 'prep'), pw.body(pw.rounds_stages(code, rounds), 'rounds')]
    return pw.build_window(prog, final_codes=[code], terminal=[], noise=p), code


def _toy_gate(built: dict[str, Any], *, shared: bool = False, drop_round: int | None = None) -> tuple[stim.Circuit, dict[str, Any]]:
    """The gate circuit of the toy window: prep / end records as noiseless MPPs, every body check by an ancilla
    (R, one CX per layer, M).  ``shared``: Z0Z1 is not measured; the ancilla of that slot measures Z0Z2 (r1), the
    Z1Z2 ancilla r2, so w(Z0Z1) = r1 xor r2 and w(Z1Z2) = r2.  ``drop_round``: one round of the gate missing."""
    keys = [(0, 0), (1, 0), (2, 0), ('a', 0), ('a', 1)]
    k2i = {k: i for i, k in enumerate(keys)}
    g = stim.Circuit()
    g.append('R', [0, 1, 2])
    rmap, segs, ticks, r = {}, [], [], 0
    rounds_meta = list(built['recmeta'])
    nb = len(built['boundaries'])
    for bi, b in enumerate(built['boundaries']):
        lo_rec, hi_rec = b['records']
        seg_lo = r
        if b['kind'] == 'prep':
            for j in range(lo_rec, hi_rec):
                pa = rounds_meta[j]['pauli']
                g.append('MPP', _mpp(pa, k2i))
                rmap[j] = ([r], 0)
                r += 1
            g.append('TICK')
            ticks.append(_count_ticks(g))
        else:
            per = len([t for t in built['final_codes'][0].tiles])
            nrounds = (hi_rec - lo_rec) // per
            for rd in range(nrounds):
                skip = drop_round is not None and rd == drop_round
                recs_round = list(range(lo_rec + rd * per, lo_rec + (rd + 1) * per))
                round_raw = {}
                for slot, j in enumerate(recs_round):
                    pa = rounds_meta[j]['pauli']
                    sup = [q for q, _ in pa]
                    if shared and slot == 0:
                        sup = [(0, 0), (2, 0)]
                    if skip:
                        continue
                    a = k2i[('a', slot)]
                    g.append('R', [a])
                    g.append('TICK')
                    for q in sup:
                        g.append('CX', [k2i[q], a])
                        g.append('TICK')
                    g.append('M', [a])
                    g.append('TICK')
                    round_raw[slot] = r
                    r += 1
                for slot, j in enumerate(recs_round):
                    if skip:
                        continue
                    if shared and slot == 0:
                        rmap[j] = ([round_raw[0], round_raw[1]], 0)
                    else:
                        rmap[j] = ([round_raw[slot]], 0)
                if rd < nrounds - 1 or bi < nb - 1:
                    ticks.append(_count_ticks(g))
        segs.append((seg_lo, r))
    lo_rec, hi_rec = built['end_records']
    for j in range(lo_rec, hi_rec):
        g.append('MPP', _mpp(rounds_meta[j]['pauli'], k2i))
        rmap[j] = ([r], 0)
        r += 1
    segs[-1] = (segs[-1][0], r)
    return g, {'keys': keys, 'record_map': rmap, 'tick_of_slice': ticks, 'data_keys': [(0, 0), (1, 0), (2, 0)], 'segments': segs}


def _count_ticks(c: stim.Circuit) -> int:
    return sum(1 for inst in c.flattened() if inst.name == 'TICK')


def _mpp(pa, k2i):
    ts = []
    for i, (q, b) in enumerate(pa):
        if i:
            ts.append(stim.target_combiner())
        ts.append({'X': stim.target_x, 'Y': stim.target_y, 'Z': stim.target_z}[b](k2i[q]))
    return ts


def window_controls() -> dict[str, Any]:
    """§A3 ⑥: the standard map and the shared map (w1 = r1 xor r2, w2 = r2) certify; nine negatives are rejected:
    slice shifted by one TICK, active set tampered, record sign flipped, record element swapped, one round missing,
    probability changed, duplicated mechanism, wrong F_j on the shared map ({r2} instead of {r1, r2}), two mechanisms
    sharing one random source.  The raw-flip diagnostic is reported and never decides."""
    import copy
    built, _ = _toy_window()
    lw = window_mechanisms(built)
    pos, neg, rep = {}, {}, {}
    g, gm = _toy_gate(built)
    r0 = window_correspondence(built, g, gm, ledger_w=lw)
    pos['standard_map'] = r0['ok']
    gs, gms = _toy_gate(built, shared=True)
    r1 = window_correspondence(built, gs, gms, ledger_w=lw)
    pos['shared_map_correct_F_j'] = r1['ok']
    pos['shared_map_diagnostic_not_deciding'] = r1['ok'] and bool(r1['raw_flip_diagnostic'])
    # review F48: the stored certificate re-verifies from its full ledgers; a summary without them, or with one
    # tampered entry, does not
    pos['stored_certificate_reverifies'] = not window_certificate_problems(r0)
    neg['summary_without_ledgers_rejected'] = bool(window_certificate_problems({k: v for k, v in r0.items() if not k.startswith('ledger_')}))
    tam = copy.deepcopy(r0)
    tam['ledger_cmap_full'][0]['p'] = tam['ledger_cmap_full'][0]['p'] * 2
    neg['tampered_full_ledger_rejected'] = bool(window_certificate_problems(tam))
    rep['standard'] = {k: r0[k] for k in ('status', 'problems', 'structure', 'ledger_w', 'ledger_cmap')}
    rep['shared'] = {k: r1[k] for k in ('status', 'problems', 'structure', 'raw_flip_diagnostic')}
    gm1 = dict(gm, tick_of_slice=[t - 1 for t in gm['tick_of_slice']])
    neg['slice_shifted'] = not window_correspondence(built, g, gm1, ledger_w=lw)['ok']
    gm2 = dict(gm, data_keys=gm['data_keys'][:-1])
    neg['active_set_tampered'] = not window_correspondence(built, g, gm2, ledger_w=lw)['ok']
    j0 = next(j for j, (rs, _) in sorted(gm['record_map'].items()) if built['recmeta'][j]['phase'] == 'body')
    rm3 = copy.deepcopy(gm['record_map'])
    rm3[j0] = (rm3[j0][0], 1)
    neg['record_sign_flipped'] = not window_correspondence(built, g, dict(gm, record_map=rm3), ledger_w=lw)['ok']
    rm4 = copy.deepcopy(gm['record_map'])
    rm4[j0] = ([rm4[j0 + 1][0][0]], 0)
    neg['record_element_swapped'] = not window_correspondence(built, g, dict(gm, record_map=rm4), ledger_w=lw)['ok']
    try:
        gd, gmd = _toy_gate(built, drop_round=1)
        neg['round_missing'] = not window_correspondence(built, gd, gmd, ledger_w=lw)['ok']
    except (ToolError, KeyError, IndexError, ValueError):
        neg['round_missing'] = True
    neg['probability_changed'] = not window_correspondence(built, g, gm, ledger_w=lw, tamper={'p_scale': 2.0})['ok']
    neg['duplicate_mechanism'] = not window_correspondence(built, g, gm, ledger_w=lw, tamper={'duplicate': True})['ok']
    jw2 = next(j for j, (rs, _) in sorted(gms['record_map'].items()) if built['recmeta'][j]['phase'] == 'body' and len(gms['record_map'][j - 1][0]) == 2)
    wrong = {jw2: [gms['record_map'][jw2][0][0]]}
    neg['shared_map_wrong_F_j'] = not window_correspondence(built, gs, gms, ledger_w=lw, tamper={'fj_override': wrong})['ok']
    neg['correlated_mechanisms'] = not window_correspondence(built, g, gm, ledger_w=lw, tamper={'merge_sources': True})['ok']
    return {'positives': pos, 'negatives': neg, 'misses': [k for k, v in {**pos, **neg}.items() if not v], 'report': rep,
            'scope': 'toy validation of the implementation; the actual-instance correspondence is required for G2'}


def program_controls() -> dict[str, Any]:
    """Toy two-patch program (implementation validation only): P and N memories, a strip qubit s in |+>, merge
    checks Z_P0 Z_s and Z_s Z_N0 for three rounds, strip MX, one more memory round each, spectator S throughout.
    Certified: T = Z_P0 Z_N0 measured by the first round's two records, Z_P0 preserved, S unchanged.  Rejected: no
    claim at all (missing artifact), a T claim with the opposite sign, a spectator suffix tampered."""
    keys = lambda tag: [(tag, 'd0'), (tag, 'd1'), (tag, 'a')]
    pre = [{'name': t, 'circuit': _toy_patch(2), 'keys': keys(t)} for t in ('P', 'N', 'S')]
    suf = [{'name': t + '_suffix', 'circuit': _toy_patch(1), 'keys': keys(t)} for t in ('P', 'N', 'S')]
    mk = [('P', 'd0'), ('s', 0), ('N', 'd0'), ('m', 1), ('m', 2)]
    rnd = stim.Circuit('R 3\nTICK\nCX 0 3\nTICK\nCX 1 3\nTICK\nM 3\nTICK\nR 4\nTICK\nCX 1 4\nTICK\nCX 2 4\nTICK\nM 4\nTICK')
    prog = tcms_program(pre, {'round': rnd, 'keys': mk, 'strip': [('s', 0)]}, suf, rounds=3)
    k2i = prog['stitch']['k2i']
    off = next(p['rec_offset'] for p in prog['stitch']['parts'] if p['name'] == 'merge')
    z = (1 << k2i[('P', 'd0')]) | (1 << k2i[('N', 'd0')])
    t_claim = {'name': 'T_measured', 'flow': (0, z, 0, 0, (1 << off) | (1 << (off + 1)), 0)}
    zp = 1 << k2i[('P', 'd0')]
    keep = {'name': 'Z_P_preserved', 'flow': (0, zp, 0, zp, 0, 0)}
    spec = [(pre[2], suf[2])]

    def logs(k2i_):
        b = lambda *ks: sum(1 << k2i_[k] for k in ks)
        lg = {'X_P': (b(('P', 'd0'), ('P', 'd1')), 0), 'Z_P': (0, b(('P', 'd0'))),
              'X_N': (b(('N', 'd0'), ('N', 'd1')), 0), 'Z_N': (0, b(('N', 'd0')))}
        stabs = [(0, b(('P', 'd0'), ('P', 'd1'))), (0, b(('N', 'd0'), ('N', 'd1')))]
        return lg, stabs
    lg, stabs = logs(k2i)
    v = verify_tcms_program(prog, [t_claim, keep], spec, logicals=lg, input_stabilizers=stabs)
    pos = {'program_certified': v['ok']}
    neg = {'no_claim_rejected': not verify_tcms_program(prog, [], spec, logicals=lg, input_stabilizers=stabs)['ok'],
           'logical_contract_missing_rejected': not verify_tcms_program(prog, [t_claim, keep], spec)['ok'],
           't_sign_flipped_rejected': not verify_tcms_program(prog, [dict(t_claim, flow=t_claim['flow'][:5] + (1,))], spec,
                                                              logicals=lg, input_stabilizers=stabs)['ok']}
    bad = dict(suf[2], circuit=stim.Circuit('X 0\nTICK') + _toy_patch(1))
    prog_b = tcms_program(pre, {'round': rnd, 'keys': mk, 'strip': [('s', 0)]}, suf[:2] + [bad], rounds=3)
    neg['spectator_tampered_rejected'] = not verify_tcms_program(prog_b, [t_claim, keep], spec, logicals=lg, input_stabilizers=stabs)['ok']
    # review F44: an over-measuring merge (Z_P0 and Z_N0 each measured alone) satisfies the T and Z_P claims but
    # destroys the complementary X_P X_N channel; it must be rejected
    over = stim.Circuit('R 3\nTICK\nCX 0 3\nTICK\nM 3\nTICK\nR 4\nTICK\nCX 2 4\nTICK\nM 4\nTICK')
    prog_o = tcms_program(pre, {'round': over, 'keys': mk, 'strip': [('s', 0)]}, suf, rounds=3)
    lo, so = logs(prog_o['stitch']['k2i'])
    vo = verify_tcms_program(prog_o, [dict(t_claim)], spec, logicals=lo, input_stabilizers=so)
    neg['over_measurement_rejected'] = not vo['ok'] and bool((vo.get('logical_instrument') or {}).get('measured', []) != ['Z_PZ_N'])
    # minimal two-qubit fixtures: M 0 1 (Z0 and Z1 alone) vs the ideal MPP Z0*Z1
    lg2 = {'X_P': (1, 0), 'Z_P': (0, 1), 'X_N': (2, 0), 'Z_N': (0, 2)}
    li_bad = logical_instrument(flow_space(stim.Circuit('M 0 1'))['flows'], 2, lg2, [], 'Z_PZ_N')
    li_ok = logical_instrument(flow_space(stim.Circuit('MPP Z0*Z1'))['flows'], 2, lg2, [], 'Z_PZ_N')
    neg['m01_over_measurement_rejected'] = not li_bad['ok']
    pos['ideal_zz_instrument'] = li_ok['ok']
    return {'positives': pos, 'negatives': neg, 'misses': [k for k, x in {**pos, **neg}.items() if not x],
            'report': {**{k: v[k] for k in ('status', 'beta', 'alpha', 'flow_space')}, 'logical_instrument': v.get('logical_instrument'),
                       'over_measurement': vo.get('logical_instrument'), 'm01': li_bad, 'mpp_zz': li_ok}}


def gate_certificates_ok(row: dict[str, Any], context: dict[str, Any] | None = None) -> list[str]:
    """§A3 judge link: a TCMS row is acceptable only with all three gate-path certificates present and passing --
    the rebuilt round circuit (digest equal), the flow certificate of the program, the 1:1 mechanism ledger of the
    window correspondence.  P42: ``context`` (the CURRENT input context, ``expected_window_context_for_row``) is
    required; without it the window certificate is pending_context (a failure item, never a pass)."""
    gc = row.get('gate_certificates') or {}
    out = []
    for k in ('round_circuit', 'program_flow', 'window_ledger'):
        v = gc.get(k)
        if not isinstance(v, dict) or v.get('ok') is not True:
            out.append(f'gate certificate {k} missing or failing')
    # review F48 / F44: the window certificate re-verifies from its full ledgers, the program certificate carries a
    # passing logical-instrument comparison (summaries alone never pass)
    if isinstance(gc.get('window_ledger'), dict) and gc['window_ledger'].get('ok') is True:
        out += [f'window_ledger: {x}' for x in window_certificate_problems(gc['window_ledger'], require_file=True, context=context)]
        tool = gc['window_ledger'].get('independent_check') or {}
        if tool.get('missing') or tool.get('mismatches'):
            out.append('window_ledger: independent comparison with missing / mismatching mechanisms')
    # P32: program, window and round certificate carry the approved merge round count; the program's merge blocks
    # (counted in its segment table) equal it
    from cultiv._outer import _four_interface as fi
    mr = {k: (gc.get(k) or {}).get('merge_rounds') for k in ('round_circuit', 'program_flow', 'window_ledger')}
    if any(v != fi.MERGE_ROUNDS for v in mr.values()):
        out.append(f'merge rounds {mr} differ from the approved {fi.MERGE_ROUNDS}')
    if (gc.get('program_flow') or {}).get('merge_blocks') != fi.MERGE_ROUNDS:
        out.append(f'program merge blocks {(gc.get("program_flow") or {}).get("merge_blocks")} != {fi.MERGE_ROUNDS}')
    rcc = gc.get('round_circuit') or {}
    if rcc.get('path') == 'd3_composite' and (rcc.get('adoption') or {}).get('composite_digest') != rcc.get('digest'):
        out.append('round_circuit: D3 adoption record does not rebuild to the certified digest')
    pf = gc.get('program_flow')
    if isinstance(pf, dict) and pf.get('ok') is True:
        if not (pf.get('logical_instrument') or {}).get('ok') or (pf.get('flow_space') or {}).get('status') != 'complete':
            out.append('program_flow: no passing logical-instrument comparison on a complete flow space')
        # plan-33 rev 15 P28: the program is in the physical frame; its round is linked to the adopted (work) round
        # digest and re-derived byte for byte (to_physical), never a work-frame circuit after a physical prefix
        rcc = gc.get('round_circuit') or {}
        out += [f'program_flow: {x}' for x in frame_link_problems(pf.get('frame'), rcc.get('digest'))]
        if isinstance(pf.get('frame'), dict) and rcc.get('work_circuit') != pf['frame'].get('work_circuit'):
            out.append('program_flow: frame link names another work round than the round certificate')
    return out


_TOY_CERTS: dict[str, Any] = {}
_TOY_CTX: dict[str, Any] = {}


def toy_context() -> dict[str, Any]:
    """The current input context of the toy certificates (judge fixtures only)."""
    toy_gate_certificates()
    return json.loads(json.dumps(_TOY_CTX))


def toy_gate_certificates() -> dict[str, Any]:
    """Genuine certificates of the toy A3 path (two-patch program, standard window map), for acceptance-test
    fixtures of the judge only (never evidence of an actual seam)."""
    if not _TOY_CERTS:
        import tempfile
        from cultiv._outer import _four_interface as fi
        rounds = fi.MERGE_ROUNDS                                       # P32: the approved count, also in the toy fixture
        built, _ = _toy_window(rounds)
        g, gm = _toy_gate(built)
        win = window_correspondence(built, g, gm, cache=WindowCache('injected:toy-fixture', root=tempfile.mkdtemp(prefix='tcms-toy-')),
                                    merge_rounds=rounds)
        _TOY_CTX.update(window_context(built, g, gm, fingerprint='injected:toy-fixture', merge_rounds=rounds))
        keys = lambda tag: [(tag, 'd0'), (tag, 'd1'), (tag, 'a')]
        pre = [{'name': t, 'circuit': _toy_patch(2), 'keys': keys(t)} for t in ('P', 'N', 'S')]
        suf = [{'name': t + '_suffix', 'circuit': _toy_patch(1), 'keys': keys(t)} for t in ('P', 'N', 'S')]
        mk = [('P', 'd0'), ('s', 0), ('N', 'd0'), ('m', 1), ('m', 2)]
        rnd = stim.Circuit('R 3\nTICK\nCX 0 3\nTICK\nCX 1 3\nTICK\nM 3\nTICK\nR 4\nTICK\nCX 1 4\nTICK\nCX 2 4\nTICK\nM 4\nTICK')
        prog = tcms_program(pre, {'round': rnd, 'keys': mk, 'strip': [('s', 0)]}, suf, rounds=rounds)
        k2i = prog['stitch']['k2i']
        off = next(p['rec_offset'] for p in prog['stitch']['parts'] if p['name'] == 'merge')
        b = lambda *ks: sum(1 << k2i[k] for k in ks)
        t_claim = {'name': 'T_measured', 'flow': (0, b(('P', 'd0'), ('N', 'd0')), 0, 0, (1 << off) | (1 << (off + 1)), 0)}
        lg = {'X_P': (b(('P', 'd0'), ('P', 'd1')), 0), 'Z_P': (0, b(('P', 'd0'))), 'X_N': (b(('N', 'd0'), ('N', 'd1')), 0), 'Z_N': (0, b(('N', 'd0')))}
        stabs = [(0, b(('P', 'd0'), ('P', 'd1'))), (0, b(('N', 'd0'), ('N', 'd1')))]
        pf = verify_tcms_program(prog, [t_claim], [(pre[2], suf[2])], logicals=lg, input_stabilizers=stabs)
        pf['frame'] = frame_link(rnd, ba=False, relabel=True)          # P28 frame link of the toy round
        pf.update(merge_rounds=rounds, merge_blocks=prog['rounds'])
        _TOY_CERTS.update({'round_circuit': {'ok': True, 'digest': ci._sha(str(rnd)), 'work_circuit': str(rnd), 'merge_rounds': rounds},
                           'program_flow': json.loads(json.dumps(pf, default=str)),
                           'window_ledger': json.loads(json.dumps(win, default=str))})
    return json.loads(json.dumps(_TOY_CERTS))


def window_certificate_problems(cert: dict[str, Any], *, require_file: bool = False, context: dict[str, Any] | None = None,
                                mode: str = 'acceptance') -> list[str]:
    """Re-verification of a stored window certificate from its full mechanism ledgers (identity, probability,
    response, duplicates, shared randomness), its record map, F_j of every measurement mechanism and the digests."""
    probs = []
    for k in ('ledger_w_full', 'ledger_cmap_full', 'record_map', 'window_digest', 'gate_digest'):
        if k not in cert:
            probs.append(f'{k} missing')
    if probs:
        return probs
    lw = [dict(e, response=tuple(tuple(x) for x in e['response'])) for e in cert['ledger_w_full']]
    lc = [dict(e, response=tuple(tuple(x) for x in e['response'])) for e in cert['ledger_cmap_full']]
    probs += compare_ledgers(lw, lc)['problems']
    probs += [f'measurement mechanism {e["id"]} without its F_j' for e in lc if e['id'][0] == 'meas' and not e.get('F_j')]
    if require_file:
        probs += ledger_file_problems(cert, context=context, mode=mode)
    return probs


_J = lambda x: json.loads(json.dumps(x, default=str))


def ledger_file_problems(cert: dict[str, Any], *, context: dict[str, Any] | None = None, mode: str = 'acceptance') -> list[str]:
    """P37 / P42 / R11: the stored ledger file read back -- present, its sha256, its identity recomputed from its own
    content; every certificate field equal to the file (ledgers, record map, F_j, ticks, keys, merge rounds,
    manifests, fingerprint, producers); the window / gate digests recomputed from the stored circuits; W re-extracted;
    both chunk manifests verified without recomputation.  'acceptance' (the default) also needs the CURRENT context
    (``expected_window_context``) and compares every field with it: without it the result is pending_context (never a
    pass).  'diagnostic': file self-consistency only, marked diagnostic_only (never accepted)."""
    import gzip
    import hashlib
    from pathlib import Path
    if cert.get('cache') == 'disabled_no_snapshot':
        return ['window result computed outside a snapshot (cache disabled_no_snapshot): never a stored certificate']
    if cert.get('diagnostic_only'):
        return ['diagnostic-mode window result: never accepted']
    for k in ('ledger_identity', 'ledger_path', 'ledger_sha256'):
        if not cert.get(k):
            return [f'window certificate without {k}']
    p = Path(cert['ledger_path'])
    if not p.exists():
        return ['ledger file missing']
    probs = []
    try:
        raw = p.read_bytes()
        if hashlib.sha256(raw).hexdigest() != cert['ledger_sha256']:
            return ['ledger file sha256 differs']
        doc = json.loads(gzip.decompress(raw))
        body = {k: v for k, v in doc.items() if k != 'identity'}
        if ci._sha(json.dumps(body, sort_keys=True, default=str)) != doc.get('identity') or doc.get('identity') != cert['ledger_identity'] \
                or p.name != f'{cert["ledger_identity"]}.json.gz':
            probs.append('ledger identity differs from its recomputation')
        for k in ('ledger_w_full', 'ledger_cmap_full', 'record_map', 'F_j', 'tick_of_slice', 'data_keys', 'w_keys', 'manifests', 'producers'):
            if _J(doc.get(k)) != _J(cert.get(k)):
                probs.append(f'{k} differs from the stored ledger')
        inp = doc['inputs']
        for k in ('merge_rounds', 'fingerprint'):
            if _J(inp.get(k)) != _J(cert.get(k)):
                probs.append(f'{k} differs from the stored ledger')
        if ci._sha(str(one_record_per_instruction(stim.Circuit(doc['w_noisy']).without_noise()))) != cert['window_digest'] \
                or inp['window_digest'] != cert['window_digest']:
            probs.append('window digest not reproduced from the stored noisy window')
        if ci._sha(str(one_record_per_instruction(stim.Circuit(doc['gate']).without_noise()))) != cert['gate_digest'] \
                or inp['gate_digest'] != cert['gate_digest']:
            probs.append('gate digest not reproduced from the stored comparison circuit')
        keys = [tuple(k) if isinstance(k, list) else k for k in doc['w_keys']]
        ex = extract_window_noise(stim.Circuit(doc['w_noisy']), keys)
        if sorted(json.dumps([m['id'], m['p']]) for m in ex['mechanisms']) != sorted(json.dumps([e['id'], e['p']]) for e in doc['ledger_w_full']):
            probs.append('W re-extracted from the stored window differs from the stored ledger')
    except (BlockedPath, KeyError, TypeError, ValueError, OSError, EOFError) as ex_:
        return probs + [f'ledger file malformed: {type(ex_).__name__}']
    if mode == 'diagnostic':
        return probs
    if context is None:
        return probs + ['pending_context: no current input context (acceptance needs expected_window_context)']
    if context.get('status') != 'ok':
        return probs + [f'{context.get("status") or "blocked_context"}: {context.get("reason")}']
    for k in ('window_digest', 'gate_digest', 'record_map_digest', 'tick_of_slice', 'data_keys', 'w_keys', 'merge_rounds', 'fingerprint'):
        if _J(cert.get(k)) != _J(context.get(k)):
            probs.append(f'context: {k} differs from the current input')
    root = Path(cert['ledger_path']).parent.parent
    store = WindowCache(context.get('fingerprint'), root=root)
    for lbl in ('W', 'C_map'):
        m = (cert.get('manifests') or {}).get(lbl)
        req = (context.get('required') or {}).get(lbl)
        if m is None and req is None:
            continue                                          # no data mechanism on this side: nothing required
        if m is None or req is None:
            probs.append(f'context: {lbl} manifest or its required specification missing')
            continue
        probs += [f'{lbl} manifest: {x}' for x in store.verify_manifest(m['identity'], req)]
    return probs


# ── A4: required parents and the source / store DAG audit ──

REQUIRED_PARENTS = {
    'four_patch:footprint': ['four_patch:corner x4 (same d)'],
    'four_reservation': ['four_patch:footprint (same d)', 'four_patch:corner x4 (same d)'],
    'four_layout_candidate': ['four_reservation (same d)'],
    'four_interface_eval': ['four_layout_candidate (d, side, cand)', 'four_patch:corner (d, c)', 'four_patch:footprint (same d)'],
    'four_layout': ['four_reservation (same d)', 'four_interface_eval consumed by the selection'],
    'four_interface': ['four_layout (same d)', 'four_interface_eval (d, c, side, selected cand)'],
    'four_frame': ['four_interface (d, c, side)'],
}


def expected_parents(env: dict[str, Any], view) -> dict[str, str] | None:
    """The input names / digests a current record must carry (None: kind without a declared map)."""
    from cultiv._outer import CELLS
    from cultiv._outer import _provenance as pv
    from cultiv._outer import _store
    k, key = env['kind'], env['key']
    nm = lambda kind, kk: (pv.input_name(kind, kk), view.digest_of(kind, kk))
    pairs = []
    if k == 'four_patch' and key.get('footprint') == 'common':
        dig = _store.corner_digests(view, key['d'])
        return dig
    if k == 'four_reservation':
        pairs = [nm('four_patch', {'d': key['d'], 'footprint': 'common'})] + [nm('four_patch', {'d': key['d'], 'c': c}) for dd, c in CELLS if dd == key['d']]
    elif k == 'four_layout_candidate':
        pairs = [nm('four_reservation', {'d': key['d']})]
    elif k == 'four_interface_eval':
        pairs = [nm('four_layout_candidate', {'d': key['d'], 'side': key['side'], 'cand': key['cand']}), nm('four_patch', {'d': key['d'], 'c': key['c']}),
                 nm('four_patch', {'d': key['d'], 'footprint': 'common'})]
    elif k == 'four_layout':
        cons = (env['payload'] or {}).get('consumed') or []
        pairs = [nm('four_reservation', {'d': key['d']})] + [nm('four_interface_eval', {'d': key['d'], 'c': c, 'side': s, 'cand': cd}) for c, s, cd in cons]
    elif k == 'four_interface' and (env['payload'] or {}).get('layout') is not None:
        cand = env['payload']['layout']['cand']
        pairs = [nm('four_layout', {'d': key['d']}), nm('four_interface_eval', dict(key, cand=cand))]
    elif k == 'four_interface':
        pairs = [nm('four_layout', {'d': key['d']})]           # a no-layout row still names the layout of its d
    elif k == 'four_frame':
        pairs = [nm('four_interface', {'d': key['d'], 'c': key['c'], 'side': key['side']})]
    else:
        return None
    if any(v is None for _, v in pairs):
        return None
    return dict(pairs)


def required_identities() -> list[tuple[str, dict[str, Any]]]:
    """Every (kind, key) the R-DAG requires current after the FINAL regeneration (the consumed layout candidates /
    evaluations are required through the parents of the layout)."""
    from cultiv._outer import CELLS, DCOLORS
    out = []
    for d in DCOLORS:
        out += [('four_patch', {'d': d, 'c': c}) for dd, c in CELLS if dd == d]
        out += [('four_patch', {'d': d, 'footprint': 'common'}), ('four_reservation', {'d': d}), ('four_layout', {'d': d})]
        for dd, c in CELLS:
            if dd == d:
                out += [(kd, {'d': d, 'c': c, 'side': s}) for kd in ('four_interface', 'four_frame') for s in ('N', 'S', 'E', 'W')]
    return out


def identity_status(envs: Sequence[dict[str, Any]], current: dict[str, dict[str, Any]], ambiguous: Sequence[str]) -> dict[str, Any]:
    """review F46: each required identity is current (exactly one current record), ambiguous (several current
    candidates), stale (records exist, none current) or missing (no record at all)."""
    from cultiv._outer import _provenance as pv
    gkey = lambda kind, key: json.dumps([kind, key, 'evaluation'], sort_keys=True, default=str)
    stored = {}
    for e in envs:
        stored.setdefault(gkey(e['kind'], e['key']), 0)
        stored[gkey(e['kind'], e['key'])] += 1
    cur = {}
    for e in current.values():
        cur[gkey(e['kind'], e['key'])] = cur.get(gkey(e['kind'], e['key']), 0) + 1
    amb = {a.split(' records of ', 1)[1].rsplit(' are current', 1)[0] for a in ambiguous if ' records of ' in a}
    rows = {'current': [], 'ambiguous': [], 'stale': [], 'missing': []}
    for kind, key in required_identities():
        g = gkey(kind, key)
        if cur.get(g) == 1:
            rows['current'].append([kind, key])
        elif g in amb or json.dumps([kind, key, 'evaluation'], sort_keys=True) in amb:
            rows['ambiguous'].append([kind, key])
        elif stored.get(g):
            rows['stale'].append([kind, key])
        else:
            rows['missing'].append([kind, key])
    del pv
    return {k: len(v) for k, v in rows.items()} | {'lists': rows}


def parent_problems(view) -> dict[str, Any]:
    """(i) every current record of a mapped kind carries exactly its required current parents."""
    probs, checked = [], 0
    for kind in ('four_patch', 'four_reservation', 'four_layout_candidate', 'four_interface_eval', 'four_layout', 'four_interface', 'four_frame'):
        for env in view.envs(kind):
            if kind == 'four_patch' and env['key'].get('footprint') != 'common':
                continue
            want = expected_parents(env, view)
            checked += 1
            if want is None:
                probs.append(f'{kind} {env["key"]}: a required parent is missing / not current')
            elif not set(want.items()) <= set(env['input_digests'].items()):
                probs.append(f'{kind} {env["key"]}: parents differ from the required current parents')
    return {'problems': probs, 'checked': checked}


def source_dag_audit() -> dict[str, Any]:
    """A4 (R-DAG): (i) parents of the current records, (ii) every stored v2 record classified current / superseded /
    ambiguous (with the kinds whose fingerprint changed and the changed closure files), (iii) evidence outside v2
    (realise / gext checkpoints, the G_ext archive, the top-only pin, c90 internal tests -- listed, never rewritten),
    (iv) the exact official regeneration order after the FINAL source freeze.  Nothing is deleted or relabelled."""
    from cultiv._outer import LOCK_DIR
    from cultiv._outer import _provenance as pv
    from cultiv._outer import _snapshot
    from cultiv._outer import _store
    from cultiv._outer import _four_interface as fi
    st = _store.current()
    store = st.store
    envs = store.records()
    cur, amb = pv.resolved_records(envs, store.kind_fp)
    cur_d = set(cur)
    by_kind: dict[str, dict[str, int]] = {}
    changed_kinds = {}
    for e in envs:
        dg = pv.V2Store.digest(e)
        row = by_kind.setdefault(e['kind'], {'current': 0, 'superseded': 0})
        row['current' if dg in cur_d else 'superseded'] += 1
        if e['kind_fp'] != store.kind_fp(e['kind']) and e['kind'] not in changed_kinds:
            snap = store.snapshot_root() / str(e['snapshot_id'])
            files_old = _snapshot.read_manifest(snap)['files'] if snap.is_dir() else {}
            from pathlib import Path
            from cultiv._outer import _snapshot_bootstrap as sb
            act = sb.active()
            files_new = _snapshot.read_manifest(Path(act['dir']))['files'] if act else {}
            clo, _ = _snapshot.closure(snap, pv.KIND_ENTRIES[e['kind']]) if snap.is_dir() else ([], [])
            changed_kinds[e['kind']] = sorted(f for f in clo if files_old.get(f) != files_new.get(f))[:40]
    par = parent_problems(st)
    outside = {
        'realise_checkpoints': len(list((LOCK_DIR / 'realise').glob('*.json'))) if (LOCK_DIR / 'realise').exists() else 0,
        'gext_checkpoints': len(list((LOCK_DIR / 'gext').glob('gext-*.json'))) if (LOCK_DIR / 'gext').exists() else 0,
        'gext_review_archive_problems': fi.archive_problems(),
        'top_only_pin_present': (LOCK_DIR / 'v2' / 'top_only_source_pin.json').exists(),
        'notes': ['realise checkpoints are keyed by source_fingerprint(four_patch): a closure change makes them unused, never wrong',
                  'G_ext checkpoints / reports are historical (gext_historical.md)',
                  'c90 internal IC tests and data are outside _outer and unchanged',
                  'prefix / escape / S_act come from _construction (external to these closures)']}
    order = ['test_four_patch[d3-c0..c3, d5-c0..c3] (d5 c3 about two hours)', 'test_four_footprint[d3, d5] (linked parents)',
             'pytest::_four_geometry_test.py::test_common_footprint', 'test_seam_witness', 'test_obstruction_review',
             'test_four_reservation[d] -> test_four_layout_candidate[d-side-cand] (18) -> test_four_eval[d-c-side-cand] -> test_four_layout[d] '
             '-> test_four_case (32)', 'four_frame, then the G6 / G7 nodes', 'test_manifest, test_artifacts, final pytest / pytest-packing']
    ids = identity_status(envs, cur, amb)
    final_pass = ids['missing'] == ids['stale'] == ids['ambiguous'] == 0 and not par['problems']
    return {'records': by_kind, 'ambiguous': amb, 'kinds_with_changed_fingerprint': changed_kinds, 'parents': par,
            'required_identities': ids, 'pre_audit_complete': True, 'final_r_dag_pass': final_pass,
            'status_note': 'the pre-audit ran; R-DAG passes only with zero missing / stale / ambiguous required identities and zero '
                           'parent problems (after the FINAL regeneration)',
            'outside_v2': outside, 'regeneration_order_after_FINAL': order,
            'required_parents': REQUIRED_PARENTS,
            'acceptance': 'missing / stale / ambiguous required current identities must be 0 after the FINAL regeneration; superseded '
                          'records are kept (listed above), never deleted'}


def source_dag_audit_entry() -> dict[str, Any]:
    import os
    from cultiv._outer import REPO_ROOT
    out = source_dag_audit()
    path = REPO_ROOT / 'code' / 'docs' / 'outer' / 'tcms_dag_audit.json'
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(out, indent=1, default=str) + '\n')
    os.replace(tmp, path)
    return {'records': out['records'], 'parents_problems': len(out['parents']['problems']), 'changed_kinds': sorted(out['kinds_with_changed_fingerprint']),
            'required': {k: out['required_identities'][k] for k in ('current', 'ambiguous', 'stale', 'missing')},
            'final_r_dag_pass': out['final_r_dag_pass']}


def zdeform_probe(d: int, c: int, side: str, cand: str, *, level: str = 'D2', unit: int = 30) -> dict[str, Any]:
    """DIAGNOSTIC ONLY of a family OUTSIDE the approved TCMS domain (never adopted, never a certificate): P's Z tiles
    touching the face may be replaced during the merge by u . Z(S'), S' one or two strip qubits within Chebyshev
    distance 1 of u's support (realisable only by an approved sigma closure extension -- not decided here), which
    removes u from U.  Algebra only (R-a / R-b by the MILP with u_k + z_j <= 1, the direct decision of the merged
    code); used to make the open question concrete."""
    dom = seam_domain(d, c, side, cand, level)
    if dom['status'] != 'ok':
        return {'status': dom['status']}
    pw = dom['pw']
    sset = set(dom['strip'])
    pdat = {_k(x) for x in pw.data}
    reg = set(dom['region'])
    face = {q for q in pdat if any(s in reg and s not in pdat for s in _diag(q))}
    ext, repl = [], []
    utiles = [t for t in pw.tiles if t.basis == 'Z']
    for k_, u in enumerate(utiles):
        if u.measure is None or not any(_k(q) in face for q, _ in u.pauli):
            continue
        near = sorted(q for q in sset if any(max(abs(q[0] - x[0]), abs(q[1] - x[1])) <= 1 for x, _ in u.pauli))
        for w in (1, 2):
            for sub in itertools.combinations(near, w):
                ext.append(ci.Tile(ci.pauli(list(u.pauli) + [(q, 'Z') for q in sub]), _k(u.measure)))
                repl.append(k_)
    base_n = len(dom['zc'])
    dom2 = dict(dom, zc=list(dom['zc']) + ext)
    alg = _Alg(dom2)
    rmap = {base_n + i: r for i, r in enumerate(repl)}

    def u_without(sel):
        gone = {rmap[j] for j in sel if j in rmap}
        return [v for i, v in enumerate(alg.u) if i not in gone]

    def rb_bad(sel):
        piv, _ = _elim_combos(u_without(sel) + [alg.t])
        return [[j for i, j in enumerate(sel) if (y >> i) & 1] for v, y in alg.pi(sel) if _reduce(piv, v)[0]]

    def ra(sel):
        piv, _ = _elim_combos([v for v, _ in alg.pi(sel)] + u_without(sel))
        return _reduce(piv, alg.t)[0] == 0
    cuts, nogoods, tried = [], [], []
    for it in range(unit):
        sel = _milp_repl(alg, cuts, nogoods, rmap)
        if sel is None:
            return {'status': 'no_solution_under_cuts', 'iterations': it, 'n_ext': len(ext), 'tried': tried[-6:],
                    'scope': 'diagnostic of an unapproved family; not a certificate'}
        bad = rb_bad(sel)
        if bad:
            cuts += [b for b in bad if b not in cuts]
            tried.append({'it': it, 'stage': 'r_b_cut'})
            continue
        gone = {rmap[j] for j in sel if j in rmap}
        pw2 = ci.Code(pw.name, pw.data, tuple(t for i, t in enumerate(utiles) if i not in gone) + tuple(t for t in pw.tiles if t.basis != 'Z'),
                      pw.logical_x, pw.logical_z, pw.rect)
        z_new = [dom2['zc'][j] for j in sel]
        r = tcms_algebra(pw2, dom['nw'], dom['strip'], z_new)
        ok = r.get('status') == 'evaluated' and r['direct_decision']
        tried.append({'it': it, 'stage': 'algebra', 'r_a': ra(sel), 'direct': r.get('direct_decision'), 'k': r.get('k'), 'in_span': r.get('in_span'),
                      'n_sel': len(sel), 'n_replaced': len(gone)})
        if ok:
            return {'status': 'algebraic_design_found', 'iterations': it + 1, 'n_replaced': len(gone), 'n_z_new': len(sel),
                    'replaced_tiles': [ci.pj(utiles[i].pauli) for i in sorted(gone)], 'in_span': r['in_span'], 'k': r['k'],
                    'scope': 'algebra only of an UNAPPROVED family (no hardware, distance, instrument); never adopted'}
        nogoods.append(list(sel))
    return {'status': 'unresolved', 'iterations': unit, 'tried': tried[-6:], 'scope': 'diagnostic of an unapproved family'}


def _milp_repl(alg: _Alg, cuts, nogoods, rmap: dict[int, int]) -> list[int] | None:
    """``_milp`` with replacement rows: u_k may not be used when an extension of u_k is selected."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix
    J, K = len(alg.a), len(alg.u)
    ns, npn = len(alg.strip), len(alg.pn)
    Q = ns + npn
    nv = 2 * J + K + Q
    eq = lil_matrix((Q, nv))
    rhs = np.zeros(Q)
    deg = np.zeros(Q)
    for j in range(J):
        for i in range(ns):
            if (alg.a[j] >> i) & 1:
                eq[i, J + j] = 1
                deg[i] += 1
        for i in range(npn):
            if (alg.b[j] >> i) & 1:
                eq[ns + i, J + j] = 1
                deg[ns + i] += 1
    for k_, uv in enumerate(alg.u):
        for i in range(npn):
            if (uv >> i) & 1:
                eq[ns + i, 2 * J + k_] = 1
                deg[ns + i] += 1
    for i in range(Q):
        eq[i, 2 * J + K + i] = -2
        if i >= ns and (alg.t >> (i - ns)) & 1:
            rhs[i] = 1
    sites: dict[tuple, list[int]] = {}
    for j, t in enumerate(alg.dom['zc']):
        sites.setdefault(_k(t.measure), []).append(j)
    n_in = J + len(sites) + len(rmap) + len(cuts) + len(nogoods)
    ineq = lil_matrix((n_in, nv))
    lb_, ub_ = [], []
    r = 0
    for j in range(J):
        ineq[r, J + j], ineq[r, j] = 1, -1
        lb_.append(-np.inf)
        ub_.append(0)
        r += 1
    for js in sites.values():
        for j in js:
            ineq[r, j] = 1
        lb_.append(-np.inf)
        ub_.append(1)
        r += 1
    for j, k_ in rmap.items():
        ineq[r, j], ineq[r, 2 * J + k_] = 1, 1
        lb_.append(-np.inf)
        ub_.append(1)
        r += 1
    for cset in cuts:
        for j in cset:
            ineq[r, j] = 1
        lb_.append(-np.inf)
        ub_.append(len(cset) - 1)
        r += 1
    for s_ in nogoods:
        ss = set(s_)
        for j in range(J):
            ineq[r, j] = -1 if j in ss else 1
        lb_.append(1 - len(ss))
        ub_.append(np.inf)
        r += 1
    cons = [LinearConstraint(eq.tocsr(), rhs, rhs), LinearConstraint(ineq.tocsr(), np.array(lb_), np.array(ub_))]
    ub = np.concatenate([np.ones(2 * J + K), np.maximum(deg // 2 + 1, 1)])
    res = milp(np.concatenate([np.ones(J), np.zeros(J + K + Q)]), constraints=cons, integrality=np.ones(nv),
               bounds=Bounds(np.zeros(nv), ub), options={'time_limit': 300.0, 'disp': False})
    if res.x is None:
        return None
    return [j for j in range(J) if res.x[j] > 0.5]


def tcms_reconstruct(d: int, c: int, side: str, design_tuple: dict[str, Any], *, n_code: ci.Code | None = None) -> dict[str, Any]:
    """PO7: the design rebuilt from its tuple alone (candidate, level, Z_new centres); the judge recomputes the
    structural decision and the code digest."""
    dom = seam_domain(d, c, side, design_tuple['cand'], design_tuple['level'], n_code=n_code)
    if dom['status'] != 'ok':
        return {'ok': False, 'reason': dom['status']}
    by_c = {(_k(t.measure), t.pauli): j for j, t in enumerate(dom['zc'])}
    try:
        want = [(_k(tuple(cen)), ci.pk(sup)) for cen, sup in design_tuple['z_new']]
    except (TypeError, ValueError):
        return {'ok': False, 'reason': 'malformed design tuple'}
    if any(x not in by_c for x in want):
        return {'ok': False, 'reason': 'Z_new (centre, support) outside the domain'}
    ev = evaluate_design(dom, [by_c[x] for x in want], heavy=False)
    if not ev['ok']:
        return {'ok': False, 'reason': ev.get('reason')}
    return {'ok': True, 'code_digest': ci._sha(str((ev['_code'].data, ev['_code'].tiles))), 'structure': ev['structure']}


# ══ Part 7 (plan-33 rev 15, R3A / R3B / R6 / R10): the actual instance ═══════════════════════════════════════════
#
# (S3) ``FourProduction`` -- a fork of ``sfc.Production`` (``sfc`` unchanged) with one memory per neighbour N / S / E
#      / W.  Time axis: the first IC attempt starts at T0 = max_s off_s; neighbour s starts at start_s = T0 - off_s
#      (independent of k) and runs every layer from then on, failed attempts included.  The local attempt length is
#      A = fixed_stream(d, c)['n_ic_layers']; failed attempt j occupies [T0 + j A, T0 + (j + 1) A) and holds the
#      fixed-stream block [0, A) byte for byte; T_success = T0 + k A, B_open_global = T_success + A, B_prep_global =
#      T_success + n_layers.  The selected N_s is stopped at the merge start (a round boundary reached by a finite
#      P wait w = (6 - phi) mod 6 <= 5) and resumed from phase 0 after the split.
# (S2) ``prefix_contract`` -- the S_act generators of the junction (compiler open flows / production generator map)
#      in connected-body numbering, moved to the master stream by ``connected_to_master`` (the ``_contract`` g_of
#      rule), decided exactly on the assembled noiseless circuit (opposite sign must fail) and compared with the
#      boundary snapshot (R_mapped xor R_snap in the record-only span); any failure: ``blocked_prefix_map``.
# (S4) ``to_physical`` -- relabel: ``fg._h_conjugate`` (self-inverse); BA: real H layers H1 / H2 on P's data; the
#      work digest and the physical digest are linked and re-verified byte for byte.
# (S5) ``actual_instance`` -- the physical-frame program (prefix, G_pad reset / round, H1, pre-merge round, wait,
#      strip, merge rounds = to_physical(rc), strip, post round with N resumed, H2), decomposition (spectators
#      disjoint), the P-N part's complete flow space with the physical contract (``phys_contract``) and the ideal
#      instrument (measured = exactly the target, every commuting product transmitted to the same output logical).
# (S6) the work-frame comparison circuit C_cmp (window harness kept, body = to_work of the physical rounds) and the
#      ledger frame correspondence; C_cmp is never production evidence.

SIDE_ORDER = ('N', 'S', 'E', 'W')
PERIOD = 6
ACTUAL_OFFSETS = {'N': 0, 'S': 2, 'E': 4, 'W': 5}         # nonzero neighbour phases of the actual-instance programs
SYM_STRIDE = 10 ** 6                                     # disjoint tracker-id ranges of the four neighbour trackers


class BlockedPath(ToolError):
    """A tool path that cannot be completed (never a candidate failure, never a certificate)."""

    def __init__(self, status: str, reason: str):
        super().__init__(f'{status}: {reason}')
        self.status, self.reason = status, reason


class TemplateMemory:
    """A neighbour memory replaying a fixed per-layer schedule (``template(t)`` -> stim instructions); the interface
    of ``sfc.NeighbourMemory`` (``next_layer``, ``stop``, ``layers_done``, ``completions``).  Used for the
    ``_retry`` toy comparison only."""

    def __init__(self, template, period: int = PERIOD, *, by_measurement: bool = False):
        self.template, self.period, self.by_measurement = template, period, by_measurement
        self.layers_done, self.stopped, self.completions = 0, False, []

    def next_layer(self) -> list:
        """The next layer; a round completes at its measurement layer (``by_measurement``, read off the emitted
        operations) or every ``period`` layers."""
        from cultiv._construction import _surface_finish_circuit as sfc
        if self.stopped:
            return []
        ops = []
        for inst in self.template(self.layers_done):
            ops += sfc.parse_instructions([inst], tag='new').blocks[0]
        self.layers_done += 1
        done = any(sfc._n_meas(o.name, o.targets) for o in ops) if self.by_measurement else self.layers_done % self.period == 0
        if done:
            self.completions.append(self.layers_done)
        return ops

    def stop(self) -> None:
        self.stopped = True


class FourProduction:
    """Global stream with the four neighbour memories merged into every layer (see the Part 7 comment)."""

    def __init__(self, q2i: dict[Any, int], memories: dict[str, Any], offsets: dict[str, int], *, variant: str | None = None):
        from cultiv._construction import _surface_finish_circuit as sfc
        self.q2i = q2i
        self.mem = dict(memories)
        self.off = {s: int(offsets.get(s, 0)) for s in self.mem}
        self.variant = variant
        self.T0 = max(self.off.values()) if self.off else 0
        self.start = {s: self.T0 - self.off[s] for s in self.mem}
        self.stream = sfc.Stream()
        self.symmap: dict[int, int] = {}
        self.segments: list[dict[str, Any]] = []
        self.marks: dict[str, int] = {}
        self.active: list[list[str]] = []                # per global layer: the neighbours that ran
        self.retired: dict[str, list] = {}               # stopped memories (selected N_s before its resume)
        self.events: list[dict[str, Any]] = []
        self.hold: set = set()                          # negative variant only: neighbours held back

    def layer(self) -> int:
        return self.stream.n_layers()

    def _nt_ops(self) -> list:
        t = self.layer()
        ops, act = [], []
        for s in SIDE_ORDER:
            m = self.mem.get(s)
            if m is None or t < self.start[s] or m.stopped or s in self.hold:
                continue
            ops += [op.copy() for op in m.next_layer()]
            act.append(s)
        self.active.append(act)
        return ops

    def add_fixed(self, s, label: str, *, drop_observables: bool = True) -> list[int]:
        """``sfc.Production.add_fixed`` (same merge and record map rules; no injections)."""
        from cultiv._construction import _surface_finish_circuit as sfc
        start_layer, start_rec = self.layer(), self.stream.n_meas
        gmap: list[int] = []
        for block in s.blocks:
            ops = []
            for op in block:
                if op.name == 'OBSERVABLE_INCLUDE' and drop_observables:
                    continue
                o = op.copy()
                if o.tag == 'ann':
                    o.tag = 'ann_fixed'
                k = sfc._n_meas(o.name, o.targets)
                if k:
                    base = self.stream.n_meas + sum(sfc._n_meas(x.name, x.targets) for x in ops)
                    gmap.extend(base + j for j in range(k))
                o.targets = [('rec', gmap[t[1]]) if isinstance(t, tuple) and t[0] == 'rec' else t for t in o.targets]
                ops.append(o)
            self.stream.append_block(ops + self._nt_ops(), self.symmap)
        self.segments.append({'label': label, 'layers': [start_layer, self.layer()], 'records': [start_rec, self.stream.n_meas], 'kind': 'fixed'})
        return gmap

    def add_layers(self, layers: Sequence[list], label: str) -> list[int]:
        """New layers (ops tagged 'new'); returns the global record index of every record of these layers' own ops."""
        from cultiv._construction import _surface_finish_circuit as sfc
        start_layer, start_rec = self.layer(), self.stream.n_meas
        own: list[int] = []
        for layer in layers:
            base = self.stream.n_meas
            k = 0
            for op in layer:
                n_ = sfc._n_meas(op.name, op.targets)
                own.extend(base + k + j for j in range(n_))
                k += n_
            self.stream.append_block(list(layer) + self._nt_ops(), self.symmap)
        self.segments.append({'label': label, 'layers': [start_layer, self.layer()], 'records': [start_rec, self.stream.n_meas], 'kind': 'new'})
        return own

    def idle(self, n: int, label: str) -> None:
        if n:
            self.add_layers([[] for _ in range(n)], label)

    def mark(self, label: str) -> None:
        self.marks[label] = self.layer()

    def stop(self, side: str) -> None:
        self.mem[side].stop()
        self.events.append({'side': side, 'event': 'stop', 'layer': self.layer()})

    def resume(self, side: str, memory) -> None:
        self.retired.setdefault(side, []).append(self.mem[side])
        self.mem[side] = memory
        self.start[side] = self.layer()
        self.events.append({'side': side, 'event': 'resume', 'layer': self.layer()})

    def circuit(self, *, noiseless: bool = True) -> stim.Circuit:
        from cultiv._construction import _surface_finish_circuit as sfc
        c = sfc.stream_to_circuit(self.stream)
        return c.without_noise() if noiseless else c


def _sub_stream(s, lo: int, hi: int):
    """The blocks [lo, hi) of a fixed stream (records re-based to the slice; only legal when no op of the slice
    refers to an earlier record, which holds for the IC block [0, A))."""
    from cultiv._construction import _surface_finish_circuit as sfc
    out = sfc.Stream()
    for block in s.blocks[lo:hi]:
        out.blocks.append([op.copy() for op in block])
    return out


def _ops_digest(blocks: Sequence[Sequence[Any]], rec_of=None) -> str:
    """Canonical digest of fixed ops (annotations included, observables excluded), record targets mapped by
    ``rec_of`` (global -> local) when given."""
    rows = []
    for block in blocks:
        row = []
        for op in block:
            if op.name == 'OBSERVABLE_INCLUDE':
                continue
            tg = [('rec', rec_of(t[1]) if rec_of else t[1]) if isinstance(t, tuple) and t[0] == 'rec' else t for t in op.targets]
            row.append(f'{op.name}|{op.args}|{tg}')
        rows.append(row)
    return ci._sha(json.dumps(rows, default=str))


def fixed_block_digest(fx: dict[str, Any], A: int) -> str:
    return _ops_digest(fx['stream'].blocks[:A])


def production_schedule(fx: dict[str, Any], memories: dict[str, Any], offsets: dict[str, int], k: int, *,
                        q2i: dict[Any, int] | None = None, variant: str | None = None,
                        side_qubits: dict[str, set] | None = None) -> dict[str, Any]:
    """The attempt part of the four-neighbour production: pre-roll [0, T0) (neighbours only), k failed attempts (the
    fixed IC block [0, A) each, records kept and never used), the successful fixed stream (IC -> reset -> Escape).
    ``variant`` (negative controls only): 'global_A' (block length = the global B_open), 'block_length' (one layer
    more), 'rev13' (the revision-13 start formula: neighbours start at L0 - off_s with L0 = max off + k A),
    'stop_failed' (neighbours held during the failed attempts)."""
    A = fx['n_ic_layers']
    prod = FourProduction(dict(q2i or {}), memories, offsets)
    prod.side_qubits = dict(side_qubits or {})
    if variant == 'rev13':
        prod.start = {s: prod.T0 + k * A - o for s, o in prod.off.items()}
    blk_len = {'global_A': prod.T0 + A, 'block_length': A + 1}.get(variant, A)
    prod.idle(prod.T0, 'pre_roll')
    failed = []
    for j in range(k):
        if variant == 'stop_failed':
            prod.hold = set(prod.mem)
        lo = prod.layer()
        gm = prod.add_fixed(_sub_stream(fx['stream'], 0, min(blk_len, fx['n_layers'])), f'failed_attempt_{j}', drop_observables=True)
        failed.append({'j': j, 'layers': [lo, prod.layer()], 'gmap': gm})
        if blk_len > fx['n_layers']:
            prod.idle(blk_len - fx['n_layers'], f'failed_attempt_{j}_pad')
            failed[-1]['layers'][1] = prod.layer()
        prod.hold = set()
    t_success = prod.layer()
    gmap = prod.add_fixed(fx['stream'], 'IC+reset+Escape')
    table = {'T0': prod.T0, 'start_s': dict(prod.start), 'A': A, 'k': k, 'T_success': t_success,
             'B_open_global': t_success + A, 'B_prep_global': t_success + fx['n_layers'], 'offsets': dict(offsets)}
    prod.marks.update(B_open=table['B_open_global'], B_prep=table['B_prep_global'])
    return {'prod': prod, 'gmap': gmap, 'failed': failed, 'table': table, 'variant': variant}


def schedule_problems(sch: dict[str, Any], fx: dict[str, Any], offsets: dict[str, int], k: int, *, n_measured: dict[str, int] | None = None) -> list[str]:
    """Independent re-derivation of the attempt schedule: the start table relations (local A vs global times), every
    failed block in place with the byte content of fixed_stream [0, A), the neighbours' elapsed layers off_s + k A at
    T_success (continuous through the failed attempts), their completions by the floor rule, their records in
    [T0, T_success) (``n_measured``: measured tiles per round, when known)."""
    prod, tb = sch['prod'], sch['table']
    A = fx['n_ic_layers']
    T0 = max(offsets.values()) if offsets else 0
    probs = []
    if tb['A'] != A:
        probs.append(f'A {tb["A"]} != local n_ic_layers {A}')
    if tb['T0'] != T0 or any(tb['start_s'][s] != T0 - o for s, o in offsets.items()):
        probs.append('start table differs from T0 = max off_s, start_s = T0 - off_s')
    if tb['T_success'] != T0 + k * A:
        probs.append(f'T_success {tb["T_success"]} != T0 + k A = {T0 + k * A}')
    if tb['B_open_global'] - tb['T_success'] != A or tb['B_prep_global'] - tb['T_success'] != fx['n_layers']:
        probs.append('global B_open / B_prep do not follow T_success + A / + n_layers')
    want = fixed_block_digest(fx, A)
    for f in sch['failed']:
        lo, hi = f['layers']
        if (lo, hi) != (T0 + f['j'] * A, T0 + (f['j'] + 1) * A):
            probs.append(f'failed attempt {f["j"]} occupies [{lo}, {hi}) not [T0 + jA, T0 + (j+1)A)')
            continue
        inv = {g: i for i, g in enumerate(f['gmap'])}
        blocks = [[op for op in prod.stream.blocks[t] if op.tag in ('fixed', 'ann_fixed')] for t in range(lo, hi)]
        if _ops_digest(blocks, lambda g: inv.get(g, -1)) != want:
            probs.append(f'failed attempt {f["j"]}: content differs from fixed_stream [0, A)')
    if len(sch['failed']) != k:
        probs.append(f'{len(sch["failed"])} failed blocks for k = {k}')
    for s, o in offsets.items():
        if s not in prod.mem and s not in prod.retired:
            continue
        ran = sum(1 for t in range(min(tb['T_success'], len(prod.active))) if s in prod.active[t])
        if ran != o + k * A:
            probs.append(f'{s}: {ran} layers elapsed at T_success, expected off_s + k A = {o + k * A}')
        gaps = [t for t in range(tb['start_s'][s], min(tb['T_success'], len(prod.active))) if s not in prod.active[t]]
        if gaps:
            probs.append(f'{s}: memory not running in {len(gaps)} layer(s) of [start_s, T_success) (first {gaps[0]})')
        m = (prod.retired.get(s) or [prod.mem[s]])[0]
        comp = [x for x in m.completions if x <= o + k * A]
        if len(comp) != (o + k * A) // PERIOD:
            probs.append(f'{s}: {len(comp)} completions by T_success, floor rule {(o + k * A) // PERIOD}')
        if n_measured is not None and s in n_measured:
            recs = _side_records(prod, s, T0, tb['T_success'])
            exp = sum(1 for x in m.completions if o < x <= o + k * A) * n_measured[s]
            if recs != exp:
                probs.append(f'{s}: {recs} neighbour records in [T0, T_success), expected {exp}')
    return probs


def _side_records(prod: FourProduction, side: str, lo: int, hi: int) -> int:
    """Measurement records of neighbour ``side``'s ops in global layers [lo, hi) (its own qubits)."""
    from cultiv._construction import _surface_finish_circuit as sfc
    qs = getattr(prod, 'side_qubits', {}).get(side)
    n = 0
    for t in range(lo, hi):
        for op in prod.stream.blocks[t]:
            if op.tag != 'new':
                continue
            tq = {x if isinstance(x, int) else x[1] for x in op.targets if isinstance(x, int) or (isinstance(x, tuple) and x[0] in 'xyz')}
            if qs is not None and not tq <= qs:
                continue
            n += sfc._n_meas(op.name, op.targets)
    return n


def resource_ledger(sch: dict[str, Any], *, wait: int = 0) -> dict[str, Any]:
    """R10 (R/RX cumulative activation, user answer 2026-11-09): the failed blocks k A (local A), each neighbour's
    memory layers and its R / RX activations in [T0, T_success), and the P wait w."""
    prod, tb = sch['prod'], sch['table']
    led = {'failed_block_layers': tb['k'] * tb['A'], 'wait_layers': wait, 'neighbour_layers_failed_attempts': {},
           'neighbour_resets_failed_attempts': {}}
    for s in SIDE_ORDER:
        if s not in prod.off:
            continue
        led['neighbour_layers_failed_attempts'][s] = sum(1 for t in range(tb['T0'], tb['T_success']) if s in prod.active[t])
        qs = getattr(prod, 'side_qubits', {}).get(s)
        led['neighbour_resets_failed_attempts'][s] = sum(
            len([x for x in op.targets if isinstance(x, int)]) for t in range(tb['T0'], tb['T_success']) for op in prod.stream.blocks[t]
            if op.tag == 'new' and op.name in ('R', 'RX') and (qs is None or {x for x in op.targets if isinstance(x, int)} <= qs))
    return led


def ledger_problems(led: dict[str, Any], tb: dict[str, Any]) -> list[str]:
    probs = []
    if led['failed_block_layers'] != tb['k'] * tb['A']:
        probs.append('failed block layers != k A (local A)')
    for s, v in led['neighbour_layers_failed_attempts'].items():
        if v != tb['k'] * tb['A']:
            probs.append(f'{s}: {v} memory layers in [T0, T_success) != k A')
    if not 0 <= led['wait_layers'] < PERIOD:
        probs.append(f'wait {led["wait_layers"]} outside [0, 5]')
    return probs


def wait_layers(t: int, start: int) -> int:
    """The finite P wait: the selected neighbour's phase phi = (t - start) mod 6 at P's last pre-merge layer end
    t; w = (6 - phi) mod 6 <= 5 and t + w is a round boundary of N_s."""
    phi = (t - start) % PERIOD
    return (PERIOD - phi) % PERIOD


def wait_bound_exhaustive() -> dict[str, Any]:
    """Every phase phi in 0..5 and every P round-length residue 0..5: w <= 5 and t + w a round boundary."""
    bad = []
    for phi in range(PERIOD):
        for r in range(PERIOD):
            # P's pre-merge part ends at t = start + phi + 6 (r + 1) (r: the P round-length residue class); N_s phase phi
            start = r
            t = start + phi + PERIOD * (r + 1)
            w = wait_layers(t, start)
            if not (0 <= w <= 5 and (t + w - start) % PERIOD == 0):
                bad.append([phi, r, w])
    return {'ok': not bad, 'violations': bad, 'n_cases': PERIOD * PERIOD}


def derived_states(prod: FourProduction, tb: dict[str, Any], marks: dict[str, int], *, frame_of=None) -> dict[str, Any]:
    """The boundary-state table read off the actual memories (completions, layers, stop / resume events), on each
    neighbour's own time axis (global time minus start_s)."""
    out: dict[str, Any] = {}
    stop = {e['side']: e['layer'] for e in prod.events if e['event'] == 'stop'}
    resume = {e['side']: e['layer'] for e in prod.events if e['event'] == 'resume'}
    for b, t in marks.items():
        row = {}
        for s in SIDE_ORDER:
            if s not in prod.off:
                continue
            first = (prod.retired.get(s) or [prod.mem[s]])[0]
            st0 = tb['T0'] - prod.off[s]
            ran = lambda lo, hi, s=s: sum(1 for x in range(lo, min(hi, len(prod.active))) if s in prod.active[x])
            wait_f = ran(tb['T0'], tb['T_success'])
            if s in stop and t > stop[s]:
                L = ran(st0, stop[s])
                if s in resume and t > resume[s]:
                    since = ran(resume[s], t)
                    comp_r = [x for x in prod.mem[s].completions if x <= since]
                    ph = since - (comp_r[-1] if comp_r else 0)
                    row[s] = {'status': 'resumed', 'layers_before_stop': L, 'layers': since, 'completed_rounds': len(comp_r),
                              'phase': ph, 'pending_round': ph != 0, 'wait_layers_failed_attempts': wait_f, 'layers_per_round': PERIOD}
                else:
                    comp = [x for x in first.completions if x <= L]
                    row[s] = {'status': 'stopped', 'layers': L, 'completed_rounds': len(comp), 'phase': L - (comp[-1] if comp else 0),
                              'pending_round': L - (comp[-1] if comp else 0) != 0, 'wait_layers_failed_attempts': wait_f, 'layers_per_round': PERIOD}
                continue
            L = ran(st0, t)
            comp = [x for x in first.completions if x <= L]
            ph = L - (comp[-1] if comp else 0)
            row[s] = {'layers': L, 'completed_rounds': len(comp), 'phase': ph, 'pending_round': ph != 0,
                      'wait_layers_failed_attempts': wait_f, 'layers_per_round': PERIOD}
        out[b] = {'frame': frame_of(b) if frame_of else 'original', 'neighbours': row}
    return out


def _toy_fixed() -> dict[str, Any]:
    """A toy fixed stream: IC [R 0 1; CX 0 1; M 1] (A = 3, every qubit first touched by a reset), loser reset R 1,
    suffix M 0."""
    from cultiv._construction import _surface_finish_circuit as sfc
    st = sfc.parse_instructions(list(stim.Circuit('R 0 1\nTICK\nCX 0 1\nTICK\nM 1\nTICK\nR 1\nTICK\nM 0').flattened()), tag='fixed')
    return {'stream': st, 'n_ic_layers': 3, 'n_layers': st.n_layers()}


def _toy_memory(q: int) -> TemplateMemory:
    """A six-layer memory round on one qubit: R, four idle layers, M (one record per round)."""
    return TemplateMemory(lambda t: list(stim.Circuit({0: f'R {q}', PERIOD - 1: f'M {q}'}.get(t % PERIOD, ''))), by_measurement=True)


TOY_OFFSETS = ({'N': 0, 'S': 0, 'E': 0, 'W': 0}, {'N': 0, 'S': 2, 'E': 4, 'W': 5}, {'N': 5, 'S': 0, 'E': 3, 'W': 1})
TOY_SIDE_Q = {'N': 10, 'S': 11, 'E': 12, 'W': 13}


def _toy_schedule(off: dict[str, int], k: int, variant: str | None = None) -> dict[str, Any]:
    return production_schedule(_toy_fixed(), {s: _toy_memory(q) for s, q in TOY_SIDE_Q.items()}, off, k, variant=variant,
                               side_qubits={s: {q} for s, q in TOY_SIDE_Q.items()})


def _noise_covers(prod: FourProduction, lo: int, hi: int, p: float = 1e-3) -> list[str]:
    """R6: every neighbour op in [lo, hi) is noised (``sfc.apply_noise``, the production noise of 'new' ops)."""
    from cultiv._construction import _surface_finish_circuit as sfc
    noisy = sfc.apply_noise(prod.stream, p)
    probs = []
    for t in range(lo, hi):
        qs = {x for op in prod.stream.blocks[t] if op.tag == 'new' for x in op.targets if isinstance(x, int)}
        nz = {x for op in noisy.blocks[t] if op.name in sfc._NOISE for x in op.targets if isinstance(x, int)}
        if qs - nz:
            probs.append(f'layer {t}: neighbour qubits {sorted(qs - nz)} without noise')
    return probs


def retry_toy_comparison() -> dict[str, Any]:
    """S3 against the approved retry path (``_retry.toy_fixtures`` toy, no artifact): on ``_retry.toy_retry_spec`` the
    FourProduction schedule (one neighbour = the toy's N_T template, offset 0, the success block up to B_conv) has
    the same N_T operations and the same block operations as ``_retry.retry_spec`` in every layer before B_conv',
    and the same ``restart_rule`` decision, for k = 0, 1, 2."""
    from cultiv._construction import _surface_finish_circuit as sfc
    from cultiv._outer import _retry as rt
    base = rt.toy_retry_spec()
    nt = frozenset({2})
    split = [rt.split_ops(L, nt) for L in base.layers]
    template = rt.nt_template([x[1] for x in split])
    A, bconv = base.boundaries['B_open'], base.boundaries['B_conv']
    insts = []
    for t in range(bconv):
        insts += [inst for inst in split[t][0]]
        insts.append(stim.CircuitInstruction('TICK', [], []))
    st = sfc.parse_instructions(insts[:-1], tag='fixed')
    while st.n_layers() < bconv:
        st.append_block([])
    fx = {'stream': st, 'n_ic_layers': A, 'n_layers': st.n_layers()}
    rows = {}
    for k in (0, 1, 2):
        spec_k, rep = rt.retry_spec(base, k, nt)
        sch = production_schedule(fx, {'N': TemplateMemory(template)}, {'N': 0}, k)
        ours = [list(L) for L in layers(sch['prod'].circuit())]
        n = bconv + k * A
        ours += [[] for _ in range(n - len(ours))]
        theirs = spec_k.layers[:n]
        nt_ours = rt.canon_layers([rt.split_ops(L, nt)[1] for L in ours[:n]])
        nt_theirs = rt.canon_layers([rt.split_ops(L, nt)[1] for L in theirs])
        blk_ours = rt.canon_layers([rt.split_ops(L, nt)[0] for L in ours[:n]])
        blk_theirs = rt.canon_layers([rt.split_ops(L, nt)[0] for L in theirs])
        rule = rt.restart_rule([rt.split_ops(L, nt)[0] for L in ours[sch['table']['T0']:sch['table']['T0'] + A]], A)
        rows[k] = {'nt_layers_equal': nt_ours == nt_theirs, 'block_layers_equal': blk_ours == blk_theirs,
                   'restart_rule_equal': rule['status'] == rep['restart_rule']['status'], 'restart_rule': rule['status']}
    return {'rows': rows, 'ok': all(all(v for kk, v in r.items() if kk != 'restart_rule') for r in rows.values())}


def _toy_program(off: dict[str, int], k: int, *, ba: bool = True, selected: str = 'N', variant: str | None = None) -> dict[str, Any]:
    """The toy attempt schedule continued to the end of the program: G_pad (2 layers), H1 (BA), one pre-merge round
    (3 layers), the wait w, merge (selected N stopped; 7 layers), split (6 layers, N resumed from phase 0), H2 (BA)."""
    sch = _toy_schedule(off, k)
    prod = sch['prod']
    P = lambda name: [[sfc_op(name, [0, 1])]]
    marks = {'B_open': sch['table']['B_open_global'], 'B_prep': sch['table']['B_prep_global']}
    seg = {'prefix': sch['table']['A'], 'escape': _toy_fixed()['n_layers'] - sch['table']['A']}
    prod.add_layers(P('I') * 2, 'g_pad')
    seg['g_pad'] = 2
    marks['B_P'] = prod.layer()
    if ba:
        prod.add_layers(P('H'), 'h1')
        seg['h1'] = 1
        marks['B_H1'] = prod.layer()
    prod.add_layers(P('I') * 3, 'pre_merge')
    w = wait_layers(prod.layer(), prod.start[selected])
    if variant == 'no_wait':
        w = 0
    prod.idle(w, 'wait')
    seg['pre_merge'] = 3 + w
    marks['B_merge_start'] = prod.layer()
    if variant != 'merge_without_stop':
        prod.stop(selected)
    prod.add_layers(P('I') * 7, 'merge')
    seg['merge'] = 7
    marks['B_merge_end'] = prod.layer()
    prod.resume(selected, _toy_memory(TOY_SIDE_Q[selected]) if variant != 'resume_phase' else _shifted_memory(TOY_SIDE_Q[selected], 2))
    prod.add_layers(P('I') * 6, 'split')
    seg['split'] = 6
    marks['B_split_end'] = prod.layer()
    if ba:
        prod.add_layers(P('H'), 'h2')
        seg['h2'] = 1
        marks['B_H2'] = prod.layer()
    in_h = {'B_H1', 'B_merge_start', 'B_merge_end', 'B_split_end'} if ba else set()
    got = derived_states(prod, sch['table'], marks, frame_of=lambda b: 'H' if b in in_h else 'original')
    return {'sch': sch, 'marks': marks, 'seg': seg, 'wait': w, 'got': got}


def _shifted_memory(q: int, shift: int) -> TemplateMemory:
    m = _toy_memory(q)
    tmpl = m.template
    m.template = lambda t: tmpl(t + shift)
    return m


def sfc_op(name: str, qs: Sequence[int]):
    from cultiv._construction import _surface_finish_circuit as sfc
    return sfc.Op(name, list(qs), [], 'new')


def schedule_controls() -> dict[str, Any]:
    """S3 / R6 / R10 regressions (toy fixed stream, four toy neighbour memories, no artifact): the start table, A and
    the failed-block digest invariant over three offsets x k in {0, 1, 2}; elapsed off_s + k A, completions, records,
    noise and the R10 ledger of [T0, T_success); the ``_retry`` toy comparison; the selected-neighbour table
    (``boundary_states_selected``) equal to the one read off the memories; the wait bound; negatives: A set to the
    global B_open, a block of another length, the revision-13 start formula, neighbours stopped during the failed
    attempts, no wait (merge off a round boundary), a merge without stopping N_s, a resume at the wrong phase."""
    from cultiv._outer import _four_timeline as tl
    fx = _toy_fixed()
    rows, a_set, dig_set = {}, set(), set()
    probs = []
    for i, off in enumerate(TOY_OFFSETS):
        for k in (0, 1, 2):
            sch = _toy_schedule(off, k)
            p = schedule_problems(sch, fx, off, k, n_measured={s: 1 for s in TOY_SIDE_Q})
            tb = sch['table']
            p += _noise_covers(sch['prod'], tb['T0'], tb['T_success'])
            led = resource_ledger(sch)
            p += ledger_problems(led, tb)
            a_set.add(tb['A'])
            for f in sch['failed']:
                inv = {g: j for j, g in enumerate(f['gmap'])}
                blocks = [[op for op in sch['prod'].stream.blocks[t] if op.tag in ('fixed', 'ann_fixed')] for t in range(*f['layers'])]
                dig_set.add(_ops_digest(blocks, lambda g: inv.get(g, -1)))
            prog = _toy_program(off, k)
            exp = tl.boundary_states_selected(tb['A'], k, prog['seg'], ba=True, selected='N', offsets=off)
            p += [f'states: {x}' for x in tl.state_problems(exp, prog['got'])]
            rows[f'off{i}_k{k}'] = {'problems': p[:6], 'table': {kk: v for kk, v in tb.items() if kk != 'offsets'}, 'wait': prog['wait'],
                                    'ledger': led}
            probs += [f'off{i} k{k}: {x}' for x in p[:4]]
    inv_ok = len(a_set) == 1 and len(dig_set) == 1 and dig_set == {fixed_block_digest(fx, fx['n_ic_layers'])}
    if not inv_ok:
        probs.append(f'A {sorted(a_set)} / failed-block digests {len(dig_set)} not invariant')
    rt = retry_toy_comparison()
    if not rt['ok']:
        probs.append(f'_retry toy comparison: {rt["rows"]}')
    wb = wait_bound_exhaustive()
    if not wb['ok']:
        probs.append(f'wait bound violated: {wb["violations"][:3]}')
    off = TOY_OFFSETS[1]
    neg = {}
    for v in ('global_A', 'block_length', 'rev13', 'stop_failed'):
        neg[v] = bool(schedule_problems(_toy_schedule(off, 2, variant=v), fx, off, 2, n_measured={s: 1 for s in TOY_SIDE_Q}))
    for v in ('no_wait', 'merge_without_stop', 'resume_phase'):
        prog = _toy_program(off, 1, variant=v)
        exp = tl.boundary_states_selected(prog['sch']['table']['A'], 1, prog['seg'], ba=True, selected='N', offsets=off)
        neg[v] = bool(tl.state_problems(exp, prog['got'])) or (v == 'no_wait' and prog['got']['B_merge_start']['neighbours']['N']['phase'] != 0)
    return {'rows': rows, 'problems': probs, 'negatives': neg, 'misses': [k for k, x in neg.items() if not x],
            'retry_toy': rt, 'wait_bound': wb, 'invariant': {'A': sorted(a_set), 'n_block_digests': len(dig_set)}}


# ── frames (S4) ──

def to_physical(work: stim.Circuit, relabel: bool) -> stim.Circuit:
    """Work frame -> physical frame of a round: relabel (beta_N = Z) is the H conjugation of every qubit
    (``fg._h_conjugate``: CX reversed, R <-> RX, M <-> MX, MPP letters swapped); otherwise the identity.  BA never
    changes the round (its H layers are real gates on P's data, ``ba_layer``)."""
    from cultiv._outer import _four_geometry as fg
    _require_circuit(work, 'to_physical')
    return fg._h_conjugate(work) if relabel else work.copy()


def to_work(phys: stim.Circuit, relabel: bool) -> stim.Circuit:
    _require_circuit(phys, 'to_work')
    return to_physical(phys, relabel)                    # self-inverse


def phys_contract(ba: bool, relabel: bool) -> dict[str, Any]:
    """The work-frame contract {target Z_P Z_N, complement X_P X_N} moved to the physical (original) frame: relabel
    swaps both letters (H on every qubit), BA swaps P's letter (H on P only)."""
    sw = {'X': 'Z', 'Z': 'X', 'Y': 'Y'}
    lp = lambda a: sw[a] if relabel != ba else a
    ln = lambda b: sw[b] if relabel else b
    tgt = f'{lp("Z")}_P{ln("Z")}_N'
    comp = f'{lp("X")}_P{ln("X")}_N'
    return {'target': tgt, 'complement': comp, 'ba': ba, 'relabel': relabel, 'h_eff': ba != relabel,
            'consistent': comp in _commuting(tgt), 'work': {'target': 'Z_PZ_N', 'complement': 'X_PX_N'}}


def frame_link(work: stim.Circuit, *, ba: bool, relabel: bool) -> dict[str, Any]:
    _require_circuit(work, 'frame_link')
    phys = to_physical(work, relabel)
    return {'ba': ba, 'relabel': relabel, 'h_eff': ba != relabel, 'work_circuit': str(work), 'phys_circuit': str(phys),
            'work_digest': ci._sha(str(work)), 'phys_digest': ci._sha(str(phys)), 'h_layers': ['B_H1', 'B_H2'] if ba else []}


def frame_link_problems(link: dict[str, Any] | None, work_digest: str | None) -> list[str]:
    """P28: the stored physical round is re-derived byte for byte from the stored work round; the work digest is the
    adopted (realisation) digest; the inverse returns the work round; BA carries both H layers."""
    if not isinstance(link, dict):
        return ['physical frame link missing']
    probs = []
    for k in ('work_circuit', 'phys_circuit', 'work_digest', 'phys_digest'):
        if k not in link:
            probs.append(f'frame link without {k}')
    if probs:
        return probs
    if link['work_digest'] != work_digest or ci._sha(link['work_circuit']) != link['work_digest']:
        probs.append('work digest not linked to the adopted round')
    try:
        work = stim.Circuit(link['work_circuit'])
        phys = to_physical(work, bool(link.get('relabel')))
    except Exception as ex:                                      # a malformed stored circuit fails closed
        return probs + [f'frame link not re-derivable: {type(ex).__name__}']
    if str(phys) != link['phys_circuit'] or ci._sha(link['phys_circuit']) != link['phys_digest']:
        probs.append('physical round bytes differ from to_physical(work)')
    try:
        back = str(to_work(stim.Circuit(link['phys_circuit']), bool(link.get('relabel'))))
    except Exception as ex:                                      # malformed stored physical bytes fail closed
        return probs + [f'physical round not parseable: {type(ex).__name__}']
    if back != link['work_circuit']:
        probs.append('to_work(physical) does not return the work round')
    if bool(link.get('ba')) != (link.get('h_layers') == ['B_H1', 'B_H2']):
        probs.append('BA without its two H layers (or H layers without BA)')
    return probs


def phys_flow_problems(rc: dict[str, Any], relabel: bool) -> list[str]:
    """Every kept production flow and every primitive tile of the adopted round holds with its sign on the PHYSICAL
    round (letters swapped under relabel)."""
    from cultiv._construction import _exact_flow as ef
    from cultiv._outer import _four_geometry as fg
    phys = to_physical(rc['circuit'], relabel)
    n = phys.num_qubits
    sw = (lambda p: ci.pauli((q, {'X': 'Z', 'Z': 'X', 'Y': 'Y'}[b]) for q, b in p)) if relabel else (lambda p: p)
    ps = lambda p: fg._ps_keys(sw(p), rc['k2i'], n)
    probs = []
    for f in rc['kept_flows']:
        out = ps(f['end'])
        if not ef.exact_flow(phys, ps(f['start']), -out if f['sign'] else out, [rc['rec_map'][m] for m in f['ms']])['holds']:
            probs.append(f'physical kept flow {ci.pj(f["start"])} fails')
    one = stim.PauliString(n)
    for p in rc['primitives']:
        if not ef.exact_flow(phys, ps(p['tile']), one, [p['record']])['holds']:
            probs.append(f'physical primitive {ci.pj(p["tile"])} fails')
    return probs


def ideal_instrument_problems(flows: Sequence[tuple], n: int, log_in: dict[str, tuple[int, int]], log_out: dict[str, tuple[int, int]],
                              stabs_in: Sequence[tuple[int, int]], stabs_out: Sequence[tuple[int, int]], target: str) -> dict[str, Any]:
    """The ideal joint measurement of ``target`` (physical frame): exactly the target measured (``logical_instrument``)
    and every product commuting with it transmitted to the SAME product of the output logicals (modulo the input /
    output stabilisers and the target)."""
    li = logical_instrument(flows, n, log_in, stabs_in, target)
    full = [f[0] | (f[1] << n) | (f[2] << 2 * n) | (f[3] << 3 * n) for f in flows]
    vin = lambda a: a[0] | (a[1] << n)
    t_in = _prod_vec(log_in, target, n)
    t_out = _prod_vec(log_out, target, n)
    # the target must be an OUTPUT stabiliser of the program (1 -> T_out xor rec) before the output side may be
    # taken modulo it (a missing H2 leaves another product measured at the output)
    piv0, _ = _elim_combos(full + [vin(s) << 2 * n for s in stabs_out])
    target_out = _reduce(piv0, t_out << 2 * n)[0] == 0
    gens = full + [vin(s) for s in stabs_in] + [vin(s) << 2 * n for s in stabs_out] + [t_in, t_out << 2 * n]
    piv, _ = _elim_combos(gens)
    wrong = [] if target_out else ['target not an output stabiliser']
    for name in _commuting(target):
        if name == target:
            continue
        v = _prod_vec(log_in, name, n) | (_prod_vec(log_out, name, n) << 2 * n)
        if _reduce(piv, v)[0]:
            wrong.append(name)
    return {'ok': li['ok'] and not wrong, 'measured': li['measured'], 'complement_lost': li['complement_lost'],
            'mapped_wrong': wrong, 'target': target}


def _prod_vec(L: dict[str, tuple[int, int]], name: str, n: int) -> int:
    a, b = name[0], name[3]
    v = 0
    for letter, part in ((a, 'P'), (b, 'N')):
        if letter in 'XY':
            x, z = L['X_' + part]
            v ^= x | (z << n)
        if letter in 'ZY':
            x, z = L['Z_' + part]
            v ^= x | (z << n)
    return v


def _commuting(target: str) -> list[str]:
    anti = lambda a, b: a != 'I' and b != 'I' and a != b
    return [f'{a}_P{b}_N' for a in 'IXYZ' for b in 'IXYZ' if (a, b) != ('I', 'I')
            and (anti(a, target[0]) + anti(b, target[3])) % 2 == 0]


def ba_layer(qs: Sequence[int]) -> stim.Circuit:
    c = stim.Circuit()
    c.append('H', sorted(qs))
    c.append('TICK')
    return c


def frame_toy(ba: bool, relabel: bool, *, variant: str | None = None) -> dict[str, Any]:
    """Gate-level toy of the four (ba, relabel) combinations: P = qubit 0, N = qubit 1, ancilla 2; the work round
    measures Z_P Z_N (R a, CX P a, CX N a, M a).  The physical program is [H1] to_physical(work) [H2]; it must realise
    the physical contract (target measured, complement transmitted to itself).  Variants (negatives): 'h1_missing',
    'h2_missing', 'cx_not_reversed', 'untransformed' (the work round after the physical prefix), 'work_contract' (the
    work-frame contract judged on the physical body)."""
    work = stim.Circuit('R 2\nTICK\nCX 0 2\nTICK\nCX 1 2\nTICK\nM 2\nTICK')
    if variant == 'untransformed':
        phys = work.copy()
    elif variant == 'cx_not_reversed':
        phys = stim.Circuit()
        for inst in to_physical(work, relabel).flattened():
            if inst.name == 'CX':
                tg = inst.targets_copy()
                phys.append('CX', [t for a, b in zip(tg[::2], tg[1::2]) for t in (b, a)])
            else:
                phys.append(inst)
    else:
        phys = to_physical(work, relabel)
    prog = stim.Circuit()
    if ba and variant != 'h1_missing':
        prog += ba_layer([0])
    prog += phys
    if ba and variant != 'h2_missing':
        prog += ba_layer([0])
    con = phys_contract(ba, relabel) if variant != 'work_contract' else phys_contract(False, False)
    lg = {'X_P': (1, 0), 'Z_P': (0, 1), 'X_N': (2, 0), 'Z_N': (0, 2)}
    fsp = flow_space(prog)
    if fsp['status'] != 'complete':
        return {'ok': False, 'status': 'blocked', 'reason': fsp['reason']}
    r = ideal_instrument_problems(fsp['flows'], prog.num_qubits, lg, lg, [], [], con['target'])
    return dict(r, contract=con, status='certified' if r['ok'] else 'failed')


def frame_controls() -> dict[str, Any]:
    """S4: the four (ba, relabel) toys certify; five negatives are rejected (H1 missing, H2 missing, CX not reversed
    under relabel, the work round connected untransformed, work contract on the physical body); the stored frame link
    re-verifies and a tampered physical byte / a missing link is rejected."""
    pos, neg = {}, {}
    for ba in (False, True):
        for rl in (False, True):
            pos[f'ba{int(ba)}_relabel{int(rl)}'] = frame_toy(ba, rl)['ok']
    neg['h1_missing'] = not frame_toy(True, False, variant='h1_missing')['ok']
    neg['h2_missing'] = not frame_toy(True, True, variant='h2_missing')['ok']
    neg['cx_not_reversed'] = not frame_toy(False, True, variant='cx_not_reversed')['ok']
    neg['work_round_untransformed'] = not frame_toy(False, True, variant='untransformed')['ok']
    neg['work_harness_physical_body'] = not frame_toy(True, False, variant='work_contract')['ok']
    work = stim.Circuit('R 2\nTICK\nCX 0 2\nTICK\nCX 1 2\nTICK\nM 2\nTICK')
    link = frame_link(work, ba=True, relabel=True)
    pos['frame_link_reverifies'] = not frame_link_problems(link, ci._sha(str(work)))
    neg['phys_bytes_tampered'] = bool(frame_link_problems(dict(link, phys_circuit=link['phys_circuit'].replace('CX 2 0', 'CX 0 2')), ci._sha(str(work))))
    neg['frame_link_missing'] = bool(frame_link_problems(None, ci._sha(str(work))))
    neg['work_digest_unlinked'] = bool(frame_link_problems(link, 'other'))
    return {'positives': pos, 'negatives': neg, 'misses': [k for k, v in {**pos, **neg}.items() if not v]}


# ── the actual-instance assembler (S5) ──

MAX_FLOW_QUBITS = 2500                     # P-N part flow space (both paths); larger: blocked_flow_size (fail-closed)


def _circuit_ops(circ: stim.Circuit, idx: dict[int, int]) -> list[list]:
    """A TICK-separated circuit as layers of 'new' ops on global indices (trailing empty layer dropped)."""
    from cultiv._construction import _surface_finish_circuit as sfc
    _require_circuit(circ, '_circuit_ops')
    st = sfc.parse_instructions([i for i in circ.flattened() if i.name not in ('DETECTOR', 'OBSERVABLE_INCLUDE', 'QUBIT_COORDS')],
                                index_map=idx, tag='new')
    blocks = [list(b) for b in st.blocks]
    while blocks and not blocks[-1]:
        blocks.pop()
    return blocks


def _round_index_map(rc: dict[str, Any], q2i: dict[Any, int]) -> dict[int, int]:
    _require_round(rc, '_round_index_map')
    out = {}
    for i, k in rc['i2k'].items():
        out[i] = q2i.setdefault(_k(k), len(q2i))
    return out


# plan-33 rev 31-33 §3: the outer local-symbol adapter of the neighbour trackers (False: the original
# ``sfc.NeighbourMemory`` path; switched only after the operator's equivalence checks and an independent review)
LOCAL_SYMBOLS = False


class LocalSymMemory:
    """§3 local-symbol adapter of ``sfc.NeighbourMemory``: its tracker numbers records from 0 (local ids, small record
    masks) and every emitted op is COPIED with its ``syms`` and its ('sym', id) annotation targets moved by the
    original offset ``SYM_BASE + (slot + 1) SYM_STRIDE``, so the emitted ops equal those of the original path (the
    wrapped op objects are never changed).  A local id outside [0, SYM_STRIDE) fails closed (ToolError).  Exposed
    interface (the audited uses of a neighbour memory in this module): ``next_layer``, ``stop``, ``stopped``,
    ``layers_done``, ``completions``, ``rounds_done``, ``time_map``."""

    def __init__(self, code: ci.Code, q2i: dict[Any, int], state, corner: int, offset: int):
        from cultiv._construction import _surface_finish_circuit as sfc
        if state.n_rec != 0:
            raise ci.ToolError('local-symbol tracker must start at local id 0')
        self._mem = sfc.NeighbourMemory(code, q2i, state, corner=corner)
        self.offset = offset

    def _shift(self, s: int) -> int:
        if not 0 <= s < SYM_STRIDE:
            raise ci.ToolError(f'local tracker id {s} outside [0, {SYM_STRIDE}) (adapter range exceeded)')
        return s + self.offset

    def next_layer(self) -> list:
        out = []
        for op in self._mem.next_layer():
            o = op.copy()
            if o.syms is not None:
                o.syms = [self._shift(s) for s in o.syms]
            if any(isinstance(t, tuple) and t[0] == 'sym' for t in o.targets):
                o.targets = [('sym', self._shift(t[1])) if isinstance(t, tuple) and t[0] == 'sym' else t for t in o.targets]
            out.append(o)
        return out

    def stop(self) -> None:
        self._mem.stop()

    @property
    def stopped(self) -> bool:
        return self._mem.stopped

    @property
    def layers_done(self) -> int:
        return self._mem.layers_done

    @property
    def rounds_done(self) -> int:
        return self._mem.rounds_done

    @property
    def completions(self) -> list[int]:
        return self._mem.completions

    def time_map(self, wait_failed: int = 0):
        return self._mem.time_map(wait_failed)


def neighbour_memory(code: ci.Code, q2i: dict[Any, int], slot: int, corner: int, *, local_symbols: bool | None = None):
    """``sfc.NeighbourMemory`` of one neighbour with its own tracker (tracker ids in a disjoint range: slot 0-3 the
    four neighbours, slot 4 the resumed memory).  ``local_symbols`` (None: ``LOCAL_SYMBOLS``): False the original
    path (tracker ids from the offset), True ``LocalSymMemory`` (local ids moved to the same offset on emission)."""
    from cultiv._construction import _packed_certification as cert
    from cultiv._construction import _surface_finish_circuit as sfc
    use_local = LOCAL_SYMBOLS if local_symbols is None else bool(local_symbols)
    keys = sorted({_k(q) for q in code.data}, key=str)
    for k in keys + sorted({_k(t.measure) for t in code.tiles if t.measure is not None}, key=str):
        q2i.setdefault(k, len(q2i))
    st = cert.CssState(keys)
    offset = sfc.SYM_BASE + (slot + 1) * SYM_STRIDE
    if use_local:
        st.n_rec = 0
        mem = LocalSymMemory(code, q2i, st, corner, offset)
    else:
        st.n_rec = offset
        mem = sfc.NeighbourMemory(code, q2i, st, corner=corner)
    qs = {q2i[_k(q)] for q in code.data} | {q2i[_k(t.measure)] for t in code.tiles if t.measure is not None}
    return mem, qs


def _pn_subcircuit(prod: FourProduction, lo_of, keep: set) -> tuple[stim.Circuit, dict[int, int], list[int]]:
    """The ops on ``keep`` qubits at layers >= lo_of(qubits) (per-op cut), compacted to local indices; returns the
    circuit, the global -> local qubit map and the global index of every local record."""
    from cultiv._construction import _surface_finish_circuit as sfc
    loc: dict[int, int] = {}
    out = stim.Circuit()
    rec_g: list[int] = []
    g = 0
    for t, block in enumerate(prod.stream.blocks):
        for op in block:
            n_ = sfc._n_meas(op.name, op.targets)
            if op.tag in ('ann', 'ann_fixed') or op.name in sfc._NOISE:
                g += n_
                continue
            qs = [x if isinstance(x, int) else x[1] for x in op.targets if isinstance(x, int) or (isinstance(x, tuple) and x[0] in 'xyz')]
            if not qs or not set(qs) <= keep or t < lo_of(qs):
                g += n_
                continue
            tg = []
            for x in op.targets:
                if isinstance(x, int):
                    tg.append(loc.setdefault(x, len(loc)))
                elif x[0] == 'comb':
                    tg.append(stim.target_combiner())
                elif x[0] in 'xyz':
                    tg.append({'x': stim.target_x, 'y': stim.target_y, 'z': stim.target_z}[x[0]](loc.setdefault(x[1], len(loc))))
                else:
                    raise BlockedPath('blocked_decomposition', 'classically controlled op in the P-N part')
            out.append(op.name, tg, op.args)
            rec_g.extend(range(g, g + n_))
            g += n_
        out.append('TICK')
    return out, loc, rec_g


def _key_bits(pl, idx: dict[Any, int], loc: dict[int, int]) -> tuple[int, int]:
    x = z = 0
    for q, b in pl:
        i = loc[idx[_k(q)]]
        x |= (b in 'XY') << i
        z |= (b in 'ZY') << i
    return x, z


def actual_instance(d: int, c: int, side: str, *, m_work: ci.Code, rc: dict[str, Any], ba: bool, relabel: bool, strip: Sequence,
                    n_code: ci.Code, ctx_layout: dict[str, str] | None, k: int = 0, offsets: dict[str, int] | None = None,
                    merge_rounds: int | None = None, flow: bool = True, window: bool = True, local_symbols: bool | None = None,
                    return_internals: bool = False) -> dict[str, Any]:
    """The physical-frame program of one seam on the actual production prefix with the four neighbour memories and
    its certificates (see the Part 7 comment).  Never raises for a tool limit: every blocked path is returned with
    its status (blocked_prefix_map / blocked_neighbour_schedule / blocked_schedule / blocked_decomposition /
    blocked_flow_size / blocked_flow / blocked_window_*), never a candidate failure.  ``local_symbols`` selects the
    neighbour-tracker path of every memory (the four neighbours, the resumed one, the window's N round; None:
    ``LOCAL_SYMBOLS``); ``return_internals`` adds the private ``_internals`` (comparison only: never serialised,
    never in a digest)."""
    try:
        return _actual_instance(d, c, side, m_work=m_work, rc=rc, ba=ba, relabel=relabel, strip=strip, n_code=n_code, ctx_layout=ctx_layout,
                                k=k, offsets=offsets, merge_rounds=merge_rounds, flow=flow, window=window, local_symbols=local_symbols,
                                return_internals=return_internals)
    except BlockedPath as ex:
        return {'ok': False, 'status': ex.status, 'reason': ex.reason}


def _production_internals(prod: 'FourProduction', marks: dict[str, int], circ: stim.Circuit) -> dict[str, Any]:
    """The assembled program's internals for the path comparison (§3′): every stream op (name, targets, args, tag,
    syms), the symbol map, segments, marks, every memory's completions / layers_done / stopped (retired ones
    included), the stop / resume events and the circuit text."""
    mems = {s: [m] for s, m in prod.mem.items()}
    for s, old in prod.retired.items():
        mems[s] = list(old) + mems.get(s, [])
    return {'ops': [[(op.name, list(op.targets), list(op.args), op.tag, None if op.syms is None else list(op.syms)) for op in block]
                    for block in prod.stream.blocks],
            'symmap': dict(prod.symmap), 'segments': [dict(sg) for sg in prod.segments], 'marks': dict(marks),
            'memories': {s: [{'completions': list(m.completions), 'layers_done': m.layers_done, 'stopped': m.stopped} for m in ms]
                         for s, ms in mems.items()},
            'events': [dict(e) for e in prod.events], 'circuit': str(circ)}


def _actual_instance(d, c, side, *, m_work, rc, ba, relabel, strip, n_code, ctx_layout, k, offsets, merge_rounds, flow, window,
                     local_symbols=None, return_internals=False):
    from cultiv import _packed_contract as pc
    from cultiv._construction import _surface_finish as sf
    from cultiv._construction import _surface_finish_circuit as sfc
    from cultiv._outer import _four_geometry as fg
    from cultiv._outer import _four_interface as fi
    # P32: the actual program, its certificates, the window and the production seam all use the approved merge
    # round count (no shortened default)
    merge_rounds = fi.MERGE_ROUNDS if merge_rounds is None else merge_rounds
    _progress('assembly:start', d=d, c=c, side=side, k=k, merge_rounds=merge_rounds)
    fx = sfc.fixed_stream(d, c)
    smp = sfc.production_sampler(d)
    q2i: dict[Any, int] = {pc.key(q): i for q, i in smp.master_q2i.items()}
    gp = fg.candidate_patch(d, c, 0, 0)
    wrap_gp, rc_gp = adopted_gpad_round(d, c, gp)          # rc_gp: the round dict (never the status wrapper)
    p_keys = {_k(q) for q in gp['code'].data}
    if not p_keys <= set(q2i):
        raise BlockedPath('blocked_prefix_map', 'G_pad data keys outside the master stream frame')
    res = _cached_reservation(d)
    codes = {side: n_code}
    for s, cd in (ctx_layout or {}).items():
        if s != side and cd is not None:
            lv = layout_neighbour(d, s, cd, res)
            if lv['status'] == 'valid':
                codes[s] = lv['n']
    mems, sideq = {}, {}
    try:
        for i, s in enumerate(SIDE_ORDER):
            if s in codes:
                mems[s], sideq[s] = neighbour_memory(codes[s], q2i, i, c, local_symbols=local_symbols)
    except (ci.ToolError, sfc.ConstructionUnavailable) as ex:
        raise BlockedPath('blocked_neighbour_schedule', f'{type(ex).__name__}: {str(ex)[:160]}')
    off = {s: (offsets or ACTUAL_OFFSETS)[s] for s in mems}
    try:
        sch = production_schedule(fx, mems, off, k, q2i=q2i, side_qubits=sideq)
    except (ci.ToolError, sfc.ConstructionUnavailable) as ex:
        raise BlockedPath('blocked_neighbour_schedule', f'{type(ex).__name__}: {str(ex)[:160]}')
    prod, tb = sch['prod'], sch['table']
    sprobs = schedule_problems(sch, fx, off, k)
    if sprobs:
        raise BlockedPath('blocked_schedule', sprobs[0])
    if k:
        rule = _restart_rule_of(fx)
        if rule != 'first_touch_reset':
            raise BlockedPath('blocked_restart', f'restart rule {rule} (k >= 1 needs first-touch resets)')
    qi = lambda key: q2i.setdefault(_k(key), len(q2i))
    seg: dict[str, int] = {'prefix': tb['A'], 'escape': fx['n_layers'] - tb['A']}
    marks = {'B_open': tb['B_open_global'], 'B_prep': tb['B_prep_global']}
    p_idx = sorted(qi(q) for q in gp['code'].data)
    # G_pad reset layer and the adopted G_pad round (original frame)
    lo = prod.layer()
    prod.add_layers([[sfc_op('RX' if b == 'X' else 'R', [qi(q)]) for q, b in gp['resets']]], 'g_pad_reset')
    gp_map = _round_index_map(rc_gp, q2i)
    gp_ops = _circuit_ops(rc_gp['circuit'], gp_map)
    prod.add_layers(gp_ops, 'g_pad_round')
    seg['g_pad'] = prod.layer() - lo
    marks['B_P'] = prod.layer()
    if ba:
        prod.add_layers([[sfc_op('H', p_idx)]], 'h1')
        seg['h1'] = 1
        marks['B_H1'] = prod.layer()
    lo = prod.layer()
    p_round = to_physical(rc_gp['circuit'], ba)              # P's round in its physical frame (P^H inside [H1, H2))
    prod.add_layers(_circuit_ops(p_round, gp_map), 'pre_merge_round')
    w = wait_layers(prod.layer(), prod.start[side])
    prod.idle(w, 'wait')
    seg['pre_merge'] = prod.layer() - lo
    marks['B_merge_start'] = prod.layer()
    prod.stop(side)
    lo = prod.layer()
    s_idx = sorted(qi(q) for q in strip)
    prep_op, meas_op = ('R', 'M') if relabel else ('RX', 'MX')        # work RX / MX in the physical frame
    prod.add_layers([[sfc_op(prep_op, s_idx)]], 'strip_prep')
    link = frame_link(rc['circuit'], ba=ba, relabel=relabel)
    m_map = _round_index_map(rc, q2i)
    phys_m = stim.Circuit(link['phys_circuit'])
    merge_recs = []
    for _ in range(merge_rounds):
        merge_recs.append(prod.add_layers(_circuit_ops(phys_m, m_map), 'merge_round'))
    prod.add_layers([[sfc_op(meas_op, s_idx)]], 'strip_measure')
    seg['merge'] = prod.layer() - lo
    marks['B_merge_end'] = prod.layer()
    try:
        mem2, _ = neighbour_memory(n_code, q2i, 4, c, local_symbols=local_symbols)
    except (ci.ToolError, sfc.ConstructionUnavailable) as ex:
        raise BlockedPath('blocked_neighbour_schedule', f'resume: {type(ex).__name__}')
    prod.resume(side, mem2)
    lo = prod.layer()
    prod.add_layers(_circuit_ops(p_round, gp_map), 'post_round')
    prod.idle(wait_layers(prod.layer(), prod.start[side]), 'post_wait')       # N_s completes its resumed round
    seg['split'] = prod.layer() - lo
    marks['B_split_end'] = prod.layer()
    if ba:
        prod.add_layers([[sfc_op('H', p_idx)]], 'h2')
        seg['h2'] = 1
        marks['B_H2'] = prod.layer()
    if sfc.layer_conflicts(prod.stream.blocks):
        raise BlockedPath('blocked_schedule', f'{sfc.layer_conflicts(prod.stream.blocks)} layer conflicts in the assembled program')
    from cultiv._outer import _four_timeline as tl
    in_h = {'B_H1', 'B_merge_start', 'B_merge_end', 'B_split_end'} if ba else set()
    got = derived_states(prod, tb, marks, frame_of=lambda b: 'H' if b in in_h else 'original')
    exp = tl.boundary_states_selected(tb['A'], k, seg, ba=ba, selected=side, offsets=off)
    st_probs = tl.state_problems(exp, got)
    circ = prod.circuit()
    out: dict[str, Any] = {'table': {kk: v for kk, v in tb.items()}, 'segments': seg, 'wait': w, 'marks': marks,
                           'boundary_state_problems': st_probs, 'ledger': resource_ledger(sch, wait=w), 'frame': {kk: link[kk] for kk in
                           ('ba', 'relabel', 'h_eff', 'work_digest', 'phys_digest', 'h_layers')}, 'contract': phys_contract(ba, relabel),
                           'n_qubits': circ.num_qubits, 'n_records': circ.num_measurements, 'program_digest': ci._sha(str(circ))}
    # the assembled program as built (read from prod.segments; recorded before any early return)
    seg_layers = lambda lab: sum(sg['layers'][1] - sg['layers'][0] for sg in prod.segments if sg['label'] == lab)
    out['assembly'] = {'merge_rounds': merge_rounds, 'merge_blocks': sum(1 for sg in prod.segments if sg['label'] == 'merge_round'),
                       'g_pad_reset_layers': seg_layers('g_pad_reset'), 'g_pad_round_layers': seg_layers('g_pad_round'),
                       'adopted_gpad_round_layers': len(gp_ops), 'gpad_round': {'digest': wrap_gp['digest'], 'path': wrap_gp.get('path')}}
    if return_internals:
        out['_internals'] = _production_internals(prod, marks, circ)
    # rev 26-27: the production-window correspondence is an independent, UNVERIFIED technical item (pending, never
    # part of a certificate); its factual ledger and the diagnostic gap classification are recorded
    pled = post_segment_ledger(prod, mem2, side, marks, gp_code=gp['code'], n_code=n_code)
    out['production_window_correspondence'] = {'status': 'pending', 'reason': PWC_PENDING_REASON, 'ledger': pled,
                                               'gap': production_window_gap(pled)}
    _progress('assembly:done', n_qubits=out['n_qubits'], n_records=out['n_records'])
    # decomposition: every op after B_prep acts on the P-N part only or on one spectator only
    spect = {s: q for s, q in sideq.items() if s != side}
    allspec = set().union(*spect.values()) if spect else set()
    bad, pn_idx = 0, set()
    for t in range(tb['B_prep_global'], prod.layer()):
        for op in prod.stream.blocks[t]:
            qs = {x if isinstance(x, int) else x[1] for x in op.targets if isinstance(x, int) or (isinstance(x, tuple) and x[0] in 'xyz')}
            if qs & allspec and not any(qs <= v for v in spect.values()):
                bad += 1
            elif not qs & allspec:
                pn_idx |= qs
    out['decomposition'] = {'ok': bad == 0, 'mixed_ops': bad, 'spectators': sorted(spect)}
    i2key = {i: k_ for k_, i in q2i.items()}
    out['pn_keys'] = sorted((list(i2key[i]) for i in pn_idx if isinstance(i2key.get(i), tuple)), key=str)
    if bad:
        raise BlockedPath('blocked_decomposition', f'{bad} ops couple a spectator with another part')
    # P22 prefix contract on the assembled program
    _progress('prefix_contract:start', b_prep=tb['B_prep_global'])
    pcon = prefix_contract(d, c, circ, sch['gmap'], q2i, b_prep=tb['B_prep_global'])
    _progress('prefix_contract:done', status=pcon.get('status'), n_relations=pcon.get('n_relations'))
    out['prefix_contract'] = pcon
    if pcon['status'] != 'certified':
        raise BlockedPath(pcon['status'], pcon.get('reason') or 'prefix contract')
    out['physical_round_flows'] = phys_flow_problems(rc, relabel)
    if not flow:
        return dict(out, ok=False, status='pending', reason='flow certificate not requested')
    # the P-N part: P / strip ops from B_prep, N_s ops from its last round boundary <= B_prep
    n_q = sideq[side]
    t_n = tb['B_prep_global'] - ((tb['B_prep_global'] - (tb['T0'] - off[side])) % PERIOD)     # N_s's last round boundary
    keep = set(range(len(q2i))) - allspec
    sub, loc, rec_g = _pn_subcircuit(prod, lambda qs: t_n if set(qs) <= n_q else tb['B_prep_global'], keep)
    out['pn_part'] = {'n_qubits': sub.num_qubits, 'n_records': sub.num_measurements, 'n_cut_layer': t_n}
    _progress('pn_subcircuit:done', n_qubits=sub.num_qubits, n_records=sub.num_measurements)
    if sub.num_qubits > MAX_FLOW_QUBITS:
        raise BlockedPath('blocked_flow_size', f'P-N part of {sub.num_qubits} qubits above {MAX_FLOW_QUBITS}')
    fsp = flow_space(sub)
    _progress('flow_space:done', status=fsp.get('status'))
    if fsp['status'] != 'complete':
        raise BlockedPath('blocked_flow', f'P-N flow space not complete: {fsp.get("reason")}')
    n = sub.num_qubits
    s_act = sf.actual_input_code(d, c)
    bits = lambda pl: _key_bits(pl, q2i, loc)
    try:
        log_in = {'X_P': bits(s_act.logical_x), 'Z_P': bits(s_act.logical_z), 'X_N': bits(n_code.logical_x), 'Z_N': bits(n_code.logical_z)}
        log_out = {'X_P': bits(gp['code'].logical_x), 'Z_P': bits(gp['code'].logical_z), 'X_N': log_in['X_N'], 'Z_N': log_in['Z_N']}
        stabs_in = [bits(t.pauli) for t in s_act.tiles] + [bits(t.pauli) for t in n_code.tiles]
        stabs_out = [bits(t.pauli) for t in gp['code'].tiles] + [bits(t.pauli) for t in n_code.tiles]
    except KeyError as ex:
        raise BlockedPath('blocked_flow', f'logical / stabiliser qubit {ex} not in the P-N part')
    con = out['contract']
    ins = ideal_instrument_problems(fsp['flows'], n, log_in, log_out, stabs_in, stabs_out, con['target'])
    claim = _target_claim(fsp['flows'], n, _prod_vec(log_in, con['target'], n), stabs_in)
    claim_ok = claim is not None and flow_holds(sub, claim) and not flow_holds(sub, claim[:5] + (1 - claim[5],))
    pf = {'ok': bool(ins['ok'] and claim_ok and con['consistent'] and not out['physical_round_flows'] and not st_probs),
          'flow_space': {kk: fsp[kk] for kk in ('status', 'completeness', 'reason')}, 'logical_instrument': ins,
          'target_claim': {'ok': claim_ok, 'records': None if claim is None else [rec_g[i] for i in range(claim[4].bit_length()) if (claim[4] >> i) & 1],
                           'sign': None if claim is None else claim[5]},
          'frame': link, 'contract': con, 'schedule': {'table': out['table'], 'boundary_state_problems': st_probs[:4]},
          'prefix_contract': {kk: pcon.get(kk) for kk in ('status', 'n_relations', 'snapshot')},
          'merge_rounds': merge_rounds, 'merge_blocks': out['assembly']['merge_blocks']}
    pf['status'] = 'certified' if pf['ok'] else 'failed'
    _progress('instrument:done', status=pf['status'])
    out['program_flow'] = pf
    out['merge_rounds'] = merge_rounds
    if window:
        out['window_ledger'] = actual_window_ledger(d, c, side, m_work=m_work, rc=rc, rc_gp=rc_gp, ba=ba, relabel=relabel, strip=strip,
                                                    n_code=n_code, gp=gp, merge_rounds=merge_rounds, local_symbols=local_symbols)
    out['ok'] = bool(pf['ok'] and (not window or out['window_ledger'].get('ok')))
    out['status'] = 'certified' if out['ok'] else 'failed'
    _progress('actual_instance:done', status=out['status'])
    return out


PWC_PENDING_REASON = 'production-window correspondence unverified (independent technical item)'


def post_segment_ledger(prod, mem, side: str, marks: dict[str, int], *, gp_code: ci.Code, n_code: ci.Code) -> dict[str, Any]:
    """Rev 26-27 factual ledger of the production post interval (no cost): the P post round(s) and the post wait
    (``prod.segments``), the resumed N_s round completions (global layers), N_s's phase at B_split_end, and the
    approved window's post stages (R_END rounds of P+N) with their record count."""
    from cultiv._construction import _packed_certification as cert
    from cultiv._outer import _four_geometry as fg
    from cultiv._outer import _four_interface as fi
    raw = [dict(sg) for sg in prod.segments if sg['label'] in ('post_round', 'post_wait')]
    start = prod.start[side]
    lo, hi = marks['B_merge_end'], marks['B_split_end']
    comp = [start + L for L in mem.completions]
    n_p, n_n = len(cert._tile_paulis(fg.measured_code(gp_code))), len(cert._tile_paulis(n_code))
    return {'segments': raw, 'p_post_rounds': sum(1 for sg in raw if sg['label'] == 'post_round'),
            'p_post_round_layers': [sg['layers'][1] - sg['layers'][0] for sg in raw if sg['label'] == 'post_round'],
            'post_records': [raw[0]['records'][0], raw[-1]['records'][1]] if raw else None,
            'interval': [lo, hi], 'n_resume_layer': start, 'n_completions': comp,
            'n_rounds_completed_in_post': sum(1 for L in comp if lo < L <= hi),
            'n_phase_at_split_end': (hi - start) % PERIOD, 'n_layers_per_round': PERIOD,
            'window_post_stages': fi.R_END, 'window_post_records': fi.R_END * (n_p + n_n), 'p_tiles': n_p, 'n_tiles': n_n}


def post_segment_ledger_problems(ledger: dict[str, Any]) -> list[str]:
    """The ledger's counts re-derived from its raw segments and completions (a tampered count fails)."""
    probs = []
    raw = ledger.get('segments') or []
    if ledger.get('p_post_rounds') != sum(1 for sg in raw if sg['label'] == 'post_round'):
        probs.append('p_post_rounds differs from the post_round segments')
    lo, hi = ledger.get('interval') or (None, None)
    if lo is None or ledger.get('n_rounds_completed_in_post') != sum(1 for L in ledger.get('n_completions') or [] if lo < L <= hi):
        probs.append('n_rounds_completed_in_post differs from the completions')
    if lo is not None and ledger.get('n_phase_at_split_end') != (hi - ledger['n_resume_layer']) % ledger['n_layers_per_round']:
        probs.append('n_phase_at_split_end differs from the resume layer')
    return probs


def production_window_gap(ledger: dict[str, Any]) -> dict[str, Any]:
    """S4b (diagnostic only, never a certificate): the production post events against the approved window's post
    stages, each difference classified (a) expressible by an existing approved contract parameter or (b) not
    expressible, with the source location of the rule used."""
    diffs = []
    p_r, n_r, w = ledger['p_post_rounds'], ledger['n_rounds_completed_in_post'], ledger['window_post_stages']
    if p_r != w or n_r != w:
        if p_r == n_r:
            diffs.append({'item': 'post round count', 'production': {'P': p_r, 'N': n_r}, 'window': {'P': w, 'N': w}, 'class': 'a',
                          'evidence': '_surface_finish_interface.interface_stages / _surface_finish_timeline.c_full_program r_end '
                                      '(post rounds of union_code(P, N): equal P and N counts)'})
        else:
            diffs.append({'item': 'post round cadence P:N', 'production': {'P': p_r, 'N': n_r}, 'window': {'P': w, 'N': w}, 'class': 'b',
                          'evidence': '_surface_finish_interface.interface_stages (post = pw.rounds_stages(union_code(P, N), r_end): one P '
                                      'and one N round per stage; the N_T completion alignment of c_full_program.production_timeline '
                                      'applies before IF-3 only)'})
    if ledger['n_phase_at_split_end']:
        diffs.append({'item': 'N pending phase at B_split_end', 'production': ledger['n_phase_at_split_end'], 'window': 0, 'class': 'b',
                      'evidence': '_surface_finish_interface.interface_program TimeMap phase (applied at B_prep only)'})
    # the record ranges (production stream, spectator records interleaved) are facts of the ledger, not compared here
    return {'label': 'diagnostic only (S4b); not a certificate', 'differences': diffs,
            'classes': sorted({x['class'] for x in diffs})}


def _restart_rule_of(fx: dict[str, Any]) -> str:
    from cultiv._construction import _surface_finish_circuit as sfc
    from cultiv._outer import _retry as rt
    circ = sfc.stream_to_circuit(_sub_stream(fx['stream'], 0, fx['n_ic_layers']), keep_annotations=False)
    return rt.restart_rule([list(L) for L in layers(circ)], fx['n_ic_layers'])['status']


def _target_claim(flows: Sequence[tuple], n: int, t_vec: int, stabs: Sequence[tuple[int, int]]) -> tuple | None:
    """A signed flow T . s -> I xor rec[R] of the complete flow space (s a product of input stabilisers), the
    target-measurement claim (its sign is checked exactly, the opposite sign must fail)."""
    # the input-stabiliser rows enter as zero-output pseudo flows; their combination bits are dropped from the claim
    full = [f[0] | (f[1] << n) | (f[2] << 2 * n) | (f[3] << 3 * n) for f in flows]
    piv, _ = _elim_combos(full + [s[0] | (s[1] << n) for s in stabs])
    v, combo = _reduce(piv, t_vec)
    if v:
        return None
    acc = (0, 0, 0, 0, 0, 0)
    for i in range(len(flows)):
        if (combo >> i) & 1:
            acc = flow_mul(acc, flows[i])
    if acc[2] or acc[3]:
        return None
    return acc


def actual_window_ledger(d, c, side, *, m_work, rc, rc_gp, ba, relabel, strip, n_code, gp, merge_rounds: int,
                         local_symbols: bool | None = None) -> dict[str, Any]:
    """S6 / R3B: the approved window of this seam and its work-frame comparison circuit C_cmp (harness as in the
    window, body = to_work of the physical rounds: N = the NeighbourMemory round, P = the adopted G_pad round, merge =
    the work rc), mapped and compared by the mechanism ledgers (batched exact responses, sampled injection check,
    content-addressed ledger).  Fail-closed statuses: blocked_window_map (a window record without a gate record),
    blocked_window_tool, blocked_fingerprint_scope, blocked_unsupported_noise, blocked_ledger_conflict.  A status
    wrapper / non-round input is a TypeError (a tool defect, checked outside the try: never blocked_window_map)."""
    _require_round(rc, 'actual_window_ledger rc')
    _require_round(rc_gp, 'actual_window_ledger rc_gp')
    try:
        _progress('window_inputs:start')
        built, gate, gmap = window_inputs(side, m_work=m_work, rc=rc, rc_gp=rc_gp, ba=ba, relabel=relabel, strip=strip, n_code=n_code, gp=gp,
                                          merge_rounds=merge_rounds, local_symbols=local_symbols)
        _progress('window_inputs:done', gate_qubits=gate.num_qubits, gate_records=gate.num_measurements)
        fpr = window_fingerprint()
        if fpr['fingerprint'] is not None:
            sp_ = fingerprint_scope_problems()
            if sp_:
                raise BlockedPath('blocked_fingerprint_scope', sp_[0])
        cache = WindowCache(fpr['fingerprint'])
        cert_ = window_correspondence(built, gate, gmap, verify='sample', cache=cache, merge_rounds=merge_rounds)
        _progress('window_correspondence:done', status=cert_.get('status'), reused_chunks=cache.reused, written=cache.written)
        ctx = window_context(built, gate, gmap, fingerprint=fpr['fingerprint'], merge_rounds=merge_rounds)
        return dict(cert_, frame_ledger=frame_ledger_problems(cert_.get('ledger_w_full') or [], relabel), context_digest=context_digest(ctx), _context=ctx,
                    cache_stats={'reused_chunks': cache.reused, 'written': cache.written})
    except BlockedPath as ex:
        return {'ok': False, 'status': ex.status, 'reason': ex.reason}
    except (ci.ToolError, KeyError, ValueError) as ex:
        return {'ok': False, 'status': 'blocked_window_map', 'reason': f'{type(ex).__name__}: {str(ex)[:200]}'}


def window_inputs(side: str, *, m_work, rc, rc_gp, ba, relabel, strip, n_code, gp, merge_rounds: int, local_symbols: bool | None = None):
    """The approved window of a seam (``interface_program``, noisy) and its work-frame C_cmp with the declared map --
    the inputs of the window certificate, rebuilt from the current source (no responses computed)."""
    parts = window_parts(side, m_work=m_work, rc=rc, rc_gp=rc_gp, ba=ba, relabel=relabel, strip=strip, n_code=n_code, gp=gp,
                         merge_rounds=merge_rounds)
    built = parts.pop('built')
    gate, gmap = build_ccmp(built, **parts, local_symbols=local_symbols)
    return built, gate, gmap


def window_parts(side: str, *, m_work, rc, rc_gp, ba, relabel, strip, n_code, gp, merge_rounds: int) -> dict[str, Any]:
    """The window and the ``build_ccmp`` arguments of ``window_inputs`` (the regressions rebuild C_cmp from modified
    copies of these)."""
    from cultiv._construction import _pheno_window as pwin
    from cultiv._construction import _surface_finish_interface as sfi
    from cultiv._outer import _four_geometry as fg
    from cultiv._outer import _four_interface as fi
    _require_round(rc, 'window_inputs rc')
    _require_round(rc_gp, 'window_inputs rc_gp')
    g = (lambda x: fi.hadamard(x, x.name)) if relabel else (lambda x: x)
    p1 = fi.hadamard(gp['code'], 'P^H') if ba else gp['code']
    pw_, nw = g(p1), g(n_code)
    fwd = fi._FWD[side]
    pt_full, nt, mt_full = (fi.transform_code(x, fwd, x.name) for x in (pw_, nw, m_work))
    pt, mt = fg.measured_code(pt_full), fg.measured_code(mt_full)
    st_ = tuple(sorted(fi._map_q(q, fwd) for q in strip))
    spec = sfi.interface_program(pt, nt, mt, st_, merge_rounds=merge_rounds, r_end=fi.R_END, p_prep=pt_full)
    built = sfi.build_interface_window(spec, noise=pwin.NOISE_P)
    # PR4: P carries its adopted producer ledger (frozen ``rc_gp['primitives']``, op_id 0) with the letter swap of the
    # net H conjugation (h_eff = ba != relabel) and its original round (record order invariance)
    p_opts = {'h_eff': ba != relabel, 'source_circuit': rc_gp['circuit'], 'kept_flows': rc_gp.get('kept_flows'), 'rec_map': rc_gp.get('rec_map')}
    work_rounds = {'M': (rc['circuit'], rc['i2k'], rc.get('primitives')),
                   'P': (to_work(to_physical(rc_gp['circuit'], ba), relabel), rc_gp['i2k'], rc_gp.get('primitives') or [], p_opts)}
    return {'built': built, 'program': spec['program'], 'work_rounds': work_rounds, 'codes': {'M': mt, 'P': pt, 'N': nt}, 'n_phys': n_code,
            'relabel': relabel, 'fwd': lambda q: fi._map_q(q, fwd), 'strip': st_}


def _gmapped(built: dict[str, Any], gclean: stim.Circuit, rmap: dict) -> stim.Circuit:
    n_raw = gclean.num_measurements
    out = gclean.copy()
    for d_ in built['detectors']:
        out.append('DETECTOR', [stim.target_rec(r - n_raw) for r in _mapped(d_['records'], rmap)])
    for k, recs in sorted(built['observables'].items()):
        out.append('OBSERVABLE_INCLUDE', [stim.target_rec(r - n_raw) for r in _mapped(recs, rmap)], k)
    return out


def window_context(built: dict[str, Any], gate: stim.Circuit, gmap: dict[str, Any], *, fingerprint: str | None,
                   merge_rounds: int | None = None) -> dict[str, Any]:
    """P42: the CURRENT input context of a window certificate, from the rebuilt window and C_cmp alone (no stored
    certificate or ledger is read, no response is computed): digests, record map digest, ticks, keys, the approved
    merge rounds, the current fingerprint and the REQUIRED chunk specifications of both response computations (the
    stored manifests are compared with these; their data hashes are verified from the chunk files)."""
    from cultiv._outer import _four_interface as fi
    keys = list(built['space'].qubits)
    wclean = one_record_per_instruction(built['circuit'].without_noise())
    gclean = one_record_per_instruction(gate.without_noise())
    rmap = gmap['record_map']
    ticks = gmap['tick_of_slice']
    data = [m for m in extract_window_noise(built['circuit'], keys)['mechanisms'] if m['id'][0] == 'data']
    store = WindowCache(fingerprint)
    gm = _gmapped(built, gclean, rmap)
    t_w = sorted({m['tick'] for m in data})
    t_c = sorted({ticks[m['tick']] - 1 for m in data if m['tick'] < len(ticks)})
    rm_json = {str(j): [list(rs), s] for j, (rs, s) in sorted(rmap.items())}
    return {'status': 'ok', 'window_digest': ci._sha(str(wclean)), 'gate_digest': ci._sha(str(gclean)),
            'record_map_digest': ci._sha(json.dumps(rm_json, sort_keys=True)), 'tick_of_slice': list(ticks),
            'data_keys': [_jkey(q) for q in gmap['data_keys']], 'w_keys': [_jkey(q) for q in keys],
            'merge_rounds': fi.MERGE_ROUNDS if merge_rounds is None else merge_rounds, 'fingerprint': fingerprint,
            'required': {'W': store.required_chunks(wclean, t_w) if t_w else None, 'C_map': store.required_chunks(gm, t_c) if t_c else None}}


def expected_window_context_for_row(row: dict[str, Any]) -> dict[str, Any]:
    """P42: the current context of a stored TCMS row, rebuilt from the current source and the row's design tuple
    (domain, merged code, the adopted round -- the D3 composite from its adoption record --, the G_pad round, the
    window and C_cmp).  Anything that cannot be rebuilt: blocked_context / pending_context (never a pass)."""
    from cultiv._outer import _four_geometry as fg
    from cultiv._outer import _four_interface as fi
    try:
        d, c, side = row['d'], row['c'], row['side']
        dt = row.get('design_tuple') or {}
        if not dt.get('z_new'):
            return {'status': 'pending_context', 'reason': 'row without a design tuple'}
        cand = (row.get('layout') or {}).get('cand') or dt['cand']
        lc = layout_neighbour(d, side, cand)
        if lc['status'] != 'valid':
            return {'status': 'blocked_context', 'reason': 'layout neighbour not reproduced'}
        dom = seam_domain(d, c, side, dt['cand'], dt['level'], n_code=lc['n'])
        by_c = {(_k(t.measure), t.pauli): j for j, t in enumerate(dom['zc'])}
        sel = [by_c[(_k(tuple(cen)), ci.pk(sup))] for cen, sup in dt['z_new']]
        ev = evaluate_design(dom, sel, heavy=False)
        if not ev.get('ok'):
            return {'status': 'blocked_context', 'reason': f'design not reconstructed: {ev.get("reason")}'}
        m = ev['_code']
        strip = used_strip(dom, [dom['zc'][j] for j in sel])
        gpm = {'code': m, 'extension': fi.frame_rows(dom['prior'], dom['p0'], dom['h_eff'], m), 'h_frame': dom['h_eff']}
        ad = dt.get('adoption')
        rz = {'path': 'd3_composite', 'adoption': ad, 'digest': ad.get('composite_digest')} if ad else fg.realise(d, c, gpm)
        rc = tcms_round_circuit(d, c, gpm, rz)
        if not rc['ok']:
            return {'status': 'blocked_context', 'reason': 'adopted round not rebuilt'}
        gp = fg.candidate_patch(d, c, 0, 0)
        _, rc_gp = adopted_gpad_round(d, c, gp)             # the same unwrap point as the generation path
        built, gate, gmap = window_inputs(side, m_work=m, rc=rc['rc'], rc_gp=rc_gp, ba=dom['ba'], relabel=dom['relabel'], strip=strip,
                                          n_code=lc['n'], gp=gp, merge_rounds=fi.MERGE_ROUNDS)
        return window_context(built, gate, gmap, fingerprint=window_fingerprint()['fingerprint'], merge_rounds=fi.MERGE_ROUNDS)
    except (KeyError, TypeError, ValueError, ci.ToolError, BlockedPath) as ex:
        return {'status': 'blocked_context', 'reason': f'{type(ex).__name__}: {str(ex)[:160]}'}


def window_mechanisms_count(built: dict[str, Any]) -> int:
    """P33: the mechanism count is that of the one extraction (never counted separately)."""
    return len(extract_window_noise(built['circuit'], list(built['space'].qubits))['mechanisms'])


def frame_ledger_problems(ledger: Sequence[dict[str, Any]], relabel: bool) -> list[str]:
    """P28: the window noise gives X and Z the same p on every active (slice, qubit), so the frame change maps the
    data ledger (t, q, X) <-> (t, q, Z) one to one with equal probabilities."""
    data = {(e['id'][1], json.dumps(e['id'][2]), e['id'][3]): e['p'] for e in ledger if e['id'][0] == 'data'}
    sw = {'X': 'Z', 'Z': 'X'}
    bad = [k for k, p in data.items() if data.get((k[0], k[1], sw[k[2]])) != p]
    return [f'{len(bad)} data mechanisms without their frame partner'] if bad else []


def _round_tile_records(circ: stim.Circuit, k2i: dict[Any, int], tiles: Sequence[tuple]) -> dict[tuple, tuple[list[int], int]]:
    """Per tile Pauli: the records R and sign b of the exact prepare flow 1 -> (-1)^b T xor rec[R] of one round (the
    tile's value measured by the round), solved on the round itself."""
    from cultiv._construction import _exact_flow as ef
    from cultiv._construction import _packed_realisation as pr
    n = circ.num_qubits
    out = {}
    for p in tiles:
        ps = stim.PauliString(n)
        for q, b in p:
            ps[k2i[_k(q)]] = b
        sol = pr._solve_ps(circ, stim.PauliString(n), ps)
        if sol is None:
            raise BlockedPath('blocked_window_map', f'tile {ci.pj(p)} has no prepare flow in its round')
        sol = list(sol)
        b = 0 if ef.exact_flow(circ, stim.PauliString(n), ps, sol)['holds'] else 1
        out[p] = (sol, b)
    return out


def build_ccmp(built: dict[str, Any], program: Sequence[dict[str, Any]], work_rounds: dict[str, tuple], *, codes: dict[str, ci.Code],
               n_phys: ci.Code | None = None, relabel: bool = False, fwd=lambda q: q, strip: Sequence = (),
               local_symbols: bool | None = None) -> tuple[stim.Circuit, dict[str, Any]]:
    """C_cmp in the work frame with the window's order and boundaries: prep items -> reset of the prepared data and
    the window's noiseless MPPs; body R stages -> the resets; body M stages -> the gate round of the stage's code
    (merge: the work rc; P: the work P round; N: the work NeighbourMemory round; the window's P+N post stage -> the
    P round then the N round, accepted only as an exact disjoint composite of P and N with disjoint full supports),
    strip singles -> MX / M; the end / terminal records -> the window's noiseless MPPs.  Keys are the window's keys
    (``fwd`` maps work keys to them).  P and N carry producer ledgers (source producer | solver, every record signed
    exactly; a P / N producer tile outside the round is blocked_window_map); M keeps its P44 rule (unmatched counted)."""
    from cultiv._construction import _packed_certification as cert
    from cultiv._construction import _surface_finish_circuit as sfc
    keys = list(built['space'].qubits)
    k2i = {k: i for i, k in enumerate(keys)}
    g = stim.Circuit()
    rmap: dict[int, tuple[list[int], int]] = {}
    producers: dict[str, Any] = {}
    ticks, segs = [], []
    meta = built['recmeta']
    cache: dict[str, Any] = {}
    unmatched: dict[str, int] = {}
    composite_stages: list[dict[str, Any]] = []
    support_ev: dict[str, Any] | None = None
    p_ledger_rep: list[dict[str, Any] | None] = [None]
    sw = {'X': 'Z', 'Z': 'X', 'Y': 'Y'}

    def ensure(k):
        if k not in k2i:
            k2i[k] = len(keys)
            keys.append(k)
        return k2i[k]

    def gate_round(kind: str):
        if kind in cache:
            return cache[kind]
        opts: dict[str, Any] = {}
        if kind == 'N' and kind not in work_rounds:
            # the physical NeighbourMemory round of N, moved to the work frame (P28: never a work-frame reschedule)
            q2: dict[Any, int] = {}
            mem, _ = neighbour_memory(n_phys, q2, 0, 0, local_symbols=local_symbols)
            st = sfc.Stream()
            for _ in range(PERIOD):
                st.append_block([o for o in mem.next_layer() if o.tag == 'new'])
            phys = sfc.stream_to_circuit(st, keep_annotations=False)
            circ = to_work(phys, relabel)
            i2k = {i: k for k, i in q2.items()}
            plist = measure_producers(phys, q2, n_phys)            # PR4: each tile's measure ancilla's last record
            opts = {'h_eff': relabel, 'source_circuit': phys}
        else:
            wr = work_rounds[kind]
            circ, i2k = wr[0], wr[1]
            plist = wr[2] if len(wr) > 2 else None
            opts = wr[3] if len(wr) > 3 else {}
        strict = kind in ('P', 'N')
        h = bool(opts.get('h_eff'))
        if opts.get('source_circuit') is not None:
            op_ = record_order_problems(opts['source_circuit'], circ)
            if op_:
                raise BlockedPath('blocked_window_map', f'{kind} round: {op_[0]}')
        loc2key = {i: fwd(_k(k)) for i, k in i2k.items()}
        k2 = {v: i for i, v in loc2key.items()}
        tiles = cert._tile_paulis(codes[kind])
        recs = _round_tile_records(circ, k2, tiles)
        prod = {}
        if kind == 'P':
            # rev 29 §19: P's adopted provenance -- primitives (producer), kept prepare flows (adopted_prepare_flow),
            # kept input-output flows bound to the solver's map (solver_bound_kept_flow); every P tile covered
            adopted = {'primitives': plist or [], 'kept_flows': opts.get('kept_flows') or [], 'rec_map': opts.get('rec_map') or {}}
            prod, p_ledger_rep[0] = p_adopted_ledger(circ, k2, tiles, recs, adopted, h=h, fwd=fwd)
            cache[kind] = (circ, loc2key, recs, prod)
            return cache[kind]
        # P44: the adopted producer record (op_id 0 / 1 primitives, D3 blocks included) is the reference map; the
        # solver's record set is accepted only as an equivalent representation (record-only flow on S xor P)
        for p in plist or []:
            tw = ci.pauli((fwd(_k(q)), sw[b] if h else b) for q, b in p['tile'])
            if tw not in recs:
                if strict:
                    raise BlockedPath('blocked_window_map', f'{kind} producer tile {ci.pj(tw)} is not a tile of its round')
                unmatched[kind] = unmatched.get(kind, 0) + 1
                continue
            chk = producer_check(circ, k2, tw, [p['record']], recs[tw])
            if not chk['ok']:
                raise BlockedPath('blocked_window_map', f'producer of {ci.pj(tw)} (op_id {p.get("op_id", 0)}): {chk["reason"]}')
            recs[tw] = ([p['record']], chk['sign'])
            prod[tw] = {'op_id': p.get('op_id', 0), 'record': p['record'], 'sign': chk['sign']} | ({'source': 'producer'} if strict else {})
        if strict:
            # every other tile: the solver's record set, its sign decided exactly (the opposite sign must fail)
            for tw, (rs, sgn) in recs.items():
                if tw in prod:
                    continue
                sp = signed_flow_problems(circ, k2, tw, rs, sgn)
                if sp:
                    raise BlockedPath('blocked_window_map', f'{kind} solver tile {ci.pj(tw)}: {sp}')
                prod[tw] = {'op_id': None, 'records': list(rs), 'sign': sgn, 'source': 'solver'}
        cache[kind] = (circ, loc2key, recs, prod)
        return cache[kind]

    def emit(circ: stim.Circuit, loc2key: dict[int, Any]) -> int:
        base = g.num_measurements
        g.__iadd__(remap_circuit(circ, {i: ensure(k) for i, k in loc2key.items()}))
        return base

    def composition_of(stg) -> list[str] | None:
        """A single declared code ([M] / [P] / [N]), or the exact disjoint composite [P, N] (tiles = disjoint union
        of P's and N's tiles, data disjoint with union = the stage data, every stage Pauli in exactly one component);
        anything else None (arbitrary subsets / M composites are never classified)."""
        cd = stg.get('code')
        if cd is None:
            return None
        for kd in [x for x in ('M', 'P', 'N') if x in codes]:
            if set(cd.tiles) == set(codes[kd].tiles) or set(cert._tile_paulis(cd)) == set(cert._tile_paulis(codes[kd])):
                return [kd]
        if 'P' not in codes or 'N' not in codes:
            return None
        cp, cn = codes['P'], codes['N']
        tp, tn = set(cp.tiles), set(cn.tiles)
        if tp & tn or set(cd.tiles) != tp | tn or len(cd.tiles) != len(tp) + len(tn):
            return None
        if set(cp.data) & set(cn.data) or set(cd.data) != set(cp.data) | set(cn.data):
            return None
        pp, pn = set(cert._tile_paulis(cp)), set(cert._tile_paulis(cn))
        if pp & pn or any((p in pp) == (p in pn) for p in stg['paulis']) or len(set(stg['paulis'])) != len(stg['paulis']):
            return None
        return ['P', 'N']

    def check_support() -> dict[str, Any]:
        """PR3: the full supports (every reset / gate / measurement target, data and ancillas) of the P and N gate
        rounds after the key map are disjoint; else blocked_window_map (no shared-ancilla reuse is implemented)."""
        sup = {kd: _circuit_support(gate_round(kd)[0], gate_round(kd)[1]) for kd in ('P', 'N')}
        ov = sorted(sup['P'] & sup['N'], key=str)
        st_keys = set(strip)
        ev = {'P': len(sup['P']), 'N': len(sup['N']), 'overlap': [_jkey(q) for q in ov],
              'strip_overlap': {kd: sorted((_jkey(q) for q in sup[kd] & st_keys), key=str) for kd in ('P', 'N')},
              'digest': ci._sha(json.dumps({kd: sorted((_jkey(q) for q in sup[kd]), key=str) for kd in ('P', 'N')}, sort_keys=True, default=str))}
        if ov:
            raise BlockedPath('blocked_window_map', f'composite components share qubits ({len(ov)}: {ov[:3]})')
        return ev

    def harness(j):
        g.append('MPP', _mpp(meta[j]['pauli'], {q: ensure(q) for q, _ in meta[j]['pauli']}))
        rmap[j] = ([g.num_measurements - 1], 0)

    def tick():
        g.append('TICK')
        ticks.append(_count_ticks(g))
    bodies = [i for i, it in enumerate(program) if it['kind'] != 'prep']
    if len(program) != len(built['boundaries']):
        raise BlockedPath('blocked_window_map', 'program and window boundaries differ')
    for ii, (item, b) in enumerate(zip(program, built['boundaries'])):
        lo_rec, hi_rec = b['records']
        seg_lo = g.num_measurements
        if item['kind'] == 'prep':
            # the prepared data are activated by RX (Z-type tiles random): the window's noiseless prep MPPs project the
            # state, so their records carry information and are mapped 1:1
            g.append('RX', [ensure(q) for q in sorted(item['code'].data, key=str)])
            for j in range(lo_rec, hi_rec):
                harness(j)
            tick()
            segs.append((seg_lo, g.num_measurements))
            continue
        j = lo_rec
        for si, stg in enumerate(item['stages']):
            if stg['type'] == 'R':
                for q, bb in stg['resets']:
                    g.append('RX' if bb == 'X' else 'R', [ensure(q)])
                if not stg.get('no_slice'):
                    tick()
                continue
            kds = composition_of(stg)
            if kds is None:
                for p in stg['paulis']:
                    if len(p) != 1:
                        raise BlockedPath('blocked_window_map', f'stage {item["label"]}:{si} of no known code')
                    q, bb = p[0]
                    g.append('MX' if bb == 'X' else 'M', [ensure(q)])
                    rmap[j] = ([g.num_measurements - 1], 0)
                    j += 1
            else:
                composite = len(kds) > 1
                if composite and support_ev is None:
                    support_ev = check_support()
                # one gate round per component, in the declared order (P then N), one slice boundary for the stage
                if composite:
                    composite_stages.append({'label': item['label'], 'stage': si, 'pos': len(g), 'record_base': g.num_measurements, 'records': []})
                emitted = {kd: (gate_round(kd), emit(gate_round(kd)[0], gate_round(kd)[1])) for kd in kds}
                for p in stg['paulis']:
                    kd = next((x for x in kds if p in emitted[x][0][2]), None)
                    if kd is None:
                        raise BlockedPath('blocked_window_map', f'window record {j} ({ci.pj(p)}) without a gate record in round {"+".join(kds)}')
                    (_, _, recs, prod), base = emitted[kd]
                    rs, sgn = recs[p]
                    rmap[j] = ([base + x for x in rs], sgn)
                    if p in prod:
                        pr_ = prod[p]
                        shifted = {'record': base + pr_['record']} if 'record' in pr_ else {'records': [base + x for x in pr_['records']]}
                        producers[str(j)] = dict(pr_, **shifted, round_base=base, kind=kd) | ({'composite': '+'.join(kds)} if composite else {})
                    elif composite:
                        raise BlockedPath('blocked_window_map', f'composite record {j} ({ci.pj(p)}) without a producer-ledger entry')
                    if composite:
                        composite_stages[-1]['records'].append(j)
                    j += 1
                if composite:
                    composite_stages[-1]['end'] = len(g)
            is_last = ii == bodies[-1] and si == len(item['stages']) - 1
            if stg.get('round') is not None and not is_last and not stg.get('no_slice'):
                tick()
        if j != hi_rec:
            raise BlockedPath('blocked_window_map', f'body {item["label"]}: {j - lo_rec} records mapped, window has {hi_rec - lo_rec}')
        segs.append((seg_lo, g.num_measurements))
    for j in range(built['end_records'][0], built['n_records']):
        harness(j)
    segs[-1] = (segs[-1][0], g.num_measurements)
    gm = {'keys': keys, 'record_map': rmap, 'tick_of_slice': ticks, 'data_keys': [q for q in built['space'].qubits if q not in built['refs']],
          'segments': segs, 'producers': producers, 'producer_unmatched': unmatched}
    if p_ledger_rep[0] is not None:
        gm['p_ledger'] = p_ledger_rep[0]
    if composite_stages:
        gm['composite_support'] = support_ev
        gm['composite_stages'] = composite_stages
        gm['composite_flow'] = composite_flow_check(g, gm, built)
        if not gm['composite_flow']['ok']:
            raise BlockedPath('blocked_window_map', f'composite stage flow: {gm["composite_flow"]["problems"][:2]}')
    return g, gm


def _circuit_support(circ: stim.Circuit, loc2key: dict[int, Any]) -> set:
    """Every qubit (key) a reset / gate / measurement of ``circ`` targets (data and ancillas)."""
    out = set()
    for inst in circ.flattened():
        if inst.name in ('TICK', 'DETECTOR', 'OBSERVABLE_INCLUDE', 'QUBIT_COORDS', 'SHIFT_COORDS'):
            continue
        for t in inst.targets_copy():
            if t.is_qubit_target or t.is_x_target or t.is_y_target or t.is_z_target:
                out.add(loc2key[t.value])
    return out


def record_order_problems(source: stim.Circuit, work: stim.Circuit) -> list[str]:
    """PR4: the frame change keeps every record index -- the measurement instructions of the source (physical) round
    and the work round correspond one to one in order and qubits (M <-> MX letters only)."""
    def meas(c):
        return [tuple(t.value for t in inst.targets_copy() if not t.is_combiner) for inst in c.flattened()
                if inst.name != 'TICK' and stim.Circuit(str(inst)).num_measurements]
    a, b = meas(source), meas(work)
    if source.num_measurements != work.num_measurements:
        return [f'record count {source.num_measurements} != {work.num_measurements}']
    if a != b:
        return ['measurement order / qubits differ between the source round and its work round']
    return []


def signed_flow_problems(circ: stim.Circuit, k2i: dict[Any, int], tile: tuple, records: Sequence[int], sign: int) -> str | None:
    """The exact signed prepare flow I -> (-1)^sign T xor rec[records] holds and the opposite sign fails."""
    from cultiv._construction import _exact_flow as ef
    n = circ.num_qubits
    ps = stim.PauliString(n)
    for q, b in tile:
        ps[k2i[_k(q)]] = b
    one = stim.PauliString(n)
    want, other = (ps, -ps) if not sign else (-ps, ps)
    if not ef.exact_flow(circ, one, want, list(records))['holds']:
        return 'signed prepare flow does not hold'
    if ef.exact_flow(circ, one, other, list(records))['holds']:
        return 'opposite sign also holds'
    return None


def measure_producers(phys: stim.Circuit, q2: dict[Any, int], code: ci.Code) -> list[dict[str, Any]]:
    """PR4 (N): the producer of each tile of a NeighbourMemory round is the last M / MX record on its measure
    ancilla (``t.measure``) in the round; tiles without one are left to the solver (source solver)."""
    last: dict[int, int] = {}
    r = 0
    for inst in phys.flattened():
        if inst.name in ('M', 'MX', 'MZ', 'MR', 'MRX'):
            for t in inst.targets_copy():
                last[t.value] = r
                r += 1
        elif inst.name != 'TICK':
            r += stim.Circuit(str(inst)).num_measurements
    out = []
    for t in code.tiles:
        if t.measure is None:
            continue
        qi = q2.get(_k(t.measure))
        if qi is not None and qi in last:
            out.append({'tile': t.pauli, 'record': last[qi], 'op_id': 0, 'ancilla': _jkey(_k(t.measure))})
    return out


def flow_sign_problems(circ: stim.Circuit, start: stim.PauliString, end: stim.PauliString, records: Sequence[int], sign: int) -> str | None:
    """The exact signed flow start -> (-1)^sign end xor rec[records] holds and the opposite sign fails."""
    from cultiv._construction import _exact_flow as ef
    want, other = (end, -end) if not sign else (-end, end)
    if not ef.exact_flow(circ, start, want, list(records))['holds']:
        return 'signed flow does not hold'
    if ef.exact_flow(circ, start, other, list(records))['holds']:
        return 'opposite sign also holds'
    return None


def p_adopted_ledger(circ: stim.Circuit, k2: dict[Any, int], tiles: Sequence[tuple], recs: dict[tuple, tuple[list[int], int]],
                     adopted: dict[str, Any], *, h: bool, fwd) -> tuple[dict[tuple, dict[str, Any]], dict[str, Any]]:
    """Rev 29 §19: P's window map bound to the ADOPTED round's provenance (frozen ``rc_gp``: primitives, kept production
    flows {start, end, sign, ms} with ``rec_map``), moved to the work frame (``fwd`` keys, X <-> Z when ``h``; a Y
    letter fails closed).  Every mapped kept flow is verified exactly with its sign (the opposite sign fails).  Per
    window P tile T: a primitive -> producer (P44 ``producer_check``); a kept flow I -> T -> its adopted records and
    sign are the reference map (adopted_prepare_flow; the solver's set accepted only as an equivalent record-only
    representation); a kept input-output flow with start or end T -> the solver's exactly signed map, bound to that
    flow (solver_bound_kept_flow; the composition with the flow is checked as an arithmetic cross-check only); none ->
    blocked_window_map 'P tile without adopted provenance'.  ``recs`` is updated in place to the reference map."""
    from cultiv._construction import _exact_flow as ef
    sw = {'X': 'Z', 'Z': 'X'}
    n = circ.num_qubits

    def mp(p) -> tuple:
        out = []
        for q, b in p:
            if b not in 'XZ':
                raise BlockedPath('blocked_window_map', f'non-CSS letter {b} in an adopted P flow (sign rule undefined)')
            out.append((fwd(_k(q)), sw[b] if h else b))
        return ci.pauli(out)

    def ps(p) -> stim.PauliString:
        s = stim.PauliString(n)
        for q, b in p:
            if _k(q) not in k2:
                raise BlockedPath('blocked_window_map', f'adopted P flow qubit {list(q)} outside the round')
            s[k2[_k(q)]] = b
        return s
    prod: dict[tuple, dict[str, Any]] = {}
    tset = set(tiles)
    for p in adopted.get('primitives') or []:
        tw = mp(p['tile'])
        if tw not in recs:
            raise BlockedPath('blocked_window_map', f'P producer tile {ci.pj(tw)} is not a tile of its round')
        chk = producer_check(circ, k2, tw, [p['record']], recs[tw])
        if not chk['ok']:
            raise BlockedPath('blocked_window_map', f'producer of {ci.pj(tw)} (op_id {p.get("op_id", 0)}): {chk["reason"]}')
        recs[tw] = ([p['record']], chk['sign'])
        prod[tw] = {'op_id': p.get('op_id', 0), 'record': p['record'], 'sign': chk['sign'], 'source': 'producer'}
    flows = []
    for i, f in enumerate(adopted.get('kept_flows') or []):
        st, en = mp(f['start']), mp(f['end'])
        try:
            m_ = [adopted['rec_map'][m] for m in f['ms']]
        except KeyError as ex:
            raise BlockedPath('blocked_window_map', f'adopted kept flow {i}: measurement {ex} without a record')
        sp = flow_sign_problems(circ, ps(st), ps(en), m_, f['sign'])
        if sp:
            raise BlockedPath('blocked_window_map', f'adopted kept flow {i}: {sp}')
        flows.append({'index': i, 'start': st, 'end': en, 'records': m_, 'sign': f['sign']})
    used, cross = set(), {'checked': 0, 'failed': 0}
    one = stim.PauliString(n)
    for t in tiles:
        if t in prod:
            continue
        prep = next((F for F in flows if F['end'] == t and not F['start']), None)
        if prep is not None:
            chk = producer_check(circ, k2, t, prep['records'], recs[t])
            if not chk['ok'] or chk['sign'] != prep['sign']:
                raise BlockedPath('blocked_window_map', f'adopted prepare flow of {ci.pj(t)}: {chk.get("reason") or "sign differs"}')
            recs[t] = (list(prep['records']), prep['sign'])
            prod[t] = {'op_id': None, 'records': list(prep['records']), 'sign': prep['sign'], 'source': 'adopted_prepare_flow',
                       'flow_index': prep['index']}
            used.add(prep['index'])
            continue
        bound = [F for F in flows if F['start'] == t or F['end'] == t]
        if not bound:
            raise BlockedPath('blocked_window_map', f'P tile {ci.pj(t)} without adopted provenance')
        rs, b = recs[t]
        sp = signed_flow_problems(circ, k2, t, rs, b)
        if sp:
            raise BlockedPath('blocked_window_map', f'P solver tile {ci.pj(t)}: {sp}')
        F = bound[0]
        used.add(F['index'])
        # arithmetic cross-check (product of two exact flows; reported, never extra evidence)
        if F['end'] == t:
            ok_x = ef.exact_flow(circ, ps(F['start']), one if not (b ^ F['sign']) else -one, sorted(set(rs) ^ set(F['records'])))['holds']
        elif F['end'] in recs:
            re_, be_ = recs[F['end']]
            ok_x = ef.exact_flow(circ, ps(t), one if not (F['sign'] ^ be_) else -one, sorted(set(F['records']) ^ set(re_)))['holds']
        else:
            ok_x = None
        if ok_x is not None:
            cross['checked'] += 1
            cross['failed'] += not ok_x
        prod[t] = {'op_id': None, 'records': list(rs), 'sign': b, 'source': 'solver_bound_kept_flow',
                   'binding': {'flow_index': F['index'], 'start': ci.pj(F['start']), 'end': ci.pj(F['end']), 'records': F['records'], 'sign': F['sign']},
                   'cross_check': ok_x}
    missing = [t for t in tset if t not in prod]
    if missing:
        raise BlockedPath('blocked_window_map', f'{len(missing)} P tile(s) without adopted provenance')
    src = [x['source'] for x in prod.values()]
    rep = {'n_tiles': len(tset), 'n_primitives': src.count('producer'), 'n_adopted_prepare': src.count('adopted_prepare_flow'),
           'n_solver_bound': src.count('solver_bound_kept_flow'), 'n_kept_flows_verified': len(flows),
           'n_kept_flows_unbound': len(flows) - len(used), 'cross_check': cross}
    return prod, rep


def composite_flow_check(g: stim.Circuit, gmap: dict[str, Any], built: dict[str, Any]) -> dict[str, Any]:
    """PR3: on the emitted composite stage circuit as a whole (P round then N round, not each component alone),
    every window record of the stage holds its exact signed prepare flow I -> (-1)^b T xor rec[R] with the mapped
    records and sign; the opposite sign fails."""
    probs, n_checked = [], 0
    k2i = {k: i for i, k in enumerate(gmap['keys'])}
    meta = built['recmeta']
    for cs in gmap.get('composite_stages') or []:
        sub = g[cs['pos']:cs['end']]
        for j in cs['records']:
            rs, sgn = gmap['record_map'][j]
            loc = [x - cs['record_base'] for x in rs]
            if any(x < 0 or x >= sub.num_measurements for x in loc):
                probs.append(f'record {j}: mapped records outside its composite stage')
                continue
            sp = signed_flow_problems(sub, k2i, meta[j]['pauli'], loc, sgn)
            n_checked += 1
            if sp:
                probs.append(f'record {j} ({ci.pj(meta[j]["pauli"])}): {sp}')
    return {'ok': not probs and n_checked > 0, 'n_checked': n_checked, 'problems': probs[:8], 'n_problems': len(probs)}


def producer_check(circ: stim.Circuit, k2i: dict[Any, int], tile: tuple, producer: Sequence[int], solver: tuple[list[int], int]) -> dict[str, Any]:
    """P44: the producer record set P of a tile is the reference: exactly one sign b_P makes I -> (-1)^b_P T xor rec[P]
    an exact flow (the opposite sign fails); the solver's set S (sign b_S) is accepted as an equivalent representation
    only when I -> (-1)^(b_S xor b_P) I xor rec[S xor P] is an exact record-only flow."""
    from cultiv._construction import _exact_flow as ef
    n = circ.num_qubits
    ps = stim.PauliString(n)
    for q, b in tile:
        ps[k2i[_k(q)]] = b
    one = stim.PauliString(n)
    plus = ef.exact_flow(circ, one, ps, list(producer))['holds']
    minus = ef.exact_flow(circ, one, -ps, list(producer))['holds']
    if plus == minus:
        return {'ok': False, 'reason': 'producer record has no unique signed prepare flow'}
    b_p = 0 if plus else 1
    s_recs, b_s = solver
    diff = sorted(set(s_recs) ^ set(producer))
    eq = ef.exact_flow(circ, one, one if b_s == b_p else -one, diff)['holds'] if diff else b_s == b_p
    if not eq:
        return {'ok': False, 'reason': 'solver representation not equivalent to the producer record (record-only flow fails)'}
    return {'ok': True, 'sign': b_p, 'equivalent': True}


def producer_controls() -> dict[str, Any]:
    """P44 toy: Z0, Z1 and Z0 Z1 each measured by its own ancilla (records r0, r1, r2).  Z0's producer is r0; the
    alternative representation r1 xor r2 is accepted as equivalent; a producer bound to another op's record (r1) and a
    flipped sign are rejected."""
    circ = stim.Circuit('R 3 4 5\nTICK\nCX 0 3 1 4\nTICK\nCX 0 5\nTICK\nCX 1 5\nTICK\nM 3 4 5')
    k2i = {(0, 0): 0, (1, 0): 1}
    z0 = ci.pauli([((0, 0), 'Z')])
    pos = {'producer_ok': producer_check(circ, k2i, z0, [0], ([0], 0))['ok'],
           'alternative_equivalent': producer_check(circ, k2i, z0, [0], ([1, 2], 0))['ok']}
    neg = {'producer_misbound': not producer_check(circ, k2i, z0, [1], ([0], 0))['ok'],
           'sign_flipped': not producer_check(circ, k2i, z0, [0], ([0], 1))['ok']}
    return {'positives': pos, 'negatives': neg, 'misses': [k for k, v in {**pos, **neg}.items() if not v]}


def ccmp_controls() -> dict[str, Any]:
    """S6 toys: C_cmp of the toy window (prep harness, three body rounds by centre-ancilla primitives, end harness)
    certifies with its full ledgers and the X / Z frame partners; negatives: a prep record unmapped, a body round
    missing (fewer gate records than window records: blocked_window_map), an end record swapped, the prep slice moved
    by one TICK, a frame partner dropped from the ledger."""
    import copy
    from cultiv._construction import _pheno_window as pw
    built, code = _toy_window()
    keys = list(code.data)
    circ, _ = primitive_round(code, keys)
    rounds = {'M': (circ, dict(enumerate(keys)))}
    program = [pw.prep(code, [], 'prep'), pw.body(pw.rounds_stages(code, 3), 'rounds')]
    g, gm = build_ccmp(built, program, rounds, codes={'M': code})
    lw = window_mechanisms(built)
    r = window_correspondence(built, g, gm, ledger_w=lw)
    pos = {'ccmp_certified': r['ok'], 'frame_partners': not frame_ledger_problems(r['ledger_w_full'], False),
           'stored_reverifies': not window_certificate_problems(r)}
    neg = {}
    rm = copy.deepcopy(gm['record_map'])
    rm.pop(0)
    neg['prep_record_unmapped'] = not window_correspondence(built, g, dict(gm, record_map=rm), ledger_w=lw)['ok']
    try:
        build_ccmp(built, [program[0], pw.body(pw.rounds_stages(code, 2), 'rounds')], rounds, codes={'M': code})
        neg['body_round_missing'] = False
    except BlockedPath as ex:
        neg['body_round_missing'] = ex.status == 'blocked_window_map'
    e0, e1 = built['end_records'][0], built['end_records'][0] + 1
    rm = copy.deepcopy(gm['record_map'])
    rm[e0], rm[e1] = rm[e1], rm[e0]
    neg['end_record_swapped'] = not window_correspondence(built, g, dict(gm, record_map=rm), ledger_w=lw)['ok']
    # the prep slice moved past the first primitive of the first round (R, two CX, M: four TICKs)
    neg['prep_slice_moved'] = not window_correspondence(built, g, dict(gm, tick_of_slice=[gm['tick_of_slice'][0] + 4] + gm['tick_of_slice'][1:]),
                                                        ledger_w=lw)['ok']
    neg['frame_partner_dropped'] = bool(frame_ledger_problems([e for e in r['ledger_w_full'] if not (e['id'][0] == 'data' and e['id'][3] == 'Z'
                                                                                                    and e['id'][1] == 0)], False))
    return {'positives': pos, 'negatives': neg, 'misses': [k for k, v in {**pos, **neg}.items() if not v],
            'report': {k: r[k] for k in ('status', 'problems', 'structure', 'ledger_w', 'ledger_cmap')}}


CONTROL_OFFSETS = {'N': 3, 'S': 2, 'E': 4, 'W': 5}         # every neighbour (the selected one included) at a nonzero phase


def control_instance_inputs(d: int, c: int, side: str, cand: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """The report head and the ``actual_instance`` inputs of a REGULAR seam with the layout neighbour of ``cand``
    (the merged code, its adopted round dict, the frame combination, the strip and the tentative ctx); inputs None
    with the head's status when not applicable / no seam / round not rebuilt."""
    from cultiv._outer import _four_geometry as fg
    from cultiv._outer import _four_interface as fi
    res = reservation(d)
    lc = layout_neighbour(d, side, cand, res)
    out: dict[str, Any] = {'d': d, 'c': c, 'side': side, 'cand': cand, 'kind': fi.construction_kind(d, c, side)}
    if lc['status'] != 'valid' or out['kind'] != 'regular':
        return dict(out, status='not_applicable', reason=lc.get('reason') or 'grafted side (the control is a regular seam)'), None
    gp = fg.candidate_patch(d, c, 0, 0)
    row = fi.seam_case(gp['code'], d, c, side, lc['beta_N'], instrument=False, window=False, prior=gp['extension'], n_fixed=lc['n'])
    out['seam'] = {k: row.get(k) for k in ('status', 'map', 'pi', 'span', 'band', 'gap', 'd1')}
    if row.get('status') != 'evaluated':
        return dict(out, status='no_seam'), None
    ba, relabel = row['map'] == 'BA', lc['beta_N'] == 'Z'
    p1 = gp['code'] if not ba else fi.hadamard(gp['code'], 'P^H')
    g = fi.hadamard if relabel else (lambda x: x)
    m = fi.merged_code_oriented(g(p1), g(lc['n']), tuple(row['band']), side, span=row['span'])
    h_eff = ba != relabel
    gpm = {'code': m, 'extension': fi.frame_rows(gp['extension'], gp['code'], h_eff, m), 'h_frame': h_eff}
    rc = tcms_round_circuit(d, c, gpm, fg.realise(d, c, gpm))
    out['round_circuit'] = {'ok': rc['ok'], 'digest': rc.get('digest'), 'reason': rc.get('reason')}
    out['combination'] = {'ba': ba, 'relabel': relabel, 'h_eff': h_eff}
    if not rc['ok']:
        return dict(out, status='round_not_rebuilt'), None
    ctx = tentative_context(d, side, cand, res=res)
    out['ctx'] = ctx
    return out, {'m_work': m, 'rc': rc['rc'], 'ba': ba, 'relabel': relabel, 'strip': [tuple(q) for q in row['strip_sites']],
                 'n_code': lc['n'], 'ctx_layout': ctx['layout']}


def actual_instance_control(d: int, c: int, side: str, cand: str, *, ks=(0, 1), window: bool = True) -> dict[str, Any]:
    """S10: the actual instance of a REGULAR seam (``seam_case`` with the layout neighbour of ``cand``) at k = 0 and 1
    with every neighbour at a nonzero phase: prefix contract, schedule / boundary states, physical frame, P-N flow
    certificate and the window ledger; plus the ``_contract`` path agreement of ``connected_to_master``.  Reported,
    never asserted (a blocked path is reported with its status)."""
    out, inp = control_instance_inputs(d, c, side, cand)
    if inp is None:
        return out
    out['runs'] = {}
    for k in ks:
        ai = actual_instance(d, c, side, **inp, k=k, offsets=CONTROL_OFFSETS, window=window)
        out['runs'][str(k)] = json.loads(json.dumps(_public({kk: v for kk, v in ai.items() if kk not in ('pn_keys',)}), default=str))
        for kk in ('program_flow', 'window_ledger'):
            x = out['runs'][str(k)].get(kk)
            if isinstance(x, dict):
                for big in ('ledger_w_full', 'ledger_cmap_full', 'record_map', 'F_j', 'raw_flip_diagnostic'):
                    x.pop(big, None)
                if isinstance(x.get('frame'), dict):
                    x['frame'] = {kf: v for kf, v in x['frame'].items() if not kf.endswith('_circuit')}
    try:
        out['contract_path_agreement'] = contract_path_agreement(d, c)
    except Exception as ex:                                     # reported, never hidden, never certified
        out['contract_path_agreement'] = {'ok': False, 'reason': f'{type(ex).__name__}: {str(ex)[:200]}'}
    return dict(out, **control_status(out['runs'], out['contract_path_agreement']))


def control_status(runs: dict[str, Any], agreement: dict[str, Any] | None) -> dict[str, Any]:
    """Rev 25 §15: the control is certified only when every run is certified AND the independent ``_contract`` path
    agreement is ok; otherwise not_certified with its failed gates.  The production-window correspondence of the
    runs is carried as pending (never part of this certificate)."""
    failed = [f'run {k}: {(r or {}).get("status")}' for k, r in sorted(runs.items()) if (r or {}).get('status') != 'certified']
    if not runs:
        failed.append('no run')
    if not isinstance(agreement, dict) or agreement.get('ok') is not True:
        failed.append(f'contract_path_agreement: {(agreement or {}).get("reason") or "not ok"}')
    pending = sorted({f'run {k}: production_window_correspondence {((r or {}).get("production_window_correspondence") or {}).get("status")}'
                      for k, r in runs.items() if ((r or {}).get('production_window_correspondence') or {}).get('status') != 'certified'})
    return {'status': 'not_certified' if failed else 'certified', 'failed_gates': failed, 'pending': pending}


def actual_instance_control_entry(d: int, c: int, side: str, cand: str, k: int = 0) -> dict[str, Any]:
    """Generator of ``code/docs/outer/tcms_actual_instance_d{d}c{c}{side}_{cand}_k{k}.json`` (result recorded only)."""
    import os
    from cultiv._outer import REPO_ROOT
    out = actual_instance_control(d, c, side, cand, ks=(k,))
    path = REPO_ROOT / 'code' / 'docs' / 'outer' / f'tcms_actual_instance_d{d}c{c}{side}_{cand}_k{k}.json'
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(out, indent=1, default=str) + '\n')
    os.replace(tmp, path)
    return {'status': out['status'], 'runs': {k: v.get('status') for k, v in (out.get('runs') or {}).items()},
            'combination': out.get('combination')}


def design_gate_certificates(dom: dict[str, Any], m: ci.Code, rc: dict[str, Any], ins: dict[str, Any]) -> dict[str, Any]:
    """The three gate-path certificates of one design from its actual instance (k = 0, ``ACTUAL_OFFSETS``, the
    evaluation's tentative ctx): the rebuilt round with its work circuit, the program flow certificate (physical
    frame, with the frame link), the window ledger.  A blocked tool path is carried with its status."""
    ctx = (dom.get('ctx') or {}).get('layout') or tentative_context(dom['d'], dom['side'], dom['cand'])['layout']
    inner = rc['rc']
    ai = actual_instance(dom['d'], dom['c'], dom['side'], m_work=m, rc=inner, ba=dom['ba'], relabel=dom['relabel'], strip=dom['strip'],
                         n_code=dom['n'], ctx_layout=ctx, k=0)
    blocked = {'ok': False, 'status': ai.get('status'), 'reason': ai.get('reason')}
    from cultiv._outer import _four_interface as fi
    pwc = ai.get('production_window_correspondence') or {'status': 'pending', 'reason': f'actual instance {ai.get("status")}: {ai.get("reason")}'}
    return {'round_circuit': {'ok': rc['ok'], 'digest': rc.get('digest'), 'work_circuit': str(inner['circuit']), 'merge_rounds': fi.MERGE_ROUNDS,
                              'path': rc.get('path'), 'adoption': rc.get('adoption')},
            'program_flow': ai.get('program_flow') or blocked, 'window_ledger': ai.get('window_ledger') or blocked,
            'production_correspondence': pwc,
            '_context': (ai.get('window_ledger') or {}).get('_context'),
            '_summary': {kk: ai.get(kk) for kk in ('status', 'reason', 'table', 'segments', 'wait', 'ledger', 'frame', 'contract', 'decomposition',
                                                   'pn_keys', 'pn_part', 'boundary_state_problems', 'program_digest', 'n_qubits', 'n_records')}
            | {'ctx_layout': ctx, 'ctx_digest': dom.get('ctx_digest')}}


def gate_stage(gc: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
    """The judge stage of a design's gate path: None when every certificate passes; 'program_flow' (a no-good with
    its witness) when the program's flow certificate fails on a complete flow space; otherwise the blocked / failed
    / pending status (never a no-good)."""
    probs = gate_certificates_ok(gc if 'gate_certificates' in gc else {'gate_certificates': gc}, gc.get('_context'))
    if not probs:
        return None, None
    pf, wl = gc.get('program_flow') or {}, gc.get('window_ledger') or {}
    if pf.get('status') == 'failed':
        li = pf.get('logical_instrument') or {}
        return 'program_flow', {'measured': li.get('measured'), 'complement_lost': li.get('complement_lost'), 'mapped_wrong': li.get('mapped_wrong'),
                                'target_claim': (pf.get('target_claim') or {}).get('ok'), 'program_digest': (pf.get('frame') or {}).get('phys_digest')}
    for x in (pf, wl):
        st = str(x.get('status') or '')
        if st.startswith('blocked'):
            return st, None
    if pf.get('status') == 'pending' or wl.get('status') == 'pending':
        return 'gate_pending', None
    return 'window_ledger_failed', {'problems': (wl.get('problems') or [])[:4]}


# ── prefix contract (S2) ──

def connected_to_master(d: int, c: int, gmap: Sequence[int]):
    """The ``_contract.build_production_symbolic`` g_of rule (lines 164-170) as a function: connected-body record j
    -> master stream record (IC records through ``e2e_ic_meas_positions``, Escape-body records after the merged IC
    block), through the ``add_fixed`` record map ``gmap`` (neighbour records interleave: never a constant offset)."""
    from cultiv._construction import _surface_finish as sf
    from cultiv._construction import _surface_finish_circuit as sfc
    s = sfc.production_sampler(d)
    fx = sfc.fixed_stream(d, c)
    cb = sf.connected_body(d, c)
    n_ic = cb['n_ic']
    meas_pos = s.e2e_ic_meas_positions[c]
    if len(meas_pos) != n_ic or fx['n_merged_meas'] + fx['n_suffix_meas'] != len(gmap):
        raise BlockedPath('blocked_prefix_map', 'fixed-stream record counts differ from the compiler numbering')

    def g_of(j: int) -> int:
        if j < 0 or j >= cb['n_body_records']:
            raise BlockedPath('blocked_prefix_map', f'connected-body record {j} outside the body')
        return gmap[meas_pos[j]] if j < n_ic else gmap[fx['n_merged_meas'] + (j - n_ic)]
    return g_of


def prefix_relations(d: int, c: int, g_of, key2idx: dict[Any, int]) -> list[dict[str, Any]]:
    """The S_act generators at B_prep on master records: every W_c tile (compiler open flow, its sign) and every
    signed extra generator (production records, b), plus the H_esc-mapped records of the production generator map
    (an independent record set of the same generator)."""
    from cultiv._construction import _surface_finish as sf
    jg = sf.junction_generators(d, c)
    pm = sf.production_generator_map(d, c)
    if not pm['ok']:
        raise BlockedPath('blocked_prefix_map', 'production generator map not ok')
    rels = []

    def rel(name, pauli, recs, b):
        if any(q not in key2idx for q, _ in pauli):
            raise BlockedPath('blocked_prefix_map', f'{name}: qubit key outside the master stream')
        r = 0
        for j in recs:
            r ^= 1 << g_of(j)
        rels.append({'name': name, 'pauli': [(key2idx[q], b_) for q, b_ in pauli], 'records': r, 'b': int(b)})
    for i, t in enumerate(jg['tiles']):
        rel(f'W_c tile {i}', t['pauli'], t['records'], t['sign'])
    for i, g in enumerate(jg['extra']):
        rel(f'g_c {i}', g['pauli'], g['records'], g['b'])
    for i, g in enumerate(pm['generators']):
        if g.get('mapped_records') is not None:
            rel(f'g_c {i} (H_esc map)', sf._pk(g['pauli']), g['mapped_records'], g['b_h_esc'])
    return rels


def verify_prefix_relations(circ: stim.Circuit, rels: Sequence[dict[str, Any]], *, snapshot: dict[str, Any] | None = None) -> dict[str, Any]:
    """Exact decision of every moved relation 1 -> (-1)^b P xor rec[R] on the noiseless circuit (``ef.cross_check``:
    holds, the opposite sign fails, the two deciders agree) and, with ``snapshot`` (a complete flow space of the same
    prefix), membership of the signed flow in the snapshot span (R_mapped xor R_snap in the record-only span, the sign
    difference its constant)."""
    from cultiv._construction import _exact_flow as ef
    n = circ.num_qubits
    one = stim.PauliString(n)
    failed, snap_bad = [], []
    sp = SpanBasis(snapshot['flows'], n) if snapshot is not None and snapshot.get('status') == 'complete' else None
    for r in rels:
        ps = stim.PauliString(n)
        x = z = 0
        for q, b in r['pauli']:
            if q >= n:
                failed.append(r['name'])
                break
            ps[q] = b
            x |= (b in 'XY') << q
            z |= (b in 'ZY') << q
        else:
            recs = [i for i in range(r['records'].bit_length()) if (r['records'] >> i) & 1]
            cc = ef.cross_check(circ, one, -ps if r['b'] else ps, recs)
            if not (cc['exact']['holds'] and not cc['exact']['opposite_holds'] and cc['agree']):
                failed.append(r['name'])
            if sp is not None and sp.member((0, 0, x, z, r['records'], r['b'])) != 'signed':
                snap_bad.append(r['name'])
    snap_status = None if snapshot is None else (snapshot.get('status') if sp is None else ('agree' if not snap_bad else 'disagree'))
    ok = not failed and (snapshot is None or (sp is not None and not snap_bad))
    return {'ok': ok, 'n_relations': len(rels), 'failed': failed[:8], 'n_failed': len(failed), 'snapshot': snap_status,
            'snapshot_mismatch': snap_bad[:8]}


def prefix_controls() -> dict[str, Any]:
    """S2 toys: a two-qubit IC (Z0 Z1 measured by ancilla 2, record r) merged with a neighbour memory that measures
    before it (non-constant record map).  The relation moved through the add_fixed map is certified, exact and in the
    snapshot span; negatives: opposite sign, a constant-offset map (neighbour records ignored), an unmappable record
    (blocked_prefix_map), a relation outside the snapshot span."""
    from cultiv._construction import _surface_finish_circuit as sfc
    ic = sfc.parse_instructions(list(stim.Circuit('RX 0 1\nR 2\nTICK\nCX 0 2\nTICK\nCX 1 2\nTICK\nM 2').flattened()), tag='fixed')
    fx = {'stream': ic, 'n_ic_layers': ic.n_layers(), 'n_layers': ic.n_layers()}
    tmpl = lambda t: list(stim.Circuit('R 3' if t % 2 == 0 else 'M 3'))
    sch = production_schedule(fx, {'N': TemplateMemory(tmpl)}, {'N': 1}, 0)
    circ = sch['prod'].circuit()
    g_of = lambda j: sch['gmap'][j]
    good = [{'name': 'Z0Z1', 'pauli': [(0, 'Z'), (1, 'Z')], 'records': 1 << g_of(0), 'b': 0}]
    snap = flow_space(circ)
    pos = {'moved_relation_certified': verify_prefix_relations(circ, good, snapshot=snap)['ok']}
    neg = {'opposite_sign': not verify_prefix_relations(circ, [dict(good[0], b=1)])['ok'],
           'constant_offset_map': not verify_prefix_relations(circ, [dict(good[0], records=1 << 0)])['ok']}

    def toy_map(j):
        if not 0 <= j < len(sch['gmap']):
            raise BlockedPath('blocked_prefix_map', f'record {j} unmappable')
        return sch['gmap'][j]
    try:
        toy_map(5)
        neg['unmappable_blocked'] = False
    except BlockedPath as ex:
        neg['unmappable_blocked'] = ex.status == 'blocked_prefix_map'
    # an exactly valid relation compared with the snapshot of ANOTHER prefix (Z1 not coupled) is refused
    other = stim.Circuit('TICK\nRX 0 1\nR 2\nTICK\nCX 0 2\nTICK\nTICK\nM 2 3')
    neg['snapshot_disagrees'] = not verify_prefix_relations(circ, good, snapshot=flow_space(other))['ok']
    pos['non_constant_map'] = sch['gmap'] != list(range(len(sch['gmap'])))
    return {'positives': pos, 'negatives': neg, 'misses': [k for k, v in {**pos, **neg}.items() if not v], 'gmap': sch['gmap']}


def prefix_contract(d: int, c: int, circ: stim.Circuit, gmap: Sequence[int], key2idx: dict[Any, int], *, b_prep: int,
                    snapshot: bool = True, max_snapshot_qubits: int = 4000) -> dict[str, Any]:
    """P22 on the assembled circuit (noiseless, cut at B_prep): fail-closed ``blocked_prefix_map`` on any failure."""
    try:
        rels = prefix_relations(d, c, connected_to_master(d, c, gmap), key2idx)
        pre = join(layers(circ)[:b_prep])
        snap = None
        if snapshot:
            if pre.num_qubits > max_snapshot_qubits:
                raise BlockedPath('blocked_prefix_map', f'snapshot of {pre.num_qubits} qubits above the limit {max_snapshot_qubits}')
            snap = flow_space(pre)
            if snap['status'] != 'complete':
                raise BlockedPath('blocked_prefix_map', f'boundary snapshot not complete: {snap.get("reason")}')
        v = verify_prefix_relations(pre, rels, snapshot=snap)
    except BlockedPath as ex:
        return {'ok': False, 'status': ex.status, 'reason': ex.reason}
    except (ci.ToolError, KeyError, IndexError, ValueError) as ex:
        return {'ok': False, 'status': 'blocked_prefix_map', 'reason': f'{type(ex).__name__}: {str(ex)[:200]}'}
    return dict(v, status='certified' if v['ok'] else 'blocked_prefix_map',
                reason=None if v['ok'] else 'a moved relation fails its exact decision or the snapshot comparison')


def contract_path_agreement(d: int, c: int) -> dict[str, Any]:
    """``connected_to_master`` against the ``_contract`` path on the same input: the add_fixed record map of
    ``_contract.build_production_symbolic`` (its fixed ops' records in the fixed-stream layers) moved through our rule
    must give the records of its input generators (rev 25: hashable ``ci.pauli`` keys, duplicates / unmatched counted,
    the classical-constant records verified, never skipped)."""
    _progress('contract_path_agreement:start', d=d, c=c)
    try:
        inp = contract_path_inputs(d, c)
    except BlockedPath as ex:
        return {'ok': False, 'reason': ex.reason}
    out = contract_compare(**inp)
    _progress('contract_path_agreement:done', ok=out['ok'], n_compared=out['n_compared'])
    return out


def contract_path_inputs(d: int, c: int) -> dict[str, Any]:
    """The two paths' inputs: ``_contract``'s input generators (record bitmasks in its stream), the junction
    generators, our ``connected_to_master`` rule on its fixed records, and its classical-constant record located
    independently (the 'fixed' M of its 'classical_constant' segment; None when absent)."""
    from cultiv._construction import _surface_finish as sf
    from cultiv._construction import _surface_finish_circuit as sfc
    from cultiv._outer import _contract as con
    fx = sfc.fixed_stream(d, c)
    b = con.build_production_symbolic(d, c, noise=False, interface=False)
    gm, r = [], 0
    for t, block in enumerate(b['prod'].stream.blocks):
        for op in block:
            k_ = sfc._n_meas(op.name, op.targets)
            if t < fx['n_layers'] and op.tag == 'fixed':
                gm.extend(range(r, r + k_))
            r += k_
    g_of = connected_to_master(d, c, gm)
    return {'want_items': list(b['input_generators']), 'jg': sf.junction_generators(d, c), 'g_of': g_of,
            'const_rec': _constant_record(b['prod'])}


def _constant_record(prod) -> int | None:
    from cultiv._construction import _surface_finish_circuit as sfc
    seg = next((s for s in prod.segments if s['label'] == 'classical_constant'), None)
    if seg is None:
        return None
    r = 0
    for t, block in enumerate(prod.stream.blocks):
        for op in block:
            k_ = sfc._n_meas(op.name, op.targets)
            if seg['layers'][0] <= t < seg['layers'][1] and op.tag == 'fixed' and op.name == 'M' and k_ == 1:
                return r
            r += k_
    return None


def contract_compare(want_items, jg, g_of, const_rec) -> dict[str, Any]:
    """Pure comparison of the two paths (rev 29 §21).  ``want_items``: ``_contract``'s (Pauli, record bitmask)
    input generators.  Key = the canonical hashable ``ci.pauli``; a duplicate key fails (never overwritten); every
    junction generator of ``_contract`` is compared (its b = 1 extras with the constant record xor-ed in; a missing
    constant record fails closed); unmatched junction generators (outside ``_contract``'s tracked set) are counted,
    unmatched ``_contract`` generators must be none."""
    want: dict[tuple, int] = {}
    dup = []
    for p, recs in want_items:
        key = ci.pauli(p)
        if key in want:
            dup.append(ci.pj(key))
            continue
        want[key] = recs
    matched, unmatched_jg, bad, n_const, n_const_ok, probs = set(), 0, 0, 0, 0, []
    extra = list(jg['extra'])
    for t in list(jg['tiles']) + extra:
        key = ci.pauli(t['pauli'])
        if key not in want:
            unmatched_jg += 1
            continue
        matched.add(key)
        r_ = 0
        for j in t['records']:
            r_ ^= 1 << g_of(j)
        if t in extra and t.get('b') == 1:
            n_const += 1
            if const_rec is None:
                probs.append(f'constant record of {ci.pj(key)} not found')
                continue
            r_ ^= 1 << const_rec                               # the classical-constant record of _contract (b = 1)
            n_const_ok += r_ == want[key]
        bad += r_ != want[key]
    unmatched_want = sum(1 for k in want if k not in matched)
    ok = bad == 0 and unmatched_want == 0 and not dup and not probs and n_const_ok == n_const and len(matched) > 0
    return {'ok': ok, 'mismatches': bad, 'n_compared': len(matched), 'n_const_checked': n_const_ok, 'n_const': n_const,
            'unmatched_want': unmatched_want, 'unmatched_jg': unmatched_jg, 'duplicate_keys': dup, 'problems': probs}


_PROGRESS_T0: list[float] = []


def _progress(phase: str, **sizes) -> None:
    """One structured progress line on stderr (flushed); never part of a result, digest or fingerprinted data."""
    import sys
    import time
    if not _PROGRESS_T0:
        _PROGRESS_T0.append(time.monotonic())
    sys.stderr.write(json.dumps({'progress': phase, 't': round(time.monotonic() - _PROGRESS_T0[0], 2), **sizes}, default=str) + '\n')
    sys.stderr.flush()


_PROGRESS_LAST: dict[str, tuple[float, int]] = {}


def _progress_every(key: str, done: int, total: int, **extra) -> None:
    """rev 43 D4: a real work counter on stderr (never in a result, digest or fingerprint): emitted at the start
    (done 0), at completion, at every 5 % step and every 30 s; the counts are the actual units done."""
    import time
    now = time.monotonic()
    last = _PROGRESS_LAST.get(key)
    step = max(1, total // 20) if total else 1
    if done == 0 or done >= total or last is None or done // step != last[1] // step or now - last[0] >= 30:
        _PROGRESS_LAST[key] = (now, done)
        _progress(key, done=done, total=total, **extra)
