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


def eval_payload(d: int, c: int, side: str, cand: str, *, window: bool = True) -> dict[str, Any]:
    """(3): the (d, c, s) seam on candidate ``cand`` with the neighbour of the layout candidate: the regular side by
    ``seam_case`` with that neighbour fixed (only span / band chosen), the grafted side by TCMS (``tcms_case``); the
    seam workspace must lie in Res_s u R_d."""
    from cultiv._outer import _four_geometry as fg
    from cultiv._outer import _four_interface as fi
    res = reservation(d)
    lc = layout_neighbour(d, side, cand, res)
    base = {'d': d, 'c': c, 'side': side, 'cand': cand, 'grafted': fi.construction_kind(d, c, side) == 'grafted', 'theta': {s: 0 for s in fi.SIDES},
            'theta_g': 0, 'layout': {'cand': cand, 'n_digest': lc.get('n_digest'), 'R_d': res.get('R_d')}}
    if lc['status'] != 'valid':
        return dict(base, status='layout_invalid', reason=lc.get('reason'))
    gp = fg.candidate_patch(d, c, 0, 0)
    if base['grafted']:
        row = tcms_case(d, c, side, cand, n_code=lc['n'], window=window)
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
    p = eval_payload(d, c, side, cand)
    if p.get('status') not in TERMINAL_EVAL:
        return {'status': p.get('status'), 'stored': False, 'reason': 'non-terminal (unresolved) evaluations are not stored'}
    st.put('four_interface_eval', key, p)
    return {'status': p['status'], 'stored': True}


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
    st.put('four_interface', key, dict(ev, layout_digest=dig[pv.input_name('four_layout', {'d': d})]), input_digests=dig)
    return {'status': ev.get('status')}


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
    if res.x is None:
        return None
    return [j for j in range(J) if res.x[j] > 0.5]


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
            'n_deformed_nonlocal': len(nonlocal_def), 'n_free_site_x': added, 'code': m, 'x_tiles': chosen, 'x_roles': why}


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
    if not _Alg(dict(dom, zc=z_new)).roles_ok(list(range(len(z_new)))):
        return dict(out, stage='roles', ok=False, reason='role one-hot / site capacity violated')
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
        return dict(out, stage='algebra', ok=False, reason=alg.get('reason'))
    out['algebra'] = {k: alg[k] for k in ('r_a', 'r_b', 'pi_dim', 'bad_pi', 'kernel_dim', 'lost_x_stabilisers', 'deformed', 'k',
                                          'noncommuting_pairs', 'in_span', 'e_complement_pair', 'l1_prediction', 'direct_decision', 'l1_agrees')}
    if not alg['l1_agrees']:
        return dict(out, stage='l1_disagreement', ok=False, reason='L1 prediction differs from the direct decision (tool / lemma defect)')
    if not alg['direct_decision']:
        return dict(out, stage='algebra', ok=False, reason='A2 (b)/(c)/(d)/(f) not met')
    loc = localise(dom, z_new, alg)
    out['local'] = {k: loc[k] for k in ('ok', 'dim_x', 'rank_local', 'same_group', 'n_deformed_local', 'n_deformed_nonlocal', 'n_free_site_x')}
    if not loc['ok']:
        return dict(out, stage='locality', ok=False, reason='no local generating set of the X part in the domain')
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
        return dict(out, stage='structure', ok=False, reason='structural certificate fails')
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
    rz = fg.realise(dom['d'], dom['c'], {'code': m, 'extension': rows_m, 'h_frame': dom['h_eff']})
    out['realisation'] = {k: rz.get(k) for k in ('ok', 'problems', 'n_primitives', 'n_kept_production_flows', 'n_bad_edges', 'layer_conflicts',
                                                  'digest', 'path', 'search_status')}
    if not rz.get('ok'):
        return dict(out, stage='hardware', ok=False, reason='hardware realisation fails')
    sd = fg.static_distance(m)
    out['p1'] = sd
    out['p1_ok'] = all(sd[b]['status'] == 'exact' and (sd[b]['value'] or 0) >= fi.REQUIRED for b in 'XZ')
    if not out['p1_ok']:
        return dict(out, stage='distance', ok=False, reason='static distance below 15 or not exact')
    ins = fi.instrument_case(dom['pw'], dom['nw'], m, dom['side'], window=window, ba=dom['ba'], relabel=dom['relabel'], strip_keys=dom['strip'])
    out['instrument'] = ins
    # §A3 gate path: the adopted round rebuilt and digest-checked; the actual-instance program / window ledger are
    # required as well and fail closed until produced for this design (no grafted design has reached this point)
    gpm = {'code': m, 'extension': rows_m, 'h_frame': dom['h_eff']}
    rc = tcms_round_circuit(dom['d'], dom['c'], gpm, rz)
    out['gate_certificates'] = {
        'round_circuit': {'ok': rc['ok'], 'digest': rc.get('digest'), 'reason': rc.get('reason')},
        'program_flow': {'ok': False, 'status': 'pending', 'reason': 'actual-instance program assembly (P production prefix, N_s and spectator '
                                                                    'memories, split) not produced for this design'},
        'window_ledger': {'ok': False, 'status': 'pending', 'reason': 'actual-instance window correspondence not produced for this design'}}
    sci_ok = bool(ins.get('ok') and (ins.get('window_all_pass') or not window)) and rc['ok']
    if not sci_ok:
        return dict(out, stage='instrument', ok=False, reason='instrument / merge window / rebuilt round fails')
    if gate_certificates_ok(out):
        # review F43: every scientific check of this design passed; only the actual-instance program / window
        # certificates are not produced yet -- a pending tool state, never a failure of the candidate (no no-good)
        return dict(out, stage='gate_pending', ok=False, gate_pending=True,
                    reason='actual-instance program / window certificates not produced (pending, not a candidate failure)')
    return dict(out, stage='instrument', ok=True, reason=None)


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


def search_state_key(dom: dict[str, Any], method: str, time_limit: float) -> dict[str, Any]:
    from cultiv._outer import _store
    return {'domain': domain_digest(dom), 'method': method, 'time_limit': time_limit,
            'source': _store.source_fingerprint('four_interface')['combined']}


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
            if ev.get('gate_pending'):
                return dict(base, status='candidate_pending_gate_certificates', design=ev, tried=tried)
        return dict(base, status='unresolved', tried=tried, reason='deterministic seeds did not produce a passing design')
    key = search_state_key(dom, method, time_limit)
    st = (load_search_state(checkpoint_dir, key) if checkpoint_dir is not None else None) or \
        {'cuts': [], 'cut_evidence': [], 'nogoods': [], 'nogood_stages': [], 'sigs': [], 'iterations': 0, 'stagnant': 0, 'tried': []}
    resumed = st['iterations']
    cuts, nogoods, sigs = st['cuts'], st['nogoods'], st['sigs']
    tried = st['tried']

    def persist():
        if checkpoint_dir is not None:
            save_search_state(checkpoint_dir, key, st)

    def summary(**kw):
        return dict(base, n_cuts=len(cuts), n_nogoods=len(nogoods), iterations=st['iterations'], resumed_from=resumed, tried=tried[-8:],
                    state={'cuts': cuts, 'cut_evidence': st['cut_evidence'], 'nogoods': nogoods, 'nogood_stages': st['nogood_stages']}, **kw)
    for _ in range(unit):
        sel = _milp(alg, cuts, nogoods, time_limit=time_limit)
        if sel is None:
            return summary(status='unresolved', reason='MILP infeasible / no solution under the recorded cuts (not a certificate)')
        if sorted(sel) in [sorted(x) for x in nogoods]:
            return summary(status='unresolved', reason='tool defect: the MILP returned an excluded assignment')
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
            tried.append({'it': it, 'stage': 'r_b_cut', 'n_sel': len(sel), 'new_cuts': len(new)})
            st['stagnant'] = 0 if new else st['stagnant'] + 1
        else:
            ev = evaluate_design(dom, sel, heavy=heavy, window=window)
            tried.append({'it': it, 'stage': ev['stage'], 'ok': ev['ok'], 'reason': ev.get('reason'), 'n_sel': len(sel)})
            if ev['ok']:
                persist()
                return summary(status='found', design=ev)
            if ev.get('gate_pending'):
                persist()
                return summary(status='candidate_pending_gate_certificates', design=ev)
            sig = ev['stage']
            st['stagnant'] = st['stagnant'] + 1 if sig in sigs[-3:] else 0
            sigs.append(sig)
            nogoods.append(list(sel))
            st['nogood_stages'].append(sig)
        persist()
        if st['stagnant'] >= 3:
            return summary(status='unresolved', reason='stagnation (3 units without a new sound cut or with a repeated signature)', replan_trigger=True)
    return summary(status='unresolved', reason=f'CEGAR unit of {unit} iterations used (state {"saved" if checkpoint_dir else "returned"}; not a failure)')


def _public(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _public(v) for k, v in x.items() if not str(k).startswith('_')}
    if isinstance(x, (list, tuple)):
        return [_public(v) for v in x]
    return x


def tcms_case(d: int, c: int, side: str, cand: str, *, levels=LEVELS, methods=METHODS, heavy: bool = True, window: bool = True,
              n_code: ci.Code | None = None, gp: dict[str, Any] | None = None) -> dict[str, Any]:
    """The grafted (d, c, s) seam on candidate ``cand`` (neighbour fixed by the candidate / the common layout):
    levels D1 then D2, the three methods on the same domain and judge; the first design passing every check is
    adopted (with its design tuple), the per-method results are kept side by side (§B2 comparison)."""
    row: dict[str, Any] = {'d': d, 'c': c, 'side': side, 'cand': cand, 'family': 'TCMS', 'grafted': True, 'levels': {}}
    row['class_capture'] = {k: v for k, v in class_capture_certificate(d, c, side).items() if k in ('status', 'verified', 'w_face_support', 'scope')} \
        if gp is None else None
    for lv in levels:
        dom = seam_domain(d, c, side, cand, lv, n_code=n_code, gp=gp)
        if dom['status'] != 'ok':
            row['levels'][lv] = {'status': dom['status'], 'reason': dom.get('reason')}
            continue
        row.update(beta_P=dom['beta_P'], beta_N=dom['beta_N'], map='BA' if dom['ba'] else 'direct', relabel=dom['relabel'])
        res = {}
        for mth in methods:
            r = tcms_search(dom, mth, heavy=heavy, window=window)
            res[mth] = _public(r)
            if r['status'] == 'found' and 'adopted' not in row:
                ev = r['design']
                row['adopted'] = {'level': lv, 'method': mth}
                row.update(status='evaluated', d1=True, k=1, pi=ev['pi'], pi_mixed=ev['pi_mixed'], pi_work=['Z_PZ_N'],
                           strip=[list(q) for q in used_strip(dom, [dom['zc'][j] for j in ev['sel']])],
                           design_tuple={'cand': cand, 'level': lv, 'z_new': [[list(_k(dom['zc'][j].measure)), ci.pj(dom['zc'][j].pauli)]
                                                                               for j in ev['sel']]},
                           grafted_structure={'k_kept': ev['structure']['k_kept'], 'seam_complete': ev['structure']['k'] == 1,
                                              'split_restored': ev['structure']['split_restored'], 'ok': True},
                           realisation=ev.get('realisation'), p1=ev.get('p1'), p1_ok=ev.get('p1_ok'), instrument=ev.get('instrument'),
                           gate_certificates=ev.get('gate_certificates'),
                           code_digest=ci._sha(str((ev['_code'].data, ev['_code'].tiles))))
        row['levels'][lv] = {'status': 'ok', 'n_strip': len(dom['strip']), 'n_candidates': len(dom['zc']), 'methods': res}
        if 'adopted' in row:
            break
    if 'adopted' not in row:
        states = [m['status'] for lv in row['levels'].values() for m in (lv.get('methods') or {}).values()]
        all_inf = bool(states) and all(s == 'domain_infeasible' for s in states)
        lv_states = {lv.get('status') for lv in row['levels'].values()}
        if 'candidate_pending_gate_certificates' in states:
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

def tcms_round_circuit(d: int, c: int, gp_m: dict[str, Any], rz: dict[str, Any]) -> dict[str, Any]:
    """The adopted round circuit from a realisation result ``rz`` (``fg.realise``), re-checked; refused unless the
    rebuilt circuit's digest equals the adopted digest."""
    from cultiv._outer import _four_geometry as fg
    path = rz.get('path')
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


def window_mechanisms(built: dict[str, Any]) -> dict[str, Any]:
    """Ledger W of an approved window (noise on): data mechanisms (slice t, qubit key, P) with p = noise on the active
    data of slice t (the X_ERROR / Z_ERROR targets of that slice), measurement mechanisms (record j) with p = the
    record's flip probability; the active set per slice; responses by one injection each into the noiseless window."""
    circ = built['circuit']
    keys = list(built['space'].qubits)
    slices, cur_x, rec, meas_p, p = [], [], 0, {}, None
    for inst in circ.flattened():
        if inst.name == 'X_ERROR':
            cur_x = [keys[t.value] for t in inst.targets_copy()]
            p = inst.gate_args_copy()[0]
        elif inst.name == 'TICK':
            slices.append({'active': cur_x, 'p': p if cur_x else None})
            cur_x = []
        elif inst.name not in _ANNOT:
            gd = stim.gate_data(inst.name)
            if gd.produces_measurements:
                for _ in _targets_meas(inst):
                    a = inst.gate_args_copy()
                    if a and a[0] > 0:
                        meas_p[rec] = a[0]
                    rec += 1
    clean = one_record_per_instruction(circ.without_noise())
    k2i = {k: i for i, k in enumerate(keys)}
    ledger = []
    for t, s in enumerate(slices):
        for q in s['active']:
            for P in 'XZ':
                resp = _response(_with_pauli_at(clean, t + 1, k2i[q], P))
                ledger.append({'id': ['data', t, list(q) if isinstance(q, tuple) else q, P], 'p': s['p'], 'response': resp, 'source': len(ledger)})
    for j, p in sorted(meas_p.items()):
        ledger.append({'id': ['meas', j], 'p': p, 'response': _response(_with_record_flips(clean, [j])), 'source': len(ledger)})
    return {'ledger': ledger, 'active': [sorted(map(str, s['active'])) for s in slices], 'n_slices': len(slices), 'clean': clean, 'keys': keys}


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


def window_correspondence(built: dict[str, Any], gate: stim.Circuit, gmap: dict[str, Any], *, ledger_w: dict | None = None,
                          tamper: dict | None = None) -> dict[str, Any]:
    """§A3 window correspondence of the approved window ``built`` and the noiseless gate circuit ``gate`` (qubit keys
    ``gmap['keys']``), with the declared map: 'tick_of_slice' (gate TICK after which slice t's data errors act),
    'record_map' {window record j: (raw records, sign)}, 'data_keys' (gate data qubits), 'segments' [(raw start, raw
    end) per window boundary].  ``tamper`` (negative controls only): {'p_scale', 'duplicate', 'fj_override',
    'merge_sources'} applied to C_map.  Result: structure (a)-(c), the 1:1 ledger comparison (the G2 condition) and the
    raw-flip diagnostic (never a G2 condition)."""
    tamper = tamper or {}
    lw = ledger_w or window_mechanisms(built)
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
    for recs in rels:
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
    # ③ C_map ledger
    rows = []
    for i in range(nw_rec):
        rs, _ = rmap.get(i, ([], 0))
        v = 0
        for r in rs:
            v ^= 1 << r
        rows.append(v)
    cmap, fj = [], {}
    for e in lw['ledger']:
        if e['id'][0] == 'data':
            _, t, q, P = e['id']
            qk = _k(tuple(q)) if isinstance(q, list) else q
            if qk not in gk2i:
                probs.append(f'data mechanism on {q}: qubit absent from the gate circuit')
                continue
            resp = _response(_with_pauli_at(gmapped, ticks[t], gk2i[qk], P)) if t < len(ticks) else None
            cmap.append({'id': e['id'], 'p': e['p'], 'response': resp, 'source': len(cmap)})
        else:
            j = e['id'][1]
            sol = solve_fj(rows, j, n_raw) if j not in (tamper.get('fj_override') or {}) else \
                {'status': 'ok', 'records': tamper['fj_override'][j]}
            fj[j] = sol
            if sol['status'] != 'ok':
                probs.append(f'measurement mechanism {j}: F_j {sol["status"]} (correspondence fails, G2 pending)')
                continue
            cmap.append({'id': e['id'], 'p': e['p'], 'response': _response(_with_record_flips(gmapped, sol['records'])),
                         'source': len(cmap), 'F_j': sol['records']})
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
        if len(rs) > 1:
            diag[str(j)] = {str(r): _response(_with_record_flips(gmapped, [r])) for r in rs}
    ok = not probs
    full = lambda led: [{'id': e['id'], 'p': e['p'], 'response': [list(x) for x in (e['response'] or ((), ()))], 'source': e['source'],
                         **({'F_j': e['F_j']} if 'F_j' in e else {})} for e in led]
    # review F48: the complete ledgers, the record map and the circuit digests are kept for independent re-verification
    return {'ok': ok, 'status': 'certified' if ok else 'failed', 'problems': probs, 'structure': {'a': a_ok, 'b': b_ok, 'c_bad': c_bad},
            'ledger_w': len(lw['ledger']), 'ledger_cmap': len(cmap), 'ledger': lc, 'F_j': fj, 'raw_flip_diagnostic': diag,
            'ledger_w_full': full(lw['ledger']), 'ledger_cmap_full': full(cmap),
            'record_map': {str(j): [list(rs), s] for j, (rs, s) in sorted(rmap.items())}, 'tick_of_slice': list(ticks),
            'window_digest': ci._sha(str(lw['clean'])), 'gate_digest': ci._sha(str(gclean)),
            'labels': {'distance': 'phenomenological window distance mapped to this circuit (never a gate-level physical distance)',
                       'cmap': 'comparison object only (never the production noise model, never a physical certificate)',
                       'diagnostic': 'raw single-record flips: diagnostic only, not a G2 condition'}}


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


def gate_certificates_ok(row: dict[str, Any]) -> list[str]:
    """§A3 judge link: a TCMS row is acceptable only with all three gate-path certificates present and passing --
    the rebuilt round circuit (digest equal), the flow certificate of the program, the 1:1 mechanism ledger of the
    window correspondence."""
    gc = row.get('gate_certificates') or {}
    out = []
    for k in ('round_circuit', 'program_flow', 'window_ledger'):
        v = gc.get(k)
        if not isinstance(v, dict) or v.get('ok') is not True:
            out.append(f'gate certificate {k} missing or failing')
    # review F48 / F44: the window certificate re-verifies from its full ledgers, the program certificate carries a
    # passing logical-instrument comparison (summaries alone never pass)
    if isinstance(gc.get('window_ledger'), dict) and gc['window_ledger'].get('ok') is True:
        out += [f'window_ledger: {x}' for x in window_certificate_problems(gc['window_ledger'])]
    pf = gc.get('program_flow')
    if isinstance(pf, dict) and pf.get('ok') is True:
        if not (pf.get('logical_instrument') or {}).get('ok') or (pf.get('flow_space') or {}).get('status') != 'complete':
            out.append('program_flow: no passing logical-instrument comparison on a complete flow space')
    return out


_TOY_CERTS: dict[str, Any] = {}


def toy_gate_certificates() -> dict[str, Any]:
    """Genuine certificates of the toy A3 path (two-patch program, standard window map), for acceptance-test
    fixtures of the judge only (never evidence of an actual seam)."""
    if not _TOY_CERTS:
        built, _ = _toy_window()
        g, gm = _toy_gate(built)
        win = window_correspondence(built, g, gm)
        keys = lambda tag: [(tag, 'd0'), (tag, 'd1'), (tag, 'a')]
        pre = [{'name': t, 'circuit': _toy_patch(2), 'keys': keys(t)} for t in ('P', 'N', 'S')]
        suf = [{'name': t + '_suffix', 'circuit': _toy_patch(1), 'keys': keys(t)} for t in ('P', 'N', 'S')]
        mk = [('P', 'd0'), ('s', 0), ('N', 'd0'), ('m', 1), ('m', 2)]
        rnd = stim.Circuit('R 3\nTICK\nCX 0 3\nTICK\nCX 1 3\nTICK\nM 3\nTICK\nR 4\nTICK\nCX 1 4\nTICK\nCX 2 4\nTICK\nM 4\nTICK')
        prog = tcms_program(pre, {'round': rnd, 'keys': mk, 'strip': [('s', 0)]}, suf, rounds=3)
        k2i = prog['stitch']['k2i']
        off = next(p['rec_offset'] for p in prog['stitch']['parts'] if p['name'] == 'merge')
        b = lambda *ks: sum(1 << k2i[k] for k in ks)
        t_claim = {'name': 'T_measured', 'flow': (0, b(('P', 'd0'), ('N', 'd0')), 0, 0, (1 << off) | (1 << (off + 1)), 0)}
        lg = {'X_P': (b(('P', 'd0'), ('P', 'd1')), 0), 'Z_P': (0, b(('P', 'd0'))), 'X_N': (b(('N', 'd0'), ('N', 'd1')), 0), 'Z_N': (0, b(('N', 'd0')))}
        stabs = [(0, b(('P', 'd0'), ('P', 'd1'))), (0, b(('N', 'd0'), ('N', 'd1')))]
        pf = verify_tcms_program(prog, [t_claim], [(pre[2], suf[2])], logicals=lg, input_stabilizers=stabs)
        _TOY_CERTS.update({'round_circuit': {'ok': True, 'digest': 'toy'}, 'program_flow': json.loads(json.dumps(pf, default=str)),
                           'window_ledger': json.loads(json.dumps(win, default=str))})
    return json.loads(json.dumps(_TOY_CERTS))


def window_certificate_problems(cert: dict[str, Any]) -> list[str]:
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
