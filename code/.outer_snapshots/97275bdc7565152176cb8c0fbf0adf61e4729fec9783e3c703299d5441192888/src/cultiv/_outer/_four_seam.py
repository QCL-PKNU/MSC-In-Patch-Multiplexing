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
    probs = []
    if lay_d is None:
        return ['no current four_layout for this d (missing or ambiguous: fail-closed)']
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

LEVELS = ('D1', 'D2')
METHODS = ('M-A0', 'M-C', 'M-A')
CEGAR_UNIT = 50
SEAM_GAPS = (1, 2)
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
    gp = gp if gp is not None else fg.candidate_patch(d, c, theta, theta_g)
    if 'status' not in gp:
        gp = dict(gp, status='constructed')
    base = {'d': d, 'c': c, 'side': side, 'cand': cand, 'level': level, 'theta': theta, 'theta_g': theta_g}
    if gp['status'] != 'constructed':
        return dict(base, status='patch_not_constructed', reason=gp.get('status'))
    p0, prior = gp['code'], gp['extension']
    prod = {_k(a) for a in pc.winner_ancillas(d, c)}
    bc = fg.boundary_classification(p0, production_ancillas=prod)[side]
    if bc['beta'] not in ('X', 'Z'):
        return dict(base, status='construction_invalid', reason=f'D1 beta {bc["beta"]}')
    bn = fi.neighbour_bases(d)['beta_N'][side]
    ba = bc['beta'] != bn
    relabel = bn == 'Z'
    p1 = fi.hadamard(p0, 'P^H') if ba else p0
    ax, sg = fg._OUT[side]
    lat = 1 - ax
    e = bc['edge']
    n_edge = int(e + sg * (int(bc['max_protrusion']) + 1)) + sg * gap
    n = n_code if n_code is not None else fi.neighbour_at(side, bn, n_edge, (0 + off, 14 + off), kappa)
    if n is None:
        return dict(base, status='neighbour_missing')
    g = (lambda x: fi.hadamard(x, x.name)) if relabel else (lambda x: x)
    pw, nw = g(p1), g(n)
    data = {_k(q) for q in p0.data} | {_k(q) for q in n.data}
    centres = {_k(t.measure) for c_ in (p0, n) for t in c_.tiles if t.measure is not None}
    a_of = lambda q: sg * q[ax]
    a_e = sg * e
    a_n = min(a_of(q) for q in n.data)
    edge_lats = [q[lat] for q in n.data if a_of(q) == a_n] + [q[lat] for q in p0.data if a_of(q) >= a_e]
    lo, hi = min(edge_lats) - 1, max(edge_lats) + 1
    region = []
    for i in range(int(round(2 * a_e)) + 1, int(round(2 * a_n))):
        for j in range(int(round(2 * lo)), int(round(2 * hi)) + 1):
            if (i % 2) != (j % 2):
                continue
            q = [0.0, 0.0]
            q[ax], q[lat] = sg * i / 2, j / 2
            region.append(_k(q))
    forbid = data | centres | prod if level == 'D1' else data | (centres - prod)
    free = [q for q in region if q not in forbid]
    strip = sorted(q for q in free if _is_int_site(q))
    sset = set(strip)
    anc = sorted(q for q in free if not _is_int_site(q))
    if level == 'D2':
        anc += sorted(q for q in region if q in prod and q not in data)
    # Z_new candidates S subset W(a) (plan §B3): every subset of weight >= 2 with at least one strip qubit, at most one
    # operation per ancilla site (the MILP / seeds enforce it); a strip qubit in no selected check stays idle in |+>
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
                region=region, lateral=(lo, hi), n_edge=n_edge, prod=sorted(prod & set(region)), gap=gap, offset=off, kappa=kappa)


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
    used: set = set()
    for j in order:
        site = _k(alg.dom['zc'][j].measure)
        if site in used:
            continue
        trial = sel + [j]
        if alg.r_b_bad(trial):
            continue
        sel = trial
        used.add(site)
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
    nv = 2 * J + K + Q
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
    for j, t in enumerate(alg.dom['zc']):
        sites.setdefault(_k(t.measure), []).append(j)
    ineq = lil_matrix((J + len(sites) + len(cuts) + len(nogoods), nv))
    lb_, ub_ = [], []
    for j in range(J):
        ineq[j, J + j] = 1
        ineq[j, j] = -1
        lb_.append(-np.inf)
        ub_.append(0)
    r = J
    for js in sites.values():                    # one operation per ancilla site
        for j in js:
            ineq[r, j] = 1
        lb_.append(-np.inf)
        ub_.append(1)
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
    ub = np.concatenate([np.ones(2 * J + K), np.maximum(deg // 2 + 1, 1)])
    cost = np.concatenate([np.ones(J), np.zeros(J + K + Q)])
    res = milp(cost, constraints=cons, integrality=np.ones(nv), bounds=Bounds(np.zeros(nv), ub),
               options={'time_limit': time_limit, 'disp': False})
    if res.x is None:
        return None
    return [j for j in range(J) if res.x[j] > 0.5]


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
    used = set(zcent)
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
        if cols and cen not in zcent:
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
        if cen in used:
            continue
        v = xmask(t)
        if any(_pc(v & z) & 1 for z in zvecs) or _reduce(piv_f, v)[0]:
            continue
        r_, _ = _reduce(sel_piv, v)
        if not r_:
            continue
        take(t, 'free_site')
        used.add(cen)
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
    flux_c = [t for t in dom['xc'] if all(_k(q) in set(dom['strip']) for q, _ in t.pauli) and _k(t.measure) not in {_k(z.measure) for z in z_new}]
    alg = tcms_algebra(dom['pw'], dom['nw'], dom['strip'], z_new, flux_candidates=flux_c)
    out: dict[str, Any] = {'sel': list(sel), 'z_new_centres': [list(_k(t.measure)) for t in z_new]}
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
                        'centres_unique': len({_k(t.measure) for t in m.tiles if t.measure is not None}) == sum(1 for t in m.tiles if t.measure is not None)}
    st = out['structure']
    if not (chk['k'] == 1 and not chk['noncommuting_pairs'] and in_span == ['Z_PZ_N'] and st['k_kept'] and st['split_restored'] and st['centres_unique']):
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
    ok = bool(ins.get('ok') and (ins.get('window_all_pass') or not window))
    return dict(out, stage='instrument', ok=ok, reason=None if ok else 'instrument / merge window fails')


def _order_checkerboard(dom: dict[str, Any], colouring: str) -> list[int]:
    return sorted(range(len(dom['zc'])), key=lambda j: (ci.colour_basis(dom['zc'][j].measure[0], dom['zc'][j].measure[1], colouring) != 'Z',
                                                        -len(dom['zc'][j].pauli), j))


def _order_distance(dom: dict[str, Any]) -> list[int]:
    from cultiv._outer import _four_geometry as fg
    ax, sg = fg._OUT[dom['side']]
    return sorted(range(len(dom['zc'])), key=lambda j: (sg * dom['zc'][j].measure[ax], -len(dom['zc'][j].pauli), j))


def tcms_search(dom: dict[str, Any], method: str, *, unit: int = CEGAR_UNIT, heavy: bool = False, window: bool = True,
                time_limit: float = 300.0) -> dict[str, Any]:
    """One method on one domain.  Returns status found / domain_infeasible (dual witness) / unresolved with the
    progress diagnostics (cuts by kind, no-goods, conflict signatures, stagnation)."""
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
        return dict(base, status='unresolved', tried=tried, reason='deterministic seeds did not produce a passing design')
    cuts, nogoods, sigs = [], [], []
    stagnant = 0
    for it in range(unit):
        sel = _milp(alg, cuts, nogoods, time_limit=time_limit)
        if sel is None:
            return dict(base, status='unresolved', reason='MILP infeasible / no solution under the recorded cuts (not a certificate)',
                        n_cuts=len(cuts), n_nogoods=len(nogoods), iterations=it, tried=tried[-8:])
        bad = alg.r_b_bad(sel)
        if bad:
            new = [b for b in bad if b not in cuts]
            cuts += new
            tried.append({'it': it, 'stage': 'r_b_cut', 'n_sel': len(sel), 'new_cuts': len(new)})
            stagnant = 0 if new else stagnant + 1
        else:
            ev = evaluate_design(dom, sel, heavy=heavy, window=window)
            tried.append({'it': it, 'stage': ev['stage'], 'ok': ev['ok'], 'reason': ev.get('reason'), 'n_sel': len(sel)})
            if ev['ok']:
                return dict(base, status='found', design=ev, iterations=it + 1, n_cuts=len(cuts), n_nogoods=len(nogoods), tried=tried[-8:])
            sig = ev['stage']
            stagnant = stagnant + 1 if sig in sigs[-3:] else 0
            sigs.append(sig)
            nogoods.append(list(sel))
        if stagnant >= 3:
            return dict(base, status='unresolved', reason='stagnation (3 units without a new sound cut or with a repeated signature)',
                        n_cuts=len(cuts), n_nogoods=len(nogoods), iterations=it + 1, tried=tried[-8:], replan_trigger=True)
    return dict(base, status='unresolved', reason=f'CEGAR unit of {unit} iterations used (resumable; not a failure)', n_cuts=len(cuts),
                n_nogoods=len(nogoods), iterations=unit, tried=tried[-8:])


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
                           strip=[list(q) for q in dom['strip']], design_tuple={'cand': cand, 'level': lv, 'z_new': [list(_k(dom['zc'][j].measure)) for j in ev['sel']]},
                           grafted_structure={'k_kept': ev['structure']['k_kept'], 'seam_complete': ev['structure']['k'] == 1,
                                              'split_restored': ev['structure']['split_restored'], 'ok': True},
                           realisation=ev.get('realisation'), p1=ev.get('p1'), p1_ok=ev.get('p1_ok'), instrument=ev.get('instrument'),
                           code_digest=ci._sha(str((ev['_code'].data, ev['_code'].tiles))))
        row['levels'][lv] = {'status': 'ok', 'n_strip': len(dom['strip']), 'n_candidates': len(dom['zc']), 'methods': res}
        if 'adopted' in row:
            break
    if 'adopted' not in row:
        states = [m['status'] for lv in row['levels'].values() for m in (lv.get('methods') or {}).values()]
        all_inf = bool(states) and all(s == 'domain_infeasible' for s in states)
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
    want = [tuple(x) for x in design_tuple['z_new']]
    by_c = {_k(t.measure): j for j, t in enumerate(dom['zc'])}
    if any(_k(x) not in by_c for x in want):
        return {'ok': False, 'reason': 'Z_new centre outside the domain'}
    ev = evaluate_design(dom, [by_c[_k(x)] for x in want], heavy=False)
    if not ev['ok']:
        return {'ok': False, 'reason': ev.get('reason')}
    return {'ok': True, 'code_digest': ci._sha(str((ev['_code'].data, ev['_code'].tiles))), 'structure': ev['structure']}
