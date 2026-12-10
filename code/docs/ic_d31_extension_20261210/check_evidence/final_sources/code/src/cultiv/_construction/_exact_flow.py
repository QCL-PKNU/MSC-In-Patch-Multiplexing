"""Exact (deterministic) signed stabilizer-flow check (plan R1 / R5 / R8, defect D8).

``stim.Circuit.has_flow(..., unsigned=False)`` decides the sign by 256 randomized trials (stim 1.14
caveat: false-positive probability 2^-256).  That is a cross-check, not an algebraic certificate.  This
module decides a flow ``P -> Q xor rec[R]`` exactly by backward Heisenberg propagation of the signed
Pauli ``Q`` through the noiseless circuit:

* unitary instruction U:            O <- U^dag O U (``stim.PauliString.before``, phases exact);
* single-qubit / product measurement of the signed Pauli M with record k (inverted targets flip M):
  O must commute with M (else no flow); if k in R, R <- R - {k} and O <- O * M;
* reset to the +1 eigenstate of B on qubit q (R / RX / RY; MR* = measure then reset): O restricted to q
  must be I or B (else no flow); the q factor is dropped (sign unchanged since B|b> = +|b>);
* stochastic instructions (DEPOLARIZE*, *_ERROR, PAULI_CHANNEL_*, E / ELSE_CORRELATED_ERROR) are ignored
  (they are noise, not part of the ideal flow); heralded noise records are constant 0 in the ideal
  circuit; MPAD records are their constant value;
* annotations (DETECTOR, OBSERVABLE_INCLUDE, TICK, coordinates) are ignored; classically controlled
  gates and unknown non-unitary instructions raise ``ToolError`` (never silently accepted).

At the circuit start every remaining record must have been consumed and the resulting signed Pauli is
compared with ``P``: equal -> the signed flow holds; equal up to sign -> the opposite sign holds; otherwise
no flow (``status='no_flow'``).  Physical Pauli gates (``X``, ``Y``, ``Z``) are unitary and change the
sign; ``X_ERROR(1)`` is stochastic and is ignored -- the two are distinguished explicitly.
"""

from __future__ import annotations

from typing import Any, Iterable

import stim

from cultiv._construction import _common_interface as ci

_ANNOTATIONS = frozenset({'DETECTOR', 'OBSERVABLE_INCLUDE', 'TICK', 'QUBIT_COORDS', 'SHIFT_COORDS'})
_SINGLE_MEAS = {'M': 'Z', 'MZ': 'Z', 'MX': 'X', 'MY': 'Y'}
_MEAS_RESET = {'MR': 'Z', 'MRZ': 'Z', 'MRX': 'X', 'MRY': 'Y'}
_RESETS = {'R': 'Z', 'RZ': 'Z', 'RX': 'X', 'RY': 'Y'}
_PAIR_MEAS = {'MXX': 'X', 'MYY': 'Y', 'MZZ': 'Z'}
_HERALDED = frozenset({'HERALDED_ERASE', 'HERALDED_PAULI_CHANNEL_1'})
IGNORED_LABEL = 'stochastic instructions (noise channels) ignored; physical Pauli gates propagated'


def _single(n: int, q: int, b: str, sign: int = 1) -> stim.PauliString:
    p = stim.PauliString(n)
    p[q] = b
    return p if sign > 0 else -p


def _commutes(a: stim.PauliString, b: stim.PauliString) -> bool:
    return a.commutes(b)


def _measure(o: stim.PauliString, r: set[int], m: stim.PauliString, k: int) -> stim.PauliString | None:
    if not _commutes(o, m):
        return None
    if k in r:
        r.discard(k)
        o = o * m
    return o


def _reset(o: stim.PauliString, q: int, b: str) -> stim.PauliString | None:
    have = 'IXYZ'[o[q]] if o[q] else 'I'
    if have == 'I':
        return o
    if have != b:
        return None
    o = o.copy()
    o[q] = 'I'
    return o


def _groups(targets: list[stim.GateTarget]) -> list[list[stim.GateTarget]]:
    out: list[list[stim.GateTarget]] = []
    i = 0
    while i < len(targets):
        g = [targets[i]]
        i += 1
        while i < len(targets) and targets[i].is_combiner:
            g.append(targets[i + 1])
            i += 2
        out.append(g)
    return out


def _product(n: int, group: list[stim.GateTarget]) -> stim.PauliString:
    p = stim.PauliString(n)
    sign = 1
    for t in group:
        b = 'X' if t.is_x_target else ('Y' if t.is_y_target else 'Z')
        p *= _single(n, t.value, b)
        if t.is_inverted_result_target:
            sign = -sign
    return p if sign > 0 else -p


def backward(circ: stim.Circuit, out: stim.PauliString, records: Iterable[int]) -> dict[str, Any]:
    """Propagate the signed ``out`` (with the record set) to the circuit start.  Returns
    ``{'start': PauliString | None, 'reason': str | None}``."""
    flat = circ.flattened()
    n = max(flat.num_qubits, len(out))
    o = _pad(out, n)
    total = flat.num_measurements
    r = set()
    for x in records:
        k = x if x >= 0 else total + x
        if not 0 <= k < total:
            raise ci.ToolError(f'record {x} outside the circuit')
        r ^= {k}
    k_next = total                                    # records are numbered backwards from here
    insts = list(flat)
    for inst in reversed(insts):
        name = inst.name
        if name in _ANNOTATIONS:
            continue
        gd = stim.gate_data(name)
        tg = inst.targets_copy()
        if any(t.is_measurement_record_target or t.is_sweep_bit_target for t in tg):
            raise ci.ToolError(f'classically controlled instruction {name} is not supported by the exact check')
        if name in _HERALDED:
            nm = len(tg)
            k_next -= nm
            r -= set(range(k_next, k_next + nm))      # ideal heralds are 0
            continue
        if gd.is_noisy_gate and not gd.produces_measurements:
            continue                                  # stochastic channel: ignored (noise-free flow)
        if name == 'MPAD':
            vals = [t.value for t in tg]
            k_next -= len(vals)
            for j, v in enumerate(vals):
                if (k_next + j) in r:
                    r.discard(k_next + j)
                    if v:
                        o = -o
            continue
        if name in _SINGLE_MEAS or name in _MEAS_RESET:
            b = _SINGLE_MEAS.get(name) or _MEAS_RESET[name]
            k_next -= len(tg)
            for j in reversed(range(len(tg))):
                t = tg[j]
                q = t.value
                k = k_next + j
                if name in _MEAS_RESET:
                    o = _reset(o, q, b)
                    if o is None:
                        return {'start': None, 'reason': f'{name} reset on {q} anticommutes'}
                o = _measure(o, r, _single(n, q, b, -1 if t.is_inverted_result_target else 1), k)
                if o is None:
                    return {'start': None, 'reason': f'{name} on {q} anticommutes'}
            continue
        if name in _PAIR_MEAS:
            b = _PAIR_MEAS[name]
            pairs = [tg[i:i + 2] for i in range(0, len(tg), 2)]
            k_next -= len(pairs)
            for j in reversed(range(len(pairs))):
                a, c = pairs[j]
                m = _single(n, a.value, b) * _single(n, c.value, b)
                if a.is_inverted_result_target ^ c.is_inverted_result_target:
                    m = -m
                o = _measure(o, r, m, k_next + j)
                if o is None:
                    return {'start': None, 'reason': f'{name} anticommutes'}
            continue
        if name == 'MPP':
            groups = _groups(tg)
            k_next -= len(groups)
            for j in reversed(range(len(groups))):
                o = _measure(o, r, _product(n, groups[j]), k_next + j)
                if o is None:
                    return {'start': None, 'reason': 'MPP anticommutes'}
            continue
        if name in _RESETS:
            for t in reversed(tg):
                o = _reset(o, t.value, _RESETS[name])
                if o is None:
                    return {'start': None, 'reason': f'{name} on {t.value} anticommutes'}
            continue
        if gd.is_unitary:
            one = stim.Circuit()
            one.append(inst)
            o = o.before(one)
            continue
        raise ci.ToolError(f'instruction {name} is not handled by the exact flow check')
    if k_next != 0:
        raise ci.ToolError('record bookkeeping mismatch in the exact flow check')
    if r:
        return {'start': None, 'reason': f'records {sorted(r)[:5]} not produced by a measurement'}
    return {'start': o, 'reason': None}


def _pad(p: stim.PauliString, n: int) -> stim.PauliString:
    out = stim.PauliString(n)
    for i in range(len(p)):
        if p[i]:
            out[i] = 'IXYZ'[p[i]]
    return out if p.sign == 1 else -out


def exact_flow(circ: stim.Circuit, inp: stim.PauliString, out: stim.PauliString, records: Iterable[int]) -> dict[str, Any]:
    """Exact signed decision of the flow ``inp -> out xor rec[records]``.

    status: 'holds' (signed flow holds), 'opposite_sign' (holds with ``-out``), 'no_flow'."""
    res = backward(circ, out, records)
    if res['start'] is None:
        return {'status': 'no_flow', 'holds': False, 'opposite_holds': False, 'reason': res['reason'], 'method': 'exact_backward',
                'ignored': IGNORED_LABEL}
    s = res['start']
    n = len(s)
    want = _pad(inp, n) if len(inp) != n else inp
    same_paulis = all(s[i] == want[i] for i in range(n))
    if not same_paulis:
        return {'status': 'no_flow', 'holds': False, 'opposite_holds': False, 'reason': 'start Pauli differs', 'method': 'exact_backward',
                'ignored': IGNORED_LABEL}
    holds = s.sign == want.sign
    return {'status': 'holds' if holds else 'opposite_sign', 'holds': holds, 'opposite_holds': not holds, 'reason': None,
            'method': 'exact_backward', 'ignored': IGNORED_LABEL}


def exact_sign_bit(circ: stim.Circuit, g: stim.PauliString, records: Iterable[int]) -> int | None:
    """b of ``1 -> (-1)^b g xor rec[records]`` (None when neither sign is a flow)."""
    n = max(circ.num_qubits, len(g))
    res = exact_flow(circ, stim.PauliString(n), g, records)
    if res['status'] == 'holds':
        return 0
    if res['status'] == 'opposite_sign':
        return 1
    return None


def cross_check(circ: stim.Circuit, inp: stim.PauliString, out: stim.PauliString, records: Iterable[int]) -> dict[str, Any]:
    """Exact decision plus the probabilistic stim ``has_flow`` of both signs (cross-check only)."""
    recs = sorted(records)
    ex = exact_flow(circ, inp, out, recs)
    hf = bool(circ.has_flow(stim.Flow(input=inp, output=out, measurements=recs), unsigned=False))
    hf_neg = bool(circ.has_flow(stim.Flow(input=inp, output=-out, measurements=recs), unsigned=False))
    agree = (ex['holds'] == hf) and (ex['opposite_holds'] == hf_neg)
    return {'exact': ex, 'has_flow_cross_check': {'signed': hf, 'opposite': hf_neg, 'label': 'probabilistic (256 trials); cross-check only'},
            'agree': agree}


def fixtures() -> dict[str, Any]:
    """Independent toy cases with hand-derived signs."""
    rows: dict[str, Any] = {}

    def case(name: str, text: str, inp: str, outp: str, recs: list[int], expect: str) -> None:
        c = stim.Circuit(text)
        n = max(c.num_qubits, len(stim.PauliString(outp)), len(stim.PauliString(inp)))
        i = _pad(stim.PauliString(inp), n)
        o = _pad(stim.PauliString(outp), n)
        cc = cross_check(c, i, o, recs)
        rows[name] = {'expect': expect, 'got': cc['exact']['status'], 'cross_agree': cc['agree'],
                      'ok': cc['exact']['status'] == expect and cc['agree']}

    # measurement fixes Z with its record; physical X flips the sign, X_ERROR(1) does not
    case('M_prepares_Z', 'R 0\nM 0', '_', 'Z', [0], 'holds')
    case('M_then_X_gate', 'M 0\nX 0', '_', 'Z', [0], 'opposite_sign')
    case('M_then_X_error_ignored', 'M 0\nX_ERROR(1) 0', '_', 'Z', [0], 'holds')
    case('X_gate_flips_prepared_Z', 'R 0\nX 0', '_', 'Z', [], 'opposite_sign')
    case('inverted_measurement', 'M !0', '_', 'Z', [0], 'opposite_sign')
    case('H_maps_X_to_Z', 'H 0', 'X', 'Z', [], 'holds')
    case('H_maps_Y_to_minus_Y', 'H 0', 'Y', 'Y', [], 'opposite_sign')
    case('S_maps_X_to_Y', 'S 0', 'X', 'Y', [], 'holds')
    case('MPP_ZZ_parity', 'MPP Z0*Z1\nX 1', '__', 'ZZ', [0], 'opposite_sign')
    case('reset_kills_X', 'RX 0\nM 0', '_', 'X', [], 'no_flow')
    case('R_prepares_Z', 'R 0', '_', 'Z', [], 'holds')
    case('CX_flow', 'CX 0 1', 'X_', 'XX', [], 'holds')
    case('MX_then_Z_gate', 'MX 0\nZ 0', '_', 'X', [0], 'opposite_sign')
    case('MR_record_and_reset', 'MR 0', 'Z', 'Z', [0], 'holds')
    # a record that is not in the flow but anticommutes: X measured between Z prep and Z read
    case('anticommuting_measurement', 'R 0\nMX 0', '_', 'Z', [], 'no_flow')
    out = {'rows': rows, 'ok': all(v['ok'] for v in rows.values()), 'ignored': IGNORED_LABEL}
    return out
