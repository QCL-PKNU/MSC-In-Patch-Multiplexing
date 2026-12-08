"""plan-16/20 R3 basis adaptation (BA) frame tool.

When the facing boundary bases differ (beta_s^P != beta_s^N) the side s is joined by
B_H1 (H on every data qubit of P) -> P^H rounds -> native seam merge / split -> P^H rounds -> B_H2 (H on P).

Frame.  Inside [B_H1, B_H2) the state is described in the FRAME: the physical state with H also applied to the
reference qubit(s) R_P of P (R_P is never touched by a physical operation, so the frame evolves exactly like the
physical state).  At B_H1 the frame is (H on P u R_P) of the original-frame state: the Bell-type reference group
<X_RP X_P, Z_RP Z_P> is mapped to itself, so every group inside the frame is CSS and the CSS tools may be used
there (and only there).  At B_H2 the physical H on P plus the bookkeeping H on R_P map the frame back:
``unframe`` conjugates every signed generator by H on P u R_P (X <-> Z, Y -> -Y; record sets unchanged).  The
result is a general (mixed) Pauli group, e.g. (-1)^m X_RP Z_RN, never relabelled XX / ZZ.

Independent check (``verify_group``): every unframed signed generator 1 -> (-1)^s G xor rec R is decided EXACTLY
(``_exact_flow``) on the noiseless physical circuit with R_P / R_N / spectator references as real qubits, with
stim has_flow (both signs) and a two-seed TableauSimulator as cross-checks; the opposite sign must fail; the group
rank (GF(2) symplectic) and the number of stabilisers (entropy of the reference system) are compared.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import stim

from cultiv._outer import _noisy_projection as npj


def h_layer(qubits: Iterable[int]) -> stim.Circuit:
    c = stim.Circuit()
    qs = sorted(set(qubits))
    if qs:
        c.append('H', qs)
    return c


def frame_conjugate(p: stim.PauliString, qubits: Iterable[int]) -> stim.PauliString:
    """H p H on ``qubits`` (self-inverse), signs exact (H Y H = -Y)."""
    n = max(len(p), max(qubits, default=-1) + 1)
    q = npj._pad_to(p, n)
    return q.after(h_layer([x for x in qubits if x < n]))


def unframe(gens: Sequence[dict[str, Any]], frame_qubits: Iterable[int]) -> list[dict[str, Any]]:
    """Frame -> original frame: every generator {'pauli', 'records', 'sign'} conjugated by H on P u R_P; the sign of
    the conjugated Pauli is folded into 'sign'; records unchanged."""
    fq = list(frame_qubits)
    out = []
    for g in gens:
        c = frame_conjugate(g['pauli'], fq)
        neg = c.sign == -1
        out.append({'pauli': c if not neg else -c, 'records': list(g['records']), 'sign': g['sign'] ^ int(neg)})
    return out


def is_css(p: stim.PauliString) -> bool:
    letters = {'IXYZ'[p[q]] for q in range(len(p)) if p[q]}
    return 'Y' not in letters and len(letters) <= 1


def rank(gens: Sequence[dict[str, Any]], n: int) -> int:
    from cultiv._construction import _surface_finish_circuit as sfc
    rows: list[int] = []
    r = 0
    for g in gens:
        v = npj._symp(npj._pad_to(g['pauli'], n))
        if sfc._gf2_solve(rows, v) is None and v:
            rows.append(v)
            r += 1
    return r


def verify_group(circ: stim.Circuit, gens: Sequence[dict[str, Any]], *, expected_rank: int | None = None) -> dict[str, Any]:
    n = max(circ.num_qubits, max((len(g['pauli']) for g in gens), default=0))
    rows, probs = [], []
    for i, g in enumerate(gens):
        r = npj.flow_check(circ, stim.PauliString(n), g['pauli'], g['records'], g['sign'], tableau=True)
        opp = npj.flow_check(circ, stim.PauliString(n), g['pauli'], g['records'], g['sign'] ^ 1)
        rows.append({'pauli': str(g['pauli']), 'records': list(g['records']), 'sign': g['sign'], 'status': r['status'],
                     'ok': r['ok'], 'opposite_fails': opp['status'] != 'holds'})
        if not (r['ok'] and rows[-1]['opposite_fails']):
            probs.append(f'generator {i} {g["pauli"]} rec{list(g["records"])} sign {g["sign"]}: {r["status"]}')
    rk = rank(gens, n)
    if expected_rank is not None and rk != expected_rank:
        probs.append(f'group rank {rk} != expected {expected_rank}')
    return {'ok': not probs, 'problems': probs, 'rows': rows, 'rank': rk}


# ── actual windows: the original-frame circuit and its group ──────────────

_SWAP_GATE = {'R': 'RX', 'RX': 'R', 'RZ': 'RX', 'M': 'MX', 'MX': 'M', 'MZ': 'MX', 'MR': 'MRX', 'MRX': 'MR', 'MRZ': 'MRX'}


def _swap_inst(inst: stim.CircuitInstruction, qs: set[int]) -> list[stim.CircuitInstruction]:
    """H-conjugate one instruction on the qubits ``qs`` (MPP letters X <-> Z, R <-> RX, M <-> MX); other qubits and
    annotations unchanged."""
    name, tg, args = inst.name, inst.targets_copy(), inst.gate_args_copy()
    if name == 'MPP':
        out = []
        for t in tg:
            if t.is_combiner:
                out.append(t)
            elif t.value in qs and (t.is_x_target or t.is_z_target):
                f = stim.target_z if t.is_x_target else stim.target_x
                out.append(f(t.value, t.is_inverted_result_target))
            else:
                out.append(t)
        return [stim.CircuitInstruction('MPP', out, args)]
    if name in _SWAP_GATE:
        a = [t for t in tg if t.value in qs]
        b = [t for t in tg if t.value not in qs]
        res = []
        # keep the record order: split only when the instruction mixes swapped and unswapped qubits
        if a and not b:
            return [stim.CircuitInstruction(_SWAP_GATE[name], tg, args)]
        if a and b:
            for t in tg:
                res.append(stim.CircuitInstruction(_SWAP_GATE[name] if t.value in qs else name, [t], args))
            return res
    return [inst]


def original_frame_circuit(built: dict[str, Any], *, p_qubits: Iterable[int], ref_p: int, p_prep_records: tuple[int, int],
                           ba: bool, relabel: bool, variant: str | None = None) -> stim.Circuit:
    """The physical (original-frame) noiseless circuit of a work-frame window ``built`` up to tau (before its terminal
    harness): the P preparation is measured in the original frame (H-image on P u R_P of the work MPPs, same order,
    so the records keep their indices), B_H1 = H on the P data right after it, the work body unchanged, B_H2 = H on
    the P data at the end; with ``relabel`` (facing type Z) every instruction is H-conjugated on every qubit (the
    work frame relabels X <-> Z globally).  ``variant`` (negatives): 'h1_missing', 'h2_missing'."""
    circ = built['tau_circuit'].without_noise()
    pq = set(p_qubits)
    frame_q = pq | {ref_p}
    n_all = set(range(circ.num_qubits))
    out = stim.Circuit()
    rec = 0
    lo, hi = p_prep_records
    h1_done = not ba
    for inst in circ.flattened():
        nm = inst.num_measurements
        in_prep = nm and lo <= rec < hi
        if not h1_done and rec >= hi:
            if variant != 'h1_missing':
                out.append('H', sorted(pq))
            h1_done = True
        parts = _swap_inst(inst, frame_q) if (ba and in_prep) else [inst]
        for x in parts:
            for y in (_swap_inst(x, n_all) if relabel else [x]):
                out.append(y)
        rec += nm
    if not h1_done and variant != 'h1_missing':
        out.append('H', sorted(pq))
    if ba and variant != 'h2_missing':
        out.append('H', sorted(pq))
    return out


def stim_pauli(p: tuple, idx: dict, n: int) -> stim.PauliString:
    ps = stim.PauliString(n)
    for q, b in p:
        ps[idx[q]] = b
    return ps


def independent_group(built: dict[str, Any], work_gens: Sequence[tuple[str, tuple]], *, p_data: Iterable[Any], ref_p: Any,
                      ba: bool, relabel: bool, variant: str | None = None) -> dict[str, Any]:
    """The work-frame tracker relations of ``work_gens`` (label, Pauli over keys) at tau, mapped to the original frame
    (``unframe`` on P u R_P for BA, then on every qubit for the relabel), each decided EXACTLY on the original-frame
    circuit (stim has_flow both signs and two Tableau seeds as cross-checks; the opposite sign must fail), plus the
    group rank.  Variants (negatives): 'h1_missing', 'h2_missing', 'r_p_frame_missing', 'unframe_sign_error'."""
    from cultiv._construction import _pheno_window as pw
    sp = built['space']
    idx = sp.idx
    n = built['tau_circuit'].num_qubits
    pq = [idx[q] for q in p_data if q in idx]
    rp = idx[ref_p]
    prep = next(b for b in built['boundaries'] if b['kind'] == 'prep' and b['label'].startswith('block'))
    circ = original_frame_circuit(built, p_qubits=pq, ref_p=rp, p_prep_records=tuple(prep['records']), ba=ba, relabel=relabel,
                                  variant=variant if variant in ('h1_missing', 'h2_missing') else None)
    gens, labels, missing = [], [], []
    for label, p in work_gens:
        rel = pw.relation(built, p)
        if not rel['in_group']:
            missing.append(label)
            continue
        gens.append({'pauli': stim_pauli(p, idx, n), 'records': rel['records'], 'sign': 0})
        labels.append(label)
    fq = pq if variant == 'r_p_frame_missing' else pq + [rp]
    og = unframe(gens, fq) if ba else gens
    if relabel:
        og = unframe(og, range(n))
    if variant == 'unframe_sign_error' and og:
        og = [dict(og[0], sign=og[0]['sign'] ^ 1)] + og[1:]
    res = verify_group(circ, og)
    rows = [dict(r, label=lb, css=is_css(g['pauli'])) for r, lb, g in zip(res['rows'], labels, og)]
    return {'ok': res['ok'] and not missing, 'problems': res['problems'] + [f'{x} not in the work-frame group' for x in missing],
            'rows': rows, 'rank': res['rank'], 'mixed': [r['label'] for r in rows if not r['css']]}


# ── toy: one side with beta^P != beta^N ───────────────────────────────────
# qubits: R_P = 0, P = 1 (one-qubit 'patch'), R_N = 2, N = 3.  P's facing boundary is X-type, N's is Z-type: BA.
# Frame merge = Z_P Z_N (record 0, m).  Hand derivation in the frame (H on P and R_P):
#   start (Bell pairs, invariant under H x H): <X_RP X_P, Z_RP Z_P, X_RN X_N, Z_RN Z_N>
#   after measuring Z_P Z_N: <(-1)^m Z_P Z_N, Z_RP Z_P, Z_RN Z_N, X_RP X_P X_RN X_N>   (CSS)
# reference-only content inside: (-1)^m Z_RP Z_RN (= Z_RP Z_P . (-1)^m Z_P Z_N . Z_RN Z_N), X_RP X_P X_RN X_N.


def toy_circuit(*, h1: bool = True, h2: bool = True, logical_insert: bool = False, reset_neighbour: bool = False) -> stim.Circuit:
    c = stim.Circuit('R 0 1 2 3\nH 0 2\nCX 0 1 2 3\nTICK')
    if h1:
        c += h_layer([1])
    c.append('TICK')
    c += stim.Circuit('MPP Z1*Z3')
    if logical_insert:
        c.append('X', [1])
    if reset_neighbour:
        c.append('R', [3])
    c.append('TICK')
    if h2:
        c += h_layer([1])
    return c


def toy_frame_group() -> list[dict[str, Any]]:
    P = lambda s: stim.PauliString(s)
    return [{'pauli': P('_Z_Z'), 'records': [0], 'sign': 0},          # (-1)^m Z_P Z_N  (m = rec 0)
            {'pauli': P('ZZ__'), 'records': [], 'sign': 0},           # Z_RP Z_P
            {'pauli': P('__ZZ'), 'records': [], 'sign': 0},           # Z_RN Z_N
            {'pauli': P('XXXX'), 'records': [], 'sign': 0}]           # X_RP X_P X_RN X_N


FRAME_QUBITS = (0, 1)        # P u R_P


def toy_fixtures() -> dict[str, Any]:
    frame = toy_frame_group()
    pos: dict[str, Any] = {}
    neg: dict[str, Any] = {}
    pos['frame_group_is_css'] = all(is_css(g['pauli']) for g in frame)
    un = unframe(frame, FRAME_QUBITS)
    ref_only = unframe([{'pauli': stim.PauliString('Z_Z_'), 'records': [0], 'sign': 0}], FRAME_QUBITS)[0]
    pos['reference_relation_is_mixed'] = str(ref_only['pauli']) == '+X_Z_' and not is_css(ref_only['pauli'])
    good = verify_group(toy_circuit(), un + [ref_only], expected_rank=4)
    pos['unframed_group_matches_stim'] = good['ok']
    # B_H1 boundary (original frame): Bell reference pairs of P and N hold before H1
    pre = stim.Circuit('R 0 1 2 3\nH 0 2\nCX 0 1 2 3')
    pos['b_h1_reference_group'] = verify_group(pre, [{'pauli': stim.PauliString(s), 'records': [], 'sign': 0}
                                                    for s in ('XX__', 'ZZ__', '__XX', '__ZZ')], expected_rank=4)['ok']
    neg['h1_missing'] = not verify_group(toy_circuit(h1=False), un)['ok']
    neg['h2_missing'] = not verify_group(toy_circuit(h2=False), un)['ok']
    neg['r_p_frame_missing'] = not verify_group(toy_circuit(), unframe(frame, (1,)))['ok']
    neg['unframe_sign_error'] = not verify_group(toy_circuit(), [dict(un[0], sign=un[0]['sign'] ^ 1)] + un[1:])['ok']
    neg['pi_forged_as_xx'] = not verify_group(toy_circuit(), [{'pauli': stim.PauliString('X_X_'), 'records': [0], 'sign': 0}])['ok']
    neg['pi_forged_as_zz'] = not verify_group(toy_circuit(), [{'pauli': stim.PauliString('Z_Z_'), 'records': [0], 'sign': 0}])['ok']
    neg['m_flipped'] = not verify_group(toy_circuit(), [dict(ref_only, sign=ref_only['sign'] ^ 1)])['ok']
    neg['logical_inserted'] = not verify_group(toy_circuit(logical_insert=True), un + [ref_only])['ok']
    neg['neighbour_reset'] = not verify_group(toy_circuit(reset_neighbour=True), un + [ref_only])['ok']
    neg['css_tool_outside_frame'] = not all(is_css(g['pauli']) for g in un)     # the unframed group is not CSS
    return {'positives': pos, 'negatives': neg, 'misses': [k for k, v in {**pos, **neg}.items() if not v],
            'unframed': [{'pauli': str(g['pauli']), 'records': g['records'], 'sign': g['sign']} for g in un],
            'reference_relation': {'pauli': str(ref_only['pauli']), 'records': ref_only['records'], 'sign': ref_only['sign']},
            'stim_rows': good['rows']}
