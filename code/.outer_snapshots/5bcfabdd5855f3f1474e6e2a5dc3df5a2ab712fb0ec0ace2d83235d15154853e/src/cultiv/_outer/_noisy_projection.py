"""R1 (plan-16): producer-based canonical form of a NOISY circuit prefix, for the lossless noisy projection.

The reviewed internal tools (``_ic_internal_packing.atomize`` / ``restrict``) give, per TICK block, the atoms of
one IC (gates, noise channels, measurements, detectors, observables; records renumbered locally in order of
appearance, detector coordinates absolute after SHIFT_COORDS).  Their comparison is order-sensitive inside a
block, so two serialisations of the same circuit can differ.  This module removes exactly that freedom:

* every measurement result gets a producer id (gate name, arguments, measured positions with basis / inversion,
  ordinal of measurements on that position set) and every record reference (DETECTOR, OBSERVABLE_INCLUDE,
  classically controlled gates) is replaced by the producer id;
* a correlated chain (E followed by ELSE_CORRELATED_ERROR) is one unit;
* inside a block, atoms form a dependency DAG: two atoms are ordered if they act on a common position, or if one
  references a producer created by the other (an annotation / feedforward after its producer), or if both are
  elements of one correlated chain;
* the canonical form of a block is the lexicographically smallest topological order of that DAG.

Equal canonical blocks therefore mean: the same operations with the same arguments on the same positions, the
same relative order wherever order is observable (shared positions, record references, chains), the same
detectors / observables (identity by producers, absolute coordinates, multiplicity).  Swapping disjoint
operations or remapping records of disjoint measurements does not change it; any change of a noise argument, a
deleted channel, a detector moved past a measurement, a gate / noise swap on one qubit, a chain reordering, a
missing SHIFT_COORDS or a changed feedforward does.  The DEM of the two prefixes is an auxiliary comparison only.
"""

from __future__ import annotations

import functools
import heapq
import json
from typing import Any, Iterable, Sequence

import stim

CHAIN_HEAD = ('E', 'CORRELATED_ERROR')
CHAIN_TAIL = 'ELSE_CORRELATED_ERROR'


def _key(x: Any) -> str:
    return json.dumps(x, separators=(',', ':'), default=str)


def _positions(atom: list) -> list[tuple]:
    """Positions an atom acts on (targets ['q'|'X'|'Y'|'Z', x, y, inv])."""
    if atom[0] in ('DETECTOR', 'OBSERVABLE_INCLUDE'):
        return []
    return [(t[1], t[2]) for t in atom[2] if t and t[0] in ('q', 'X', 'Y', 'Z')]


def _measures(name: str) -> bool:
    if name in ('DETECTOR', 'OBSERVABLE_INCLUDE'):
        return False
    try:
        return stim.gate_data(name).produces_measurements
    except (IndexError, ValueError):
        return False


def canonical(canon_blocks: Sequence[Sequence[list]]) -> dict[str, Any]:
    """Canonical form of restricted blocks (``restrict(...)['canon']``: local record numbers in order of
    appearance).  Returns the canonical blocks, the local-record -> producer map and the producer list."""
    producers: list[list] = []                    # local record index -> producer id
    ordinal: dict[str, int] = {}
    out_blocks: list[list] = []
    for block in canon_blocks:
        units: list[dict[str, Any]] = []
        for atom in block:
            name, args, t = atom[0], atom[1], atom[2]
            if name in ('DETECTOR', 'OBSERVABLE_INCLUDE'):
                refs = [producers[r] for r in t]
                units.append({'atom': [name, args, sorted(refs, key=_key)], 'pos': set(), 'uses': {_key(r) for r in refs},
                              'makes': set(), 'chain': None})
                continue
            tt, uses = [], set()
            for x in t:
                if x and x[0] == 'rec':
                    tt.append(['rec', producers[x[1]]])
                    uses.add(_key(producers[x[1]]))
                else:
                    tt.append(list(x))
            makes = set()
            if _measures(name):
                where = [list(x) for x in t if x and x[0] in ('q', 'X', 'Y', 'Z')]
                okey = _key([name, [[w[0], w[1], w[2]] for w in where]])
                n = ordinal.get(okey, 0)
                ordinal[okey] = n + 1
                pid = [name, list(args), [[w[0], w[1], w[2]] for w in where], n]
                producers.append(pid)
                makes.add(_key(pid))
            u = {'atom': [name, list(args), tt], 'pos': set(_positions(atom)), 'uses': uses, 'makes': makes, 'chain': None}
            if name == CHAIN_TAIL and units and units[-1]['chain'] is not None:
                head = units[-1]                       # one unit: E followed by its ELSE_CORRELATED_ERROR elements
                head['atom'] = ['CHAIN', [], head['atom'][2] if head['atom'][0] == 'CHAIN' else [head['atom']]]
                head['atom'][2] = head['atom'][2] + [u['atom']]
                head['pos'] |= u['pos']
                continue
            if name in CHAIN_HEAD:
                u['chain'] = True
            units.append(u)
        out_blocks.append(_lex_topo(units))
    return {'blocks': out_blocks, 'producers': producers}


def _lex_topo(units: list[dict[str, Any]]) -> list:
    n = len(units)
    keys = [_key(u['atom']) for u in units]
    succ: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    for j in range(n):
        for i in range(j):
            a, b = units[i], units[j]
            if (a['pos'] & b['pos']) or (a['makes'] & b['uses']) or (b['makes'] & a['uses']):
                succ[i].append(j)
                indeg[j] += 1
    heap = [(keys[i], i) for i in range(n) if indeg[i] == 0]
    heapq.heapify(heap)
    out = []
    while heap:
        _, i = heapq.heappop(heap)
        out.append(units[i]['atom'])
        for j in succ[i]:
            indeg[j] -= 1
            if indeg[j] == 0:
                heapq.heappush(heap, (keys[j], j))
    return out


def first_difference(a: Sequence[list], b: Sequence[list]) -> str | None:
    if len(a) != len(b):
        return f'TICK blocks {len(a)} != {len(b)}'
    for k, (x, y) in enumerate(zip(a, b)):
        if x != y:
            for j in range(max(len(x), len(y))):
                ax = x[j] if j < len(x) else None
                by = y[j] if j < len(y) else None
                if ax != by:
                    return f'block {k} atom {j}: {str(ax)[:160]} != {str(by)[:160]}'
    return None


def compare_restricted(r_new: dict[str, Any], r_ref: dict[str, Any]) -> dict[str, Any]:
    """Two ``restrict`` results (same IC): canonical blocks equal, plus the serialised (order-sensitive)
    comparison kept for the record (diagnosis of a serialisation-only difference)."""
    ca, cb = canonical(r_new['canon']), canonical(r_ref['canon'])
    diff = first_difference(ca['blocks'], cb['blocks'])
    serial = first_difference(r_new['canon'], r_ref['canon'])
    return {'equal': diff is None and not r_new['fails'], 'canonical_difference': diff, 'serial_difference': serial,
            'serialisation_only': serial is not None and diff is None, 'n_producers': len(ca['producers']),
            'fails': r_new['fails'][:3]}


def compare_circuits(new: Iterable[stim.CircuitInstruction], ref: Iterable[stim.CircuitInstruction],
                     pos_new: dict[int, complex], pos_ref: dict[int, complex]) -> dict[str, Any]:
    """Whole-circuit comparison (fixtures): every position belongs to one support."""
    from cultiv import _ic_internal_packing as ip
    an, ar = ip.atomize(list(new), pos_new), ip.atomize(list(ref), pos_ref)
    sup = frozenset(pos_new.values()) | frozenset(pos_ref.values())
    rn = ip.restrict(an, sup, 0, {0: sup})
    rr = ip.restrict(ar, sup, 0, {0: sup})
    return compare_restricted(rn, rr)


# ── fixtures (positive and negative controls) ─────────────────────────────

BASE = '''QUBIT_COORDS(0, 0) 0
QUBIT_COORDS(1, 0) 1
QUBIT_COORDS(2, 0) 2
R 0 1 2
DEPOLARIZE1(0.001) 0 1 2
TICK
H 0
CX 0 1
X_ERROR(0.002) 2
E(0.003) X0 X2
ELSE_CORRELATED_ERROR(0.004) Z1
TICK
M(0.005) 0
M(0.006) 2
CX rec[-2] 1
DETECTOR(0, 0, 0) rec[-2]
SHIFT_COORDS(0, 0, 1)
DETECTOR(2, 0, 0) rec[-1]
TICK
M 1
OBSERVABLE_INCLUDE(0) rec[-1]
'''


def _variant(text: str, old: str, new: str) -> str:
    assert old in text, old
    return text.replace(old, new, 1)


def fixtures() -> dict[str, Any]:
    pos = {0: 0j, 1: 1 + 0j, 2: 2 + 0j}
    ref = _insts(BASE)
    # reference with one more channel on qubit 1 in the measurement block (used by the annotation / noise pair)
    ref_noise = _insts(_variant(BASE, 'CX rec[-2] 1\n', 'CX rec[-2] 1\nX_ERROR(0.01) 1\n'))
    positives = {
        'identical': (BASE, ref),
        # disjoint measurements swapped AND their record references remapped
        'disjoint_measurement_swap_with_rec_remap': (_variant(
            BASE, 'M(0.005) 0\nM(0.006) 2\nCX rec[-2] 1\nDETECTOR(0, 0, 0) rec[-2]\nSHIFT_COORDS(0, 0, 1)\nDETECTOR(2, 0, 0) rec[-1]',
            'M(0.006) 2\nM(0.005) 0\nCX rec[-1] 1\nDETECTOR(0, 0, 0) rec[-1]\nSHIFT_COORDS(0, 0, 1)\nDETECTOR(2, 0, 0) rec[-2]'), ref),
        # disjoint gate / noise swapped
        'disjoint_gate_noise_swap': (_variant(BASE, 'H 0\nCX 0 1\nX_ERROR(0.002) 2', 'X_ERROR(0.002) 2\nH 0\nCX 0 1'), ref),
        # a detector and a noise channel of one block in the other order (the block26 atom7 pattern)
        'annotation_noise_order': (_variant(BASE, 'DETECTOR(2, 0, 0) rec[-1]\n', 'DETECTOR(2, 0, 0) rec[-1]\nX_ERROR(0.01) 1\n'), ref_noise),
    }
    negatives = {
        'measurement_swap_without_rec_remap': _variant(BASE, 'M(0.005) 0\nM(0.006) 2', 'M(0.006) 2\nM(0.005) 0'),
        'noise_probability_changed': _variant(BASE, 'X_ERROR(0.002) 2', 'X_ERROR(0.003) 2'),
        'depolarize1_deleted': _variant(BASE, 'DEPOLARIZE1(0.001) 0 1 2', 'DEPOLARIZE1(0.001) 0 1'),
        'measurement_noise_changed': _variant(BASE, 'M(0.005) 0', 'M(0.007) 0'),
        'detector_deleted': _variant(BASE, 'DETECTOR(0, 0, 0) rec[-2]\n', ''),
        'detector_duplicated': _variant(BASE, 'DETECTOR(0, 0, 0) rec[-2]\n', 'DETECTOR(0, 0, 0) rec[-2]\nDETECTOR(0, 0, 0) rec[-2]\n'),
        'detector_moved_past_measurement': _variant(BASE, 'DETECTOR(2, 0, 0) rec[-1]\nTICK\nM 1\n', 'TICK\nM 1\nDETECTOR(2, 0, 0) rec[-1]\n'),
        'noise_gate_swap_same_qubit': _variant(BASE, 'R 0 1 2\nDEPOLARIZE1(0.001) 0 1 2', 'DEPOLARIZE1(0.001) 0 1 2\nR 0 1 2'),
        'gate_order_swap_same_qubit': _variant(BASE, 'H 0\nCX 0 1', 'CX 0 1\nH 0'),
        'correlated_chain_reordered': _variant(BASE, 'E(0.003) X0 X2\nELSE_CORRELATED_ERROR(0.004) Z1',
                                               'E(0.004) Z1\nELSE_CORRELATED_ERROR(0.003) X0 X2'),
        'shift_coords_missing': _variant(BASE, 'SHIFT_COORDS(0, 0, 1)\n', ''),
        'feedforward_changed': _variant(BASE, 'CX rec[-2] 1', 'CX rec[-1] 1'),
    }
    rows_pos = {k: compare_circuits(_insts(v), r, pos, pos) for k, (v, r) in positives.items()}
    rows_neg = {k: compare_circuits(_insts(v), ref, pos, pos) for k, v in negatives.items()}
    out_pos = {k: r['equal'] for k, r in rows_pos.items()}
    out_neg = {k: not r['equal'] for k, r in rows_neg.items()}
    # the reordering alone is not a difference, an added channel is
    out_neg['added_noise_channel'] = not compare_circuits(ref_noise, ref, pos, pos)['equal']
    out_pos['annotation_noise_order_is_serialisation_only'] = rows_pos['annotation_noise_order']['serialisation_only']
    return {'positives': out_pos, 'negatives': out_neg,
            'misses': [f'positive:{k}' for k, v in out_pos.items() if not v] + [f'negative:{k}' for k, v in out_neg.items() if not v],
            'details': {k: r['canonical_difference'] for k, r in rows_neg.items()}}


def _insts(text: str) -> list[stim.CircuitInstruction]:
    """Instructions in file order (stim may fuse adjacent identical instructions; it never reorders them)."""
    return list(stim.Circuit(text))


# ══ open-fragment record preservation (plan-19 R1; user answer 2026-11-10: compare by record preservation) ══
#
# The sampler prefix carries, per IC i, an open observable fragment (OBSERVABLE_INCLUDE(i), ``ip.OPEN_FRAGMENT``;
# not a logical certificate).  Its line is excluded from the literal comparison; instead the RECORDED LOGICAL
# RELATION it stands for must be preserved:
#
#   reference   (1 -> L_i xor rec F_i, b_ref) on the frozen sampler prefix (explicit start resets, cut at B_open);
#               F_i = XOR of the fragment lines, L_i = the IC's open output Pauli; b_ref derived EXACTLY
#               (``_exact_flow``), never assumed
#   (1) physical the same relation, records moved by mu_k (producer ids of the successful attempt), holds EXACTLY
#               with sign b_ref on the production prefix of stream k; stim has_flow (both signs) and a two-seed
#               TableauSimulator are cross-checks -- a disagreement is a failure
#   (2) contract the relation is carried into the outer logical contract (``contract_reflection``: B_open input
#               generators with verified signed prefix relations, interval relation on [test-only generator MPP +
#               body], substitution, end-to-end exact flow); on actual cells completed with the four production
#               tracker (S7): until then ``pending_contract`` (never a pass)
#   (3) mapping  every fragment record maps (injective) to a record of the successful attempt produced inside
#               IC i's support; no other IC, failed attempt or out-of-range record
#   (d)          a different fragment record set is accepted only if the difference lies in the GF(2) span of the
#               prefix DETECTOR record sets (no elimination by logical eigenvalues or measurement-only flows)
#
# Decisions are holds / opposite_sign / no_flow / unsupported; anything but 'holds' (with the claimed sign) fails.

PENDING_CONTRACT = 'pending_contract'
_REF_CACHE: dict[tuple, tuple] = {}     # reference relation per (reference list, IC, L); the list is kept alive


def _pauli(n: int, items: dict[int, str], sign: int = 0) -> stim.PauliString:
    p = stim.PauliString(n)
    for q, b in items.items():
        p[q] = b
    return -p if sign else p


def noiseless_circuit(insts: Iterable[stim.CircuitInstruction], *, start_reset: bool = True) -> stim.Circuit:
    """Noise and measurement flip arguments dropped, annotations dropped, explicit start resets on every qubit."""
    from cultiv import _ic_internal_packing as ip
    body = [i for i in ip.noiseless(list(insts)) if i.name not in ('DETECTOR', 'OBSERVABLE_INCLUDE', 'QUBIT_COORDS', 'SHIFT_COORDS')]
    c = stim.Circuit()
    qs = sorted({t.value for i in body for t in i.targets_copy() if t.is_qubit_target or t.is_x_target or t.is_y_target or t.is_z_target})
    if start_reset and qs:
        c.append('R', qs)
        c.append('TICK')
    for inst in body:
        c.append(inst)
    return c


def tableau_check(circ: stim.Circuit, out_signed: stim.PauliString, recs: Sequence[int], seeds: Sequence[int] = (0, 1)) -> dict[str, Any]:
    """State flow 1 -> out xor rec checked by simulation: for every seed the expectation of ``out`` times the record
    parity must be +1 (deterministic)."""
    rows = []
    for s in seeds:
        sim = stim.TableauSimulator(seed=s)
        sim.do_circuit(circ)
        m = sim.current_measurement_record()
        par = 0
        for r in recs:
            par ^= int(m[r])
        e = sim.peek_observable_expectation(_pad_to(out_signed, len(sim.current_inverse_tableau())))
        rows.append(e == (-1 if par else 1))
    return {'holds': all(rows), 'per_seed': rows}


def _pad_to(p: stim.PauliString, n: int) -> stim.PauliString:
    if len(p) >= n:
        return p
    q = stim.PauliString(n)
    for i in range(len(p)):
        if p[i]:
            q[i] = 'IXYZ'[p[i]]
    return q if p.sign == 1 else -q


def flow_check(circ: stim.Circuit, inp: stim.PauliString, out: stim.PauliString, recs: Sequence[int], sign: int, *,
               tableau: bool = False) -> dict[str, Any]:
    """Exact decision of ``inp -> (-1)^sign out xor rec[recs]``; has_flow (both signs) and, for state flows,
    TableauSimulator cross-checks.  ok only if the exact status is 'holds' and every cross-check agrees."""
    from cultiv._construction import _common_interface as ci
    from cultiv._construction import _exact_flow as ef
    n = max(circ.num_qubits, len(out), len(inp))
    o = -_pad_to(out, n) if sign else _pad_to(out, n)
    i_ = _pad_to(inp, n)
    try:
        cc = ef.cross_check(circ, i_, o, sorted(recs))
    except (ci.ToolError, ValueError, IndexError) as ex:
        return {'status': 'unsupported', 'ok': False, 'reason': f'{type(ex).__name__}: {str(ex)[:160]}'}
    st = cc['exact']['status']
    out_ = {'status': st, 'has_flow_agrees': bool(cc['agree']), 'reason': cc['exact'].get('reason')}
    if tableau and not any(i_[q] for q in range(len(i_))):
        tb = tableau_check(circ, o, recs)
        out_['tableau'] = tb['per_seed']
        out_['tableau_agrees'] = tb['holds'] == (st == 'holds')
    out_['ok'] = st == 'holds' and out_['has_flow_agrees'] and out_.get('tableau_agrees', True)
    return out_


def derive_sign(circ: stim.Circuit, inp: stim.PauliString, out: stim.PauliString, recs: Sequence[int], *, tableau: bool = False) -> dict[str, Any]:
    """The sign b with ``inp -> (-1)^b out xor rec`` holding exactly (None if neither holds), with its check."""
    for b in (0, 1):
        r = flow_check(circ, inp, out, recs, b, tableau=tableau)
        if r['status'] == 'unsupported':
            return {'b': None, 'check': r}
        if r['status'] == 'holds':
            return {'b': b, 'check': r}
    return {'b': None, 'check': r}


def fragment_records(insts: Iterable[stim.CircuitInstruction]) -> dict[int, list[int]]:
    """IC index -> XOR of the absolute records of its open-fragment lines OBSERVABLE_INCLUDE(i)."""
    out: dict[int, set[int]] = {}
    n = 0
    for inst in insts:
        if inst.name == 'OBSERVABLE_INCLUDE':
            i = int(inst.gate_args_copy()[0])
            for t in inst.targets_copy():
                if t.is_measurement_record_target:
                    out.setdefault(i, set()).symmetric_difference_update({n + t.value})
        elif inst.name not in ('DETECTOR', 'TICK', 'QUBIT_COORDS', 'SHIFT_COORDS'):
            n += inst.num_measurements
    return {i: sorted(v) for i, v in sorted(out.items())}


def detector_sets(insts: Iterable[stim.CircuitInstruction]) -> list[list[int]]:
    out, n = [], 0
    for inst in insts:
        if inst.name == 'DETECTOR':
            out.append(sorted({n + t.value for t in inst.targets_copy() if t.is_measurement_record_target}))
        elif inst.name not in ('OBSERVABLE_INCLUDE', 'TICK', 'QUBIT_COORDS', 'SHIFT_COORDS'):
            n += inst.num_measurements
    return out


def in_detector_span(diff: Iterable[int], dets: Sequence[Sequence[int]]) -> bool:
    """(d): a record difference is allowed only inside the GF(2) span of the detector record sets."""
    from cultiv._construction import _surface_finish_circuit as sfc
    mask = 0
    for r in diff:
        mask ^= 1 << r
    if not mask:
        return True
    return sfc._gf2_solve([sum(1 << r for r in d) for d in dets], mask) is not None


def producers(insts: Iterable[stim.CircuitInstruction], pos_of: dict[int, complex], offset: int = 0) -> dict[str, Any]:
    """Producer id -> absolute record (records numbered from ``offset``) and record -> measured positions."""
    from cultiv import _ic_internal_packing as ip
    at = ip.atomize(ip.noiseless(list(insts)), pos_of)
    by_id: dict[str, int] = {}
    where: dict[int, list] = {}
    seen: dict[str, int] = {}
    for a in at['meas_atoms']:
        desc = [[d[0], d[1], d[2]] for d in a['t'] if d[0] in ('q', 'X', 'Y', 'Z')]
        k = _key([a['name'], desc])
        n = seen.get(k, 0)
        seen[k] = n + 1
        by_id[_key([a['name'], desc, n])] = offset + a['meas']
        where[offset + a['meas']] = [complex(x[1], x[2]) for x in desc]
    return {'by_id': by_id, 'where': where, 'n': at['n_meas']}


def producer_map(ref: dict[str, Any], new: dict[str, Any], recs: Iterable[int]) -> tuple[dict[int, int], list[str]]:
    """mu: reference record -> production record through equal producer ids; problems for unmatched ids."""
    rev = {v: k for k, v in ref['by_id'].items()}
    mu, probs = {}, []
    for r in recs:
        pid = rev.get(r)
        if pid is None or pid not in new['by_id']:
            probs.append(f'record {r}: producer id not found in the production attempt')
            continue
        mu[r] = new['by_id'][pid]
    return mu, probs


def mapping_problems(mu: dict[int, int], frag: Sequence[int], new: dict[str, Any], support: frozenset, attempt: tuple[int, int]) -> list[str]:
    """(3): complete, injective, inside the successful attempt's record range, produced inside the IC support."""
    probs = []
    if set(mu) != set(frag):
        probs.append(f'fragment records {sorted(set(frag) - set(mu))[:4]} not mapped')
    if len(set(mu.values())) != len(mu):
        probs.append('mu is not injective')
    lo, hi = attempt
    for r, m in mu.items():
        if not lo <= m < hi:
            probs.append(f'record {r} -> {m}: outside the successful attempt [{lo}, {hi})')
        if not all(p in support for p in new['where'].get(m, [None])):
            probs.append(f'record {r} -> {m}: produced outside the IC support')
    return probs


# ── (2) contract reflection (gate_choi_certificate scheme at B_open) ──────

def _symp(p: stim.PauliString) -> int:
    x, z = p.to_numpy()
    v = 0
    for i, (a, b) in enumerate(zip(x, z)):
        v |= (int(a) << (2 * i)) | (int(b) << (2 * i + 1))
    return v


def contract_reflection(prefix: stim.Circuit, full: stim.Circuit, body: stim.Circuit, gens: Sequence[dict[str, Any]],
                        l_in: stim.PauliString, l_out: stim.PauliString, frag: Sequence[int], b_ref: int,
                        tracker_records: Sequence[int], *, harness: dict[str, Any] | None = None) -> dict[str, Any]:
    """(2) of plan-19 R1.  ``gens``: [{'g': PauliString, 'P': prefix records, 's': sign}] -- the B_open input
    generators with their claimed signed prefix relations; ``tracker_records``: the production tracker's relation
    of L_out in the input frame (absolute records of ``full``: generator prefix records + post-B_open records).
    ``prefix`` is ``full`` cut at B_open; ``body`` the post-B_open part.  Returns ok and every intermediate."""
    from cultiv._construction import _common_interface as ci
    from cultiv._construction import _surface_finish_circuit as sfc
    probs: list[str] = []
    rec_open = prefix.num_measurements
    n = max(full.num_qubits, len(l_in), len(l_out))
    # (a) generators: signed prefix relation exact; commute with L_in; L_in not in their span
    for j, g in enumerate(gens):
        r = flow_check(prefix, stim.PauliString(n), g['g'], g['P'], g['s'], tableau=True)
        if not r['ok']:
            probs.append(f'generator {j}: prefix relation does not hold with the claimed sign ({r["status"]})')
        if not _pad_to(g['g'], n).commutes(_pad_to(l_in, n)):
            probs.append(f'generator {j}: anticommutes with L_in')
        if any(rr >= rec_open for rr in g['P']):
            probs.append(f'generator {j}: record outside the prefix')
    if gens and sfc._gf2_solve([_symp(_pad_to(g['g'], n)) for g in gens], _symp(_pad_to(l_in, n))) is not None:
        probs.append('L_in lies in the span of the input generators (a logical disguised as a generator)')
    # (b) decomposition of the tracker relation and the interval flow
    pre_mask = (1 << rec_open) - 1
    r_all = 0
    for rr in tracker_records:
        r_all ^= 1 << rr
    gmasks = [sum(1 << rr for rr in g['P']) for g in gens]
    sol = sfc._gf2_solve(gmasks, r_all & pre_mask) if gens else ([] if not r_all & pre_mask else None)
    if sol is None:
        return {'ok': False, 'problems': probs + ['tracker prefix records are not a combination of the generator records']}
    r_post = r_all
    for i in sol:
        r_post ^= gmasks[i]
    if r_post & pre_mask:
        raise ci.ToolError('generator decomposition left prefix records')
    K = len(gens)
    interval = stim.Circuit()
    for g in gens:
        targets = []
        for q in range(len(g['g'])):
            if g['g'][q]:
                if targets:
                    targets.append(stim.target_combiner())
                targets.append({1: stim.target_x, 2: stim.target_y, 3: stim.target_z}[g['g'][q]](q))
        interval.append('MPP', targets)
    interval.append('TICK')
    interval += body
    post = [r for r in range(r_all.bit_length()) if (r_post >> r) & 1]
    seg_recs = sorted(set(sol) ^ {K + (r - rec_open) for r in post})
    lb = derive_sign(interval, l_in, l_out, seg_recs)
    if lb['b'] is None:
        probs.append(f'interval relation L_in -> L_out does not hold ({lb["check"].get("status")})')
        return {'ok': False, 'problems': probs, 'generators_used': sol}
    # (c) substitution and the end-to-end exact flow
    final = set(frag)
    sign = b_ref ^ lb['b']
    for j in sol:
        final ^= set(gens[j]['P'])
        sign ^= gens[j]['s']
    final ^= set(post)
    end = flow_check(full, stim.PauliString(n), l_out, sorted(final), sign)
    if not end['ok']:
        probs.append(f'end-to-end flow 1 -> L_out does not hold with b_ref + b_L + s ({end["status"]})')
    # (e) contrast with a harness-based contract (Pauli, records, sign)
    if harness is not None:
        if (harness.get('records') is None or sorted(harness['records']) != sorted(final) or harness.get('sign') != sign
                or str(harness.get('pauli')) != str(l_out)):
            probs.append('harness contract differs from the substituted relation')
    return {'ok': not probs, 'problems': probs, 'generators_used': sol, 'b_L': lb['b'], 'interval_records': seg_recs,
            'final_records': sorted(final), 'final_sign': sign, 'end_to_end': end}


# ── toy controls p1-p5 / n1-n17 ───────────────────────────────────────────

# IC0 on qubits 0, 1 (+ ancillas 2, 6), IC1 on qubits 3, 4 (+ ancilla 5): Bell-type code Z0 Z1 = +1, fragment
# = Z0 read through ancilla 2; detector = Z0 Z1 parity through ancilla 6 (deterministic).
TOY_ATTEMPT = '''R 0 1 2 3 4 5 6
H 0 3
CX 0 1 3 4
TICK
CX 0 2 3 5
CX 0 6 1 6
TICK
M {inv}2 5 6
DETECTOR rec[-1]
OBSERVABLE_INCLUDE(0) rec[-3]
OBSERVABLE_INCLUDE(1) rec[-2]
TICK
'''
TOY_SWAPPED = 'M 5\nM {inv}2\nM 6\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]\nOBSERVABLE_INCLUDE(1) rec[-3]'


def _toy(k: int = 1, inv: str = '', swap: bool = False) -> dict[str, Any]:
    """Reference = one attempt in the original order; production stream = k failed attempts + the successful one
    (``swap``: the two fragment measurements of the production in the other order, records remapped)."""
    att = TOY_ATTEMPT.format(inv=inv)
    patt = att.replace(f'M {inv}2 5 6\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-3]\nOBSERVABLE_INCLUDE(1) rec[-2]',
                       TOY_SWAPPED.format(inv=inv)) if swap else att
    pos = {q: complex(q, 0) for q in range(7)}
    return {'ref': _insts(att), 'stream': _insts(patt * (k + 1)), 'att_len': len(_insts(patt)), 'pos': pos, 'per_attempt': 3,
            'k': k, 'support': {0: frozenset({0j, 1 + 0j, 2 + 0j, 6 + 0j}), 1: frozenset({3 + 0j, 4 + 0j, 5 + 0j})}}


def reference_relation(rc: stim.Circuit, l_ref: stim.PauliString, frag: Sequence[int], dets: Sequence[Sequence[int]]) -> dict[str, Any]:
    """The reference relation (1 -> L xor rec F, b_ref) on the frozen sampler prefix, sign by ``exact_flow``.

    Without a flow there is no b_ref (failure, never assumed).  A completion inside the detector span cannot help:
    in the noiseless prefix every detector is deterministic, so adding detector records never turns a non-flow into
    a flow; ``dets`` is kept for the record (rule (d) applies to claimed production record sets)."""
    first = derive_sign(rc, stim.PauliString(len(l_ref)), l_ref, frag, tableau=True)
    if first['b'] is not None:
        return {'records': sorted(frag), 'b': first['b'], 'check': first['check'], 'basis': 'fragment records (identity input, exact)',
                'reason': None}
    return {'records': None, 'b': None, 'check': first['check'], 'basis': None,
            'reason': f'1 -> L xor rec F is not a state flow on the prefix ({first["check"].get("status")}); '
                      f'not repairable inside the detector span (detectors are deterministic)'}


def preservation_case(ref: Sequence[stim.CircuitInstruction], stream: Sequence[stim.CircuitInstruction], pos_ref: dict[int, complex],
                      pos_new: dict[int, complex], ic: int, l_items_ref: dict[int, str], support: frozenset,
                      attempt_insts: Sequence[stim.CircuitInstruction], attempt_offset: int, attempt_range: tuple[int, int],
                      *, claim: dict[str, Any] | None = None) -> dict[str, Any]:
    """b_ref, (1) and (3) for one IC.  ``claim`` (negative controls) overrides parts: 'mu' (record map), 'b_ref',
    'letter', 'records' (claimed production fragment records), 'unsupported'."""
    claim = claim or {}
    frag = fragment_records(ref).get(ic, [])
    rc = noiseless_circuit(ref)
    n_ref = rc.num_qubits
    l_ref = _pauli(max(n_ref, max(l_items_ref) + 1), {q: claim.get('letter', b) for q, b in l_items_ref.items()})
    ck = (id(ref), ic, _key(sorted((q, claim.get('letter', b)) for q, b in l_items_ref.items())))
    if ck not in _REF_CACHE:
        _REF_CACHE[ck] = (ref, reference_relation(rc, l_ref, frag, detector_sets(ref)))
    ref_rel = _REF_CACHE[ck][1]
    out: dict[str, Any] = {'ic': ic, 'fragment_records': frag, 'reference_records': ref_rel['records'], 'b_ref': ref_rel['b'],
                           'b_ref_check': ref_rel['check'], 'b_ref_basis': ref_rel['basis'],
                           'detector_completion': ref_rel.get('completion')}
    probs = [] if ref_rel['b'] is not None else [f'IC{ic}: reference relation 1 -> L xor rec F has no exact sign ({ref_rel["reason"]})']
    frag = ref_rel['records'] if ref_rel['b'] is not None else frag
    pr_ref = producers(ref, pos_ref)
    pr_new = producers(attempt_insts, pos_new, attempt_offset)
    mu, mp = producer_map(pr_ref, pr_new, frag)
    mu = claim.get('mu', mu)
    probs += [f'IC{ic}: {x}' for x in mp]
    probs += [f'IC{ic}: (3) {x}' for x in mapping_problems(mu, frag, pr_new, support, attempt_range)]
    inv_new = {v: q for q, v in pos_new.items()}
    l_new_items = {inv_new[pos_ref[q]]: claim.get('letter', b) for q, b in l_items_ref.items()}
    sc = noiseless_circuit(stream)
    l_new = _pauli(max(sc.num_qubits, max(l_new_items) + 1), l_new_items)
    recs = sorted(claim['records']) if 'records' in claim else sorted(mu.values())
    if 'records' in claim and sorted(claim['records']) != sorted(mu.values()):
        diff = set(claim['records']) ^ set(mu.values())
        if not in_detector_span(diff, detector_sets(stream)):
            probs.append(f'IC{ic}: (d) claimed fragment records differ from mu(F) outside the detector span')
    if claim.get('unsupported'):
        sc = sc.copy()
        sc.append('CX', [stim.target_rec(-1), 0])
    b = claim.get('b_ref', ref_rel['b'])
    phys = flow_check(sc, stim.PauliString(len(l_new)), l_new, recs, b if b is not None else 0, tableau=True)
    out.update(mu={str(k): v for k, v in mu.items()}, physical=phys)
    if not phys['ok']:
        probs.append(f'IC{ic}: (1) relation not preserved on the production prefix ({phys["status"]})')
    out['contract'] = PENDING_CONTRACT
    out['problems'] = probs
    return out


def reference_trace(d: int, ic: int) -> dict[str, Any]:
    """When the identity-input reference relation has no flow: the backward propagation of L_i xor rec F_i through
    the frozen sampler prefix -- where it stops (reason) or the start Pauli it reaches (support size, letters, the
    instruction layer of the first non-identity start), recorded instead of assuming b_ref."""
    from cultiv import _ic_internal_packing as ip
    from cultiv._construction import _common_interface as ci
    from cultiv._construction import _exact_flow as ef
    from cultiv._outer import _production as prd
    s = prd.sampler(d)
    ref = list(s.e2e_ic_instructions)
    frag = fragment_records(ref).get(ic, [])
    rc = noiseless_circuit(ref)
    items = ic_output_pauli(d, ic)
    n = max(rc.num_qubits, max(items) + 1)
    out: dict[str, Any] = {'d': d, 'ic': ic, 'n_fragment_records': len(frag), 'L_letters': sorted(set(items.values())),
                           'L_weight': len(items)}
    try:
        res = ef.backward(rc, _pauli(n, items), frag)
    except ci.ToolError as ex:
        return dict(out, status='unsupported', reason=str(ex)[:200])
    if res['start'] is None:
        out.update(status='stopped', reason=res['reason'])
    else:
        st = res['start']
        nz = [q for q in range(len(st)) if st[q]]
        out.update(status='start_pauli', start_weight=len(nz), start_letters=sorted({'IXYZ'[st[q]] for q in nz}),
                   start_qubits=nz[:12], start_sign=st.sign.real)
    # the same with the four ICs' fragments individually and the detector span, to localise the gap
    sup = ip.paper_layout(d, s.master_q2i.keys()).supports()
    ref_pos = {i: ip.geo.canon(q) for q, i in s.master_q2i.items()}
    owner = {q: i for i, ps in sup.items() for q in ps}
    if out.get('status') == 'stopped':
        import re
        m = re.search(r' on (\d+) ', str(out.get('reason', '')) + ' ')
        if m:
            q = int(m.group(1))
            out['stop_qubit'] = {'master_index': q, 'position': str(ref_pos.get(q)), 'owner_ic': owner.get(ref_pos.get(q)),
                                 'in_L_support': q in items}
    if out.get('start_qubits'):
        out['start_owner_ics'] = sorted({owner.get(ref_pos.get(q)) for q in nz if ref_pos.get(q) in owner} | (
            {None} if any(ref_pos.get(q) not in owner for q in nz) else set()), key=str)
    rr = reference_relation(rc, _pauli(n, items), frag, detector_sets(ref))
    out['reference'] = {k: rr.get(k) for k in ('b', 'basis', 'completion', 'reason')}
    out['reference']['n_records'] = None if rr['records'] is None else len(rr['records'])
    where = producers(ref, ref_pos)['where']
    out['reference']['records_outside_ic'] = None if rr['records'] is None else sum(
        1 for r in rr['records'] if not all(p in sup[ic] for p in where.get(r, [None])))
    return out


def fragment_flow_provenance(d: int, ic: int, *, drop_suffix_records: int = 0, observable_of: int | None = None) -> dict[str, Any]:
    """Actual relation of the open fragment at B_open from the SAME compiled E2E circuit the sampler splits
    (plan-20 S1c).  The merged IC prefix of corner ``ic`` is ``e2e_remapped_circuits[ic]`` (master indices,
    OBSERVABLE index = corner) cut at ``_split_tick_index`` after ``e2e_ic_num_measurements`` records; the
    observable's records split into F_true (prefix) and G (suffix).  The boundary Pauli P_cut is obtained by
    EXACT backward propagation of (identity, rec G) through the compiled suffix; then
    A_true = (1 -> P_cut xor rec F_true, b_true) is decided exactly on the prefix and compared item by item with the
    call-062 A (uniform L from ``ic_output_logicals`` and the fragment collected from the merged prefix).

    ``drop_suffix_records`` / ``observable_of`` exist for the provenance negative controls (a missing suffix part,
    a wrong observable index)."""
    from cultiv._construction import _common_interface as ci
    from cultiv._construction import _exact_flow as ef
    from cultiv._decoding import _shared_qubit_sampler as sqs
    from cultiv._outer import _production as prd
    s = prd.sampler(d)
    full = list(s.e2e_remapped_circuits[ic].flattened())
    n_meas = s.e2e_ic_num_measurements
    k = sqs._split_tick_index(full, n_meas)
    prefix, suffix = full[:k + 1], full[k + 1:]
    obs = fragment_records(full).get(ic if observable_of is None else observable_of, [])
    f_true = [r for r in obs if r < n_meas]
    g = [r - n_meas for r in obs if r >= n_meas]
    if drop_suffix_records:
        g = g[drop_suffix_records:]
    sc = noiseless_circuit(suffix, start_reset=False)
    pc = noiseless_circuit(prefix)
    n = max(sc.num_qubits, pc.num_qubits)
    out: dict[str, Any] = {'d': d, 'ic': ic, 'n_prefix_records': n_meas, 'n_F_true': len(f_true), 'n_G': len(g),
                           'suffix_records_used': list(g),
                           'source': 'e2e_remapped_circuits (sampler compilation), split at _split_tick_index'}
    try:
        bw = ef.backward(sc, stim.PauliString(n), g)
    except ci.ToolError as ex:
        return dict(out, status='unsupported', reason=str(ex)[:200], classification='v_unresolved')
    if bw['start'] is None:
        return dict(out, status='no_boundary_pauli', reason=bw['reason'], classification='v_unresolved')
    p_cut = bw['start']
    items = {q: 'IXYZ'[p_cut[q]] for q in range(len(p_cut)) if p_cut[q]}
    out['P_cut'] = {'weight': len(items), 'letters': sorted(set(items.values())), 'sign': int(p_cut.sign.real)}
    unsigned = _pauli(n, items)
    a_true = derive_sign(pc, stim.PauliString(n), unsigned, f_true, tableau=True)
    out['A_true'] = {'b': a_true['b'], 'status': a_true['check'].get('status'), 'agrees': a_true['check'].get('has_flow_agrees')}
    # call-062 A: uniform L and the fragment collected from the merged prefix (records mapped by meas_positions)
    l062 = ic_output_pauli(d, ic)
    merged_frag = fragment_records(list(s.e2e_ic_instructions)).get(ic, [])
    mapped = sorted(s.e2e_ic_meas_positions[ic][r] for r in f_true)
    out['compare'] = {
        'same_support': set(items) == set(l062), 'same_letters': items == l062,
        'support_only_in_P_cut': len(set(items) - set(l062)), 'support_only_in_L': len(set(l062) - set(items)),
        'letters_differ_on_common': sum(1 for q in set(items) & set(l062) if items[q] != l062[q]),
        'P_cut_letter_counts': {b: sum(1 for v in items.values() if v == b) for b in 'XYZ'},
        'fragment_records_equal': mapped == merged_frag}
    c = out['compare']
    # the call-062 relation on the same prefix, and whether it differs from A_true only by a record-free deterministic
    # stabilizer (then both are the same relation up to the code space)
    l062_p = _pauli(n, l062)
    a062 = derive_sign(pc, stim.PauliString(n), l062_p, f_true)
    prod = l062_p * unsigned
    stab = derive_sign(pc, stim.PauliString(n), _pauli(n, {q: 'IXYZ'[prod[q]] for q in range(len(prod)) if prod[q]}), [])
    c['call062_A_holds'] = a062['b'] is not None
    c['call062_b'] = a062['b']
    c['product_is_record_free_stabilizer'] = stab['b'] is not None
    if a_true['b'] is None:
        cls = 'v_unresolved'
    elif not c['fragment_records_equal']:
        cls = 'iv_collection_defect'
    elif c['same_letters']:
        cls = 'equal_to_call062'
    elif c['call062_A_holds'] and c['product_is_record_free_stabilizer']:
        cls = 'equivalent_to_call062'
    else:
        cls = 'i_representative_mismatch'
    out.update(status='derived', classification=cls, items={str(q): b for q, b in sorted(items.items())})
    return out


def _pm_json(pm: dict) -> list:
    return sorted([[float(complex(q).real), float(complex(q).imag), b] for q, b in pm.items()])


def chunk_flow_provenance(d: int, ic: int, *, skip_chunk: int | None = None, observable_of: int | None = None,
                          drop_suffix_records: int = 0, flip_chunk_sign: int | None = None) -> dict[str, Any]:
    """Compiler Flow provenance (review F23): the IC part of the same chunk list ``make_end2end_cultivation_circuit``
    compiles for corner ``ic`` (inject / cultivate chunks with the corner's transform).  The observable flow is
    composed chunk by chunk: start t_s and P_start, per-chunk start / end PauliMaps, sign and measurement indices,
    record offsets; E_chunk = end of the last IC chunk (positions -> master indices through the corner shift),
    F_chunk = composed records (+ the start-boundary MPP records the compiler adds).  It is compared EXACTLY with
    ``fragment_flow_provenance`` (A_true from the compiled suffix): records equal, both relations hold, and the
    signed product (-1)^b_chunk E_chunk . (-1)^b_true P_cut is a record-free flow with sign 0 (same relation with
    the same sign up to a deterministic stabilizer).  ``skip_chunk`` / ``observable_of``: negative controls."""
    from cultiv._construction import _cultivation_stage as cs
    from cultiv._decoding import _shared_qubit_sampler as sqs
    from cultiv import _ic_internal_packing as ip
    from cultiv._outer import _production as prd
    s = prd.sampler(d)
    make = cs.make_inject_and_cultivate_chunks_d3 if d == 3 else cs.make_inject_and_cultivate_chunks_d5
    tr = sqs._ORIGINAL_TRANSFORMS[ic]
    def expand(items):                     # leaves in execution order, ChunkLoop repetitions unrolled
        for ch in items:
            if hasattr(ch, 'chunks'):
                for _ in range(ch.repetitions):
                    yield from expand(ch.chunks)
            else:
                yield ch
    chunks = list(expand([ch.with_transformed_coords(tr) for ch in make(style=ip.INJECT_STYLE)]))
    shift = sqs._CORNER_SHIFTS[ic]
    rows, offset, recs, sign, t_s, p_start, prev_end, breaks = [], 0, set(), 0, None, None, None, []
    unsigned_flows = 0
    layer = 0
    for t, ch in enumerate(chunks):
        n = ch.circuit.num_measurements
        ticks = sum(1 for inst in ch.circuit.flattened() if inst.name == 'TICK')
        if t == skip_chunk:
            offset += n
            layer += ticks
            continue
        obs = [f for f in ch.flows if f.obs_key is not None]
        for f in obs:
            mi = [m if m >= 0 else n + m for m in f.measurement_indices]
            if t_s is None:
                t_s, p_start = t, dict(f.start.qubits)
                out_layer_s = layer
            elif prev_end is not None and dict(f.start.qubits) != prev_end:
                breaks.append(t)
            recs ^= {offset + m for m in mi}
            fs = f.sign
            if fs is None:
                unsigned_flows += 1
            sign ^= int(bool(fs)) ^ int(t == flip_chunk_sign)
            prev_end = dict(f.end.qubits)
            rows.append({'chunk': t, 'obs_key': str(f.obs_key), 'start': _pm_json(f.start.qubits), 'end': _pm_json(f.end.qubits),
                         'measurement_indices': mi, 'sign': fs, 'record_offset': offset, 'start_layer': layer})
        offset += n
        layer += ticks
    n_meas = s.e2e_ic_num_measurements
    boundary = n_meas - offset
    f_chunk = sorted(boundary + r for r in recs)
    to_master = lambda pm: {s.master_q2i[sqs._canonical_position(q + shift)]: b for q, b in (pm or {}).items()}
    e_chunk = to_master(prev_end)
    p_start_m = to_master(p_start)
    out = {'d': d, 'ic': ic, 't_s': t_s, 't_s_layer': out_layer_s if t_s is not None else None, 'P_start': _pm_json(p_start or {}),
           'chunks': rows, 'composition_breaks': breaks, 'chunk_sign_xor': sign, 'unsigned_chunk_flows': unsigned_flows,
           'start_boundary_records': boundary, 'F_chunk': f_chunk, 'E_chunk': {str(q): b for q, b in sorted(e_chunk.items())}}
    true = fragment_flow_provenance(d, ic, observable_of=observable_of, drop_suffix_records=drop_suffix_records)
    out['true'] = {k: true.get(k) for k in ('status', 'classification', 'P_cut', 'A_true', 'n_F_true')}
    if true.get('status') != 'derived' or true['A_true']['b'] is None:
        out['problems'] = ['A_true not derived']
        return out
    full = list(s.e2e_remapped_circuits[ic].flattened())
    k = sqs._split_tick_index(full, n_meas)
    pc = noiseless_circuit(full[:k + 1])
    obs_full = fragment_records(full).get(ic if observable_of is None else observable_of, [])
    f_true = [r for r in obs_full if r < n_meas]
    n = pc.num_qubits
    # the exact chunk relation with the composed input P_start (identity when the observable starts empty)
    a_chunk = derive_sign(pc, _pauli(n, p_start_m), _pauli(n, e_chunk), f_chunk) if e_chunk else {'b': None}
    out['A_chunk'] = {'b': a_chunk['b'], 'input_weight': len(p_start_m)}
    out['F_true'] = sorted(f_true)
    probs = []
    if breaks:
        probs.append(f'observable flow composition breaks at chunks {breaks}')
    if p_start_m:
        probs.append(f'the observable starts with a non-identity Pauli (weight {len(p_start_m)}): not a state relation at B_open')
    # signs: the compiler's chunk Flows are compared where they carry a sign; unsigned Flows (sign None) leave the
    # sign to the exact evaluation, which is then the only source.  A claimed sign is always checked exactly.
    if unsigned_flows == 0 and a_chunk['b'] is not None and sign != a_chunk['b']:
        probs.append(f'composed chunk Flow sign {sign} differs from the exact sign {a_chunk["b"]}')
    out['flow_sign_matches_exact'] = None if unsigned_flows or a_chunk['b'] is None else sign == a_chunk['b']
    out['sign_source'] = 'compiler Flow signs' if unsigned_flows == 0 else 'exact evaluation (compiler Flows unsigned)'
    if flip_chunk_sign is not None and a_chunk['b'] is not None:
        claimed = a_chunk['b'] ^ 1
        if not flow_check(pc, _pauli(n, p_start_m), _pauli(n, e_chunk), f_chunk, claimed)['ok']:
            probs.append(f'claimed sign {claimed} of the chunk relation is rejected by the exact evaluation')
    # the whole compiled observable (prefix fragment + suffix records) must be deterministic on the full circuit
    # (either value; the value is the observable's noiseless expectation): a dropped / misbound suffix record makes
    # it non-deterministic -- a provenance mismatch, not just another relation
    g_used = true.get('suffix_records_used')
    if g_used is not None:
        whole = derive_sign(noiseless_circuit(full), stim.PauliString(n), stim.PauliString(n), sorted(set(f_true) | {n_meas + r for r in g_used}))
        out['whole_observable_deterministic'] = whole['b'] is not None
        out['whole_observable_value'] = whole['b']
        if whole['b'] is None:
            probs.append(f'the compiled observable (prefix + suffix records) is not deterministic on the full circuit ({whole["check"].get("status")})')
    # o2i: the compiled corner circuit carries exactly the observable index of this corner (``_to_physical_frame``:
    # 0 -> corner), and the fragment used is that observable's, with records and a non-identity boundary Pauli
    obs_indices = sorted({int(i.gate_args_copy()[0]) for i in full if i.name == 'OBSERVABLE_INCLUDE'})
    used = ic if observable_of is None else observable_of
    out['o2i'] = {'compiled_observable_indices': obs_indices, 'used_index': used, 'chunk_obs_keys': sorted({r['obs_key'] for r in rows})}
    if obs_indices != [ic] or used != ic:
        probs.append(f'observable index map: compiled {obs_indices}, used {used}, corner {ic}')
    if not f_true or not true.get('items'):
        probs.append('the compiled fragment has no prefix records or no boundary Pauli')
    # records the compiled fragment carries beyond the chunk composition (or lacks): attributed to their chunks
    starts = []
    acc = boundary
    for ch in chunks:
        starts.append(acc)
        acc += ch.circuit.num_measurements
    diff = sorted(set(f_chunk) ^ set(f_true))
    owner = lambda r: max((i for i, s0 in enumerate(starts) if s0 <= r), default=None)
    out['record_difference'] = {'records': diff, 'n': len(diff), 'only_in_compiled': len(set(f_true) - set(f_chunk)),
                                'only_in_chunks': len(set(f_chunk) - set(f_true)),
                                'chunks_of_difference': sorted({owner(r) for r in diff}, key=lambda x: (x is None, x)),
                                'last_chunk_index': len(chunks) - 1}
    if any(r >= n_meas for r in diff):
        probs.append('a record difference lies outside the IC prefix')
    if a_chunk['b'] is None:
        probs.append('the composed chunk relation 1 -> E_chunk xor rec F_chunk does not hold')
    else:
        p_true = _pauli(n, {int(q): b for q, b in true['items'].items()})
        e_s = -_pauli(n, e_chunk) if a_chunk['b'] else _pauli(n, e_chunk)
        p_s = -p_true if true['A_true']['b'] else p_true
        prod = e_s * p_s
        neg = prod.sign == -1
        unsigned = -prod if neg else prod
        # both relations are exact; their signed product with the record difference is then the connecting
        # stabilizer relation (exact cross-check of the signs); whether it needs records is reported
        rel = flow_check(pc, stim.PauliString(n), unsigned, diff, int(neg))
        out['signed_connection_holds'] = rel['ok']
        out['connection_record_free'] = not diff
        if not rel['ok']:
            probs.append('E_chunk / F_chunk and P_cut / F_true are not connected by an exact signed stabilizer relation')
        out['classification'] = ('same_relation' if not diff and e_chunk == {int(q): b for q, b in true['items'].items()}
                                 else 'equivalent_via_stabilizer_records' if diff else 'equivalent_via_record_free_stabilizer')
        # the call-062 b_ref (uniform label L, same records) compared as a signed relation as well, where it holds
        out['call062_b_ref'] = true['compare'].get('call062_b')
        if true['compare'].get('call062_b') is not None:
            l062 = _pauli(n, ic_output_pauli(d, ic))
            l_s = -l062 if true['compare']['call062_b'] else l062
            prod2 = e_s * l_s
            neg2 = prod2.sign == -1
            out['call062_signed_equivalent'] = flow_check(pc, stim.PauliString(n), -prod2 if neg2 else prod2, [], int(neg2))['ok']
            if not out['call062_signed_equivalent']:
                probs.append('the call-062 b_ref is not the compiled relation up to a deterministic stabilizer')
    out['P_cut'] = true.get('items')
    out['problems'] = probs
    import hashlib
    out['provenance_digest'] = hashlib.sha256(_key({k: out.get(k) for k in (
        'chunks', 'P_start', 't_s', 't_s_layer', 'F_chunk', 'F_true', 'E_chunk', 'P_cut', 'A_chunk', 'record_difference', 'o2i',
        'chunk_sign_xor')}).encode()).hexdigest()
    return out


@functools.lru_cache(maxsize=None)
def _provenance_cached(d: int, ic: int) -> dict[str, Any]:
    return fragment_flow_provenance(d, ic)


def true_output_pauli(d: int, ic: int) -> dict[int, str] | None:
    """E_i at B_open (master index -> letter) from ``fragment_flow_provenance`` (None if not derived): the
    reference representative of plan-20 (the compiled boundary Pauli, not the label of the prepared state)."""
    p = _provenance_cached(d, ic)
    return None if p.get('status') != 'derived' or p['A_true']['b'] is None else {int(q): b for q, b in p['items'].items()}


def ic_output_pauli(d: int, ic: int) -> dict[int, str]:
    """Open output Pauli of IC ``ic`` at B_open (master index -> letter), from the IC's observable flow (the same
    source as ``_production.ic_output_logicals``, with the per-qubit letters)."""
    from cultiv import _ic_internal_packing as ip
    from cultiv import _ic_packing as geo
    from cultiv._outer import _production as prd
    s = prd.sampler(d)
    q2i = {geo.canon(q): i for q, i in s.master_q2i.items()}
    leaves = list(geo._leaves(ip.placement_chunks(ip.paper_placement(d, ic))))
    flows = [f for f in leaves[-1].flows if f.obs_key is not None and len(f.end.qubits)]
    if len(flows) != 1:
        raise RuntimeError(f'd{d} IC{ic}: {len(flows)} open observable flows')
    return {q2i[geo.canon(q)]: b for q, b in flows[0].end.qubits.items()}


def cell_fragment_rows(d: int, c: int, ks: Sequence[int] = tuple(range(7))) -> dict[str, Any]:
    """b_ref, (1), (3) for the four ICs of cell (d, c) on its retry streams k (successful attempt = the last).
    Prefix carrier: the production retry streams of the evaluation chain (the IC prefix is the frozen internal
    prefix; the four-sided builder (S7) reuses it); (2) stays ``pending_contract``."""
    from cultiv import _ic_internal_packing as ip
    from cultiv._outer import _connection as cn
    from cultiv._outer import _production as prd
    from cultiv._outer import _retry
    s = prd.sampler(d)
    ref = list(s.e2e_ic_instructions)
    ref_pos = {i: ip.geo.canon(q) for q, i in s.master_q2i.items()}
    sup = ip.paper_layout(d, s.master_q2i.keys()).supports()
    chain = prd.evaluation_chain(d, c)
    built = prd.build(d, c, chain)
    spec = cn.production_spec(d, c, chain, built=built)
    nt = frozenset(built['roles']['N_T'])
    pos = dict(built['coords'])
    A = spec.boundaries['B_open']
    tick = stim.CircuitInstruction('TICK', [])
    rows: dict[str, Any] = {}
    for k in ks:
        sk, _ = _retry.retry_spec(spec, k, nt)
        stream, attempt, offset = [], [], 0
        for li in range((k + 1) * A):
            L = list(sk.layers[li])
            stream += L + [tick]
            if li >= k * A:
                attempt += L + [tick]
            else:
                offset += sum(x.num_measurements for x in L)
        n_att = sum(x.num_measurements for x in attempt)
        for ic in sorted(sup):
            e_i = true_output_pauli(d, ic)
            if e_i is None:
                rows[f'k{k}/IC{ic}'] = {'b_ref': None, 'b_ref_basis': None, 'fragment_records': [], 'mu': {}, 'physical': {'status': 'blocked_reference'},
                                        'contract': PENDING_CONTRACT, 'problems': [f'IC{ic}: blocked_reference (actual relation not derived)'],
                                        'b_ref_check': {}}
                continue
            r = preservation_case(ref, stream, ref_pos, pos, ic, e_i, sup[ic], attempt, offset, (offset, offset + n_att))
            rows[f'k{k}/IC{ic}'] = {kk: r[kk] for kk in ('b_ref', 'b_ref_basis', 'fragment_records', 'mu', 'physical', 'contract', 'problems')}
            rows[f'k{k}/IC{ic}']['b_ref_check'] = {kk: v for kk, v in r['b_ref_check'].items() if kk != 'reason'}
    return {'d': d, 'c': c, 'rows': rows, 'contract_status': PENDING_CONTRACT,
            'carrier': 'production retry streams of the evaluation chain (prefix part); (2) on the four production (S7)'}


def _toy_case(t: dict[str, Any], ic: int = 0, **claim) -> dict[str, Any]:
    k, per = t['k'], t['per_attempt']
    l_items = {0: 'Z'} if ic == 0 else {3: 'Z'}
    return preservation_case(t['ref'], t['stream'], t['pos'], t['pos'], ic, l_items, t['support'][ic],
                             t['stream'][t['att_len'] * k:], per * k, (per * k, per * (k + 1)), claim=claim or None)


def _swap_toy_contract(sign_s: int = 0, drop_generator: bool = False, p_tamper: bool = False, logical_as_generator: bool = False,
                       harness: dict[str, Any] | None = None, harness_drop: bool = False) -> dict[str, Any]:
    """p5: code Z0 Z1 = +1 (Bell pair), body SWAP 0 1 -- a logical identity only on the code space (the raw flow
    Z0 -> Z0 fails).  Prefix: fragment record 0 = Z0 (ancilla 2), record 1 = Z0 Z1 (ancilla 3).  The B_open input
    generator g = Z0 Z1 has the prefix relation 1 -> Z0 Z1 xor rec[1], s = 0; the tracker relation of Z_out in the
    input frame (Z_out = Z_in . g) names record 1."""
    prefix = stim.Circuit('R 0 1 2 3\nH 0\nCX 0 1\nTICK\nCX 0 2 0 3 1 3\nM 2 3')
    body = stim.Circuit('TICK\nSWAP 0 1')
    full = prefix + body
    z0 = stim.PauliString('Z___')
    gens = [] if drop_generator else [{'g': stim.PauliString('ZZ__'), 'P': [0] if p_tamper else [1], 's': sign_s}]
    if logical_as_generator:
        gens = gens + [{'g': z0, 'P': [0], 's': 0}]
    res = contract_reflection(prefix, full, body, gens, z0, z0, [0], 0, [0] if p_tamper else [1],
                              harness=harness if not harness_drop else dict(harness, records=[]))
    raw = flow_check(body, z0, z0, [], 0)
    return {'reflection': res, 'raw_body_flow_holds': raw['ok']}


def record_preservation_fixtures() -> dict[str, Any]:
    t = _toy()
    base = _toy_case(t)
    ok = lambda r: not r['problems']
    harness = {'pauli': stim.PauliString('Z___'), 'records': [0, 1], 'sign': 0}
    pos: dict[str, bool] = {}
    neg: dict[str, bool] = {}
    pos['p1_original_relation'] = ok(base)
    det_rec = t['per_attempt'] * t['k'] + 2                       # the deterministic detector record of the attempt
    pos['p2_detector_records_added'] = ok(_toy_case(t, records=sorted(set(base['mu'].values()) | {det_rec})))
    pos['p3_remapped_measurement_swap'] = ok(_toy_case(_toy(swap=True)))
    p4 = _toy_case(_toy(inv='!'))
    pos['p4_b_ref_one'] = ok(p4) and p4['b_ref'] == 1
    sw = _swap_toy_contract(harness=harness)
    pos['p5_code_stabilizer_swap'] = sw['reflection']['ok'] and not sw['raw_body_flow_holds']
    other_rec = t['per_attempt'] * t['k'] + 1                     # IC1's fragment record in the same attempt
    neg['n1_omission'] = not ok(_toy_case(t, mu={}))
    neg['n2_misbinding'] = not ok(_toy_case(t, mu={0: other_rec}))
    neg['n3_other_ic'] = not ok(_toy_case(t, mu={0: other_rec}, records=[other_rec]))
    neg['n4_failed_attempt'] = not ok(_toy_case(t, mu={0: 0}))
    neg['n5_extra_record_outside_span'] = not ok(_toy_case(t, records=sorted(set(base['mu'].values()) | {other_rec})))
    neg['n6_b_ref_sign'] = not ok(_toy_case(t, b_ref=1))
    neg['n7_pauli_letter'] = not ok(_toy_case(t, letter='X'))
    neg['n8_sigma_k_missing'] = not ok(_toy_case(t, mu={0: 0}, records=[0]))
    neg['n9_superset_disguise'] = not ok(_toy_case(t, records=sorted(set(base['mu'].values()) | {other_rec, det_rec})))
    neg['n10_harness_term_deleted'] = not _swap_toy_contract(harness=harness, harness_drop=True)['reflection']['ok']
    neg['n11_same_records_other_pauli'] = not ok(_toy_case(t, letter='Y'))
    neg['n12_eliminated_by_eigenvalue'] = not ok(_toy_case(t, records=[]))
    neg['n13_unsupported_not_passed'] = not ok(_toy_case(t, unsupported=True))
    neg['n14_generator_term_omitted'] = not _swap_toy_contract(drop_generator=True)['reflection']['ok']
    neg['n15_generator_sign_tampered'] = not _swap_toy_contract(sign_s=1)['reflection']['ok']
    neg['n16_generator_record_tampered'] = not _swap_toy_contract(p_tamper=True)['reflection']['ok']
    neg['n17_logical_as_generator'] = not _swap_toy_contract(logical_as_generator=True)['reflection']['ok']
    # an open fragment that does not close at the cut: no reference relation, never an assumed b_ref
    comp_c = stim.Circuit('R 0 1 2\nH 0\nCX 0 1\nTICK\nCX 0 2\nM 2')
    neg['open_fragment_without_relation'] = reference_relation(comp_c, stim.PauliString('_Z_'), [], [[0]])['b'] is None
    return {'positives': pos, 'negatives': neg, 'misses': [k for k, v in {**pos, **neg}.items() if not v],
            'base': {k: base[k] for k in ('b_ref', 'mu', 'problems')}, 'p5': sw}
