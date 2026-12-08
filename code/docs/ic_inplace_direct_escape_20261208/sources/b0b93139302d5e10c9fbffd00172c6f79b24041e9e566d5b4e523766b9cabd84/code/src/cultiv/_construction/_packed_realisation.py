"""Stage-1 physical measurement primitives and the actual-Escape junction (plan-09 R14, R15).

R14 — local gate primitives (noiseless; scheduling/hook/timing is Stage 2)
---------------------------------------------------------------------------
Every multi-qubit tile measured by a candidate stage uses one ancilla at its tile centre
(``rect_code`` measure position): X tile ``RX a; CX a->q ...; MX a``, Z tile ``R a; CX q->a ...;
M a``; single-qubit measurements and resets act directly.  Checks per primitive: measure flow
``P -> rec``, prepare flow ``1 -> P xor rec`` (post-measurement sign), non-destructive flows ``Q ->
Q`` for a generating set of the commutant on the support, ancilla flow ``1 -> B_a xor rec`` (the
ancilla state is fixed by its record; it is reset before any reuse), every CX edge a unit diagonal
``(±1/2, ±1/2)`` of ``G_hw`` inside E, ancillas unique per stage and never a live data qubit.  Stage
level: the gate circuit reproduces every ideal-MPP measure/prepare flow with the same record and the
tracker's signed logical frames.  Superdense (W_c) tiles: a complete dependency closure is extracted
from the original code3 round chunk (the superdense pair producing the tile's records; every
operation acting nontrivially on a pair flow's Pauli in a backward pass through the chunk, which can
reach ancillas beyond the pair, plus the resets/measurements of touched qubits) and must reproduce the
chunk's own signed measure/prepare flows for every flow of the pair; negatives (sign error, ancilla on
data, missing edge, wrong CX direction, extraction missing a dependent gate) must be rejected.

R15 — actual Escape -> normalisation junction
---------------------------------------------
Body B = the unmodified Y-production Escape chunks of corner c (``qubit_transform = L_c``, tip
added only when converting to ``(u, v)`` keys), compiled with ``gen.ChunkCompiler`` after the harness
``chunks[0].mpp_init_chunk()``.  The command/measurement ranges of harness and body are recorded.
Positive control: appending ``chunks[-1].mpp_end_chunk()`` reproduces ``gen.compile_chunks_into_circuit
(chunks, add_mpp_boundaries=True)`` exactly.  The compiler's ``open_flows`` give every W_c tile's
actual latest records (``a``) and the pending observable records; the emitted ``OBSERVABLE_INCLUDE``
records plus the pending ones (explicit absolute indices, harness records separated) form the
cumulative Y frame F_Y of B.  N = the R14 gate circuit of the selected path appended to B; its
detectors come from the CSS tracker initialised with the W_c tiles valued by their ``a`` records
(allow_gauge_detectors=False).  X/Z/Y preservation on B||N: independent solver
(``flow_generators`` GF(2)) and signed ``has_flow``; the solver Y frame and F_Y ⊕ F_X(N) ⊕ F_Z(N) must
differ by a deterministic parity (``has_flow(1 -> 1, diff)``).  Error continuity: a minimum W_c
logical injected at the B/N boundary fires no detector and flips the observable; a single syndrome
error fires detectors referencing ``a`` records.  Negatives: ``a`` offset ±1, input re-initialisation,
a dropped ``a`` record.  An adapter failure is ``tool_failure``, never a scientific outcome.
"""

from __future__ import annotations

import functools
from typing import Any, Iterable, Sequence

import stim

from cultiv import _ic_packing as geo
from cultiv import _packed_contract as pc
from cultiv._construction import _common_interface as ci
from cultiv._construction import _packed_certification as cert

UNIT = 0.5


def is_unit_edge(a: tuple, b: tuple) -> bool:
    return abs(abs(a[0] - b[0]) - UNIT) < 1e-9 and abs(abs(a[1] - b[1]) - UNIT) < 1e-9


# ── R14 primitives ────────────────────────────────────────────────────────

def centre_map(codes: Iterable[ci.Code]) -> dict[tuple, Any]:
    out: dict[tuple, Any] = {}
    for code in codes:
        for t in code.tiles:
            if t.measure is not None:
                out.setdefault(t.pauli, t.measure)
    return out


def append_primitive(circ: stim.Circuit, idx: dict, p: tuple, a: Any, *, variant: str | None = None) -> None:
    """Gate-level measurement of the CSS tile p with ancilla a (one record)."""
    b = ci.p_basis(p)
    qs = [q for q, _ in p]
    ai = idx[a]
    if b == 'X':
        circ.append('RX', [ai])
        for k, q in enumerate(qs):
            if variant == 'missing_edge' and k == 0:
                continue
            circ.append('CX', [idx[q], ai] if variant == 'wrong_direction' else [ai, idx[q]])
        circ.append('MX', [ai])
    else:
        circ.append('R', [ai])
        for k, q in enumerate(qs):
            if variant == 'missing_edge' and k == 0:
                continue
            circ.append('CX', [ai, idx[q]] if variant == 'wrong_direction' else [idx[q], ai])
        circ.append('M', [ai])
    if variant == 'sign_error':
        circ.append({'X': 'Z', 'Z': 'X'}[b], [idx[qs[0]]])
    circ.append('TICK')


def primitive_checks(p: tuple, a: Any, *, variant: str | None = None) -> dict[str, Any]:
    qs = [q for q, _ in p]
    b = ci.p_basis(p)
    sp = cert.Space(sorted(set(qs), key=str) + [a])
    circ = stim.Circuit()
    append_primitive(circ, sp.idx, p, a, variant=variant)
    P = sp.ps(p)
    one = stim.PauliString(sp.n)
    ok_m = bool(circ.has_flow(stim.Flow(input=P, output=one, measurements=[0]), unsigned=False))
    ok_p = bool(circ.has_flow(stim.Flow(input=one, output=P, measurements=[0]), unsigned=False))
    # commutant generators on the support: single-qubit Paulis of the tile basis + adjacent opposite pairs
    other = 'Z' if b == 'X' else 'X'
    gens = [ci.pauli([(q, b)]) for q in qs] + [ci.pauli([(qs[i], other), (qs[i + 1], other)]) for i in range(len(qs) - 1)]
    ok_nd = all(circ.has_flow(stim.Flow(input=sp.ps(g), output=sp.ps(g), measurements=[]), unsigned=False) for g in gens)
    anc = stim.PauliString(sp.n)
    anc[sp.idx[a]] = 'X' if b == 'X' else 'Z'
    ok_a = bool(circ.has_flow(stim.Flow(input=one, output=anc, measurements=[0]), unsigned=False))
    edges = all(is_unit_edge(a, q) for q in qs)
    return {'measure_flow': ok_m, 'prepare_flow': ok_p, 'non_destructive': ok_nd, 'ancilla_flow': ok_a,
            'unit_edges': edges, 'ok': ok_m and ok_p and ok_nd and ok_a and edges}


def measurement_records(stages: Sequence[dict[str, Any]], centres: dict[tuple, Any]) -> list[dict[str, Any]]:
    """Record-by-record reconstruction of the S_cand measurements (plan-15 R14; pure, no stim): record =
    0..n_meas-1 in M-stage Pauli order; a multi-qubit record carries its basis, centre and the sorted
    offsets of its support from the centre, a single-qubit record is measured directly."""
    out: list[dict[str, Any]] = []
    for si, st in enumerate(stages):
        if st['type'] != 'M':
            continue
        for p in st['paulis']:
            if len(p) == 1:
                out.append({'record': len(out), 'stage': si, 'direct': True})
                continue
            if p not in centres:
                raise ci.ToolError(f'no centre for tile {p}')
            a = centres[p]
            offs = sorted([q[0] - a[0], q[1] - a[1]] for q, _ in p)
            out.append({'record': len(out), 'stage': si, 'basis': ci.p_basis(p), 'offsets': offs, 'centre': list(a)})
    return out


def primitive_failures(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every multi-qubit record whose (basis, offsets) primitive fails, in record order."""
    return [{'record': r['record'], 'basis': r['basis'], 'offsets': r['offsets']} for r in records
            if not r.get('direct') and not _primitive_pattern(r['basis'], tuple(tuple(o) for o in r['offsets']))]


def resource_violations(initial_live_data: Iterable[Any], stages: Sequence[dict[str, Any]], centres: dict[tuple, Any],
                        env_sites: frozenset | None = None) -> list[dict[str, Any]]:
    """Resource / occupancy violations of the centre-ancilla compilation (pure, no stim; plan-16 R14).
    Live data start at ``initial_live_data`` (the actual winner input), a reset adds its qubit and a
    single-qubit measurement removes it.  For every multi-qubit measurement: its centre must not be live
    data, not be reused in the same stage, reach every support qubit by a unit G_hw edge and lie (with
    its support) inside E."""
    viol: list[dict[str, Any]] = []
    live = set(initial_live_data)
    rec = 0
    for si, st in enumerate(stages):
        if st['type'] == 'R':
            for q, _ in st['resets']:
                live.add(q)
            continue
        if st['type'] != 'M':
            continue
        used: set = set()
        for p in st['paulis']:
            if len(p) == 1:
                live.discard(p[0][0])
                rec += 1
                continue
            a = centres[p]
            if a in live:
                viol.append({'stage': si, 'record': rec, 'kind': 'ancilla_is_live_data', 'ancilla': list(a)})
            if a in used:
                viol.append({'stage': si, 'record': rec, 'kind': 'ancilla_reused_in_stage', 'ancilla': list(a)})
            used.add(a)
            for q, _ in p:
                if not is_unit_edge(a, q):
                    viol.append({'stage': si, 'record': rec, 'kind': 'non_unit_edge', 'edge': [list(a), list(q)]})
            if env_sites is not None:
                for x in (a, *[q for q, _ in p]):
                    if (float(x[0]), float(x[1])) not in env_sites:
                        viol.append({'stage': si, 'record': rec, 'kind': 'outside_E', 'site': list(x)})
            rec += 1
    return viol


def compile_gate_stages(c0: ci.Code, stages: Sequence[dict[str, Any]], centres: dict[tuple, Any],
                        env_sites: frozenset | None = None) -> dict[str, Any]:
    """Gate circuit (input tiles as noiseless MPP records 0..m0-1, then the gate-level stages) plus
    resource checks (``resource_violations`` with the live data starting at data(c0))."""
    anc_all: set = set()
    for st in stages:
        if st['type'] == 'M':
            for p in st['paulis']:
                if len(p) > 1:
                    if p not in centres:
                        raise ci.ToolError(f'no centre for tile {p}')
                    anc_all.add(centres[p])
    qs = set(c0.data) | cert.stage_qubits(stages) | anc_all
    sp = cert.Space(cert._qubit_order(qs))
    circ = stim.Circuit()
    for q in sp.qubits:
        circ.append('QUBIT_COORDS', [sp.idx[q]], sp.coords(q))
    for p in cert._tile_paulis(c0):
        circ.append('MPP', sp.targets(p))
        circ.append('TICK')
    viol = resource_violations(c0.data, stages, centres, env_sites)
    edges: set = set()
    for st in stages:
        if st['type'] == 'R':
            for q, b in st['resets']:
                circ.append({'X': 'RX', 'Z': 'R'}[b], [sp.idx[q]])
            circ.append('TICK')
            continue
        for p in st['paulis']:
            if len(p) == 1:
                q, b = p[0]
                circ.append({'X': 'MX', 'Z': 'M'}[b], [sp.idx[q]])
                circ.append('TICK')
                continue
            a = centres[p]
            for q, _ in p:
                edges.add(frozenset((a, q)))
            append_primitive(circ, sp.idx, p, a)
    return {'circuit': circ, 'space': sp, 'violations': viol, 'n_edges': len(edges), 'ancillas': len(anc_all)}


def stage_equivalence(c0: ci.Code, stages: Sequence[dict[str, Any]], c_out: ci.Code, centres: dict[tuple, Any],
                      env_sites: frozenset | None = None, check_records: int | None = None) -> dict[str, Any]:
    """Gate-level vs ideal: same records, every measured tile's measure/prepare flow, signed logical frames."""
    gate = compile_gate_stages(c0, stages, centres, env_sites)
    circ, sp = gate['circuit'], gate['space']
    qs = set(c0.data) | set(c_out.data) | cert.stage_qubits(stages)
    ideal, _ = cert.ideal_circuit(c0, stages, qs)
    same_records = circ.num_measurements == ideal.num_measurements
    flows = cert.logical_flows(c0, stages, c_out)
    out: dict[str, Any] = {'violations': gate['violations'], 'n_edges': gate['n_edges'], 'ancillas': gate['ancillas'],
                           'same_record_count': same_records, 'ideal_logical_map': flows.get('logical_map'),
                           'ideal_three_way': flows.get('three_way_agree')}
    if flows.get('logical_map') is None:
        out['ok'] = False
        out['reason'] = 'ideal channel has no identity logical map'
        return out
    lf = {}
    pairs = {'X': (c0.logical_x, c_out.logical_x), 'Z': (c0.logical_z, c_out.logical_z)}
    for name in 'XZ':
        li, lo = pairs[name]
        f = flows['flows'][name]['frame']
        lf[name] = {'has_flow': bool(circ.has_flow(stim.Flow(input=sp.ps(li), output=sp.ps(lo), measurements=f),
                                                   unsigned=False)),
                    'flipped': bool(circ.has_flow(stim.Flow(input=sp.ps(li), output=-sp.ps(lo), measurements=f),
                                                  unsigned=False))}
    out['gate_logical_flows'] = lf
    # per-tile measure/prepare flows at the stage boundaries (sampled: every tile of the first M stage
    # with multi-qubit tiles, or up to check_records tiles overall)
    m0 = len(c0.tiles)
    rec = m0
    tile_ok, n_checked = True, 0
    prefix = stim.Circuit()
    budget = check_records if check_records is not None else 10 ** 9
    gate_ops = list(circ.flattened())
    # record -> instruction position for prefix extraction
    k_rec = 0
    pos_after = {}
    for i, inst in enumerate(gate_ops):
        if inst.name in ('M', 'MX', 'MPP'):
            n = len(cert._mpp_groups(inst)) if inst.name == 'MPP' else len(inst.targets_copy())
            for _ in range(n):
                pos_after[k_rec] = i + 1
                k_rec += 1
    for st in stages:
        if st['type'] != 'M':
            continue
        for p in st['paulis']:
            if len(p) > 1 and n_checked < budget:
                upto = stim.Circuit()
                for inst in gate_ops[:pos_after[rec]]:
                    upto.append(inst)
                P = sp.ps(p)
                ok = bool(upto.has_flow(stim.Flow(input=stim.PauliString(sp.n), output=P, measurements=[rec]),
                                        unsigned=False))
                tile_ok &= ok
                n_checked += 1
            rec += 1
    out['tile_prepare_flows_checked'] = n_checked
    out['tile_prepare_flows_ok'] = tile_ok
    out['ok'] = (not gate['violations'] and same_records and tile_ok
                 and all(lf[k]['has_flow'] and not lf[k]['flipped'] for k in 'XZ'))
    return out


@functools.lru_cache(maxsize=None)
def _primitive_pattern(basis: str, offsets: tuple) -> bool:
    a = (0.5, 0.5)
    p = ci.pauli(((a[0] + du, a[1] + dv), basis) for du, dv in offsets)
    return primitive_checks(p, a)['ok']


def _map_ps(ps: stim.PauliString, src: cert.Space, dst: cert.Space) -> stim.PauliString:
    out = stim.PauliString(dst.n)
    for i in range(len(ps)):
        if ps[i]:
            out[dst.idx[src.qubits[i]]] = ps[i]
    return out * ps.sign


def r14_full(c0: ci.Code, stages: Sequence[dict[str, Any]], c_out: ci.Code, centres: dict[tuple, Any],
             env_sites: frozenset | None = None, classification: str = 'identity') -> dict[str, Any]:
    """R14 on the whole S_cand (plan-12/14/15/16): every record's primitive (signed measure/prepare/
    ancilla/non-destructive flows, cached per geometric pattern) with the failing records listed, the
    resource / occupancy violations from the actual winner input data(c0), the signed flow space of the
    gate circuit against the ideal MPP circuit (data-only generators), and -- for an identity window --
    the signed logical frames (a non-identity window stores ``not_applicable:R4:<classification>``).
    ``physical_ok`` = no primitive failure and no violation (a valid False is fail:R14); record-count,
    flow-space or logical-frame mismatches are evidence errors (``_stage1_artifacts.r14_check``)."""
    sched = cert.schedule_meta(stages)
    gate = compile_gate_stages(c0, stages, centres, env_sites)
    circ, sp_g = gate['circuit'], gate['space']
    qs = set(c0.data) | set(c_out.data) | cert.stage_qubits(stages)
    ideal, sp_i = cert.ideal_circuit(c0, stages, qs)
    m0 = len(c0.tiles)
    out: dict[str, Any] = {'schedule': sched, 'n_gate_records': circ.num_measurements - m0,
                           'violations': gate['violations'], 'n_edges': gate['n_edges'], 'ancillas': gate['ancillas']}
    records = measurement_records(stages, centres)
    fails = primitive_failures(records)
    out['records_checked'] = len(records)
    out['records_primitive'] = sum(1 for r in records if not r.get('direct'))
    out['records_direct_single_qubit'] = sum(1 for r in records if r.get('direct'))
    out['primitive_failures'] = fails
    out['primitives_ok'] = not fails
    out['resources_ok'] = not gate['violations']
    # whole-circuit cross-check: the GF(2) flow space (input, output, record set) of the gate circuit with
    # the ancilla coordinates eliminated equals that of the ideal MPP circuit (exact, unsigned); signs are
    # covered record by record by the signed primitive checks, plus signed has_flow on a fixed sample
    n_g, nm = sp_g.n, circ.num_measurements
    anc = [sp_g.idx[q] for q in sp_g.qubits if q not in sp_i.idx]
    used_as_anc = {centres[p] for st in stages if st['type'] == 'M' for p in st['paulis'] if len(p) > 1}
    reused = [sp_g.idx[q] for q in used_as_anc if q in sp_i.idx]     # measured-out data reused as ancilla
    anc_mask = 0
    for k in anc:
        for off in (0, n_g, 2 * n_g, 3 * n_g):
            anc_mask |= 1 << (k + off)
    for k in reused:                         # their final (output) state is an ancilla state in the gate circuit
        anc_mask |= (1 << (k + 2 * n_g)) | (1 << (k + 3 * n_g))

    def vec(f, src) -> int:
        i, o = f.input_copy(), f.output_copy()
        v = 0
        if len(i):
            v |= cert._ps_bits(_map_ps(i, src, sp_g) if src is not sp_g else i, n_g)
        if len(o):
            v |= cert._ps_bits(_map_ps(o, src, sp_g) if src is not sp_g else o, n_g) << (2 * n_g)
        for m in f.measurements_copy():
            v ^= 1 << (4 * n_g + (m if m >= 0 else nm + m))
        return v

    gens = ideal.flow_generators()
    iv = [vec(f, sp_i) for f in gens]
    gv = [vec(f, sp_g) for f in split_measurements(circ).flow_generators()]
    keep = ~anc_mask & ((1 << (4 * n_g + nm)) - 1)
    r_gate, g_data = cert._restricted_rank(gv, keep)
    r_ideal, i_data = cert._restricted_rank(iv, keep)
    r_union = ci.gf2_rank(i_data + g_data)
    sample = gens[:: max(1, len(gens) // 32)][:32]
    signed_ok = all(circ.has_flow(stim.Flow(
        input=_map_ps(f.input_copy(), sp_i, sp_g) if len(f.input_copy()) else stim.PauliString(n_g),
        output=_map_ps(f.output_copy(), sp_i, sp_g) if len(f.output_copy()) else stim.PauliString(n_g),
        measurements=list(f.measurements_copy())), unsigned=False) for f in sample)
    ok_space = r_gate == r_ideal == r_union
    out['flow_space'] = {'ideal_generators': len(gens), 'rank_ideal': r_ideal, 'rank_gate_data_only': r_gate,
                         'rank_union': r_union, 'equal': ok_space, 'reused_data_as_ancilla': len(reused),
                         'signed_sample': len(sample),
                         'signed_sample_ok': signed_ok}
    lf: dict[str, Any] = {}
    if classification == 'identity':
        flows = cert.logical_flows(c0, stages, c_out)
        out['ideal_logical_map'] = flows.get('logical_map')
        if flows.get('logical_map') is not None:
            pairs = {'X': (c0.logical_x, c_out.logical_x), 'Z': (c0.logical_z, c_out.logical_z)}
            for name in 'XZ':
                li, lo = pairs[name]
                fr = flows['flows'][name]['frame']
                lf[name] = {'has_flow': bool(circ.has_flow(stim.Flow(input=sp_g.ps(li), output=sp_g.ps(lo),
                                                                     measurements=fr), unsigned=False)),
                            'flipped': bool(circ.has_flow(stim.Flow(input=sp_g.ps(li), output=-sp_g.ps(lo),
                                                                    measurements=fr), unsigned=False))}
    else:
        lf = {'status': 'not_applicable', 'reason': f'R4:{classification}'}
    out['logical_flows'] = lf
    out['physical_ok'] = out['primitives_ok'] and out['resources_ok']
    from cultiv import _stage1_artifacts as sa
    out['evidence_errors'] = []
    errs, _ = sa.r14_check(out, c0.data, stages, centres, env_sites, classification, stored_errors=False)
    out['evidence_errors'] = errs
    out['ok'] = out['physical_ok'] and not errs
    out['candidate_result'] = {'physical_ok': out['physical_ok']}
    return out


def r14_controls() -> dict[str, Any]:
    """Primitive positives (X/Z weight 4 and 2) and negatives (must be rejected)."""
    x4 = ci.pauli([((0, 0), 'X'), ((1, 0), 'X'), ((0, 1), 'X'), ((1, 1), 'X')])
    z4 = ci.pauli([((0, 0), 'Z'), ((1, 0), 'Z'), ((0, 1), 'Z'), ((1, 1), 'Z')])
    z2 = ci.pauli([((0, 0), 'Z'), ((0, 1), 'Z')])
    c = (0.5, 0.5)
    pos = {'X4': primitive_checks(x4, c), 'Z4': primitive_checks(z4, c), 'Z2_slot': primitive_checks(z2, (-0.5, 0.5))}
    neg = {'sign_error': primitive_checks(z4, c, variant='sign_error'),
           'missing_edge': primitive_checks(z4, c, variant='missing_edge'),
           'wrong_direction': primitive_checks(x4, c, variant='wrong_direction'),
           'ancilla_on_data': _ancilla_on_data_check(z4)}
    return {'positives': pos, 'negatives': neg,
            'all_positive_ok': all(v['ok'] for v in pos.values()),
            'all_negative_rejected': all(not v['ok'] for v in neg.values())}


def occupancy_regressions() -> dict[str, Any]:
    """Initial-occupancy regressions O-1..O-4 (plan-16 R14): the same tile and centre with different initial
    live data; compile_gate_stages and resource_violations must agree."""
    z4 = ci.pauli([((0, 0), 'Z'), ((1, 0), 'Z'), ((0, 1), 'Z'), ((1, 1), 'Z')])
    a = (0.5, 0.5)
    four = [(0, 0), (1, 0), (0, 1), (1, 1)]
    centres = {z4: a}
    cases = {'O-1': (four, [ci.stage_m([z4])], 0),
             'O-2': (four + [a], [ci.stage_m([z4])], 1),
             'O-3': (four + [a], [ci.stage_m([ci.pauli([(a, 'Z')])]), ci.stage_m([z4])], 0),
             'O-4': (four, [ci.stage_r([(a, 'Z')]), ci.stage_m([z4])], 1)}
    out = {}
    for k, (init, stages, want) in cases.items():
        viol = resource_violations(init, stages, centres)
        comp = compile_gate_stages(ci.Code(f'occ-{k}', tuple(init), (), None, None), stages, centres)['violations']
        n_live = sum(1 for v in viol if v['kind'] == 'ancilla_is_live_data')
        out[k] = {'violations': viol, 'compile_equal': comp == viol, 'n_ancilla_is_live_data': n_live,
                  'ok': comp == viol and n_live == want and len(viol) == want}
    out['ok'] = all(v['ok'] for v in out.values())
    return out


def _ancilla_on_data_check(p: tuple) -> dict[str, Any]:
    code = ci.Code('anc-on-data', tuple(q for q, _ in p), (), None, None)
    stages = [ci.stage_m([p])]
    centres = {p: p[0][0]}                     # ancilla placed on a live data qubit
    try:
        gate = compile_gate_stages(code, stages, centres)
        bad = bool(gate['violations'])
    except (ValueError, ci.ToolError):
        bad = True
    return {'ok': not bad, 'violations_detected': bad}


# ── superdense dependency-closure extraction (W_c tiles) ──────────────────

@functools.lru_cache(maxsize=None)
def code3_round_chunk(dcolor: int, c: int):
    from cultiv._construction._escape_stage import make_hybrid_code_round_chunk, make_post_escape_matchable_code
    qt = lambda q: geo.corner_linear(c, q)
    code3 = make_post_escape_matchable_code(dcolor=dcolor, dsurface=pc.pp.DSURFACE).with_transformed_coords(qt)
    return make_hybrid_code_round_chunk(code=code3, obs_basis='Y', qubit_transform=qt)


def _record_qubits(circ: stim.Circuit) -> list[int]:
    out = []
    for inst in circ.flattened():
        if inst.name in ('M', 'MX', 'MY', 'MR', 'MRX', 'MRY'):
            out += [t.value for t in inst.targets_copy()]
        elif inst.name == 'MPP':
            for g in cert._mpp_groups(inst):
                out.append(g[0][0])
    return out


_RESET_BASIS = {'R': 'Z', 'RX': 'X', 'RY': 'Y'}
_MEASURE_BASIS = {'M': 'Z', 'MX': 'X', 'MY': 'Y', 'MR': 'Z', 'MRX': 'X', 'MRY': 'Y'}
_ANNOTATIONS = ('DETECTOR', 'OBSERVABLE_INCLUDE', 'QUBIT_COORDS', 'SHIFT_COORDS', 'TICK')


def _circuit_units(circ: stim.Circuit) -> list[tuple[int, str, tuple, int | None]]:
    """(line, gate, targets, record) per gate pair / single target / MPP product, in circuit order."""
    units: list[tuple[int, str, tuple, int | None]] = []
    k = 0
    for li, inst in enumerate(circ.flattened()):
        name = inst.name
        if name in _ANNOTATIONS:
            continue
        gd = stim.gate_data(name)
        ts = inst.targets_copy()
        if name == 'MPP':
            for g in cert._mpp_groups(inst):
                units.append((li, name, tuple(g), k))
                k += 1
        elif gd.is_two_qubit_gate:
            units += [(li, name, (a.value, b.value), None) for a, b in zip(ts[::2], ts[1::2])]
        elif name in _MEASURE_BASIS:
            for t in ts:
                units.append((li, name, (t.value,), k))
                k += 1
        elif name in _RESET_BASIS or gd.is_unitary:
            units += [(li, name, (t.value,), None) for t in ts]
        else:
            raise ci.ToolError(f'closure extraction: unsupported instruction {name}')
    return units


def _unit_observable(unit: tuple, nq: int) -> stim.PauliString:
    obs = stim.PauliString(nq)
    if unit[1] == 'MPP':
        for q, b in unit[2]:
            obs[q] = b
    else:
        obs[unit[2][0]] = _MEASURE_BASIS[unit[1]]
    return obs


def _backward_dependencies(units: Sequence[tuple], nq: int, inp: stim.PauliString, outp: stim.PauliString,
                           ms: Iterable[int]) -> tuple[set[int], set[int]]:
    """Units acting nontrivially on a flow's Pauli in a backward pass through the circuit, and the
    qubits it touches.  From the output: a record of the flow multiplies its observable in, any other
    measurement must commute, a reset absorbs its own basis (anything else is an error) and a unitary
    is conjugated when the Pauli has support on it; the pass must end at the input (up to sign)."""
    p = outp.copy()
    p.sign = 1
    msset = set(ms)
    need: set[int] = set()
    touched: set[int] = set()

    def reset(i: int, q: int, b: str) -> None:
        nonlocal p
        if p[q]:
            if 'IXYZ'[p[q]] != b:
                raise ci.ToolError(f'closure extraction: unit {i} resets a qubit carrying a foreign Pauli')
            p[q] = 0
            need.add(i)
            touched.add(q)

    for i in range(len(units) - 1, -1, -1):
        li, name, tg, k = units[i]
        if name in _RESET_BASIS:
            reset(i, tg[0], _RESET_BASIS[name])
            continue
        if k is not None:
            if name in ('MR', 'MRX', 'MRY'):
                reset(i, tg[0], _MEASURE_BASIS[name])
            obs = _unit_observable(units[i], nq)
            if not p.commutes(obs):
                raise ci.ToolError(f'closure extraction: unit {i} anticommutes with the flow Pauli')
            if k in msset:
                p = p * obs
                p.sign = 1
                need.add(i)
                touched.update(q for q in range(nq) if obs[q])
            continue
        if any(p[q] for q in tg):
            c = stim.Circuit()
            c.append(name, list(tg))
            p = p.before(c)
            p.sign = 1
            need.add(i)
            touched.update(tg)
    want = inp.copy()
    want.sign = 1
    if p != want:
        raise ci.ToolError('closure extraction: backward pass does not end at the flow input')
    return need, touched


def _flow_paulis(chunk, f, nq: int) -> tuple[stim.PauliString, stim.PauliString]:
    inp, outp = stim.PauliString(nq), stim.PauliString(nq)
    for q, b in f.start.qubits.items():
        inp[chunk.q2i[q]] = b
    for q, b in f.end.qubits.items():
        outp[chunk.q2i[q]] = b
    return inp, outp


def extract_closure(chunk, flow, *, drop_one: bool = False) -> dict[str, Any]:
    """Complete dependency closure of the superdense pair of one tile flow of a gen round chunk.

    Pair: the ancillas producing ``flow``'s records, closed under ancilla-ancilla gates.  Closure
    flows: every non-observable chunk flow using a record of the pair.  Dependencies: for each closure
    flow, the operations of the actual chunk circuit acting nontrivially on its Pauli in a backward
    pass (``_backward_dependencies``; this follows the flow beyond the pair when it passes through
    other ancillas).  The sub-circuit keeps exactly those operations plus every reset and measurement
    of a touched qubit, in the original order.  Every closure flow must hold with the sign the full
    chunk realises and its sign-flipped version must fail.  ``drop_one`` removes the first kept
    two-qubit gate (negative control)."""
    circ: stim.Circuit = chunk.circuit
    nq = circ.num_qubits
    data = set()
    for f in chunk.flows:
        for q in list(f.start.qubits) + list(f.end.qubits):
            data.add(chunk.q2i[q])
    recq = _record_qubits(circ)
    pair = {recq[m] for m in flow.measurement_indices}
    units = _circuit_units(circ)
    changed = True
    while changed:
        changed = False
        for _, _, tg, k in units:
            if len(tg) == 2 and k is None:
                a, b = tg
                for x, y in ((a, b), (b, a)):
                    if x in pair and y not in data and y not in pair:
                        pair.add(y)
                        changed = True
    closure_flows = [f for f in chunk.flows if f.obs_key is None and f.measurement_indices
                     and any(recq[m] in pair for m in f.measurement_indices)]
    need: set[int] = set()
    touched: set[int] = set()
    signed = []
    for f in closure_flows:
        inp, outp = _flow_paulis(chunk, f, nq)
        ms = list(f.measurement_indices)
        if circ.has_flow(stim.Flow(input=inp, output=outp, measurements=ms), unsigned=False):
            sgn_out = outp
        elif circ.has_flow(stim.Flow(input=inp, output=-outp, measurements=ms), unsigned=False):
            sgn_out = -outp
        else:
            raise ci.ToolError(f'closure extraction: chunk flow {f} fails signed has_flow for both signs')
        if f.sign is not None and (sgn_out == -outp) != bool(f.sign):
            raise ci.ToolError(f'closure extraction: chunk flow {f} sign differs from its declaration')
        nd, tq = _backward_dependencies(units, nq, inp, outp, ms)
        need |= nd
        touched |= tq
        signed.append((inp, sgn_out, ms))
    unit_qubits = lambda u: [q for q, _ in u[2]] if u[1] == 'MPP' else list(u[2])
    keep = set(need) | {i for i, u in enumerate(units) if (u[1] in _RESET_BASIS or u[3] is not None)
                        and any(q in touched for q in unit_qubits(u))}
    dropped = None
    if drop_one:
        dropped = next((i for i in sorted(keep) if len(units[i][2]) == 2 and units[i][3] is None), None)
        keep.discard(dropped)
    sub = stim.Circuit()
    rec_map: dict[int, int] = {}
    last_line = None
    for i in sorted(keep):
        li, name, tg, k = units[i]
        if last_line is not None and li != last_line:
            sub.append('TICK')
        last_line = li
        if name == 'MPP':
            pts = []
            for q, b in tg:
                if pts:
                    pts.append(stim.target_combiner())
                pts.append({'X': stim.target_x, 'Y': stim.target_y, 'Z': stim.target_z}[b](q))
            sub.append('MPP', pts)
        else:
            sub.append(name, list(tg))
        if k is not None:
            rec_map[k] = len(rec_map)
    ok = bool(signed)
    flipped_rejected = True
    for inp, sgn_out, ms in signed:
        if any(m not in rec_map for m in ms):
            ok = False
            continue
        mm = [rec_map[m] for m in ms]
        ok &= bool(sub.has_flow(stim.Flow(input=inp, output=sgn_out, measurements=mm), unsigned=False))
        flipped_rejected &= not sub.has_flow(stim.Flow(input=inp, output=-sgn_out, measurements=mm), unsigned=False)
    anc = touched - data
    return {'n_pair_ancillas': len(pair), 'n_ancillas': len(anc), 'n_ancillas_beyond_pair': len(anc - pair),
            'n_two_qubit_gates': sum(1 for i in keep if len(units[i][2]) == 2 and units[i][3] is None),
            'n_ops': len(keep), 'n_tile_flows_in_closure': len(signed),
            'flows_reproduced': ok and flipped_rejected and bool(signed), 'signed': True,
            'dropped_a_gate': dropped is not None}


def superdense_extraction_check(dcolor: int, c: int) -> dict[str, Any]:
    """Every superdense tile flow of the code3 round chunk: closure extraction with signed flows and a
    missing-dependent-gate negative per closure (plan-12 R14: all pairs and closures)."""
    ch = code3_round_chunk(dcolor, c)
    sd = [f for f in ch.flows if f.obs_key is None and f.measurement_indices
          and any('superdense' in x for x in f.flags)]
    if not sd:
        return {'status': 'no_superdense_flow', 'ok': False}
    rows = []
    for f in sd:
        try:
            pos = extract_closure(ch, f)
            neg = extract_closure(ch, f, drop_one=True)
        except ci.ToolError as ex:
            rows.append({'status': 'tool_failure', 'reason': str(ex)[:300], 'positive': False, 'negative_rejected': False})
            continue
        rows.append({'positive': pos['flows_reproduced'], 'negative_rejected': not neg['flows_reproduced'],
                     **{k: pos[k] for k in ('n_pair_ancillas', 'n_ancillas', 'n_ancillas_beyond_pair',
                                            'n_two_qubit_gates', 'n_tile_flows_in_closure')}})
    return {'n_superdense_flows': len(sd), 'closures_checked': len(rows),
            'all_positive': all(r['positive'] for r in rows), 'all_negative_rejected': all(r['negative_rejected'] for r in rows),
            'closures': rows, 'ok': len(rows) == len(sd) and all(r['positive'] and r['negative_rejected'] for r in rows)}


# ── R15 Escape junction ───────────────────────────────────────────────────

def _flow_to_extra_coords(flow) -> list[float]:
    from cultiv._construction._integration import flow_to_extra_coords
    return flow_to_extra_coords(flow)


@functools.lru_cache(maxsize=None)
def escape_body(dcolor: int, c: int) -> dict[str, Any]:
    import gen
    from cultiv._construction._escape_stage import make_color_code_to_big_matchable_code_escape_chunks
    qt = lambda q: geo.corner_linear(c, q)
    chunks = make_color_code_to_big_matchable_code_escape_chunks(
        dcolor=dcolor, dsurface=pc.pp.DSURFACE, basis='Y', r_growing=dcolor, r_end=5, qubit_transform=qt)
    comp = gen.ChunkCompiler(flow_to_extra_coords_func=_flow_to_extra_coords)
    comp.append(chunks[0].mpp_init_chunk())
    harness = {'measurements': comp.num_measurements, 'instructions': len(comp.circuit)}
    for ch in chunks:
        comp.append(ch)
    ctrl = comp.copy()
    ctrl.append(chunks[-1].mpp_end_chunk())
    ref = gen.compile_chunks_into_circuit(chunks, add_mpp_boundaries=True, flow_to_extra_coords_func=_flow_to_extra_coords)
    positive = str(ctrl.finish_circuit()) == str(ref)
    return {'chunks': chunks, 'compiler': comp, 'harness': harness, 'positive_control_identical': positive,
            'body_measurements': comp.num_measurements - harness['measurements']}


def escape_output_record(dcolor: int, c: int) -> dict[str, Any]:
    """R2 (plan-12): the actual output of the Y-production Escape body B on Q0 = data(W_c).

    Harness (noiseless, own): reference qubit R, MPP of every code1a tile and X_R X_cc, Z_R Z_cc
    (colour-code logicals, obs_location='all'); then the body instructions of ``escape_body`` after
    its own harness.  Extraction by ``cert.output_extraction`` (TableauSimulator, 2 seeds).  For every
    extra generator of S_act over S_tile: the body records fixing its value (independent solver on
    the harness-free code1-prefix circuit) and whether the final chunk alone prepares it
    (``remeasured_in_final_chunk``)."""
    from cultiv._construction._color_code import make_color_code
    body = escape_body(dcolor, c)
    comp = body['compiler']
    q2i = dict(comp.q2i)
    n = len(q2i) + 1
    r = n - 1
    qt = lambda q: geo.corner_linear(c, q)
    code1 = make_color_code(dcolor, obs_location='all').with_transformed_coords(qt)
    obs_x, obs_z = code1.logicals[0]

    def ps_c(pm, extra: str | None = None) -> stim.PauliString:
        out = stim.PauliString(n)
        for q, b in pm.qubits.items():
            out[q2i[q]] = b
        if extra:
            out[r] = extra
        return out

    def mpp(circ: stim.Circuit, ps: stim.PauliString) -> None:
        tg = []
        for i in range(n):
            if ps[i]:
                if tg:
                    tg.append(stim.target_combiner())
                tg.append({1: stim.target_x, 2: stim.target_y, 3: stim.target_z}[ps[i]](i))
        circ.append('MPP', tg)
        circ.append('TICK')

    harness = stim.Circuit()
    tile_ps = [ps_c(t.to_data_pauli_string()) for t in code1.tiles if t.to_data_pauli_string().qubits]
    for t in tile_ps:
        mpp(harness, t)
    mpp(harness, ps_c(obs_x, 'X'))
    mpp(harness, ps_c(obs_z, 'Z'))
    body_c = stim.Circuit()
    for inst in list(comp.circuit)[body['harness']['instructions']:]:
        if not isinstance(inst, stim.CircuitRepeatBlock) and inst.name in (
                'DETECTOR', 'OBSERVABLE_INCLUDE', 'QUBIT_COORDS', 'SHIFT_COORDS'):
            continue
        body_c.append(inst)
    w = pc.winner_code(dcolor, c)
    names: list[Any] = [None] * n
    for z, i in q2i.items():
        names[i] = _to_key(c, z)
    names[r] = cert.REF
    missing = [k for k in w.data if _to_complex(c, k) not in q2i]
    if missing:
        raise ci.ToolError(f'W_c data outside the Escape body: {missing[:3]}')
    idx = {k: q2i[_to_complex(c, k)] for k in w.data}

    def ps_k(p: tuple) -> stim.PauliString:
        out = stim.PauliString(n)
        for q, b in p:
            out[idx[q]] = b
        return out

    rec = cert.output_extraction(harness + body_c, n, [idx[k] for k in w.data], r, [ps_k(t.pauli) for t in w.tiles],
                                 ps_k(w.logical_x), ps_k(w.logical_z), names=names)
    extra = rec.pop('_extra')
    rows = []
    if extra:
        prefix = stim.Circuit()
        for t in tile_ps:
            mpp(prefix, t)
        bn = split_measurements(prefix + body_c)
        m1 = len(tile_ps)
        last = code3_last_chunk(dcolor, c)
        for v in extra:
            ps = stim.PauliString(n)
            for i, b in cert._sym_items(v, n):
                ps[i] = b
            sol = _solve_ps(bn, stim.PauliString(n), ps)
            rows.append({'pauli': [[ci.qj(names[i]), b] for i, b in cert._sym_items(v, n)],
                         'body_records': None if sol is None else [m - m1 for m in sol if m >= m1],
                         'input_tile_records': None if sol is None else [m for m in sol if m < m1],
                         'remeasured_in_final_chunk': last(ps, q2i)})
    rec['c']['extra_generator_records'] = rows
    rec.update(dcolor=dcolor, corner=c, k_tile=rec['c']['k_tile'],
               harness={'tiles': len(tile_ps), 'reference_pairs': 2, 'body_instructions': len(body_c),
                        'body_measurements': body_c.num_measurements})
    rec['contract_evaluable'] = rec['k_tile'] == 1 and rec['S_act_equals_S_tile']
    rec['input_contract'] = 'satisfied' if rec['contract_evaluable'] else 'violated'
    return rec


def code3_last_chunk(dcolor: int, c: int):
    """Predicate: does the final Escape round chunk alone (the body of a final ChunkLoop) prepare the
    Pauli (flow 1 -> P with its records)?"""
    ch = escape_body(dcolor, c)['chunks'][-1]
    while not hasattr(ch, 'circuit'):
        ch = ch.chunks[-1]
    circ = split_measurements(ch.circuit)
    nq = max(circ.num_qubits, max(ch.q2i.values(), default=-1) + 1)
    i2q = None

    def test(ps: stim.PauliString, q2i_body: dict) -> bool:
        nonlocal i2q
        if i2q is None:
            i2q = {i: q for q, i in q2i_body.items()}
        out = stim.PauliString(nq)
        for i in range(len(ps)):
            if ps[i]:
                q = i2q.get(i)
                if q is None or q not in ch.q2i:
                    return False
                out[ch.q2i[q]] = ps[i]
        return _solve_ps(circ, stim.PauliString(nq), out) is not None

    return test


def _to_key(c: int, q: complex) -> tuple:
    return pc.key(geo.canon(q + geo.corner_tip(c, pc.pp.DSURFACE)))


def _to_complex(c: int, k: tuple) -> complex:
    return geo.canon(geo.physical(k[0], k[1]) - geo.corner_tip(c, pc.pp.DSURFACE))


def _absolute_obs_records(circ: stim.Circuit) -> dict[int, set]:
    out: dict[int, set] = {}
    n = 0
    for inst in circ.flattened():
        if inst.name == 'OBSERVABLE_INCLUDE':
            k = int(inst.gate_args_copy()[0])
            for t in inst.targets_copy():
                out.setdefault(k, set()).symmetric_difference_update({n + t.value})
        else:
            n += inst.num_measurements
    return out


def build_junction(dcolor: int, env: str, c: int, stages: Sequence[dict[str, Any]], c_out: ci.Code,
                   centres: dict[tuple, Any], *, variant: str | None = None,
                   inject: list[tuple] | None = None) -> dict[str, Any]:
    """B (compiled Escape with harness) + N (gate-level stages) + end harness (2 P* rounds, Y MPP)."""
    body = escape_body(dcolor, c)
    comp = body['compiler'].copy()
    circ = comp.circuit.copy()
    q2i = dict(comp.q2i)
    n_b = comp.num_measurements
    tile_flows = {}
    obs_flows = {}
    for key, flow in comp.open_flows.items():
        if flow == 'discard':
            continue
        if flow.obs_key is None:
            tile_flows[key] = flow
        else:
            obs_flows[flow.obs_key] = flow
    w = pc.winner_code(dcolor, c)
    anc_all = set(centres[p] for st in stages if st['type'] == 'M' for p in st['paulis'] if len(p) > 1)
    keys = set(w.data) | cert.stage_qubits(stages) | anc_all | set(c_out.data)
    keys |= {centres[t.pauli] for t in c_out.tiles if t.pauli in centres}
    for k in sorted(keys, key=str):
        z = _to_complex(c, k)
        if z not in q2i:
            q2i[z] = len(q2i)
    idx = {k: q2i[_to_complex(c, k)] for k in keys}
    st = cert.CssState(cert._qubit_order(keys, [cert.REF]), protected=[cert.REF])
    st.n_rec = n_b
    a_records = set()
    for key, flow in tile_flows.items():
        p = ci.pauli((_to_key(c, q), b) for q, b in flow.end.qubits.items())
        b = ci.p_basis(p)
        if b not in 'XZ':
            raise ci.ToolError('non-CSS open tile flow')
        recs = 0
        ms = list(flow.measurement_indices)
        if variant == 'offset':
            ms = [m - 1 for m in ms]
        if variant == 'drop_record' and len(a_records) == 0 and ms:
            ms = ms[1:]
        for m in ms:
            recs ^= 1 << m
            a_records.add(m)
        _, mask = st.pmask(p)
        st._add_gen(b, mask, recs)
    (obs_key, yflow), = obs_flows.items()
    y_end = ci.pauli((_to_key(c, q), b) for q, b in yflow.end.qubits.items())
    lx = ci.pauli((q, 'X') for q, b in y_end if b in 'XY')
    lz = ci.pauli((q, 'Z') for q, b in y_end if b in 'ZY')
    st._add_gen('X', st.pmask(cert.ref_pauli('X', lx))[1], 0, tile=False)
    st._add_gen('Z', st.pmask(cert.ref_pauli('Z', lz))[1], 0, tile=False)
    circ.append('TICK')
    boundary_tick = sum(1 for inst in circ.flattened() if inst.name == 'TICK')
    if inject:
        for k, b in inject:
            circ.append(f'{b}_ERROR', [idx[k]], 1.0)
    if variant == 'reinit':
        # negative control: the adapter re-initialises the input instead of continuing from the actual
        # Escape state (the detector construction still assumes the a records)
        circ.append('R', [idx[q] for q in sorted(w.data)])
    detectors = []

    def det(info):
        if info['kind'] == 'deterministic' and not info['protected']:
            recs = info['relation'] ^ (1 << info['record'])
            circ.append('DETECTOR', [stim.target_rec(r - st.n_rec) for r in cert._bits(recs)], [0, 0, 0])
            detectors.append(recs)

    for stg in stages:
        if stg['type'] == 'R':
            for q, b in stg['resets']:
                circ.append({'X': 'RX', 'Z': 'R'}[b], [idx[q]])
                st.reset(q, b)
            circ.append('TICK')
            continue
        for p in stg['paulis']:
            if len(p) == 1:
                q, b = p[0]
                circ.append({'X': 'MX', 'Z': 'M'}[b], [idx[q]])
                det(st.single_measure(q, b))
            else:
                append_primitive(circ, idx, p, centres[p])
                det(st.measure(p))
            circ.append('TICK')
    n_n = st.n_rec
    # logical frames of N, taken before the end harness (the harness rounds would replace generators)
    relx = st.relation('X', st.pmask(cert.ref_pauli('X', c_out.logical_x))[1])
    relz = st.relation('Z', st.pmask(cert.ref_pauli('Z', c_out.logical_z))[1])
    # end harness: two noiseless P* rounds and the Y readout
    sp_idx = idx
    for r in range(2):
        for p in cert._tile_paulis(c_out):
            circ.append('MPP', [x for k2, (q, b) in enumerate(p) for x in
                                ([stim.target_combiner()] if k2 else []) + [{'X': stim.target_x, 'Z': stim.target_z}[b](sp_idx[q])]])
            det(st.measure(p))
        circ.append('TICK')
    out: dict[str, Any] = {'n_body_measurements': n_b - body['harness']['measurements'],
                           'n_harness_measurements': body['harness']['measurements'], 'n_normalisation': n_n - n_b,
                           'n_detectors_N': len(detectors), 'a_records': len(a_records),
                           'positive_control_identical': body['positive_control_identical'],
                           'boundary_tick': boundary_tick, 'logical_lost': relx is None or relz is None}
    if relx is None or relz is None:
        out['circuit'] = circ
        return out
    yout = []
    xs = {q for q, _ in c_out.logical_x}
    zs = {q for q, _ in c_out.logical_z}
    for q in sorted(xs | zs, key=str):
        yout.append((q, 'Y' if q in xs and q in zs else ('X' if q in xs else 'Z')))
    circ.append('MPP', [x for k2, (q, b) in enumerate(yout) for x in
                        ([stim.target_combiner()] if k2 else []) + [{'X': stim.target_x, 'Y': stim.target_y,
                                                                      'Z': stim.target_z}[b](sp_idx[q])]])
    total = st.n_rec + 1
    frame = relx[0] ^ relz[0] ^ (1 << st.n_rec)
    frame ^= sum(1 << m for m in yflow.measurement_indices)
    obs_index = comp.o2i[obs_key]
    circ.append('OBSERVABLE_INCLUDE', [stim.target_rec(r - total) for r in cert._bits(frame)], obs_index)
    out.update(circuit=circ, frame_N_X=len(cert._bits(relx[0])), frame_N_Z=len(cert._bits(relz[0])),
               obs_index=obs_index, frame_bits=frame, total_measurements=total, q2i=q2i, idx=idx,
               detectors=detectors, lx_in=lx, lz_in=lz)
    return out


def junction_checks(dcolor: int, env: str, c: int, stages: Sequence[dict[str, Any]], c_out: ci.Code,
                    centres: dict[tuple, Any], classification: str = 'identity') -> dict[str, Any]:
    """Determinism, error continuity and negatives of the junction (R15).  Applicable only to an
    identity window (the path's own R4 classification): otherwise ``not_applicable:R4:<classification>``;
    an identity window whose junction loses the logical is a tool failure."""
    if classification != 'identity':
        return {'status': 'not_applicable', 'reason': f'R4:{classification}'}
    res: dict[str, Any] = {}
    j = build_junction(dcolor, env, c, stages, c_out, centres)
    res['positive_control_identical'] = j['positive_control_identical']
    res['counts'] = {k: j[k] for k in ('n_body_measurements', 'n_harness_measurements', 'n_normalisation',
                                        'n_detectors_N', 'a_records')}
    if j['logical_lost']:
        res['ok'] = False
        res['status'] = 'tool_failure'
        res['reason'] = 'identity window but the junction loses the logical in N'
        return res
    circ: stim.Circuit = j['circuit']
    res['dem_deterministic'] = _dem_ok(circ)
    res['noiseless_samples_zero'] = _zero_events(circ, seeds=(0, 1))
    # error continuity: minimum W_c logical (opposite-type witness) at the B/N boundary
    w = pc.winner_code(dcolor, c)
    d = ci.code_distances(w, brute=False, stim_cross=False)
    cont = {}
    for lt in 'XZ':
        wit = [ci.qk(q) for q in d[lt]['witness']]
        jj = build_junction(dcolor, env, c, stages, c_out, centres, inject=[(q, lt) for q in wit])
        ev, ob = _events(jj['circuit'])
        cont[f'logical_{lt}_weight_{len(wit)}'] = {'detectors_fired': len(ev), 'observable_flipped': bool(ob)}
    q1 = sorted(w.data)[len(w.data) // 3]
    jj = build_junction(dcolor, env, c, stages, c_out, centres, inject=[(q1, 'X')])
    ev, ob = _events(jj['circuit'])
    cont['syndrome_X_single'] = {'detectors_fired': len(ev), 'observable_flipped': bool(ob)}
    res['error_continuity'] = cont
    cont_ok = (all(v['detectors_fired'] == 0 and v['observable_flipped'] for k, v in cont.items() if k.startswith('logical'))
               and cont['syndrome_X_single']['detectors_fired'] > 0)
    neg = {}
    for variant in ('offset', 'drop_record', 'reinit'):
        jn = build_junction(dcolor, env, c, stages, c_out, centres, variant=variant)
        if jn.get('logical_lost'):
            neg[variant] = {'rejected': True, 'by': 'logical_lost'}
            continue
        ok = _dem_ok(jn['circuit'])
        neg[variant] = {'rejected': not ok, 'by': 'non-deterministic detector/observable' if not ok else None}
    res['negatives'] = neg
    res['ok'] = (res['positive_control_identical'] and res['dem_deterministic'] and res['noiseless_samples_zero']
                 and cont_ok and all(v['rejected'] for v in neg.values()))
    return res


def junction_flows(dcolor: int, env: str, c: int, stages: Sequence[dict[str, Any]], c_out: ci.Code,
                   centres: dict[tuple, Any], classification: str = 'identity') -> dict[str, Any]:
    """X/Z/Y preservation on the harness-free B||N (independent solver + signed has_flow) and the
    cumulative compiler Y frame F_Y(B) ⊕ F_X(N) ⊕ F_Z(N) versus the solver's Y frame (identity windows
    only, as ``junction_checks``)."""
    from cultiv._construction._color_code import make_color_code
    if classification != 'identity':
        return {'status': 'not_applicable', 'reason': f'R4:{classification}'}
    body = escape_body(dcolor, c)
    j = build_junction(dcolor, env, c, stages, c_out, centres)
    if j.get('logical_lost'):
        return {'ok': False, 'status': 'tool_failure', 'reason': 'identity window but the junction loses the logical in N'}
    nh = body['harness']['measurements']
    hi = body['harness']['instructions']
    full: stim.Circuit = j['circuit']
    q2i = j['q2i']
    n = len(q2i)
    qt = lambda q: geo.corner_linear(c, q)
    code1 = make_color_code(dcolor, obs_location='all').with_transformed_coords(qt)
    obs_x, obs_z = code1.logicals[0]

    def ps_c(pm) -> stim.PauliString:
        out = stim.PauliString(n)
        for q, b in pm.qubits.items():
            out[q2i[q]] = b
        return out

    # input code tiles as records 0..m1-1 (no logical measurement), then the actual body and N
    bn = stim.Circuit()
    m1 = 0
    prefix_products: dict[frozenset, int] = {}
    for t in code1.tiles:
        pm = t.to_data_pauli_string()
        if not pm.qubits:
            continue
        tg = []
        for k2, (q, b) in enumerate(sorted(pm.qubits.items(), key=lambda x: (x[0].real, x[0].imag))):
            if k2:
                tg.append(stim.target_combiner())
            tg.append({'X': stim.target_x, 'Y': stim.target_y, 'Z': stim.target_z}[b](q2i[q]))
        bn.append('MPP', tg)
        bn.append('TICK')
        prefix_products[frozenset((q2i[q], b) for q, b in pm.qubits.items())] = m1
        m1 += 1
    # harness records -> products (tile records map to the prefix; the logical record is the input side)
    harness_products = []
    for inst in list(full)[:hi]:
        if not isinstance(inst, stim.CircuitRepeatBlock) and inst.name == 'MPP':
            for g in cert._mpp_groups(inst):
                harness_products.append(frozenset(g))
    ops = list(full)
    n_seen = 0
    n_body_end = j['total_measurements'] - 1 - 2 * len(c_out.tiles)   # before the end harness
    for k, inst in enumerate(ops):
        if k < hi:
            continue
        if isinstance(inst, stim.CircuitRepeatBlock):
            bn.append(inst)
            n_seen += inst.num_measurements
            continue
        if inst.name in ('DETECTOR', 'OBSERVABLE_INCLUDE', 'SHIFT_COORDS', 'QUBIT_COORDS'):
            continue
        if n_seen + nh >= n_body_end and inst.num_measurements:
            break
        bn.append(inst)
        n_seen += inst.num_measurements
    if bn.num_measurements != n_body_end - nh + m1:
        raise ci.ToolError(f'B||N extraction: {bn.num_measurements} records, expected {n_body_end - nh + m1}')
    bn = split_measurements(bn)
    shift = m1 - nh

    def ps_k(p: tuple) -> stim.PauliString:
        out = stim.PauliString(n)
        for q, b in p:
            out[j['idx'][q]] = b
        return out

    res: dict[str, Any] = {'n_records_BN': bn.num_measurements, 'n_qubits': n, 'input_tile_records': m1}
    frames = {}
    for name, li, lo in (('X', ps_c(obs_x), ps_k(c_out.logical_x)), ('Z', ps_c(obs_z), ps_k(c_out.logical_z))):
        sol = _solve_ps(bn, li, lo)
        row = {'solved': sol is not None}
        if sol is not None:
            row['has_flow'] = bool(bn.has_flow(stim.Flow(input=li, output=lo, measurements=sol), unsigned=False))
            row['has_flow_sign_flipped'] = bool(bn.has_flow(stim.Flow(input=li, output=-lo, measurements=sol),
                                                            unsigned=False))
            frames[name] = set(sol)
        res[name] = row
    if len(frames) == 2:
        yi = (ps_c(obs_x) * ps_c(obs_z)) * 1j
        yo = (ps_k(c_out.logical_x) * ps_k(c_out.logical_z)) * 1j
        fy = sorted(frames['X'] ^ frames['Z'])
        sgn = lambda recs, out: bool(bn.has_flow(stim.Flow(input=yi, output=out, measurements=sorted(recs)),
                                                 unsigned=False))
        res['Y'] = {'signed': sgn(fy, yo), 'sign_flipped_rejected': not sgn(fy, -yo)}
        # compiler-emitted OBSERVABLE_INCLUDE records of the body only (not the junction's own observable)
        emitted = _absolute_obs_records(body['compiler'].circuit).get(j['obs_index'], set())
        harness_part = {m for m in emitted if m < nh}

        def compiler_frame(remap: int = 0) -> tuple[set, int]:
            f = {m + shift for m in emitted if nh <= m < n_body_end}
            mapped, logical_side = set(), 0
            for m in harness_part:
                prod = harness_products[m] if m < len(harness_products) else None
                if prod is not None and prod in prefix_products:
                    mapped ^= {(prefix_products[prod] + remap) % m1}
                else:
                    logical_side += 1
            return f ^ mapped, logical_side

        f_y_b, logical_side = compiler_frame()
        res['harness_tile_records_mapped'] = len(harness_part) - logical_side
        res['harness_logical_records'] = logical_side
        nx = {m + shift for m in cert._bits(j['frame_bits']) if nh <= m < n_body_end}
        combined = f_y_b ^ nx
        res['Y']['compiler_cumulative_records'] = len(f_y_b)
        res['Y']['harness_records_excluded'] = len(harness_part)
        dets = _detector_space(full, nh, n_body_end, shift, harness_products, prefix_products)
        res['Y']['detectors_mapped'] = dets['n_mapped']
        res['Y']['detectors_skipped'] = dets['n_skipped']
        samples = _record_samples(bn)

        def delta_ok(frame: set) -> dict[str, Any]:
            delta = frame ^ set(fy)
            s_c = 1 if sgn(frame, yo) else (-1 if sgn(frame, -yo) else 0)
            par = {(sum(s[m] for m in delta) & 1) for s in samples}
            want = 0 if s_c == 1 else 1
            in_span = dets['basis'].reduce(sum(1 << m for m in delta))[0] == 0
            return {'delta_size': len(delta), 'in_detector_span': in_span, 'compiler_frame_sign': s_c,
                    'parities': sorted(par), 'parity_matches_sign': s_c != 0 and par == {want},
                    'ok': in_span and s_c != 0 and par == {want}}

        res['Y']['delta'] = delta_ok(combined)
        # negatives: constant sign flip, prep-record mis-mapping, out-of-span parity, emitted records dropped
        outside = next((m for m in range(bn.num_measurements)
                        if dets['basis'].reduce(sum(1 << x for x in (combined ^ set(fy) ^ {m})))[0]), None)
        neg = {'sign_flip': {'rejected': not sgn(fy, -yo)}}
        mis = delta_ok(compiler_frame(remap=1)[0] ^ nx) if m1 > 1 and res['harness_tile_records_mapped'] else None
        neg['prep_record_mismapping'] = {'rejected': mis is not None and not mis['ok']}
        oos = delta_ok(combined ^ {outside}) if outside is not None else None
        neg['out_of_span_parity'] = {'rejected': oos is not None and not oos['ok']}
        drop = delta_ok(combined - f_y_b) if f_y_b else None
        neg['emitted_records_dropped'] = {'rejected': drop is not None and not drop['ok']}
        res['Y']['negatives'] = neg
    res['ok'] = (all(res[k].get('has_flow') and not res[k].get('has_flow_sign_flipped') for k in 'XZ')
                 and res.get('Y', {}).get('signed', False) and res['Y']['sign_flipped_rejected']
                 and res['Y']['delta']['ok'] and all(v['rejected'] for v in res['Y']['negatives'].values()))
    return res


def _detector_space(full: stim.Circuit, nh: int, n_body_end: int, shift: int, harness_products: list,
                    prefix_products: dict) -> dict[str, Any]:
    """GF(2) span of the junction's DETECTOR record sets mapped to B||N record indices (harness tile
    records -> the code1 prefix records by product; detectors touching other harness or end-harness
    records are skipped)."""
    basis = ci.GF2Basis()
    n_seen = 0
    mapped = skipped = 0
    for inst in full.flattened():
        if inst.name == 'DETECTOR':
            v, bad = 0, False
            for t in inst.targets_copy():
                m = n_seen + t.value
                if nh <= m < n_body_end:
                    v ^= 1 << (m + shift)
                elif m < nh:
                    prod = harness_products[m] if m < len(harness_products) else None
                    if prod is not None and prod in prefix_products:
                        v ^= 1 << prefix_products[prod]
                    else:
                        bad = True
                else:
                    bad = True
            if bad:
                skipped += 1
            else:
                basis.add(v, 0)
                mapped += 1
        else:
            n_seen += inst.num_measurements
    return {'basis': basis, 'n_mapped': mapped, 'n_skipped': skipped}


def _record_samples(circ: stim.Circuit, seeds: Iterable[int] = (0, 1)) -> list:
    out = [list(circ.reference_sample())]
    for s in seeds:
        sim = stim.TableauSimulator(seed=s)
        sim.do_circuit(circ.without_noise())
        out.append(list(sim.current_measurement_record()))
    return out


def split_measurements(circ: stim.Circuit) -> stim.Circuit:
    """Equivalent circuit with every measurement product in its own instruction followed by a TICK
    (works around stim 1.14.0 ``flow_generators`` record indices on fused MPP instructions)."""
    out = stim.Circuit()
    for inst in circ.flattened():
        if inst.name == 'MPP':
            for g in cert._mpp_groups(inst):
                tg = []
                for k, (q, b) in enumerate(g):
                    if k:
                        tg.append(stim.target_combiner())
                    tg.append({'X': stim.target_x, 'Y': stim.target_y, 'Z': stim.target_z}[b](q))
                out.append('MPP', tg, inst.gate_args_copy())
                out.append('TICK')
        elif stim.gate_data(inst.name).produces_measurements and len(inst.targets_copy()) > 1:
            for t in inst.targets_copy():
                out.append(inst.name, [t], inst.gate_args_copy())
                out.append('TICK')
        else:
            out.append(inst)
    if out.num_measurements != circ.num_measurements:
        raise ci.ToolError('split_measurements changed the record count')
    return out


def _solve_ps(circ: stim.Circuit, inp: stim.PauliString, outp: stim.PauliString) -> list[int] | None:
    n = len(inp)
    nm = circ.num_measurements
    target = cert._ps_bits(inp, n) | (cert._ps_bits(outp, n) << (2 * n))
    basis: dict[int, tuple[int, int]] = {}
    for f in circ.flow_generators():
        i, o = f.input_copy(), f.output_copy()
        v = 0
        if len(i):
            v |= cert._ps_bits(i, n)
        if len(o):
            v |= cert._ps_bits(o, n) << (2 * n)
        ms = 0
        for m in f.measurements_copy():
            ms ^= 1 << (m if m >= 0 else nm + m)
        while v:
            p = v.bit_length() - 1
            row = basis.get(p)
            if row is None:
                basis[p] = (v, ms)
                break
            v ^= row[0]
            ms ^= row[1]
    v, ms = target, 0
    while v:
        row = basis.get(v.bit_length() - 1)
        if row is None:
            return None
        v ^= row[0]
        ms ^= row[1]
    return cert._bits(ms)


def _dem_ok(circ: stim.Circuit) -> bool:
    c2 = circ.copy()
    try:
        c2.detector_error_model(allow_gauge_detectors=False)
        return True
    except ValueError:
        return False


def _zero_events(circ: stim.Circuit, seeds: Iterable[int]) -> bool:
    for s in seeds:
        d, o = circ.compile_detector_sampler(seed=s).sample(2, separate_observables=True)
        if d.any() or o.any():
            return False
    return True


def _events(circ: stim.Circuit) -> tuple[list[int], bool]:
    d, o = circ.compile_detector_sampler(seed=0).sample(1, separate_observables=True)
    return [int(i) for i in d[0].nonzero()[0]], bool(o[0].any())
