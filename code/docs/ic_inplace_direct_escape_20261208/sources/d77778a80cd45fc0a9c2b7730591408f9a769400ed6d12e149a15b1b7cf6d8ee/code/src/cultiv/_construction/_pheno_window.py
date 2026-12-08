"""Phenomenological protection windows for the surface-finish task (plan-26 R4, section 5).

Model P2
--------
Every active data qubit receives ``X_ERROR(p)`` and ``Z_ERROR(p)`` in every slice (after a
preparation, after every reset stage, after every tile round except the last one of the body) and
every body measurement result is flipped with probability ``p`` (``MPP(p)``, ``M(p)``, ``MX(p)``).
Preparation and terminal harness measurements are noiseless.  P1 (static) is the same window with
``meas_noise = 0`` and no slices (the final code's static distance).

Window composition rule (user answer 14, 2026-11-05)
---------------------------------------------------
A window is ``[noiseless preparation harness(es)] + noisy body + [noiseless terminal harness]``.
Several preparations may occur at different times (the fixed neighbour at ``t = 0`` and the block at
``B_prep``); nothing is prepared or closed in the interior of a body.  The terminal harness of the
**test** circuit closes the code syndrome: every tile of every declared final code is measured
noiselessly and compared with its last noisy record (``endpoint='syndrome'``), then the reference
observables are measured.  This endpoint assumption ("the residual data syndrome is observed ideally
at the end; in production the subsequent maintenance rounds play that role") is declared in every
record (``endpoint_assumption``).  The alternative convention ``endpoint='logical'`` (reference MPPs
only) is reported alongside as information; it is never used for acceptance.  No terminal MPP of
either kind is part of a production circuit, a decoder input, an internal boundary, preparation
acceptance or any postselection.

Distances
---------
(a) graphlike DEM (every mechanism flips <= 2 detectors): ``stim.Circuit.shortest_graphlike_error``
    == own BFS (shortest odd-parity closed walk) -> ``exact``; the witness is re-injected.
(b) non-graphlike DEM: lower bound ``L`` = minimum weight of an odd-parity closed walk in the
    decomposed graph where every component of a mechanism decomposed into ``m`` graphlike parts has
    weight ``1/m`` (a mechanism set of size ``k`` undetected and flipping the observable gives a
    boundary-free odd-parity edge set of total weight exactly ``k``, so ``k >= L``; a mechanism whose
    decomposition still has a > 2 detector part makes ``L`` unavailable); upper bound ``U`` = the
    smallest *physically re-injected* witness among (i) the shortest graphlike error of the graphlike
    sub-DEM and (ii) ``search_for_undetectable_logical_errors`` (heuristic, bounded).
(c) tiny windows: exhaustive enumeration of mechanism subsets.
Status: ``exact`` (L == U, witness verified), ``certified_ge15`` (L >= required, no verified witness
below), ``failed`` (verified witness below required), ``unresolved`` otherwise.  Only ``exact`` with
value >= required and ``certified_ge15`` pass.  Re-injection replays the noiseless circuit with the
witness's Paulis as probability-1 errors before their slice TICK and the witness's measurement flips
as probability-1 flips of exactly those measurement instructions.
"""

from __future__ import annotations

import heapq
import itertools
import math
from typing import Any, Callable, Iterable, Sequence

import stim

from cultiv._construction import _common_interface as ci
from cultiv._construction import _packed_certification as cert

NOISE_P = 1e-3
REQUIRED_DISTANCE = 15
ENDPOINTS = ('syndrome', 'logical')
STATUSES = ('exact', 'certified_ge15', 'failed', 'unresolved')
ENDPOINT_ASSUMPTION = ('test harness only: every tile of every final code is measured noiselessly at the end and '
                       'compared with its last noisy record (ideal residual-syndrome observation; in production the '
                       'subsequent maintenance rounds play this role); never in production, decoder inputs, internal '
                       'boundaries, preparation acceptance or postselection')
SEARCH_LIMITS = {'dont_explore_edges_with_degree_above': 4, 'dont_explore_detection_event_sets_with_size_above': 4,
                 'dont_explore_edges_increasing_symptom_degree': False, 'canonicalize_circuit_errors': True}
EXHAUSTIVE_MAX_QUBITS = 8
EXHAUSTIVE_MAX_MECHANISMS = 20
REF_P = ('R', 'P')
REF_N = ('R', 'N')


class ToolMismatch(cert.ToolMismatch):
    pass


# ── program items ─────────────────────────────────────────────────────────

def prep(code: ci.Code, pairs: Sequence[tuple[Any, tuple, tuple]], label: str) -> dict[str, Any]:
    """Noiseless preparation: every tile of ``code`` then (X_ref X_L, Z_ref Z_L) for every pair."""
    return {'kind': 'prep', 'code': code, 'pairs': list(pairs), 'label': label}


def body(stages: Sequence[dict[str, Any]], label: str) -> dict[str, Any]:
    return {'kind': 'body', 'stages': list(stages), 'label': label}


def ref_pauli(ref: Any, b: str, logical: tuple) -> tuple:
    if ci.p_basis(logical) != b:
        raise ci.ToolError(f'logical is not pure {b}')
    return ((ref, b),) + tuple((q, b) for q, _ in logical)


def rounds_stages(code: ci.Code, n: int, *, tag: str = 'round') -> list[dict[str, Any]]:
    """``n`` explicit tile rounds of ``code`` (one M stage each, carrying 'round' and 'code')."""
    out = []
    for r in range(n):
        st = ci.stage_m(cert._tile_paulis(code))
        st['round'] = r
        st['code'] = code
        st['tag'] = tag
        out.append(st)
    return out


def steps_to_stages(steps: Sequence[dict[str, Any]], *, r_mid: int, r_end: int) -> list[dict[str, Any]]:
    return cert.scand_from_steps(steps, r_mid=r_mid, r_end=r_end)


def _qubit_order(qs: Iterable[Any], refs: Sequence[Any]) -> list[Any]:
    refs = list(refs)
    rest = sorted((q for q in set(qs) if q not in refs), key=lambda q: (str(type(q)), q))
    return rest + refs


# ── window builder ────────────────────────────────────────────────────────

def build_window(program: Sequence[dict[str, Any]], *, final_codes: Sequence[ci.Code],
                 terminal: Sequence[tuple[str, tuple]], noise: float | None = NOISE_P,
                 meas_noise: float | None = None, endpoint: str = 'syndrome',
                 inject: dict[int, list] | None = None, flip: Iterable[int] = (),
                 noise_slices: Iterable[int] | None = None,
                 probes: Sequence[tuple[tuple[int, int], str, tuple]] = ()) -> dict[str, Any]:
    """Build one phenomenological window.

    program: ``prep``/``body`` items in time order.  final_codes: codes whose tiles close the syndrome at
    the endpoint ('syndrome').  terminal: (label, Pauli) noiseless terminal observables (deterministic
    ones become OBSERVABLE_INCLUDE k in order).  meas_noise defaults to ``noise``.  inject: slice index ->
    [(qubit, 'X'|'Z')] probability-1 errors; flip: record indices flipped with probability 1 (noiseless
    tests).  probes: ((body index, stage index), label, Pauli) -> tracker relation after that stage.
    """
    if endpoint not in ENDPOINTS:
        raise ValueError(endpoint)
    meas_noise = noise if meas_noise is None else meas_noise
    refs: list[Any] = []
    qs: set = set()
    for item in program:
        if item['kind'] == 'prep':
            qs |= set(item['code'].data)
            for ref, lx, lz in item['pairs']:
                if ref not in refs:
                    refs.append(ref)
                qs |= ci.p_support(lx) | ci.p_support(lz)
        else:
            qs |= cert.stage_qubits(item['stages'])
    for code in final_codes:
        qs |= set(code.data)
    for _, p in terminal:
        qs |= {q for q, _ in p if q not in refs}
    order = _qubit_order(qs, refs)
    sp = cert.Space(order)
    st = cert.CssState(order, protected=refs)
    circ = stim.Circuit()
    for q in order:
        circ.append('QUBIT_COORDS', [sp.idx[q]], _coords(q))
    recmeta: list[dict[str, Any]] = []
    detectors: list[dict[str, Any]] = []
    observables: dict[int, int] = {}
    slices: list[dict[str, Any]] = []
    active: set = set()
    noise_set = None if noise_slices is None else set(noise_slices)
    flip_set = set(flip)
    inst_of_record: list[int] = []            # record -> instruction index in circ (one measurement per instr)
    boundaries: list[dict[str, Any]] = []
    probe_map = {k: (lbl, p) for k, lbl, p in probes}
    probe_out: dict[str, Any] = {}

    def meas(p: tuple, label: str, phase: str, p_flip: float | None) -> dict[str, Any]:
        j = st.n_rec
        args = []
        if j in flip_set:
            args = [1.0]
        elif p_flip:
            args = [p_flip]
        if len(p) == 1 and phase == 'body':
            q, b = p[0]
            circ.append({'X': 'MX', 'Z': 'M'}[b], [sp.idx[q]], args)
            info = st.single_measure(q, b)
            active.discard(q)
        else:
            circ.append('MPP', sp.targets(p), args)
            info = st.measure(p)
        inst_of_record.append(len(circ) - 1)
        recmeta.append({'record': j, 'label': label, 'phase': phase, 'pauli': p, 'kind': info['kind']})
        if info['kind'] == 'deterministic' and not info['protected'] and phase in ('body', 'end'):
            recs = info['relation'] ^ (1 << info['record'])
            circ.append('DETECTOR', [stim.target_rec(r - st.n_rec) for r in cert._bits(recs)],
                        [len(detectors), 0 if phase == 'body' else 1])
            detectors.append({'records': recs, 'label': label, 'phase': phase})
        return info

    def slice_(why: str, scope: Iterable[Any] | None = None) -> None:
        """One error slice on the active data qubits (restricted to ``scope`` when a stage declares a
        ``slice_scope`` -- the diagnostic D-code timing model; ``None`` = every active data qubit)."""
        k = len(slices)
        pool = active if scope is None else (active & set(scope))
        act = sorted(pool, key=lambda q: sp.idx[q])
        slices.append({'index': k, 'why': why, 'n_active': len(act), 'scoped': scope is not None})
        if noise and (noise_set is None or k in noise_set) and act:
            circ.append('X_ERROR', [sp.idx[q] for q in act], noise)
            circ.append('Z_ERROR', [sp.idx[q] for q in act], noise)
        if inject and k in inject:
            for q, b in inject[k]:
                circ.append(f'{b}_ERROR', [sp.idx[q]], 1.0)
        circ.append('TICK')

    n_body = 0
    for item in program:
        start_rec = st.n_rec
        if item['kind'] == 'prep':
            code = item['code']
            st.keep = {st.pmask(t.pauli)[1] for t in code.tiles}
            for i, p in enumerate(cert._tile_paulis(code)):
                meas(p, f"{item['label']}:tile{i}", 'prep', None)
            for ref, lx, lz in item['pairs']:
                meas(ref_pauli(ref, 'X', lx), f"{item['label']}:r_x", 'prep', None)
                meas(ref_pauli(ref, 'Z', lz), f"{item['label']}:r_z", 'prep', None)
            active |= set(code.data)
            boundaries.append({'label': item['label'], 'kind': 'prep', 'records': [start_rec, st.n_rec],
                               'slice_after': len(slices)})
            slice_(f"after preparation {item['label']}")
            continue
        stages = item['stages']
        for si, stg in enumerate(stages):
            if stg.get('code') is not None:
                st.keep = {st.pmask(t.pauli)[1] for t in stg['code'].tiles}
            # 'no_slice': the stage is part of a simultaneous production event whose single slice follows
            # the event's last stage (production timeline windows only)
            if stg['type'] == 'R':
                for q, b in stg['resets']:
                    circ.append({'X': 'RX', 'Z': 'R'}[b], [sp.idx[q]])
                    st.reset(q, b)
                    active.add(q)
                if not stg.get('no_slice'):
                    slice_(f"after reset stage {item['label']}:{si}")
            elif stg['type'] == 'M':
                for j, p in enumerate(stg['paulis']):
                    meas(p, f"{item['label']}:s{si}:{j}", 'body', meas_noise)
                is_last = (n_body == _last_body_index(program)) and si == len(stages) - 1
                if stg.get('round') is not None and not is_last and not stg.get('no_slice'):
                    slice_(f"after round {item['label']}:{si}", stg.get('slice_scope'))
            else:
                raise ci.ToolError('U stage in a CSS window')
            key = (n_body, si)
            if key in probe_map:
                lbl, p = probe_map[key]
                probe_out[lbl] = _relation_json(st, p)
        boundaries.append({'label': item['label'], 'kind': 'body', 'records': [start_rec, st.n_rec],
                           'slice_after': len(slices)})
        n_body += 1
    n_tau = st.n_rec
    tau_circuit = circ.copy()
    state_tau = st.copy()
    # terminal harness: syndrome closure of every final code, then the terminal observables whose record
    # relations are taken from the tau_B group (independent of the order of the terminal measurements)
    end_start = st.n_rec
    if endpoint == 'syndrome':
        for code in final_codes:
            for i, p in enumerate(cert._tile_paulis(code)):
                meas(p, f'end:{code.name}:{i}', 'end', None)
    end_end = st.n_rec
    term_rows = []
    for k, (label, p) in enumerate(terminal):
        b, m = state_tau.pmask(p)
        rel = state_tau.relation(b, m)
        j = st.n_rec
        circ.append('MPP', sp.targets(p))
        st.measure(p)
        inst_of_record.append(len(circ) - 1)
        recmeta.append({'record': j, 'label': f'final:{label}', 'phase': 'final', 'pauli': p,
                        'kind': 'deterministic' if rel is not None else 'random'})
        row: dict[str, Any] = {'label': label, 'pauli': ci.pj(p), 'record': j, 'kind': recmeta[-1]['kind']}
        if rel is not None:
            recs = rel[0] ^ (1 << j)
            circ.append('OBSERVABLE_INCLUDE', [stim.target_rec(r - st.n_rec) for r in cert._bits(recs)], k)
            observables[k] = recs
            row['records'] = cert._bits(recs)
        term_rows.append(row)
    return {'circuit': circ, 'space': sp, 'state': st, 'state_tau': state_tau, 'detectors': detectors, 'observables': observables,
            'terminal': term_rows, 'recmeta': recmeta, 'slices': slices, 'n_records': st.n_rec, 'n_tau': n_tau,
            'tau_circuit': tau_circuit, 'boundaries': boundaries, 'end_records': [end_start, end_end],
            'inst_of_record': inst_of_record, 'lost': list(st.lost), 'refs': refs, 'endpoint': endpoint,
            'noise': noise, 'meas_noise': meas_noise, 'probes': probe_out, 'final_codes': list(final_codes),
            'endpoint_assumption': ENDPOINT_ASSUMPTION if endpoint == 'syndrome' else 'reference MPPs only (information)',
            'n_end_detectors': sum(1 for d in detectors if d['phase'] == 'end'),
            'information_loss': any(r['kind'] != 'deterministic' for r in term_rows)}


def _last_body_index(program: Sequence[dict[str, Any]]) -> int:
    idx = -1
    k = 0
    for item in program:
        if item['kind'] == 'body':
            idx = k
            k += 1
    return idx


def _coords(q: Any) -> list[float]:
    if isinstance(q, tuple) and len(q) == 2 and all(isinstance(x, (int, float)) for x in q):
        return [float(q[0]), float(q[1])]
    if isinstance(q, tuple):
        return [-9.0, -9.0 - sum(ord(c) for c in ''.join(map(str, q))) % 7]
    return [float(q), 0.0]


def _relation_json(st: cert.CssState, p: tuple) -> dict[str, Any]:
    b, m = st.pmask(p)
    rel = st.relation(b, m)
    if rel is None:
        return {'in_group': False}
    return {'in_group': True, 'records': cert._bits(rel[0])}


def relation(built: dict[str, Any], p: tuple) -> dict[str, Any]:
    """Tracker relation of a (possibly reference-carrying) CSS Pauli at tau_B (before the terminal harness)."""
    return _relation_json(built['state_tau'], p)


# ── DEM helpers ───────────────────────────────────────────────────────────

def _dem(circ: stim.Circuit, *, decompose: bool) -> stim.DetectorErrorModel:
    return circ.detector_error_model(decompose_errors=decompose, ignore_decomposition_failures=decompose,
                                     allow_gauge_detectors=False)


def dem_errors(dem: stim.DetectorErrorModel) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    return cert._dem_errors(dem)


def decomposed_components(dem: stim.DetectorErrorModel) -> list[list[tuple[tuple[int, ...], tuple[int, ...]]]]:
    """Per error instruction: its decomposition components (separator-split) as (dets, obs) tuples."""
    out = []
    for inst in dem.flattened():
        if inst.type != 'error':
            continue
        comps: list[tuple[list[int], list[int]]] = [([], [])]
        for t in inst.targets_copy():
            if t.is_separator():
                comps.append(([], []))
            elif t.is_relative_detector_id():
                comps[-1][0].append(t.val)
            elif t.is_logical_observable_id():
                comps[-1][1].append(t.val)
        out.append([(tuple(sorted(d)), tuple(sorted(o))) for d, o in comps])
    return out


def lower_bound(dem_decomposed: stim.DetectorErrorModel, obs: int) -> dict[str, Any]:
    """Minimum weight of an odd-parity closed walk over the decomposed components (weights 1/m)."""
    comps = decomposed_components(dem_decomposed)
    n_det = dem_decomposed.num_detectors
    bnd = n_det
    adj: list[list[tuple[int, float, int]]] = [[] for _ in range(n_det + 1)]
    frac_nodes: set[int] = {bnd}
    hyper = 0
    for parts in comps:
        m = len(parts)
        for dets, ob in parts:
            if len(dets) > 2:
                hyper += 1
                continue
            par = 1 if obs in ob else 0
            w = 1.0 / m
            if not dets:
                if par:
                    return {'available': True, 'L': w, 'hyper_parts': hyper, 'reason': 'detector-free observable flip'}
                continue
            a, b = (list(dets) + [bnd])[:2]
            adj[a].append((b, w, par))
            if a != b:
                adj[b].append((a, w, par))
            if m > 1:
                frac_nodes.add(a)
                frac_nodes.add(b)
    if hyper:
        return {'available': False, 'L': None, 'hyper_parts': hyper, 'reason': 'undecomposable mechanism parts'}
    # graphlike-only cycles: every edge has weight 1 -> min odd cycle length via BFS from every node is
    # expensive; use Dijkstra from the fractional endpoints and the boundary, plus an integer BFS bound.
    best = math.inf
    for s in sorted(frac_nodes):
        best = min(best, _odd_walk(adj, s, best))
    # integer-weight cycles avoiding every fractional edge: shortest odd cycle in the unit-weight subgraph
    unit_adj: list[list[tuple[int, int, int]]] = [[] for _ in range(n_det + 1)]
    for a, lst in enumerate(adj):
        for b, w, par in lst:
            if w == 1.0 and a <= b:
                unit_adj[a].append((b, 0, par))
                if a != b:
                    unit_adj[b].append((a, 0, par))
    errs = [((a, b) if b != bnd else (a,), (obs,) if par else ()) for a, lst in enumerate(unit_adj) for b, _, par in lst if a <= b]
    ub, _ = cert.bfs_distance(errs, n_det, obs, all_starts=True) if errs else (None, None)
    if ub is not None:
        best = min(best, float(ub))
    if best == math.inf:
        return {'available': True, 'L': None, 'hyper_parts': 0, 'reason': 'no odd closed walk'}
    return {'available': True, 'L': best, 'hyper_parts': 0, 'n_fractional_sources': len(frac_nodes),
            'L_ceil': int(math.ceil(best - 1e-9))}


def _odd_walk(adj, s: int, cap: float) -> float:
    dist = {(s, 0): 0.0}
    heap = [(0.0, s, 0)]
    while heap:
        d, u, par = heapq.heappop(heap)
        if d > dist.get((u, par), math.inf) or d >= cap:
            continue
        if (u, par) == (s, 1):
            return d
        for v, w, p in adj[u]:
            nd = d + w
            key = (v, par ^ p)
            if nd < dist.get(key, math.inf):
                dist[key] = nd
                heapq.heappush(heap, (nd, v, par ^ p))
    return dist.get((s, 1), math.inf)


# ── witnesses / re-injection ──────────────────────────────────────────────

def explain(built: dict[str, Any], dem: stim.DetectorErrorModel, errs: Sequence[tuple[tuple[int, ...], tuple[int, ...]]]) -> list[dict[str, Any]]:
    """Physical mechanisms (Pauli at a slice tick, or a measurement flip) of DEM errors."""
    filt = stim.DetectorErrorModel()
    for dets, ob in errs:
        filt.append('error', [0.001], [stim.target_relative_detector_id(d) for d in dets]
                    + [stim.target_logical_observable_id(o) for o in ob])
    explained = built['circuit'].explain_detector_error_model_errors(dem_filter=filt, reduce_to_one_representative_error=True)
    sp = built['space']
    out = []
    for e in explained:
        loc = e.circuit_error_locations[0]
        paulis = []
        for t in loc.flipped_pauli_product:
            gt = t.gate_target
            b = 'X' if gt.is_x_target else ('Z' if gt.is_z_target else 'Y')
            paulis.append((sp.qubits[gt.value], b))
        fm = loc.flipped_measurement
        out.append({'tick': loc.tick_offset, 'paulis': paulis,
                    'flip': None if fm is None else int(fm.record_index)})
    return out


def witness_json(mechs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{'tick': m['tick'], 'paulis': [[*ci.qj(q), b] for q, b in m['paulis']], 'flip': m['flip']} for m in mechs]


def reinject(built: dict[str, Any], mechs: Sequence[dict[str, Any]]) -> stim.Circuit:
    """Noiseless replay with the mechanisms as probability-1 errors / measurement flips."""
    circ: stim.Circuit = built['circuit']
    sp = built['space']
    inject: dict[int, list] = {}
    flips: set[int] = set()
    for m in mechs:
        if m['flip'] is not None:
            flips.add(m['flip'])
        for q, b in m['paulis']:
            inject.setdefault(m['tick'], []).append((q, b))
    clean = stim.Circuit()
    tick = 0
    rec = 0
    for inst in circ.flattened():
        if inst.name in ('X_ERROR', 'Z_ERROR', 'Y_ERROR', 'DEPOLARIZE1', 'DEPOLARIZE2'):
            continue
        if inst.name == 'TICK':
            for q, b in inject.get(tick, []):
                clean.append(f'{b}_ERROR', [sp.idx[q]], 1.0)
            tick += 1
            clean.append(inst)
            continue
        if inst.name in ('MPP', 'M', 'MX'):
            # stim fuses consecutive measurements into one instruction: re-emit each product separately
            if inst.name == 'MPP':
                groups = []
                for g in cert._mpp_groups(inst):
                    tg = []
                    for k, (q, b) in enumerate(g):
                        if k:
                            tg.append(stim.target_combiner())
                        tg.append({'X': stim.target_x, 'Y': stim.target_y, 'Z': stim.target_z}[b](q))
                    groups.append(tg)
            else:
                groups = [[t] for t in inst.targets_copy()]
            for tg in groups:
                clean.append(inst.name, tg, [1.0] if rec in flips else [])
                rec += 1
            continue
        clean.append(inst)
    return clean


def response(circ: stim.Circuit, seed: int = 0) -> tuple[list[int], set[int]]:
    dets, obsv = circ.compile_detector_sampler(seed=seed).sample(2, separate_observables=True)
    if (dets[0] != dets[1]).any() or (obsv[0] != obsv[1]).any():
        raise ToolMismatch('probability-1 injection gave different samples')
    return [int(i) for i in dets[0].nonzero()[0]], {int(i) for i in obsv[0].nonzero()[0]}


def verify_witness(built: dict[str, Any], mechs: Sequence[dict[str, Any]], obs: int) -> dict[str, Any]:
    fired, flipped = response(reinject(built, mechs))
    return {'detectors_fired': fired, 'observables_flipped': sorted(flipped), 'verified': not fired and obs in flipped,
            'weight': len(mechs)}


def _search_upper(built: dict[str, Any], dem: stim.DetectorErrorModel, obs: int) -> dict[str, Any] | None:
    """Heuristic stim search on the circuit (labelled heuristic); only a re-injected result counts."""
    try:
        found = built['circuit'].search_for_undetectable_logical_errors(**SEARCH_LIMITS)
    except ValueError as ex:
        return {'status': 'search_limit', 'message': str(ex)[:200]}
    mechs = []
    sp = built['space']
    for e in found:
        loc = e.circuit_error_locations[0]
        paulis = [(sp.qubits[t.gate_target.value], 'X' if t.gate_target.is_x_target else ('Z' if t.gate_target.is_z_target else 'Y'))
                  for t in loc.flipped_pauli_product]
        fm = loc.flipped_measurement
        mechs.append({'tick': loc.tick_offset, 'paulis': paulis, 'flip': None if fm is None else int(fm.record_index)})
    ver = verify_witness(built, mechs, obs)
    return {'status': 'found', 'weight': len(mechs), 'verified': ver['verified'], 'mechanisms': witness_json(mechs),
            'response': ver, 'heuristic': True}


def window_distances(built: dict[str, Any], *, required: int = REQUIRED_DISTANCE, verify: bool = True,
                     search: bool = True) -> dict[str, Any]:
    """Per observable: status/value/L/U with verified witnesses (see module docstring)."""
    circ: stim.Circuit = built['circuit']
    try:
        dem = _dem(circ, decompose=False)
    except ValueError as ex:
        return {'status': 'tool_failure', 'reason': f'DEM: {str(ex)[:200]}'}
    errors = dem_errors(dem)
    n_det = dem.num_detectors
    graphlike = all(len(d) <= 2 for d, _ in errors)
    out: dict[str, Any] = {'n_detectors': n_det, 'n_mechanisms': len(errors), 'graphlike': graphlike,
                           'max_detectors_per_mechanism': max((len(d) for d, _ in errors), default=0),
                           'required': required, 'endpoint': built['endpoint'],
                           'endpoint_assumption': built['endpoint_assumption'], 'observables': {}}
    dem_dec = None
    for k in sorted(built['observables']):
        row: dict[str, Any] = {}
        if graphlike:
            f = cert._filter_dem(dem, k)
            try:
                sg = len(f.shortest_graphlike_error())
            except ValueError:
                sg = None
            bw, bks = cert.bfs_distance(errors, n_det, k, all_starts=False)
            if bw is None or sg is None or sg < bw:
                bw, bks = cert.bfs_distance(errors, n_det, k, all_starts=True)
            if sg != bw:
                raise ToolMismatch(f'obs {k}: stim shortest graphlike {sg} != BFS {bw}')
            if bw is None:
                row.update(status='unresolved', value=None, L=None, U=None, reason='no undetectable logical found')
            else:
                row.update(L=bw, U=bw, value=bw, method='graphlike_exact')
                if verify:
                    mechs = explain(built, dem, [errors[j] for j in bks])
                    ver = verify_witness(built, mechs, k)
                    if not ver['verified'] or ver['weight'] != bw:
                        raise ToolMismatch(f'obs {k}: witness failed re-injection: {ver}')
                    row['witness'] = witness_json(mechs)
                    row['witness_verified'] = True
                row['status'] = 'exact'
                row['passes'] = bw >= required
        else:
            if dem_dec is None:
                dem_dec = _dem(circ, decompose=True)
            lb = lower_bound(dem_dec, k)
            row['lower_bound'] = lb
            L = lb.get('L_ceil') if lb.get('available') and lb.get('L') is not None else None
            # upper bound candidates: graphlike sub-DEM shortest error, heuristic search
            cands = []
            sub = [e for e in errors if len(e[0]) <= 2]
            bw, bks = cert.bfs_distance(sub, n_det, k, all_starts=False)
            if bw is not None:
                mechs = explain(built, dem, [sub[j] for j in bks])
                ver = verify_witness(built, mechs, k)
                cands.append({'source': 'graphlike_subdem_bfs', 'weight': len(mechs), 'verified': ver['verified'],
                              'mechanisms': witness_json(mechs), 'response': ver})
            if search:
                s = _search_upper(built, dem, k)
                if s is not None and s.get('status') == 'found':
                    cands.append(dict(s, source='stim_search_heuristic'))
            verified = [c for c in cands if c.get('verified')]
            U = min((c['weight'] for c in verified), default=None)
            row.update(L=L, U=U, candidates=cands, method='decomposed_lower_bound+reinjected_upper_bound')
            if U is not None and U < required:
                row.update(status='failed', value=U, witness=min(verified, key=lambda c: c['weight'])['mechanisms'],
                           witness_verified=True, passes=False)
            elif L is not None and U is not None and L == U:
                row.update(status='exact', value=U, passes=U >= required, witness=min(verified, key=lambda c: c['weight'])['mechanisms'],
                           witness_verified=True)
            elif L is not None and L >= required:
                row.update(status='certified_ge15', value=None, passes=True)
            else:
                row.update(status='unresolved', value=None, passes=False)
        out['observables'][k] = row
    out['all_pass'] = bool(out['observables']) and all(r.get('passes') for r in out['observables'].values())
    out['status'] = 'ok'
    return out


def exhaustive_distance(built: dict[str, Any], obs: int) -> int | None:
    """Minimum number of DEM mechanisms flipping ``obs`` without a detector (tiny windows only)."""
    dem = _dem(built['circuit'], decompose=False)
    errors = dem_errors(dem)
    if len(errors) > EXHAUSTIVE_MAX_MECHANISMS or built['space'].n - len(built['refs']) > EXHAUSTIVE_MAX_QUBITS:
        raise ValueError('window too large for the exhaustive oracle')
    vec = []
    for dets, ob in errors:
        v = 0
        for d in dets:
            v ^= 1 << d
        vec.append((v, 1 if obs in ob else 0))
    for w in range(1, len(vec) + 1):
        for comb in itertools.combinations(range(len(vec)), w):
            s, o = 0, 0
            for k in comb:
                s ^= vec[k][0]
                o ^= vec[k][1]
            if s == 0 and o:
                return w
    return None


# ── noiseless checks ──────────────────────────────────────────────────────

def noiseless_zero(built: dict[str, Any], seeds: Iterable[int] = (0, 1)) -> bool:
    circ = built['circuit'].without_noise()
    for s in seeds:
        d, o = circ.compile_detector_sampler(seed=s).sample(2, separate_observables=True)
        if d.any() or o.any():
            return False
    return True


def dem_deterministic(built: dict[str, Any]) -> bool:
    try:
        _dem(built['circuit'], decompose=False)
        return True
    except ValueError:
        return False


def injection_response(built: dict[str, Any], inject: dict[int, list], flips: Iterable[int] = ()) -> dict[str, Any]:
    """Error response check (separate from branch certification): fired detectors / flipped observables."""
    mechs = [{'tick': k, 'paulis': list(v), 'flip': None} for k, v in inject.items()]
    mechs += [{'tick': 0, 'paulis': [], 'flip': f} for f in flips]
    fired, flipped = response(reinject(built, mechs))
    return {'detectors_fired': fired, 'detector_labels': [built['detectors'][i]['label'] for i in fired],
            'observables_flipped': sorted(flipped)}


# ── branch certificates ───────────────────────────────────────────────────

def enumerate_branches(circ: stim.Circuit, *, max_k: int = 12) -> list[list[bool]]:
    """Every record vector the noiseless circuit allows (independent random outcomes enumerated)."""
    circ = circ.without_noise()
    n = circ.num_qubits
    insts = list(circ.flattened())
    # first pass: find the independent (random) measurements in one reference run
    def run(choices: Sequence[bool]) -> tuple[list[bool], int]:
        sim = stim.TableauSimulator(seed=0)
        sim.set_num_qubits(n)
        rec: list[bool] = []
        k = 0
        for inst in insts:
            if inst.name in ('MPP', 'M', 'MX', 'MY'):
                groups = cert._mpp_groups(inst) if inst.name == 'MPP' else [[(t.value, {'M': 'Z', 'MX': 'X', 'MY': 'Y'}[inst.name])] for t in inst.targets_copy()]
                for g in groups:
                    ps = stim.PauliString(n)
                    for qi, b in g:
                        ps[qi] = b
                    e = sim.peek_observable_expectation(ps)
                    if e == 0:
                        want = choices[k] if k < len(choices) else False
                        k += 1
                        sim.postselect_observable(ps, desired_value=want)
                        rec.append(want)
                    else:
                        rec.append(e == -1)
                continue
            if inst.name in ('DETECTOR', 'OBSERVABLE_INCLUDE', 'QUBIT_COORDS', 'TICK', 'SHIFT_COORDS'):
                continue
            sim.do(inst)
        return rec, k
    _, k = run([])
    if k > max_k:
        raise ValueError(f'{k} independent outcomes exceed the enumeration limit {max_k}')
    out = []
    for bits in itertools.product([False, True], repeat=k):
        rec, k2 = run(bits)
        if k2 != k:
            raise ToolMismatch('number of independent outcomes changed between branches')
        out.append(rec)
    return out


def branch_certificate(built: dict[str, Any], *, max_k: int = 12) -> dict[str, Any]:
    """Algebraic certificate (tracker relations hold on every branch) checked exhaustively on a toy:
    every detector parity 0, every declared observable parity 0 on all 2^k branches."""
    branches = enumerate_branches(built['circuit'], max_k=max_k)
    bad_d = bad_o = 0
    for rec in branches:
        for d in built['detectors']:
            if sum(rec[r] for r in cert._bits(d['records'])) % 2:
                bad_d += 1
        for v in built['observables'].values():
            if sum(rec[r] for r in cert._bits(v)) % 2:
                bad_o += 1
    return {'branches': len(branches), 'independent_outcomes': int(math.log2(len(branches))) if branches else 0,
            'nonzero_detector_parities': bad_d, 'nonzero_observable_parities': bad_o,
            'ok': bad_d == 0 and bad_o == 0 and bool(branches)}


def seed_samples_zero(built: dict[str, Any], seeds: Iterable[int] = (0, 1, 2)) -> bool:
    """Auxiliary seed check for windows too large to enumerate (never a certificate)."""
    circ = built['circuit'].without_noise()
    for s in seeds:
        sim = stim.TableauSimulator(seed=s)
        sim.do_circuit(circ)
        rec = sim.current_measurement_record()
        for d in built['detectors']:
            if sum(rec[r] for r in cert._bits(d['records'])) % 2:
                return False
        for v in built['observables'].values():
            if sum(rec[r] for r in cert._bits(v)) % 2:
                return False
    return True


# ── summaries ─────────────────────────────────────────────────────────────

def window_summary(built: dict[str, Any], dist: dict[str, Any] | None) -> dict[str, Any]:
    out = {'n_records': built['n_records'], 'n_detectors': len(built['detectors']), 'n_end_detectors': built['n_end_detectors'],
           'n_slices': len(built['slices']), 'endpoint': built['endpoint'], 'endpoint_assumption': built['endpoint_assumption'],
           'terminal': built['terminal'], 'information_loss': built['information_loss'], 'boundaries': built['boundaries'],
           'noise': built['noise'], 'meas_noise': built['meas_noise'], 'probes': built['probes']}
    if dist is not None:
        out['distances'] = dist
    return out


def evaluate(program: Sequence[dict[str, Any]], *, final_codes: Sequence[ci.Code], terminal: Sequence[tuple[str, tuple]],
             required: int = REQUIRED_DISTANCE, noise: float = NOISE_P, both_endpoints: bool = True,
             search: bool = True, probes: Sequence[tuple] = ()) -> dict[str, Any]:
    """Syndrome-closure window (acceptance) plus the logical-only convention (information)."""
    built = build_window(program, final_codes=final_codes, terminal=terminal, noise=noise, endpoint='syndrome', probes=probes)
    rec: dict[str, Any] = {'endpoint': 'syndrome', 'endpoint_assumption': ENDPOINT_ASSUMPTION}
    if built['information_loss']:
        rec.update(status='information_loss', terminal=built['terminal'], summary=window_summary(built, None))
        return rec
    try:
        dist = window_distances(built, required=required, search=search)
    except ToolMismatch as ex:
        rec.update(status='tool_failure', reason=str(ex)[:300])
        return rec
    rec.update(status=dist.get('status', 'ok'), summary=window_summary(built, dist))
    rec['observables'] = dist.get('observables', {})
    rec['all_pass'] = dist.get('all_pass', False)
    rec['noiseless_zero'] = noiseless_zero(built)
    if both_endpoints:
        b2 = build_window(program, final_codes=final_codes, terminal=terminal, noise=noise, endpoint='logical', probes=probes)
        try:
            d2 = window_distances(b2, required=required, search=search, verify=True)
            rec['logical_only'] = {k: {kk: v.get(kk) for kk in ('status', 'value', 'L', 'U')} for k, v in d2.get('observables', {}).items()}
        except ToolMismatch as ex:
            rec['logical_only'] = {'tool_failure': str(ex)[:200]}
    return rec


def witness_mechanisms(witness: Sequence[dict[str, Any]], built: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """JSON witness -> mechanism dicts usable by ``reinject`` (keys converted back)."""
    out = []
    for w in witness:
        paulis = [(ci.qk(e[:-1]), e[-1]) for e in w['paulis']]
        out.append({'tick': w['tick'], 'paulis': paulis, 'flip': w.get('flip')})
    return out
