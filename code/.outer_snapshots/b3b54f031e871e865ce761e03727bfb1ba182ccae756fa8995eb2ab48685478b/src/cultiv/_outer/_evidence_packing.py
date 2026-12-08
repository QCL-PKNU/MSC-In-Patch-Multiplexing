"""S9 / S10 evidence: simultaneous space-time packing of the four ICs with the outer patch (R9) and the
IC-conditioned resource ledger (R10).  Generator bodies (called from ``_run_test.py``).

Units.  U_d(c, k) is the actual retry stream of winner c with k failed attempts (``_retry.retry_spec`` on the
production spec of the evaluation chain): one TICK schedule from t = 0 to B_out.  Its footprint is the union over
the WHOLE schedule of every position it touches (time offsets between units are therefore arbitrary), reported
with the fixed neighbour N_T (primary; each unit owns its N_T -- an implementation choice) and without it.

Packing.  The smallest rectangular integer lattice (px, py) such that the union footprint U of all 28 unit
types is disjoint from U + v for v in {px, i py, px + i py, px - i py} (lattice-neighbour pairs of ANY two unit
types, any time offset).  The explicit check enumerates every ordered pair of unit types (winner 4 x 4 x retry
pairs (k_A, k_B)) and every neighbour vector: shared positions, gates of one unit acting on another unit's
positions, noise support (noisy k = 0 production circuit) outside the footprint.  Equivalence: every attempt's
prefix projects onto the frozen prefix (recomputed here and compared with the stored connection record), the
unit schedule is the certified R2 schedule (layer digest equal to the connection record) and no undeclared
padding use exists.  The common size / adjacency / fixed ZZ conditions are the production's (unchanged).

Resources.  IC-conditioned ledger only (never an error-free output cost): C_fail = the internal IC-only cost per
packed attempt (aggregate.json, qubit x TICK-block); L_fail = attempt layers A; C_success(c, r) = C_fail + the
activated qubit x layer count of the success path after B_open of the stream whose N_T phase residue is r
(+ N_T over the attempt in the N-included variant); E by the closed form of ``_resources`` with the pass-mask
winner probabilities 1/|m|; delta-method intervals (approximate, not simultaneous).  Comparison rows only for
certified configurations (none while C_full is unresolved).
"""

from __future__ import annotations

import math
import time
from typing import Any

from cultiv._outer import CORNERS
from cultiv._outer import _resources
from cultiv._outer import _store

K_RANGE = tuple(range(0, 7))


def _pos(z: Any) -> complex:
    return complex(z)


def unit_streams(d: int, c: int) -> dict[str, Any]:
    from cultiv._construction import _surface_finish_circuit as sfc
    from cultiv._outer import _connection as cn
    from cultiv._outer import _production as prd
    from cultiv._outer import _retry
    chain = prd.evaluation_chain(d, c)
    built = prd.build(d, c, chain)
    spec = cn.production_spec(d, c, chain, built=built)
    nt = frozenset(built['roles']['N_T'])
    pos = {q: _pos(z) for q, z in dict(built['coords']).items()}
    streams = {}
    for k in K_RANGE:
        s, rep = _retry.retry_spec(spec, k, nt)
        streams[k] = {'spec': s, 'ok': rep['ok']}
    noisy = sfc.build_production(d, c, chain, harness=False, noise=True)['circuit']
    noise_q = {t.value for inst in noisy.flattened() if stim_noise(inst) for t in inst.targets_copy() if t.is_qubit_target}
    return {'chain': chain, 'nt': nt, 'pos': pos, 'streams': streams, 'noise_qubits': noise_q, 'A': spec.boundaries['B_open']}


def stim_noise(inst) -> bool:
    import stim
    if inst.name in ('TICK', 'DETECTOR', 'OBSERVABLE_INCLUDE', 'QUBIT_COORDS', 'SHIFT_COORDS'):
        return False
    gd = stim.gate_data(inst.name)
    return gd.is_noisy_gate and not gd.produces_measurements


def _qubits(inst) -> list[int]:
    return [t.qubit_value for t in inst.targets_copy() if not (t.is_combiner or t.is_measurement_record_target or t.is_sweep_bit_target)]


def footprint(layers, pos: dict[int, complex], exclude=frozenset()) -> frozenset:
    return frozenset(pos[q] for L in layers for inst in L for q in _qubits(inst) if q not in exclude)


def gate_pairs(layers, pos: dict[int, complex]) -> list[tuple[complex, complex]]:
    import stim
    out = []
    for L in layers:
        for inst in L:
            if inst.name in ('TICK',) or not stim.gate_data(inst.name).is_two_qubit_gate:
                continue
            qs = _qubits(inst)
            out += [(pos[qs[i]], pos[qs[i + 1]]) for i in range(0, len(qs) - 1, 2)]
    return out


def shift(fp: frozenset, v: complex) -> frozenset:
    return frozenset(p + v for p in fp)


def min_rect_lattice(U: frozenset) -> dict[str, Any]:
    xs = [p.real for p in U]
    ys = [p.imag for p in U]
    W, H = int(math.ceil(max(xs) - min(xs))) + 1, int(math.ceil(max(ys) - min(ys))) + 1
    best = None
    for px in range(1, W + 1):
        if U & shift(U, px):
            continue
        for py in range(1, H + 1):
            if best is not None and px * py >= best[0]:
                break
            if not any(U & shift(U, v) for v in (py * 1j, px + py * 1j, px - py * 1j)):
                best = (px * py, px, py)
                break
    if best is None:
        best = (W * H, W, H)
    return {'px': best[1], 'py': best[2], 'area': best[0], 'bbox': [W, H], 'family': 'rectangular integer lattices'}


def neighbour_vectors(lat: dict[str, Any]) -> list[complex]:
    px, py = lat['px'], lat['py']
    return [complex(px, 0), complex(0, py), complex(px, py), complex(px, -py)]


def unit_rows(d: int) -> dict[str, Any]:
    from cultiv._outer import _freeze
    import stim
    units: dict[str, dict[str, Any]] = {}
    for c in CORNERS:
        u = unit_streams(d, c)
        for k, sk in u['streams'].items():
            s = sk['spec']
            A = u['A']
            prefix_rows = {}
            for j in range(k + 1):
                att = []
                for li in range(j * A, (j + 1) * A):
                    att += list(s.layers[li]) + ([stim.CircuitInstruction('TICK', [])] if li < (j + 1) * A - 1 else [])
                pr = _freeze.prefix_projection(att, u['pos'], d)
                prefix_rows[j] = all(r['equal'] for r in pr['rows'].values()) and not pr['problems']
            from cultiv._outer import _retry
            units[f'c{c}_k{k}'] = {
                'c': c, 'k': k, 'layers': s.layers, 'pos': u['pos'], 'nt': u['nt'], 'boundaries': dict(s.boundaries),
                'stream_ok': sk['ok'], 'layers_sha256': _store.sha(_retry.canon_layers(s.layers)),
                'prefix_equal_per_attempt': prefix_rows, 'noise_qubits': u['noise_qubits'] if k == 0 else None,
                'chain': u['chain'], 'A': A}
    return units


def packing_payload(st: _store.Store, d: int, units: dict[str, Any]) -> dict[str, Any]:
    # occupied positions = gate support over the whole schedule UNION the noise support of the winner's noisy
    # production (qubits that only receive idle noise are physical qubits of the unit; the retry streams repeat the
    # same prefix, so the k = 0 noise support is the noise support of every k)
    noise_pos = {u['c']: frozenset(u['pos'][q] for q in u['noise_qubits']) for u in units.values() if u['noise_qubits'] is not None}
    nt_pos = {n: frozenset(u['pos'][q] for q in u['nt']) for n, u in units.items()}
    gate_fp = {n: footprint(u['layers'], u['pos']) for n, u in units.items()}
    fps = {n: gate_fp[n] | noise_pos[u['c']] for n, u in units.items()}
    fps_noN = {n: (footprint(u['layers'], u['pos'], exclude=u['nt']) | noise_pos[u['c']]) - nt_pos[n] for n, u in units.items()}
    noise_only = {n: len(fps[n] - gate_fp[n]) for n in units}
    U, U0 = frozenset().union(*fps.values()), frozenset().union(*fps_noN.values())
    lat, lat0 = min_rect_lattice(U), min_rect_lattice(U0)
    vecs = neighbour_vectors(lat)
    gates = {n: gate_pairs(u['layers'], u['pos']) for n, u in units.items()}
    collisions, cross_gates = [], 0
    for na, fa in fps.items():
        for nb, fb in fps.items():
            for v in vecs:
                sh = fa & shift(fb, v)
                if sh:
                    collisions.append(f'{na} x {nb} at {v}: {len(sh)} shared positions')
                sb = shift(fb, v)
                cross_gates += sum(1 for p, q in gates[na] if p in sb or q in sb)
    noise_out = {n: len({u['pos'][q] for q in u['noise_qubits']} - fps[n]) for n, u in units.items() if u['noise_qubits'] is not None}
    conn = {(k.get('c'), k.get('attempts')): p for k, p in _store.payloads(st, 'connection') if k.get('d') == d}
    proj_equal, r2_equal, prefix_equal, padding = True, True, True, []
    rows = {}
    for n, u in units.items():
        rec = conn.get((u['c'], u['k']))
        stored_proj = None if rec is None else all(r.get('equal') for r in (rec.get('prefix_projection') or {}).get('rows', {}).values())
        r2 = rec is not None and rec.get('stream_layers_sha256') == u['layers_sha256']
        mine = all(u['prefix_equal_per_attempt'].values())
        rows[n] = {'footprint_with_N': len(fps[n]), 'footprint_without_N': len(fps_noN[n]), 'stream_ok': u['stream_ok'],
                   'prefix_equal_recomputed': mine, 'prefix_equal_stored': stored_proj, 'r2_schedule_digest_equal': r2,
                   'connection_ok': None if rec is None else rec.get('ok')}
        prefix_equal &= mine
        proj_equal &= bool(stored_proj) and stored_proj == mine
        r2_equal &= r2
        if rec is not None:
            padding += [f'{n}: {x}' for x in (rec.get('padding_ledger') or {}).get('violations', [])]
        else:
            padding.append(f'{n}: connection record missing (padding ledger unavailable)')
    return {'units': rows, 'n_units': len(units), 'lattice_with_N': lat, 'lattice_without_N': lat0,
            'neighbour_vectors': [[v.real, v.imag] for v in vecs], 'collisions': collisions, 'cross_unit_gates': cross_gates,
            'noise_support_outside_footprint': noise_out, 'noise_only_positions': noise_only,
            'footprint_rule': 'gate support over the whole schedule UNION noise support (idle-noise-only qubits occupy space)',
            'undeclared_padding': padding,
            'projection_equal': proj_equal, 'prefix_equal': prefix_equal, 'r2_recomputed_equal': r2_equal,
            'cross_unit_mechanisms_zero': cross_gates == 0 and not any(noise_out.values()) and not collisions,
            'area_with_N': lat['area'], 'area_without_N': lat0['area'],
            'conditions': 'common size / adjacency / fixed N_T ZZ of the production stream (unchanged)',
            'chain_scope': 'evaluation chain (not an adopted bundle)',
            'r9_status': r9_status(collisions, cross_gates, noise_out, padding, prefix_equal, proj_equal, r2_equal, rows,
                                   scope='evaluation_chain_tool_only')}


def r9_status(collisions, cross_gates, noise_out, padding, prefix_equal, proj_equal, r2_equal, rows, *, scope: str) -> dict[str, Any]:
    """Separated R9 status lines: the packing tool verified (no collision / cross-unit mechanism / undeclared
    padding), the unit schedules equal the certified R2 schedules, and completion -- R9_complete only for an adopted
    bundle, R9_conditional only for the C_full-conditional bundle; the evaluation chain is tool evidence only."""
    tool = not collisions and cross_gates == 0 and not any(noise_out.values()) and not padding and prefix_equal and proj_equal
    streams = all(r['stream_ok'] for r in rows.values())
    conn = all(r['connection_ok'] for r in rows.values())
    sub = bool(tool and r2_equal and streams and conn)
    return {'packing_tool_verified': bool(tool), 'schedule_digest_equal': bool(r2_equal), 'all_streams_ok': bool(streams),
            'all_r2_ok': bool(conn), 'scope': scope,
            'R9_complete': bool(sub and scope == 'adopted_bundle'), 'R9_conditional': bool(sub and scope == 'conditional_on_C_full_decision')}


def activation_profile(layers, include) -> list[int]:
    first, last = {}, {}
    for li, L in enumerate(layers):
        for inst in L:
            for q in _qubits(inst):
                first.setdefault(q, li)
                last[q] = li
    prof = [0] * len(layers)
    for q in include:
        if q in first:
            for li in range(first[q], last[q] + 1):
                prof[li] += 1
    return prof


def resources_payload(d: int, units: dict[str, Any], packing: dict[str, Any] | None, *, chain_ref: str = 'evaluation') -> dict[str, Any]:
    """R10 ledger with the cumulative R / RX activation rule (``_cost``; user answer 2026-11-09): K(c, k) of every
    actual stream with / without N_T, its decomposition C_1 + k C_sat + T(c, k mod P) checked against every k, the
    closed form against the series and the direct per-stream sum, delta-method intervals.  Every row is an
    UNCERTIFIED configuration (no comparison rows: ``_cost.comparison_rows`` refuses uncertified configurations)."""
    import json
    from cultiv._outer import _cost
    agg = json.loads(_resources.AGGREGATE.read_text())
    A = next(iter(units.values()))['A']
    period = 6 // math.gcd(A, 6)
    streams: dict[str, dict[str, dict[str, Any]]] = {'with_N': {}, 'without_N': {}}
    dec: dict[str, dict[str, Any]] = {'with_N': {}, 'without_N': {}}
    ic_c1 = {}
    for var in ('with_N', 'without_N'):
        for c in CORNERS:
            costs = {}
            for n, u in units.items():
                if u['c'] != c:
                    continue
                allq = {q for L in u['layers'] for inst in L for q in _qubits(inst)}
                inc = None if var == 'with_N' else allq - set(u['nt'])
                costs[u['k']] = _cost.stream_cost(u['layers'], u['boundaries']['B_open'], A, inc)
                if var == 'without_N' and u['k'] == 0:
                    ic_c1[c] = costs[0]['C_1']
            streams[var][str(c)] = {str(k): v for k, v in sorted(costs.items())}
            dec[var][str(c)] = _cost.decomposition(costs, period)
    ledgers, problems = [], []
    for var in dec:
        for c, x in dec[var].items():
            problems += [f'{var} c{c}: {p}' for p in x['problems']]
        if len({x['C_1'] for x in dec[var].values()}) != 1 or len({x['C_sat'] for x in dec[var].values()}) != 1:
            problems.append(f'{var}: C_1 / C_sat differ between winners (the merged IC prefix is common)')
    for cell in agg['cells']:
        if cell.get('dcolor') != d or cell.get('patterns') is None:
            continue
        pat = [int(x) for x in cell['patterns']]
        pr = [x / sum(pat) for x in pat]
        C_int = float(cell['cost']['C_per_attempt'])
        p_any, pi = _resources.winner_probabilities(pr)
        vals: dict[str, Any] = {'noise': cell.get('noise'), 'n': sum(pat), 'patterns': pat, 'p_any_pass': p_any, 'pi_winner': pi,
                                'internal_C_per_attempt': C_int, 'internal_C_over_p_reference': C_int / p_any if p_any > 0 else None,
                                'attempt_layers': A, 'period': period, 'chain_ref': chain_ref,
                                'completion_boundary': 'B_out (end of the production stream); internal reference: B_open',
                                'area_with_N': None if packing is None else packing['area_with_N'],
                                'area_without_N': None if packing is None else packing['area_without_N']}
        for var in ('with_N', 'without_N'):
            C1 = dec[var]['0']['C_1']
            Csat = dec[var]['0']['C_sat'] or 0
            T = lambda c, j, var=var: dec[var][str(c)]['T'][j]
            K = lambda c, k, var=var: C1 + k * Csat + T(c, k % period)
            iv = _cost.delta_interval(pat, C1, Csat, T, period)
            vals[var] = {'C_1': C1, 'C_sat': Csat, 'T': {str(c): {str(j): dec[var][str(c)]['T'][j] for j in range(period)} for c in CORNERS},
                         'E': _cost.expected(pr, C1, Csat, T, period), 'E_series': _cost.expected_series(pr, C1, Csat, T, period),
                         'E_direct': _cost.expected_direct(pr, K), 'interval': iv}
        ledgers.append(_cost.ledger_row(f'{chain_ref}:d{d}:noise={cell.get("noise")}', vals, certified=False))
    return {'label': _cost.LABEL, 'winner_rule_sha256': _resources.winner_rule_digest(), 'rows': ledgers, 'streams': streams,
            'decomposition': dec, 'C_1_IC_without_N': ic_c1, 'problems': problems, 'chain_ref': chain_ref,
            'comparison_rows': [], 'comparison_blocked': 'no certified configuration (C_full unresolved; R2 / R6 / R7 / R8 incomplete)',
            'convention': 'cumulative R/RX activation (never released) x TICK layer; with / without the fixed neighbour N_T'}


def packing_node(st: _store.Store, d: int) -> dict[str, Any]:
    if st.get('packing', {'d': d}) is not None and st.get('resources', {'d': d}) is not None:
        return {'resumed': True}
    t0 = time.time()
    units = unit_rows(d)
    pk = packing_payload(st, d, units)
    if st.get('packing', {'d': d}) is None:
        st.put('packing', {'d': d}, pk)
    if st.get('resources', {'d': d}) is None:
        st.put('resources', {'d': d}, resources_payload(d, units, pk))
    from cultiv._outer import _provenance as pv
    _store.progress({'node': 'packing', 'd': d, 'seconds': round(time.time() - t0, 1), 'collisions': len(pk['collisions'])},
                    pv.V2_PROGRESS_DIR)
    return {'resumed': False}


def packing_entry(d: int) -> dict[str, Any]:
    """Snapshot entry (evaluation chain: ``evaluation_chain_tool_only``; the selected-chain packing waits for a
    current selection bundle)."""
    return packing_node(_store.current(writes={'packing', 'resources'}), d)
