"""Full-record checks for a candidate frame; never a production acceptance."""

import json
import os
from pathlib import Path

import stim

from cultiv._outer import REPO_ROOT, _metrics
from cultiv._outer import _four_boundary_frame_test as bf
from cultiv._outer import _four_response_span_test as prior
from cultiv._outer import _four_seam as fs
from cultiv._outer import _four_seam_test as ref
from cultiv._outer._boundary_frame_algebra import bits, row_components, solve
from cultiv._outer._four_response_constraints import parity_constraints, row_basis


def _candidate():
    rows, matrix, _, _, gate = bf._inputs()
    root = REPO_ROOT / '.collab/checks/20261118-065427-220273/pytest-outer-diagnostic'
    result = prior._read_bound(root / 'outer_boundary_frame_joint_diagnostic_report.json',
                              'b15908e74220c3c61164dadf780e228c0fd84906bb2d1852dd4e875795607d7e')
    null = prior._read_bound(root / 'boundary_frame_kernel.json',
                            '8f58dd6484072ecadf2dcc9f3cf2c499b3ff00a8dd99747379ba07282d60fb1f')
    kernel = [(int(m, 16), s) for m, s in null['basis']]
    variable = result['variable_rows']
    fixed = {int(j): (bf._mask(rs), s) for j, (rs, s) in rows['rmap'].items() if int(j) not in variable}
    used = 0
    for m, _ in fixed.values():
        used |= m
    unused_singletons = sorted((m.bit_length() - 1, s) for m, s in kernel if m.bit_count() == 1 and not (m & used))
    assert len(unused_singletons) == 35
    # Two constant raw ancilla records per affected body round; retain one
    # per row, plus the actual output boundary record. Verify every choice.
    anchors = [r for r, _ in unused_singletons[:-1:2]] + [8489]
    assert unused_singletons[-1] == (8489, 0)
    assert len(anchors) == len(variable) and len(set(anchors)) == len(anchors)
    rm = dict(fixed)
    for j, anchor in zip(variable, anchors):
        p = result['candidate_rows'][str(j)]
        m, s = bf._mask(p['records']), p['sign']
        assert not m & bf._mask(anchors)
        assert (1 << anchor, 0) in kernel
        assert fs._det_value(gate, [anchor]) == 0
        rm[j] = m ^ (1 << anchor), s
    return rows, matrix, gate, rm, dict(zip(variable, anchors)), kernel


def test_boundary_frame_rank_and_measurement_repair():
    rows, matrix, gate, rm, anchors, _ = _candidate()
    original = {int(j): (bf._mask(rs), s) for j, (rs, s) in rows['rmap'].items()}
    assert rm[340] == original[340] and (rm[8455][0] >> 8489) & 1
    row_values = [rm[j][0] for j in range(rows['n_records'])]
    pivots, deps = bf._dependencies(enumerate(row_values))
    assert len(pivots) == rows['n_records'] and not deps
    engine = {'cols': [int(v, 16) for v in matrix['columns']]}
    g2sha = matrix['ledger_sha256']
    evidence = prior._read_bound(REPO_ROOT / 'code/.outer_locks/ccmp_f1/evidence/g2' / f'{g2sha}.json', g2sha)['out']
    expected = ref._f1_w_vectors({'ledger': evidence['ledger_w_full']}, matrix['keys'])
    for target, hx in rows['target_records']:
        m = s = 0
        for j in bits(int(hx, 16)):
            m ^= rm[j][0]
            s ^= rm[j][1]
        assert ref._f1_rvec(engine, m) == expected.get(tuple(target), 0)
        assert fs._det_value(gate, list(bits(m))) == s
    fs._progress('boundary_frame:full_rank', rank=len(pivots), measurements=len(rows['required_js']))
    # Solve minimum-weight, lexicographically tied F_j exactly within each
    # incidence component, preserving the existing Walsh solver's contract.
    required = set(rows['required_js'])
    solutions, components = {}, []
    for part in row_components(row_values):
        js, cols = part['rows'], part['columns']
        need = sorted(required.intersection(js))
        if not need:
            continue
        idx = {r: i for i, r in enumerate(cols)}
        compressed = [sum(1 << idx[r] for r in bits(row_values[j])) for j in js]
        solver = fs.FjSolverWalsh(compressed, len(cols))
        components.append({'n_rows': len(js), 'n_columns': len(cols), 'kernel_dimension': len(solver.kernel)})
        jloc = {j: i for i, j in enumerate(js)}
        for j in need:
            sol = solver.solve(jloc[j])
            assert sol['status'] == 'ok', (j, sol)
            records = [cols[c] for c in sol['records']]
            mask = bf._mask(records)
            # The full system, including all other components and noiseless
            # rows, must reproduce exactly e_j. Signs do not change flips.
            assert all(((m & mask).bit_count() & 1) == (i == j) for i, m in enumerate(row_values))
            solutions[j] = records
    assert set(solutions) == required
    correction = rm[8455][0] ^ original[8455][0]
    artifact_dir = Path(os.environ['COLLAB_METRICS_FILE']).parent
    payload = {'inputs': rows['inputs'], 'record_map': {str(j): [list(bits(m)), s] for j, (m, s) in rm.items()},
               'F_j': solutions, 'anchors': anchors}
    raw = (json.dumps(payload, sort_keys=True) + '\n').encode()
    (artifact_dir / 'boundary_candidate.json').write_bytes(raw)
    _metrics.record('boundary_frame_diagnostic_integrity_mismatch_count', 'boundary_frame_rank_repair', [], {
        'status': 'candidate_only_not_adopted', 'full_goal_complete': False,
        'candidate_sha256': prior._sha(raw), 'source_sha256': prior._sha(Path(__file__).read_bytes()),
        'n_data_mechanisms': len(matrix['keys']), 'n_target_equations': len(rows['target_records']),
        'n_data_mismatches': 0, 'n_signed_target_mismatches': 0,
        'rank': len(pivots), 'n_required_Fj': len(required), 'n_verified_minimal_Fj': len(solutions),
        'components_nontrivial': [p for p in components if p['n_rows'] > 1],
        'output_frame_correction': list(bits(correction)), 'raw_output_record_retained': True,
        'limitations': 'Full instrument, complete detector/observable, causal frame, production and packing validation still required.'})


def _full_snapshot():
    root = REPO_ROOT / '.collab/checks/20261118-065535-756010/pytest-outer-diagnostic'
    snapshot = prior._read_bound(root / 'boundary_context.json',
                                 '30ef784ccfbe504a4c376b6dced2bd873433f6567195f0285e626e1444e063c4')
    raw = (root / 'boundary_window.stim').read_bytes()
    assert prior._sha(raw) == snapshot['window_sha256']
    return snapshot, stim.Circuit(raw.decode())


def _signed_parities(circuit, masks):
    """Exact unsigned backward constraints plus signs from a Clifford tableau.

Once a parity is proved deterministic for arbitrary input, *every* noiseless
tableau trajectory gives that same sign. This is not statistical validation.
Affected parities additionally retain the independent signed backward check.
"""
    constraints = row_basis(parity_constraints(circuit))
    sim = stim.TableauSimulator(seed=0)
    sim.do(circuit)
    sample = bf._mask(i for i, bit in enumerate(sim.current_measurement_record()) if bit)
    return [None if any((m & c).bit_count() & 1 for c in constraints)
            else (m & sample).bit_count() & 1 for m in masks]


def test_signed_parity_audit_against_exact_backward():
    circuits = [
        stim.Circuit('RX 0\nMX 0\nR 1\nX 1\nM 1\nH 2\nM 2'),
        stim.Circuit('R 0 1\nH 0\nCX 0 1\nM 0 1\nMPAD 1'),
    ]
    for circuit in circuits:
        masks = list(range(1 << circuit.num_measurements))
        observed = _signed_parities(circuit, masks)
        exact = [fs._det_value(circuit, list(bits(m))) for m in masks]
        assert observed == exact
        assert None in observed and 0 in observed and 1 in observed


def test_boundary_frame_full_ledger_and_output_pauli():
    rows, matrix, gate, rm, anchors, _ = _candidate()
    snap, window = _full_snapshot()
    assert snap['inputs'] == rows['inputs']
    assert {tuple(k): int(v, 16) for k, v in snap['targets']} == {
        tuple(k): int(v, 16) for k, v in rows['target_records']}
    all_relations = [(('D', i), int(v, 16)) for i, v in enumerate(snap['detectors'])]
    all_relations += [(('L', int(i)), int(v, 16)) for i, v in sorted(snap['observables'].items())]
    mapped, affine = [], []
    for _, records in all_relations:
        m = s = 0
        for j in bits(records):
            m ^= rm[j][0]
            s ^= rm[j][1]
        mapped.append(m)
        affine.append(s)
    ws = _signed_parities(window, [m for _, m in all_relations])
    gs = _signed_parities(gate, mapped)
    sign_bad = [all_relations[i][0] for i, (w, g, s) in enumerate(zip(ws, gs, affine))
                if w is None or g is None or w != (g ^ s)]
    fs._progress('boundary_frame:full_signs', relations=len(mapped), mismatches=len(sign_bad))
    g2sha = matrix['ledger_sha256']
    evidence = prior._read_bound(REPO_ROOT / 'code/.outer_locks/ccmp_f1/evidence/g2' / f'{g2sha}.json', g2sha)['out']
    expected = ref._f1_w_vectors({'ledger': evidence['ledger_w_full']}, matrix['keys'])
    engine = {'cols': [int(v, 16) for v in matrix['columns']]}
    data_bad = [{'target': list(t), 'count': (ref._f1_rvec(engine, m) ^ expected.get(t, 0)).bit_count()}
                for (t, _), m in zip(all_relations, mapped) if ref._f1_rvec(engine, m) != expected.get(t, 0)]
    candidate_dir = REPO_ROOT / '.collab/checks/20261118-070040-126903/pytest-outer-diagnostic'
    candidate = prior._read_bound(candidate_dir / 'boundary_candidate.json',
                                  'fa6991c53e78978b4320c7a56c422ea9f09a5a22a0571dfc77baf6f9b42dd823')
    assert candidate['record_map'] == {str(j): [list(bits(m)), s] for j, (m, s) in rm.items()}
    # Recompute each detector/observable response directly from minimum F_j.
    gdets = [set(bits(m)) for m in mapped[:len(snap['detectors'])]]
    gobs = [(int(i), set(bits(mapped[len(snap['detectors']) + k])))
            for k, (i, _) in enumerate(sorted(snap['observables'].items()))]
    mechanism_bad = []
    n_measurements = 0
    for e in evidence['ledger_w_full']:
        if e['id'][0] == 'data':
            continue
        j = e['id'][1]
        response = fs._record_response(gdets, gobs, candidate['F_j'][str(j)])
        if tuple(map(tuple, response)) != tuple(map(tuple, e['response'])):
            mechanism_bad.append(j)
        n_measurements += 1
    # Output frame acts on actual data, never on reference qubits. It must
    # flip exactly the changed end stabilizer and preserve every other end
    # and logical-reference correlation measured by the window.
    meta = snap['recmeta']
    if isinstance(meta, list):
        meta = {str(i): v for i, v in enumerate(meta)}
    terminal = [(int(j), v) for j, v in meta.items() if v['phase'] in ('end', 'final')]
    keys = sorted({json.dumps(q) for _, v in terminal for q, _ in v['pauli']
                   if not (isinstance(q, list) and q and q[0] == 'R')})
    index = {q: i for i, q in enumerate(keys)}
    n = len(keys)
    equations = []
    for j, v in terminal:
        m = 0
        for q, p in v['pauli']:
            qi = index.get(json.dumps(q))
            if qi is None:
                continue
            if p in 'ZY': m ^= 1 << qi
            if p in 'XY': m ^= 1 << (n + qi)
        equations.append((m, int(j == 8455)))
    pauli = solve(equations)
    pauli_report = {'status': pauli['status']}
    if pauli['status'] == 'solved':
        v = pauli['solution']
        pauli_report['pauli'] = [[json.loads(q), 'Y' if (v >> i & 1 and v >> (n+i) & 1)
                                 else 'X' if v >> i & 1 else 'Z'] for i, q in enumerate(keys)
                                if (v >> i & 1 or v >> (n+i) & 1)]
        assert all(((m & v).bit_count() & 1) == b for m, b in equations)
    else:
        chosen = list(bits(pauli['certificate']))
        m = r = 0
        for i in chosen:
            m ^= equations[i][0]
            r ^= equations[i][1]
        assert m == 0 and r == 1
        pauli_report['contradiction_rows'] = [terminal[i][0] for i in chosen]
    # The existing structural check regards the entire body as one segment.
    # Report historical-record use explicitly; do not silently waive its rule.
    locality_bad = []
    for boundary, (lo, hi) in zip(snap['boundaries'], snap['segments']):
        for j in range(*boundary['records']):
            if any(not lo <= r < hi for r in bits(rm[j][0])):
                locality_bad.append(j)
    out = {'status': 'diagnostic_only_not_adopted', 'full_goal_complete': False,
           'n_relations': len(all_relations), 'signed_relation_mismatches': sign_bad,
           'data_mismatches': data_bad, 'measurement_mismatches': mechanism_bad,
           'n_measurement_mechanisms': n_measurements, 'output_pauli': pauli_report,
           'historical_record_rows_outside_original_segment': locality_bad,
           'inputs': rows['inputs'], 'source_sha256': prior._sha(Path(__file__).read_bytes()),
           'limitations': 'Full signed instrument and production-length frame certification remain required.'}
    _metrics.record('boundary_frame_diagnostic_integrity_mismatch_count', 'boundary_frame_full_ledger', [], out)


def _response_basis(vectors):
    pivots = {}
    for v in vectors:
        while v:
            p = v.bit_length() - 1
            if p not in pivots:
                pivots[p] = v
                break
            v ^= pivots[p]
    return pivots


def _span_obstruction(pivots, target):
    residual = bf._reduce(target, pivots)
    if not residual:
        return None
    # Start at a nonpivot residual coordinate, then enforce orthogonality
    # against every basis row by ascending back-substitution.
    dual = residual & -residual
    assert dual.bit_length() - 1 not in pivots
    for p, row in sorted(pivots.items()):
        if (row & dual).bit_count() & 1:
            dual ^= 1 << p
    assert (target & dual).bit_count() & 1
    assert all((row & dual).bit_count() % 2 == 0 for row in pivots.values())
    return dual


def test_boundary_response_span_dual_controls():
    for vectors in ([3, 5], [1, 2, 4], [], [3, 6, 5]):
        basis = _response_basis(vectors)
        span = {0}
        for v in vectors:
            span |= {x ^ v for x in tuple(span)}
        for target in range(8):
            witness = _span_obstruction(basis, target)
            assert (witness is None) == (target in span)
            if witness is not None:
                assert all((v & witness).bit_count() % 2 == 0 for v in vectors)
                assert (target & witness).bit_count() % 2 == 1


def test_boundary_frame_remaining_obstruction():
    """Independently verify the residual failures and test unrestricted maps."""
    rows, matrix, _, context, gate = bf._inputs()
    snap, window = _full_snapshot()
    J = bf._mask(rows['zero_rows'] + [8455])
    g2sha = matrix['ledger_sha256']
    evidence = prior._read_bound(REPO_ROOT / 'code/.outer_locks/ccmp_f1/evidence/g2' / f'{g2sha}.json', g2sha)['out']
    gm = {'keys': [tuple(q) if isinstance(q, list) else q for q in evidence['w_keys']],
          'tick_of_slice': evidence['tick_of_slice']}
    keys, locs, missing = ref._f1_engine_locs({'ledger': evidence['ledger_w_full']}, gm)
    assert not missing and keys == matrix['keys']
    engine = ref._f1_flip_engine(gate, locs)
    assert engine['ok'] and engine['cols'] == [int(v, 16) for v in matrix['columns']]
    expected = ref._f1_w_vectors({'ledger': evidence['ledger_w_full']}, keys)
    original = {int(j): (bf._mask(rs), s) for j, (rs, s) in rows['rmap'].items()}
    failures = []
    for i, hx in enumerate(snap['detectors']):
        records = int(hx, 16)
        if records & J:
            continue
        m = 0
        for j in bits(records):
            m ^= original[j][0]
        actual = ref._f1_rvec(engine, m)
        want = expected.get(('D', i), 0)
        if actual != want:
            failures.append((i, records, m, actual, want))
    # Independent detecting-region engine on both the actual gate and the
    # ideal window. No raw nondeterministic parity is used as an observable.
    regions = ref._f1_dr_responses(gate, [m for _, _, m, _, _ in failures],
                                   [(t - 1, q, p) for t, q, p in locs])
    assert regions == [actual for _, _, _, actual, _ in failures]
    qidx = {json.dumps(q): i for i, q in enumerate(evidence['w_keys'])}
    w_locs = [(json.loads(k)[1], qidx[json.dumps(json.loads(k)[2])], json.loads(k)[3]) for k in keys]
    wregions = ref._f1_dr_responses(window, [r for _, r, _, _, _ in failures], w_locs)
    assert wregions == [want for _, _, _, _, want in failures]
    fs._progress('boundary_frame:independent_residuals', targets=len(failures))
    basis = [(int(m, 16), s) for m, s in context['basis']]
    constraints = row_basis(parity_constraints(gate))
    assert len(basis) == gate.num_measurements - len(constraints)
    assert len(row_basis(m for m, _ in basis)) == len(basis)
    assert all(not any((m & c).bit_count() & 1 for c in constraints) for m, _ in basis)
    det_span = _response_basis(ref._f1_rvec(engine, m) for m, _ in basis)
    raw_span = _response_basis(engine['cols'])
    constraints_span = _response_basis(constraints)
    results = []
    for i, records, mask, actual, want in failures:
        dual = _span_obstruction(det_span, want)
        raw_dual = _span_obstruction(raw_span, want)
        item = {'target': ['D', i], 'window_rows': list(bits(records)),
                'gate_records': list(bits(mask)), 'n_mismatches': (actual ^ want).bit_count(),
                'independent_of_authorized_rows': not bool(records & J),
                'deterministic_parity_status': 'infeasible' if dual is not None else 'feasible_relaxation',
                'arbitrary_raw_parity_status': 'infeasible' if raw_dual is not None else 'feasible_relaxation'}
        if dual is not None:
            # The response of the XOR of these errors is orthogonal to every
            # deterministic record parity, but the required detector flips.
            record_response = sum(((c & dual).bit_count() & 1) << r for r, c in enumerate(engine['cols']))
            assert bf._reduce(record_response, constraints_span) == 0
            item['deterministic_dual'] = {
                'mechanisms': [json.loads(keys[e]) for e in bits(dual)],
                'expected_xor': 1, 'record_response': hex(record_response),
                'record_response_in_backward_constraint_span': True}
        if raw_dual is not None:
            assert all((c & raw_dual).bit_count() % 2 == 0 for c in engine['cols'])
            item['raw_dual'] = {'mechanisms': [json.loads(keys[e]) for e in bits(raw_dual)],
                                'raw_record_response_xor': 0, 'expected_xor': 1}
        results.append(item)
    out = {'status': 'verified_residual_diagnostic', 'full_goal_complete': False,
           'n_unchangeable_detectors_in_authorized_scope': len(results),
           'n_detector_mechanism_mismatches': sum(r['n_mismatches'] for r in results),
           'n_unrestricted_deterministic_infeasible': sum(r['deterministic_parity_status'] == 'infeasible' for r in results),
           'n_unrestricted_raw_infeasible': sum(r['arbitrary_raw_parity_status'] == 'infeasible' for r in results),
           'scope': 'Fixed physical gate, noise slices and input; any deterministic GF(2) parity of all raw records for each residual detector.',
           'not_claimed': 'No impossibility claim for padding/packing with a different physical circuit or noise contract.',
           'independent_gate_and_window_regions_verified': True, 'full_raw_response_matrix_recomputed': True,
           'results': results, 'inputs': rows['inputs'],
           'source_sha256': prior._sha(Path(__file__).read_bytes())}
    _metrics.record('boundary_frame_diagnostic_integrity_mismatch_count', 'boundary_frame_remaining_obstruction', [], out)


def test_boundary_frame_next_scope_proposal():
    """Identify precisely which existing row families must change next.

This prepares a reviewable proposal; it does not authorize or apply it.
"""
    rows, matrix, _, _, gate = bf._inputs()
    snap, _ = _full_snapshot()
    meta = snap['recmeta']
    if isinstance(meta, list):
        meta = {str(i): v for i, v in enumerate(meta)}
    g2sha = matrix['ledger_sha256']
    evidence = prior._read_bound(REPO_ROOT / 'code/.outer_locks/ccmp_f1/evidence/g2' / f'{g2sha}.json', g2sha)['out']
    engine = {'cols': [int(v, 16) for v in matrix['columns']]}
    expected = ref._f1_w_vectors({'ledger': evidence['ledger_w_full']}, matrix['keys'])
    rm = {int(j): bf._mask(rs) for j, (rs, _) in rows['rmap'].items()}
    J = bf._mask(rows['zero_rows'] + [8455])
    families = {}
    for i, hx in enumerate(snap['detectors']):
        records = int(hx, 16)
        if records & J:
            continue
        mapped = 0
        for j in bits(records): mapped ^= rm[j]
        if ref._f1_rvec(engine, mapped) == expected.get(('D', i), 0):
            continue
        for j in bits(records):
            m = meta[str(j)]
            if m['phase'] == 'body':
                families.setdefault(json.dumps(m['pauli']), set()).add(j)
    proposal = []
    for p, body in sorted(families.items()):
        affected = [(i, int(hx, 16)) for i, hx in enumerate(snap['detectors']) if int(hx, 16) & bf._mask(body)]
        boundary = want = 0
        for i, records in affected:
            boundary ^= records
            want ^= expected.get(('D', i), 0)
        assert not boundary & bf._mask(body)
        mapped = 0
        for j in bits(boundary): mapped ^= rm[j]
        mismatch = ref._f1_rvec(engine, mapped) ^ want
        proposal.append({'pauli': json.loads(p), 'additional_body_rows': sorted(body),
                         'target_detectors': [i for i, _ in affected],
                         'fixed_endpoint_rows': list(bits(boundary)),
                         'fixed_endpoint_labels': [meta[str(j)]['label'] for j in bits(boundary)],
                         'endpoint_data_contradictions': mismatch.bit_count(),
                         'output_boundary_change_necessary_by_this_test': bool(mismatch)})
    _metrics.record('boundary_frame_diagnostic_integrity_mismatch_count', 'boundary_frame_scope_proposal', [], {
        'status': 'proposal_requires_scope_decision', 'full_goal_complete': False,
        'families': proposal, 'n_additional_body_rows': sum(len(v['additional_body_rows']) for v in proposal),
        'preserve': ['physical gates', 'input boundary', 'noise slices/probabilities', 'logical/T information', 'acceptance thresholds'],
        'not_authorized': 'No production map change or relaxation of an acceptance rule is made by this diagnostic.',
        'inputs': rows['inputs'], 'source_sha256': prior._sha(Path(__file__).read_bytes())})
