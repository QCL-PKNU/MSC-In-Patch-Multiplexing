"""Signed actual-window instrument diagnostic for the authorized frame."""

import json
import os
from pathlib import Path

import stim

from cultiv._outer import REPO_ROOT, _metrics
from cultiv._outer import _four_boundary_frame_test as bf
from cultiv._outer import _four_boundary_frame_validation_test as audit
from cultiv._outer import _four_response_span_test as prior
from cultiv._outer import _four_seam as fs
from cultiv._outer._boundary_frame_algebra import bits, solve
from cultiv._outer._boundary_frame_instrument import SignedSpan, mapped_flow, projected_flows
from cultiv._outer._four_response_constraints import flow_generator_circuit


_SHARED_CANDIDATE = (
    '.collab/checks/20261118-074022-280247/pytest-outer-diagnostic/shared_input_expanded_boundary_candidate.json',
    '9bd487986c2c75b77d80eaccaccb8e9eb45545213e012e7bdea0649807d399aa')


def _context(candidate_pin=None):
    rows, matrix, _, _, gate = bf._inputs()
    snap, window = audit._full_snapshot()
    candidate_pin = candidate_pin or (
        '.collab/checks/20261118-073021-459962/pytest-outer-diagnostic/expanded_boundary_candidate.json',
        '6b75fc96928a31414672b7b0c7516a109c9e9173078e91026bdb007f4b32b050')
    candidate = prior._read_bound(REPO_ROOT / candidate_pin[0], candidate_pin[1])
    assert candidate['inputs'] == rows['inputs'] == snap['inputs']
    rm = {int(j): (bf._mask(rs), s) for j, (rs, s) in candidate['record_map'].items()}
    g2sha = matrix['ledger_sha256']
    evidence = prior._read_bound(REPO_ROOT / 'code/.outer_locks/ccmp_f1/evidence/g2' / f'{g2sha}.json', g2sha)['out']
    keys = [json.dumps(q) for q in evidence['w_keys']]
    assert len(keys) == window.num_qubits <= gate.num_qubits
    meta = snap['recmeta']
    if isinstance(meta, list): meta = {str(i): v for i, v in enumerate(meta)}
    terminal = [(int(j), v) for j, v in meta.items() if v['phase'] in ('end', 'final')]
    data = [q for q in keys if not (isinstance(json.loads(q), list) and json.loads(q)[0] == 'R')]
    index = {q: i for i, q in enumerate(data)}
    n = len(data)
    operators = []
    for j, v in terminal:
        m = 0
        for q, p in v['pauli']:
            qi = index.get(json.dumps(q))
            if qi is not None:
                if p in 'ZY': m ^= 1 << qi
                if p in 'XY': m ^= 1 << (n + qi)
        operators.append(m)
    corrections, details = [], []
    for outrow in candidate['output_rows']:
        sol = solve([(m, int(j == outrow)) for (j, _), m in zip(terminal, operators)])
        assert sol['status'] == 'solved', (outrow, sol)
        v, x, z = sol['solution'], 0, 0
        for i, q in enumerate(data):
            if v >> i & 1: x |= 1 << keys.index(q)
            if v >> (n + i) & 1: z |= 1 << keys.index(q)
        original_records, original_sign = rows['rmap'][str(outrow)]
        correction = rm[outrow][0] ^ bf._mask(original_records)
        sign = rm[outrow][1] ^ original_sign
        corrections.append((x, z, correction, sign))
        details.append({'row': outrow, 'pauli_x': hex(x), 'pauli_z': hex(z),
                        'records': list(bits(correction)), 'sign': sign})
    assert all(not fs._anti(a[0], a[1], b[0], b[1]) for a in corrections for b in corrections)
    return rows, gate, window, rm, corrections, details


def test_expanded_frame_signed_instrument():
    rows, gate, window, rm, corrections, details = _context()
    wgen = fs.flows_stim(flow_generator_circuit(window))
    ggen = fs.flows_stim(flow_generator_circuit(gate))
    assert wgen['available'] and ggen['available']
    span = SignedSpan(ggen['flows'], gate.num_qubits)
    failures = []
    for i, f in enumerate(wgen['flows']):
        pulled = mapped_flow(f, rm, corrections)
        status = span.member(pulled)
        if status != 'signed':
            failures.append({'generator': i, 'flow': [hex(v) for v in f],
                             'mapped_flow': [hex(v) for v in pulled], 'membership': status})
    # Generator exploration is not the failure oracle: exact backward checks
    # independently certify the original valid relation and its failed image.
    for failure in failures[:8]:
        f = tuple(int(v, 16) for v in failure['flow'])
        pulled = tuple(int(v, 16) for v in failure['mapped_flow'])
        failure['ideal_exact_valid'] = fs.flow_holds(window, f)
        failure['mapped_exact_valid'] = fs.flow_holds(gate, pulled)
        assert failure['ideal_exact_valid'] and not failure['mapped_exact_valid']
    output = {'status': 'signed_instrument_diagnostic', 'full_goal_complete': False,
              'n_ideal_generators': len(wgen['flows']), 'n_gate_generators': len(ggen['flows']),
              'n_mapped_generator_failures': len(failures), 'failures': failures,
              'corrections': details, 'inputs': rows['inputs'],
              'source_sha256': prior._sha(Path(__file__).read_bytes()),
              'limitations': 'Success in this direction alone is not a complete instrument/production certificate.'}
    _metrics.record('boundary_frame_diagnostic_integrity_mismatch_count', 'expanded_frame_instrument', [], output)


def _shared_input_harness(gate, window):
    """Compare the BODY on the ideal code input, not two preparation channels.

The window prep items are noiseless test harnesses (not production gates).
build_ccmp inserts RX before their MPPs, whereas build_window does not. Remove
only those two test-harness RX instructions in this auxiliary circuit. The
body, recorded measurements, TICKs, terminal harness and physical source
circuit are byte-preserved. This does not validate a production input path.
"""
    def prefix(circuit):
        out, ticks = stim.Circuit(), 0
        for inst in flow_generator_circuit(circuit):
            if inst.name not in ('QUBIT_COORDS', 'SHIFT_COORDS', 'DETECTOR', 'OBSERVABLE_INCLUDE'):
                out.append(inst)
            if inst.name == 'TICK':
                ticks += 1
                if ticks == 2: break
        return out

    out, ticks, removed = stim.Circuit(), 0, []
    for inst in gate:
        if ticks < 2 and inst.name == 'RX':
            removed.append([t.value for t in inst.targets_copy()])
        else:
            out.append(inst)
        if inst.name == 'TICK': ticks += 1
    assert len(removed) == 2
    assert prefix(out) == prefix(window)
    assert out.num_measurements == gate.num_measurements and out.num_ticks == gate.num_ticks
    return out, removed


def _body_instrument(candidate_pin=None):
    rows, gate, window, rm, corrections, details = _context(candidate_pin)
    body_gate, removed = _shared_input_harness(gate, window)
    wgen = fs.flows_stim(flow_generator_circuit(window))
    ggen = fs.flows_stim(flow_generator_circuit(body_gate))
    assert wgen['available'] and ggen['available']
    span = SignedSpan(ggen['flows'], body_gate.num_qubits)
    failures = []
    for i, f in enumerate(wgen['flows']):
        pulled = mapped_flow(f, rm, corrections)
        status = span.member(pulled)
        if status != 'signed':
            failures.append({'generator': i, 'flow': [hex(v) for v in f],
                             'mapped_flow': [hex(v) for v in pulled], 'membership': status})
    for failure in failures[:8]:
        f = tuple(int(v, 16) for v in failure['flow'])
        pulled = tuple(int(v, 16) for v in failure['mapped_flow'])
        failure['ideal_exact_valid'] = fs.flow_holds(window, f)
        failure['mapped_exact_valid'] = fs.flow_holds(body_gate, pulled)
        assert failure['ideal_exact_valid'] and not failure['mapped_exact_valid']
    root = Path(os.environ['COLLAB_METRICS_FILE']).parent
    raw = str(body_gate).encode()
    (root / 'shared_input_body_gate.stim').write_bytes(raw)
    label = 'repaired_frame_body_instrument' if candidate_pin else 'expanded_frame_body_instrument'
    _metrics.record('boundary_frame_diagnostic_integrity_mismatch_count', label, [], {
        'status': 'body_instrument_diagnostic', 'full_goal_complete': False,
        'n_ideal_generators': len(wgen['flows']), 'n_gate_generators': len(ggen['flows']),
        'n_mapped_generator_failures': len(failures), 'failures': failures,
        'auxiliary_harness_only_rx_groups_removed': removed,
        'auxiliary_gate_sha256': prior._sha(raw), 'production_circuit_changed': False,
        'corrections': details, 'inputs': rows['inputs'],
        'source_sha256': prior._sha(Path(__file__).read_bytes()),
        'limitations': 'Shared code-input body only. Does not certify the actual production input, arbitrary preparation channels, or production/packing.'})
    return failures


def test_expanded_frame_shared_input_body_instrument():
    _body_instrument()


def test_repaired_frame_shared_input_body_instrument():
    assert not _body_instrument(_SHARED_CANDIDATE)


def test_repaired_frame_instrument_equality_and_causality():
    rows, gate, window, rm, corrections, details = _context(_SHARED_CANDIDATE)
    body_gate, _ = _shared_input_harness(gate, window)
    wgen = fs.flows_stim(flow_generator_circuit(window))['flows']
    ggen = fs.flows_stim(flow_generator_circuit(body_gate))['flows']
    projected = projected_flows(ggen, rm, corrections, gate.num_qubits, window.num_qubits)
    wb, gb = SignedSpan(wgen, window.num_qubits), SignedSpan(projected, window.num_qubits)
    missing = [i for i, f in enumerate(wgen) if gb.member(f) != 'signed']
    extra = [i for i, f in enumerate(projected) if wb.member(f) != 'signed']
    snap, _ = audit._full_snapshot()
    original = {int(j): (bf._mask(rs), s) for j, (rs, s) in rows['rmap'].items()}
    stage_ends = {}
    for j, meta in enumerate(snap['recmeta']):
        if meta['phase'] == 'body':
            stage = meta['label'].rsplit(':', 1)[0]
            stage_ends[stage] = max(stage_ends.get(stage, -1), original[j][0].bit_length() - 1)
    future, historical = [], []
    for j, meta in enumerate(snap['recmeta']):
        if meta['phase'] == 'body':
            stage = meta['label'].rsplit(':', 1)[0]
            if rm[j][0].bit_length() - 1 > stage_ends[stage]: future.append(j)
    for boundary, (lo, hi) in zip(snap['boundaries'], snap['segments']):
        for j in range(*boundary['records']):
            if any(not lo <= r < hi for r in bits(rm[j][0])): historical.append(j)
    # Output-frame parity is known before the noiseless terminal harness.
    body_end = min(r for j, meta in enumerate(snap['recmeta']) if meta['phase'] in ('end', 'final') for r in bits(original[j][0]))
    late_frames = [i for i, (_, _, m, _) in enumerate(corrections) if m.bit_length() > body_end]
    report = {'status': 'shared_input_conditional_instrument_comparison', 'full_goal_complete': False,
              'candidate_sha256': _SHARED_CANDIDATE[1], 'ideal_flow_rank': len(wb.pivots),
              'projected_gate_flow_rank': len(gb.pivots), 'missing_flows': missing, 'extra_flows': extra,
              'body_rows_using_future_stages': future, 'rows_outside_original_segments': historical,
              'output_frames_using_terminal_records': late_frames, 'corrections': details,
              'limitations': 'Independent complete-flow path and production transfer still required.'}
    _metrics.record('boundary_frame_diagnostic_integrity_mismatch_count', 'repaired_frame_equality_causality', [], report)
    assert not missing and not extra and not future and not historical and not late_frames, report


def _two_independent_paths(preterminal=False):
    rows, gate, window, rm, corrections, _ = _context(_SHARED_CANDIDATE)
    body_gate, _ = _shared_input_harness(gate, window)
    if preterminal:
        snap, _ = audit._full_snapshot()
        wend = next(j for j, m in enumerate(snap['recmeta']) if m['phase'] in ('end', 'final'))
        gend = min(r for j in range(wend, rows['n_records']) for r in rows['rmap'][str(j)][0])
        window, body_gate = _before_record(window, wend), _before_record(body_gate, gend)
        rm = {j: v for j, v in rm.items() if j < wend}
    summaries, spaces = {}, {}
    root = Path(os.environ['COLLAB_METRICS_FILE']).parent
    for name, circuit in [('ideal', window), ('shared_input_gate', body_gate)]:
        fs._progress('expanded_frame:independent_symbolic_start', circuit=name)
        # Original protected forward-symbolic path, with its original signed
        # products and hidden-reset elimination. No sampling substitute.
        symbolic = fs.flows_symbolic(circuit)
        assert symbolic['available'], symbolic.get('reason')
        generated = fs.flows_stim(flow_generator_circuit(circuit))
        assert generated['available']
        a = SignedSpan(symbolic['flows'], circuit.num_qubits)
        b = SignedSpan(generated['flows'], circuit.num_qubits)
        assert all(b.member(f) == 'signed' for f in symbolic['flows'])
        assert all(a.member(f) == 'signed' for f in generated['flows'])
        pauli_rank = fs.pauli_rank(symbolic['flows'], circuit.num_qubits)
        record_dim = len(a.pivots) - pauli_rank
        assert pauli_rank == fs.pauli_rank(generated['flows'], circuit.num_qubits)
        assert record_dim == symbolic['deterministic_measurements']
        raw = (json.dumps(symbolic, sort_keys=True) + '\n').encode()
        (root / f'{name}_symbolic_flows.json').write_bytes(raw)
        summaries[name] = {'signed_span_equal': True, 'rank': len(a.pivots), 'pauli_rank': pauli_rank,
                           'record_only_dimension': record_dim, 'deterministic_measurements': symbolic['deterministic_measurements'],
                           'symbolic_flows_sha256': prior._sha(raw)}
        spaces[name] = symbolic['flows']
        fs._progress('expanded_frame:independent_symbolic_complete', circuit=name, rank=len(a.pivots))
    projected = projected_flows(spaces['shared_input_gate'], rm, corrections, gate.num_qubits, window.num_qubits)
    a, b = SignedSpan(spaces['ideal'], window.num_qubits), SignedSpan(projected, window.num_qubits)
    assert all(a.member(f) == 'signed' for f in projected)
    assert all(b.member(f) == 'signed' for f in spaces['ideal'])
    label = 'repaired_frame_preterminal_two_path' if preterminal else 'repaired_frame_two_path'
    _metrics.record('boundary_frame_diagnostic_integrity_mismatch_count', label, [], {
        'status': 'complete_shared_input_instrument_only', 'full_goal_complete': False,
        'candidate_sha256': _SHARED_CANDIDATE[1], 'paths': summaries,
        'projected_signed_instrument_equal': True, 'production_circuit_changed': False,
        'limitations': 'This certifies the fixed diagnostic instance and shared-input body, not production transfer or all32/padding/packing.'})


def test_repaired_frame_two_independent_complete_paths():
    _two_independent_paths()


def test_repaired_frame_preterminal_two_independent_complete_paths():
    _two_independent_paths(preterminal=True)


def _before_record(circuit, end):
    out, cursor = stim.Circuit(), 0
    for inst in flow_generator_circuit(circuit):
        measurement = stim.gate_data(inst.name).produces_measurements
        if measurement and cursor == end: break
        out.append(inst)
        cursor += int(measurement)
    assert cursor == end == out.num_measurements
    return out


def test_repaired_frame_before_terminal_harness():
    rows, gate, window, rm, corrections, details = _context(_SHARED_CANDIDATE)
    shared, _ = _shared_input_harness(gate, window)
    snap, _ = audit._full_snapshot()
    wend = next(j for j, m in enumerate(snap['recmeta']) if m['phase'] in ('end', 'final'))
    gend = min(r for j in range(wend, rows['n_records']) for r in rows['rmap'][str(j)][0])
    wbody, gbody = _before_record(window, wend), _before_record(shared, gend)
    body_map = {j: v for j, v in rm.items() if j < wend}
    assert all(m.bit_length() <= gend for m, _ in body_map.values())
    assert all(m.bit_length() <= gend for _, _, m, _ in corrections)
    wgen = fs.flows_stim(wbody)['flows']
    ggen = fs.flows_stim(gbody)['flows']
    projected = projected_flows(ggen, body_map, corrections, gbody.num_qubits, wbody.num_qubits)
    a, b = SignedSpan(wgen, wbody.num_qubits), SignedSpan(projected, wbody.num_qubits)
    missing = [i for i, f in enumerate(wgen) if b.member(f) != 'signed']
    extra = [i for i, f in enumerate(projected) if a.member(f) != 'signed']
    _metrics.record('boundary_frame_diagnostic_integrity_mismatch_count', 'repaired_frame_preterminal', [], {
        'status': 'preterminal_instrument_diagnostic', 'full_goal_complete': False,
        'candidate_sha256': _SHARED_CANDIDATE[1], 'n_window_records': wend, 'n_gate_records': gend,
        'ideal_rank': len(a.pivots), 'projected_gate_rank': len(b.pivots),
        'missing_flows': missing, 'extra_flows': extra, 'corrections': details,
        'limitations': 'Fixed instance only; complete independent path and production-length transfer remain separate.'})
    assert not missing and not extra
