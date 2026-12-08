"""Complete signed, causal D4 frame instrument on the shared code input."""

import hashlib
import json
import os
from pathlib import Path

import pytest
import stim

from cultiv._outer import REPO_ROOT, _metrics
from cultiv._outer import _four_seam as fs
from cultiv._outer._boundary_frame_algebra import bits, solve
from cultiv._outer._boundary_frame_instrument import SignedSpan, projected_flows, mapped_flow
from cultiv._outer._four_response_constraints import flow_generator_circuit
from cultiv._outer._expanded_frame_instrument_test import _shared_input_harness, _before_record


def _context(origin=None, path=None):
    origin = origin or REPO_ROOT / '.collab/checks/20261118-105005-136691/pytest-outer-diagnostic'
    path = path or REPO_ROOT / '.collab/checks/20261118-105651-597474/pytest-outer-diagnostic/d4_frame_candidate.json'
    candidate = json.loads(path.read_text())
    for name, digest in candidate['inputs'].items():
        assert hashlib.sha256((origin / name).read_bytes()).hexdigest() == digest
    window = stim.Circuit((origin / 'd4_window_ideal.stim').read_text()).without_noise()
    gate = stim.Circuit((origin / 'd4_window_gate.stim').read_text()).without_noise()
    meta = json.loads((origin / 'd4_window_metadata.json').read_text())['recmeta']
    gmap = json.loads((origin / 'd4_window_mapping.json').read_text())
    rm = {int(j): (sum(1 << r for r in rs), s) for j, (rs, s) in candidate['record_map'].items()}
    original = {int(j): (sum(1 << r for r in rs), s) for j, (rs, s) in gmap['record_map'].items()}
    keys = [json.dumps(q) for q in gmap['keys'][:window.num_qubits]]
    data = [q for q in keys if json.loads(q)[0] != 'R']
    index = {q: i for i, q in enumerate(data)}
    n = len(data)
    terminal = [(j, v) for j, v in enumerate(meta) if v['phase'] in ('end', 'final')]
    operators = []
    for j, v in terminal:
        mask = 0
        for q, b in v['pauli']:
            i = index.get(json.dumps(q))
            if i is not None:
                if b in 'ZY': mask ^= 1 << i
                if b in 'XY': mask ^= 1 << (n+i)
        operators.append(mask)
    corrections, details = [], []
    for outrow in candidate['output_rows']:
        equations = [(m, int(j == outrow)) for (j, _), m in zip(terminal, operators)]
        sol = solve(equations)
        assert sol['status'] == 'solved', (outrow, sol)
        v = sol['solution']
        assert all(((m & v).bit_count() & 1) == rhs for m, rhs in equations)
        x = sum(1 << keys.index(q) for i, q in enumerate(data) if v >> i & 1)
        z = sum(1 << keys.index(q) for i, q in enumerate(data) if v >> (n+i) & 1)
        mask, sign = rm[outrow][0] ^ original[outrow][0], rm[outrow][1] ^ original[outrow][1]
        corrections.append((x, z, mask, sign))
        details.append({'row': outrow, 'x': hex(x), 'z': hex(z), 'records': list(bits(mask)), 'sign': sign})
    assert all(not fs._anti(a[0], a[1], b[0], b[1]) for a in corrections for b in corrections)
    stage_ends = {}
    for j, v in enumerate(meta):
        if v['phase'] == 'body':
            stage = v['label'].rsplit(':', 1)[0]
            stage_ends[stage] = max(stage_ends.get(stage, -1), original[j][0].bit_length()-1)
    future = [j for j, v in enumerate(meta) if v['phase'] == 'body'
              and rm[j][0].bit_length()-1 > stage_ends[v['label'].rsplit(':', 1)[0]]]
    wend = terminal[0][0]
    gend = min(r for j, _ in terminal for r in bits(original[j][0]))
    assert not future, future
    assert all(mask.bit_length() <= gend for _, _, mask, _ in corrections)
    shared, _ = _shared_input_harness(gate, window)
    return window, shared, rm, corrections, details, wend, gend, hashlib.sha256(path.read_bytes()).hexdigest()


def certify_complete_frame(folder, *, preterminal, origin=None, path=None):
    window, gate, rm, corrections, details, wend, gend, candidate_sha = _context(origin, path)
    if preterminal:
        window, gate = _before_record(window, wend), _before_record(gate, gend)
        rm = {j: v for j, v in rm.items() if j < wend}
    report = {'scope': 'complete shared-code-input instrument only; actual production input and P2 checked separately',
              'physical_acceptance': False, 'candidate_sha256': candidate_sha,
              'preterminal': preterminal, 'causal': True, 'corrections': details, 'paths': {}}
    def save():
        (folder / f'd4_frame_instrument_{preterminal}.json').write_text(json.dumps(report, indent=2)+'\n')
    save()
    spaces = {}
    for name, circuit in [('ideal', window), ('gate', gate)]:
        symbolic = fs.flows_symbolic(circuit)
        generated = fs.flows_stim(flow_generator_circuit(circuit))
        assert symbolic['available'] and generated['available']
        a, b = SignedSpan(symbolic['flows'], circuit.num_qubits), SignedSpan(generated['flows'], circuit.num_qubits)
        assert all(b.member(f) == 'signed' for f in symbolic['flows'])
        assert all(a.member(f) == 'signed' for f in generated['flows'])
        rank = fs.pauli_rank(symbolic['flows'], circuit.num_qubits)
        assert rank == fs.pauli_rank(generated['flows'], circuit.num_qubits)
        assert len(a.pivots)-rank == symbolic['deterministic_measurements']
        report['paths'][name] = {'signed_span_equal': True, 'rank': len(a.pivots), 'pauli_rank': rank,
                                  'record_only_dimension': len(a.pivots)-rank}
        spaces[name] = symbolic['flows']
        save()
    projected = projected_flows(spaces['gate'], rm, corrections, gate.num_qubits, window.num_qubits)
    a, b = SignedSpan(spaces['ideal'], window.num_qubits), SignedSpan(projected, window.num_qubits)
    missing = [i for i, f in enumerate(spaces['ideal']) if b.member(f) != 'signed']
    extra = [i for i, f in enumerate(projected) if a.member(f) != 'signed']
    report.update(missing=missing, extra=extra, projected_signed_instrument_equal=not missing and not extra,
                   ideal_rank=len(a.pivots), projected_rank=len(b.pivots))
    save()
    _metrics.record('four_d4_window_instrument_mismatch_count', f'd4_frame_instrument_{preterminal}',
                    ([f'{len(missing)} missing, {len(extra)} extra flows'] if missing or extra else []), report)
    return report


@pytest.mark.parametrize('preterminal', [True, False])
def test_complete_d4_frame_instrument(tmp_path, preterminal):
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    certify_complete_frame(folder, preterminal=preterminal)


def certify_frame_negatives(*, origin=None, path=None, sign_row=491):
    window, gate, rm, corrections, _, wend, gend, _ = _context(origin, path)
    window, gate = _before_record(window, wend), _before_record(gate, gend)
    rm = {j: v for j, v in rm.items() if j < wend}
    ideal = fs.flows_stim(flow_generator_circuit(window))
    actual = fs.flows_stim(flow_generator_circuit(gate))
    assert ideal['available'] and actual['available']
    span = SignedSpan(actual['flows'], gate.num_qubits)
    assert all(span.member(mapped_flow(f, rm, corrections)) == 'signed' for f in ideal['flows'])
    bad_sign = dict(rm)
    mask, sign = bad_sign[sign_row]
    bad_sign[sign_row] = (mask, sign ^ 1)
    variants = {'output_frame_deleted': (rm, []), 'body_sign_flipped': (bad_sign, corrections)}
    rejected = {}
    for name, (rows, frame) in variants.items():
        failure = next((f for f in ideal['flows'] if span.member(mapped_flow(f, rows, frame)) != 'signed'), None)
        assert failure is not None, name
        assert fs.flow_holds(window, failure)
        assert not fs.flow_holds(gate, mapped_flow(failure, rows, frame))
        rejected[name] = True
    _metrics.record('four_d4_window_negative_control_miss_count', 'd4_frame_negatives', [], rejected)
    return rejected


def test_d4_frame_negative_controls(tmp_path):
    certify_frame_negatives()
