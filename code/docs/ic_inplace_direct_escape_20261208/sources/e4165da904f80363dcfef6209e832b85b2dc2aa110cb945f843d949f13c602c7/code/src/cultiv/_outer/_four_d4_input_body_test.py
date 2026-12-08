"""Compose actual pre-merge channel with the fully signed D4 body map.

Only the four logical reference measurements and optional terminal readout
are virtual harness operations. All449 code-preparation MPPs on the actual
side are removed and replaced by their proven real prefix record parities.
This verifies the noiseless channel bridge, not full noise-policy adoption.
"""

import hashlib
import json
import os
from pathlib import Path

import pytest
import stim

from cultiv._outer import REPO_ROOT, _four_seam as fs, _four_interface as fi
from cultiv._outer import _four_d4_body_context as body, _four_d4_prefix as prefix, _four_d4_flow as fast
from cultiv._outer import _four_d4_frame_instrument_test as certificate
from cultiv._outer._boundary_frame_algebra import bits
from cultiv._outer._boundary_frame_instrument import SignedSpan, mapped_flow
from cultiv._outer._four_d4_projection import project_affine_records
from cultiv._outer._four_response_constraints import flow_generator_circuit
from cultiv._outer._expanded_frame_instrument_test import _shared_input_harness, _before_record


def composition_context(*, preterminal, supplied=None):
    if supplied is None:
        ctx = body.load_context()
        physical = json.loads((body.BODY_ORIGIN/'d4_actual_body_records.json').read_text())
        program = json.loads((body.BODY_ORIGIN/'d4_body_audited_program.json').read_text())
        mapping = json.loads((REPO_ROOT/'.collab/checks/20261118-142740-140449/pytest-outer-diagnostic/d4_actual_global_record_map.json').read_text())
        signs = json.loads((REPO_ROOT/'.collab/checks/20261118-142347-646084/pytest-outer-diagnostic/d4_actual_input_stabilizer_signs.json').read_text())
        assert signs['program_digest'] == mapping['program_digest'] == ctx['program_digest']
        pn = stim.Circuit((body.BODY_ORIGIN/'actual_snapshot_0.stim').read_text())
        side = 'W'
        window_context = certificate._context()
    else:
        ctx, physical, program, mapping, signs, pn, side, window_context = supplied
        assert signs['program_digest'] == mapping['program_digest'] == ctx['program_digest']
    pre = prefix.cut_layers(pn, signs['layer'])
    assert hashlib.sha256(str(pre).encode()).hexdigest() == signs['prefix_sha256']
    npre = pre.num_measurements
    assert npre == signs['n_prefix_records']
    key = lambda q: tuple(q) if isinstance(q, list) else q
    keys = {key(q): i for i, q in enumerate(ctx['gmap']['keys'])}
    glob_to_pn = {int(q): r for q, r in mapping['qubit_map'].items()}
    qmap = {glob_to_pn[i]: keys[fi._map_q(key(q), fi._FWD[side])]
            for q, i in physical['q2i'] if i in glob_to_pn}
    assert len(qmap) == len(set(qmap.values())) == pn.num_qubits
    physical_pre = fs.to_work(fs.remap_circuit(pre, qmap), program['frame']['relabel'])
    window, _, _, old_corrections, _, wend, gend, _ = window_context
    shared, _ = _shared_input_harness(ctx['gate'], window)
    if preterminal:
        window, shared = _before_record(window, wend), _before_record(shared, gend)
    original = ctx['gmap']['record_map']
    replacements = {}
    for row in signs['verified_rows']:
        records, sign = original[row['window_row']]
        assert len(records) == 1 and records[0] < 453
        replacements[records[0]] = sum(1 << r for r in row['pn_records']), row['sign'] ^ sign
    assert len(replacements) == 449
    gate = physical_pre.copy()
    cursor, virtual = 0, []
    for inst in flow_generator_circuit(shared):
        count = stim.Circuit(str(inst)).num_measurements
        assert count <= 1
        if count and cursor in replacements:
            assert cursor < 453 and inst.name == 'MPP'
        else:
            if count:
                replacements[cursor] = 1 << gate.num_measurements, 0
                if cursor < 453:
                    virtual.append(cursor)
            gate.append(inst)
        cursor += count
    assert virtual == [224, 225, 451, 452]
    assert gate.num_measurements == npre+shared.num_measurements-449
    def move(mask, sign=0):
        out = 0
        for r in bits(mask):
            m, s = replacements[r]
            out ^= m
            sign ^= s
        return out, sign
    rows = {j: (1 << j, 0) for j in range(npre)}
    for j, (rs, sign) in ctx['record_map'].items():
        if j < window.num_measurements:
            rows[npre+j] = move(sum(1 << r for r in rs), sign)
    assert len(rows) == npre+window.num_measurements
    corrections = []
    for x, z, mask, sign in old_corrections:
        permuted = sum(1 << ctx['permutation'][r] for r in bits(mask))
        mask, sign = move(permuted, sign)
        corrections.append((x, z, mask, sign))
    keep = ctx['window']['circuit'].num_qubits
    ideal = physical_pre+window
    return ideal, gate, rows, corrections, keep, {
        'program_digest': ctx['program_digest'], 'actual_prefix_records': npre,
        'actual_prefix_ticks': physical_pre.num_ticks,
        'actual_prefix_sha256': signs['prefix_sha256'], 'real_input_sign_rows': 449,
        'virtual_reference_rows': virtual, 'virtual_code_preparations_on_actual_side': 0,
        'preterminal': preterminal,
        'scope': 'complete signed actual pre-merge channel plus body, with four shared logical references; terminal readout only when requested',
        'production_acceptance': False, 'upstream_noise_policy_verified': False}


def certify_signed_composition(folder, *, preterminal, supplied=None):
    ideal, gate, rows, corrections, keep, report = composition_context(preterminal=preterminal, supplied=supplied)
    path = folder/f'd4_actual_input_body_{preterminal}.json'
    def save():
        path.write_text(json.dumps(report, indent=2)+'\n')
    report['paths'] = {}
    spaces = {}
    for name, circuit in [('ideal', ideal), ('actual', gate)]:
        result = fast.flow_space(flow_generator_circuit(circuit))
        report['paths'][name] = {k: v for k, v in result.items() if k not in ('flows', 'stim_flows')}
        report['paths'][name]['circuit_sha256'] = hashlib.sha256(str(circuit).encode()).hexdigest()
        save()
        assert result['status'] == 'complete', result.get('reason')
        spaces[name] = result['flows']
    identity = {j: (1 << j, 0) for j in range(ideal.num_measurements)}
    ideal_flows = project_affine_records(spaces['ideal'], identity, [], ideal.num_qubits, keep)
    actual_flows = project_affine_records(spaces['actual'], rows, corrections, gate.num_qubits, keep)
    a, b = SignedSpan(ideal_flows, keep), SignedSpan(actual_flows, keep)
    missing = [i for i, f in enumerate(ideal_flows) if b.member(f) != 'signed']
    extra = [i for i, f in enumerate(actual_flows) if a.member(f) != 'signed']
    report.update(ideal_rank=len(a.pivots), actual_rank=len(b.pivots), missing=missing, extra=extra,
                  complete_signed_composition_equal=not missing and not extra)
    save()
    assert not missing and not extra
    # Flipping an actual input parity must be detected by the complete map.
    raw_span = SignedSpan(spaces['actual'], gate.num_qubits)
    bad = dict(rows)
    j = report['actual_prefix_records']
    bad[j] = rows[j][0], rows[j][1] ^ 1
    witness = next((f for f in ideal_flows if raw_span.member(mapped_flow(f, bad, corrections)) != 'signed'), None)
    assert witness is not None
    assert fs.flow_holds(ideal, witness)
    assert not fs.flow_holds(gate, mapped_flow(witness, bad, corrections))
    report['wrong_input_sign_rejected'] = True
    save()


@pytest.mark.parametrize('preterminal', [True, False])
def test_actual_input_and_body_complete_signed_composition(tmp_path, preterminal):
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    certify_signed_composition(folder, preterminal=preterminal)


def certify_input_body_mechanisms(folder, *, supplied=None):
    """Bind declared window errors to real input parities; no upstream claim."""
    from types import SimpleNamespace
    from cultiv._outer import _four_seam_test as oracle
    _, gate, rows, _, _, report = composition_context(preterminal=False, supplied=supplied)
    ctx = body.load_context() if supplied is None else supplied[0]
    window, gm = ctx['window'], ctx['gmap']
    key = lambda q: tuple(q) if isinstance(q, list) else q
    keys = [key(q) for q in gm['keys']]
    ledger = fs.window_mechanisms(dict(window, space=SimpleNamespace(qubits=keys[:window['circuit'].num_qubits]),
                                       n_records=window['circuit'].num_measurements))
    data = [e for e in ledger['ledger'] if e['id'][0] == 'data']
    offset, npre = report['actual_prefix_ticks'], report['actual_prefix_records']
    locations = [(offset+ctx['tick_map'][gm['tick_of_slice'][e['id'][1]]], keys.index(key(e['id'][2])), e['id'][3])
                 for e in data]
    engine = oracle._f1_flip_engine(fs.one_record_per_instruction(gate), locations)
    assert engine['ok'], engine
    expected = oracle._f1_w_vectors(ledger, [json.dumps(e['id']) for e in data])
    relations = [(('D', i), d['records']) for i, d in enumerate(window['detectors'])]
    relations += [(('L', i), m) for i, m in sorted(window['observables'].items())]
    masks = {}
    for tag, records in relations:
        mask = 0
        for j in bits(records):
            mask ^= rows[npre+j][0]
        masks[tag] = mask
    bad = [tag for tag, mask in masks.items() if oracle._f1_rvec(engine, mask) != expected.get(tag, 0)]
    assert not bad, bad
    detectors = [set(bits(masks['D', i])) for i in range(len(window['detectors']))]
    observables = [(i, set(bits(masks['L', i]))) for i in window['observables']]
    measurement = [e for e in ledger['ledger'] if e['id'][0] == 'meas']
    for e in measurement:
        old = ctx['candidate']['F_j'][str(e['id'][1])]
        assert all(r >= 453 for r in old), 'measurement mechanism requires a virtual preparation record'
        actual = [npre+ctx['permutation'][r]-449 for r in old]
        assert fs._record_response(detectors, observables, actual) == tuple(map(tuple, e['response']))
    counts = {}
    for e in data:
        counts[e['id'][1]] = counts.get(e['id'][1], 0)+1
    report.update(data_mechanisms=len(data), measurement_mechanisms=len(measurement), relations=len(relations),
                  data_count_by_window_slice=counts, data_mismatches=[], measurement_mismatches=[],
                  initial_harness_slice_mechanisms=sum(v for k, v in counts.items() if k < 2),
                  physical_body_slice_mechanisms=sum(v for k, v in counts.items() if k >= 2),
                  noise_scope='Declared window slices only. Initial slices retain the logical-reference comparison harness; this does not add or certify noise throughout the actual upstream premerge interval.')
    (folder/'d4_actual_input_body_mechanisms.json').write_text(json.dumps(report, indent=2)+'\n')


def test_actual_input_body_declared_mechanism_transport(tmp_path):
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    certify_input_body_mechanisms(folder)
