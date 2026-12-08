"""All approved window mechanisms on the actual production body schedule."""

import hashlib
import json
import os
import pytest
from pathlib import Path
from types import SimpleNamespace

from cultiv._outer import REPO_ROOT, _four_seam as fs, _four_seam_test as oracle
from cultiv._outer._four_d4_case_validation_test import load_case_context
from cultiv._outer._boundary_frame_algebra import bits


@pytest.mark.parametrize('c', [1, 2, 3])
def test_other_actual_body_every_response(tmp_path, c):
    ctx = load_case_context(c)
    window, gate, gm, rm = (ctx[k] for k in ('window', 'gate', 'gmap', 'record_map'))
    p2 = json.loads((REPO_ROOT/f"code/docs/outer/d4_{ctx['case_name']}_P2_certificate_20261118.json").read_text())
    assert p2['window_sha256'] == hashlib.sha256(str(window['circuit']).encode()).hexdigest()
    assert p2['all_pass'] and p2['required'] == 15
    assert set(p2['observables']) == {'0', '1', '2', '3'}
    assert all(row['L'] == row['U'] == 15 and row['witness_verified'] for row in p2['observables'].values())
    key = lambda q: tuple(q) if isinstance(q, list) else q
    keys = [key(q) for q in gm['keys']]
    built = dict(window, space=SimpleNamespace(qubits=keys[:window['circuit'].num_qubits]),
                 n_records=window['circuit'].num_measurements)
    ledger = fs.window_mechanisms(built)
    data = [e for e in ledger['ledger'] if e['id'][0] == 'data']
    locations = [(ctx['tick_map'][gm['tick_of_slice'][e['id'][1]]], keys.index(key(e['id'][2])), e['id'][3]) for e in data]
    engine = oracle._f1_flip_engine(fs.one_record_per_instruction(gate), locations)
    assert engine['ok'], engine
    expected = oracle._f1_w_vectors(ledger, [json.dumps(e['id']) for e in data])
    relations = [(('D', i), d['records']) for i, d in enumerate(window['detectors'])]
    relations += [(('L', i), m) for i, m in sorted(window['observables'].items())]
    masks = {}
    for tag, original in relations:
        value = 0
        for j in bits(original):
            for r in rm[j][0]:
                value ^= 1 << r
        masks[tag] = value
    bad = [tag for tag, mask in masks.items() if oracle._f1_rvec(engine, mask) != expected.get(tag, 0)]
    assert not bad, bad
    selected = list(range(max(0, len(data)-16), len(data)))
    sample_expected = oracle._f1_w_vectors(ledger, [json.dumps(data[i]['id']) for i in selected])
    negatives = {}
    for label, tamper in [('wrong_qubit', {'qubit_shift': 1}), ('wrong_record', {'record_shift': 1})]:
        changed = oracle._f1_flip_engine(fs.one_record_per_instruction(gate), [locations[i] for i in selected], tamper=tamper)
        assert changed['ok']
        negatives[label] = any(oracle._f1_rvec(changed, m) != sample_expected.get(tag, 0) for tag, m in masks.items())
        assert negatives[label], label
    detectors = [set(bits(masks['D', i])) for i in range(len(window['detectors']))]
    observables = [(i, set(bits(masks['L', i]))) for i in window['observables']]
    measurement = [e for e in ledger['ledger'] if e['id'][0] == 'meas']
    for e in measurement:
        records = [ctx['permutation'][r] for r in ctx['candidate']['F_j'][str(e['id'][1])]]
        assert fs._record_response(detectors, observables, records) == tuple(map(tuple, e['response']))
    report = {'scope': 'unchanged phenomenological window mechanisms on actual physical body schedule',
              'program_digest': ctx['program_digest'],
              'comparison_circuit_sha256': hashlib.sha256(str(gate).encode()).hexdigest(),
              'data_mechanisms': len(data), 'measurement_mechanisms': len(measurement),
              'relations': len(relations), 'data_mismatches': bad, 'measurement_mismatches': [],
              'slice_tick_map': ctx['tick_map'], 'physical_body_atoms': ctx['event_map'].get('atoms', ctx['event_map'].get('actual_atoms')),
              'negative_controls_rejected': negatives, 'unchanged_P2_exact_distances': [15, 15, 15, 15],
              'production_acceptance': False, 'gate_level_noise_certificate': False}
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    (folder/f"d4_d3c{c}{ctx['side']}_actual_body_responses.json").write_text(json.dumps(report, indent=2)+'\n')
