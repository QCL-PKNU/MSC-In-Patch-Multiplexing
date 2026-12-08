import copy
import hashlib
import json
import os
from pathlib import Path

import pytest
import stim

from cultiv._outer import REPO_ROOT, _metrics
from cultiv._outer._four_d4_retry_transport import transport
from cultiv._outer._four_d4_full_program_test import CASES
from cultiv._outer._four_d4_prefix_evidence import verified_prefix_evidence


def fixture():
    old = {'program_digest': 'old', 'table': {'T_success': 0}, 'n_records': 1,
           'marks': {'B_split_end': 1}, 'segments': {}, 'frame': {}, 'contract': {}, 'n_qubits': 1, 'assembly': {}}
    new = dict(old, program_digest='new', table={'T_success': 6}, n_records=3, marks={'B_split_end': 7})
    body = {'program_sha256': 'old', 'q2i': [[[0, 0], 0]],
            'ops': [{'name': 'M', 'targets': [0], 'args': [], 'layer': 0, 'record_base': 0, 'n_records': 1}]}
    new_body = dict(body, program_sha256='new', ops=[dict(body['ops'][0], layer=6, record_base=2)])
    return [old, new, body, new_body, stim.Circuit('M 0'), stim.Circuit('TICK\n'*6+'M 0'),
            [{'pauli': [[0, 'Z']], 'b': 1, 'records': '0x1'}],
            [{'pauli': [[0, 'Z']], 'b': 1, 'records': '0x4'}],
            [{'pauli': [[0, 'X']], 'sign': 1, 'records': [0], 'row': 4}]]


def test_exact_transport_and_frame_parity():
    result = transport(*fixture())
    assert result['equivalent'] and result['output_frame'][0]['records'] == [2]
    assert result['output_frame'][0]['sign'] == 1


@pytest.mark.parametrize('fault', ['gate', 'body_record', 'input_record', 'input_sign', 'geometry',
                                  'extra_gate', 'h2', 'boundary', 'unproduced_frame_record', 'phase'])
def test_transport_rejects_mutations(fault):
    args = fixture()
    if fault == 'gate': args[3]['ops'][0]['name'] = 'MX'
    elif fault == 'body_record': args[3]['ops'][0]['record_base'] += 1
    elif fault == 'input_record': args[7][0]['records'] = '0x2'
    elif fault == 'input_sign': args[7][0]['b'] ^= 1
    elif fault == 'geometry': args[3]['q2i'] = [[[1, 0], 0]]
    elif fault == 'extra_gate': args[5] = stim.Circuit('H 0') + args[5]
    elif fault == 'h2': args[5].append('H', [0])
    elif fault == 'boundary': args[1]['marks']['B_split_end'] += 1
    elif fault == 'unproduced_frame_record': args[8][0]['records'] = [1]
    elif fault == 'phase': args[1]['table']['T_success'] = 5
    with pytest.raises(ValueError): transport(*args)


RETRY_CHECKS = ['20261118-224011-462943', '20261118-224156-776416',
                '20261118-224157-213235', '20261118-224157-163741']


@pytest.mark.parametrize('c,side,colour,check,name,pin', CASES, ids=['c0', 'c1', 'c2', 'c3'])
def test_actual_retry_signed_transport(tmp_path, c, side, colour, check, name, pin):
    old = REPO_ROOT/f'.collab/checks/{check}/pytest-outer-diagnostic'
    new = REPO_ROOT/f'.collab/checks/{RETRY_CHECKS[c]}/pytest-outer-diagnostic'
    read = lambda folder, filename: json.loads((folder/filename).read_text())
    original, actual = read(old, name), read(new, f'd4_d3c{c}{side}_retry1.json')
    assert original['program_digest'] == pin
    assert actual['program_flow']['ok'] and actual['restart_certificate']['ok']
    prefix = stim.Circuit.from_file(new/'actual_prefix.stim')
    relations = read(new, 'actual_prefix_relations.json')
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    evidence = {'status': 'actual_prefix_verified_not_production_adopted',
        'check': RETRY_CHECKS[c], 'contract': read(new, 'actual_prefix_contract.json'),
        'snapshot': read(new, 'actual_snapshot_0.json'),
        'inputs': {f: hashlib.sha256((new/f).read_bytes()).hexdigest()
                   for f in ('actual_prefix.stim', 'actual_prefix_relations.json')}}
    certificate = folder/f'd3c{c}{side}_retry1_prefix_certificate.json'
    certificate.write_text(json.dumps(evidence, indent=2)+'\n')
    verified_prefix_evidence(prefix, [dict(r, records=int(r['records'], 16)) for r in relations],
                             certificate=certificate, sha256=hashlib.sha256(certificate.read_bytes()).hexdigest())
    if c == 0:
        frame_path = REPO_ROOT/'code/docs/outer/d4_d3c0W_actual_global_frame_candidate_20261118.json'
        key = 'physical_output_frame'
    else:
        frame_check = {1: '20261118-185023-449007', 2: '20261118-210039-842562', 3: '20261118-210629-979776'}[c]
        frame_path = REPO_ROOT/f'.collab/checks/{frame_check}/pytest-outer-diagnostic/d4_actual_physical_output_frame.json'
        key = 'output_frame'
    frame = json.loads(frame_path.read_text())
    assert frame['program_digest'] == pin
    result = transport(original, actual, read(old, 'd4_actual_body_records.json'), read(new, 'd4_actual_body_records.json'),
        stim.Circuit.from_file(old/('actual_snapshot_0.stim' if c == 0 else 'actual_snapshot_1.stim')),
        stim.Circuit.from_file(new/'actual_snapshot_1.stim'),
        read(old, 'actual_prefix_relations.json'), relations, frame[key])
    result.update(fresh_actual_prefix_verified=True, source_frame_sha256=hashlib.sha256(frame_path.read_bytes()).hexdigest(),
                  source_program_check=check, retry_program_check=RETRY_CHECKS[c],
                  scope='exact complete signed P-N instrument and output frame transport, conditioned on freshly verified retry prefix')
    (folder/f'd3c{c}{side}_retry1_signed_transport.json').write_text(json.dumps(result, indent=2)+'\n')
    _metrics.record('four_d4_retry_signed_transport_mismatch_count', f'd3c{c}{side}', [], result)
