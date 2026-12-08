import copy

import pytest
import stim

from cultiv._outer import _four_packing as packing
from cultiv._outer._four_packing_projection import verify_projection, verify_frame_projection
from cultiv._outer._four_d4_packing_test import check_projection


def example():
    a = stim.Circuit('''R 0 1
        X_ERROR(0.125) 0
        M !0
        TICK
        CX rec[-1] 1
        M 1
        SHIFT_COORDS(2, 3)
        DETECTOR(1, 4) rec[-1] rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
    ''')
    b = stim.Circuit('RX 0\nZ_ERROR(0.2) 0\nTICK\nMX 0\nDETECTOR(7) rec[-1]')
    units = {'a': {'circuit': a, 'positions': {0: (0, 0), 1: (1, 0)}},
             'b': {'circuit': b, 'positions': {0: (0, 0)}}}
    placements = {'a': {'translation': (0, 0), 'start_tick': 1},
                  'b': {'translation': (3, 0), 'start_tick': 0}}
    return units, placements, packing.pack_circuits(units, placements)


def test_streaming_projection_agrees_with_materialized_oracle():
    units, places, packed = example()
    old = check_projection(units, places, packed)
    report = verify_projection(units, places, packed)
    assert report['atoms'] == {name: row['atoms'] for name, row in old.items()}
    lean = packing.pack_circuits(units, places, collect_origins=False)
    assert not lean['origins'] and packed['origins']
    assert all(lean[k] == packed[k] for k in packed if k != 'origins')


def test_output_frames_preserve_every_bit_assignment_and_reject_tampering():
    _, _, packed = example()
    frames = {'a': [{'row': 7, 'pauli': [[1, 'Y']], 'records': [0, 1], 'sign': 1}],
              'b': [{'row': 7, 'pauli': [[0, 'X']], 'records': [0], 'sign': 0}]}
    out = packing.pack_output_frames(frames, packed)
    assert verify_frame_projection(frames, out, packed)['corrections'] == 2
    for bits in range(8):
        for name in frames:
            old, new = frames[name][0], out[name][0]
            a = old['sign'] ^ (sum((bits >> packed['record_maps'][name][r]) & 1 for r in old['records']) % 2)
            b = new['sign'] ^ (sum((bits >> r) & 1 for r in new['records']) % 2)
            assert a == b
    for field, value in [('sign', 0), ('records', []), ('pauli', [[0, 'Z']]),
                         ('records', [packed['record_maps']['b'][0]]),
                         ('pauli', [[packed['qubit_maps']['b'][0], 'Y']])]:
        bad = copy.deepcopy(out)
        bad['a'][0][field] = value
        with pytest.raises(ValueError):
            verify_frame_projection(frames, bad, packed)
    for field, value in [('records', [-1]), ('records', [2]), ('pauli', [[99, 'X']]),
                         ('pauli', [[0, 'X'], [0, 'Z']]), ('sign', 2)]:
        bad = copy.deepcopy(frames)
        bad['a'][0][field] = value
        with pytest.raises(ValueError):
            packing.pack_output_frames(bad, packed)


def test_projection_rejects_physical_record_annotation_and_map_tampering():
    units, places, packed = example()
    edits = [('X_ERROR(0.125)', 'X_ERROR(0.25)'), ('CX rec[-2]', 'CX rec[-1]'),
             ('M !0', 'M 0'), ('DETECTOR(3, 7, 0)', 'DETECTOR(4, 7, 0)')]
    text = str(packed['circuit'])
    for before, after in edits:
        assert before in text
        with pytest.raises(ValueError):
            verify_projection(units, places, dict(packed, circuit=stim.Circuit(text.replace(before, after, 1))))
    for extra in ('X 0', 'CX 0 2', 'QUBIT_COORDS(100, 100) 3\nX 3', 'TICK'):
        with pytest.raises(ValueError):
            verify_projection(units, places, dict(packed, circuit=packed['circuit']+stim.Circuit(extra)))
    bad = copy.deepcopy(packed)
    bad['record_maps']['a'][0] = bad['record_maps']['b'][0]
    with pytest.raises(ValueError, match='bijection'):
        verify_projection(units, places, bad)


def test_projection_keeps_constant_records_sweeps_products_and_noise_chains():
    source = stim.Circuit('''R 0 1
        MPAD 0 1
        CX sweep[0] 0
        E(0.1) X0
        ELSE_CORRELATED_ERROR(0.2) X1
        TICK
        MPP X0*X1 Z0*Z1
        DETECTOR rec[-1] rec[-3]
        OBSERVABLE_INCLUDE(0) rec[-2]
    ''')
    units = {name: {'circuit': source, 'positions': {0: (0, 0), 1: (1, 0)}} for name in ('a', 'b')}
    places = {name: {'translation': (4*j, 0), 'start_tick': j} for j, name in enumerate(units)}
    packed = packing.pack_circuits(units, places)
    assert verify_projection(units, places, packed)['records'] == 8
    bad = dict(packed, circuit=stim.Circuit(str(packed['circuit']).replace('sweep[1]', 'sweep[0]')))
    with pytest.raises(ValueError, match='crosses units'):
        verify_projection(units, places, bad)
