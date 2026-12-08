import itertools
import json
import os
from pathlib import Path
import pytest
import stim
from cultiv._outer import _four_three_ancilla as three, _four_d4 as d4, _four_seam as fs, _metrics


def fixture(shift=0):
    path = ((0, 0), (.5, .5), (1, 1))
    supports = (((-.5, -.5), (-.5, .5), (.5, -.5)), ((0, 1), (1, 0)),
                ((.5, 1.5), (1.5, .5), (1.5, 1.5)))
    move = lambda q: (q[0]+shift, q[1]+shift)
    return three.Primitive(tuple(map(move, path)), tuple(tuple(map(move, s)) for s in supports))


def build(p, basis):
    return p.circuit(basis=basis, strip=p.support, region=p.support | p.ancillas, live_data=p.support)


def test_three_ancilla_complete_signed_instruments():
    reports = []
    for shift in (0, .5):
        full = fixture(shift)
        for bits in itertools.product(range(8), range(4), range(8)):
            if not any(bits):
                continue
            p = three.Primitive(full.path, tuple(tuple(q for j, q in enumerate(s) if b >> j & 1)
                                                for s, b in zip(full.supports, bits)))
            for basis in ('X', 'Z'):
                built = build(p, basis)
                report = three.verify_primitive(built)
                assert report['ok'], (p, basis, report)
                assert built['circuit'].num_ticks <= 19
                assert built['circuit'].num_measurements == 3
                for layer in fs.layers(built['circuit']):
                    used = []
                    for inst in layer:
                        if inst.name == 'QUBIT_COORDS':
                            continue
                        used.extend(t.value for t in inst.targets_copy())
                        if inst.name == 'CX':
                            assert d4.adjacent(*(built['positions'][t.value] for t in inst.targets_copy()))
                        if inst.name in ('R', 'RX'):
                            assert all(built['positions'][t.value] in p.ancillas for t in inst.targets_copy())
                    assert len(used) == len(set(used))
                reports.append({'basis': basis, 'shift': shift, 'bits': bits, **report})
    assert len(reports) == 1020
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    (folder/'three_ancilla_primitive.json').write_text(json.dumps(reports, indent=2)+'\n')
    _metrics.record('four_three_ancilla_primitive_mismatch_count','complete_signed',[],
                    {'cases': len(reports), 'two_independent_paths': True, 'physical_acceptance': False})


def test_three_ancilla_wrong_gate_sign_record_controls():
    p = fixture()
    for basis in ('X', 'Z'):
        built = build(p, basis)
        assert three.verify_primitive(built)['ok']
        # Every single omitted CNOT must be detected, including both partial-parity uncomputes.
        for omitted in range(sum(inst.name == 'CX' for inst in built['circuit'])):
            circ, seen = stim.Circuit(), 0
            for inst in built['circuit']:
                if inst.name == 'CX':
                    seen += 1
                    if seen-1 == omitted:
                        continue
                circ.append(inst)
            assert not three.verify_primitive(dict(built, circuit=circ))['ok'], (basis, omitted)
        # Inverting any of three recorded results must fail signed equivalence or zero-auxiliary checks.
        for flip in range(3):
            circ, seen = stim.Circuit(), 0
            for inst in built['circuit']:
                if inst.name in ('M', 'MX'):
                    targets = []
                    for t in inst.targets_copy():
                        targets.append(stim.target_inv(t.value) if seen == flip else t)
                        seen += 1
                    circ.append(inst.name, targets)
                else:
                    circ.append(inst)
            assert not three.verify_primitive(dict(built, circuit=circ))['ok']
        for wrong in ({1: (1, 0)}, {2: (1, 0)}, {0: (1, 1)}):
            assert not three.verify_primitive(dict(built, record_map=wrong))['ok']
    with pytest.raises(ValueError, match='live or occupied'):
        p.circuit(basis='Z', strip=p.support, region=p.support | p.ancillas,
                  live_data=p.support | {p.path[2]})
    with pytest.raises(ValueError, match='disjoint'):
        three.Primitive(p.path, (p.supports[0], p.supports[1], p.supports[0])).validate(
            strip=p.support, region=p.support | p.ancillas, live_data=p.support)
    with pytest.raises(ValueError, match='reservation'):
        p.circuit(basis='X', strip=p.support, region=p.support, live_data=p.support)
