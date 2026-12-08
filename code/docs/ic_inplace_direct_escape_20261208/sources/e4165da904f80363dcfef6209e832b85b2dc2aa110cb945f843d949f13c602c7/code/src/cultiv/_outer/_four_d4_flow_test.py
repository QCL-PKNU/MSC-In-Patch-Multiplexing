"""Independent signed-span and unchanged-generator checks for flow adapters."""

import random
import stim

from cultiv._outer import _four_seam as fs
from cultiv._outer import _four_d4_flow as fast


def compare(circuit):
    old, new = fs.flows_symbolic(circuit), fast.flows_symbolic(circuit)
    assert old['available'] and new['available']
    assert sorted(old['flows']) == sorted(new['flows'])
    assert {k: v for k, v in old.items() if k != 'flows'} == {k: v for k, v in new.items() if k != 'flows'}
    reference = fs.flow_space(circuit)
    actual = fast.flow_space(circuit)
    assert reference['status'] == actual['status']
    assert {k: v for k, v in reference.items() if k != 'flows'} == {k: v for k, v in actual.items() if k != 'flows'}
    span = fast.SparseSpan(actual['flows'], circuit.num_qubits)
    slow = fs.SpanBasis(actual['flows'], circuit.num_qubits)
    for i, row in enumerate(actual['flows']):
        assert span.member(row) == slow.member(row) == 'signed'
        wrong = row[:5] + (row[5] ^ 1,)
        assert span.member(wrong) == slow.member(wrong) == 'opposite_sign'
        assert span.product((1 << i) | 1) == slow.product((1 << i) | 1)
    return actual['status']


def test_flow_adapter_resets_measurements_signs_and_hidden_variables():
    for text in [
        '', 'R 0\nM 0\nM !0\nX 0\nM 0\nR 0\nM 0',
        'RX 0\nR 1\nCX 0 1\nMXX 0 1\nMZZ 0 1\nRY 0\nMY 0',
        'H 0\nS 0\nCY 0 1\nMR !0\nMRX 1\nMRY 0\nMPP !X0*Z1 Y0*X1',
        'R 0 1\nMPAD 0 1 0\nM 0 1\nDEPOLARIZE1(0.1) 0\nH 0\nM 0',
        'REPEAT 20 {\nR 0\nRX 1\nCX 1 0\nM 0\nMX 1\nTICK\n}',
    ]:
        assert compare(stim.Circuit(text)) == 'complete'


def test_flow_adapter_random_clifford_instruments():
    rng = random.Random(72391)
    statuses = set()
    for _ in range(50):
        circuit = stim.Circuit()
        for _ in range(25):
            name = rng.choice(['R', 'RX', 'RY', 'M', 'MX', 'MY', 'MR', 'MRX', 'MRY', 'H', 'S', 'X', 'Y', 'CX', 'CZ', 'SWAP'])
            pair = name in ('CX', 'CZ', 'SWAP')
            circuit.append(name, rng.sample(range(4), 2 if pair else 1))
        statuses.add(compare(circuit))
    # The frozen completeness judge blocks some reset-heavy random circuits.
    # An adapter must preserve these refusals as well as certified results.
    assert statuses == {'complete', 'blocked'}


def test_flow_adapter_actual_d4_round():
    from pathlib import Path
    from cultiv._outer import _four_d4_candidate as candidate
    from cultiv._outer import _four_d4_realisation as realisation
    source = Path(__file__).resolve().parents[3] / 'docs/outer/d4_d3c0W_g3o0kB_distance_candidate_20261118.json'
    built = candidate.rebuild(source, d=3, c=0, side='W', cand='g3o0kB')
    realised = realisation.realise(built, full_instrument=False)
    assert realised['hardware']['ok']
    assert compare(realised['rc']['circuit']) == 'complete'
