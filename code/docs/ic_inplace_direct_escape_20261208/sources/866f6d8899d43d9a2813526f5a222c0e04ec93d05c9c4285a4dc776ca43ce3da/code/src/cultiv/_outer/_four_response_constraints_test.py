import random

import pytest
import stim

from cultiv._outer._four_response_constraints import parity_constraints, row_basis, flow_generator_circuit
from cultiv._outer import _four_seam as fs
from cultiv._outer._four_response_span_test import _record_kernel


def _all_parities_match(circuit):
    constraints = parity_constraints(circuit)
    flows = fs.flows_stim(flow_generator_circuit(circuit))
    assert flows['available']
    basis = _record_kernel(flows['flows'], circuit.num_qubits)
    assert len(basis) == circuit.num_measurements - len(row_basis(constraints)), str(circuit)
    for mask, sign in basis:
        assert fs._det_value(circuit, [r for r in range(circuit.num_measurements) if mask >> r & 1]) == sign, (str(circuit), mask, sign)
    for mask in range(1 << circuit.num_measurements):
        predicted = not any((m & mask).bit_count() & 1 for m in constraints)
        actual = fs._det_value(circuit, [r for r in range(circuit.num_measurements) if mask >> r & 1]) is not None
        assert predicted == actual, (str(circuit), mask, constraints)
    assert row_basis(constraints) == row_basis(constraints + constraints)


def test_backward_constraints_against_exact_all_parities():
    circuits = [
        'M 0', 'R 0\nM 0', 'RX 0\nM 0 0', 'M 0\nRX 0\nM 0',
        'RX 0\nMX !0\nZ 0\nMX 0', 'RY 0\nMY 0\nMRX 0\nMX 0',
        'R 0 1\nH 0\nCX 0 1\nMPP X0*X1 Z0*Z1',
        'MPP X0*X1\nMPP Z0\nMPP X0*X1',
        'MXX 0 1\nMYY 0 1\nMZZ 0 1', 'MPAD 0 1\nR 0\nMR 0',
        'R 0 1\nMPP X0 Z1', 'MR 0 0', 'MRX 0 0', 'MRY 0 0',
        'R 0\nREPEAT 2 {\nH 0\nM 0\n}',
    ]
    for text in circuits:
        _all_parities_match(stim.Circuit(text))
    rng = random.Random(17)
    for _ in range(24):
        circuit = stim.Circuit()
        for _ in range(10):
            name = rng.choice(['H', 'S', 'S_DAG', 'SQRT_X', 'SQRT_X_DAG', 'CX', 'CY', 'CZ', 'SWAP', 'R', 'RX', 'RY'])
            circuit.append(name, [0, 1] if stim.gate_data(name).is_two_qubit_gate else [rng.randrange(2)])
            if circuit.num_measurements < 5 and rng.randrange(3) == 0:
                circuit.append(rng.choice(['M', 'MX', 'MY', 'MR', 'MRX', 'MRY']), [rng.randrange(2)])
        circuit.append('M', [0, 1])
        _all_parities_match(circuit)


def test_backward_constraints_reject_unsupported_operations():
    for text in ['X_ERROR(0.1) 0', 'M 0\nCX rec[-1] 1']:
        with pytest.raises(ValueError):
            parity_constraints(stim.Circuit(text))


def test_input_and_reset_constraints_are_necessary():
    assert parity_constraints(stim.Circuit('M 0')) == [1]
    assert parity_constraints(stim.Circuit('RX 0\nM 0')) == [1]
    assert parity_constraints(stim.Circuit('R 0\nM 0')) == []
    assert parity_constraints(stim.Circuit('M 0\nM 0')) == [3]
