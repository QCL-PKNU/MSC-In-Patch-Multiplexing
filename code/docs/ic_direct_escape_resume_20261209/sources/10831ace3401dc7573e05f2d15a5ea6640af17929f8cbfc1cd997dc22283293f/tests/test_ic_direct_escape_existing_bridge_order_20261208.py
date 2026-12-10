"""Only reverse the already present nearest-neighbor CX bridge gates."""
import pytest
import stim

from test_ic_direct_escape_existing_structure_20261208 import run_candidate


def test_reverse_bridge_restores_all_borrowed_qubits():
    from cultiv._construction._inplace_encoded_site_circuit import bridge_indices
    for length in range(1,48):
        for direction in (False,True):
            circuit=stim.Circuit()
            for k in reversed(bridge_indices(length)):
                circuit.append('CX',[k+1,k] if direction else [k,k+1])
            expected=stim.Circuit('CX '+(f'{length} 0' if direction else f'0 {length}'))
            assert stim.Tableau.from_circuit(circuit)==stim.Tableau.from_circuit(expected)


@pytest.mark.parametrize('key',['d3_D15_j0075','d5_D15_j0119','d5_D15_j0280'])
def test_reverse_bridge_physical(key):
    test_reverse_bridge_restores_all_borrowed_qubits()
    run_candidate(key,'reverse_bridges_syndrome_root',
        routing_options=dict(syndrome_root_only=True),round_options=dict(reverse_bridges=True))
