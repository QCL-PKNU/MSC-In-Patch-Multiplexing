"""Compare the exact factored decider with the unchanged original oracle."""
import itertools
import pytest
import stim
from cultiv._outer import _four_d4_factor as factor, _four_d4_flow as original
from cultiv._outer._four_d4_prefix_factored import verify_prefix_relations


@pytest.mark.parametrize('text',[
    'R 0 1\nX 0 1\nM 0 1',
    'RX 0\nR 1\nCX 0 1\nM 1',
    'RX 0 1\nMPP Z0*Z1',
    'R 0\nM !0\nMPAD 1 0',
    'R 0 1\nM 0\nCX rec[-1] 1\nM 1'])
def test_exact_factored_matches_original_all_small_relations(text):
    circuit = stim.Circuit(text)
    # Controlled prefix is outside the legacy exact-flow contract; both
    # implementations must report the same unsupported path, never accept it.
    if 'rec[' in text:
        from cultiv._construction._common_interface import ToolError
        row = [{'name':'controlled','pauli':[(1,'Z')],'records':0,'b':0}]
        with pytest.raises(ToolError): original.verify_prefix_relations(circuit,row)
        with pytest.raises(ToolError): verify_prefix_relations(circuit,row)
        return
    snapshot = factor.flow_space(circuit)
    if 'MPAD' in text:
        # The pre-existing snapshot oracle blocks this inverted constant
        # fixture. Compare the backward deciders independently, and also
        # require both verifiers to reject the incomplete snapshot.
        row = [{'name':'constant','pauli':[],'records':0,'b':0}]
        assert not original.verify_prefix_relations(circuit,row,snapshot=snapshot)['ok']
        assert not verify_prefix_relations(circuit,row,snapshot=snapshot)['ok']
        snapshot = None
    else:
        assert snapshot['status'] == 'complete'
    for paulis in itertools.product('IXYZ',repeat=circuit.num_qubits):
        for mask in range(1 << circuit.num_measurements):
            for sign in (0,1):
                row = [{'name':'test','pauli':[(q,b) for q,b in enumerate(paulis) if b != 'I'],
                        'records':mask,'b':sign}]
                expected = original.verify_prefix_relations(circuit,row,snapshot=snapshot)
                actual = verify_prefix_relations(circuit,row,snapshot=snapshot)
                assert {k:actual[k] for k in expected} == expected
