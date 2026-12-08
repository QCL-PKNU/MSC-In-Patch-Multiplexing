import stim

from cultiv._outer import _four_seam as fs
from cultiv._outer._boundary_frame_instrument import SignedSpan, mapped_flow, projected_flows
from cultiv._outer._boundary_frame_repair import response_basis, match_response, joint_rows, independent_rows
from cultiv._outer._four_response_constraints import flow_generator_circuit


def test_shared_row_and_affine_sign_controls():
    original = {0: (1, 0), 1: (0, 0), 2: (0, 0)}
    out = joint_rows([1, 2], original, [(3, 3, 1), (6, 6, 1)])
    assert out['rows'] == {0: (1, 0), 1: (2, 1), 2: (4, 0)}
    assert joint_rows([1], original, [(3, 3, 0), (3, 5, 0)])['status'] == 'inconsistent_candidate_equations'
    assert independent_rows([1, 2], original, [(2, 0), (4, 1)], {2: 2})['status'] == 'solved'
    p, k = response_basis([(1, 1), (2, 0), (4, 0)], lambda m: m & 3)
    assert k == [(4, 0)] and match_response(p, 3) == (3, 1)
    assert match_response(p, 4) is None


def test_signed_span_and_output_frame_controls():
    # A measured |0> followed by X has final state |1>; a virtual X correction
    # recovers the ideal state without changing its record. Wrong sign fails.
    ideal = stim.Circuit('R 0\nM 0')
    actual = stim.Circuit('R 0\nM 0\nX 0')
    gi = fs.flows_stim(flow_generator_circuit(ideal))['flows']
    ga = fs.flows_stim(flow_generator_circuit(actual))['flows']
    fast = SignedSpan(ga, 1)
    slow = fs.SpanBasis(ga, 1)
    assert any(fast.member(f) != 'signed' for f in gi)
    for f in gi:
        corrected = mapped_flow(f, {0: (1, 0)}, [(1, 0, 0, 1)])
        assert fast.member(corrected) == slow.member(corrected) == 'signed'
        assert fs.flow_holds(actual, corrected)
        wrong = (*corrected[:5], corrected[5] ^ 1)
        assert fast.member(wrong) == 'opposite_sign'
        assert not fs.flow_holds(actual, wrong)


def test_projection_eliminates_hidden_qubits_and_records():
    ideal = stim.Circuit('R 0\nM 0')
    actual = stim.Circuit('R 1\nM 1\nR 0\nM 0\nX 0')
    gi = fs.flows_stim(flow_generator_circuit(ideal))['flows']
    ga = fs.flows_stim(flow_generator_circuit(actual))['flows']
    projected = projected_flows(ga, {0: (2, 0)}, [(1, 0, 0, 1)], 2, 1)
    assert all(SignedSpan(gi, 1).member(f) == 'signed' for f in projected)
    assert all(SignedSpan(projected, 1).member(f) == 'signed' for f in gi)
    # Neither generator is observable alone, but their signed product is.
    f1 = (0, 0, 0, 0, 3, 1)
    f2 = (0, 0, 0, 0, 2, 0)
    assert projected_flows([f1, f2], {0: (1, 1)}, [], 1, 1) == [(0, 0, 0, 0, 1, 0)]
