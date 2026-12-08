import pytest
import stim

from cultiv._outer import _four_seam as fs
from cultiv._outer._boundary_frame_instrument import SignedSpan, mapped_flow
from cultiv._outer._four_d4_projection import project_affine_records


@pytest.mark.parametrize('circuit', ['M 0', 'RX 0\nM 0', 'R 0\nM 0', 'H 0\nM 0\nMX 1'])
def test_affine_projection_matches_exhaustive_small_signed_flows(circuit):
    raw = stim.Circuit(circuit)
    rows = {0: (1, 0), 1: (1, 1), 2: (0, 1)}
    corrections = [(0, 1, 1, 0)]
    actual = fs.flows_stim(raw)['flows']
    source = SignedSpan(actual, raw.num_qubits)
    projected = SignedSpan(project_affine_records(actual, rows, corrections, raw.num_qubits, 1), 1)
    for p in range(4):
        for q in range(4):
            for records in range(8):
                for sign in range(2):
                    f = (p & 1, p >> 1, q & 1, q >> 1, records, sign)
                    assert (source.member(mapped_flow(f, rows, corrections)) == 'signed') == (projected.member(f) == 'signed')


def test_dependent_affine_sign_is_not_dropped():
    flows = fs.flows_stim(stim.Circuit('M 0'))['flows']
    out = SignedSpan(project_affine_records(flows, {0: (1, 0), 1: (1, 1), 2: (0, 1)}, [], 1, 1), 1)
    assert out.member((0, 0, 0, 0, 3, 1)) == 'signed'
    assert out.member((0, 0, 0, 0, 4, 1)) == 'signed'
    assert out.member((0, 0, 0, 0, 3, 0)) != 'signed'
