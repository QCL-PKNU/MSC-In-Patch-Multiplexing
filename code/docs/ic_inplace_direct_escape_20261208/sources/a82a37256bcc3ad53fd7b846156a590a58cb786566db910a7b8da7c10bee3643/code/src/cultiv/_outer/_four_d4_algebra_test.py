from cultiv._construction import _common_interface as ci
from cultiv._outer import _four_d4_algebra as algebra
from cultiv._outer import _four_seam as fs
from cultiv._outer._boundary_frame_instrument import SignedSpan
import stim


def test_nontrivial_strip_flux_is_retained():
    p, n, s, t = (0, 0), (4, 0), (1, 0), (2, 0)
    def code(name, q):
        return ci.Code(name, (q,), (), ci.pauli([(q, 'X')]), ci.pauli([(q, 'Z')]))
    pc, nc = code('P', p), code('N', n)
    znew = [ci.Tile(ci.pauli((q, 'Z') for q in row), None)
            for row in [(p, s, t), (n, s, t)]]
    original = fs.tcms_algebra(pc, nc, [s, t], znew)
    assert original['r_a'] and original['r_b']
    assert original['k'] == 2 and original['flux_weights'] == [0]
    result = algebra.tcms_algebra(pc, nc, [s, t], znew)
    assert result['k'] == 1 and result['flux_weights'] == [2]
    assert result['direct_decision'] and result['l1_agrees']
    assert result['e_complement_pair']
    assert result['independent_constructions_agree']
    channel = fs.flow_space(stim.Circuit('RX 2 3\nMPP Z0*Z2*Z3 Z1*Z2*Z3'))
    assert channel['status'] == 'complete'
    for path in ('flows', 'stim_flows'):
        assert SignedSpan(channel[path], 4).member((0, 0, 0b1100, 0, 0, 0)) == 'signed'
    # Independent explicit postmeasurement stabilizers: ZP Zs Zt,
    # ZN Zs Zt, Xs Xt, leaving exactly one encoded qubit.
    assert ci.code_check(result['code'])['k'] == 1
    leaking = znew + [ci.Tile(ci.pauli([(p, 'Z')]), None)]
    rejected = algebra.tcms_algebra(pc, nc, [s, t], leaking)
    assert not rejected['r_b'] and not rejected['direct_decision']
    assert rejected['l1_agrees']
