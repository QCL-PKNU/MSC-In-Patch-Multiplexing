"""Small physical positive control, explicitly not a distance-15 seam."""

import stim

from cultiv._construction import _common_interface as ci
from cultiv._outer import _four_d4 as d4
from cultiv._outer import _four_d4_round as round4
from cultiv._outer import _four_d4_synthesis as synthesis
from cultiv._outer import _four_seam as fs
from cultiv._outer._boundary_frame_instrument import SignedSpan, projected_flows
from cultiv._outer import _metrics


def test_physical_mixed_class_merge_and_split_control(tmp_path):
    p, n, s, ab, aa = (-.5, -.5), (1, 1), (0, 1), (.5, .5), (0, 0)
    def code(name, q):
        return ci.Code(name, (q,), (), ci.pauli([(q, 'X')]), ci.pauli([(q, 'Z')]))
    primitive = d4.Primitive(ab, aa, (s,), (p,))
    dom = {
        'pw': code('P', p), 'nw': code('N', n), 'strip': [s], 'capacity': 2, 'level': 'D4a',
        'zc': [ci.Tile(ci.pauli([(n, 'Z'), (s, 'Z')]), ab),
               ci.Tile(ci.pauli([(p, 'Z'), (s, 'Z')]), aa)],
        'centres_of': [(ab,), (ab, aa)], 'd4_start': 1,
        'coverage': 'small physical positive control only',
    }
    search = synthesis.search(dom, time_limit=10, checkpoint=tmp_path / 'search.json')
    assert search['status'] == 'algebraic_candidate', search
    assert search['selected'] == [0, 1]
    # P, N are retained outputs 0, 1. Strip and ancillas are hidden.
    built = primitive.circuit(basis='Z', strip={s}, live_data={p, n, s}, region={p, n, s, ab, aa})
    circuit = stim.Circuit('RX 2\nTICK\nR 3\nTICK\nCX 1 3\nTICK\nCX 2 3\nTICK\nM 3\nTICK')
    mapping = {i: {p: 0, n: 1, s: 2, ab: 3, aa: 4}[q] for i, q in built['positions'].items()}
    circuit += round4._remap(built['circuit'], mapping)
    circuit.append('MX', [2])
    assert circuit.num_measurements == 4
    actual = fs.flow_space(circuit)
    ideal = fs.flow_space(stim.Circuit('MPP Z0*Z1'))
    assert actual['status'] == ideal['status'] == 'complete'
    paths = {}
    for key in ('flows', 'stim_flows'):
        projected = projected_flows(actual[key], {0: (0b0011, 0)}, [(0, 1, 0b1000, 0)], 5, 2)
        a, b = SignedSpan(projected, 5), SignedSpan(ideal[key], 5)
        equal = all(a.member(f) == 'signed' for f in ideal[key]) and all(b.member(f) == 'signed' for f in projected)
        assert equal
        # Deleting the split frame must change the full instrument.
        wrong = projected_flows(actual[key], {0: (0b0011, 0)}, [], 5, 2)
        w = SignedSpan(wrong, 5)
        assert any(w.member(f) != 'signed' for f in ideal[key])
        paths[key] = {'signed_equal_both_directions': equal, 'rank': len(a.pivots),
                      'missing_split_frame_rejected': True}
    _metrics.record('four_d4_seam_control_mismatch_count', 'd4_physical_merge_split_control', [],
                    {'algebra': search['algebra'], 'paths': paths,
                     'scope': 'two single-qubit CSS inputs, one strip; physical positive control only',
                     'distance_15_claimed': False, 'production_acceptance': False})
