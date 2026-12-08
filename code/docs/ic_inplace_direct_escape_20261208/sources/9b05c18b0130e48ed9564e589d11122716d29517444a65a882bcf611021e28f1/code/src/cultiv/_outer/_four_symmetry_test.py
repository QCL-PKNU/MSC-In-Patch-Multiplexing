"""plan-16/20 R5 acceptance: the 32-row matrix (d, c, side) with beta^P, beta^N, map, the actually derived Pi, the
certificate digest and the status; symmetry rows only with a mechanically verified map.  Rows are re-derived from
the four_interface / four_frame records; until S6 every row is missing and counted."""

from cultiv._outer import _four_status as fs
from cultiv._outer import _metrics


def test_four_case_matrix():
    probs, rep = fs.required('four_interface', 'case', '_four_interface', 'interface_problems')
    p2, rep2 = fs.required('four_frame', 'case', '_four_frame', 'frame_problems')
    rep.pop('records')
    rep2.pop('records')
    _metrics.record('four_case_matrix_mismatch_count', 'four_case_matrix', probs + p2, {'interface': rep, 'frame': rep2}, assert_zero=False)
    assert not probs and not p2, (probs[:3], p2[:3])
