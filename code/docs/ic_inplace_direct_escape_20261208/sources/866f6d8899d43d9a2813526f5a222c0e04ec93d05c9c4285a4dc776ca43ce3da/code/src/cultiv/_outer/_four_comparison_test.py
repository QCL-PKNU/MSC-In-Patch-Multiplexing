"""plan-16/20 R7 four P2 / P2-T comparison (diagnostic, G3 material): every required row (32 merge windows + 8
packaging windows x six phases x observable) per dcolor; until S8 the records are missing and counted."""

from cultiv._outer import _four_status as fs
from cultiv._outer import _metrics


def test_four_p2_comparison():
    probs, rep = fs.required('four_comparison', 'dcolor', '_four_comparison', 'comparison_problems')
    rep.pop('records')
    _metrics.record('four_p2_comparison_tool_mismatch_count', 'four_comparison', probs, rep)
