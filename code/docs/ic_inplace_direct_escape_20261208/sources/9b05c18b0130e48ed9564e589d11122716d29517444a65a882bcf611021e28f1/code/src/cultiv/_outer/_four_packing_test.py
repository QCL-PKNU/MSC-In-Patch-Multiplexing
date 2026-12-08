"""plan-16/20 R9 / R10 four-sided packing and cumulative R/RX ledger per dcolor (idle and intended-merge pairs incl.
the BA H support, four spectators, footprint digest); until S9 the records are missing and counted.  The collision
metric is computed from each record's collision list and checked pair classes, never from record presence."""

from cultiv._outer import _four_status as fs
from cultiv._outer import _metrics


def test_four_packing():
    probs, rep = fs.required('four_packing', 'dcolor', '_four_packing', 'packing_problems')
    recs = rep.pop('records')
    _metrics.record('outer_packing_equivalence_mismatch_count', 'four_packing', probs, rep, assert_zero=False)
    coll = []
    for d in (3, 5):
        tag = f'd{d}'
        coll += fs.collision_problems(tag, recs.get(tag)) if tag in recs else [f'{tag}: four packing not generated']
    _metrics.record('four_layout_collision_count', 'four_packing_layout', coll, {'n_records': len(recs)}, assert_zero=False)
    assert not probs and not coll, (probs[:4], coll[:4])
