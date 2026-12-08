"""plan-16/20 R3 BA frame tool (toy level; actual (d, c, s) rows come with the four production, S4-S6).

* ``four_basis_adaptation_mismatch_count``: the frame group is CSS, its unframed form (H on P u R_P, signs exact)
  equals the group of the physical circuit with H1 / H2 decided by exact flows (has_flow / Tableau cross-checks,
  opposite signs fail, rank 4), the reference relation is the mixed (-1)^m X_RP Z_RN; the B_H1 reference group holds.
* ``four_interface_negative_control_miss_count`` (BA part): H1 / H2 missing, R_P frame missing, unframe sign
  error, Pi forged as XX / ZZ, m flipped, a logical inserted, the neighbour reset -- all rejected; the unframed group
  is not CSS (CSS tools are not used outside the frame).
"""

from cultiv._outer import _four_frame as ff
from cultiv._outer import _metrics


def test_four_frame_toy():
    fx = ff.toy_fixtures()
    pos = [f'BA positive {k} failed' for k, v in fx['positives'].items() if not v]
    neg = [f'BA negative {k} not rejected' for k, v in fx['negatives'].items() if not v]
    _metrics.record('four_basis_adaptation_mismatch_count', 'four_frame_toy', pos,
                    {k: fx[k] for k in ('positives', 'unframed', 'reference_relation', 'stim_rows')})
    _metrics.record('four_interface_negative_control_miss_count', 'four_frame_toy_negatives', neg, {'negatives': fx['negatives']})
