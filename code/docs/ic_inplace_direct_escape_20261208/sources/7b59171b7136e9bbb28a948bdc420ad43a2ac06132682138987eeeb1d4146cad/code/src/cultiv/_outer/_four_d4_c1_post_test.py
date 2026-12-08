"""Approved c1 post preserves the adopted16-layer P circuit exactly twice."""

import pytest

from cultiv._construction import _surface_finish_circuit as sfc
from cultiv._outer import _four_seam as fs, _four_d4_post as post


@pytest.mark.parametrize('ba', [False, True])
def test_c1_actual_adopted_round_and_all_neighbour_clocks(ba):
    _, rc = fs.adopted_gpad_round(3, 1, fs._cached_patch(3, 1))
    p = fs._circuit_ops(fs.to_physical(rc['circuit'], ba), {q: q+4 for q in rc['i2k']})
    assert len(p) == 16
    prod = post.PostProduction({}, {s: fs._toy_memory(q) for q, s in enumerate(fs.SIDE_ORDER)},
                               dict.fromkeys(fs.SIDE_ORDER, 0), post_stage_layers=16)
    prod.idle(6, 'before'); prod.stop('N'); prod.idle(3, 'merge')
    prod.resume('N', fs._toy_memory(0))
    start = prod.layer()
    own = prod.add_layers(p, 'post_round')
    prod.idle(fs.wait_layers(prod.layer(), prod.start['N']), 'post_wait')
    assert prod.layer()-start == 32
    assert len(own) == 2*rc['circuit'].num_measurements
    assert prod.post_idle_intervals == [[start+6, start+16], [start+22, start+32]]
    assert prod.mem['N'].layers_done == 12 and prod.mem['N'].completions == [6, 12]
    assert prod.post_alignment_wait_omitted == 4
    for t in range(start, start+32):
        assert ('N' in prod.active[t]) == (t-start in range(6) or t-start in range(16, 22))
        assert all(s in prod.active[t] for s in ('S', 'E', 'W'))
    got = [[op for op in block if op.targets and all(type(q) is int and q >= 4 for q in op.targets)]
           for block in prod.stream.blocks[start:]]
    assert sfc.stream_to_circuit(sfc.Stream(blocks=got)) == sfc.stream_to_circuit(sfc.Stream(blocks=p+p))
    assert not sfc.layer_conflicts(prod.stream.blocks)


def test_unapproved_post_duration_and_incomplete_wait_fail_closed():
    with pytest.raises(ValueError, match='approved'):
        post.PostProduction({}, {}, {}, post_stage_layers=14)
    prod = post.PostProduction({}, {'N': fs._toy_memory(0)}, {'N': 0}, post_stage_layers=16)
    with pytest.raises(ValueError, match='completed'):
        prod.idle(4, 'post_wait')
    prod.stop('N'); prod.resume('N', fs._toy_memory(0))
    with pytest.raises(ValueError, match='16-layer'):
        prod.add_layers([[]]*12, 'post_round')
    prod.add_layers([[]]*16, 'post_round')
    with pytest.raises(ValueError, match='completed'):
        prod.idle(0, 'post_wait')
