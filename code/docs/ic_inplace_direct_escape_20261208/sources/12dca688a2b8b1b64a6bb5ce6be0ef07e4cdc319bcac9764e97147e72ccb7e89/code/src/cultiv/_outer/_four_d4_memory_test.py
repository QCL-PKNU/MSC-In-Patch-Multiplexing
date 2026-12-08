import pytest

from cultiv._outer import _four_seam as fs
from cultiv._outer import _four_d4_memory as memory


@pytest.mark.parametrize('side,cand,slot', [('W', 'g3o0kB', 0), ('N', 'g3o0kA', 4)])
@pytest.mark.parametrize('cached', [False, True])
def test_rebased_memory_emits_identical_operations(side, cand, slot, cached):
    code = fs.layout_neighbour(3, side, cand)['n']
    qa, qb = {}, {}
    a, sa = fs.neighbour_memory(code, qa, slot, 0, local_symbols=True)
    b, sb = memory.factory(fs.neighbour_memory, cache_rounds=cached)(code, qb, slot, 0)
    assert qa == qb and sa == sb
    for _ in range(100*fs.PERIOD):
        left, right = a.next_layer(), b.next_layer()
        fields = lambda ops: [(o.name, o.targets, o.args, o.tag, o.syms) for o in ops]
        assert fields(left) == fields(right)
    assert b.rebases > 90
    if cached:
        assert b.cache_hits > 90
    assert a.layers_done == b.layers_done and a.completions == b.completions
    assert a.rounds_done == b.rounds_done
    assert vars(a.time_map()) == vars(b.time_map())
    assert a._mem.state.n_rec == b.record_origin+b._mem.state.n_rec
    for basis in a._mem.state.gens:
        assert set(a._mem.state.gens[basis]) == set(b._mem.state.gens[basis])
        for key, row in a._mem.state.gens[basis].items():
            other = b._mem.state.gens[basis][key]
            assert row == [other[0], other[1] << b.record_origin, other[2]]
    a.stop(); b.stop()
    assert a.stopped and b.stopped and a.next_layer() == b.next_layer() == []
    with pytest.raises(fs.ci.ToolError):
        b._shift(fs.SYM_STRIDE-b.record_origin)


def test_changed_scheduler_inputs_invalidate_round_reuse():
    code = fs.layout_neighbour(3, 'W', 'g3o0kB')['n']
    a, _ = memory.factory(fs.neighbour_memory)(code, {}, 0, 0)
    b, _ = memory.factory(fs.neighbour_memory, cache_rounds=True)(code, {}, 0, 0)
    fields = lambda ops: [(o.name, o.targets, o.args, o.tag, o.syms) for o in ops]
    for _ in range(4*fs.PERIOD):
        assert fields(a.next_layer()) == fields(b.next_layer())
    hits = b.cache_hits
    for m in (a, b):
        m._mem.sched.corner = 2
        m._mem.sched.cx_orders['retained_external_entry'] = [1, 2]
    assert fields(a.next_layer()) == fields(b.next_layer())
    assert b.cache_hits == hits
    assert a._mem.sched.cx_orders == b._mem.sched.cx_orders
