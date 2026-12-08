"""Unbounded tracker symbols preserve resolved physical circuits and records."""

import pytest

from cultiv._construction import _surface_finish_circuit as sfc
from cultiv._outer import _four_seam as fs, _four_d4_memory as memory


@pytest.mark.parametrize('corner', [0, 1, 2, 3])
def test_unbounded_symbols_preserve_resolved_stream(corner):
    code = fs.layout_neighbour(3, 'N', 'g3o0kA')['n']
    qold, qnew = {}, {}
    old = [memory.factory(fs.neighbour_memory, cache_rounds=True)(code, qold, s, corner)[0] for s in range(5)]
    new = [memory.factory(fs.neighbour_memory, cache_rounds=True, unbounded_symbols=True)(code, qnew, s, corner)[0] for s in range(5)]
    assert qold == qnew
    a, b, sa, sb = sfc.Stream(), sfc.Stream(), {}, {}
    # Each stream exercises five namespaces together, including detector
    # references to earlier rounds and repeated cached/rebased tracker states.
    for _ in range(8*fs.PERIOD):
        a.append_block([op for m in old for op in m.next_layer()], sa)
        b.append_block([op for m in new for op in m.next_layer()], sb)
    assert sfc.stream_to_circuit(a) == sfc.stream_to_circuit(b)
    assert a.n_meas == b.n_meas and len(sa) == len(sb)
    assert all(v >= 0 for v in sa) and all(v < 0 for v in sb)
    assert all(o.cache_hits and n.cache_hits and o.rebases == n.rebases for o, n in zip(old, new))


def test_crossing_old_stride_is_injective_and_resolves_earlier_records():
    code = fs.layout_neighbour(3, 'W', 'g3o0kB')['n']
    memories = [memory.factory(fs.neighbour_memory, unbounded_symbols=True)(code, {}, s, 0)[0] for s in range(5)]
    for m in memories:
        m.record_origin = fs.SYM_STRIDE-2
    stream, symmap, expected, symbols = sfc.Stream(), {}, sfc.Stream(), set()
    for r in range(6):
        ops, ref = [], []
        for slot, m in enumerate(memories):
            symbol = m._shift(r)
            assert symbol not in symbols and symbol < 0
            symbols.add(symbol)
            ops.append(sfc.Op('M', [slot], [], syms=[symbol]))
            ref.append(sfc.Op('M', [slot], []))
            if r:
                ops.append(sfc.Op('DETECTOR', [('sym', m._shift(r-1)), ('sym', symbol)], [], 'ann'))
                ref.append(sfc.Op('DETECTOR', [('rec', 5*(r-1)+slot), ('rec', 5*r+slot)], [], 'ann'))
        stream.append_block(ops, symmap)
        expected.append_block(ref)
    assert len(symmap) == 30
    assert sfc.stream_to_circuit(stream) == sfc.stream_to_circuit(expected)
    for m in memories:
        with pytest.raises(fs.ci.ToolError):
            m._shift(-1)
    with pytest.raises(ValueError):
        memory.RebasedMemory(memories[0], namespace_slot=5)
