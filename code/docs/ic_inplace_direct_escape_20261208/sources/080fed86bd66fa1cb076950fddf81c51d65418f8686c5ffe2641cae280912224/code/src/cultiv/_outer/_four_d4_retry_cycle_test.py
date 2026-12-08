"""Exact native state and pending-buffer cycle at every actual retry cut."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from cultiv import _packed_contract as pc
from cultiv._construction import _surface_finish_circuit as sfc
from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs, _four_d4_memory as memory
from cultiv._outer._four_d4_full_program_test import CASES


def signature(mem):
    native = mem._mem
    pending = []
    for block in native.round_layers:
        rows = []
        for op in block:
            args = list(op.args)
            if op.name == 'DETECTOR': args[2] -= native.sched.time
            rows.append((op.name, op.targets, args, op.tag, op.syms))
        pending.append(rows)
    needed = set(native.n.data) | {t.measure for t in native.n.tiles if t.measure is not None}
    return memory._freeze((vars(native.state), pending, native.layers_done % 6, native.stopped,
        native.n, native.sched.centres, native.sched.corner, native.sched.cx_orders,
        [(q, native.q2i[q]) for q in sorted(needed, key=str)]))


@pytest.mark.parametrize('c,side,colour,check,name,pin', CASES, ids=['c0', 'c1', 'c2', 'c3'])
def test_actual_native_cycle_closes_for_all_retries(tmp_path, c, side, colour, check, name, pin):
    original = json.loads((REPO_ROOT/f'.collab/checks/{check}/pytest-outer-diagnostic'/name).read_text())
    assert original['program_digest'] == pin
    fx = sfc.fixed_stream(3, c)
    assert fx['n_ic_layers'] == 42
    q2i = {pc.key(q): i for q, i in sfc.production_sampler(3).master_q2i.items()}
    factory = memory.factory(fs.neighbour_memory, cache_rounds=True, unbounded_symbols=True)
    report = {}
    for slot, s in enumerate(fs.SIDE_ORDER):
        code = fs.layout_neighbour(3, s, original['ctx_layout'][s], fs._cached_reservation(3))['n']
        mem, _ = factory(code, q2i, slot, c, local_symbols=True)
        for _ in range(fx['n_layers']+fs.ACTUAL_OFFSETS[s]): mem.next_layer()
        initial = signature(mem)
        first = None
        for cycle in range(42):
            clock, origin = mem._mem.sched.time, mem.record_origin
            emitted = []
            for _ in range(6):
                block = []
                for op in mem.next_layer():
                    args = list(op.args)
                    if op.name == 'DETECTOR': args[2] -= clock
                    tg = [('sym', t[1]+5*origin) if isinstance(t, tuple) and t[0] == 'sym' else t for t in op.targets]
                    syms = None if op.syms is None else [v+5*origin for v in op.syms]
                    block.append((op.name, tg, args, op.tag, syms))
                emitted.append(block)
            assert signature(mem) == initial
            assert mem._mem.sched.time == clock+1
            assert mem.record_origin == origin+len(code.tiles)
            if first is None: first = emitted
            assert emitted == first
        # The pending buffer is semantic state, even when tracker masks are
        # unchanged. Ensure it cannot be omitted from the equality premise.
        op = next(o for b in mem._mem.round_layers for o in b if o.name == 'CX')
        old = op.name
        op.name = 'CZ'
        assert signature(mem) != initial
        op.name = old
        assert signature(mem) == initial
        report[s] = {'six_layer_cycles': 42, 'retry_cuts_covered': list(range(7)),
                     'state_and_pending_buffer_equal': True, 'emitted_operations_and_symbols_equal': True,
                     'state_sha256': hashlib.sha256(repr(initial).encode()).hexdigest(),
                     'pending_buffer_negative_rejected': True}
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    data = {'case': [3, c, side], 'neighbours': report, 'production_acceptance': False,
            'scope': 'exact deterministic six-layer native continuation; includes pending ops, gates, records and clocks'}
    (folder/f'd3c{c}{side}_native_cycle.json').write_text(json.dumps(data, indent=2)+'\n')
    _metrics.record('four_d4_retry_cycle_mismatch_count', f'd3c{c}{side}', [], data)
