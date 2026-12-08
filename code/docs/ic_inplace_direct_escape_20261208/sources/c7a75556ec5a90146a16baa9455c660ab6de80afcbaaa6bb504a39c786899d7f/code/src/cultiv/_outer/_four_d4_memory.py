"""Record-origin rebasing for the existing local-symbol memory adapter.

Only record masks change coordinates. At a round boundary all live generator
values are shifted by their smallest live record ID; the same offset is added
back to every emitted symbol. Pauli masks, generator-combination masks, gates,
measurement order, annotations and time are unchanged. The default external
namespace is unchanged. Explicit unbounded_symbols uses five disjoint negative
dictionary-key classes, resolved to the same nonnegative physical records.
"""

import copy
import hashlib
from pathlib import Path

from cultiv._outer import _four_seam as fs

SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class RebasedMemory(fs.LocalSymMemory):
    def __init__(self, local, *, namespace_slot=None):
        self._mem = local._mem
        self.offset = local.offset
        if namespace_slot is not None and (type(namespace_slot) is not int or not 0 <= namespace_slot < 5):
            raise ValueError('memory namespace requires slot0..4')
        self.namespace_slot = namespace_slot
        self.record_origin = 0
        self.rebases = 0

    def _shift(self, record):
        if self.namespace_slot is not None:
            # Internal dictionary keys only: no negative measurement indices
            # enter the emitted circuit. Five residue classes are disjoint
            # for every nonnegative record ordinal, with no finite stride.
            # All existing fixed/production tracker IDs are nonnegative.
            ordinal = record+self.record_origin
            if type(record) is not int or record < 0 or ordinal < 0:
                raise fs.ci.ToolError('invalid local record ordinal')
            return -(5*ordinal+self.namespace_slot+1)
        return super()._shift(record+self.record_origin)

    def next_layer(self):
        if not self.stopped and self.layers_done and self.layers_done % fs.PERIOD == 0:
            state = self._mem.state
            if state.lost:
                raise fs.ci.ToolError('record rebasing does not support logical-loss history')
            values = [row[1] for basis in state.gens.values() for row in basis.values() if row[1]]
            origin = min((m & -m).bit_length()-1 for m in values) if values else state.n_rec
            if not 0 <= origin <= state.n_rec:
                raise fs.ci.ToolError('invalid live record origin')
            if origin:
                for basis in state.gens.values():
                    for row in basis.values():
                        row[1] >>= origin
                state.n_rec -= origin
                self.record_origin += origin
                self.rebases += 1
        return super().next_layer()


def _freeze(value):
    if isinstance(value, dict):
        return tuple((_freeze(k), _freeze(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return tuple(map(_freeze, value))
    if isinstance(value, set):
        return frozenset(map(_freeze, value))
    return value


class CachedRoundMemory(RebasedMemory):
    """Memoize only exactly repeated tracker inputs, including generator order.

Scheduler time is the sole translated input: it appears only in DETECTOR
coordinate 2. Counters and the complete post-tracker state are restored too.
An unexpected operation disables reuse rather than guessing its semantics.
"""
    def __init__(self, local, *, namespace_slot=None):
        super().__init__(local, namespace_slot=namespace_slot)
        self._original_round = self._mem._new_round
        self._mem._new_round = self._new_round
        self._cached = None
        self.cache_hits = 0

    def _new_round(self):
        state, sched = self._mem.state, self._mem.sched
        needed = set(self._mem.n.data) | {q for q in sched.centres.values() if q is not None}
        key = (_freeze(vars(state)), self._mem.n.tiles, _freeze(sched.centres), sched.corner, _freeze(sched.cx_orders),
               tuple((q, sched.q2i[q]) for q in sorted(needed, key=str)))
        cached = self._cached
        if cached is not None and key == cached['key']:
            delta = sched.time-cached['time']
            layers = [[op.copy() for op in block] for block in cached['layers']]
            for block in layers:
                for op in block:
                    if op.name == 'DETECTOR':
                        op.args[2] += delta
            state.__dict__.clear()
            state.__dict__.update(copy.deepcopy(cached['state']))
            sched.time += cached['time_delta']
            sched.fallbacks += cached['fallback_delta']
            sched.cx_orders = copy.deepcopy(cached['cx_orders'])
            self.cache_hits += 1
            return layers
        time, fallbacks = sched.time, sched.fallbacks
        layers = self._original_round()
        supported = all(op.name in ('R', 'RX', 'CX', 'M', 'MX', 'DETECTOR')
                        and (op.name != 'DETECTOR' or len(op.args) >= 3)
                        for block in layers for op in block)
        self._cached = None if not supported else {
            'key': key, 'time': time, 'time_delta': sched.time-time,
            'fallback_delta': sched.fallbacks-fallbacks, 'cx_orders': copy.deepcopy(sched.cx_orders),
            'state': copy.deepcopy(vars(state)), 'layers': [[op.copy() for op in block] for block in layers]}
        return layers


def factory(original, *, cache_rounds=False, unbounded_symbols=False):
    """Explicit factory for a diagnostic assembler; never changes defaults."""
    def build(code, q2i, slot, corner, *, local_symbols=None):
        local, qubits = original(code, q2i, slot, corner, local_symbols=True)
        return (CachedRoundMemory if cache_rounds else RebasedMemory)(
            local, namespace_slot=slot if unbounded_symbols else None), qubits
    return build
