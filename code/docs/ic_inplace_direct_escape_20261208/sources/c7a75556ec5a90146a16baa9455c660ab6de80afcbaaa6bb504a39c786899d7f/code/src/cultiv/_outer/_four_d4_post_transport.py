"""Exact post-stage transport under disjoint-component commutation.

Every gate, reset and measurement is compared in component order. Only
interleaving between full-disjoint P and N supports may change. The returned
record permutation includes all physical records, including auxiliary ones.
No claim about extra idle-layer noise or the full production window is made.
"""

import stim


ANNOTATIONS = {'TICK', 'DETECTOR', 'OBSERVABLE_INCLUDE', 'QUBIT_COORDS', 'SHIFT_COORDS'}
SINGLES = {'R', 'RX', 'RY', 'H', 'S', 'S_DAG', 'X', 'Y', 'Z', 'I', 'M', 'MX', 'MY'}
PAIRS = {'CX', 'CY', 'CZ', 'SWAP'}
MEASUREMENTS = {'M', 'MX', 'MY'}


def atoms(circuit, keys, *, record_base=0):
    record = record_base
    out = []
    for inst in circuit.flattened():
        if inst.name in ANNOTATIONS:
            continue
        if inst.name not in SINGLES | PAIRS:
            raise ValueError(f'unsupported post operation {inst.name}')
        targets = inst.targets_copy()
        if any(not t.is_qubit_target for t in targets):
            raise ValueError('post operation has a non-qubit target')
        stride = 2 if inst.name in PAIRS else 1
        if len(targets) % stride:
            raise ValueError('incomplete gate target group')
        for i in range(0, len(targets), stride):
            tg = targets[i:i+stride]
            signature = (inst.name, tuple(inst.gate_args_copy()),
                         tuple((keys[t.value], t.is_inverted_result_target) for t in tg))
            measured = inst.name in MEASUREMENTS
            out.append((signature, record if measured else None))
            record += measured
    return out


def transport(serial, parallel, *, supports):
    if set(supports) != {'P', 'N'} or supports['P'] & supports['N']:
        raise ValueError('P and N full supports must be disjoint')
    def components(rows):
        grouped = {'P': [], 'N': []}
        for signature, rec in rows:
            touched = {q for q, _ in signature[2]}
            owners = [name for name, support in supports.items() if touched <= support]
            if len(owners) != 1:
                raise ValueError('unowned or cross-component operation')
            grouped[owners[0]].append((signature, rec))
        return grouped
    left, right = components(serial), components(parallel)
    mapping = {}
    for component in ('P', 'N'):
        a, b = left[component], right[component]
        if [v[0] for v in a] != [v[0] for v in b]:
            raise ValueError(f'{component} physical operation sequence differs')
        for (_, r), (_, s) in zip(a, b):
            if (r is None) != (s is None):
                raise ValueError('measurement coverage differs')
            if r is not None:
                if r in mapping:
                    raise ValueError('duplicate source record')
                mapping[r] = s
    if len(set(mapping.values())) != len(mapping):
        raise ValueError('record map is not injective')
    return {'record_map': mapping, 'component_atoms': {k: len(v) for k, v in left.items()},
            'raw_records': len(mapping)}


def record_interval(circuit, lo, hi):
    """Cut immediately after the preceding measurement, before the next one.

    Callers bind these bounds to known complete-stage boundaries. This
    routine deliberately rejects a boundary inside a measurement instruction.
    """
    result, cursor = stim.Circuit(), 0
    for inst in circuit.flattened():
        count = stim.Circuit(str(inst)).num_measurements
        if cursor < lo < cursor+count or cursor < hi < cursor+count:
            raise ValueError('record boundary splits a measurement instruction')
        if lo <= cursor < hi:
            result.append(inst)
        cursor += count
        if cursor >= hi:
            break
    if cursor != hi or result.num_measurements != hi-lo:
        raise ValueError('record interval coverage mismatch')
    return result


def transport_disjoint(serial, parallel):
    """Compare the complete per-wire event graph, permitting disjoint swaps.

    Gate target order, every reset, every measurement and its inversion sign
    are part of the event identity. Counters advance on every touched wire.
    Consequently matching graphs differ only by order of disjoint events.
    """
    def graph(rows):
        counts, events = {}, {}
        for signature, record in rows:
            wires = [q for q, _ in signature[2]]
            if len(wires) != len(set(wires)):
                raise ValueError('operation repeats a wire')
            identity = signature, tuple(counts.get(q, 0) for q in wires)
            if identity in events:
                raise ValueError('duplicate physical event')
            events[identity] = record
            for q in wires:
                counts[q] = counts.get(q, 0)+1
        return events
    a, b = graph(serial), graph(parallel)
    if set(a) != set(b):
        raise ValueError(f'physical event graphs differ: {len(set(a)-set(b))} missing, {len(set(b)-set(a))} extra')
    mapping = {}
    for event, r in a.items():
        s = b[event]
        if (r is None) != (s is None):
            raise ValueError('measurement event coverage differs')
        if r is not None:
            if r in mapping:
                raise ValueError('duplicate source record')
            mapping[r] = s
    if len(mapping) != len(set(mapping.values())):
        raise ValueError('record map is not injective')
    return {'record_map': mapping, 'atoms': len(a), 'raw_records': len(mapping)}
