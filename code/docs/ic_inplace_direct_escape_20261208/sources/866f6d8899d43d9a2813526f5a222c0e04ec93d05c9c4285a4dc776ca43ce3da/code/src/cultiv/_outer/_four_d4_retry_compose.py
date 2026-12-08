"""Rebase a fixed native-memory suffix onto an actual retry prefix.

This conditional compiler requires an independently verified continuation of
the native memory states. It checks every external suffix record producer,
keeps physical gates/noise unchanged, and moves only continuous-memory
detector clock coordinates. The stopped/resumed selected clock is not moved.
"""

from array import array

import stim


def producers(circuit):
    tick, rows = 0, []
    for inst in circuit.flattened():
        if inst.name == 'TICK':
            tick += 1
        elif inst.num_measurements:
            targets = inst.targets_copy()
            if inst.name not in ('M', 'MX', 'MY', 'MR', 'MRX', 'MRY') or len(targets) != inst.num_measurements:
                raise ValueError('unsupported record producer in retry prefix')
            rows.extend((tick, inst.name, tuple(inst.gate_args_copy()), str(t)) for t in targets)
    return rows


def compose(source, prefix, *, boundary, layer_shift, side_qubits, selected, resume_layer):
    if type(layer_shift) is not int or layer_shift <= 0 or layer_shift % 6:
        raise ValueError('retry must preserve six-layer native phase')
    if prefix.num_ticks+1 != boundary+layer_shift:
        raise ValueError('actual prefix ends at the wrong boundary')
    names = sorted(side_qubits)
    owner = {q: i for i, s in enumerate(names) for q in side_qubits[s]}
    if len(owner) != sum(len(qs) for qs in side_qubits.values()):
        raise ValueError('neighbour supports overlap')
    selected_id = names.index(selected)
    incoming = producers(prefix)
    old_producers = []
    owners = array('i')
    out = prefix.copy()
    out.append('TICK')
    tick, cursor, boundary_records, dr = 0, 0, None, None
    external = set()
    moved_detectors = 0
    for inst in source:
        # flattened() erases a trailing SHIFT_COORDS, which would conceal an
        # unsupported annotation from this fail-closed compiler. The actual
        # captured production sources are already flat and shift-free.
        if isinstance(inst, stim.CircuitRepeatBlock) or inst.name == 'SHIFT_COORDS':
            raise ValueError('flat, shift-free source required')
        targets = inst.targets_copy()
        if tick >= boundary and boundary_records is None:
            boundary_records = cursor
            dr = len(incoming)-cursor
            if dr <= 0:
                raise ValueError('retry must add actual measurement records')
        count = inst.num_measurements
        if count:
            if inst.name not in ('M', 'MX', 'MY', 'MR', 'MRX', 'MRY') or len(targets) != count:
                raise ValueError('unsupported suffix record producer')
            owners.extend(owner.get(t.value, -1) for t in targets)
            if tick < boundary:
                old_producers.extend((tick, inst.name, tuple(inst.gate_args_copy()), str(t)) for t in targets)
        if tick >= boundary:
            refs = [cursor+t.value for t in targets if t.is_measurement_record_target]
            if any(r < 0 or r >= cursor for r in refs):
                raise ValueError('noncausal source record')
            for r in refs:
                if r < boundary_records and r not in external:
                    expected = (old_producers[r][0]+layer_shift, *old_producers[r][1:])
                    if r+dr >= len(incoming) or incoming[r+dr] != expected:
                        raise ValueError('external suffix record producer differs')
                    external.add(r)
            if inst.name == 'DETECTOR':
                own = {owners[r] for r in refs}
                args = inst.gate_args_copy()
                if len(own) != 1 or -1 in own or len(args) != 6:
                    raise ValueError('suffix detector is not one native-memory annotation')
                if next(iter(own)) != selected_id or tick < resume_layer:
                    args[2] += layer_shift//6
                    moved_detectors += 1
                out.append(inst.name, targets, args)
            elif inst.name in ('SHIFT_COORDS', 'QUBIT_COORDS', 'OBSERVABLE_INCLUDE'):
                raise ValueError('unexpected suffix coordinate/observable annotation')
            else:
                out.append(inst)
        cursor += count
        if inst.name == 'TICK':
            tick += 1
    if boundary_records is None or out.num_measurements != source.num_measurements+dr:
        raise ValueError('suffix record count differs')
    return out, {'layer_shift': layer_shift, 'record_shift': dr,
                 'external_record_producers_checked': len(external),
                 'continuous_memory_detectors_shifted': moved_detectors,
                 'physical_gates_or_noise_changed': False, 'production_acceptance': False}
