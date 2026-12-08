"""Independent streaming projection of complete packed circuits.

Compare every operation atom exactly, including noise, feedback, measurements,
annotations and empty layer positions. No million-atom lists are retained.
"""

from array import array

import stim

from cultiv import _ic_internal_packing as atomizer


def atoms(circuit):
    tick = record = detector = 0
    shift = []
    for inst in circuit.flattened():
        name, args = inst.name, tuple(inst.gate_args_copy())
        if name == 'TICK':
            tick += 1
            continue
        if name == 'QUBIT_COORDS':
            continue
        if name == 'SHIFT_COORDS':
            shift += [0] * max(0, len(args)-len(shift))
            for i, value in enumerate(args):
                shift[i] += value
            continue
        if name in ('DETECTOR', 'OBSERVABLE_INCLUDE'):
            refs = tuple(('rec', record+t.value) for t in inst.targets_copy())
            if name == 'DETECTOR':
                args = tuple(v+(shift[i] if i < len(shift) else 0) for i, v in enumerate(args))
            yield tick, name, args, refs, None, detector if name == 'DETECTOR' else None
            detector += name == 'DETECTOR'
            continue
        gd = stim.gate_data(name)
        for group in atomizer._groups(name, inst.targets_copy()):
            targets = []
            for t in group:
                if name == 'MPAD':
                    targets.append(('constant', t.value))
                elif t.is_measurement_record_target:
                    targets.append(('rec', record+t.value))
                elif t.is_sweep_bit_target:
                    targets.append(('sweep', t.value))
                else:
                    kind = 'X' if t.is_x_target else 'Y' if t.is_y_target else 'Z' if t.is_z_target else 'q'
                    targets.append((kind, t.value, bool(t.is_inverted_result_target)))
            yield tick, name, args, tuple(targets), record if gd.produces_measurements else None, None
            record += gd.produces_measurements


def _inverse_records(maps, names, count):
    owners = array('i', [-1])*count
    local = array('q', [-1])*count
    for owner, name in enumerate(names):
        for j, index in enumerate(maps[name]):
            if not 0 <= index < count or owners[index] != -1:
                raise ValueError('record map is not a disjoint bijection')
            owners[index], local[index] = owner, j
    if -1 in owners:
        raise ValueError('record map leaves unowned measurements')
    return owners, local


def verify_frame_projection(source, converted, packed):
    """Check exact Pauli and affine parity pullbacks, including the sign."""
    if set(source) != set(converted) or set(source) != set(packed['qubit_maps']):
        raise ValueError('output frame owners differ')
    checked = 0
    for name in source:
        qi = {v: k for k, v in packed['qubit_maps'][name].items()}
        # Only output-control records are needed, not a second multi-million
        # entry inverse map. Ownership is still checked on every such record.
        needed = {r for row in converted[name] for r in row['records']}
        ri = {v: i for i, v in enumerate(packed['record_maps'][name]) if v in needed}
        if set(ri) != needed or len(source[name]) != len(converted[name]):
            raise ValueError('output frame records cross units or rows differ')
        for before, after in zip(source[name], converted[name]):
            try:
                pauli = sorted((qi[q], b) for q, b in after['pauli'])
                # XOR duplicate occurrences, since these are affine parities.
                parity = set()
                for r in after['records']:
                    parity.symmetric_difference_update((ri[r],))
                expected = set()
                for r in before['records']:
                    expected.symmetric_difference_update((r,))
            except KeyError as ex:
                raise ValueError('output Pauli crosses units') from ex
            if (pauli != sorted(map(tuple, before['pauli'])) or parity != expected
                    or after['sign'] != before['sign'] or after['row'] != before['row']):
                raise ValueError('output frame affine parity or Pauli differs')
            checked += 1
    return {'exact_output_frame_pullback': True, 'corrections': checked}


def verify_projection(units, placements, packed):
    names = sorted(units)
    circuit = packed['circuit']
    if set(placements) != set(names):
        raise ValueError('placements do not cover units')
    qowner, qlocal, sweepowner, sweeplocal = {}, {}, {}, {}
    coords = circuit.get_final_qubit_coordinates()
    for owner, name in enumerate(names):
        qmap = packed['qubit_maps'][name]
        if set(qmap) != set(units[name]['positions']):
            raise ValueError('qubit map does not cover declared positions')
        dx, dy = placements[name]['translation']
        for original, global_q in qmap.items():
            x, y = units[name]['positions'][original]
            if global_q in qowner or coords.get(global_q) != [x+dx, y+dy]:
                raise ValueError('packed coordinates or qubit ownership differ')
            qowner[global_q], qlocal[global_q] = owner, original
        for original, global_s in packed['sweep_maps'][name].items():
            if global_s in sweepowner:
                raise ValueError('sweep input shared across units')
            sweepowner[global_s], sweeplocal[global_s] = owner, original
        if len(packed['record_maps'][name]) != units[name]['circuit'].num_measurements:
            raise ValueError('unit measurement count differs')
    if set(coords) != set(qowner):
        raise ValueError('unowned packed coordinates')
    rowner, rlocal = _inverse_records(packed['record_maps'], names, circuit.num_measurements)
    downer, dlocal = _inverse_records(packed['detector_maps'], names, circuit.num_detectors)
    oowner, olocal = {}, {}
    for owner, name in enumerate(names):
        for old, new in packed['observable_maps'][name].items():
            if new in oowner:
                raise ValueError('observable shared across units')
            oowner[new], olocal[new] = owner, old
    expected = {name: iter(atoms(unit['circuit'])) for name, unit in units.items()}
    counts = {name: 0 for name in names}
    coord_dim = max((len(inst.gate_args_copy()) for u in units.values()
                     for inst in u['circuit'].flattened() if inst.name == 'DETECTOR'), default=0)
    for tick, gate, args, targets, record, detector in atoms(circuit):
        owners = set()
        for t in targets:
            if t[0] in ('q', 'X', 'Y', 'Z'):
                if t[1] not in qowner:
                    raise ValueError('unowned packed operation')
                owners.add(qowner[t[1]])
            elif t[0] == 'rec':
                if not 0 <= t[1] < len(rowner):
                    raise ValueError('invalid packed record reference')
                owners.add(rowner[t[1]])
            elif t[0] == 'sweep':
                owners.add(sweepowner[t[1]])
        if record is not None:
            owners.add(rowner[record])
        if detector is not None:
            owners.add(downer[detector])
        if gate == 'OBSERVABLE_INCLUDE':
            owners.add(oowner[int(args[0])])
        if len(owners) != 1:
            raise ValueError('operation or record reference crosses units')
        owner = owners.pop()
        name = names[owner]
        want = next(expected[name], None)
        if want is None:
            raise ValueError('extra packed operation')
        remapped = []
        for t in targets:
            if t[0] == 'rec':
                remapped.append(('rec', rlocal[t[1]]))
            elif t[0] == 'sweep':
                remapped.append(('sweep', sweeplocal[t[1]]))
            elif t[0] == 'constant':
                remapped.append(t)
            else:
                remapped.append((t[0], qlocal[t[1]], t[2]))
        if gate == 'DETECTOR':
            original_args = want[2]
            if args != original_args + (0,)*(coord_dim-len(original_args)) + (owner,):
                raise ValueError('detector coordinates differ')
            args = original_args
        elif gate == 'OBSERVABLE_INCLUDE':
            args = (olocal[int(args[0])],)
        got = (tick-placements[name]['start_tick'], gate, args, tuple(remapped),
               None if record is None else rlocal[record], None if detector is None else dlocal[detector])
        if got != want:
            raise ValueError(f'packed operation differs for {name} at atom {counts[name]}')
        counts[name] += 1
    for name in names:
        if next(expected[name], None) is not None:
            raise ValueError('packed circuit omits source operations')
        start = placements[name]['start_tick']
        if packed['tick_ranges'][name] != [start, start+units[name]['circuit'].num_ticks+1]:
            raise ValueError('unit duration differs')
    if circuit.num_ticks+1 != max(v[1] for v in packed['tick_ranges'].values()):
        raise ValueError('packed duration differs')
    return {'exact_atom_projection': True, 'atoms': counts,
            'records': circuit.num_measurements, 'detectors': circuit.num_detectors,
            'physical_acceptance': False}
