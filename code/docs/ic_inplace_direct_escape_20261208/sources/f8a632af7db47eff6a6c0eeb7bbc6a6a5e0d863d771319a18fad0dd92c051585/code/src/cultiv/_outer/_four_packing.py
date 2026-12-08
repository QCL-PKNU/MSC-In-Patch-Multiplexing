"""Exact geometric packing and record-preserving circuit assembly.

Units may contain internal ICs and their entire four-neighbour outer schedule.
The footprint is reserved for the full schedule, so the spatial proof covers
every relative time offset. This module does not certify an input unit's
logical instrument, distance, decoder, or the full research acceptance.
"""

import math

import stim


def _point(p):
    if len(p) != 2 or any(not math.isfinite(x) or 2*x != round(2*x) for x in p):
        raise ValueError('positions must be finite integer or half-integer pairs')
    return tuple(int(2*x) for x in p)


def lattice_collisions(footprints, pitch):
    """Find collisions with ANY nonzero rectangular lattice translation.

    Two positions overlap in some translates iff their residues modulo the
    pitch agree. Checking only the eight nearest lattice cells is insufficient
    for a sparse or nonconvex unit. Coordinates use exact half-grid integers.
    """
    px, py = pitch
    if any(type(p) is not int or p <= 0 for p in pitch):
        raise ValueError('pitch must contain two positive integers')
    seen, collisions = {}, []
    if not footprints or any(not fp for fp in footprints.values()):
        raise ValueError('nonempty footprints required for every unit')
    for name, fp in sorted(footprints.items()):
        for point in sorted(fp):
            x, y = _point(point)
            key = x % (2*px), y % (2*py)
            previous = seen.get(key)
            if previous is None:
                seen[key] = name, x, y
            elif (x, y) != previous[1:]:
                other, ox, oy = previous
                collisions.append({'unit_a': name, 'unit_b': other,
                                   'a': [x/2, y/2], 'b': [ox/2, oy/2],
                                   'cell_offset': [(x-ox)//(2*px), (y-oy)//(2*py)]})
    return collisions


def minimum_rectangular_lattice(footprints):
    """Exhaustive minimum area in the positive integer rectangular family.

    A pitch beyond the bounding-box width cannot improve a smaller vertical
    pitch: at that width all horizontal translates are already disjoint.
    Thus the finite search also covers every larger rectangular pitch.
    """
    if not footprints or any(not fp for fp in footprints.values()):
        raise ValueError('nonempty footprints required for every unit')
    points = {_point(p) for fp in footprints.values() for p in fp}
    width = (max(x for x, _ in points)-min(x for x, _ in points))//2 + 1
    height = (max(y for _, y in points)-min(y for _, y in points))//2 + 1
    candidates = sorted((x*y, x, y) for x in range(1, width+1) for y in range(1, height+1))
    for tried, (area, px, py) in enumerate(candidates, 1):
        # Coincident coordinates in different unit kinds denote the same
        # unshifted site. Only distinct sites with equal residues collide at
        # a nonzero lattice translation. Canonicalize once, independent of
        # how many retry variants repeat an identical physical footprint.
        residues = set()
        for x, y in points:
            residue = x % (2*px), y % (2*py)
            if residue in residues:
                break
            residues.add(residue)
        else:
            return {'pitch': [px, py], 'area': area, 'candidates_checked': tried,
                    'family': 'positive integer rectangular lattices',
                    'coverage': 'all nonzero lattice translations', 'minimality': 'exhaustive_in_declared_family'}
    raise AssertionError('bounding-box pitch must be feasible')


def _qubits(inst):
    return [t.value for t in inst.targets_copy()
            if t.is_qubit_target or t.is_x_target or t.is_y_target or t.is_z_target]


def circuit_footprint(circuit, positions, reserved=()):
    """All physical/noise support plus explicitly reserved padding sites."""
    points = {q: _point(p) for q, p in positions.items()}
    if len(set(points.values())) != len(points):
        raise ValueError('two qubits share one physical position')
    used = set()
    for inst in circuit.flattened():
        if inst.name not in ('QUBIT_COORDS', 'SHIFT_COORDS', 'TICK', 'DETECTOR', 'OBSERVABLE_INCLUDE', 'MPAD'):
            used.update(_qubits(inst))
    if not used <= points.keys():
        raise ValueError('physical or noise target has no position')
    return frozenset(tuple(positions[q]) for q in used) | frozenset(tuple(p) for p in reserved if _point(p) is not None)


def _layers(circuit):
    result = [[]]
    for inst in circuit.flattened():
        if inst.name == 'TICK': result.append([])
        else: result[-1].append(inst)
    return result


def _iter_layers(circuit):
    block = []
    for inst in circuit.flattened():
        if inst.name == 'TICK':
            yield block
            block = []
        else:
            block.append(inst)
    yield block


def pack_circuits(units, placement, *, collect_origins=True):
    """Interleave disjoint units without altering gates, noise or record use.

    units[name] has circuit, positions and optional reserved positions.
    placement[name] has translation and nonnegative start_tick. Record controls
    and detector/observable rec references are remapped as measurements are
    emitted. Observable IDs are made disjoint. Coordinate shifts are expanded
    locally so one unit cannot change another unit's annotation coordinates.
    Sweep inputs are independent per unit and their index maps are returned.
    A correlated-error chain across TICK boundaries is refused because another
    unit's chain could otherwise change ELSE_CORRELATED_ERROR conditioning.
    No extra noise channel, reset, measurement, or postselection is inserted.
    """
    if not units or set(units) != set(placement):
        raise ValueError('one placement required per unit')
    owners, qmaps, layers, records, observable_maps = {}, {}, {}, {}, {}
    lengths = {}
    sweep_maps, detector_maps = {}, {}
    coordinates, observable_next, sweep_next, total_layers = {}, 0, 0, 0
    for name, unit in sorted(units.items()):
        shift = _point(placement[name]['translation'])
        start = placement[name]['start_tick']
        if type(start) is not int or start < 0:
            raise ValueError('start_tick must be a nonnegative integer')
        circuit = unit['circuit']
        positions = unit['positions']
        fp = circuit_footprint(circuit, positions, unit.get('reserved', ())) | frozenset(map(tuple, positions.values()))
        for p in fp:
            x, y = _point(p)
            key = x+shift[0], y+shift[1]
            if key in owners:
                raise ValueError(f'physical/reserved collision: {name} and {owners[key]} at {key}')
            owners[key] = name
        qmaps[name] = {}
        for q, p in sorted(positions.items()):
            x, y = _point(p)
            key = x+shift[0], y+shift[1]
            # Include declared idle qubits too: they may acquire later noise.
            if key in coordinates:
                raise ValueError('declared idle qubits overlap across units')
            qmaps[name][q] = len(coordinates)
            coordinates[key] = qmaps[name][q]
        layers[name], records[name] = iter(_iter_layers(circuit)), []
        lengths[name] = circuit.num_ticks+1
        total_layers = max(total_layers, start+lengths[name])
        observable_maps[name] = {i: observable_next+i for i in range(circuit.num_observables)}
        observable_next += circuit.num_observables
        sweep_maps[name] = {i: sweep_next+i for i in range(circuit.num_sweep_bits)}
        sweep_next += circuit.num_sweep_bits
        detector_maps[name] = []
    out = stim.Circuit()
    for (x, y), q in sorted(coordinates.items(), key=lambda item: item[1]):
        out.append('QUBIT_COORDS', [q], [x/2, y/2])
    shifts = {name: [] for name in units}
    coord_dim = max((len(i.gate_args_copy()) for u in units.values()
                     for i in u['circuit'].flattened() if i.name == 'DETECTOR'), default=0)
    origins, measurement_count, detector_count = [], 0, 0
    for tick in range(total_layers):
        for owner, name in enumerate(sorted(units)):
            local_tick = tick-placement[name]['start_tick']
            if not 0 <= local_tick < lengths[name]: continue
            has_chain = False
            for inst in next(layers[name]):
                if inst.name == 'E':
                    has_chain = True
                elif inst.name == 'ELSE_CORRELATED_ERROR' and not has_chain:
                    raise ValueError('correlated error chain crosses a TICK or lacks its initial E')
                if inst.name == 'QUBIT_COORDS': continue
                args = inst.gate_args_copy()
                if inst.name == 'SHIFT_COORDS':
                    shifts[name] += [0] * max(0, len(args)-len(shifts[name]))
                    for i, value in enumerate(args): shifts[name][i] += value
                    continue
                targets = []
                for t in inst.targets_copy():
                    if t.is_measurement_record_target:
                        j = len(records[name])+t.value
                        if not 0 <= j < len(records[name]):
                            raise ValueError('unit references a future/missing record')
                        targets.append(stim.target_rec(records[name][j]-measurement_count))
                    elif t.is_sweep_bit_target:
                        targets.append(stim.target_sweep_bit(sweep_maps[name][t.value]))
                    elif t.is_combiner:
                        targets.append(t)
                    elif inst.name == 'MPAD':
                        targets.append(t)
                    else:
                        q = qmaps[name][t.value]
                        if t.is_x_target: targets.append(stim.target_x(q, invert=t.is_inverted_result_target))
                        elif t.is_y_target: targets.append(stim.target_y(q, invert=t.is_inverted_result_target))
                        elif t.is_z_target: targets.append(stim.target_z(q, invert=t.is_inverted_result_target))
                        else: targets.append(stim.target_inv(q) if t.is_inverted_result_target else q)
                if inst.name == 'DETECTOR':
                    args = [v+(shifts[name][i] if i < len(shifts[name]) else 0) for i, v in enumerate(args)]
                    # Use the same owner coordinate index for every detector.
                    args += [0]*(coord_dim-len(args)) + [owner]
                    detector_maps[name].append(detector_count)
                    detector_count += 1
                elif inst.name == 'OBSERVABLE_INCLUDE':
                    args = [observable_maps[name][int(args[0])]]
                out.append(inst.name, targets, args)
                if collect_origins:
                    origins.append((name, local_tick, inst.name))
                n = inst.num_measurements
                records[name].extend(range(measurement_count, measurement_count+n))
                measurement_count += n
        if tick+1 < total_layers: out.append('TICK')
    return {'circuit': out, 'qubit_maps': qmaps, 'record_maps': records,
            'observable_maps': observable_maps, 'sweep_maps': sweep_maps,
            # Origins describe append calls, not final instruction indices:
            # Stim can coalesce adjacent instructions.
            'detector_maps': detector_maps, 'origins': origins,
            'tick_ranges': {name: [placement[name]['start_tick'],
                                   placement[name]['start_tick']+lengths[name]] for name in units},
            'status': 'assembled_geometry_only', 'logical_acceptance': False}


def activation_ledger(packed):
    """Cumulative R/RX occupancy on the entire packed schedule.

    A unit ending early does not release activated sites. Its contribution
    therefore includes the tail until the end of the packed schedule. Reserved
    but never reset padding is geometric area, not activated-qubit cost.
    This is an uncertified configuration ledger, not an output-cost estimate.
    """
    circuit = packed['circuit']
    owner = {q: name for name, mapping in packed['qubit_maps'].items() for q in mapping.values()}
    seen = {name: set() for name in packed['qubit_maps']}
    profiles = {name: [] for name in seen}
    first_reset = {}
    for tick, block in enumerate(_iter_layers(circuit)):
        for inst in block:
            if inst.name in ('R', 'RX'):
                for target in inst.targets_copy():
                    q = target.value
                    if q not in owner:
                        raise ValueError('reset target outside the packing ownership map')
                    seen[owner[q]].add(q)
                    first_reset.setdefault(q, tick)
        for name in seen:
            profiles[name].append(len(seen[name]))
    total = [sum(profile[t] for profile in profiles.values()) for t in range(len(next(iter(profiles.values()))))]
    return {'label': 'uncertified_configuration',
            'rule': 'cumulative R/RX activation; no release before packed schedule end',
            'n_layers': len(total), 'activated_per_layer': total, 'K': sum(total),
            'per_unit': {name: {'activated_per_layer': profile, 'K': sum(profile),
                               'tail_K': sum(profile[packed['tick_ranges'][name][1]:])}
                         for name, profile in profiles.items()},
            'first_reset': first_reset}


def pack_output_frames(frames, packed):
    """Transport record-controlled Pauli frames without executing new gates.

    Record IDs are absolute, and a row label is local to its owning unit.
    These are metadata for the already verified source instruments; transport
    cannot establish the validity of the source frames themselves.
    """
    if set(frames) != set(packed['qubit_maps']):
        raise ValueError('output frames must cover every packed unit')
    result = {}
    for name, rows in frames.items():
        qmap, rmap = packed['qubit_maps'][name], packed['record_maps'][name]
        converted = []
        labels = set()
        for row in rows:
            if row['row'] in labels or row['sign'] not in (0, 1):
                raise ValueError('invalid or repeated output frame row')
            labels.add(row['row'])
            support = row['pauli']
            if len({q for q, _ in support}) != len(support):
                raise ValueError('repeated output Pauli target')
            if any(q not in qmap or basis not in ('X', 'Y', 'Z') for q, basis in support):
                raise ValueError('output Pauli has no physical map')
            if any(type(r) is not int or not 0 <= r < len(rmap) for r in row['records']):
                raise ValueError('output frame record has no physical map')
            converted.append(dict(row, pauli=[[qmap[q], b] for q, b in support],
                                  records=[rmap[r] for r in row['records']]))
        result[name] = converted
    return result
