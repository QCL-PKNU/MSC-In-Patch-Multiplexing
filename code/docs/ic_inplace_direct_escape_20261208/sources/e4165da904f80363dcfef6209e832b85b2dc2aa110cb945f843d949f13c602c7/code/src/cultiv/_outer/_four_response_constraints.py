"""Unsigned backward constraints for diagnostic record-parity determinism.

The returned homogeneous GF(2) equations describe every parity m with a flow
I -> (+/-) I xor rec[m], for arbitrary input. Signs are intentionally not
predicted; candidate signs must be checked by the protected exact-flow oracle.
This module does not construct or accept an outer circuit.
"""

import stim


def flow_generator_circuit(circuit: stim.Circuit) -> stim.Circuit:
    """Analysis-only splitting for bundled-measurement flow-generator bugs.

Stim 1.14 can reverse MPP record indices; bundled MPAD/MR also have reported
bugs. A zero SHIFT_COORDS separates records so Circuit.append cannot merge
them again. This changes neither physical gates, record order, nor TICKs.
Never substitute this annotated circuit for the actual noise/slice circuit.
"""
    out = stim.Circuit()
    for inst in circuit.flattened():
        targets = inst.targets_copy()
        if inst.name == 'MPP':
            groups = []
            group = []
            combine = False
            for t in targets:
                if t.is_combiner:
                    group.append(t)
                    combine = True
                    continue
                if group and not combine:
                    groups.append(group)
                    group = []
                group.append(t)
                combine = False
            if group:
                groups.append(group)
        elif stim.gate_data(inst.name).produces_measurements:
            width = 2 if inst.name in ('MXX', 'MYY', 'MZZ') else 1
            groups = [targets[i:i + width] for i in range(0, len(targets), width)]
        else:
            out.append(inst)
            continue
        for group in groups:
            out.append(inst.name, group, inst.gate_args_copy())
            out.append('SHIFT_COORDS', [], [0])
    assert out.num_measurements == circuit.num_measurements
    assert out.num_ticks == circuit.num_ticks
    return out


def parity_constraints(circuit: stim.Circuit) -> list[int]:
    """Propagate all record-selection variables backwards simultaneously.

Each x[q], z[q] is a linear form in the raw-record selection bits. At a
measurement/reset the commutation requirement adds a homogeneous equation.
At the input every remaining Pauli component must vanish. Thus these are both
necessary and sufficient unsigned-flow conditions, not sampled constraints.
Unknown operations and classical controls fail closed.
"""
    x = [0] * circuit.num_qubits
    z = [0] * circuit.num_qubits
    equations = set()
    cursor = circuit.num_measurements
    single = {'M': 'Z', 'MZ': 'Z', 'MX': 'X', 'MY': 'Y'}
    mr = {'MR': 'Z', 'MRZ': 'Z', 'MRX': 'X', 'MRY': 'Y'}
    resets = {'R': 'Z', 'RZ': 'Z', 'RX': 'X', 'RY': 'Y'}
    pair = {'MXX': 'X', 'MYY': 'Y', 'MZZ': 'Z'}
    annotations = {'TICK', 'DETECTOR', 'OBSERVABLE_INCLUDE', 'QUBIT_COORDS', 'SHIFT_COORDS'}
    tables = {}

    def commute(product):
        form = 0
        for q, b in product:
            if b in 'XY':
                form ^= z[q]
            if b in 'ZY':
                form ^= x[q]
        if form:
            equations.add(form)

    def reset(q, b):
        commute([(q, b)])
        x[q] = z[q] = 0

    def measure(product):
        nonlocal cursor
        cursor -= 1
        if cursor < 0:
            raise ValueError('measurement count underflow')
        commute(product)
        bit = 1 << cursor
        for q, b in product:
            if b in 'XY':
                x[q] ^= bit
            if b in 'ZY':
                z[q] ^= bit

    for inst in reversed(list(circuit.flattened())):
        name = inst.name
        targets = inst.targets_copy()
        if name in annotations:
            continue
        if any(t.is_measurement_record_target or t.is_sweep_bit_target for t in targets):
            raise ValueError(f'classical control not supported: {name}')
        if name in single or name in mr:
            b = single.get(name, mr.get(name))
            for t in reversed(targets):
                if name in mr:
                    reset(t.value, b)
                measure([(t.value, b)])
        elif name in resets:
            for t in targets:
                reset(t.value, resets[name])
        elif name in pair:
            if len(targets) % 2:
                raise ValueError('unpaired measurement targets')
            for i in reversed(range(0, len(targets), 2)):
                measure([(targets[i].value, pair[name]), (targets[i + 1].value, pair[name])])
        elif name == 'MPP':
            groups = []
            i = 0
            while i < len(targets):
                group = []
                while True:
                    t = targets[i]
                    group.append((t.value, 'X' if t.is_x_target else 'Y' if t.is_y_target else 'Z'))
                    i += 1
                    if i == len(targets) or not targets[i].is_combiner:
                        break
                    i += 1
                groups.append(group)
            for group in reversed(groups):
                if len({q for q, _ in group}) != len(group):
                    raise ValueError('repeated qubit in MPP product')
                measure(group)
        elif name == 'MPAD':
            cursor -= len(targets)  # Constants never affect unsigned determinism.
        elif stim.gate_data(name).is_unitary:
            if name not in tables:
                tab = stim.Tableau.from_named_gate(name).inverse()
                tables[name] = (len(tab), [tab.x_output(i) for i in range(len(tab))],
                                [tab.z_output(i) for i in range(len(tab))])
            n, image_x, image_z = tables[name]
            if len(targets) % n:
                raise ValueError('incomplete unitary target group')
            for i in reversed(range(0, len(targets), n)):
                qs = [t.value for t in targets[i:i + n]]
                old_x, old_z = [x[q] for q in qs], [z[q] for q in qs]
                for j, q in enumerate(qs):
                    xx = zz = 0
                    for k in range(n):
                        a, b = image_x[k][j], image_z[k][j]
                        if a in (1, 2): xx ^= old_x[k]
                        if a in (2, 3): zz ^= old_x[k]
                        if b in (1, 2): xx ^= old_z[k]
                        if b in (2, 3): zz ^= old_z[k]
                    x[q], z[q] = xx, zz
        else:
            raise ValueError(f'unsupported operation: {name}; pass a noiseless circuit')
    if cursor != 0:
        raise ValueError('measurement count mismatch')
    equations.update(x)
    equations.update(z)
    equations.discard(0)
    return sorted(equations)


def row_basis(vectors):
    """Independent echelon rows spanning homogeneous constraints."""
    pivots = {}
    for v in vectors:
        while v:
            p = v.bit_length() - 1
            if p not in pivots:
                pivots[p] = v
                break
            v ^= pivots[p]
    return [pivots[p] for p in sorted(pivots)]
