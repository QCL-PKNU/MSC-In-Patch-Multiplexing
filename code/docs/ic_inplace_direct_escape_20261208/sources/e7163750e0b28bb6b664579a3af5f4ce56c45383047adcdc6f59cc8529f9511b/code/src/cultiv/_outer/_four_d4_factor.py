"""Exact spatial factorization of the independent symbolic flow path.

Connected components include every multi-qubit gate and measured product.
All qubit and record coordinates are lifted back before the unchanged global
signed-span comparison against Stim. No component or idle qubit is omitted.
Unsupported instructions use the unfactored path instead of being ignored.
"""

import hashlib
from pathlib import Path
import stim

from cultiv._outer import _four_seam as fs
from cultiv._outer import _four_d4_flow as fast

SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def factor(circuit):
    n = circuit.num_qubits
    parent = list(range(n+1))  # n is the zero-qubit MPAD component.
    def root(q):
        while parent[q] != q:
            parent[q] = parent[parent[q]]
            q = parent[q]
        return q
    atoms, nr, ignored = [], 0, {}
    for inst in circuit.flattened():
        name = inst.name
        if name in fs._ANNOT: continue
        gd = stim.gate_data(name)
        if gd.is_noisy_gate and not gd.produces_measurements:
            ignored[name] = ignored.get(name, 0)+1
            continue
        targets = inst.targets_copy()
        if any(t.is_measurement_record_target or t.is_sweep_bit_target for t in targets):
            return None
        if name == 'MPP':
            groups, current = [], []
            for t in targets:
                if current and not current[-1].is_combiner and not t.is_combiner:
                    groups.append(current); current = []
                current.append(t)
            if current: groups.append(current)
        elif name in fs._RESET1 or name in fs._MEAS1 or name in fs._MR1 or name == 'MPAD':
            groups = [[t] for t in targets]
        elif name in fs._PAIR:
            groups = [targets[j:j+2] for j in range(0, len(targets), 2)]
        elif gd.is_unitary:
            size = len(fs._gate_tableau(name))
            groups = [targets[j:j+size] for j in range(0, len(targets), size)]
        else:
            return None
        for group in groups:
            qubits = [] if name == 'MPAD' else [t.value for t in group if not t.is_combiner]
            if qubits:
                anchor = root(qubits[0])
                for q in qubits[1:]: parent[root(q)] = anchor
            op = stim.CircuitInstruction(name, group, inst.gate_args_copy())
            recs = list(range(nr, nr+op.num_measurements)); nr += op.num_measurements
            atoms.append((op, qubits, recs))
    assert nr == circuit.num_measurements
    parts = {}
    for q in range(n):
        parts.setdefault(root(q), {'qubits': [], 'records': [], 'circuit': stim.Circuit()})['qubits'].append(q)
    for part in parts.values(): part['index'] = {q: i for i, q in enumerate(part['qubits'])}
    for op, qs, recs in atoms:
        key = root(qs[0]) if qs else n
        part = parts.setdefault(key, {'qubits': [], 'records': [], 'circuit': stim.Circuit(), 'index': {}})
        targets = []
        for t in op.targets_copy():
            if t.is_combiner or op.name == 'MPAD': targets.append(t); continue
            q = part['index'][t.value]
            if t.is_x_target: target = stim.target_x(q, invert=t.is_inverted_result_target)
            elif t.is_y_target: target = stim.target_y(q, invert=t.is_inverted_result_target)
            elif t.is_z_target: target = stim.target_z(q, invert=t.is_inverted_result_target)
            else: target = stim.target_inv(q) if t.is_inverted_result_target else q
            targets.append(target)
        part['circuit'].append(op.name, targets, op.gate_args_copy())
        part['records'].extend(recs)
    for part in parts.values():
        if part['qubits']:
            part['circuit'].append('QUBIT_COORDS', [len(part['qubits'])-1], [])
    return list(parts.values()), ignored


def _lift(mask, coordinates):
    out = 0
    while mask:
        bit = mask & -mask
        out |= 1 << coordinates[bit.bit_length()-1]
        mask ^= bit
    return out


def flows_symbolic(circuit):
    partition = factor(circuit)
    if partition is None:
        return fast.flows_symbolic(circuit)
    parts, ignored = partition
    result = {'available': True, 'flows': [], 'n': circuit.num_qubits, 'n_records': circuit.num_measurements,
              'deterministic_measurements': 0, 'random_measurements': 0, 'ignored_noise': ignored}
    for part in parts:
        if not part['qubits']:
            # MPAD's literal 0/1 targets may contribute to Stim's reported
            # qubit extent. Global idle-qubit identity flows are already
            # included above; this component contributes only constants.
            assert all(op.name == 'MPAD' for op in part['circuit'])
            values = [t.value for op in part['circuit'] for t in op.targets_copy()]
            assert len(values) == len(part['records'])
            result['flows'].extend((0, 0, 0, 0, 1 << r, value) for r, value in zip(part['records'], values))
            result['deterministic_measurements'] += len(values)
            continue
        local = fast.flows_symbolic(part['circuit'])
        if not local['available']: return local
        result['flows'].extend(tuple(_lift(v, part['qubits']) for v in row[:4]) +
                               (_lift(row[4], part['records']), row[5]) for row in local['flows'])
        for key in ('deterministic_measurements', 'random_measurements'):
            result[key] += local[key]
    return result


flow_space = fast._with_globals(fs.flow_space, flows_symbolic=flows_symbolic,
                                compare_flow_spaces=fast.compare_flow_spaces)
