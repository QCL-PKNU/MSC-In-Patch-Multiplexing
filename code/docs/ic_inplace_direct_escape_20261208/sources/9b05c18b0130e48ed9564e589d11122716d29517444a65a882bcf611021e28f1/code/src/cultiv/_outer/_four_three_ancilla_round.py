"""Two/three-ancilla diagnostic V-rev blocks appended to a bound existing native round.

The native round must already measure the retained checks. Removed or deformed
checks must be removed from that round before composition. This adapter does
not turn an algebraic seam into a production certificate.
"""

import copy

import stim

from cultiv._construction import _common_interface as ci
from cultiv._outer import _four_seam as fs
from cultiv._outer import _four_d4 as d4
from cultiv._outer import _four_three_ancilla as three
from cultiv._outer._boundary_frame_instrument import SignedSpan, projected_flows
from cultiv._outer._four_response_constraints import flow_generator_circuit


def compose_round(base, checks, *, data, strip, region, retained_checks=(), retained_codes=()):
    fs._require_round(base, 'D4 base')
    out = copy.deepcopy(base)
    circuit = out['circuit']
    key_to_index = dict(out['k2i'])
    if {v: k for k, v in key_to_index.items()} != out['i2k']:
        raise ValueError('base coordinate maps disagree')
    rows = []
    if len(circuit) and circuit[-1].name != 'TICK':
        circuit.append('TICK')
    native_tiles = {t for code in retained_codes for t in code.tiles}
    plan = [(p, b, None) for p, b in checks] + list(retained_checks)
    for op_id, (primitive, basis, original) in enumerate(plan):
        if original is not None and (original not in native_tiles or original.basis != basis
                                     or original.support != primitive.support):
            raise ValueError('retained-native block is not an original input-code check')
        if isinstance(primitive, three.Primitive):
            if original is not None:
                raise ValueError('three-ancilla retained-native redesign is not authorized')
            built = primitive.circuit(basis=basis,strip=strip,region=region,live_data=data)
        elif isinstance(primitive, d4.Primitive):
            built = primitive.circuit(basis=basis,strip=strip,region=region,live_data=data,
                                      retained_native=original is not None)
        else:
            raise ValueError('undeclared physical primitive')
        for position in built['positions'].values():
            if position not in key_to_index:
                key_to_index[position] = max(key_to_index.values(), default=-1)+1
        index_map = {i: key_to_index[q] for i, q in built['positions'].items()}
        start = circuit.num_ticks
        record_offset = circuit.num_measurements
        block = _remap(built['circuit'], index_map)
        circuit += block
        tile = ci.pauli((q, basis) for q in primitive.support)
        producer = {'tile': tile, 'ancilla': primitive.measure if isinstance(primitive,three.Primitive) else primitive.a_a, 'ancillas': sorted(primitive.ancillas),
                    'record': record_offset, 'auxiliary_record': record_offset+1,
                    'auxiliary_records': [record_offset+r for r in built.get('auxiliary_records',[1])],
                    'op_id': f'diagnostic/{op_id}', 'variant': built.get('variant','V-rev')}
        if original is not None:
            producer['retained_native'] = {'pauli': ci.pj(original.pauli), 'original_measure': original.measure}
        out['primitives'].append(producer)
        rows.append(dict(producer, start_layer=start, block=str(block), block_digest=ci._sha(str(block))))
    out.update(k2i=key_to_index, i2k={i: q for q, i in key_to_index.items()}, d4_blocks=rows,
               d4_base_digest=ci._sha(str(base['circuit'])), d4_digest=ci._sha(str(circuit)))
    return out


def _remap(circuit, mapping):
    out = stim.Circuit()
    for inst in circuit.flattened():
        targets = []
        for t in inst.targets_copy():
            if t.is_measurement_record_target or t.is_sweep_bit_target or t.is_combiner:
                targets.append(t)
            elif inst.name == 'MPAD':
                targets.append(t)
            elif t.is_x_target:
                targets.append(stim.target_x(mapping[t.value], invert=t.is_inverted_result_target))
            elif t.is_y_target:
                targets.append(stim.target_y(mapping[t.value], invert=t.is_inverted_result_target))
            elif t.is_z_target:
                targets.append(stim.target_z(mapping[t.value], invert=t.is_inverted_result_target))
            else:
                q = mapping[t.value]
                targets.append(stim.target_inv(q) if t.is_inverted_result_target else q)
        out.append(inst.name, targets, inst.gate_args_copy())
    return out


def compare_to_ideal(base, composed, *, data):
    """Full signed instrument on data, preserving ALL base records.

    Both independent paths eliminate the ancilla input/output coordinates.
    No preparation harness or state-specific input assumption is introduced.
    """
    if ci._sha(str(base['circuit'])) != composed['d4_base_digest']:
        raise ValueError('D4 base digest changed')
    expected_record = base['circuit'].num_measurements
    for row in composed['d4_blocks']:
        count = len(row['ancillas'])
        if (count not in (2,3) or len(set(row['ancillas'])) != count
                or row['record'] != expected_record
                or row['auxiliary_records'] != list(range(expected_record+1,expected_record+count))):
            raise ValueError('diagnostic record producer binding differs')
        expected_record += count
    if expected_record != composed['circuit'].num_measurements:
        raise ValueError('diagnostic record count differs')
    ideal = base['circuit'].copy()
    raw_map = {j: (1 << j, 0) for j in range(ideal.num_measurements)}
    for row in composed['d4_blocks']:
        targets = []
        for q, b in row['tile']:
            if targets:
                targets.append(stim.target_combiner())
            targets.append((stim.target_x if b == 'X' else stim.target_z)(composed['k2i'][q]))
        raw_map[ideal.num_measurements] = 1 << row['record'], 0
        ideal.append('MPP', targets)
        ideal.append('TICK')
    ordered = sorted(set(data)) + sorted(set(composed['k2i']) - set(data))
    qmap = {composed['k2i'][q]: i for i, q in enumerate(ordered)}
    actual = flow_generator_circuit(_remap(composed['circuit'], qmap))
    ideal = flow_generator_circuit(_remap(ideal, qmap))
    # Include otherwise idle declared qubits in both flow domains.
    for q in range(len(ordered)):
        actual.append('QUBIT_COORDS', [q], [])
        ideal.append('QUBIT_COORDS', [q], [])
    a, b = fs.flow_space(actual), fs.flow_space(ideal)
    if a['status'] != 'complete' or b['status'] != 'complete':
        return {'ok': False, 'reason': 'complete independent round paths unavailable',
                'actual': a['status'], 'ideal': b['status']}
    paths = {}
    identity = {j: (1 << j, 0) for j in range(ideal.num_measurements)}
    for key in ('flows', 'stim_flows'):
        ap = projected_flows(a[key], raw_map, [], len(ordered), len(data))
        bp = projected_flows(b[key], identity, [], len(ordered), len(data))
        ab, bb = SignedSpan(ap, len(ordered)), SignedSpan(bp, len(ordered))
        equal = all(ab.member(f) == 'signed' for f in bp) and all(bb.member(f) == 'signed' for f in ap)
        raw = SignedSpan(a[key], len(ordered))
        auxiliary = all(raw.member((0, 0, 0, 0, 1 << record, 0)) == 'signed'
                        for row in composed['d4_blocks'] for record in row['auxiliary_records'])
        paths[key] = {'signed_equal_both_directions': equal, 'auxiliary_zero': auxiliary,
                      'actual_projected_rank': len(ab.pivots), 'ideal_projected_rank': len(bb.pivots)}
    return {'ok': all(r['signed_equal_both_directions'] and r['auxiliary_zero'] for r in paths.values()),
            'paths': paths, 'base_records_retained': len(identity)-len(composed['d4_blocks']),
            'status': 'round instrument only; no distance/window/production adoption'}
