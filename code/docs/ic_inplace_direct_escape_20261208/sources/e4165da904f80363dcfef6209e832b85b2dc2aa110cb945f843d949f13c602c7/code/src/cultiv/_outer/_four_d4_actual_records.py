"""Reconstruct global records from the verified native-memory schedule.

The full prefix count anchors the reconstruction. Every captured body record
and the final full-program count must independently agree. No row is silently
discarded or shifted to compensate for a mismatch.
"""

from collections import defaultdict

import stim

from cultiv._outer import _four_seam as fs, _four_d4_post_transport as tr


def global_record_map(pn, body, post, program, *, prefix_records):
    if not (body['program_sha256'] == post['program_sha256'] == program['program_digest']):
        raise ValueError('program binding mismatch')
    layers = fs.layers(pn)
    measured, atoms_by_layer, cursor = [], [], 0
    for layer in layers:
        atoms = tr.atoms(layer, dict(enumerate(range(pn.num_qubits))), record_base=cursor)
        atoms_by_layer.append(atoms)
        measured.append([(s, r) for s, r in atoms if r is not None])
        cursor += layer.num_measurements
    assert cursor == pn.num_measurements
    grouped = defaultdict(list)
    for op in body['ops']:
        circuit = stim.Circuit()
        circuit.append(op['name'], op['targets'], op['args'])
        grouped[op['layer']].extend(tr.atoms(circuit, {q: q for q in op['targets']}, record_base=op['record_base']))
    qmap, direct = {}, {}
    for tick, rows in grouped.items():
        target = atoms_by_layer[tick]
        if len(rows) != len(target):
            raise ValueError('body operation count differs')
        for (a, global_record), (b, local_record) in zip(rows, target):
            if a[:2] != b[:2] or len(a[2]) != len(b[2]):
                raise ValueError('body operation differs')
            for (q, inv), (r, inv2) in zip(a[2], b[2]):
                if inv != inv2 or qmap.setdefault(q, r) != r:
                    raise ValueError('body qubit map differs')
            if (global_record is None) != (local_record is None):
                raise ValueError('body measurement differs')
            if local_record is not None:
                direct[local_record] = global_record
    if len(set(qmap.values())) != len(qmap):
        raise ValueError('body qubit map is not injective')
    inverse = {r: q for q, r in qmap.items()}
    side = post['selected']
    side_qubits = {s: set(qs) for s, qs in post['side_qubits'].items()}
    starts = program['table']['start_s']
    profiles = {s: {} for s in side_qubits if s != side}
    lo = post['stages'][0]['layers'][0]
    for offset, block in enumerate(post['blocks']):
        counts = dict.fromkeys(profiles, 0)
        for op in block:
            if op['name'] in tr.MEASUREMENTS:
                for s in profiles:
                    if set(op['targets']) <= side_qubits[s]:
                        counts[s] += len(op['targets'])
        for s, count in counts.items():
            phase = (lo+offset-starts[s]) % fs.PERIOD
            if profiles[s].setdefault(phase, count) != count:
                raise ValueError('spectator period is not repeatable')
    if any(set(p) != set(range(fs.PERIOD)) for p in profiles.values()):
        raise ValueError('spectator phase coverage incomplete')
    begin = program['table']['B_prep_global']
    if any(measured[:begin]):
        raise ValueError('P-N slice has records before the full-prefix anchor')
    merge_start, merge_end = program['marks']['B_merge_start'], program['marks']['B_merge_end']
    split_end = program['marks']['B_split_end']
    stages = post['stages']
    stage_lengths = [row['layers'][1]-row['layers'][0] for row in stages]
    if (len(stages) != 2 or stage_lengths[0] not in (12, 16)
            or stage_lengths != [stage_lengths[0]]*2
            or stages[0]['layers'][0] != merge_end
            or stages[0]['layers'][1] != stages[1]['layers'][0]
            or stages[-1]['layers'][1] != split_end):
        raise ValueError('post stage cadence differs from approved two-stage schedule')
    stage_layers = stage_lengths[0]
    result, cursor = {}, prefix_records
    for tick in range(begin, len(layers)):
        active = tick < merge_start or tick >= merge_end
        own, native = [], []
        for signature, record in measured[tick]:
            wires = [inverse[q] for q, _ in signature[2]]
            target = native if active and set(wires) <= side_qubits[side] else own
            target.append(record)
        if merge_end <= tick < split_end and (tick-merge_end) % stage_layers >= 6 and native:
            raise ValueError('selected neighbour measured during an idle interval')
        for record in own:
            result[record] = cursor
            cursor += 1
        for s in fs.SIDE_ORDER:
            if s == side:
                for record in native:
                    result[record] = cursor
                    cursor += 1
            elif s in profiles:
                cursor += profiles[s][(tick-starts[s]) % fs.PERIOD]
    if set(result) != set(range(pn.num_measurements)):
        raise ValueError('P-N record coverage incomplete')
    if any(result[r] != g for r, g in direct.items()):
        raise ValueError('reconstructed record differs from captured body')
    if cursor != program['n_records']:
        raise ValueError('reconstructed full record count differs')
    if len(set(result.values())) != len(result):
        raise ValueError('global record map is not injective')
    return {'record_map': result, 'qubit_map': qmap, 'direct_body_records_checked': len(direct),
            'spectator_phase_records': profiles, 'full_record_count': cursor}
