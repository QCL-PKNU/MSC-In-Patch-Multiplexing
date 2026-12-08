"""Actual body comparison for another corner's native neighbour schedule.

An identical event graph proves disjoint reordering. If native gate order
changes, measurement identities supply only a candidate record permutation:
complete signed instruments and every declared error response MUST be checked
separately. This module never certifies that such a candidate is equivalent.
"""

import json
from collections import defaultdict
import stim

from cultiv._outer import _four_interface as fi, _four_seam as fs
from cultiv._outer import _four_d4_frame_candidate as frame, _four_d4_post_transport as tr
from cultiv._outer._four_d4_body_context import tick_signatures


def measurement_identity_candidate(source, actual):
    def index(rows):
        occurrences, out = defaultdict(int), {}
        for signature, record in rows:
            if record is None:
                continue
            identity = signature, occurrences[signature]
            occurrences[signature] += 1
            out[identity] = record
        if len(set(out.values())) != len(out):
            raise ValueError('duplicate measurement record')
        return out
    a, b = index(source), index(actual)
    if set(a) != set(b):
        raise ValueError('measurement identities differ')
    return {'record_map': {r: b[event] for event, r in a.items()},
            'raw_records': len(a), 'source_atoms': len(source), 'actual_atoms': len(actual),
            'candidate_only': True}


def load_context(*, origin, program_name, window_origin, candidate_path, side):
    physical = json.loads((origin/'d4_actual_body_records.json').read_text())
    program = json.loads((origin/program_name).read_text())
    assert program['program_flow']['ok'] and physical['program_sha256'] == program['program_digest']
    gate = stim.Circuit((window_origin/'d4_window_gate.stim').read_text())
    gm = json.loads((window_origin/'d4_window_mapping.json').read_text())
    window = json.loads((window_origin/'d4_window_metadata.json').read_text())
    window['circuit'] = stim.Circuit((window_origin/'d4_window_ideal.stim').read_text())
    window['observables'] = {int(j): value for j, value in window['observables'].items()}
    gm['record_map'] = {int(j): (rs, sign) for j, (rs, sign) in gm['record_map'].items()}
    candidate = json.loads(candidate_path.read_text())
    corrected = frame.apply_candidate(candidate, window, gate, gm)
    key = lambda q: tuple(q) if isinstance(q, list) else q
    keys = {i: key(q) for i, q in enumerate(gm['keys'])}
    inverse = {q: i for i, q in keys.items()}
    coords = {i: fi._map_q(key(q), fi._FWD[side]) for q, i in physical['q2i']}
    qmap = {i: inverse[q] for i, q in coords.items() if q in inverse}
    low = gm['segments'][2][0]
    high = min(r for j, m in enumerate(window['recmeta']) if m['phase'] == 'end' for r in gm['record_map'][j][0])
    source = fs.one_record_per_instruction(gate.without_noise())
    before, after, cursor = stim.Circuit(), stim.Circuit(), 0
    for inst in source.flattened():
        count = stim.Circuit(str(inst)).num_measurements
        if cursor < low:
            before.append(inst)
        elif cursor >= high:
            after.append(inst)
        cursor += count
    assert before.num_measurements == low and after.num_measurements == gate.num_measurements-high
    before.append('TICK')
    actual = before.copy()
    global_to_local = {}
    layer = physical['segments'][0]['layers'][0]
    for op in physical['ops']:
        while layer < op['layer']:
            actual.append('TICK')
            layer += 1
        unit = stim.Circuit()
        unit.append(op['name'], [qmap[q] for q in op['targets']], op['args'])
        unit = fs.to_work(unit, program['frame']['relabel'])
        for j in range(unit.num_measurements):
            global_to_local[op['record_base']+j] = actual.num_measurements+j
        actual += unit
    while layer < physical['segments'][-1]['layers'][1]:
        actual.append('TICK')
        layer += 1
    assert actual.num_measurements == high
    actual += after
    assert actual.num_measurements == gate.num_measurements
    original_body = tr.atoms(tr.record_interval(gate, low, high), keys, record_base=low)
    actual_body = tr.atoms(tr.record_interval(actual, low, high), keys, record_base=low)
    try:
        event_map = dict(tr.transport_disjoint(original_body, actual_body), exact_event_graph=True)
    except ValueError as ex:
        event_map = dict(measurement_identity_candidate(original_body, actual_body),
                         exact_event_graph=False, event_graph_difference=str(ex))
    permutation = dict(enumerate(range(gate.num_measurements)))
    permutation.update(event_map['record_map'])
    assert len(set(permutation.values())) == gate.num_measurements
    rm = {j: ([permutation[r] for r in rs], sign) for j, (rs, sign) in corrected['record_map'].items()}
    wanted = tick_signatures(source, set(gm['tick_of_slice']))
    actual_cuts = tick_signatures(actual, signatures=set(wanted.values()))
    by_signature = {}
    for tick, signature in actual_cuts.items():
        by_signature.setdefault(signature, []).append(tick)
    tick_map = {}
    for old, signature in wanted.items():
        if signature not in by_signature:
            raise ValueError(f'window slice{old} has no equivalent physical boundary')
        tick_map[old] = min(by_signature[signature])
    assert set(tick_map) == set(gm['tick_of_slice'])
    return {'window': window, 'gate': actual, 'original_gate': gate, 'gmap': gm,
            'candidate': candidate, 'record_map': rm, 'permutation': permutation,
            'tick_map': tick_map, 'global_to_local': global_to_local,
            'event_map': event_map, 'program_digest': program['program_digest']}
