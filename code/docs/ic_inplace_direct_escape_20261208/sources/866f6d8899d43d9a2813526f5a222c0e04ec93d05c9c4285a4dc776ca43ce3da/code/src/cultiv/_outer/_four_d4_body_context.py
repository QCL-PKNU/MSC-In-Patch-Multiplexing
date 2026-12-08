"""Actual production body in the unchanged window input/output harness.

This is a comparison instrument, not the full production input certificate.
Every body gate comes from the captured physical production stream. Reference
preparation and terminal readout are copied from the pinned window harness.
"""

import json
from collections import defaultdict

import stim

from cultiv._outer import REPO_ROOT, _four_interface as fi, _four_seam as fs
from cultiv._outer import _four_d4_frame_candidate as frame
from cultiv._outer import _four_d4_post_transport as tr


BODY_ORIGIN = REPO_ROOT/'.collab/checks/20261118-140628-438358/pytest-outer-diagnostic'
WINDOW_ORIGIN = REPO_ROOT/'.collab/checks/20261118-105005-136691/pytest-outer-diagnostic'
CANDIDATE_PATH = REPO_ROOT/'code/docs/outer/d4_d3c0W_g3o0kB_frame_candidate_20261118.json'


def tick_signatures(circuit, wanted=None, signatures=None):
    counts, tick, out = defaultdict(int), 0, {}
    for inst in circuit.flattened():
        if inst.name == 'TICK':
            tick += 1
            if wanted is None or tick in wanted:
                signature = tuple(sorted(counts.items()))
                if signatures is None or signature in signatures:
                    out[tick] = signature
        elif inst.name not in tr.ANNOTATIONS:
            for t in inst.targets_copy():
                if t.is_qubit_target or t.is_x_target or t.is_y_target or t.is_z_target:
                    counts[t.value] += 1
    return out


def load_context():
    physical = json.loads((BODY_ORIGIN/'d4_actual_body_records.json').read_text())
    program = json.loads((BODY_ORIGIN/'d4_body_audited_program.json').read_text())
    assert program['program_flow']['ok'] and physical['program_sha256'] == program['program_digest']
    gate = stim.Circuit((WINDOW_ORIGIN/'d4_window_gate.stim').read_text())
    gm = json.loads((WINDOW_ORIGIN/'d4_window_mapping.json').read_text())
    window = json.loads((WINDOW_ORIGIN/'d4_window_metadata.json').read_text())
    window['circuit'] = stim.Circuit((WINDOW_ORIGIN/'d4_window_ideal.stim').read_text())
    window['observables'] = {int(j): value for j, value in window['observables'].items()}
    gm['record_map'] = {int(j): (rs, sign) for j, (rs, sign) in gm['record_map'].items()}
    candidate = json.loads(CANDIDATE_PATH.read_text())
    corrected = frame.apply_candidate(candidate, window, gate, gm)
    key = lambda q: tuple(q) if isinstance(q, list) else q
    keys = {i: key(q) for i, q in enumerate(gm['keys'])}
    inverse = {q: i for i, q in keys.items()}
    coords = {i: fi._map_q(key(q), fi._FWD['W']) for q, i in physical['q2i']}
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
    event_map = tr.transport_disjoint(original_body, actual_body)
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
