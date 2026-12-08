"""Apply a bound record/frame candidate for further validation.

This does not change a physical circuit, adopt a production candidate, or
turn a local proof into all-instance acceptance.
"""

import copy
import hashlib
import json

from cultiv._outer import _four_seam as fs


_BODY_ROWS = frozenset([
    695, 1160, 1625, 2090, 2555, 3020, 3485, 3950, 4415, 4880, 5345, 5810, 6275, 6740, 7205, 7669, 8118,
    710, 1175, 1640, 2105, 2570, 3035, 3500, 3965, 4430, 4895, 5360, 5825, 6290, 6755, 7220, 7684, 8133,
    726, 1191, 1656, 2121, 2586, 3051, 3516, 3981, 4446, 4911, 5376, 5841, 6306, 6771, 7236, 7700, 8149,
])
_OUTPUT_ROWS = frozenset([8455, 8462, 8470])


def apply_candidate(candidate, window, gate, gmap):
    """Return a copied map and the separately declared output Pauli frame.

    A stale circuit or original record map is rejected before any patch is
    applied. Consumers must keep the frame: returning only record rows would
    omit part of the conditional quantum instrument.
    """
    def sha(text):
        return hashlib.sha256(text.encode()).hexdigest()

    if candidate.get('schema') != 1 or candidate.get('status') != 'candidate_not_production_adopted':
        raise ValueError('unsupported candidate schema/status')
    original = {str(j): [list(rs), s] for j, (rs, s) in gmap['record_map'].items()}
    inputs = candidate['inputs']
    actual = {
        'window_digest': sha(str(fs.one_record_per_instruction(window.without_noise()))),
        'gate_digest': sha(str(fs.one_record_per_instruction(gate.without_noise()))),
        'record_map_digest': sha(json.dumps(original, sort_keys=True)),
    }
    if any(actual[k] != inputs[k] for k in actual):
        raise ValueError('candidate input binding mismatch')
    body, output = candidate['body_rows'], candidate['output_rows']
    patch = candidate['row_patch']
    if len(body) != 51 or len(output) != 3 or set(body) != _BODY_ROWS or set(output) != _OUTPUT_ROWS or set(map(int, patch)) != _BODY_ROWS | _OUTPUT_ROWS:
        raise ValueError('candidate exceeds or differs from the authorized 54 rows')
    if set(original) != {str(j) for j in range(candidate['n_window_records'])}:
        raise ValueError('incomplete original record map')
    for j, (records, sign) in patch.items():
        if sign not in (0, 1) or records != sorted(set(records)) or any(r < 0 or r >= gate.num_measurements for r in records):
            raise ValueError(f'invalid candidate row {j}')
    frame = copy.deepcopy(candidate['output_frame'])
    if sorted(f['row'] for f in frame) != sorted(output):
        raise ValueError('output frame does not match output rows')
    for f in frame:
        j = str(f['row'])
        if set(f['records']) != set(patch[j][0]) ^ set(original[j][0]) or f['sign'] != patch[j][1] ^ original[j][1]:
            raise ValueError('output frame parity does not match the row patch')
    out = copy.deepcopy(gmap)
    out['record_map'].update({int(j): (list(rs), s) for j, (rs, s) in patch.items()})
    out['boundary_frame_candidate'] = {
        'status': 'candidate_not_production_adopted', 'output_frame': frame,
        'source_candidate_sha256': candidate['source_candidate_sha256'],
        'changed_rows': sorted(body + output),
    }
    return out
