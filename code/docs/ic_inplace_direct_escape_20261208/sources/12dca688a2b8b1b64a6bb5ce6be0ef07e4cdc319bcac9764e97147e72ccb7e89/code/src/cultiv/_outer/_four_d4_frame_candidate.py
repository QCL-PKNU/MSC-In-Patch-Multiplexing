"""Apply an input-bound D4 diagnostic frame without physical-circuit mutation.

The returned map carries the output quantum frame. It is not a production
adoption certificate; callers must consume both classical and quantum parts.
"""

import copy
import hashlib
import json

from cultiv._outer._boundary_frame_algebra import bits

# Exact canonical payload checked by the two complete paths, causal audit,
# complete response ledger, and negative controls. A new candidate needs its
# own verification/pin; self-reported or rehashed proof fields are insufficient.
VERIFIED_DIAGNOSTIC_PAYLOADS = frozenset({
    '345553118d72a70b870edd7b9482edf297488b53420b44323545e9dd3893c78e',
    '93ba03d51a932ee5185614b414402f57064e5ba70a078878630dc04d319a21ec',
    'a338566ab7d74d7a7490a4eb61f727e480bdd91f6618ecd730f822b1df7350ef',
    '7518b84daa6a8c6b88ab9ac783a7db07e6ac7d4ba7f86bd975f868ae9f993eaf',
})


def apply_candidate(candidate, window, gate, gmap):
    sha = lambda text: hashlib.sha256(text.encode()).hexdigest()
    if candidate.get('schema') != 1 or candidate.get('status') != 'candidate_not_production_adopted':
        raise ValueError('unsupported D4 frame schema/status')
    if sha(str(window['circuit'])) != candidate['inputs']['d4_window_ideal.stim'] or sha(str(gate)) != candidate['inputs']['d4_window_gate.stim']:
        raise ValueError('D4 frame circuit binding mismatch')
    original = {str(j): [list(rs), s] for j, (rs, s) in gmap['record_map'].items()}
    identity = {k: gmap[k] for k in ('keys', 'tick_of_slice', 'segments', 'data_keys')}
    identity['record_map'] = original
    if sha(json.dumps(identity, sort_keys=True)) != candidate['mapping_context_sha256']:
        raise ValueError('D4 frame mapping context changed')
    rows = candidate['record_map']
    if set(rows) != set(original) or set(rows) != {str(j) for j in range(window['circuit'].num_measurements)}:
        raise ValueError('D4 frame record coverage mismatch')
    variable = set(candidate['variable_rows'])
    for j, (rs, sign) in rows.items():
        if sign not in (0, 1) or rs != sorted(set(rs)) or any(type(r) is not int or not 0 <= r < gate.num_measurements for r in rs):
            raise ValueError('invalid D4 frame record row')
        if rows[j] != original[j] and int(j) not in variable:
            raise ValueError('D4 frame changes an undeclared row')
    frame = copy.deepcopy(candidate['output_frame'])
    if sorted(f['row'] for f in frame) != sorted(candidate['output_rows']):
        raise ValueError('D4 frame output correction coverage mismatch')
    refs = {i for i, q in enumerate(gmap['keys']) if isinstance(q, (list, tuple)) and q and q[0] == 'R'}
    for f in frame:
        j = str(f['row'])
        if set(f['records']) != set(rows[j][0]) ^ set(original[j][0]) or f['sign'] != rows[j][1] ^ original[j][1]:
            raise ValueError('D4 output frame does not match record change')
        support = set(bits(int(f['x'], 16) | int(f['z'], 16)))
        if support & refs or any(q >= window['circuit'].num_qubits for q in support):
            raise ValueError('D4 output frame touches a reference or gate-only ancilla')
    # Recheck the actual declared segment and per-stage causality, independently
    # of any saved pass flag. End-frame controls must precede the end harness.
    for boundary, (lo, hi) in zip(window['boundaries'], gmap['segments']):
        for j in range(*boundary['records']):
            if any(not lo <= r < hi for r in rows[str(j)][0]):
                raise ValueError('D4 frame row leaves its segment')
    stage_ends = {}
    for j, meta in enumerate(window['recmeta']):
        if meta['phase'] == 'body':
            stage = meta['label'].rsplit(':', 1)[0]
            stage_ends[stage] = max(stage_ends.get(stage, -1), max(original[str(j)][0], default=-1))
    for j, meta in enumerate(window['recmeta']):
        if meta['phase'] == 'body' and max(rows[str(j)][0], default=-1) > stage_ends[meta['label'].rsplit(':', 1)[0]]:
            raise ValueError('D4 frame uses a future stage record')
    end = min(r for j, meta in enumerate(window['recmeta']) if meta['phase'] in ('end', 'final') for r in original[str(j)][0])
    if any(r >= end for f in frame for r in f['records']):
        raise ValueError('D4 output frame uses a terminal record')
    if sha(json.dumps(candidate, sort_keys=True)) not in VERIFIED_DIAGNOSTIC_PAYLOADS:
        raise ValueError('D4 frame payload lacks an independently verified pin')
    out = copy.deepcopy(gmap)
    out['record_map'] = {int(j): (list(rs), sign) for j, (rs, sign) in rows.items()}
    out['boundary_frame_candidate'] = {'status': 'candidate_not_production_adopted',
        'output_frame': frame, 'source_candidate_sha256': candidate['candidate_source_sha256'],
        'changed_rows': sorted(j for j in variable if rows[str(j)] != original[str(j)])}
    return out
