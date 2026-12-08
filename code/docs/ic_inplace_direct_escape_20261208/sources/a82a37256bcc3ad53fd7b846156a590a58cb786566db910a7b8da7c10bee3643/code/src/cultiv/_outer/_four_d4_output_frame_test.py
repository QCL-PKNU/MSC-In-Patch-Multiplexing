import copy
import json
import os
from pathlib import Path

import pytest
import stim

from cultiv._outer import REPO_ROOT, _four_interface as fi, _four_seam as fs
from cultiv._outer import _four_d4_body_context as ctx, _four_d4_output_frame as frame
from cultiv._outer._boundary_frame_algebra import bits


def test_actual_output_correction_in_original_physical_frame(tmp_path):
    body = json.loads((ctx.BODY_ORIGIN/'d4_actual_body_records.json').read_text())
    program = json.loads((ctx.BODY_ORIGIN/'d4_body_audited_program.json').read_text())
    transport = json.loads((REPO_ROOT/'.collab/checks/20261118-141944-860961/pytest-outer-diagnostic/d4_actual_body_transport.json').read_text())
    mapping = json.loads((REPO_ROOT/'.collab/checks/20261118-142740-140449/pytest-outer-diagnostic/d4_actual_global_record_map.json').read_text())
    assert body['program_sha256'] == program['program_digest'] == transport['program_sha256'] == mapping['program_digest']
    candidate = json.loads(ctx.CANDIDATE_PATH.read_text())
    gm = json.loads((ctx.WINDOW_ORIGIN/'d4_window_mapping.json').read_text())
    meta = json.loads((ctx.WINDOW_ORIGIN/'d4_window_metadata.json').read_text())['recmeta']
    q2i = {tuple(q): i for q, i in body['q2i'] if isinstance(q, list)}
    w2g = {i: q2i[fi._map_q(tuple(q), fi._INV['W'])] for i, q in enumerate(gm['keys'])
           if q[0] != 'R' and fi._map_q(tuple(q), fi._INV['W']) in q2i}
    p_data = {q2i[fs._k(q)] for q in fs._cached_patch(3, 0)['code'].data}
    h_qubits = p_data if program['frame']['ba'] else set()
    record_map = {int(r): g for r, g in transport['record_map'].items()}
    converted = frame.translate_output_frame(candidate['output_frame'], keys=gm['keys'],
        window_to_global=w2g, record_map=record_map, h_qubits=h_qubits, relabel=program['frame']['relabel'])
    assert len(converted) == 3
    for correction in converted:
        support = dict(correction['pauli'])
        assert max(correction['records']) < program['n_records']
        for j, row in enumerate(meta):
            if row['phase'] not in ('end', 'final'):
                continue
            anti = 0
            for q, b in row['pauli']:
                if q[0] == 'R':
                    continue
                target = q2i[fi._map_q(tuple(q), fi._INV['W'])]
                if bool(program['frame']['relabel']) != (target in h_qubits):
                    b = {'X': 'Z', 'Z': 'X', 'Y': 'Y'}[b]
                anti ^= target in support and support[target] != b
            assert anti == (j == correction['row'])
    # Check the actual final layer, including the resumed N reset, rather
    # than relying solely on the BA label in the report.
    pn = stim.Circuit((ctx.BODY_ORIGIN/'actual_snapshot_0.stim').read_text())
    inverse = {v: int(k) for k, v in mapping['qubit_map'].items()}
    hs, reset = set(), set()
    for inst in fs.layers(pn)[-1]:
        if inst.name == 'H':
            hs.update(inverse[t.value] for t in inst.targets_copy())
        elif inst.name in ('R', 'RX'):
            reset.update(inverse[t.value] for t in inst.targets_copy())
        else:
            raise AssertionError(f'unexpected final operation{inst.name}')
    assert hs == h_qubits
    assert not reset & {q for f in converted for q, _ in f['pauli']}
    missing = dict(record_map)
    missing.pop(candidate['output_frame'][0]['records'][0])
    with pytest.raises(ValueError, match='record has no physical map'):
        frame.translate_output_frame(candidate['output_frame'], keys=gm['keys'], window_to_global=w2g,
                                     record_map=missing, h_qubits=h_qubits, relabel=program['frame']['relabel'])
    report = {'program_digest': program['program_digest'], 'output_frame': converted,
              'terminal_rows_checked_per_correction': sum(m['phase'] in ('end', 'final') for m in meta),
              'actual_h2_and_reset_support_checked': True, 'production_acceptance': False,
              'scope': 'all three corrections translated to actual global records and original physical output frame'}
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    (folder/'d4_actual_physical_output_frame.json').write_text(json.dumps(report, indent=2)+'\n')
