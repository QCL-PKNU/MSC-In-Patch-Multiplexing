"""Complete physical-body isomorphism and global signed record transport."""

import hashlib
import json
import os
from pathlib import Path

import stim

from cultiv._outer import REPO_ROOT, _four_interface as fi, _four_seam as fs
from cultiv._outer import _four_d4_frame_candidate as frame
from cultiv._outer import _four_d4_post_transport as tr


def test_actual_full_body_and_every_frame_dependency(tmp_path):
    origin = REPO_ROOT/'.collab/checks/20261118-140628-438358/pytest-outer-diagnostic'
    actual = json.loads((origin/'d4_actual_body_records.json').read_text())
    program = json.loads((origin/'d4_body_audited_program.json').read_text())
    assert program['program_flow']['ok'] and not program['boundary_state_problems']
    assert actual['program_sha256'] == program['program_digest']
    previous = REPO_ROOT/'.collab/checks/20261118-105005-136691/pytest-outer-diagnostic'
    gate = stim.Circuit((previous/'d4_window_gate.stim').read_text())
    gm = json.loads((previous/'d4_window_mapping.json').read_text())
    window = json.loads((previous/'d4_window_metadata.json').read_text())
    window['circuit'] = stim.Circuit((previous/'d4_window_ideal.stim').read_text())
    gm['record_map'] = {int(j): (rs, sign) for j, (rs, sign) in gm['record_map'].items()}
    candidate = json.loads((REPO_ROOT/'code/docs/outer/d4_d3c0W_g3o0kB_frame_candidate_20261118.json').read_text())
    corrected = frame.apply_candidate(candidate, window, gate, gm)
    key = lambda q: tuple(q) if isinstance(q, list) else q
    source_keys = {i: key(q) for i, q in enumerate(gm['keys'])}
    physical_keys = {i: fi._map_q(key(q), fi._FWD['W']) for q, i in actual['q2i']}
    body_rows = [j for j, m in enumerate(window['recmeta']) if m['phase'] == 'body']
    low = gm['segments'][2][0]
    high = min(r for j, m in enumerate(window['recmeta']) if m['phase'] == 'end' for r in gm['record_map'][j][0])
    serial = tr.atoms(tr.record_interval(gate, low, high), source_keys, record_base=low)
    parallel = []
    for op in actual['ops']:
        circuit = stim.Circuit()
        circuit.append(op['name'], op['targets'], op['args'])
        assert circuit.num_measurements == op['n_records']
        parallel.extend(tr.atoms(fs.to_work(circuit, program['frame']['relabel']), physical_keys,
                                 record_base=op['record_base']))
    result = tr.transport_disjoint(serial, parallel)
    raw_map = result['record_map']
    assert set(raw_map) == set(range(low, high))
    rows = {}
    for j in body_rows:
        records, sign = corrected['record_map'][j]
        assert set(records) <= set(raw_map), f'unmapped earlier dependency in row{j}'
        rows[j] = ([raw_map[r] for r in records], sign)
    output_controls = []
    for f in corrected['boundary_frame_candidate']['output_frame']:
        assert set(f['records']) <= set(raw_map)
        output_controls.append(dict(f, records=[raw_map[r] for r in f['records']]))
    assert len(rows) == 8240 and len(output_controls) == 3
    report = {'scope': 'complete strip/merge/post operation graph and signed classical record transport',
              'program_sha256': program['program_digest'],
              'window_sha256': hashlib.sha256(str(window['circuit']).encode()).hexdigest(),
              'gate_sha256': hashlib.sha256(str(gate).encode()).hexdigest(),
              'physical_body_atoms': result['atoms'], 'raw_records': result['raw_records'],
              'record_map': raw_map, 'body_rows': rows,
              'output_controls_in_window_work_coordinates': output_controls,
              'full_production_window_verified': False, 'production_acceptance': False,
              'remaining': ['actual input/output frame and full mechanism response transport',
                            'other required production cases and common layout']}
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    (folder/'d4_actual_body_transport.json').write_text(json.dumps(report, indent=2)+'\n')
