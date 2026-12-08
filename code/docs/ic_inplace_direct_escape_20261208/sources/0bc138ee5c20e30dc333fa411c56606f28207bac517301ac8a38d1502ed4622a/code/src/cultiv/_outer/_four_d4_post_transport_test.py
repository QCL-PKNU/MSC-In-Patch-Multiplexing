import copy

import pytest
import stim

from cultiv._outer import _four_d4_post_transport as tr


def test_complete_physical_transport_and_mutations():
    keys = {i: i for i in range(4)}
    serial = stim.Circuit('R 1\nCX 0 1\nM 1\nRX 3\nCX 3 2\nMX 3')
    parallel = stim.Circuit('RX 3\nR 1\nCX 3 2 0 1\nMX 3\nM 1')
    a, b = tr.atoms(serial, keys), tr.atoms(parallel, keys, record_base=20)
    support = {'P': {0, 1}, 'N': {2, 3}}
    assert tr.transport(a, b, supports=support)['record_map'] == {0: 21, 1: 20}
    assert tr.transport_disjoint(a, b)['record_map'] == {0: 21, 1: 20}
    for text in ['RX 3\nR 1\nCX 3 2 1 0\nMX 3\nM 1',
                 'RX 3\nR 1\nCX 3 2 0 1\nMX 3\nM !1',
                 'RX 3\nR 1\nCX 3 2 0 1\nMX 3']:
        with pytest.raises(ValueError, match='sequence differs'):
            tr.transport(a, tr.atoms(stim.Circuit(text), keys), supports=support)
        with pytest.raises(ValueError, match='event graphs differ'):
            tr.transport_disjoint(a, tr.atoms(stim.Circuit(text), keys))
    with pytest.raises(ValueError, match='cross-component'):
        tr.transport(a, b+tr.atoms(stim.Circuit('CX 0 3'), keys), supports=support)
    bad = copy.deepcopy(b)
    bad[-1] = (bad[-1][0], 20)
    with pytest.raises(ValueError, match='injective'):
        tr.transport(a, bad, supports=support)
    with pytest.raises(ValueError, match='disjoint'):
        tr.transport(a, b, supports={'P': {0, 1, 2}, 'N': {2, 3}})
    with pytest.raises(ValueError, match='event graphs differ'):
        tr.transport_disjoint(tr.atoms(stim.Circuit('H 0\nS 0'), keys),
                              tr.atoms(stim.Circuit('S 0\nH 0'), keys))


def test_interval_extraction_fails_on_partial_measurement():
    circuit = stim.Circuit('M 4\nR 1\nCX 0 1\nM 1\nR 3\nCX 2 3\nM 3\nMPP X0*X2')
    assert tr.record_interval(circuit, 1, 3) == stim.Circuit('R 1\nCX 0 1\nM 1\nR 3\nCX 2 3\nM 3')
    with pytest.raises(ValueError, match='splits'):
        tr.record_interval(stim.Circuit('M 0 1 2'), 1, 2)


def test_actual_post_transports_every_physical_record_and_declared_row(tmp_path):
    import hashlib
    import json
    import os
    from pathlib import Path
    from cultiv._outer import REPO_ROOT, _four_interface as fi, _four_seam as fs
    from cultiv._outer import _four_d4_frame_candidate as frame
    origin = REPO_ROOT/'.collab/checks/20261118-140039-258563/pytest-outer-diagnostic'
    actual = json.loads((origin/'d4_post_physical_projection.json').read_text())
    program = json.loads((origin/'d4_post_audited_program.json').read_text())
    assert program['program_flow']['ok']
    assert actual['program_sha256'] == program['program_digest']
    previous = REPO_ROOT/'.collab/checks/20261118-105005-136691/pytest-outer-diagnostic'
    gate = stim.Circuit((previous/'d4_window_gate.stim').read_text())
    gm = json.loads((previous/'d4_window_mapping.json').read_text())
    window = json.loads((previous/'d4_window_metadata.json').read_text())
    window['circuit'] = stim.Circuit((previous/'d4_window_ideal.stim').read_text())
    gm['record_map'] = {int(j): (rs, sign) for j, (rs, sign) in gm['record_map'].items()}
    candidate = json.loads((REPO_ROOT/'code/docs/outer/d4_d3c0W_g3o0kB_frame_candidate_20261118.json').read_text())
    mapped = frame.apply_candidate(candidate, window, gate, gm)
    key = lambda q: tuple(q) if isinstance(q, list) else q
    source_keys = {i: key(q) for i, q in enumerate(gm['keys'])}
    physical_keys = {i: fi._map_q(key(q), fi._FWD['W']) for q, i in actual['q2i']}
    selected = set(actual['side_qubits']['W'])
    spectators = set().union(*(set(v) for s, v in actual['side_qubits'].items() if s != 'W'))
    result = []
    all_rows = {}
    for stage, label in enumerate(('body:s17:', 'body:s18:')):
        js = [j for j, m in enumerate(window['recmeta']) if m['label'].startswith(label)]
        raw = {r for j in js for r in gm['record_map'][j][0]}
        low, high = min(raw), max(raw)+1
        serial = tr.atoms(tr.record_interval(gate, low, high), source_keys, record_base=low)
        cursor = actual['stages'][stage]['records'][0]
        parallel, support = [], {'P': set(), 'N': set()}
        for block in actual['blocks'][12*stage:12*(stage+1)]:
            for op in block:
                if op['name'] in tr.ANNOTATIONS:
                    continue
                circuit = stim.Circuit()
                circuit.append(op['name'], op['targets'], op['args'])
                count = circuit.num_measurements
                touched = set(op['targets'])
                if touched & spectators:
                    assert touched <= spectators
                else:
                    owner = 'N' if touched & selected else 'P'
                    assert not (touched & selected and touched-selected)
                    support[owner].update(physical_keys[q] for q in touched)
                    parallel.extend(tr.atoms(fs.to_work(circuit, program['frame']['relabel']),
                                             physical_keys, record_base=cursor))
                cursor += count
        assert cursor == actual['stages'][stage]['records'][1]
        correspondence = tr.transport(serial, parallel, supports=support)
        assert correspondence['raw_records'] == high-low
        for j in js:
            rs, sign = mapped['record_map'][j]
            # Six rows also use earlier body records; retain those explicit
            # dependencies for the complete body transport check.
            all_rows[j] = {'post_records': [correspondence['record_map'][r] for r in rs
                                           if r in correspondence['record_map']],
                           'earlier_source_records': [r for r in rs if r not in correspondence['record_map']],
                           'sign': sign}
        result.append(dict(correspondence, declared_rows=len(js), stage=stage,
                           physical_interval=actual['stages'][stage]['layers']))
    assert len(all_rows) == 898
    assert sum(bool(r['earlier_source_records']) for r in all_rows.values()) == 6
    report = {'scope': 'exact post-stage physical operation and signed-record transport only',
              'full_production_window_verified': False, 'production_acceptance': False,
              'program_sha256': program['program_digest'],
              'window_sha256': hashlib.sha256(str(window['circuit']).encode()).hexdigest(),
              'gate_sha256': hashlib.sha256(str(gate).encode()).hexdigest(),
              'stages': result, 'declared_rows': all_rows,
              'raw_records': sum(r['raw_records'] for r in result),
              'earlier_dependent_rows': 6,
              'cost': actual['cost']}
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    (folder/'d4_actual_post_transport.json').write_text(json.dumps(report, indent=2)+'\n')
