"""Signed code stabilizers at the actual strip-preparation boundary.

This does not certify the whole B_prep-to-window noise policy or replace
the remaining full production acceptance requirements.
"""

import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import stim

from cultiv._outer import _four_seam as fs, _four_interface as fi
from cultiv._outer import _four_d4_body_context as body
from cultiv._outer import _four_d4_post_transport as tr
from cultiv._outer import _four_d4_flow as fast, _four_d4_prefix as prefix
from cultiv._outer._boundary_frame_algebra import bits


def certify_input_stabilizer_signs(tmp_path, *, origin, program_name, window_origin, side, snapshot_name):
    actual = json.loads((origin/'d4_actual_body_records.json').read_text())
    program = json.loads((origin/program_name).read_text())
    assert program['program_flow']['ok'] and program['program_digest'] == actual['program_sha256']
    pn = stim.Circuit((origin/snapshot_name).read_text())
    layers = fs.layers(pn)
    grouped = defaultdict(list)
    for op in actual['ops']:
        circuit = stim.Circuit()
        circuit.append(op['name'], op['targets'], op['args'])
        grouped[op['layer']].extend(tr.atoms(circuit, {q: q for q in op['targets']}))
    global_to_pn = {}
    for tick, source in grouped.items():
        circuit = fs.join([layers[tick]])
        target = tr.atoms(circuit, dict(enumerate(range(pn.num_qubits))))
        assert len(source) == len(target)
        for (a, _), (b, _) in zip(source, target):
            assert a[:2] == b[:2] and len(a[2]) == len(b[2])
            for (q, inv), (r, inv2) in zip(a[2], b[2]):
                assert inv == inv2
                assert global_to_pn.setdefault(q, r) == r
    assert len(set(global_to_pn.values())) == len(global_to_pn)
    coord_to_pn = {tuple(q): global_to_pn[i] for q, i in actual['q2i'] if isinstance(q, list) and i in global_to_pn}
    boundary = actual['segments'][0]['layers'][0]
    pre = prefix.cut_layers(pn, boundary)
    snapshot = fast.flow_space(pre)
    assert snapshot['status'] == 'complete', snapshot.get('reason')
    n = pre.num_qubits
    vec = lambda f: f[0] | f[1] << n | f[2] << (2*n) | f[3] << (3*n)
    pivots = {}
    for row in snapshot['flows']:
        value = vec(row)
        while value:
            bit = value.bit_length()-1
            if bit not in pivots:
                pivots[bit] = value, row
                break
            v, f = pivots[bit]
            value ^= v
            row = fs.flow_mul(row, f)
    metadata = json.loads((window_origin/'d4_window_metadata.json').read_text())
    rows, absent = [], []
    for j, item in enumerate(metadata['recmeta']):
        if item['phase'] != 'prep' or any(q[0] == 'R' for q, _ in item['pauli']):
            continue
        x = z = 0
        for q, pauli in item['pauli']:
            physical = fi._map_q(tuple(q), fi._INV[side])
            index = coord_to_pn[physical]
            if program['frame']['relabel']:
                pauli = {'X': 'Z', 'Z': 'X', 'Y': 'Y'}[pauli]
            x ^= int(pauli in 'XY') << index
            z ^= int(pauli in 'ZY') << index
        target = x << (2*n) | z << (3*n)
        result = (0, 0, 0, 0, 0, 0)
        while target:
            entry = pivots.get(target.bit_length()-1)
            if entry is None:
                absent.append(j)
                break
            value, flow = entry
            target ^= value
            result = fs.flow_mul(result, flow)
        if target:
            continue
        assert result[:4] == (0, 0, x, z)
        assert fs.flow_holds(pre, result)
        assert not fs.flow_holds(pre, result[:5]+(result[5]^1,))
        rows.append({'window_row': j, 'pn_records': list(bits(result[4])), 'sign': result[5]})
    report = {'scope': 'actual P-N prefix signed stabilizers at strip-preparation boundary',
              'program_digest': program['program_digest'], 'layer': boundary,
              'prefix_sha256': hashlib.sha256(str(pre).encode()).hexdigest(),
              'n_prefix_records': pre.num_measurements, 'verified_rows': rows, 'absent': absent,
              'snapshot': {k: v for k, v in snapshot.items() if k not in ('flows', 'stim_flows')},
              'production_acceptance': False, 'full_input_output_frame_bridge_verified': False}
    folder = tmp_path
    (folder/'d4_actual_input_stabilizer_signs.json').write_text(json.dumps(report, indent=2)+'\n')
    assert not absent and len(rows) == 449, (absent, len(rows))
    return report, global_to_pn


def test_actual_merge_input_stabilizer_signs(tmp_path):
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    certify_input_stabilizer_signs(folder, origin=body.BODY_ORIGIN,
        program_name='d4_body_audited_program.json', window_origin=body.WINDOW_ORIGIN,
        side='W', snapshot_name='actual_snapshot_0.stim')
