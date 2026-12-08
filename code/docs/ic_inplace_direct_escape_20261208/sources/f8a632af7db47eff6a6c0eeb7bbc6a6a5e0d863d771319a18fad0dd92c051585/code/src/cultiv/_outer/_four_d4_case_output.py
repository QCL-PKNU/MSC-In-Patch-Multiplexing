"""Bind a verified body frame to original physical output coordinates."""

import json

from cultiv._outer import _four_interface as fi, _four_seam as fs
from cultiv._outer import _four_d4_output_frame as frame


def verify_output_suffix(pn, *, split_end, qubit_map, h_qubits, output_support):
    layers = fs.layers(pn)
    # The P-N projection retains absolute layer positions. BA adds one H2
    # layer after split_end; without BA the final layer is still post EC.
    assert len(layers) == split_end + bool(h_qubits), 'unexpected output suffix length'
    inverse = {v: int(k) for k, v in qubit_map.items()}
    hs, reset = set(), set()
    for layer in layers[split_end:]:
        for inst in layer:
            if inst.name == 'H':
                hs.update(inverse[t.value] for t in inst.targets_copy())
            elif inst.name in ('R', 'RX'):
                reset.update(inverse[t.value] for t in inst.targets_copy())
            else:
                raise AssertionError(f'unexpected output suffix operation {inst.name}')
    assert hs == h_qubits, 'H2 support differs'
    assert not reset & output_support, 'output correction touches reset data'
    return {'suffix_layers': len(layers)-split_end, 'h2_qubits': len(hs), 'reset_qubits': len(reset)}


def certify_output_frame(folder, *, ctx, physical, program, mapping, pn, c, side):
    assert physical['program_sha256'] == program['program_digest'] == ctx['program_digest'] == mapping['program_digest']
    gm, candidate = ctx['gmap'], ctx['candidate']
    meta = ctx['window']['recmeta']
    q2i = {tuple(q): i for q, i in physical['q2i'] if isinstance(q, list)}
    w2g = {i: q2i[fi._map_q(tuple(q), fi._INV[side])] for i, q in enumerate(gm['keys'])
           if q[0] != 'R' and fi._map_q(tuple(q), fi._INV[side]) in q2i}
    p_data = {q2i[fs._k(q)] for q in fs._cached_patch(3, c)['code'].data}
    h_qubits = p_data if program['frame']['ba'] else set()
    local_to_global = {r: g for g, r in ctx['global_to_local'].items()}
    record_map = {old: local_to_global[new] for old, new in ctx['permutation'].items() if new in local_to_global}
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
                target = q2i[fi._map_q(tuple(q), fi._INV[side])]
                if bool(program['frame']['relabel']) != (target in h_qubits):
                    b = {'X': 'Z', 'Z': 'X', 'Y': 'Y'}[b]
                anti ^= target in support and support[target] != b
            assert anti == (j == correction['row'])
    suffix = verify_output_suffix(pn, split_end=program['marks']['B_split_end'],
        qubit_map=mapping['qubit_map'], h_qubits=h_qubits,
        output_support={q for f in converted for q, _ in f['pauli']})
    missing = dict(record_map)
    missing.pop(candidate['output_frame'][0]['records'][0])
    try:
        frame.translate_output_frame(candidate['output_frame'], keys=gm['keys'], window_to_global=w2g,
            record_map=missing, h_qubits=h_qubits, relabel=program['frame']['relabel'])
    except ValueError as ex:
        assert 'record has no physical map' in str(ex)
    else:
        raise AssertionError('missing physical frame record accepted')
    report = {'program_digest': program['program_digest'], 'output_frame': converted,
        'terminal_rows_checked_per_correction': sum(m['phase'] in ('end', 'final') for m in meta),
        'actual_h2_and_reset_support_checked': True, 'missing_record_rejected': True,
        'output_suffix': suffix,
        'production_acceptance': False,
        'scope': 'three corrections bound to captured global records and original physical output frame'}
    (folder/'d4_actual_physical_output_frame.json').write_text(json.dumps(report, indent=2)+'\n')
