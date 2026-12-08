"""D4-specific signed record-frame synthesis on immutable saved circuits.

This constructs a diagnostic candidate, not a production acceptance record.
"""

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import stim

from cultiv._outer import REPO_ROOT, _metrics
from cultiv._outer import _four_seam as fs
from cultiv._outer import _four_seam_test as ref
from cultiv._outer._four_boundary_frame_validation_test import _signed_parities
from cultiv._outer._expanded_frame_instrument_test import _shared_input_harness
from cultiv._outer._four_response_constraints import parity_constraints, row_basis
from cultiv._outer._boundary_frame_algebra import bits, row_components, solve
from cultiv._outer._boundary_frame_repair import response_basis, match_response, joint_rows, independent_rows


def _key(v):
    return tuple(_key(x) for x in v) if isinstance(v, list) else v


def synthesize_frame_candidate(origin, folder, *, round_digest):
    window = stim.Circuit((origin / 'd4_window_ideal.stim').read_text())
    gate = stim.Circuit((origin / 'd4_window_gate.stim').read_text())
    metadata = json.loads((origin / 'd4_window_metadata.json').read_text())
    gmap = json.loads((origin / 'd4_window_mapping.json').read_text())
    assert gmap['round_digest'] == round_digest
    prior = json.loads((origin / 'd4_window_signed_relations.json').read_text())
    keys = [_key(q) for q in gmap['keys']]
    meta = metadata['recmeta']
    original = {int(j): (sum(1 << r for r in rs), s) for j, (rs, s) in gmap['record_map'].items()}
    built = dict(metadata, circuit=window, space=SimpleNamespace(qubits=keys[:window.num_qubits]),
                 n_records=window.num_measurements,
                 observables={int(j): m for j, m in metadata['observables'].items()})
    # Find the Pauli families implicated by actual signed failures or an
    # empty body record. Do not transplant historical row numbers.
    suspect = {json.dumps(meta[j]['pauli']) for failure in prior['mismatches']
               for j in failure['window_records'] if meta[j]['phase'] == 'body'}
    suspect |= {json.dumps(meta[j]['pauli']) for j, (m, _) in original.items()
                if not m and meta[j]['phase'] == 'body'}
    variable = [j for j, v in enumerate(meta) if v['phase'] in ('body', 'end') and json.dumps(v['pauli']) in suspect]
    output = [j for j in variable if meta[j]['phase'] == 'end']
    assert variable and output
    J = sum(1 << j for j in variable)
    relations = [(('D', i), d['records']) for i, d in enumerate(built['detectors'])]
    relations += [(('L', i), m) for i, m in sorted(built['observables'].items())]
    targets = [(tag, m) for tag, m in relations if m & J]
    summary = {'scope': 'shared-code-input D4 frame diagnostic; physical circuits unchanged',
               'physical_acceptance': False, 'variable_rows': variable, 'output_rows': output,
               'inputs': {name: hashlib.sha256((origin / name).read_bytes()).hexdigest()
                          for name in ('d4_window_ideal.stim', 'd4_window_gate.stim', 'd4_window_mapping.json')}}
    def save():
        (folder / 'd4_frame_progress.json').write_text(json.dumps(summary, indent=2, default=str)+'\n')
    save()
    shared, removed = _shared_input_harness(gate, window.without_noise())
    lw = fs.window_mechanisms(built)
    data = [e for e in lw['ledger'] if e['id'][0] == 'data']
    locs = [(gmap['tick_of_slice'][e['id'][1]], keys.index(_key(e['id'][2])), e['id'][3]) for e in data]
    engine = ref._f1_flip_engine(fs.one_record_per_instruction(gate.without_noise()), locs)
    assert engine['ok'], engine
    expected = ref._f1_w_vectors(lw, [json.dumps(e['id']) for e in data])
    constraints = row_basis(parity_constraints(shared))
    masks = fs.ci.gf2_nullspace(constraints, shared.num_measurements)
    signs = _signed_parities(shared, masks)
    assert all(s is not None for s in signs)
    pivots, kernel = response_basis(zip(masks, signs), lambda m: ref._f1_rvec(engine, m))
    summary.update(n_data_mechanisms=len(data), n_deterministic_parities=len(masks),
                   n_response_kernel=len(kernel), auxiliary_prep_RX_removed=removed)
    save()
    equations = []
    ws = _signed_parities(window.without_noise(), [m for _, m in targets])
    for (tag, records), sign in zip(targets, ws):
        selected = match_response(pivots, expected.get(tag, 0))
        assert selected is not None, tag
        m, s = selected
        assert sign is not None and fs._det_value(shared, list(bits(m))) == s
        equations.append((records, m, s ^ sign))
    joint = joint_rows(variable, original, equations)
    summary['joint_status'] = joint['status']
    save()
    assert joint['status'] == 'solved', joint
    assert all(original[j][0].bit_count() == 1 for j in output)
    repaired = independent_rows(variable, joint['rows'], kernel, {j: next(bits(original[j][0])) for j in output})
    summary['independence_status'] = repaired['status']
    save()
    assert repaired['status'] == 'solved', repaired
    rm = repaired['rows']
    mapped, affine = [], []
    for _, records in relations:
        m = s = 0
        for j in bits(records):
            m ^= rm[j][0]
            s ^= rm[j][1]
        mapped.append(m)
        affine.append(s)
    ws = _signed_parities(window.without_noise(), [m for _, m in relations])
    gs = _signed_parities(shared, mapped)
    bad_sign = [tag for (tag, _), w, g, s in zip(relations, ws, gs, affine) if w is None or g is None or w != g ^ s]
    bad_data = [tag for (tag, _), m in zip(relations, mapped) if ref._f1_rvec(engine, m) != expected.get(tag, 0)]
    summary.update(signed_relation_mismatches=bad_sign, data_response_mismatches=bad_data,
                   n_relations=len(relations), record_rank=repaired['rank'])
    save()
    assert not bad_sign and not bad_data, (bad_sign, bad_data)
    values = [rm[j][0] for j in range(window.num_measurements)]
    required = {e['id'][1] for e in lw['ledger'] if e['id'][0] == 'meas'}
    solutions = {}
    for part in row_components(values):
        js, cols = part['rows'], part['columns']
        need = sorted(required.intersection(js))
        if not need:
            continue
        idx = {r: i for i, r in enumerate(cols)}
        compressed = [sum(1 << idx[r] for r in bits(values[j])) for j in js]
        solver = fs.FjSolverWalsh(compressed, len(cols))
        for j in need:
            sol = solver.solve(js.index(j))
            assert sol['status'] == 'ok', (j, sol)
            rs = [cols[i] for i in sol['records']]
            mask = sum(1 << r for r in rs)
            assert all(((m & mask).bit_count() & 1) == (i == j) for i, m in enumerate(values))
            solutions[j] = rs
    dets = [set(bits(m)) for m in mapped[:len(built['detectors'])]]
    obs = [(tag[1], set(bits(m))) for (tag, _), m in zip(relations, mapped) if tag[0] == 'L']
    bad_measurement = [e['id'][1] for e in lw['ledger'] if e['id'][0] == 'meas'
                       and fs._record_response(dets, obs, solutions[e['id'][1]]) != tuple(map(tuple, e['response']))]
    outside = [j for boundary, (lo, hi) in zip(built['boundaries'], gmap['segments'])
               for j in range(*boundary['records']) if any(not lo <= r < hi for r in bits(rm[j][0]))]
    summary.update(n_verified_Fj=len(solutions), measurement_response_mismatches=bad_measurement,
                   outside_segment_rows=outside, full_instrument_verified=False)
    save()
    candidate = dict(summary, record_map={str(j): [list(bits(m)), s] for j, (m, s) in rm.items()}, F_j=solutions)
    (folder / 'd4_frame_candidate.json').write_text(json.dumps(candidate, indent=2, default=str)+'\n')
    problems = ([f'{len(bad_measurement)} measurement responses differ'] if bad_measurement else [])
    problems += [f'{len(outside)} rows leave declared segment'] if outside else []
    _metrics.record('four_d4_window_mapping_mismatch_count', 'd4_frame_candidate', problems, summary)
    return candidate


def test_d4_shared_input_frame_candidate(tmp_path):
    origin = REPO_ROOT / '.collab/checks/20261118-105005-136691/pytest-outer-diagnostic'
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    synthesize_frame_candidate(origin, folder,
        round_digest='2b8f8ee107e3541bf1e1e7e5518607c5701613541957f1a0bdf3a283c341f24e')
