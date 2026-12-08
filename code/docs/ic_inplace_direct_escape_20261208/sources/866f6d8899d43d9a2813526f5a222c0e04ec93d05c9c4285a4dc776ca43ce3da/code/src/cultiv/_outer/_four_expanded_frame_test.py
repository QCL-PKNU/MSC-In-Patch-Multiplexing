"""Authorized 51-body/3-output frame repair on the immutable actual circuit."""

import json
import os
from pathlib import Path

from cultiv._outer import REPO_ROOT, _metrics
from cultiv._outer import _four_boundary_frame_test as bf
from cultiv._outer import _four_boundary_frame_validation_test as audit
from cultiv._outer import _four_response_span_test as prior
from cultiv._outer import _four_seam as fs
from cultiv._outer import _four_seam_test as ref
from cultiv._outer._boundary_frame_algebra import bits, row_components
from cultiv._outer._boundary_frame_repair import response_basis, match_response, joint_rows, independent_rows


def _expanded_candidate(shared_input=False):
    rows, matrix, _, context, gate = bf._inputs()
    snap, window = audit._full_snapshot()
    assert rows['inputs'] == snap['inputs']
    meta = snap['recmeta']
    if isinstance(meta, list): meta = {str(j): v for j, v in enumerate(meta)}
    paulis = [meta[str(j)]['pauli'] for j in (340, 347, 355)]
    body = sorted(int(j) for j, v in meta.items() if v['phase'] == 'body' and v['pauli'] in paulis)
    output = [8455, 8462, 8470]
    assert len(body) == 51 and set(rows['zero_rows']).issubset(body)
    variable = body + output
    J = bf._mask(variable)
    relations = [(('D', i), int(m, 16)) for i, m in enumerate(snap['detectors'])]
    relations += [(('L', int(i)), int(m, 16)) for i, m in sorted(snap['observables'].items())]
    targets = [(k, m) for k, m in relations if m & J]
    assert len(targets) == 54
    original = {int(j): (bf._mask(rs), s) for j, (rs, s) in rows['rmap'].items()}
    g2sha = matrix['ledger_sha256']
    evidence = prior._read_bound(REPO_ROOT / 'code/.outer_locks/ccmp_f1/evidence/g2' / f'{g2sha}.json', g2sha)['out']
    expected = ref._f1_w_vectors({'ledger': evidence['ledger_w_full']}, matrix['keys'])
    engine = {'cols': [int(v, 16) for v in matrix['columns']]}
    parities = [(int(m, 16), s) for m, s in context['basis']]
    if shared_input:
        from cultiv._outer._expanded_frame_instrument_test import _shared_input_harness
        from cultiv._outer._four_response_constraints import parity_constraints, row_basis
        shared_gate, _ = _shared_input_harness(gate, window)
        constraints = row_basis(parity_constraints(shared_gate))
        masks = fs.ci.gf2_nullspace(constraints, shared_gate.num_measurements)
        signs = audit._signed_parities(shared_gate, masks)
        assert all(s is not None for s in signs)
        parities = list(zip(masks, signs))
        fs._progress('expanded_frame:shared_input_parities', dimension=len(parities))
    pivots, kernel = response_basis(parities, lambda m: ref._f1_rvec(engine, m))
    ws = audit._signed_parities(window, [m for _, m in targets])
    equations = []
    for (target, records), wsign in zip(targets, ws):
        assert wsign is not None
        selected = match_response(pivots, expected.get(target, 0))
        assert selected is not None, target
        m, s = selected
        assert fs._det_value(gate, list(bits(m))) == s
        assert ref._f1_rvec(engine, m) == expected.get(target, 0)
        equations.append((records, m, s ^ wsign))
    joint = joint_rows(variable, original, equations)
    assert joint['status'] == 'solved', joint
    retained = {j: next(bits(original[j][0])) for j in output}
    assert all(original[j][0].bit_count() == 1 for j in output)
    repaired = independent_rows(variable, joint['rows'], kernel, retained)
    artifact_dir = Path(os.environ['COLLAB_METRICS_FILE']).parent
    if repaired['status'] != 'solved':
        (artifact_dir / 'expanded_construction_failure.json').write_text(json.dumps(repaired, indent=2) + '\n')
    assert repaired['status'] == 'solved', repaired
    rm = repaired['rows']
    assert repaired['rank'] == rows['n_records']
    assert all(rm[j] == original[j] for j in original if j not in variable)
    assert all(rm[j][0] >> r & 1 for j, r in retained.items())
    return rows, matrix, gate, snap, window, rm, variable, output, relations, expected, engine, evidence, kernel


def _validate_expanded_candidate(shared_input=False):
    rows, matrix, gate, snap, window, rm, variable, output, relations, expected, engine, evidence, kernel = _expanded_candidate(shared_input)
    mapped, affine = [], []
    for _, records in relations:
        m = s = 0
        for j in bits(records):
            m ^= rm[j][0]
            s ^= rm[j][1]
        mapped.append(m)
        affine.append(s)
    ws = audit._signed_parities(window, [m for _, m in relations])
    gs = audit._signed_parities(gate, mapped)
    sign_bad = [list(t) for (t, _), w, g, s in zip(relations, ws, gs, affine)
                if w is None or g is None or w != (g ^ s)]
    data_bad = [list(t) for (t, _), m in zip(relations, mapped) if ref._f1_rvec(engine, m) != expected.get(t, 0)]
    assert not sign_bad and not data_bad, (sign_bad, data_bad)
    values = [rm[j][0] for j in range(rows['n_records'])]
    pivots, deps = bf._dependencies(enumerate(values))
    assert len(pivots) == rows['n_records'] and not deps
    fs._progress('expanded_frame:all_data_and_signs', relations=len(relations), rank=len(pivots))
    required = set(rows['required_js'])
    solutions, unresolved, components = {}, [], []
    for part in row_components(values):
        js, cols = part['rows'], part['columns']
        need = sorted(required.intersection(js))
        if not need: continue
        idx = {r: i for i, r in enumerate(cols)}
        compressed = [sum(1 << idx[r] for r in bits(values[j])) for j in js]
        solver = fs.FjSolverWalsh(compressed, len(cols))
        if len(js) > 1:
            components.append({'n_rows': len(js), 'n_columns': len(cols), 'kernel_dimension': len(solver.kernel)})
        local = {j: i for i, j in enumerate(js)}
        for j in need:
            sol = solver.solve(local[j])
            if sol['status'] != 'ok':
                unresolved.append({'row': j, 'result': sol})
                continue
            records = [cols[c] for c in sol['records']]
            mask = bf._mask(records)
            assert all(((m & mask).bit_count() & 1) == (i == j) for i, m in enumerate(values))
            solutions[j] = records
    gdets = [set(bits(m)) for m in mapped[:len(snap['detectors'])]]
    gobs = [(t[1], set(bits(m))) for (t, _), m in zip(relations, mapped) if t[0] == 'L']
    measurement_bad = []
    for e in evidence['ledger_w_full']:
        if e['id'][0] == 'data': continue
        j = e['id'][1]
        if j not in solutions: continue
        actual = fs._record_response(gdets, gobs, solutions[j])
        if tuple(map(tuple, actual)) != tuple(map(tuple, e['response'])):
            measurement_bad.append(j)
    assert not measurement_bad
    payload = {'inputs': rows['inputs'], 'variable_rows': variable, 'output_rows': output,
               'record_map': {str(j): [list(bits(m)), s] for j, (m, s) in rm.items()},
               'F_j': solutions, 'unresolved_Fj': unresolved}
    raw = (json.dumps(payload, sort_keys=True) + '\n').encode()
    artifact_dir = Path(os.environ['COLLAB_METRICS_FILE']).parent
    prefix = 'shared_input_' if shared_input else ''
    (artifact_dir / f'{prefix}expanded_boundary_candidate.json').write_bytes(raw)
    _metrics.record('boundary_frame_diagnostic_integrity_mismatch_count', f'{prefix}expanded_frame_candidate', [], {
        'status': 'candidate_only_not_adopted', 'full_goal_complete': False,
        'n_changed_rows': len(variable), 'n_relations': len(relations), 'n_data_mechanisms': len(matrix['keys']),
        'n_data_mismatches': len(data_bad), 'n_signed_relation_mismatches': len(sign_bad),
        'n_measurement_response_mismatches': len(measurement_bad),
        'n_required_Fj': len(required), 'n_verified_minimal_Fj': len(solutions), 'unresolved_Fj': unresolved,
        'components_nontrivial': components, 'rank': len(pivots),
        'candidate_sha256': prior._sha(raw), 'source_sha256': prior._sha(Path(__file__).read_bytes()),
        'limitations': 'Signed instrument, causal frame and production/packing acceptance remain required.'})


def test_expanded_frame_joint_candidate():
    _validate_expanded_candidate()


def test_shared_input_expanded_frame_joint_candidate():
    _validate_expanded_candidate(shared_input=True)
