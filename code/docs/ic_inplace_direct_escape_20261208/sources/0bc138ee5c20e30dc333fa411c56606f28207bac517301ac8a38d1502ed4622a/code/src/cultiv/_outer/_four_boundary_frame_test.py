"""Authorized boundary-frame investigation. Diagnostic passes are not acceptance.

The physical circuit and protected historical tests/evidence are read only.
All scalar parities are GF(2); affine signs are checked independently.
"""

import json
import os
from pathlib import Path

import stim

from cultiv._outer import REPO_ROOT, _metrics
from cultiv._outer import _four_seam as fs
from cultiv._outer import _four_seam_test as ref
from cultiv._outer import _four_response_span_test as prior
from cultiv._outer._four_response_constraints import parity_constraints, row_basis


def _mask(records):
    out = 0
    for r in records:
        out ^= 1 << r
    return out


def _reduce(v, pivots):
    for p in sorted(pivots, reverse=True):
        if v >> p & 1:
            v ^= pivots[p]
    return v


def _insert(v, pivots):
    v = _reduce(v, pivots)
    if v:
        pivots[v.bit_length() - 1] = v
    return v


def _dependencies(rows):
    pivots, dependencies = {}, []
    for j, v in rows:
        comb = 1 << j
        while v:
            p = v.bit_length() - 1
            if p not in pivots:
                pivots[p] = v, comb
                break
            pv, pc = pivots[p]
            v ^= pv
            comb ^= pc
        if not v:
            dependencies.append(comb)
    return pivots, dependencies


def _inputs():
    assert prior._sha(Path(ref.__file__).read_bytes()) == prior._TEST_SHA
    assert prior._sha(Path(fs.__file__).read_bytes()) == prior._PROD_SHA
    root = REPO_ROOT / '.collab/checks'
    state = prior._read_bound(REPO_ROOT / 'code/.outer_locks/ccmp_f1/cegar.json', prior._STATE_SHA)
    rows = prior._read_bound(root / '20261117-190845-703911/pytest-outer-diagnostic/rowmap_inputs.json',
                             'd5061604ad46f8c34c407b134713e045af83d7779c71e9991f2e4d37fc268079')
    matrix = prior._read_bound(root / '20261117-190406-197240/pytest-outer-diagnostic/record_span_full_matrix.json',
                               '6110cd7ac957790d86249b299724e2a815ae9a4444e3b83311ae9b90c0814f6d')
    report = prior._read_bound(root / '20261117-190111-021007/pytest-outer-diagnostic/outer_ccmp_record_response_span_report.json',
                               'a7d6e43197effa52eaf0bc45aeffa9079228286aedd96e08fb2d7dba1a4c9122')
    context = prior._read_bound(root / '20261117-190111-021007/pytest-outer-diagnostic/record_span_context.json', report['context_sha256'])
    raw = (root / '20261117-190111-021007/pytest-outer-diagnostic/record_span_gate.stim').read_bytes()
    assert prior._sha(raw) == context['gate_sha256'] == rows['inputs']['gate_digest']
    assert rows['inputs'] == state['binding']['derivation']['inputs']
    assert matrix['context_sha256'] == prior._CONTEXT_SHA
    gate = fs.one_record_per_instruction(stim.Circuit(raw.decode()))
    return rows, matrix, report, context, gate


def test_boundary_frame_linear_controls():
    p = {}
    assert _insert(3, p) and _insert(5, p)
    assert _reduce(6, p) == 0
    _, deps = _dependencies([(0, 3), (1, 5), (2, 6)])
    assert deps == [7]
    assert _mask([2, 2, 4]) == 16


def test_boundary_frame_context_snapshot():
    """Rebuild the actual context once; bind all boundaries and all equations."""
    rows, _, _, _, _ = _inputs()
    ctx = ref._f1_real_context()
    assert ref._f1_inputs(ctx) == rows['inputs']
    built, gm = ctx['built'], ctx['gm']
    J = _mask(rows['zero_rows'] + [8455])
    targets = ref._f1_target_D(built, J)
    artifact_dir = Path(os.environ['COLLAB_METRICS_FILE']).parent
    w_bytes = str(built['circuit'].without_noise()).encode()
    (artifact_dir / 'boundary_window.stim').write_bytes(w_bytes)
    snapshot = {
        'inputs': rows['inputs'], 'window_sha256': prior._sha(w_bytes),
        'targets': [[list(k), hex(v)] for k, v in targets],
        'detectors': [hex(d['records']) for d in built['detectors']],
        'observables': {str(k): hex(v) for k, v in built['observables'].items()},
        'boundaries': built['boundaries'], 'segments': gm['segments'],
        'recmeta': built['recmeta'], 'required_js': ctx['fsys']['js'],
    }
    raw = (json.dumps(snapshot, sort_keys=True, default=str) + '\n').encode()
    (artifact_dir / 'boundary_context.json').write_bytes(raw)
    _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'boundary_frame_context', [],
                    {'status': 'context_only', 'full_goal_complete': False,
                     'context_sha256': prior._sha(raw), 'n_targets': len(targets)})


def test_boundary_frame_joint_diagnostic():
    """Solve all 18 target equations, then audit all F_j and all null freedom.

The unrestricted deterministic zero-data-response space is allowed here,
even if noncausal or nonlocal. Failure in this superset cannot be cured by
an allowed classical linear frame. Success still needs instrument, locality,
minimal F_j and full acceptance checks.
"""
    rows, matrix, report, context, gate = _inputs()
    variable = rows['zero_rows'] + [8455]
    assert len(variable) == len(set(variable)) == 18 and 340 not in variable
    J = _mask(variable)
    rm = {int(j): (_mask(v[0]), v[1]) for j, v in rows['rmap'].items()}
    original = dict(rm)
    proposals = {tuple(r['target']): (int(r['deterministic_span']['parity'], 16), r['deterministic_span']['sign'])
                 for r in report['results']}
    pivots = {}
    for target, records_hex in rows['target_records']:
        records = int(records_hex, 16)
        lhs = sum(1 << i for i, j in enumerate(variable) if records >> j & 1)
        rhs, sign = proposals[tuple(target)]
        for j in ref._f1_iter_bits(records & ~J):
            rhs ^= rm[j][0]
            sign ^= rm[j][1]
        while lhs:
            p = lhs.bit_length() - 1
            if p not in pivots:
                pivots[p] = lhs, rhs, sign
                break
            m, v, s = pivots[p]
            lhs, rhs, sign = lhs ^ m, rhs ^ v, sign ^ s
        assert lhs or (rhs == 0 and sign == 0)
    assert len(pivots) == 18
    values = [(0, 0)] * 18
    for p, (lhs, rhs, sign) in sorted(pivots.items()):
        for i in ref._f1_iter_bits(lhs ^ (1 << p)):
            rhs ^= values[i][0]
            sign ^= values[i][1]
        values[p] = rhs, sign
    rm.update(zip(variable, values))
    assert rm[340] == original[340]
    engine = {'cols': [int(v, 16) for v in matrix['columns']]}
    g2sha = matrix['ledger_sha256']
    evidence = prior._read_bound(REPO_ROOT / 'code/.outer_locks/ccmp_f1/evidence/g2' / f'{g2sha}.json', g2sha)['out']
    expected = ref._f1_w_vectors({'ledger': evidence['ledger_w_full']}, matrix['keys'])
    checks = []
    for target, records_hex in rows['target_records']:
        mask = sign = 0
        for j in ref._f1_iter_bits(int(records_hex, 16)):
            mask ^= rm[j][0]
            sign ^= rm[j][1]
        mismatch = ref._f1_rvec(engine, mask) ^ expected.get(tuple(target), 0)
        assert mismatch == 0
        assert fs._det_value(gate, list(ref._f1_iter_bits(mask))) == sign
        checks.append({'target': target, 'records': list(ref._f1_iter_bits(mask)), 'sign': sign})
    fs._progress('boundary_frame:data_and_signed_detectors', targets=len(checks))
    fixed_piv, fixed_deps = _dependencies((j, v[0]) for j, v in sorted(rm.items()) if j not in variable)
    full_piv, full_deps = _dependencies((j, v[0]) for j, v in sorted(rm.items()))
    failed = sorted({j for d in full_deps for j in rows['required_js'] if d >> j & 1})
    # Compute the ENTIRE homogeneous freedom, not just variations of one
    # chosen detector basis. Cross-check completeness by backward constraints.
    basis = [(int(v, 16), s) for v, s in context['basis']]
    constraints = row_basis(parity_constraints(gate))
    assert len(basis) == gate.num_measurements - len(constraints)
    assert len(row_basis(m for m, _ in basis)) == len(basis)
    assert all(not any((m & c).bit_count() & 1 for c in constraints) for m, _ in basis)
    response_pivots, kernel = {}, []
    for m, sign in basis:
        response = ref._f1_rvec(engine, m)
        while response:
            p = response.bit_length() - 1
            if p not in response_pivots:
                response_pivots[p] = response, m, sign
                break
            r, v, s = response_pivots[p]
            response, m, sign = response ^ r, m ^ v, sign ^ s
        if not response:
            kernel.append((m, sign))
    assert len(kernel) + len(response_pivots) == len(basis)
    frozen_span = {p: v for p, (v, _) in fixed_piv.items()}
    free_quotient = {}
    for m, _ in kernel:
        _insert(_reduce(m, frozen_span), free_quotient)
    augmented = dict(frozen_span)
    for m, _ in kernel:
        _insert(m, augmented)
    for j in variable:
        _insert(rm[j][0], augmented)
    out = {
        'status': 'diagnostic_only_not_adopted', 'full_goal_complete': False,
        'inputs': rows['inputs'], 'source_sha256': prior._sha(Path(__file__).read_bytes()),
        'variable_rows': variable, 'n_targets': len(checks), 'n_data_mechanisms': len(matrix['keys']),
        'n_data_mismatches': 0, 'n_signed_detector_mismatches': 0,
        'candidate_rows': {str(j): {'records': list(ref._f1_iter_bits(rm[j][0])), 'sign': rm[j][1]} for j in variable},
        'output_frame_correction': {'records': list(ref._f1_iter_bits(rm[8455][0] ^ original[8455][0])), 'sign': rm[8455][1] ^ original[8455][1]},
        'output_raw_record_retained_in_candidate': bool(rm[8455][0] >> 8489 & 1),
        'fixed_row_rank': len(fixed_piv), 'fixed_dependencies': [hex(v) for v in fixed_deps],
        'candidate_rank': len(full_piv), 'candidate_dependencies': [hex(v) for v in full_deps],
        'required_Fj_without_solution': failed,
        'deterministic_basis_dimension': len(basis), 'zero_data_response_dimension': len(kernel),
        'zero_response_dimension_mod_fixed_rows': len(free_quotient),
        'max_available_row_span_rank': len(augmented), 'n_window_rows': rows['n_records'],
        'all_target_checks': checks,
        'limitations': 'Target equations only; production, logical/T, full measurement ledger and causal instrument acceptance not established.'
    }
    artifact_dir = Path(os.environ['COLLAB_METRICS_FILE']).parent
    (artifact_dir / 'boundary_frame_kernel.json').write_text(json.dumps({'basis': [[hex(m), s] for m, s in kernel]}, sort_keys=True) + '\n')
    assert prior._sha((REPO_ROOT / 'code/.outer_locks/ccmp_f1/cegar.json').read_bytes()) == prior._STATE_SHA
    _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'boundary_frame_joint_diagnostic', [], out)
