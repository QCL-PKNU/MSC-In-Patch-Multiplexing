"""Read-only response-space diagnostic after MAIN69; never an acceptance certificate.

Every deterministic record parity is a subset of the *unrestricted* raw-record
space tested here. Individual raw-record flips are frame coordinates, not
physical detector observables. Only an inconsistent linear system can exclude
all deterministic parities; a solution is merely a necessary condition and is
not a circuit, a repair, or a proof of determinism. No locality, shared-row,
affine-family, signed-flow, or attribution restriction is imposed here.
"""

import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import time
import stim

from cultiv._outer import REPO_ROOT, _metrics
from cultiv._outer import _four_seam as fs
from cultiv._outer import _four_seam_test as ref
from cultiv._outer._four_response_constraints import parity_constraints, row_basis, flow_generator_circuit


_STATE_SHA = '389d1dfbaae5c1149058801b17b236616c48227f175891e781bb08a7169fba4f'
_TEST_SHA = '4dbe52a73b6a0252187001c13c5f722a049481d09994c7a6c23a29ae5a8a6c7c'
_PROD_SHA = '1d620a6248780a731221483ecdbb078867914767c70d8b4ac7c525fb90809be2'
_REPORT_SHA = '5f125995404cec22e06628b0afe9ab643e2a6f33a77d91348460a4441b15f4d8'
_VERIFIED_SHA = '020a9ced723c8dc62f7d6b885be150f7b1ece704dfe2076729d7ae76cf23a472'
_CHECK = '20261117-165339-883055'
_CONTEXT_CHECK = '20261117-185546-178305'
_CONTEXT_SHA = '323c2c6ac9fed72f0ddc4eac4aa0f423839859c7a3bc0199bb7f841f86f05d35'


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _read_bound(path, digest):
    raw = path.read_bytes()
    if _sha(raw) != digest:
        raise ValueError(f'stale or modified input: {path}')
    return json.loads(raw)


def _solve(equations):
    """GF(2) elimination with a checked dual certificate, without a nullspace.

An infeasibility certificate is an XOR of original equations whose entire left
side vanishes and whose right side is 1. Variable indices need not be dense.
"""
    pivots = {}
    for i, (mask, rhs) in enumerate(equations):
        assert mask >= 0 and rhs in (0, 1)
        combination = 1 << i
        while mask:
            p = mask.bit_length() - 1
            if p not in pivots:
                pivots[p] = mask, rhs, combination
                break
            m, r, c = pivots[p]
            mask, rhs, combination = mask ^ m, rhs ^ r, combination ^ c
        if not mask and rhs:
            assert _certificate_ok(equations, combination)
            return {'status': 'infeasible', 'combination': combination}
    solution = 0
    for p, (m, r, _) in sorted(pivots.items()):
        if ((m & solution).bit_count() & 1) != r:
            solution ^= 1 << p
    assert all(((m & solution).bit_count() & 1) == r for m, r in equations)
    return {'status': 'feasible_relaxation', 'solution': solution}


def _certificate_ok(equations, combination):
    if combination <= 0 or combination >> len(equations):
        return False
    mask = rhs = 0
    for i in ref._f1_iter_bits(combination):
        m, r = equations[i]
        mask ^= m
        rhs ^= r
    return mask == 0 and rhs == 1


def _record_kernel(flows, n):
    """Eliminate ALL endpoint columns; keep combinations, not only zero rows.

This is an exploration basis from Stim, not the independently certified
two-path flow_space. Constructed candidate parities still require exact_flow.
"""
    pivots = {}
    records = []
    for source in flows:
        f = source
        v = f[0] | f[1] << n | f[2] << (2 * n) | f[3] << (3 * n)
        while v:
            p = v.bit_length() - 1
            if p not in pivots:
                pivots[p] = v, f
                break
            pv, pf = pivots[p]
            v ^= pv
            f = fs.flow_mul(f, pf)
        if not v:
            assert not any(f[:4])
            records.append((f[4], f[5]))
    problems = []
    basis = ref._record_basis(records, problems)
    assert not problems, problems
    return basis


def test_response_span_solver_controls():
    rng = random.Random(0)
    for n in range(6):
        for _ in range(40):
            equations = [(rng.randrange(1 << n), rng.randrange(2)) for _ in range(8)]
            solutions = [c for c in range(1 << n)
                         if all(((m & c).bit_count() & 1) == r for m, r in equations)]
            out = _solve(equations)
            assert (out['status'] == 'feasible_relaxation') == bool(solutions)
            if solutions:
                assert out['solution'] in solutions
            else:
                assert _certificate_ok(equations, out['combination'])
    # Identical record responses cannot produce different detector responses.
    equations = [(0b101, 0), (0b101, 1)]
    assert _solve(equations)['combination'] == 3
    assert not _certificate_ok([(0b101, 0), (0b100, 1)], 3)
    assert not _certificate_ok([(0b101, 0), (0b101, 0)], 3)
    assert not _certificate_ok(equations, 0)
    # Relaxing shared coefficients can introduce solutions: never call these
    # valid repairs. Arbitrary supports/cycles require no chain-graph premise.
    assert _solve([(1, 0), (1, 1)])['status'] == 'infeasible'
    assert _solve([(1, 0), (2, 1)])['status'] == 'feasible_relaxation'
    assert _solve([(3, 0), (6, 0), (5, 1)])['status'] == 'infeasible'
    # The affine hull contains mixed choices AND nonzero internal directions.
    families = [(0b001, [0b110]), (0b010, [0b100])]
    base = families[0][0]
    generators = [b ^ base for b, _ in families] + [d for _, ds in families for d in ds]
    hull = {base}
    for g in generators:
        hull |= {v ^ g for v in tuple(hull)}
    for b, ds in families:
        for choices in itertools.product((0, 1), repeat=len(ds)):
            v = b
            for choose, d in zip(choices, ds):
                if choose:
                    v ^= d
            assert v in hull
    # A record-only relation can be the PRODUCT of nonzero-endpoint flows.
    kernel = _record_kernel([(1, 0, 0, 0, 1, 0), (1, 0, 0, 0, 2, 1)], 1)
    assert kernel == [(3, 1)]


def test_ccmp_record_response_span_real(tmp_path):
    """All raw records, all 72 historical witness mechanisms, each target D.

Historical inputs are byte-bound before rebuilding the actual context. The
current frame engine is independently checked against all 320 *deterministic*
historical m0 parities and their exact detecting-region responses. This does
not treat individual nondeterministic raw records as physical observables.
"""
    test_response_span_solver_controls()
    started = time.monotonic()
    assert _sha(Path(ref.__file__).read_bytes()) == _TEST_SHA
    assert _sha(Path(fs.__file__).read_bytes()) == _PROD_SHA
    state_path = REPO_ROOT / 'code/.outer_locks/ccmp_f1/cegar.json'
    state = _read_bound(state_path, _STATE_SHA)
    origin_dir = REPO_ROOT / '.collab/checks' / _CHECK / 'pytest'
    report = _read_bound(origin_dir / 'outer_ccmp_f1_witness_real_report.json', _REPORT_SHA)
    verified = _read_bound(origin_dir / 'ccmp_f1_witness/verified' / f'{_VERIFIED_SHA}.json', _VERIFIED_SHA)
    assert verified['status'] == report['status'] == 'verified'
    assert verified['problems'] == report['problems'] == []
    assert report['stored']['sha'] == _VERIFIED_SHA and report['witness_complete']
    evidence_dir = REPO_ROOT / 'code/.outer_locks/ccmp_f1/evidence'
    witnesses = []
    for path in sorted((evidence_dir / 'gcw').glob('*.json')):
        witness = _read_bound(path, path.stem)
        if witness.get('binding') != report['binding']:
            continue
        assert witness['status'] == 'verified' and not witness['reasons']
        assert witness['evidence']['injection_equals_ledger']
        witnesses.append(witness)
    assert len(witnesses) == report['n_verified'] == 320
    refs = [q['evidence']['ref'] for cs in state['combos'].values() for q in cs.get('points', [])
            if q.get('evidence', {}).get('kind') == 'g2_failed_verified']
    assert refs
    saved = _read_bound(evidence_dir / refs[0]['path'], refs[0]['sha'])
    ledger = saved['out']['ledger_w_full']
    assert ref._f1_jdig([[e['id'], e['p'], e['response']] for e in ledger]) == report['binding']['w_ledger_digest']
    by_id = {json.dumps(e['id']): e for e in ledger}
    selected_ids = sorted({json.dumps(w['e']) for w in witnesses})
    selected = {'ledger': [by_id[k] for k in selected_ids]}
    fs._progress('record_span:context', witnesses=len(witnesses), mechanisms=len(selected_ids))
    context_dir = REPO_ROOT / '.collab/checks' / _CONTEXT_CHECK / 'pytest-outer-diagnostic'
    snapshot_origin = _read_bound(context_dir / 'record_span_context.json', _CONTEXT_SHA)
    inputs = snapshot_origin['inputs']
    assert inputs == state['binding']['derivation']['inputs']
    assert snapshot_origin['test_sha256'] == _TEST_SHA and snapshot_origin['production_sha256'] == _PROD_SHA
    gate_bytes = (context_dir / 'record_span_gate.stim').read_bytes()
    assert _sha(gate_bytes) == snapshot_origin['gate_sha256'] == inputs['gate_digest']
    ctx = {'gate': stim.Circuit(gate_bytes.decode())}
    keys = [json.dumps(e['id']) for e in snapshot_origin['mechanisms']]
    locs = snapshot_origin['locs']
    assert keys == selected_ids and snapshot_origin['mechanisms'] == selected['ledger']
    gclean = fs.one_record_per_instruction(ctx['gate'].without_noise())
    engine = ref._f1_flip_engine(gclean, locs)
    assert engine['ok'] and engine['n_e'] == len(keys)
    assert engine['cols'] == [int(v, 16) for v in snapshot_origin['frame_columns']]
    # Preserve expensive, fully bound reconstruction before exploratory checks.
    artifact_dir = Path(os.environ['COLLAB_METRICS_FILE']).parent
    gate_bytes = str(ctx['gate'].without_noise()).encode()
    assert _sha(gate_bytes) == inputs['gate_digest']
    (artifact_dir / 'record_span_gate.stim').write_bytes(gate_bytes)
    snapshot = {'gate_sha256': _sha(gate_bytes), 'inputs': inputs,
                'test_sha256': _TEST_SHA, 'production_sha256': _PROD_SHA,
                'mechanisms': [by_id[k] for k in keys], 'locs': locs,
                'frame_columns': [hex(v) for v in engine['cols']]}
    (artifact_dir / 'record_span_context.json').write_text(json.dumps(snapshot, sort_keys=True) + '\n')
    index = {k: i for i, k in enumerate(keys)}
    for w in witnesses:
        ei = index[json.dumps(w['e'])]
        assert (ref._f1_rvec(engine, int(w['m0'], 16)) >> ei) & 1 == w['r0']
        dets, obs = by_id[keys[ei]]['response']
        assert int(w['D'][1] in (dets if w['D'][0] == 'D' else obs)) == w['w']
    # Transpose the frame response: one equation per mechanism, variable r is
    # inclusion of raw record r in this detector's completely arbitrary parity.
    rows = [0] * len(keys)
    for r, col in enumerate(engine['cols']):
        for ei in ref._f1_iter_bits(col):
            rows[ei] |= 1 << r
    fs._progress('record_span:raw', records=len(engine['cols']))
    paths = fs.flows_stim(flow_generator_circuit(gclean))
    assert paths['available'], paths.get('reason')
    basis = _record_kernel(paths['flows'], gclean.num_qubits)
    constraints = row_basis(parity_constraints(gclean))
    basis_bad = [i for i, (m, _) in enumerate(basis)
                 if any((c & m).bit_count() & 1 for c in constraints)]
    comparison = {'stim_dimension': len(basis), 'backward_dimension': gclean.num_measurements - len(constraints),
                  'bad_basis_indices': basis_bad}
    (artifact_dir / 'record_span_basis_comparison.json').write_text(json.dumps(comparison, indent=2) + '\n')
    if basis_bad:
        m, s = basis[basis_bad[0]]
        comparison['first_bad'] = {'records': list(ref._f1_iter_bits(m)), 'sign': s,
                                   'exact_value': fs._det_value(gclean, list(ref._f1_iter_bits(m)))}
        (artifact_dir / 'record_span_basis_comparison.json').write_text(json.dumps(comparison, indent=2) + '\n')
    assert not basis_bad and len(basis) == gclean.num_measurements - len(constraints), comparison
    basis_rows = [0] * len(keys)
    for b, (m, _) in enumerate(basis):
        for ei in ref._f1_iter_bits(ref._f1_rvec(engine, m)):
            basis_rows[ei] |= 1 << b
    fs._progress('record_span:deterministic', basis=len(basis))
    results = []
    for kind, det in sorted({tuple(w['D']) for w in witnesses}):
        expected = [int(det in by_id[k]['response'][0 if kind == 'D' else 1]) for k in keys]
        equations = list(zip(rows, expected))
        solved = _solve(equations)
        entry = {'target': [kind, det], 'status': solved['status']}
        if solved['status'] == 'infeasible':
            chosen = list(ref._f1_iter_bits(solved['combination']))
            entry.update(certificate_mechanisms=[json.loads(keys[i]) for i in chosen],
                         certificate_equations=chosen, raw_record_xor='0', expected_xor=1)
        else:
            entry['diagnostic_parity'] = hex(solved['solution'])
            entry['note'] = 'Unrestricted necessary condition only; determinism, signs, locality and shared rows NOT checked.'
        constrained = _solve(list(zip(basis_rows, expected)))
        det = {'status': constrained['status'], 'basis_scope': 'Stim generator endpoint kernel; independent completeness not asserted.'}
        if constrained['status'] == 'infeasible':
            chosen = list(ref._f1_iter_bits(constrained['combination']))
            det.update(certificate_mechanisms=[json.loads(keys[i]) for i in chosen],
                       certificate_equations=chosen, basis_response_xor='0', expected_xor=1)
        else:
            parity = sign = 0
            for b in ref._f1_iter_bits(constrained['solution']):
                m, s = basis[b]
                parity ^= m
                sign ^= s
            # Independent exact backward verification of each constructed parity.
            value = fs._det_value(gclean, list(ref._f1_iter_bits(parity)))
            if value != sign:
                failure = {'D': [kind, det], 'parity': hex(parity), 'sign': sign, 'exact_value': value,
                           'constraint_violations': [hex(c) for c in constraints if (c & parity).bit_count() & 1]}
                (artifact_dir / 'record_span_candidate_failure.json').write_text(json.dumps(failure, indent=2) + '\n')
            assert value == sign
            assert ref._f1_rvec(engine, parity) == sum(v << i for i, v in enumerate(expected))
            det.update(parity=hex(parity), sign=sign, exact_backward_verified=True,
                       note='Matches only the selected mechanisms; not a complete valid record map or repair.')
        entry['deterministic_span'] = det
        results.append(entry)
    output = {
        'status': 'diagnostic_only', 'full_goal_complete': False,
        'scope': 'All raw-record parities of the unchanged gate; selected historical mechanisms only.',
        'source_sha256': _sha(Path(__file__).read_bytes()),
        'binding': {'state': _STATE_SHA, 'report': _REPORT_SHA, 'verified': _VERIFIED_SHA,
                    'test': _TEST_SHA, 'production': _PROD_SHA, 'inputs': inputs,
                    'context_check': _CONTEXT_CHECK, 'context_sha256': _CONTEXT_SHA},
        'n_records': len(engine['cols']), 'n_mechanisms': len(keys), 'n_witness_crosschecks': len(witnesses),
        'n_infeasible': sum(r['status'] == 'infeasible' for r in results), 'results': results,
        'n_deterministic_basis': len(basis),
        'independent_basis_comparison': comparison,
        'n_deterministic_infeasible': sum(r['deterministic_span']['status'] == 'infeasible' for r in results),
        'seconds': time.monotonic() - started,
    }
    # Save the exact rebuilt circuit and small response context for follow-up
    # diagnostics. It is content-bound to the existing actual gate input digest.
    gate_bytes = str(ctx['gate'].without_noise()).encode()
    assert _sha(gate_bytes) == output['binding']['inputs']['gate_digest']
    (artifact_dir / 'record_span_gate.stim').write_bytes(gate_bytes)
    snapshot = {'gate_sha256': _sha(gate_bytes), 'binding': output['binding'],
                'mechanisms': [by_id[k] for k in keys], 'locs': locs,
                'basis': [[hex(m), s] for m, s in basis],
                'frame_columns': [hex(v) for v in engine['cols']]}
    snapshot_bytes = (json.dumps(snapshot, sort_keys=True) + '\n').encode()
    (artifact_dir / 'record_span_context.json').write_bytes(snapshot_bytes)
    output['context_sha256'] = _sha(snapshot_bytes)
    assert _sha(state_path.read_bytes()) == _STATE_SHA
    (tmp_path / 'record_response_span.json').write_text(json.dumps(output, indent=2) + '\n')
    _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'ccmp_record_response_span', [], output)


def test_ccmp_response_candidates_all_data():
    """Test the new necessary-condition candidates on EVERY stored data error.

This uses the original fixed circuit/slices and frozen W ledger. It neither
adopts these parities nor changes the row family or production record map.
"""
    test_response_span_solver_controls()
    assert _sha(Path(ref.__file__).read_bytes()) == _TEST_SHA
    assert _sha(Path(fs.__file__).read_bytes()) == _PROD_SHA
    state = _read_bound(REPO_ROOT / 'code/.outer_locks/ccmp_f1/cegar.json', _STATE_SHA)
    base = REPO_ROOT / '.collab/checks/20261117-190111-021007/pytest-outer-diagnostic'
    prior = _read_bound(base / 'outer_ccmp_record_response_span_report.json',
                        'a7d6e43197effa52eaf0bc45aeffa9079228286aedd96e08fb2d7dba1a4c9122')
    origin = REPO_ROOT / '.collab/checks' / _CONTEXT_CHECK / 'pytest-outer-diagnostic'
    context = _read_bound(origin / 'record_span_context.json', _CONTEXT_SHA)
    assert context['inputs'] == state['binding']['derivation']['inputs']
    raw = (origin / 'record_span_gate.stim').read_bytes()
    assert _sha(raw) == context['gate_sha256']
    gate = fs.one_record_per_instruction(stim.Circuit(raw.decode()))
    g2sha = '24b0b32d6e852f80f471f7745149834b0908c545d4761b499dffaba6133c923e'
    evidence = _read_bound(REPO_ROOT / 'code/.outer_locks/ccmp_f1/evidence/g2' / f'{g2sha}.json', g2sha)['out']
    # build_ccmp starts with the W qubit list and only appends ancillas; every
    # W data-error qubit is in this prefix. Reconfirm the saved 72 mappings.
    gm = {'keys': [tuple(q) if isinstance(q, list) else q for q in evidence['w_keys']],
          'tick_of_slice': evidence['tick_of_slice']}
    check_keys, check_locs, missing = ref._f1_engine_locs({'ledger': context['mechanisms']}, gm)
    assert not missing and check_keys == [json.dumps(e['id']) for e in context['mechanisms']]
    assert [list(v) for v in check_locs] == context['locs']
    keys, locs, missing = ref._f1_engine_locs({'ledger': evidence['ledger_w_full']}, gm)
    assert not missing and len(keys) == len(set(keys)) == 17166
    fs._progress('record_span:all_data', mechanisms=len(keys))
    engine = ref._f1_flip_engine(gate, locs)
    assert engine['ok']
    lookup = {json.dumps(e['id']): e for e in evidence['ledger_w_full']}
    results = []
    for r in prior['results']:
        kind, det = r['target']
        candidate = r['deterministic_span']
        assert candidate['exact_backward_verified']
        mask = int(candidate['parity'], 16)
        assert fs._det_value(gate, list(ref._f1_iter_bits(mask))) == candidate['sign']
        want = sum(int(det in lookup[k]['response'][0 if kind == 'D' else 1]) << i for i, k in enumerate(keys))
        got = ref._f1_rvec(engine, mask)
        wrong = list(ref._f1_iter_bits(want ^ got))
        results.append({'target': r['target'], 'n_data_mismatches': len(wrong),
                        'first_mismatches': [json.loads(keys[i]) for i in wrong[:8]],
                        'records': list(ref._f1_iter_bits(mask)), 'sign': candidate['sign']})
    artifact_dir = Path(os.environ['COLLAB_METRICS_FILE']).parent
    # Preserve the full response matrix for subsequent exact solving without
    # rebuilding the gate or resampling. Never a successful repair by itself.
    matrix = {'context_sha256': _CONTEXT_SHA, 'ledger_sha256': g2sha,
              'keys': keys, 'columns': [hex(v) for v in engine['cols']]}
    matrix_bytes = (json.dumps(matrix, sort_keys=True) + '\n').encode()
    (artifact_dir / 'record_span_full_matrix.json').write_bytes(matrix_bytes)
    out = {'status': 'diagnostic_only', 'full_goal_complete': False, 'n_data_mechanisms': len(keys),
           'n_candidates': len(results), 'n_matching_all_data': sum(r['n_data_mismatches'] == 0 for r in results),
           'results': results, 'matrix_sha256': _sha(matrix_bytes), 'source_sha256': _sha(Path(__file__).read_bytes())}
    _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'ccmp_record_candidates_all_data', [], out)


def test_ccmp_response_rowmap_proposal():
    """Construct a time-spanning *proposal*, never adopt a new repair family.

Use independent target detector equations to construct the 17 missing row
maps, then verify ALL affected detectors, including dependent equations, and
all data mechanisms. No equation is waived when checking the proposal.
"""
    assert _sha(Path(ref.__file__).read_bytes()) == _TEST_SHA
    assert _sha(Path(fs.__file__).read_bytes()) == _PROD_SHA
    state = _read_bound(REPO_ROOT / 'code/.outer_locks/ccmp_f1/cegar.json', _STATE_SHA)
    base = REPO_ROOT / '.collab/checks/20261117-190406-197240/pytest-outer-diagnostic'
    prior = _read_bound(base / 'outer_ccmp_record_candidates_all_data_report.json',
                        '3faa84c289a265ef6a74bc561a102863eb5b2c7529ecf261f6a62a6de05af06f')
    matrix = _read_bound(base / 'record_span_full_matrix.json', prior['matrix_sha256'])
    assert prior['n_matching_all_data'] == 18
    artifact_dir = Path(os.environ['COLLAB_METRICS_FILE']).parent
    fs._progress('rowmap_proposal:context')
    ctx = ref._f1_real_context()
    assert ref._f1_inputs(ctx) == state['binding']['derivation']['inputs']
    built, gm, gate = ctx['built'], ctx['gm'], ctx['gate']
    zero = sorted(j for j in ctx['fsys']['js'] if not ctx['fsys']['rows'][j])
    assert len(zero) == 17
    J = sum(1 << j for j in zero)
    targets = ref._f1_target_D(built, J)
    proposed = {tuple(r['target']): sum(1 << q for q in r['records']) for r in prior['results']}
    assert set(proposed) == {tuple(k) for k, _ in targets}
    snapshot = {'inputs': ref._f1_inputs(ctx), 'zero_rows': zero, 'n_records': built['n_records'],
                'rmap': {str(j): [list(rs), s] for j, (rs, s) in gm['record_map'].items()},
                'target_records': [[list(k), hex(records)] for k, records in targets],
                'required_js': ctx['fsys']['js'],
                'zero_labels': {str(j): built['recmeta'][j]['label'] for j in zero}}
    (artifact_dir / 'rowmap_inputs.json').write_text(json.dumps(snapshot, sort_keys=True) + '\n')
    # Elimination with raw-record masks as vector-valued right hand sides.
    pivots, dependent = {}, []
    for Did, records in targets:
        mask = sum(1 << i for i, j in enumerate(zero) if records >> j & 1)
        fixed = sum(1 << r for r in fs._mapped(records & ~J, gm['record_map']))
        rhs = fixed ^ proposed[tuple(Did)]
        while mask:
            p = mask.bit_length() - 1
            if p not in pivots:
                pivots[p] = (mask, rhs)
                break
            m, v = pivots[p]
            mask, rhs = mask ^ m, rhs ^ v
        if not mask:
            dependent.append({'target': list(Did), 'residual': hex(rhs)})
    values = [0] * len(zero)
    for p, (mask, rhs) in sorted(pivots.items()):
        for i in ref._f1_iter_bits(mask ^ (1 << p)):
            rhs ^= values[i]
        values[p] = rhs
    rm = dict(gm['record_map'])
    replacements = {j: {'records': list(ref._f1_iter_bits(values[i])), 'sign': 0} for i, j in enumerate(zero)}
    for j, r in replacements.items():
        rm[j] = (r['records'], r['sign'])
    # No detector omitted: a dependent equation is verified as the actually
    # induced parity, not assumed equal to the arbitrary first-stage candidate.
    g2sha = '24b0b32d6e852f80f471f7745149834b0908c545d4761b499dffaba6133c923e'
    saved = _read_bound(REPO_ROOT / 'code/.outer_locks/ccmp_f1/evidence/g2' / f'{g2sha}.json', g2sha)['out']
    lookup = {json.dumps(e['id']): e for e in saved['ledger_w_full']}
    engine = {'cols': [int(v, 16) for v in matrix['columns']]}
    keys = matrix['keys']
    gclean = fs.one_record_per_instruction(gate.without_noise())
    wclean = fs.one_record_per_instruction(built['circuit'].without_noise())
    detectors = []
    for Did, records in targets:
        mask = sum(1 << r for r in fs._mapped(records, rm))
        sign = fs._det_value(gclean, list(ref._f1_iter_bits(mask)))
        expected_sign = fs._det_value(wclean, list(ref._f1_iter_bits(records)))
        expected = sum(int(Did[1] in lookup[k]['response'][0 if Did[0] == 'D' else 1]) << i for i, k in enumerate(keys))
        mismatch = ref._f1_rvec(engine, mask) ^ expected
        detectors.append({'target': list(Did), 'records': list(ref._f1_iter_bits(mask)), 'sign': sign,
                          'expected_sign': expected_sign, 'n_data_mismatches': mismatch.bit_count()})
    # Exact left-kernel audit for existence of every required F_j. Elimination
    # over all W rows produces a complete dependency basis (one per free row).
    row_pivots, dependencies = {}, []
    for j in range(built['n_records']):
        m = 0
        for r in rm[j][0]: m ^= 1 << r
        combination = 1 << j
        while m:
            p = m.bit_length() - 1
            if p not in row_pivots:
                row_pivots[p] = m, combination
                break
            v, c = row_pivots[p]
            m, combination = m ^ v, combination ^ c
        if not m:
            dependencies.append(combination)
    inconsistent = sorted({j for dep in dependencies for j in ctx['fsys']['js'] if dep >> j & 1})
    assert len(dependencies) + len(row_pivots) == built['n_records']
    output = {'status': 'proposal_only_not_adopted', 'full_goal_complete': False,
              'family_change': 'Time-spanning row parities; outside the existing per-fragment F1 family.',
              'physical_circuit_changed': False, 'n_zero_rows': len(zero), 'construction_rank': len(pivots),
              'dependent_equations': dependent, 'replacements': replacements,
              'detectors': detectors, 'n_data_mismatches': sum(x['n_data_mismatches'] for x in detectors),
              'n_determinism_or_sign_mismatches': sum(x['sign'] is None or x['sign'] != x['expected_sign'] for x in detectors),
              'record_map_rank': len(row_pivots), 'left_kernel_dimension': len(dependencies),
              'required_Fj_without_solution': inconsistent, 'n_required_Fj': len(ctx['fsys']['js']),
              'binding': snapshot['inputs'], 'source_sha256': _sha(Path(__file__).read_bytes())}
    (artifact_dir / 'rowmap_proposal.json').write_text(json.dumps(output, sort_keys=True) + '\n')
    assert _sha((REPO_ROOT / 'code/.outer_locks/ccmp_f1/cegar.json').read_bytes()) == _STATE_SHA
    _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'ccmp_response_rowmap_proposal', [], output)


def test_ccmp_fixed_boundary_obstruction():
    """Exact telescoping obstruction to ANY replacement of only the 17 rows.

XORing the 18 detector equations eliminates each replaceable row twice.
The remaining fixed endpoint parity cannot be changed by any row choice,
even nonlocal choices outside the old family. This is NOT an impossibility
of outer padding/packing, or of repairs that change the boundary frame.
"""
    assert _sha(Path(ref.__file__).read_bytes()) == _TEST_SHA
    assert _sha(Path(fs.__file__).read_bytes()) == _PROD_SHA
    state = _read_bound(REPO_ROOT / 'code/.outer_locks/ccmp_f1/cegar.json', _STATE_SHA)
    root = REPO_ROOT / '.collab/checks'
    rows = _read_bound(root / '20261117-190845-703911/pytest-outer-diagnostic/rowmap_inputs.json',
                       'd5061604ad46f8c34c407b134713e045af83d7779c71e9991f2e4d37fc268079')
    matrix = _read_bound(root / '20261117-190406-197240/pytest-outer-diagnostic/record_span_full_matrix.json',
                         '6110cd7ac957790d86249b299724e2a815ae9a4444e3b83311ae9b90c0814f6d')
    context_dir = root / _CONTEXT_CHECK / 'pytest-outer-diagnostic'
    context = _read_bound(context_dir / 'record_span_context.json', _CONTEXT_SHA)
    assert rows['inputs'] == context['inputs'] == state['binding']['derivation']['inputs']
    gate_bytes = (context_dir / 'record_span_gate.stim').read_bytes()
    assert _sha(gate_bytes) == context['gate_sha256']
    gate = fs.one_record_per_instruction(stim.Circuit(gate_bytes.decode()))
    J = sum(1 << j for j in rows['zero_rows'])
    total = 0
    target_ids = set()
    for target, mask in rows['target_records']:
        total ^= int(mask, 16)
        target_ids.add(tuple(target))
    assert len(target_ids) == 18
    assert total & J == 0, 'The claimed identity does not eliminate every replaceable row.'
    endpoints = list(ref._f1_iter_bits(total))
    assert endpoints == [340, 8455]
    rm = {int(j): (r[0], r[1]) for j, r in rows['rmap'].items()}
    raw_mask = sum(1 << r for r in fs._mapped(total, rm))
    assert list(ref._f1_iter_bits(raw_mask)) == [340, 8489]
    # Algebraic control: arbitrary substitutions leave this sum unchanged;
    # dropping an equation breaks cancellation and is explicitly rejected.
    rng = random.Random(0)
    for _ in range(4):
        trial = dict(rm)
        for j in rows['zero_rows']:
            trial[j] = ([rng.randrange(gate.num_measurements) for _ in range(3)], rng.randrange(2))
        combined = 0
        for _, mask in rows['target_records']:
            for r in fs._mapped(int(mask, 16), trial):
                combined ^= 1 << r
        assert combined == raw_mask
    assert (total ^ int(rows['target_records'][0][1], 16)) & J
    sign = fs._det_value(gate, list(ref._f1_iter_bits(raw_mask)))
    assert sign is not None
    g2sha = '24b0b32d6e852f80f471f7745149834b0908c545d4761b499dffaba6133c923e'
    saved = _read_bound(REPO_ROOT / 'code/.outer_locks/ccmp_f1/evidence/g2' / f'{g2sha}.json', g2sha)['out']
    lookup = {json.dumps(e['id']): e for e in saved['ledger_w_full']}
    keys = matrix['keys']
    expected = 0
    for i, k in enumerate(keys):
        dets, obs = lookup[k]['response']
        bit = sum((('D', d) in target_ids) for d in dets) + sum((('L', o) in target_ids) for o in obs)
        expected |= (bit & 1) << i
    engine = {'cols': [int(v, 16) for v in matrix['columns']]}
    actual = ref._f1_rvec(engine, raw_mask)
    gm = {'keys': [tuple(q) if isinstance(q, list) else q for q in saved['w_keys']],
          'tick_of_slice': saved['tick_of_slice']}
    got_keys, locs, missing = ref._f1_engine_locs({'ledger': saved['ledger_w_full']}, gm)
    assert not missing and got_keys == keys
    independent = ref._f1_dr_responses(gate, [raw_mask], [(t - 1, q, p) for t, q, p in locs])
    assert independent == [actual]
    wrong = list(ref._f1_iter_bits(actual ^ expected))
    assert len(wrong) == 72
    output = {'status': 'verified_fixed_boundary_obstruction', 'full_goal_complete': False,
              'scope': 'Any raw-record replacement of ONLY the 17 zero rows, with the current gate, slices and other rows fixed.',
              'not_claimed': 'No claim that external padding/packing or a boundary-frame repair is impossible.',
              'zero_rows': rows['zero_rows'], 'targets_xored': sorted(target_ids),
              'fixed_window_rows': endpoints, 'fixed_gate_records': list(ref._f1_iter_bits(raw_mask)),
              'exact_parity_sign': sign, 'independent_region_response_matches': True,
              'n_data_mechanisms': len(keys), 'n_contradictions': len(wrong),
              'contradictions': [{'id': json.loads(keys[i]), 'expected': (expected >> i) & 1,
                                  'actual': (actual >> i) & 1} for i in wrong],
              'required_next_scope': 'Investigate the fixed input/output boundary record or Pauli-frame contract; local row choices alone cannot work.',
              'inputs': rows['inputs'], 'source_sha256': _sha(Path(__file__).read_bytes())}
    _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'ccmp_fixed_boundary_obstruction', [], output)
