"""Stage-1 round-2 acceptance (plan-12 R1-R8, R10, R14, R15; metrics asserted exactly 0, shots=4, seed=0).

Live recomputation of the fast fixtures (gate fixtures H, M(Z), CE2 misdesignation/restoration, tool
failures (b)/(c) and the plan-10 negatives, 3-qubit R3/R5, propagation regressions, h3 and (m1)-(m3),
R2 extraction regressions, R14 primitive controls, OPP tampering) plus checks of the generated
``packing_stage1_r2/`` evidence (R2 records, real-cell R3/R5 controls, best-path R14/R15 with signed Y
and Delta, all superdense closures, path counts and membership).  The full-check selection regression
(follow-up 2026-10-30) shows that elapsed time beyond the former 90 s budget never skips a required check.
"""

import collections
import copy
import inspect
import json
import os
import time
from pathlib import Path

from cultiv import _packed_contract as pc
from cultiv import _stage1_artifacts as sa
from cultiv._construction import _common_interface as ci
from cultiv._construction import _packed_certification as cert
from cultiv._construction import _packed_normalisation as pn
from cultiv._construction import _packed_normalisation_run_test as gen
from cultiv._construction import _packed_realisation as pr

METRIC_SHOTS = 4
METRIC_SEED = 0
_METRICS = collections.Counter()


def _record(name: str, problems: list) -> None:
    _METRICS[name] = len(problems)
    path = os.environ.get('COLLAB_METRICS_FILE')
    if path:
        p = Path(path)
        try:
            metrics = dict(json.loads(p.read_text()).get('metrics', {}))
        except (OSError, ValueError):
            metrics = {}
        metrics.update({k: float(v) for k, v in _METRICS.items()})
        p.write_text(json.dumps({'metrics': metrics, 'shots': METRIC_SHOTS, 'seed': METRIC_SEED}, indent=2) + '\n')
    assert not problems, problems[:10]


def test_output_contract():
    """R1, R2, R8: P* contract, R2 extraction (records + regressions + verifier rule), h3 and (m1)-(m3)."""
    probs = []
    con = sa.read_data(sa.CONTRACT_NAME)
    for env in pc.ENVELOPE_NAMES:
        for d in pc.DCOLORS:
            r = con['output_contract'][f'{env}/d{d}']
            if r['reserved_sites'] != pc.EXPECTED_RESERVED[env] or r['check']['k'] != 1:
                probs.append(f'P* {env}/d{d}: reserved/k')
            if (r['distances']['X']['value'], r['distances']['Z']['value']) != pc.EXPECTED_PSTAR_DISTANCES[env]:
                probs.append(f'P* {env}/d{d}: distances')
            if tuple(r['H4E2E']['u_range']) != pc.EXPECTED_UNION_U_RANGE[d] or not r['H4E2E']['inside_E']:
                probs.append(f'P* {env}/d{d}: H4E2E')
    for k, w in con['winners'].items():
        if not w['equals_stage0_winner_code3'] or w['input_contract_static'] != ('k1' if w['k'] == 1 else 'violated'):
            probs.append(f'winner {k}: stage0 equality / static input contract')
        if 'k_note' in w:
            probs.append(f'winner {k}: gauge interpretation present')
    h3 = pc.h3_fixture()
    if not h3['fixture_matches'] or not h3['all_negatives_rejected']:
        probs.append('h3 fixture / (m1)-(m3)')
    probs += sa.h3_problems(con)
    r2 = sa.read_data(sa.R2_NAME)
    probs += sa.r2_problems(r2)
    if not gen.r2_regressions()['ok']:
        probs.append('R2 extraction regressions')
    for k, rec in r2['records'].items():
        if k.startswith('d3') and not rec['contract_evaluable']:
            probs.append(f'R2 {k}: d3 contract not satisfied')
    # a pass/fail verdict on an input_contract cell is rejected by the verifier
    name = sa.cell_name(5, 'rect', 0)
    data = sa.read_data(name)
    forged = copy.deepcopy(data)
    forged['paths'][0]['technical'] = 'fail:R6'
    if not sa.classification_problems(name, forged, r2['records']['d5/c0']):
        probs.append('verdict on an input_contract cell not rejected')
    # review F4: the whole stored contract (3 envelopes x 2 dcolors P*, winners, ledgers, h2, h3) and the eight
    # actual Escape output extractions are recomputed and compared field by field; every cell's R2 record is
    # the recomputed one (the pure cell recheck reads this verified artifact)
    re_con = sa.canonical(gen.contract_payload())
    diff = sa._first_diff(re_con, sa.canonical(con))
    if diff:
        probs.append(f'stored contract differs from the recomputation at {diff}')
    re_r2 = sa.canonical(gen.r2_payload())
    diff = sa._first_diff(re_r2, sa.canonical(r2))
    if diff:
        probs.append(f'stored R2 artifact differs from the recomputation at {diff}')
    for d, env, c in sa.CELLS:
        rec = sa.read_data(sa.cell_name(d, env, c)).get('R2')
        if sa.canonical(rec) != re_r2['records'].get(f'd{d}/c{c}'):
            probs.append(f'd{d}/{env}/c{c}: cell R2 record differs from the recomputed extraction')
    r2_missing = copy.deepcopy(r2)
    r2_missing['records'].pop('d5/c3')
    if not sa.r2_problems(r2_missing):
        probs.append('R2 artifact without one (dcolor, corner) record not rejected')
    _record('stage1_output_contract_mismatch_count', probs)


def test_channels():
    """R3, R4, R5: gate fixtures, 3-qubit R3/R5, propagation regressions, real-cell controls, schedules."""
    probs = []
    g = gen.gate_fixtures()
    probs += [f'fixture {k}' for k, v in g['checks'].items() if not v]
    fx = sa.read_data(sa.FIXTURES_NAME)
    rc = fx['real_cell_controls']
    if not rc['R3_negative']['ok']:
        probs.append('real-cell R3 negative')
    if rc['R5_t_star'].get('status') != 'not_applicable' and not rc['R5_t_star']['ok']:
        probs.append('real-cell R5 t* negative')
    if not fx['membership_controls']['ok']:
        probs.append('membership controls')
    for d, env, c in sa.D3_CELLS:
        best = sa.read_data(sa.best_name(d, env, c))
        for cls, chk in best['classes'].items():
            if not chk.get('R3', {}).get('ok'):
                probs.append(f'{env}/c{c}/{cls}: R3 schedule mismatch')
            if chk.get('R14', {}).get('n_gate_records') != chk['path_schedule']['n_meas']:
                probs.append(f'{env}/c{c}/{cls}: gate records != n_meas')
    for c, n in pn.EXPECTED_PATH_COUNTS.items():
        if len(pn.path_ids(c)) != n:
            probs.append(f'path count c{c}')
    _record('stage1_channel_mismatch_count', probs)


def test_transition_tools():
    """R6: G_tool negatives, kept regressions, every judged window carries G_tool/C/S(R)."""
    probs = []
    fx = sa.read_data(sa.FIXTURES_NAME)
    for k, v in fx['r6_regressions'].items():
        if not v['ok']:
            probs.append(f'regression {k}')
    if not fx['gates']['all_ok']:
        probs.append('gate fixtures (artifact)')
    for d, env, c in sa.D3_CELLS:
        data = sa.read_data(sa.cell_name(d, env, c))
        for k, s in data['segments'].items():
            if s.get('status') in ('ok', 'fail_R4') and ('G_tool' not in s or 'C' not in s or 'S_R' not in s):
                probs.append(f'{env}/c{c} {k}: window without G_tool/C/S(R)')
        probs += [p for k, s in data['segments'].items() for p in sa.window_problems(k, s)]
    # multi-propagation (plan-14 R6): both the R6 candidate and the later information loss are returned
    mp = pn.fixture_multi_propagation()
    if not mp['ok']:
        probs.append(f'multi-propagation fixture: {mp["propagated"]} {mp["segments"]}')
    gt = gate_tool_controls()
    probs += [f'G_tool / m3 control: {k}' for k, v in gt.items() if not v]
    if os.environ.get('COLLAB_METRICS_FILE'):
        Path(os.environ['COLLAB_METRICS_FILE']).with_name('stage1_gate_tool_controls.json').write_text(
            json.dumps(gt, indent=1) + '\n')
    _record('stage1_transition_tool_mismatch_count', probs)


def gate_tool_controls() -> dict:
    """Review F1: G_tool item details and m3 evidence.  Genuine records pass; every tampering that keeps the
    G_tool summary (ok / failed) unchanged is rejected -- by the item re-derivation (window_record_errors) or
    by the recomputation on the actual window circuit (deep check of the certificate rows / signed flows)."""
    out = {}
    data = sa.read_data(sa.cell_name(3, 'rect', 2))
    key, seg = next((k, s) for k, s in data['segments'].items() if s.get('status') == 'fail_R4')
    key_id, seg_id = next((k, s) for k, s in data['segments'].items() if s.get('status') == 'ok')
    out['genuine_loss_window_accepted'] = not sa.window_record_errors(seg, 'segment')
    out['genuine_identity_window_accepted'] = not sa.window_record_errors(seg_id, 'segment')

    def rej(label, fn, s=seg_id):
        w = copy.deepcopy(s)
        fn(w['G_tool'])
        out[label] = bool(sa.window_record_errors(w, 'segment'))

    rej('i_rank_equation_ok_false', lambda g: g['i_rank_equation'].update(ok=False))
    rej('i_rank_equation_numbers', lambda g: g['i_rank_equation'].update(random_B=g['i_rank_equation']['random_B'] + 1))
    rej('ii_detectors_dependent', lambda g: g.update(ii_detectors_independent=False))
    rej('iii_not_independent', lambda g: g.update(iii_all_independent=False))
    rej('iv_preparation_deleted', lambda g: g.pop('iv_preparation'))
    rej('iv_tableau_signs_false', lambda g: g['iv_preparation'].update(tableau_signs=False))
    rej('v_parities_false', lambda g: g.update(v_noiseless_parities=False))
    rej('vi_m2_unstable', lambda g: g['vi_C_S_R'].update(m2_seed_stable=False))
    rej('vi_m3_problem_hidden', lambda g: g['vi_C_S_R']['m3_evidence'][next(
        k for k, v in g['vi_C_S_R']['m3_evidence'].items() if v.get('exists') is False)].update(certificate_verified=False))
    rej('vii_first_terminal', lambda g: g['vii_terminal'].update(first_deterministic=not g['vii_terminal']['first_deterministic']))
    # m3 evidence against the actual circuits (deep checks), certificate_verified kept True
    genuine = sa.run_deep_checks([('m3_segment', 3, 'rect', 2, key, seg['G_tool']['vi_C_S_R']['m3_evidence']),
                                  ('m3_segment', 3, 'rect', 2, key_id, seg_id['G_tool']['vi_C_S_R']['m3_evidence'])])
    out['genuine_m3_evidence_verifies'] = genuine == [[], []]
    tampered = []
    ev = copy.deepcopy(seg['G_tool']['vi_C_S_R']['m3_evidence'])
    absent = [k for k, v in ev.items() if v.get('exists') is False]
    ev[absent[0]]['certificate'] = ev[absent[0]]['certificate'][1:] or [0]
    tampered.append(('certificate_row_dropped', ev))
    ev = copy.deepcopy(seg_id['G_tool']['vi_C_S_R']['m3_evidence'])
    a_k = [k for k, v in ev.items() if v.get('exists') is False]
    if len(a_k) >= 2 and ev[a_k[0]]['certificate'] != ev[a_k[1]]['certificate']:
        ev[a_k[0]]['certificate'] = list(ev[a_k[1]]['certificate'])
        tampered.append(('certificate_rows_of_another_flow', ev))
    ev = copy.deepcopy(seg_id['G_tool']['vi_C_S_R']['m3_evidence'])
    p_k = next(k for k, v in ev.items() if v.get('exists') is True)
    ev[p_k]['sign'] = -ev[p_k]['sign']
    tampered.append(('present_flow_sign_flipped', ev))
    res = sa.run_deep_checks([('m3_segment', 3, 'rect', 2, key if lab == 'certificate_row_dropped' else key_id, e)
                              for lab, e in tampered])
    for (lab, _), r in zip(tampered, res):
        out[f'm3_{lab}'] = bool(r)
    return out


def test_transfer_diagnostics():
    """R7: fixtures, per-path OPP evidence, four tamperings rejected, transfer_cert unresolved."""
    probs = []
    r7 = cert.r7_fixtures()
    if not r7['all_match'] or r7['transfer_cert'] != cert.TRANSFER_CERT:
        probs.append('R7 fixtures')
    d, env, c = 3, 'rect', 0
    data = sa.read_data(sa.opp_name(d, env, c, 0))
    cell = pn.Cell(d, env, c)
    row = next(r for r in data['paths'] if r['status'] == 'completed')
    ev = dict(row, sets={k: data['sets_table'][h] for k, h in row['sets_ref'].items()})
    stages = cell.path_schedule(pn.pid_parse(row['id']))['stages']
    if cert.verify_opp_evidence(cell.w, ev, stages=stages, c_out=cell.pstar):
        probs.append('genuine OPP evidence rejected')
    feas = next(o for o in 'XZ' if ev[o]['feasible'])
    tampers = {}
    t = copy.deepcopy(ev)
    t[feas]['L_K'] = t[feas]['L_K'][1:] + [[99, 99]]
    tampers['L_K_qubit'] = t
    t = copy.deepcopy(ev)
    fq = next(iter(t['F_reset_basis']))
    t['F_reset_basis'][fq] = 'X' if t['F_reset_basis'][fq] == 'Z' else 'Z'
    t[feas]['F_L'] = t[feas]['F_L'] + [[int(x) for x in fq.split(',')]]
    tampers['F_L_pauli'] = t
    t = copy.deepcopy(ev)
    t[feas]['O_L_sign'] = -1
    tampers['O_L_sign'] = t
    t = copy.deepcopy(ev)
    t[feas] = {'feasible': False, 'certificate_row_indices': [0], 'certificate_verified': True, 'n_rows': 1}
    tampers['certificate_rows'] = t
    for k, v in tampers.items():
        if not cert.verify_opp_evidence(cell.w, v, stages=stages, c_out=cell.pstar):
            probs.append(f'OPP tampering not rejected: {k}')
    for r in data['paths']:
        if r.get('status') == 'completed' and r.get('transfer_cert') != cert.TRANSFER_CERT:
            probs.append(f'{r["id"]}: transfer_cert')
    _record('stage1_transfer_diagnostic_mismatch_count', probs)


def test_full_check_selection_ignores_elapsed_time(monkeypatch):
    """Follow-up 2026-10-30 (code-review-04 F1): with a fake clock advancing 100 s per full check, every
    required full check still runs; only segment evidence and the first passing path of a class stop it."""
    clock = {'now': 1000.0}

    def read():
        clock['now'] += 1.0
        return clock['now']

    for fn in ('time', 'monotonic', 'perf_counter'):
        monkeypatch.setattr(time, fn, read)
    ids = [pn.pid_str(p) for p in pn.path_ids(0)[:7]]
    assert all(pn.pid_str(pn.pid_parse(s)) == s for s in ids)
    a0, a1, a2, a3, d1, d2, d3 = ids
    rows = [{'id': pid, 'membership': cls, 'n_steps': n}
            for pid, cls, n in ((a0, 'A', 0), (a1, 'A', 1), (a2, 'A', 2), (a3, 'A', 3),
                                (d1, 'D', 1), (d2, 'D', 2), (d3, 'D', 3))]
    with_segment_evidence = {a0}
    verdict = {a1: 'fail', a2: 'fail', a3: 'fail', d1: 'pass', d2: 'pass', d3: 'pass'}
    calls = []

    def full_checks(cell, pid, b, *, stage, window=None):
        pid_s = pn.pid_str(pid)
        calls.append((pid_s, stage, clock['now']))
        clock['now'] += 100.0
        return {'path': pid_s, 'stage': stage, 'verdict': verdict[pid_s]}

    def derive_row(r, segs, chk, b, ctx, *, seg_errs=None):
        if chk is None:
            ev = [{'source': 'segment_propagation'}] if r['id'] in with_segment_evidence else []
            return {'evidence_errors': [], 'evidence': ev}
        ok = chk['stage'] == 'all' and chk['verdict'] == 'pass'
        return {'evidence_errors': [], 'evidence': [], 'technical': 'pass' if ok else 'fail:R4'}

    monkeypatch.setattr(pn, 'full_checks', full_checks)
    monkeypatch.setattr(sa, 'derive_row', derive_row)
    t_start = time.time()
    checked = pn.required_full_checks(None, rows, {}, {'X': 3, 'Z': 3}, {})
    assert [(p, s) for p, s, _ in calls] == [(a1, 'window'), (a2, 'window'), (a3, 'window'),
                                             (d1, 'window'), (d1, 'all')]
    at = {(p, s): t for p, s, t in calls}
    assert at[(a2, 'window')] - t_start > 90 and at[(a3, 'window')] - t_start > 90
    assert set(checked) == {a1, a2, a3, d1}
    skipped = {r['id']: r['full_checks_skipped'] for r in rows if 'full_checks_skipped' in r}
    assert skipped == {d2: 'full checks not run after the first passing path',
                       d3: 'full checks not run after the first passing path'}
    assert 'budget' not in json.dumps([rows, checked])
    assert not hasattr(pn, 'FULL_CHECK_BUDGET_S')
    assert 'full_budget_s' not in inspect.signature(pn.evaluate_cell).parameters


def _best_record(d, env, c, cls=None):
    best = sa.read_data(sa.best_name(d, env, c))
    cls = cls or sorted(best['classes'])[0]
    chk = best['classes'][cls]
    return chk, sa._cell_ctx(d, env, c)(chk['path'])()


def _r14_fixture():
    """Self-consistent R14 record on a fixture S_cand: three multi-qubit measurements, two of them with
    non-unit offsets (missing_edge-like centres), non-identity window so no logical frames are needed."""
    z4 = ci.pauli([((0, 0), 'Z'), ((1, 0), 'Z'), ((0, 1), 'Z'), ((1, 1), 'Z')])
    z2a = ci.pauli([((3, 0), 'Z'), ((3, 1), 'Z')])
    z2b = ci.pauli([((5, 0), 'Z'), ((5, 1), 'Z')])
    centres = {z4: (0.5, 0.5), z2a: (4.0, 0.5), z2b: (6.0, 0.5)}
    stages = [ci.stage_m([z4, z2a, z2b])]
    init = [(0, 0), (1, 0), (0, 1), (1, 1), (3, 0), (3, 1), (5, 0), (5, 1)]
    meta = cert.schedule_meta(stages)
    fails = pr.primitive_failures(pr.measurement_records(stages, centres))
    viol = pr.resource_violations(init, stages, centres)
    rec = {'schedule': meta, 'n_gate_records': meta['n_meas'], 'records_checked': meta['n_meas'],
           'primitive_failures': fails, 'primitives_ok': not fails, 'violations': viol, 'resources_ok': not viol,
           'flow_space': {'equal': True, 'signed_sample_ok': True},
           'logical_flows': {'status': 'not_applicable', 'reason': 'R4:information_loss'},
           'physical_ok': not fails and not viol, 'evidence_errors': [], 'ok': False,
           'candidate_result': {'physical_ok': not fails and not viol}}
    return rec, {'initial_live_data': init, 'stages': stages, 'centres': centres, 'env_sites': None,
                 'meta': meta}, 'information_loss'


def _r14_errs(rec, ctx, cls):
    return sa.r14_check(rec, ctx['initial_live_data'], ctx['stages'], ctx['centres'], ctx['env_sites'], cls)[0]


def r14_tamper_controls() -> dict:
    """R14-a..l (plan-14/15): every tampering is an evidence error of the shared predicate."""
    out = {}
    chk, ctx = _best_record(3, 'rect', 0)
    base = chk['R14']
    out['base_rect_c0_errors'] = _r14_errs(base, ctx, 'identity')

    def t(label, rec, c=ctx, cls='identity'):
        out[label] = bool(_r14_errs(rec, c, cls))

    r = copy.deepcopy(base); r['logical_flows'] = {}; t('R14-a_logical_flows_deleted', r)
    r = copy.deepcopy(base); r['logical_flows']['X']['flipped'] = True; t('R14-b_flipped', r)
    r = copy.deepcopy(base); r['primitives_ok'] = False; r['primitive_failures'] = []; t('R14-c_false_without_failures', r)
    r = copy.deepcopy(base); r['primitive_failures'] = [{'record': 0, 'basis': 'Z', 'offsets': [[-0.5, -0.5], [-0.5, 0.5],
                                                                                              [0.5, -0.5], [0.5, 0.5]]}]
    r['primitives_ok'] = False; t('R14-d_passing_pattern_listed', r)
    r = copy.deepcopy(base); r['records_checked'] += 1; t('R14-e_records_checked', r)
    chk2, ctx2 = _best_record(3, 'rect', 2)
    cls2 = chk2['window']['classification']
    r = copy.deepcopy(chk2['R14']); r['logical_flows'] = {'status': 'not_applicable', 'reason': 'logical_lost'}
    t('R14-f_wrong_not_applicable_reason', r, ctx2, cls2)
    out['base_rect_c2_errors'] = _r14_errs(chk2['R14'], ctx2, cls2)
    # g..j on the fixture S_cand (and on square_a c0 when it has >= 2 primitive failures)
    srcs = [('fixture',) + _r14_fixture()]
    chk3, ctx3 = _best_record(3, 'square_a', 0)
    cls3 = chk3['window']['classification']
    if len(chk3['R14']['primitive_failures']) >= 2:
        srcs.append(('square_a_c0', chk3['R14'], ctx3, cls3))
    for name, rec, c, cls in srcs:
        out[f'base_{name}_errors'] = _r14_errs(rec, c, cls)
        f = rec['primitive_failures']
        r = copy.deepcopy(rec); r['primitive_failures'][0]['record'] = f[0]['record'] + 1000
        t(f'R14-g_record_changed[{name}]', r, c, cls)
        r = copy.deepcopy(rec); r['primitive_failures'][0].update(basis=f[1]['basis'] if f[1]['basis'] != f[0]['basis']
                                                                  else ('X' if f[0]['basis'] == 'Z' else 'Z'),
                                                                  offsets=f[1]['offsets'][::-1] + [[9, 9]])
        t(f'R14-h_pattern_replaced[{name}]', r, c, cls)
        r = copy.deepcopy(rec); r.update(primitive_failures=[], primitives_ok=True, physical_ok=True, ok=True)
        t(f'R14-i_failures_emptied[{name}]', r, c, cls)
        r = copy.deepcopy(rec); r['primitive_failures'].append(copy.deepcopy(f[0]))
        t(f'R14-j_duplicate[{name}]', r, c, cls)
    viol_src = (chk3['R14'], ctx3, cls3) if chk3['R14']['violations'] else _r14_fixture()[:3]
    rec, c, cls = viol_src
    r = copy.deepcopy(rec); r['violations'] = r['violations'][1:]; r['resources_ok'] = not r['violations']
    t('R14-k_violation_dropped', r, c, cls)
    r = copy.deepcopy(rec); r['violations'][0]['stage'] += 1
    if 'edge' in r['violations'][0]:
        r['violations'][0]['edge'] = r['violations'][0]['edge'][::-1]
    t('R14-l_violation_moved', r, c, cls)
    out['all_rejected'] = all(v for k, v in out.items() if k.startswith('R14-'))
    out['bases_clean'] = not any(v for k, v in out.items() if k.startswith('base_'))
    return out


def r15_tamper_controls() -> dict:
    """R15-a..l (plan-14/16, review F2): a/b/e/f/g and the Delta contradictions i/j/k/l are evidence errors;
    c/d/h are candidate fail:R15 results with no evidence error, rejected by the verifier because the stored
    verdict / secondary no longer follow."""
    out = {}
    chk, ctx = _best_record(3, 'rect', 0)
    base = chk['R15']
    meta = ctx['meta']
    e, base_cand = sa.r15_check(base, 'identity', meta)
    out['base'] = {'errors': e, 'candidate': base_cand}

    def ev(label, rec, cls='identity'):
        out[label] = {'evidence_errors': bool(sa.r15_check(rec, cls, meta)[0])}

    r = copy.deepcopy(base); r['negatives'] = {}; ev('R15-a_negatives_empty', r)
    r = copy.deepcopy(base); r['flows']['Y']['negatives'].pop(sorted(r['flows']['Y']['negatives'])[0])
    ev('R15-b_Y_negative_key_deleted', r)
    r = copy.deepcopy(base); r['error_continuity'].pop('syndrome_X_single'); ev('R15-e_syndrome_deleted', r)
    # review F2: Delta details contradicting the stored ok
    r = copy.deepcopy(base); r['flows']['Y']['delta'].update(in_detector_span=False, ok=True)
    ev('R15-i_delta_out_of_span_kept_ok', r)
    r = copy.deepcopy(base); r['flows']['Y']['delta'].update(parity_matches_sign=False, ok=True)
    ev('R15-j_delta_parity_mismatch_kept_ok', r)
    r = copy.deepcopy(base)
    d_ = r['flows']['Y']['delta']
    d_['parities'] = [1 - d_['parities'][0]] if d_['parities'] else [0]
    ev('R15-k_delta_parities_changed_kept_ok', r)
    r = copy.deepcopy(base); r['flows']['Y']['delta'].update(ok=False)
    ev('R15-l_delta_ok_false_with_passing_details', r)
    chk2, _ = _best_record(3, 'rect', 2)
    cls2 = chk2['window']['classification']
    r = copy.deepcopy(chk2['R15']); r['reason'] = 'logical lost in N'; ev('R15-f_wrong_reason', r, cls2)
    ev('R15-g_identity_not_applicable', {'status': 'not_applicable', 'reason': 'R4:identity'})
    # c / d / h: candidate fail:R15 without evidence errors, rejected through the cell re-derivation
    name = sa.cell_name(3, 'rect', 0)
    cell = sa.read_data(name)
    r2 = sa.read_data(sa.R2_NAME)['records']['d3/c0']

    def cand(label, fn):
        r = copy.deepcopy(base)
        fn(r)
        e2, c2 = sa.r15_check(r, 'identity', meta)
        forged = copy.deepcopy(cell)
        forged['full_checks'][chk['path']]['R15'] = r
        rejected = bool(sa.classification_problems(name, forged, r2))
        out[label] = {'evidence_errors': bool(e2), 'candidate': c2, 'rejected': rejected,
                      'ok': not e2 and c2 == 'fail:R15' and rejected}

    cand('R15-c_dem_not_deterministic', lambda r: r.update(dem_deterministic=False))
    lk = next(k for k in base['error_continuity'] if k.startswith('logical_X'))
    cand('R15-d_logical_not_flipped', lambda r: r['error_continuity'][lk].update(observable_flipped=False))
    # a consistent Delta failure (difference outside the detector span, ok false) is a candidate fail:R15
    cand('R15-h_delta_not_ok', lambda r: r['flows']['Y']['delta'].update(in_detector_span=False, ok=False))
    ev_keys = ('R15-a', 'R15-b', 'R15-e', 'R15-f', 'R15-g', 'R15-i', 'R15-j', 'R15-k', 'R15-l')
    out['all_ok'] = (not e and base_cand == 'pass'
                     and all(v['evidence_errors'] for k, v in out.items() if k[:5] in ev_keys)
                     and all(v['ok'] for k, v in out.items() if k[:5] in ('R15-c', 'R15-d', 'R15-h')))
    return out


def test_physical_realisation():
    """R14, R15: primitive controls, all closures, initial occupancy O-1..4, the shared r14_check /
    r15_check on every best record (evidence errors must surface as tool_failure), R14-a..l, R15-a..h."""
    probs = []
    ctl = pr.r14_controls()
    if not ctl['all_positive_ok'] or not ctl['all_negative_rejected']:
        probs.append('R14 primitive controls')
    fx = sa.read_data(sa.FIXTURES_NAME)
    for k, v in fx['superdense_closures'].items():
        if not v['ok'] or v['closures_checked'] != v['n_superdense_flows']:
            probs.append(f'closures {k}')
    if not fx['real_cell_controls']['R3_negative']['ok']:
        probs.append('missing intermediate round not reported')
    occ = pr.occupancy_regressions()
    if not occ['ok']:
        probs.append(f'initial occupancy regressions {[k for k, v in occ.items() if k != "ok" and not v["ok"]]}')
    report = {'occupancy': occ, 'records': {}}
    for d, env, c in sa.D3_CELLS:
        best = sa.read_data(sa.best_name(d, env, c))
        cell = sa.read_data(sa.cell_name(d, env, c))
        rows = {r['id']: r for r in cell['paths']}
        for cls, chk in best['classes'].items():
            tag = f'{env}/c{c}/{cls}'
            ctx = sa._cell_ctx(d, env, c)(chk['path'])()
            w = chk.get('window', {})
            if w.get('status') not in ('ok', 'fail_R4'):
                report['records'][tag] = {'window': w.get('status')}
                continue
            cls_w = w['classification']
            e14, c14 = sa.r14_check(chk.get('R14'), ctx['initial_live_data'], ctx['stages'], ctx['centres'],
                                    ctx['env_sites'], cls_w)
            e15, c15 = sa.r15_check(chk.get('R15'), cls_w, ctx['meta'])
            report['records'][tag] = {'classification': cls_w, 'R14_errors': e14, 'R14': c14, 'R15_errors': e15, 'R15': c15,
                                      'technical': rows[chk['path']]['technical']}
            if (e14 or e15) and rows[chk['path']]['technical'] != 'tool_failure':
                probs.append(f'{tag}: R14/R15 evidence errors not reported as tool_failure')
            if chk['R14'].get('records_checked') != chk['path_schedule']['n_meas']:
                probs.append(f'{tag}: R14 records')
    t14 = r14_tamper_controls()
    t15 = r15_tamper_controls()
    report.update(r14_tamper=t14, r15_tamper=t15)
    if not t14['all_rejected'] or not t14['bases_clean']:
        probs.append('R14-a..l controls')
    if not t15['all_ok']:
        probs.append('R15-a..h controls')
    if os.environ.get('COLLAB_METRICS_FILE'):
        Path(os.environ['COLLAB_METRICS_FILE']).with_name('stage1_physical_report.json').write_text(
            json.dumps(report, indent=1, default=str) + '\n')
    _record('stage1_physical_realisation_mismatch_count', probs)
