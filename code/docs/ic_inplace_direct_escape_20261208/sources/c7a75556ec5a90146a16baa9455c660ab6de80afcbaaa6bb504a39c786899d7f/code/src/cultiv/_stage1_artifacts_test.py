"""Acceptance for the Stage-1 round-2 artifact contract (plan-12 R11, plan-14/15/16; metric
``stage1_artifact_verify_mismatch_count``, shots=4, seed=0, asserted exactly 0).

The genuine ``packing_stage1_r2/`` inventory must verify (two-stage re-derivation of every path, both
terminal paths, best/cell cross-checks, OPP, R2 and h3 records; pure recheck of d3 rect c0/c1/c2:
pending cell -> best -> integration, comparing the final cell and the best); every semantic forgery
(plan-12 set, F1-1..6, F2-1..4, F3-1..5, I-1..9) and file-level tampering must be rejected;
``packing_stage1/`` (impl-01, superseded) is unchanged and not verified; the Stage-0 inventory still
verifies.  Per-phase seconds are written next to the metrics file (``stage1_artifact_problems.json``).
``test_stage1_science_digest_record`` records provenance-free science digests of the inventory
(``stage1_science_digests.json``) for the before/after regeneration comparison; not part of the metric.
"""

import collections
import copy
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

from cultiv import _packing_artifacts as pa
from cultiv import _stage1_artifacts as sa

METRIC_SHOTS = 4
METRIC_SEED = 0
_METRICS = collections.Counter()


def _record(values: dict) -> None:
    for k, v in values.items():
        _METRICS[k] = v
    path = os.environ.get('COLLAB_METRICS_FILE')
    if not path:
        return
    p = Path(path)
    try:
        metrics = dict(json.loads(p.read_text()).get('metrics', {}))
    except (OSError, ValueError):
        metrics = {}
    metrics.update({k: float(v) for k, v in _METRICS.items()})
    p.write_text(json.dumps({'metrics': metrics, 'shots': METRIC_SHOTS, 'seed': METRIC_SEED}, indent=2) + '\n')


def _first(rows, pred):
    return next(i for i, r in enumerate(rows) if pred(r))


def _forgeries(data: dict) -> dict:
    """plan-12 semantic forgeries of a d3 cell (each must be rejected by classification_problems)."""
    out = {}
    rows = data['paths']

    def f(name, fn):
        d = copy.deepcopy(data)
        fn(d)
        out[name] = d

    r6 = _first(rows, lambda r: r['technical'] == 'fail:R6' and r['technical_reason'].get('source') == 'segment_propagation')
    src = rows[r6]['technical_reason']['segment']
    f('path_missing', lambda d: d['paths'].pop(3))
    f('path_duplicated', lambda d: d['paths'].insert(1, copy.deepcopy(d['paths'][0])))
    f('pass_without_evidence', lambda d: d['paths'][r6].update(technical='pass'))
    f('transfer_cert_certified', lambda d: d['paths'][1].update(transfer_cert='certified'))
    f('instance_label', lambda d: d['cell_status'].update(status='instance'))
    f('adopted_label', lambda d: d['paths'][2].update(adoption='adopted'))
    f('cell_status_not_following', lambda d: d['cell_status'].update(status='candidate_validated'))

    def unverified(d):
        for o in 'XZ':
            d['segments'][src]['d_win'][o]['witness_verified'] = False
    f('R6_from_unverified_upper_bound', unverified)

    def from_tool_failed(d):
        d['segments'][src]['G_tool']['ok'] = False
        d['segments'][src]['G_tool']['failed'] = ['i_rank_equation']
    f('verdict_from_G_tool_failed_window', from_tool_failed)

    def loss_forged(d):
        d['segments'][src]['classification'] = 'information_loss'
        d['paths'][r6].update(technical='fail:R4', technical_reason=dict(
            d['paths'][r6]['technical_reason'], technical='fail:R4', classification='information_loss',
            m3_certificates={'X->Z': [1]}))
    f('identity_window_labelled_information_loss', loss_forged)
    f('ok_window_labelled_tool_failure', lambda d: d['segments'][src].update(status='tool_failure'))
    f('propagation_without_p2', lambda d: d['paths'][r6]['technical_reason'].update(p2=None))
    f('propagation_without_p3', lambda d: d['paths'][r6]['technical_reason'].update(p3={'ok': False}))
    f('propagation_item_without_p2', lambda d: d['paths'][r6]['propagation'][0].update(p2={'ok': False}))

    def trel_swap(d):
        for t in d['segments'][src]['terminal']:
            if t['class'] == 'O_present':
                t['class'] = 'T_rel'
                break
    f('O_present_labelled_T_rel', trel_swap)
    f('R5_without_missing_extra', lambda d: d['paths'][0].update(
        technical='fail:R5', technical_reason={'source': 'full_window', 'missing': [], 'extra': []}))
    f('R4_without_certificate_rows', lambda d: d['paths'][0].update(
        technical='fail:R4', technical_reason={'source': 'full_window', 'classification': 'output_mismatch',
                                               'm3_certificates': {}}))
    return out


def _best_row(cell: dict) -> tuple[str, int]:
    bp = cell['classes'][sorted(cell['classes'])[0]]['best_path']
    return bp, _first(cell['paths'], lambda r: r['id'] == bp)


def evidence_controls() -> dict:
    """F1-1..6, F2-1..4, F3-1..5, the d3/d5 integration forgeries I-1..7 (plan-14/15/16) and the OPP
    controls OPP-1..4 (code review F3)."""
    r2 = sa.read_data(sa.R2_NAME)['records']
    res = {}

    def load(d, env, c):
        name = sa.cell_name(d, env, c)
        best = sa.p1.read_artifact(sa.STAGE1_DIR / sa.best_name(d, env, c)) if d == 3 else None
        return name, sa.read_data(name), best

    def rejected(label, name, data, r2rec, best=None, gen=False):
        res[label] = bool(sa.classification_problems(name, data, r2rec, best=best['data'] if best else None,
                                                     best_generation_id=best['generation_id'] if best else gen))

    # F1: tool errors combined with valid scientific failures; status-specific required fields
    n2, c2, b2 = load(3, 'rect', 2)
    bp2, i2 = _best_row(c2)
    res['rect_c2_best_technical'] = c2['paths'][i2]['technical']
    d = copy.deepcopy(c2)
    d['full_checks'][bp2]['R3']['consumers']['R14']['sha256'] = '0' * 64
    rejected('F1-1_R3_mismatch_kept_fail_R4', n2, d, r2['d3/c2'])
    fd = sa.derive_full_verdict(d['full_checks'][bp2], d['b'], sa._cell_ctx(3, 'rect', 2)(bp2))
    res['F1-1_rederived_tool_failure'] = fd['verdict'] == 'tool_failure'
    n0, c0, b0 = load(3, 'rect', 0)
    bp0, i0 = _best_row(c0)
    d = copy.deepcopy(c0)
    d['full_checks'][bp0]['R15'] = {'status': 'tool_failure', 'reason': 'forged'}
    rejected('F1-2_R15_tool_failure_kept_fail_R6', n0, d, r2['d3/c0'])
    meta0 = c0['full_checks'][bp0]['path_schedule']
    e3, c3 = sa.r15_check({'ok': False, 'reason': 'logical lost in N'}, 'identity', meta0)
    res['F1-3_identity_logical_lost_is_tool_error'] = bool(e3) and c3 != 'fail:R15'
    d = copy.deepcopy(c0)
    d['full_checks'][bp0]['R14']['flow_space']['equal'] = False
    d['full_checks'][bp0]['R14']['physical_ok'] = False
    d['paths'][i0]['technical'] = 'fail:R14'
    rejected('F1-4_flow_space_mismatch_as_fail_R14', n0, d, r2['d3/c0'])
    n1, c1, _ = load(3, 'rect', 1)
    inv = next(s for s in c1['segments'].values() if s.get('status') == 'invalid')
    tf = {'key': 'fixture', 'status': 'tool_failure', 'reason': 'fixture tool failure'}
    res['F1-5_invalid_and_tool_failure_accepted'] = (not sa.window_record_errors(inv, 'segment')
                                                     and not sa.window_record_errors(tf, 'segment'))
    res['F1-5_invalid_field_deleted'] = bool(sa.window_record_errors({k: v for k, v in inv.items() if k != 'invalid'},
                                                                     'segment'))
    res['F1-5_empty_reason'] = bool(sa.window_record_errors(dict(tf, reason=''), 'segment'))
    d = copy.deepcopy(c0)
    d['integration'] = 'pending_best'
    rejected('F1-6_pending_integration', n0, d, r2['d3/c0'], b0)
    # F2: evidence integration / aggregates / best-cell cross-check
    d = copy.deepcopy(c2)
    row = d['paths'][i2]
    prop = next((it for it in row['evidence'] if it['source'] == 'segment_propagation' and it['technical'] == 'fail:R6'), None)
    row['evidence'] = [it for it in row['evidence'] if it['source'] != 'full_window']
    if prop is not None:
        row.update(technical='fail:R6', technical_reason=prop)
    rejected('F2-1_full_window_R4_item_removed', n2, d, r2['d3/c2'])
    d = copy.deepcopy(c2)
    d['paths'][i2]['technical'] = 'fail:R6'
    rejected('F2-2_technical_only', n2, d, r2['d3/c2'])
    d = copy.deepcopy(c2)
    k = sorted(d['cell_status']['technical_counts'])[0]
    d['cell_status']['technical_counts'][k] += 1
    rejected('F2-3_technical_counts', n2, d, r2['d3/c2'])
    bf = copy.deepcopy(b2)
    cls = sorted(bf['data']['classes'])[0]
    bf['data']['classes'][cls]['window']['classification'] = 'identity'
    rejected('F2-4_best_window_classification', n2, c2, r2['d3/c2'], bf)
    # F3: pass forged from summary strings / incomplete records
    for label, fn in (
            ('F3-1_pass_without_window', lambda chk: {'path': chk['path'], 'stage': 'all', 'verdict': 'pass'}),
            ('F3-2_failing_window_verdict_pass', lambda chk: dict(chk, verdict='pass')),
            ('F3-3_R14_deleted', lambda chk: {k: v for k, v in dict(chk, verdict='pass').items() if k != 'R14'}),
            ('F3-5_window_status_deleted', lambda chk: dict(chk, verdict='pass', window={
                k: v for k, v in chk['window'].items() if k != 'status'}))):
        d = copy.deepcopy(c0)
        d['full_checks'][bp0] = fn(d['full_checks'][bp0])
        d['paths'][i0].update(technical='pass', technical_reason={'source': 'all_evidence'}, secondary=[])
        d['cell_status']['status'] = 'candidate_validated'
        rejected(label, n0, d, r2['d3/c0'])
    d = copy.deepcopy(c0)
    d['paths'][i0]['Pa'].update(pa=True, erasure_correctable=False)
    rejected('F3-4_Pa_boolean_forged', n0, d, r2['d3/c0'])
    # I: two terminal paths
    for label, fn, best in (('I-1_d3_pending', lambda x: x.update(integration='pending_best'), b0),
                            ('I-2_d3_generation_id', lambda x: x.update(integrated_best_generation_id='forged'), b0),
                            ('I-3_d3_input_contract_path', lambda x: x.update(integration_path='input_contract_not_applicable'), b0)):
        d = copy.deepcopy(c0)
        fn(d)
        rejected(label, n0, d, r2['d3/c0'], best)
    n5, c5, _ = load(5, 'square_a', 2)
    res['d5_genuine_accepted'] = not sa.classification_problems(n5, c5, r2['d5/c2'], best_generation_id=None)
    for label, fn in (('I-4_d5_generation_id', lambda x: x.update(integrated_best_generation_id='forged')),
                      ('I-5_d5_pending', lambda x: x.update(integration='pending_best')),
                      ('I-6_d5_reason_deleted', lambda x: x.pop('integration_reason')),
                      ('I-7_d5_classes_added', lambda x: x.update(classes={'A': {'best_path': 'x'}}))):
        d = copy.deepcopy(c5)
        fn(d)
        rejected(label, n5, d, r2['d5/c2'], gen=None)
    res.update(opp_controls())
    return res


def opp_controls() -> dict:
    """Review F3: every completed OPP path is recomputed on its S_cand and the part's path list / statuses
    follow the cell.  Tamperings on the last completed path of a part (not the first) and on the path list."""
    res = {}
    d, env, c, k = 3, 'rect', 0, 0
    name = sa.opp_name(d, env, c, k)
    data = sa.read_data(name)
    rows = sa.read_data(sa.cell_name(d, env, c))['paths']
    res['OPP_genuine_accepted'] = not sa.opp_problems(name, data, d, env, c, k, rows)
    last = max(i for i, r in enumerate(data['paths']) if r.get('status') == 'completed')
    res['OPP_tampered_row_is_not_first'] = last > 0
    # OPP-1 (feasible basis): alpha changed on the last completed path with a feasible basis
    fea = max((i for i, r in enumerate(data['paths']) if r.get('status') == 'completed'
               and any(r[b]['feasible'] for b in 'XZ')), default=0)
    t = copy.deepcopy(data)
    r = t['paths'][fea]
    b = next((b for b in 'XZ' if r.get(b, {}).get('feasible')), None)
    if b is not None and fea > 0:
        r[b]['alpha'] = list(r[b]['alpha'])[1:] if r[b]['alpha'] else [0]
        res['OPP-1_alpha_changed'] = bool(sa.opp_problems(name, t, d, env, c, k, rows))
    else:
        res['OPP-1_alpha_changed'] = False
    # OPP-1 (infeasible basis): the certificate rows of a stored infeasible basis on a non-first completed
    # path are replaced; the first such path of the d3 rect parts is used (e.g. rect c1 p0 index 16)
    res['OPP-1_certificate_rows_replaced'] = False
    res['OPP-1_certificate_rows_replaced_at'] = ''
    for cc in range(4):
        for kk in range(sa.opp_parts(cc)):
            nm = sa.opp_name(d, env, cc, kk)
            dd = data if (cc, kk) == (c, k) else sa.read_data(nm)
            hit = next(((i, b) for i, r in enumerate(dd['paths']) if i > 0 and r.get('status') == 'completed'
                        for b in 'XZ' if not r[b]['feasible']), None)
            if hit is None:
                continue
            i, b = hit
            t = copy.deepcopy(dd)
            rr = t['paths'][i][b]
            rr['certificate_row_indices'] = sorted(set(rr['certificate_row_indices']) ^ {0, 1})
            crow = rows if cc == c else sa.read_data(sa.cell_name(d, env, cc))['paths']
            res['OPP-1_certificate_rows_replaced'] = bool(sa.opp_problems(nm, t, d, env, cc, kk, crow))
            res['OPP-1_certificate_rows_replaced_at'] = f'{nm} paths[{i}] {t["paths"][i]["id"]} {b}'
            break
        if res['OPP-1_certificate_rows_replaced_at']:
            break
    t = copy.deepcopy(data)
    t['paths'].pop(last)
    res['OPP-2_path_deleted'] = bool(sa.opp_problems(name, t, d, env, c, k, rows))
    t = copy.deepcopy(data)
    t['paths'][last] = {'id': t['paths'][last]['id'], 'status': 'not_evaluated_invalid_segment'}
    res['OPP-3_completed_marked_not_evaluated'] = bool(sa.opp_problems(name, t, d, env, c, k, rows))
    t = copy.deepcopy(data)
    b = next(b for b in 'XZ' if t['paths'][last][b]['feasible']) if any(
        t['paths'][last][b]['feasible'] for b in 'XZ') else None
    if b is not None:
        t['paths'][last][b]['sign_flipped_rejected'] = True
        t['paths'][last][b]['has_flow_signed'] = True
        t['paths'][last][b]['n_rows'] = 0
        res['OPP-4_extra_field_forged'] = bool(sa.opp_problems(name, t, d, env, c, k, rows))
    return res


def doc_facts() -> dict:
    """Per-d3-cell values quoted in the documentation (§10.4/§10.5), read from the stored final cells.
    Recorded only; not part of the metric."""
    out = {}
    for d, env, c in sa.D3_CELLS:
        data = sa.read_data(sa.cell_name(d, env, c))
        segs = data['segments']
        src = sorted({it['segment'] for r in data['paths'] for it in r.get('evidence', [])
                      if it.get('source') == 'segment_propagation' and it.get('technical') == 'fail:R6'})
        weights = [min(segs[k]['d_win'][o]['value'] for o in segs[k]['below_baseline']) for k in src]
        best = {}
        for cls, v in sorted(data['classes'].items()):
            bp = v['best_path']
            row = next(r for r in data['paths'] if r['id'] == bp)
            chk = data['full_checks'][bp]
            w, r14, r15 = chk.get('window') or {}, chk.get('R14') or {}, chk.get('R15') or {}
            best[cls] = {
                'path': bp, 'technical': row['technical'], 'reason_source': row['technical_reason'].get('source'),
                'secondary': sorted(f'{it["technical"]}:{it["source"]}' for it in row['secondary']),
                'classification': w.get('classification'), 'protection': w.get('protection'),
                'd_win': {o: {kk: (w.get('d_win') or {}).get(o, {}).get(kk) for kk in ('status', 'value', 'witness_verified')}
                          for o in 'XZ'},
                'R5_equal': (w.get('R5_terminal') or {}).get('equal'),
                'n_meas': (chk.get('path_schedule') or {}).get('n_meas'),
                'R14_physical_ok': r14.get('physical_ok'),
                'R14_violation_kinds': dict(collections.Counter(x.get('kind') for x in r14.get('violations') or [])),
                'R14_n_primitive_failures': len(r14.get('primitive_failures') or []),
                'R15_ok': r15.get('ok'), 'R15_status': r15.get('status'), 'R15_reason': r15.get('reason')}
        out[f'd{d}/{env}/c{c}'] = {
            'n_units': len(segs),
            'unit_status': dict(collections.Counter(s.get('protection') or s.get('status') for s in segs.values())),
            'unit_classification': dict(collections.Counter(s['classification'] for s in segs.values()
                                                            if s.get('classification'))),
            'r6_source_units': len(src), 'r6_source_min_weight_range': [min(weights), max(weights)] if weights else None,
            'best': best}
    return out


ENVELOPE_SCIENCE_KEYS = ('schema_version', 'artifact', 'status', 'status_lines', 'inputs')
MANIFEST_ENTRY_SCIENCE_KEYS = ('name', 'present', 'artifact', 'status')


def _digest(x) -> str:
    return hashlib.sha256(sa.p1.dumps(x).encode()).hexdigest()


def science_digests(directory=sa.STAGE1_DIR) -> dict:
    """Science digests of the inventory and the manifest.  Only the existing provenance / volatile fields are
    excluded: envelope generated_at, generation_id, generator, metrics_dir, versions, source_fingerprint;
    manifest entry sha256, generation_id, generator, fingerprint; inside data the ``sa._strip`` rule.  SVGs
    are compared byte for byte.  A missing or unreadable file raises."""
    directory = Path(directory)
    files = {}
    for name in sa.inventory():
        if name.endswith('.svg'):
            files[name] = {'sha256': sa.p1.sha256_file(directory / name)}
            continue
        payload = sa.p1.read_artifact(directory / name)
        data = sa._strip(payload['data'])
        files[name] = {'sha256': _digest(dict({k: payload[k] for k in ENVELOPE_SCIENCE_KEYS}, data=data)),
                       'data_keys': {k: _digest(v) for k, v in data.items()}}
    man = sa.p1.read_artifact(directory / sa.MANIFEST_NAME)
    files[sa.MANIFEST_NAME] = {'sha256': _digest({
        'schema_version': man['schema_version'], 'artifact': man['artifact'], 'status_lines': man['status_lines'],
        'summary': man['summary'],
        'entries': [{k: e.get(k) for k in MANIFEST_ENTRY_SCIENCE_KEYS} for e in man['entries']]})}
    h = hashlib.sha256()
    for name in sorted(files):
        h.update(name.encode())
        h.update(files[name]['sha256'].encode())
    return {'combined': h.hexdigest(), 'n_files': len(files), 'files': files}


def test_stage1_science_digest_record():
    """Recorded only (follow-up 2026-10-30, R4): the digests before and after a regeneration are compared."""
    dig = science_digests()
    assert dig['n_files'] == len(sa.inventory()) + 1
    if os.environ.get('COLLAB_METRICS_FILE'):
        Path(os.environ['COLLAB_METRICS_FILE']).with_name('stage1_science_digests.json').write_text(
            json.dumps(dig, indent=1, sort_keys=True) + '\n')


def test_stage1_artifact_contract(tmp_path):
    problems = []
    seconds = {}
    t0 = [time.time()]

    def lap(key):
        seconds[key] = round(time.time() - t0[0], 3)
        t0[0] = time.time()

    names = [sa.cell_name(*x) for x in sa.RECHECK_CELLS]
    regen = sa.regenerate_cells(names)
    lap('pure_regeneration')
    rep = sa.verify(recheck=names, regenerated=regen)
    if not rep.ok:
        problems.extend(f'genuine inventory: {p}' for p in rep.problems[:20])
    lap('verify_genuine')
    name = sa.cell_name(3, 'rect', 1)
    data = sa.read_data(name)
    r2 = sa.read_data(sa.R2_NAME)['records']
    if sa.classification_problems(name, data, r2['d3/c1']):
        problems.append('genuine cell rejected')
    for label, forged in _forgeries(data).items():
        if not sa.classification_problems(name, forged, r2['d3/c1']):
            problems.append(f'forgery not rejected: {label}')
    # input_contract cell verdict, R2 / h3 tampering
    d5 = sa.cell_name(5, 'square_a', 2)
    f5 = copy.deepcopy(sa.read_data(d5))
    f5['paths'][0]['technical'] = 'not_determined'
    if not sa.classification_problems(d5, f5, r2['d5/c2']):
        problems.append('verdict on an input_contract cell not rejected')
    r2d = copy.deepcopy(sa.read_data(sa.R2_NAME))
    r2d['records']['d5/c0']['contract_evaluable'] = True
    if not sa.r2_problems(r2d):
        problems.append('R2 tampering not rejected')
    con = copy.deepcopy(sa.read_data(sa.CONTRACT_NAME))
    con['h3']['records']['records']['rect/a/R']['n_nonface_removed'] = 1
    if not sa.h3_problems(con):
        problems.append('h3 tampering not rejected')
    ev = evidence_controls()
    for k, v in ev.items():
        if k in ('rect_c2_best_technical',):
            continue
        if not v:
            problems.append(f'control failed: {k}')
    # I-9: a science field of a recheck cell changed -> recheck mismatch (same pure regeneration)
    n0 = sa.cell_name(3, 'rect', 0)
    c0 = copy.deepcopy(sa.read_data(n0))
    bp = c0['classes'][sorted(c0['classes'])[0]]['best_path']
    c0['full_checks'][bp]['window']['d_win']['X']['value'] += 1
    if not sa.recheck_problems(n0, c0, sa.read_data(sa.best_name(3, 'rect', 0)), regen[n0]):
        problems.append('I-9 recheck science change not rejected')
    lap('semantic_forgeries')
    # file-level tampering on a copy of the inventory
    d1 = tmp_path / 'inv'
    shutil.copytree(sa.STAGE1_DIR, d1)
    (d1 / 'stray.json').write_text('{}')
    if sa.verify(d1).ok:
        problems.append('extra file not rejected')
    lap('verify_extra_file')
    (d1 / 'stray.json').unlink()
    (d1 / sa.FIXTURES_NAME).unlink()
    if sa.verify(d1).ok:
        problems.append('missing file not rejected')
    lap('verify_missing_file')
    d2 = tmp_path / 'inv2'
    shutil.copytree(sa.STAGE1_DIR, d2)
    man = sa.p1.read_artifact(d2 / sa.MANIFEST_NAME)
    man['status_lines']['full_goal_complete'] = 'true'
    sa.p1.write_artifact(d2 / sa.MANIFEST_NAME, man)
    if sa.verify(d2).ok:
        problems.append('changed status lines not rejected')
    lap('verify_status_lines')
    # I-8: a d3 best file deleted from a copy
    d3 = tmp_path / 'inv3'
    shutil.copytree(sa.STAGE1_DIR, d3)
    (d3 / sa.best_name(3, 'rect', 0)).unlink()
    rep8 = sa.verify(d3)
    if rep8.ok or not any('without its best artifact' in p for p in rep8.problems):
        problems.append('I-8 deleted best not rejected')
    lap('verify_best_deleted')
    # the superseded impl-01 inventory is unchanged: every file matches its own impl-01 manifest sha256
    old = sa.p1.read_artifact(sa.SUPERSEDED_DIR / sa.MANIFEST_NAME)
    for e in old['entries']:
        if e.get('present') and sa.p1.sha256_file(sa.SUPERSEDED_DIR / e['name']) != e['sha256']:
            problems.append(f'packing_stage1/{e["name"]} modified')
    if not pa.verify(recheck=False).ok:
        problems.append('Stage-0 inventory no longer verifies')
    lap('superseded_and_stage0')
    _record({'stage1_artifact_verify_mismatch_count': len(problems)})
    if os.environ.get('COLLAB_METRICS_FILE'):
        try:
            facts = doc_facts()
        except Exception as e:  # recorded only; never part of the metric
            facts = {'error': repr(e)}
        Path(os.environ['COLLAB_METRICS_FILE']).with_name('stage1_artifact_problems.json').write_text(
            json.dumps({'problems': problems, 'verify_problems': rep.problems, 'seconds': seconds,
                        'verify_seconds': rep.details.get('seconds'), 'evidence_controls': ev,
                        'doc_facts': facts}, indent=1, default=str) + '\n')
    assert not problems, problems
