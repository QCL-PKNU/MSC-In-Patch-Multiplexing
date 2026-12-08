"""Acceptance for the Stage-0 common-interface gate (plan-10 R4–R7; metric
``common_interface_gate_mismatch_count``, shots=4, seed=0, asserted exactly 0).

Every gate / candidate / protection / negatives artifact is regenerated from the
current sources and compared with the recorded content; certificates, witnesses
and F_S evidence are re-checked independently (stim has_flow, witness validity,
GF(2) coefficients + signed has_flow membership, auxiliary TableauSimulator
expectations).  On the regenerated data the test then checks the S_sync labels
(alternative = user-approved comparison investigation only) and the presence of the
literal-formula comparison for 9 sizes x 2 directions and the BR candidates, the
S=<Z1> logical-Z0 F_S forgery (passes the tableau check alone, rejected by (a)/(b)),
the fixed expectations: n <= 16 exhaustive == BFS == stim distances (base codes and,
with codes rebuilt from the current source, every S_sync / literal-schedule /
candidate step: graphlike precondition, re-verified witness, BFS == Stim, n <= 16
exhaustive == BFS; two tampered intermediate-step rows must be rejected), G3
positive/negative fixtures, the operator slot-swap probe (dX=1), XZ-flip
identity, odd x odd common pair, H1 map, G5 checks (1)-(4) and no logical record
in any detector, the three G5 negatives, the R7 fixtures (SC/TC, declaration
independence, signature) and REQUIRED_ANALYSES completeness.  Scientific
candidate values (validity, distances, protection, certification) are not
pass conditions; tool_error / not_run / missing analyses are.
"""

import collections
import json
import os
from pathlib import Path

from cultiv import _packing_artifacts as pa
from cultiv._construction import _common_interface as ci

METRIC_SHOTS = 4
METRIC_SEED = 0
_METRICS = collections.Counter()


def _record_metrics(values: dict[str, float]) -> None:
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


def _report(data) -> None:
    path = os.environ.get('COLLAB_METRICS_FILE')
    if path:
        Path(path).with_name('common_interface_gate_report.json').write_text(json.dumps(data, indent=1, default=str) + '\n')


CI_NAMES = ([pa.gate_name(s) for s in ci.GATE_SIZES] + [pa.candidates_name(s) for s in ci.CANDIDATE_SIZES]
            + [pa.protection_name(s) for s in ci.PROTECTION_SIZES] + [pa.NEGATIVES_NAME])


def _schedule_label_problems(rec: dict, label_key: str) -> list[str]:
    """Alternative S_sync labelled as the user-approved comparison investigation; literal comparison present."""
    out = []
    if rec.get(label_key) != ci.SCHEDULE_LABEL or rec.get('user_scope') != ci.SCHEDULE_USER_SCOPE:
        out.append(f'schedule label/user scope missing ({rec.get(label_key)}, {rec.get("user_scope")})')
    cmp = rec.get('literal_formula_comparison')
    if not isinstance(cmp, dict) or cmp.get('classification') not in ci.LITERAL_CLASSES:
        out.append('literal_formula_comparison missing or unclassified')
    elif cmp['classification'] in ('identical', 'literal_valid_but_different') and \
            'channel_validity' not in cmp.get('literal_channel', {}):
        out.append('literal schedule valid but its channel was not analysed')
    return out


def _comparison_summary(cmp: dict) -> dict:
    sides = {s: [v['delta'], v['K_literal'], v['literal_cuts'], v['literal_cuts_fit_run_rule'], v['alt_positions'],
                 v['K_alt']] for s, v in cmp['sides'].items() if v['changes']}
    chan = lambda c: {k: c.get(k) for k in ('channel_validity', 'logical_map', 'min_dX', 'min_dZ')} | {
        'steps': [(r['t'], r['k'], r.get('tiles_added'), r.get('dX'), r.get('dZ')) for r in c.get('steps', [])]}
    return {'classification': cmp['classification'], 'T_literal': cmp['T_literal'], 'T_alt': cmp['T_alt'],
            'sides[delta,K_lit,cuts_lit,fit,alt_pos,K_alt]': sides, 'alt': chan(cmp['alt_channel']),
            'literal': chan(cmp['literal_channel']) if 'channel_validity' in cmp['literal_channel']
            else cmp['literal_channel']}


def _oracle_row_problems(where: str, lt: str, d: dict, code) -> list[str]:
    """Required cross-checks of one X/Z distance row of a commuting k=1 code (R4 / R5(a)):
    graphlike precondition, independently re-verified witness, BFS == Stim and, for n <= 16,
    exhaustive enumeration == BFS.  A non-graphlike code may only be exact by exhaustive enumeration,
    otherwise it must be an upper bound with reason and evidence."""
    out = []
    n = len(code.data)
    if not isinstance(d, dict):
        return [f'{where} d{lt}: no distance row']
    status, method, value = d.get('status'), d.get('method'), d.get('value')
    if status == 'exact' and method == 'graphlike_bfs_shortest_odd_cycle':
        if d.get('graphlike') is not True:
            out.append(f'{where} d{lt}: BFS value without the graphlike precondition')
        ver = ci.verify_logical_witness(code, lt, [ci.qk(q) for q in d.get('witness') or []])
        if not (d.get('witness_verified') and ver['ok'] and ver['weight'] == value):
            out.append(f'{where} d{lt}: witness does not re-verify as a logical of weight {value} ({ver})')
        if d.get('stim_graphlike') != value:
            out.append(f'{where} d{lt}: Stim graphlike {d.get("stim_graphlike")} != BFS {value}')
        if n <= ci.BRUTE_FORCE_MAX_N and d.get('brute_force') != value:
            out.append(f'{where} d{lt}: exhaustive {d.get("brute_force")} != BFS {value}')
    elif status == 'exact' and method == 'brute_force':
        if d.get('graphlike') is not False or n > ci.BRUTE_FORCE_MAX_N or d.get('brute_force') != value:
            out.append(f'{where} d{lt}: exhaustive-only exact value inconsistent ({d.get("graphlike")}, n={n})')
    elif status == 'upper_bound_only':
        if d.get('graphlike') is not False or d.get('reason') not in ci.ALLOWED_UNKNOWN_REASONS or not d.get('evidence'):
            out.append(f'{where} d{lt}: bounded value without non-graphlike evidence')
    else:
        out.append(f'{where} d{lt}: unexpected distance status {status!r} for a commuting k=1 code')
    return out


def _step_rows_problems(where: str, codes: list, checks: list, rows: list) -> list[str]:
    """rows[i] = {'X': row, 'Z': row} or 'not_applicable'; codes rebuilt from the current source."""
    out = []
    if len(codes) != len(rows) or len(codes) != len(checks):
        return [f'{where}: {len(rows)} recorded step rows for {len(codes)} step codes']
    for i, (code, ch, row) in enumerate(zip(codes, checks, rows)):
        fresh = ci.code_check(code)
        if fresh['valid_k1'] != ch:
            out.append(f'{where} t={i}: recorded commuting-k=1 flag {ch} != recomputed {fresh["valid_k1"]}')
        if not fresh['valid_k1']:
            if row != 'not_applicable':
                out.append(f'{where} t={i}: distance recorded for a code that is not commuting k=1')
            continue
        for lt in 'XZ':
            out += _oracle_row_problems(f'{where} t={i}', lt, row[lt] if isinstance(row, dict) else None, code)
    return out


_SCHED_DIR = {'BR_c1': ('exchanged', 'standard'), 'BR_fwd': ('standard', 'exchanged')}


def _literal_steps_problems(where: str, cmp: dict, w: int, h: int, frm: str, to: str,
                            alt_steps: list | None) -> list[str]:
    """Rebuild the literal-schedule step codes from the recorded cuts; recompute their distances with every
    oracle and compare with the recorded per-step k / dX / dZ (alternative steps: compared with alt_steps)."""
    out = []
    sched = ci.s_sync(w, h, 'A', frm, to)
    rows = cmp['alt_channel']['steps']
    if alt_steps is not None:
        for r, a in zip(rows, alt_steps):
            dx = a['distances']['X'].get('value') if isinstance(a['distances'], dict) else None
            dz = a['distances']['Z'].get('value') if isinstance(a['distances'], dict) else None
            if (r['k'], r.get('dX'), r.get('dZ')) != (a['check']['k'], dx, dz):
                out.append(f'{where} alternative t={r["t"]}: comparison row differs from the schedule step')
    if cmp['classification'] not in ('identical', 'literal_valid_but_different'):
        return out
    u0, u1, v0, v1 = sched['rect']
    slots = ci.side_slots(u0, u1, v0, v1)
    codes = [ci.rect_code(u0, u1, v0, v1, 'A', boundary=ci._boundary_spec(sched['plan'], slots, st['cuts']))
             for st in cmp['literal_steps']]
    rec_rows = cmp['literal_channel']['steps']
    if len(rec_rows) != len(codes):
        return out + [f'{where} literal: {len(rec_rows)} step rows for {len(codes)} codes']
    for code, r in zip(codes, rec_rows):
        ch = ci.code_check(code)
        if ch['k'] != r['k']:
            out.append(f'{where} literal t={r["t"]}: k {r["k"]} != recomputed {ch["k"]}')
        if ch['valid_k1']:
            fresh = ci.code_distances(code)
            for lt in 'XZ':
                out += _oracle_row_problems(f'{where} literal t={r["t"]}', lt, fresh[lt], code)
            if (r.get('dX'), r.get('dZ')) != (fresh['X'].get('value'), fresh['Z'].get('value')):
                out.append(f'{where} literal t={r["t"]}: recorded distances differ from the recomputation')
    return out


def _gate_step_problems(rec: dict) -> list[str]:
    out = []
    for name, s in rec['s_sync'].items():
        frm, to = _SCHED_DIR[name]
        codes = ci.s_sync_codes(ci.s_sync(rec['W'], rec['H'], 'A', frm, to))
        out += _step_rows_problems(f'S_sync {name}', codes, [st['check']['valid_k1'] for st in s['steps']],
                                   [st['distances'] for st in s['steps']])
        out += _literal_steps_problems(f'S_sync {name}', s['literal_formula_comparison'], rec['W'], rec['H'],
                                       frm, to, s['steps'])
    return out


def _candidate_step_problems(rec: dict) -> list[str]:
    name, size = rec['channel'], rec['size']
    codes = ci.candidate_channel(size, name)['codes']
    checks = [c['valid_k1'] for c in rec['code_checks']]
    rows = [{'X': r['dX'], 'Z': r['dZ']} if 'dX' in r else 'not_applicable' for r in rec['step_distances']]
    out = _step_rows_problems(name, codes, checks, rows)
    if name in _SCHED_DIR:
        w, h = ci.GATE_SIZES[size]
        out += _literal_steps_problems(name, rec['literal_formula_comparison'], w, h, *_SCHED_DIR[name], None)
    return out


def _oracle_tamper_negatives(gates: dict) -> dict:
    """An intermediate S_sync step whose recorded oracle values disagree must be rejected by the checks above."""
    picks = {}
    for size, rec in gates.items():
        for name, s in rec['s_sync'].items():
            for st in s['steps'][1:-1]:
                if not isinstance(st['distances'], dict):
                    continue
                key = 'brute' if rec['n'] <= ci.BRUTE_FORCE_MAX_N else 'stim'
                picks.setdefault(key, (size, name, st))
    out = {}
    for key, field in (('brute', 'brute_force'), ('stim', 'stim_graphlike')):
        if key not in picks:
            out[key] = {'rejected': False, 'note': 'no intermediate step available'}
            continue
        size, name, st = picks[key]
        frm, to = _SCHED_DIR[name]
        code = ci.s_sync_codes(ci.s_sync(*ci.GATE_SIZES[size], 'A', frm, to))[st['t']]
        row = json.loads(json.dumps(st['distances']['X']))
        row[field] = (row.get(field) or 0) + 1
        found = _oracle_row_problems(f'tamper {size} {name} t={st["t"]}', 'X', row, code)
        out[key] = {'step': [size, name, st['t']], 'field': field, 'rejected': bool(found), 'problems': found}
    return out


def _gate_expectations(rec: dict) -> list[str]:
    out = []
    w, h, n = rec['W'], rec['H'], rec['n']
    for label, crow in rec['codes'].items():
        col, sides = label.split('/')
        if not crow['check']['valid_k1']:
            out.append(f'{label}: not a commuting k=1 code')
            continue
        want = {'X': h, 'Z': w} if sides == 'standard' else {'X': w, 'Z': h}
        for t in 'XZ':
            d = crow['distances'][t]
            if d['status'] != 'exact' or d['value'] != want[t] or d['stim_graphlike'] != d['value']:
                out.append(f'{label} d{t}: {d.get("status")} {d.get("value")} stim {d.get("stim_graphlike")} want {want[t]}')
            if n <= ci.BRUTE_FORCE_MAX_N and d.get('brute_force') != d['value']:
                out.append(f'{label} d{t}: exhaustive {d.get("brute_force")} != BFS {d["value"]}')
            if not d.get('witness_verified'):
                out.append(f'{label} d{t}: witness not verified')
    if not rec['make_surface_code_equivalence']['equal']:
        out.append('(A, standard) differs from make_surface_code')
    if not rec['xz_flip_identity']['B_exchanged_equals_xzflip_A_standard']:
        out.append('(B, exchanged) != XZ-flip(A, standard)')
    cp = rec['common_pair']
    if cp['odd_by_odd'] and not cp['common_logical_pair']:
        out.append('odd x odd common pair oracle failed')
    for name, s in rec['s_sync'].items():
        if not (s['endpoint_from_equal'] and s['endpoint_to_equal'] and s['within_region']):
            out.append(f'S_sync {name}: endpoint or region check failed')
        out += [f'S_sync {name}: {p}' for p in _schedule_label_problems(s, 'schedule_label')]
    if set(rec['s_sync']) != {'BR_c1', 'BR_fwd'}:
        out.append(f's_sync directions {sorted(rec["s_sync"])} != BR_c1, BR_fwd')
    if not rec['h1_map']['reproduced']:
        out.append('H1 map not reproduced')
    return out


def _candidate_expectations(rec: dict) -> list[str]:
    out = []
    name = rec['channel']
    if rec['channel_validity'] == 'valid':
        for k, c in rec['certificate']['certificates'].items():
            if not c['has_flow'] or c['has_flow_sign_flipped']:
                out.append(f'{name}: certificate {k} stim has_flow check failed')
            if k != 'Y' and not c['replay_matches_signed_output']:
                out.append(f'{name}: certificate {k} ordered replay differs')
    if name == 'H1':
        if rec['transfer_certification'] != 'certified' or rec['certificate']['logical_map'] != {'X': 'Z', 'Z': 'X', 'Y': '-Y'}:
            out.append('H1: expected F_U certified with map X->Z, Z->X, Y->-Y')
    else:
        if rec['transfer_certification'] != 'out_of_scope' or \
                'code_changing_measurement_not_certified' not in rec['transfer']['reasons']:
            out.append(f'{name}: code-switching measurements must be out_of_scope')
    if not ci.declaration_consistent(rec['declared'], rec['derived']):
        out.append(f'{name}: declared footprint differs from derived')
    if name.startswith('BR_'):
        out += [f'{name}: {p}' for p in _schedule_label_problems(rec, 'schedule')]
    return out


def _protection_expectations(rec: dict) -> list[str]:
    out = []
    if rec['channel_validity'] != 'valid':
        if rec['protection_comparison'] != 'not_applicable':
            out.append(f'{rec["channel"]}: invalid channel must be not_applicable')
        return out
    degraded = False
    for basis, row in rec['bases'].items():
        chk = row['checks']
        for k in ('check1_noiseless_determinism', 'check2_logical_injection', 'check3_syndrome_injection',
                  'check4_baseline'):
            if not chk[k]['ok']:
                out.append(f'{rec["channel"]} {basis}: {k} failed')
        logical = {chk['r_in'], chk['r_out']}
        if any(logical & set(d) for d in chk['detector_records']):
            out.append(f'{rec["channel"]} {basis}: logical record inside a detector')
        if not {chk['r_in'], chk['r_out']} <= set(chk['observable_records']):
            out.append(f'{rec["channel"]} {basis}: observable lacks r_in/r_out')
        s = row['search']
        if s['status'] == 'found_verified':
            if not ci.verify_g5_witness(ci.candidate_channel(rec['_size'], rec['channel']), rec['_cert'], basis,
                                        ci.pk(s['witness'])):
                out.append(f'{rec["channel"]} {basis}: transition witness fails re-verification')
            degraded |= s['weight'] < row['static_distance_from']
        elif s['status'] != 'unknown_within_limits' or s.get('reason') not in ci.ALLOWED_UNKNOWN_REASONS:
            out.append(f'{rec["channel"]} {basis}: search status {s["status"]}')
    want = 'degraded' if degraded else 'not_determined_within_limits'
    if rec['protection_comparison'] != want:
        out.append(f'{rec["channel"]}: comparison {rec["protection_comparison"]} != rule {want}')
    return out


def test_common_interface_gate():
    problems: list[str] = []
    report: dict = {}
    fmt = pa.verify(recheck=False)
    problems += [p for p in fmt.problems if any(p.startswith(n) for n in CI_NAMES)
                 or ('required analysis' in p and 'geometry' not in p)
                 or 'fingerprint differs' in p and 'manifest' in p]
    stored = {}
    gates: dict = {}
    for name in CI_NAMES:
        path = pa.PACKING_DIR / name
        if not path.exists():
            problems.append(f'{name}: missing (run the generators)')
            continue
        payload = pa.p1.read_artifact(path)
        stored[name] = payload
        regen = pa.regenerate(name)
        diff = pa._first_diff(payload['data'], regen)
        if diff:
            problems.append(f'{name}: recorded content differs from regeneration at {diff}')
        problems += [f'{name}: {p}' for p in pa.independent_problems(name, payload)]
        for rec in regen['records']:
            key = rec['key']
            if rec['execution_status'] != 'completed':
                problems.append(f'{key}: execution_status {rec["execution_status"]}')
                continue
            if key.startswith('gate/'):
                problems += [f'{key}: {p}' for p in _gate_expectations(rec)]
                problems += [f'{key}: {p}' for p in _gate_step_problems(rec)]
                gates[rec['size']] = rec
                report[key] = {name: _comparison_summary(s['literal_formula_comparison'])
                               for name, s in rec['s_sync'].items()}
            elif key.startswith('candidates/'):
                problems += [f'{key}: {p}' for p in _candidate_expectations(rec)]
                problems += [f'{key}: {p}' for p in _candidate_step_problems(rec)]
                report[key] = {k: rec.get(k) for k in ('channel_validity', 'distance_status', 'min_dX', 'min_dZ',
                                                       'spatial_confinement', 'transfer_certification',
                                                       'legacy_plan09_ffix')}
                report[key]['logical_map'] = rec['certificate']['logical_map']
            elif key.startswith('protection/'):
                size = key.split('/')[1]
                chan = ci.candidate_channel(size, rec['channel'])
                cert = ci.channel_certificate(chan['codes'][0], chan['stages'], chan['codes'][-1])
                cert.pop('_tracker')
                problems += [f'{key}: {p}' for p in _protection_expectations(dict(rec, _size=size, _cert=cert))]
                report[key] = {'validity': rec['channel_validity'], 'comparison': rec['protection_comparison'],
                               'bases': {b: {'search': r['search'].get('status'), 'weight': r['search'].get('weight'),
                                             'static_from': r['static_distance_from'],
                                             'graphlike': r['transition_graphlike_shortest']}
                                         for b, r in rec.get('bases', {}).items()}}
            elif key == 'negatives/g3':
                problems += [f'{key}: {k} failed' for k, v in rec['g3'].items() if not v['pass']]
            elif key == 'negatives/slot_swap_probe':
                if not rec['probe']['reproduces_operator_probe']:
                    problems.append(f'{key}: operator probe (3,3)/(1,3)/(3,3) not reproduced')
            elif key == 'negatives/r7':
                r7 = rec['r7']
                problems += [f'{key}: {k} {v["spatial_confinement"]}/{v["transfer_certification"]} {v["reasons"]}'
                             for k, v in r7['fixtures'].items() if not v['matches_expectation']]
                if not r7['signature_has_no_declaration_parameters']:
                    problems.append(f'{key}: judge_transfer accepts declaration parameters')
                fg = r7.get('fs_forgery_negative') or {}
                if not (fg.get('tableau_alone_passes') and fg.get('rejected_by_gf2') and fg.get('rejected_by_has_flow')
                        and fg.get('verifier_rejects') and fg.get('genuine_family') is None):
                    problems.append(f'{key}: S=<Z1> logical-Z0 F_S forgery not rejected by (a)/(b) '
                                    f'(or the auxiliary tableau check did not pass it): {fg.get("checks")}')
                report['fs_forgery_negative'] = {k: fg.get(k) for k in (
                    'tableau_alone_passes', 'rejected_by_gf2', 'rejected_by_has_flow', 'verifier_rejects', 'problems')}
                report['r7'] = {k: [v['spatial_confinement'], v['transfer_certification'], v['reasons'],
                                    v['declaration_consistent'], v['legacy_plan09_ffix']]
                                for k, v in r7['fixtures'].items()}
            elif key == 'negatives/g5':
                g5 = rec['g5']
                if not (g5['genuine_passes'] and g5['all_rejected']):
                    problems.append(f'{key}: G5 negatives not all rejected: {g5}')
    tamper = _oracle_tamper_negatives(gates)
    report['intermediate_oracle_tamper_negatives'] = tamper
    problems += [f'intermediate-step oracle tamper ({k}) not rejected: {v}' for k, v in tamper.items()
                 if not v['rejected']]
    keys = {r['key'] for p in stored.values() for r in p['data']['records']}
    for k in ci.required_analyses():
        if k not in keys:
            problems.append(f'required analysis missing: {k}')
    if not ci.judge_transfer_signature_ok():
        problems.append('judge_transfer signature takes declarations')
    mismatches = len(problems)
    report['problems'] = problems
    _report(report)
    _record_metrics({'common_interface_gate_mismatch_count': mismatches})
    print(f'[common-interface gate] mismatches={mismatches} first={problems[:5]}')
    assert isinstance(mismatches, int) and mismatches >= 0
    observed = mismatches
    assert observed == 0
