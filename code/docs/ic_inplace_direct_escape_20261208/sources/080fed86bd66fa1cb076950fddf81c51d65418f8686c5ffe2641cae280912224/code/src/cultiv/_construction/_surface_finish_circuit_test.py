"""Acceptance of the actual-schedule circuit tools (plan-26 R5; metric ``surface_finish_circuit_tool_mismatch_count``,
shots=4, seed=0, asserted exactly 0).

Fixtures: layer scheduler (conflict-free six-layer rounds that the existing noise model accepts, ideal
measure / prepare flows, the idle-chunk CX order), an independent ``gen.Chunk.verify`` of a scheduled round
(a wrong flow is rejected), production stream without any terminal MPP / harness record, the three
boundaries (B_prep, B_conv, merge) with TimeMaps, the TimeMap fixtures (phase != 0 continuity across
B_prep, cumulative wait after failed attempts, restarted / rounded memories rejected), the six negatives,
the witness-transfer fixtures, the gen round trip, and -- for every stored cell circuit artifact -- the
production counts (no terminal MPP, no harness record, no layer conflict, noise applied, round trip),
boundaries, the preparation-mask judgement derivation, the decoder audit presence, the injection table
and the P3 table.  Signed Y: the representation-invariant reconciliation fixtures (y1) equivalent
representation passes, (y2) actual logical sign flip fails, (y3) non-deterministic Delta fails, (y4) one
record flipped fails, (y5) a holds_or_opposite forgery is rejected, (y6) a tampered reference relation is
detected, plus a full branch enumeration of the toy; every stored cell has status 'consistent'.
Evaluation-chain normalisation fallback: an exchanged target without a constructed ROT is 'unnormalised'
(never 'identity'), not normalised and incomplete with its reason; a no-seam phase is never counted as
evaluated; no stored exchanged cell carries rid 'identity'.
"""

import collections
import json
import os
from pathlib import Path

from cultiv._construction import _common_interface as ci
from cultiv._construction import _surface_finish_circuit as sfc

METRIC_SHOTS = 4
METRIC_SEED = 0
_METRICS = collections.Counter()


def _record(name: str, problems: list, report: dict) -> None:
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
        p.with_name('surface_finish_circuit_report.json').write_text(json.dumps({'problems': problems, **report}, indent=1, default=str) + '\n')
    assert not problems, problems[:10]


def test_circuit_tools():
    probs: list[str] = []
    rep: dict = {}
    sch = sfc.toy_schedule_checks()
    rep['schedule'] = sch
    if not sch['ok']:
        probs.append(f'layer scheduler fixtures: {sch}')
    for size in (3, 5):
        cv = sfc.chunk_verify_stage(ci.rect_code(0, size - 1, 0, size - 1, 'A', 'standard'))
        rep[f'chunk_verify_{size}x{size}'] = cv
        if not cv['ok']:
            probs.append(f'gen.Chunk.verify of the scheduled {size}x{size} round: {cv}')
    prod = sfc.toy_production_stream(prefix_layers=14)
    rep['toy_production'] = {k: prod[k] for k in ('terminal_mpp_count', 'harness_records', 'layer_conflicts', 'boundaries', 'segments')}
    if prod['terminal_mpp_count'] != 0 or prod['harness_records'] != 0 or prod['layer_conflicts'] != 0:
        probs.append('toy production stream carries a terminal MPP / harness record / layer conflict')
    for b in ('B_prep', 'merge', 'end'):
        if b not in prod['boundaries'] or prod['boundaries'][b].get('time_map') is None:
            probs.append(f'boundary {b} missing or without a TimeMap')
    try:
        prod['circuit'].without_noise().detector_error_model(allow_gauge_detectors=False)
    except ValueError as ex:
        probs.append(f'toy production DEM not deterministic: {str(ex)[:100]}')
    rep['roundtrip'] = sfc.stream_roundtrip_ok(prod['stream'], prod['coords'])
    if not rep['roundtrip']:
        probs.append('gen round trip of the toy production stream failed')
    tm = sfc.timemap_fixtures()
    rep['timemap'] = tm
    if not tm['ok']:
        probs.append(f'TimeMap fixtures: {tm}')
    neg = sfc.circuit_negative_fixtures()
    rep['negatives'] = neg
    if not neg['ok']:
        probs.append(f'circuit negatives: {neg}')
    tf = sfc.transfer_fixtures()
    rep['transfer'] = tf
    if not tf['ok']:
        probs.append(f'witness transfer fixtures: {tf}')
    # D1 regression: deliberate injections survive noise stripping; the old 'fixed' tag gave zero response
    inj = sfc.injection_strip_regression()
    rep['injection_strip_regression'] = inj
    if not inj['ok']:
        probs.append(f'injection stripping regression: {inj}')
    # independent injection expectation rule (hand cases)
    rule = {('single', 'Y', 'X', False, False): 'detectors', ('logical', 'Y', 'X', False, False): 'observable_only',
            ('logical', 'Y', 'Z', False, False): 'observable_only', ('logical', 'ZZ', 'X', False, True): 'silent',
            ('logical', 'ZZ', 'X', True, True): 'observable_only', ('logical', 'ZZ', 'Z', True, False): 'silent'}
    bad_rule = [k for k, v in rule.items() if sfc.expected_injection_response(k[0], k[1], k[2], after_merge=k[3], anticommutes_zz=k[4]) != v]
    if bad_rule:
        probs.append(f'injection expectation rule: {bad_rule}')
    # P3 labelling fixtures
    p3f = sfc.p3_fixtures()
    rep['p3_fixtures'] = p3f
    if not p3f['ok']:
        probs.append(f'P3 fixtures: {p3f}')
    # representation-invariant signed Y reconciliation: (y1)-(y6) and the branch-enumeration cross-check
    yf = sfc.y_reconciliation_fixtures()
    rep['y_reconciliation_fixtures'] = yf
    for k in ('y1_equivalent_representation', 'y2_actual_sign_flip', 'y3_nondeterministic_delta', 'y4_record_flip',
              'y5_holds_or_opposite_forgery', 'y6_reference_tamper', 'branch_cross_check', 'hand_reference'):
        if not yf['rows'].get(k, {}).get('ok'):
            probs.append(f'Y reconciliation fixture {k}: {yf["rows"].get(k)}')
    # evaluation-chain normalisation fallback (R5): a synthetic exchanged 3x3 target whose every ROT workspace
    # is occupied has no constructed ROT -> 'unnormalised' (never 'identity'), not normalised, incomplete with
    # reasons; the same target without occupancy gets a constructed ROT; a standard winner is the identity
    tgt = ci.rect_code(0, 2, 0, 2, 'A', 'exchanged', name='T_exchanged_toy')
    everything = {(u, v) for u in range(-12, 15) for v in range(-12, 15)}
    fb = {'blocked': sfc.evaluation_normalisation(1, tgt, everything), 'free': sfc.evaluation_normalisation(1, tgt, ()),
          'standard': sfc.evaluation_normalisation(0, ci.rect_code(0, 2, 0, 2, 'A', 'standard'), everything)}
    six = {str(p): {'phase': p, 'status': 'evaluated', 'n_wait': 0, 'timeline': []} for p in range(6)}
    blocked_chain = {'rid': fb['blocked'][0], 'normalisation_status': fb['blocked'][1]}
    comp_blocked = sfc.chain_completeness(1, blocked_chain, {'rows': six})
    comp_free = sfc.chain_completeness(1, {'rid': fb['free'][0]}, {'rows': six})
    comp_exch_identity = sfc.chain_completeness(1, {'rid': 'identity'}, {'rows': six})
    no_seam = dict(six, **{'2': {'phase': 2, 'status': 'no_seam'}})
    comp_no_seam = sfc.chain_completeness(0, {'rid': 'identity'}, {'rows': no_seam})
    rep['normalisation_fallback'] = {'choices': fb, 'blocked': comp_blocked, 'free': comp_free, 'exchanged_identity': comp_exch_identity,
                                     'standard_no_seam': comp_no_seam}
    if fb['blocked'] != (sfc.UNNORMALISED, sfc.MISSING_ROT):
        probs.append(f'fallback: exchanged target without a constructed ROT labelled {fb["blocked"]}')
    if comp_blocked['chain_normalised'] or comp_blocked['comparison_complete'] or not any(sfc.MISSING_ROT in r for r in comp_blocked['incomplete_reasons']):
        probs.append(f'fallback: unnormalised chain counted as normalised / complete or without its reason: {comp_blocked}')
    if fb['free'][1] != 'constructed_rot' or fb['free'][0] in ('identity', sfc.UNNORMALISED) or not comp_free['comparison_complete']:
        probs.append(f'fallback: constructed ROT not selected / not complete: {fb["free"]} {comp_free}')
    if fb['standard'] != ('identity', 'standard_identity'):
        probs.append(f'fallback: standard winner not the identity: {fb["standard"]}')
    if comp_exch_identity['chain_normalised'] or comp_exch_identity['comparison_complete']:
        probs.append('fallback: an exchanged identity chain counted as normalised')
    if comp_no_seam['comparison_complete'] or comp_no_seam['phases_evaluated'] != 5:
        probs.append(f'fallback: a no_seam phase counted as evaluated: {comp_no_seam}')
    # stored cell circuit artifacts
    rows = {}
    try:
        from cultiv import _surface_finish_artifacts as sfa
        for d, c in sfa.CELLS:
            key = f'd{d}/c{c}'
            path = sfa.SF_DIR / sfa.circuit_name(d, c)
            if not path.exists():
                probs.append(f'{key}: circuit artifact missing')
                continue
            data = sfa.read_data(sfa.circuit_name(d, c))
            pcount = data.get('production', {})
            row = {'terminal_mpp': pcount.get('terminal_mpp_count'), 'harness_records': pcount.get('harness_records'),
                   'conflicts': pcount.get('layer_conflicts'), 'noise_applied': pcount.get('noise_applied'),
                   'roundtrip': pcount.get('roundtrip_ok'), 'interface_built': data.get('interface_built'),
                   'chain_status': data.get('chain_status'), 'harness_dem_deterministic': data.get('harness', {}).get('dem_deterministic'),
                   'noiseless_zero': data.get('harness', {}).get('noiseless_zero'),
                   'injection_ok': data.get('injection_table', {}).get('ok'),
                   'injection_unexpected': {k: v for k, v in data.get('injection_table', {}).get('rows', {}).items() if not v.get('as_expected')},
                   'injection_harnesses': {k: {kk: vv for kk, vv in v.items() if kk != 'harness'} if isinstance(v, dict) else v
                                           for k, v in data.get('injection_table', {}).get('harnesses', {}).items()},
                   'p3': data.get('p3_table', {}).get('shortest_graphlike')}
            rows[key] = row
            from cultiv import _packed_contract as pc
            chain = data.get('chain') or {}
            row['normalisation'] = {'rid': chain.get('rid'), 'status': chain.get('normalisation_status'),
                                    'chain_normalised': data.get('chain_normalised'), 'comparison_complete': data.get('comparison_complete'),
                                    'incomplete_reasons': data.get('incomplete_reasons')}
            if pc.corner_type(c)[1] != 'standard' and chain.get('rid') == 'identity':
                probs.append(f'{key}: exchanged winner stored with an identity normalisation')
            comp = sfc.chain_completeness(c, chain, data.get('c_full_diagnostics'))
            if any(data.get(k) != comp[k] for k in ('chain_normalised', 'phases_evaluated', 'comparison_complete')):
                probs.append(f'{key}: stored completeness fields differ from their derivation {comp}')
            if pcount.get('terminal_mpp_count') != 0 or pcount.get('harness_records') != 0 or pcount.get('layer_conflicts') != 0:
                probs.append(f'{key}: production stream terminal MPP / harness records / conflicts')
            if not pcount.get('noise_applied') or not pcount.get('roundtrip_ok'):
                probs.append(f'{key}: noise application / round trip')
            for b in ('B_prep', 'B_conv', 'end'):
                if b not in pcount.get('boundaries', {}) or pcount['boundaries'][b].get('time_map') is None:
                    probs.append(f'{key}: boundary {b} missing')
            if not data.get('harness', {}).get('dem_deterministic') or not data.get('harness', {}).get('noiseless_zero'):
                probs.append(f'{key}: decoder reference circuit not deterministic / noiseless events')
            pm = data.get('preparation_mask_contract', {})
            row['preparation'] = {'A': pm.get('judgement_A', {}).get('counts'), 'B1': pm.get('B1'),
                                  'B1_problems': pm.get('B1_alignment', {}).get('problems'), 'B2': pm.get('B2'), 'B2_detail': pm.get('B2_detail'),
                                  'B3': pm.get('B3'), 'B4': pm.get('B4'), 'B4_differences': pm.get('B4_detail', {}).get('differences'),
                                  'policy_adopted_cell': pm.get('policy_adopted_cell')}
            derived = bool(pm.get('all_operational') and pm.get('B1') and pm.get('B2') and pm.get('B3') and pm.get('B4'))
            if pm.get('policy_adopted_cell') != derived:
                probs.append(f'{key}: policy_adopted_cell differs from its derivation')
            if pm.get('replacement_candidates') and pm.get('policy_adopted_cell'):
                probs.append(f'{key}: (r) candidates present but policy adopted')
            if 'decoder_audit' not in data or 'injection_table' not in data or 'p3_table' not in data:
                probs.append(f'{key}: decoder audit / injection table / P3 table missing')
            if not data.get('injection_table', {}).get('ok'):
                probs.append(f'{key}: injection table responses differ from the expectations')
            if not data.get('timeline_check', {}).get('ok'):
                probs.append(f'{key}: production event timeline differs from the timeline model')
            gc = data.get('gate_choi', {})
            flows = gc.get('certificate', {}).get('flows', {})
            row['gate_choi'] = {k: v.get('status') for k, v in flows.items()}
            for lt in ('X', 'Z', 'Y'):
                f = flows.get(lt, {})
                if not (f.get('holds') and f.get('opposite_sign_fails') and f.get('cross_check_agree')):
                    probs.append(f'{key}: gate-level exact Choi flow {lt} not certified (exact holds, opposite fails, cross-check agrees): {f}')
            if not gc.get('physical_X_gate_negative', {}).get('rejected'):
                probs.append(f'{key}: physical X_out gate not rejected by the exact gate-level certificate')
            p3 = data.get('p3_table', {})
            for src in ('graphlike', 'heuristic'):
                row = p3.get(src, {})
                if row.get('status') == 'upper_bound_reinjected' and not row.get('reinjection', {}).get('verified'):
                    probs.append(f'{key}: P3 {src} labelled upper_bound_reinjected without a verified re-injection')
            ys = data.get('y_sign_reconciliation') or {}
            rows[key]['y_sign'] = {'status': ys.get('status'), 'reasons': ys.get('reasons'), 'R_ref_b': (ys.get('R_ref') or {}).get('b'),
                                   'R_p_b': (ys.get('R_p') or {}).get('b'), 'equivalence': ys.get('equivalence'),
                                   'diagnostic': ys.get('diagnostic')}
            if ys.get('status') != 'consistent' or not sfc.y_verdict_ok(ys) or not data.get('y_sign_ok'):
                probs.append(f"{key}: signed Y reconciliation not consistent: {ys.get('status')} {ys.get('reasons')}")
            if p3.get('p2_counterexample_check') != 'evaluated':
                probs.append(f'{key}: P3 -> P2 consistency (three conditions) not evaluated')
            elif p3.get('p2_counterexamples'):
                probs.append(f'{key}: P3 -> P2 counterexample found (three conditions met): {p3.get("p2_counterexample_rows")}')
    except Exception as ex:  # noqa: BLE001
        probs.append(f'stored circuit artifacts: {type(ex).__name__}: {ex}')
    rep['stored_cells'] = rows
    _record('surface_finish_circuit_tool_mismatch_count', probs, rep)
