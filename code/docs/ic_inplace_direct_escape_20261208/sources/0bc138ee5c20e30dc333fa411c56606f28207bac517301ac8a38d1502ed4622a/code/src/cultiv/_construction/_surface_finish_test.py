"""Acceptance of the surface-finish input contract and certification tools (plan-26 R1, R2, R3; metrics
``surface_finish_input_contract_mismatch_count`` and ``surface_finish_certificate_tool_mismatch_count``,
shots=4, seed=0, asserted exactly 0).

R1: for all eight cells the signed extra generators (b, a, r) recomputed from the sources equal the
stored contract artifact, the opposite sign is rejected, d3 has no extra generator (S_act = S_tile), the
production mapping holds on the connected IC->Escape circuit, H_conv prepares exactly S_act, the connected
path passes the R15 checks (DEM deterministic, noiseless 0, logical injection flips, syndrome detected,
a-offset / dropped record / re-initialisation rejected), the swapped harness is rejected, the type table
matches ``corner_type`` and the three negatives are rejected.
R2/R3: candidate-count formula, search determinism, witness-transfer fixtures (an error undetected in a
segment but detected in the next round neither eliminates the chain nor makes the dimension failed; a
spatial logical error transfers), dimension-status derivation, n1-n4, classification fixtures, three tool
failures, Y sign, branch toy, error response.
"""

import collections
import json
import os
import time
from pathlib import Path

from cultiv import _packed_contract as pc
from cultiv import _surface_finish_artifacts as sfa
from cultiv._construction import _common_interface as ci
from cultiv._construction import _packed_certification as cert
from cultiv._construction import _pheno_window as pw
from cultiv._construction import _surface_finish as sf
from cultiv._construction import _surface_finish_circuit as sfc

METRIC_SHOTS = 4
METRIC_SEED = 0
_METRICS = collections.Counter()


def _record(name: str, problems: list, report: dict, fname: str) -> None:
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
        p.with_name(fname).write_text(json.dumps({'problems': problems, **report}, indent=1, default=str) + '\n')
    assert not problems, problems[:10]


def _gen_digest(sg: dict) -> dict:
    return {'k_tile': sg['k_tile'], 'k_act': sg['k_act'], 'S_act_equals_S_tile': sg['S_act_equals_S_tile'], 'n_extra': sg['n_extra'],
            'generators': [{k: g.get(k) for k in ('pauli', 'input_tile_records', 'body_records', 'b', 'status')} for g in sg['generators']]}


def test_input_contract():
    probs: list[str] = []
    rep: dict = {'cells': {}}
    t0 = time.time()
    stored = None
    try:
        stored = sfa.read_data(sfa.CONTRACT_NAME)
    except Exception as ex:  # noqa: BLE001
        probs.append(f'contract artifact unreadable: {type(ex).__name__}: {ex}')
    for d in sf.DCOLORS:
        for c in sf.CORNERS:
            key = f'd{d}/c{c}'
            sg = sf.signed_extra_generators(d, c)
            row = {'signed': _gen_digest(sg), 'input': sf.winner_input(d, c)}
            if not sg['all_signed']:
                probs.append(f'{key}: an extra generator is not signed')
            if d == 3 and (sg['n_extra'] != 0 or not sg['S_act_equals_S_tile']):
                probs.append(f'{key}: d3 must have S_act = S_tile')
            if d == 5 and (sg['n_extra'] != 1 or sg['k_act'] != 1 or sg['k_tile'] != 2):
                probs.append(f'{key}: d5 extra generator count / k_act / k_tile')
            for g in sg['generators']:
                # b decided by the exact backward propagation; has_flow (randomized) and seeds are cross-checks
                if not (g.get('exact') in ('holds', 'opposite_sign') and g.get('method') == 'exact_backward_propagation'
                        and g.get('has_flow_b') and g.get('opposite_sign_rejected') and g.get('tableau_cross')
                        and g.get('has_flow_cross_check_agrees')):
                    probs.append(f'{key}: signed relation checks failed: {g}')
            act = sf.actual_input_code(d, c)
            chk = ci.code_check(act)
            row['S_act_check'] = {'k': chk['k'], 'rank': chk['rank'], 'noncommuting': chk['noncommuting_pairs']}
            if chk['k'] != 1 or chk['noncommuting_pairs']:
                probs.append(f'{key}: S_act code is not a commuting k=1 code')
            # H_conv prepares exactly S_act (tiles + extras) with the reference pair
            prog = [pw.prep(act, [(cert.REF, act.logical_x, act.logical_z)], 'H_conv')]
            built = pw.build_window(prog, final_codes=[act], terminal=[], noise=None, endpoint='logical')
            prep_paulis = {r['pauli'] for r in built['recmeta'] if r['phase'] == 'prep'}
            want = set(act.tile_paulis) | {pw.ref_pauli(cert.REF, 'X', act.logical_x), pw.ref_pauli(cert.REF, 'Z', act.logical_z)}
            row['H_conv'] = {'prep_records': len(prep_paulis), 'equals_S_act_plus_pair': prep_paulis == want}
            if prep_paulis != want:
                probs.append(f'{key}: H_conv preparation group != S_act + reference pair')
            pm = sf.production_generator_map(d, c)
            row['production_map'] = {k: v for k, v in pm.items() if k != 'generators'}
            row['production_map']['generators'] = [{k: g.get(k) for k in ('b_h_esc', 'b_production', 'has_flow_mapped', 'mapped_sign_flipped_rejected', 'production_signed', 'ok')} for g in pm['generators']]
            if not pm['ok']:
                probs.append(f'{key}: production generator map failed: {row["production_map"]}')
            hs = sf.harness_swap_check(d, c)
            row['harness_swap'] = hs
            if not hs['ok']:
                probs.append(f'{key}: swapped harness not rejected')
            if stored is not None:
                st = stored['cells'].get(key)
                if st is None or st.get('signed') != sfa.canonical(row['signed']):
                    probs.append(f'{key}: signed extra generators differ from the stored contract')
            rep['cells'][key] = row
    rep['type_table'] = {str(c): list(pc.corner_type(c)) for c in sf.CORNERS}
    if rep['type_table'] != {'0': ['A', 'standard'], '1': ['A', 'exchanged'], '2': ['B', 'exchanged'], '3': ['B', 'exchanged']}:
        probs.append(f'type table {rep["type_table"]}')
    toys = sf.signed_adapter_toys()
    rep['toys'] = toys
    if not toys['ok']:
        probs.append(f'adapter toys: {[k for k, v in toys.items() if isinstance(v, dict) and not v["ok"]]}')
    # exact flow checker fixtures (hand signs; physical X gate flips the sign, X_ERROR(1) is ignored)
    from cultiv._construction import _exact_flow as ef
    exf = ef.fixtures()
    rep['exact_flow_fixtures'] = exf
    if not exf['ok']:
        probs.append(f'exact flow fixtures: {[k for k, v in exf["rows"].items() if not v["ok"]]}')
    # R15 checks on the connected path (one conversion candidate per dcolor, corner 0)
    rep['r15'] = {}
    for d in sf.DCOLORS:
        r15 = sfc.connected_r15_checks(d, 0)
        rep['r15'][f'd{d}'] = r15
        if not r15.get('ok'):
            probs.append(f'd{d}/c0: R15 connected-path checks: {r15}')
    rep['seconds'] = round(time.time() - t0, 1)
    _record('surface_finish_input_contract_mismatch_count', probs, rep, 'surface_finish_contract_report.json')


def test_certificate_tools():
    probs: list[str] = []
    rep: dict = {}
    t0 = time.time()
    fx = sf.certificate_fixtures()
    rep['fixtures'] = {k: (v if not isinstance(v, dict) or 'certificate' in v else {kk: vv for kk, vv in v.items() if kk != 'checks'}) for k, v in fx.items()}
    rep['fixtures']['gate_checks'] = fx['gate_fixtures']['checks']
    if not fx['ok']:
        probs.append(f'certificate fixtures: {[k for k, v in fx.items() if isinstance(v, dict) and not v.get("ok", v.get("all_ok"))]}')
    counts = sf.candidate_counts(3, 0)
    rep['counts'] = counts
    if counts['D0_formula'] != 1440 or counts['D0_expected'] != 1440 or counts['D1_valid_r2'] > 720 or counts['D2_distinct_r2'] > counts['D1_valid_r2']:
        probs.append(f'candidate counts: {counts}')
    # search determinism: the same candidate evaluated twice gives the same record (seconds excluded)
    cid = sf.conversion_ids(3, 0)[0]
    a = sf.evaluate_conversion(3, 0, cid)
    b = sf.evaluate_conversion(3, 0, cid)
    strip = lambda r: json.loads(json.dumps({k: v for k, v in r.items() if k != 'seconds'}, sort_keys=True, default=str))
    rep['determinism'] = {'cid': a['cid'], 'status': a['status'], 'equal': strip(a) == strip(b), 'seconds': a.get('seconds'),
                          'window': a.get('window', {}).get('observables')}
    if strip(a) != strip(b):
        probs.append('candidate evaluation is not deterministic')
    tf = sfc.transfer_fixtures()
    rep['transfer'] = tf
    if not tf['ok']:
        probs.append(f'witness transfer fixtures: {tf}')
    rep['dimension_status'] = {
        'all_adopted': sf.dimension_status({c: 'adopted' for c in sf.CORNERS}),
        'one_failed': sf.dimension_status({0: 'adopted', 1: 'failed', 2: 'adopted', 3: 'adopted'}),
        'one_unresolved': sf.dimension_status({0: 'adopted', 1: 'unresolved', 2: 'adopted', 3: 'adopted'}),
        'failed_and_unresolved': sf.dimension_status({0: 'failed', 1: 'unresolved', 2: 'adopted', 3: 'adopted'})}
    if rep['dimension_status'] != {'all_adopted': 'adopted', 'one_failed': 'failed', 'one_unresolved': 'unresolved', 'failed_and_unresolved': 'failed'}:
        probs.append(f'dimension status derivation: {rep["dimension_status"]}')
    neg = sf.bundle_negatives()
    rep['negatives'] = neg
    if not neg['all_ok']:
        probs.append(f'bundle negatives: {neg}')
    # E0-E3 elimination rules on actual d3/c0 rows (standard winner, identity normalisation, 15x15)
    try:
        from cultiv._construction import _surface_finish_bundle as sfb
        rows = [r for r in sfa.read_data(sfa.cell_name(3, 0))['candidates'] if tuple(r.get('e', ())) == (0, 0)]
        wit = [r for r in rows if r['status'] == 'failed' and r.get('witness')][:2]
        loss = [r for r in rows if r['status'] == 'failed' and r.get('elimination') == 'information_loss'][:1]
        inv = [r for r in rows if r['status'] == 'construction_invalid'][:1]
        res = sfb._winner_job((3, 0, 15, 15, wit + loss + inv, None))
        bases = sorted({e.get('basis') for e in res['transfer_log'] if e.get('eliminated')})
        # a tampered witness (mechanisms dropped) is not verified in the chain body -> the winner stays unresolved
        bad = [dict(wit[0], witness=wit[0]['witness'][:1])] if wit and len(wit[0]['witness']) > 1 else []
        res_bad = sfb._winner_job((3, 0, 15, 15, bad, None)) if bad else None
        rep['elimination_rules'] = {'status': res['win']['status'], 'bases': bases, 'first_unresolved': res['win']['first_unresolved'],
                                    'tampered_status': res_bad and res_bad['win']['status']}
        if not all(b in sfb.ELIMINATION_BASES for b in bases) or (inv and 'E0_construction_invalid' not in bases):
            probs.append(f'elimination bases: {rep["elimination_rules"]}')
        if res['win']['status'] == 'failed' and res['win']['first_unresolved'] is not None:
            probs.append('winner failed although a chain is unresolved')
        if res_bad is None or res_bad['win']['status'] != 'unresolved':
            probs.append(f'tampered witness did not leave the winner unresolved: {rep["elimination_rules"]}')
        # diagnostic C_full values never decide a chain: a synthetic chain record with every diagnostic exact
        # value below 15 is not 'failed' by the verified-failure rule
        fake = {'C_pre': {'status': 'ok', 'observables': {}}, 'identity': {'classification': 'identity'}, 'output': {'problems': []},
                'instrument': {'ok': True}, 'occupancy': {'clash_with_neighbour': 0},
                'C_full': {'status': 'evaluated', 'diagnostics': {'0': {'distances': {'D-glob': {'0': {'status': 'exact', 'value': 3}}}}}}}
        if sfb._verified_failure(fake):
            probs.append('a diagnostic C_full value failed a chain')
    except Exception as ex:  # noqa: BLE001
        probs.append(f'elimination rules: {type(ex).__name__}: {ex}')
    rep['seconds'] = round(time.time() - t0, 1)
    _record('surface_finish_certificate_tool_mismatch_count', probs, rep, 'surface_finish_certificate_report.json')
