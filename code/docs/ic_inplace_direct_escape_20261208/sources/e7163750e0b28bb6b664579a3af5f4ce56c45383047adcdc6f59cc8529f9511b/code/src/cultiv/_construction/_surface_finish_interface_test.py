"""Acceptance of the IF-3 interface tools (plan-26 R8; metric ``surface_finish_interface_tool_mismatch_count``,
shots=4, seed=0, asserted exactly 0).

3x3 two-patch toys with gap 1 and 2: the ZZ-instrument certificate (tracked group restricted to the
references and logicals, reference-pair entropy 1 bit), the independent m derivation, the split
correction from the strip MX records, the eight negative controls (seam product != ZZ, XX merge, extra
Z_P measurement, split correction omitted, m sign wrong, colouring mismatch, N_T moved, postselection
request), the branch certificate on every record branch, O1-O4 with Z_RP Z_RN never measured at
preparation, the C_full endpoint closing the syndrome of both final codes, the TimeMap consistency and the
B_conv-crossing / early-neighbour-error detection; for every stored bundle artifact the common-size table
and minimality re-derive, every eliminated chain carries transfer evidence, every evaluated chain with a
seam carries an instrument certificate and O1-O4, and the neighbour rule is the fixed one.
"""

import collections
import json
import os
from pathlib import Path

from cultiv._construction import _common_interface as ci
from cultiv._construction import _pheno_window as pw
from cultiv._construction import _surface_finish as sf
from cultiv._construction import _surface_finish_interface as sfi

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
        p.with_name('surface_finish_interface_report.json').write_text(json.dumps({'problems': problems, **report}, indent=1, default=str) + '\n')
    assert not problems, problems[:10]


def test_interface_tools():
    probs: list[str] = []
    rep: dict = {}
    for gap in (1, 2):
        t = sfi.toy_instrument(3, gap, merge_rounds=2)
        if t['status'] != 'ok':
            probs.append(f'gap {gap}: no typed seam in the toy family')
            continue
        built = t['built']
        prep_pairs = [r for r in built['recmeta'] if r['phase'] == 'prep' and {q for q, _ in r['pauli']} >= {sfi.REF_P, sfi.REF_N}]
        labels = [row['label'] for row in built['terminal']]
        end_paulis = {r['pauli'] for r in built['recmeta'] if r['phase'] == 'end'}
        closes = set(t['p'].tile_paulis) | set(t['n'].tile_paulis)
        rep[f'gap{gap}'] = {'certificate': t['certificate'], 'm_formula': {k: v for k, v in t['m_formula'].items() if k != 'independent_records'},
                            'terminal_labels': labels, 'zrp_zrn_measured_at_prep': len(prep_pairs),
                            'endpoint_closes_both_codes': closes <= end_paulis, 'n_end_detectors': built['n_end_detectors']}
        rep[f'gap{gap}']['exact_observables'] = t['exact_observables']
        rep[f'gap{gap}']['split_gf2'] = t['split_gf2']
        if not t['certificate']['ok'] or not t['m_formula']['ok']:
            probs.append(f'gap {gap}: instrument certificate / m formula')
        if not t['exact_observables']['ok']:
            probs.append(f'gap {gap}: O1-O4 not exact parity-0 flows (or the has_flow cross-check disagrees)')
        # split correction: on the O3 relation, non-empty, an independent GF(2) solution, and required
        gf = t['split_gf2']
        if not (t['certificate']['split_correction_records_from_strip_MX'] and gf['consistent'] and gf.get('given_sites_solve')
                and not gf['empty_set_solves'] and not t['certificate']['O1_strip_records']):
            probs.append(f'gap {gap}: split correction differs from the independent GF(2) derivation: {gf}')
        if [lbl[:2] for lbl in labels] != ['O1', 'O2', 'O3', 'O4'] or prep_pairs:
            probs.append(f'gap {gap}: terminal observables / Z_RP Z_RN at preparation')
        if not closes <= end_paulis:
            probs.append(f'gap {gap}: the C_full endpoint does not close the syndrome of both final codes')
    neg = sfi.toy_negatives()
    rep['negatives'] = neg
    if not neg['all_rejected'] or not neg['positive_ok']:
        probs.append(f'interface negatives: {[k for k, v in neg.items() if isinstance(v, dict) and not v.get("rejected", True)]}')
    br = sfi.toy_branches()
    rep['branches'] = br
    if not br['ok']:
        probs.append(f'branch certificate: {br}')
    tm = sfi.toy_timemap_consistency()
    rep['timemap'] = tm
    if not tm['ok']:
        probs.append(f'TimeMap consistency: {tm}')
    cr = sfi.toy_crossing_errors()
    rep['crossing'] = cr
    if not cr['ok']:
        probs.append(f'crossing / early neighbour errors: {cr}')
    # a toy C_full window: syndrome closure (acceptance) vs logical-only (information) both reported
    t1 = sfi.toy_instrument(3, 1, merge_rounds=2)
    ev = pw.evaluate(t1['spec']['program'], final_codes=t1['spec']['final_codes'], terminal=t1['spec']['terminal'], required=3,
                     both_endpoints=True, search=False, probes=t1['spec']['probes'])
    rep['toy_window'] = {'status': ev.get('status'), 'observables': {k: {kk: v.get(kk) for kk in ('status', 'value')} for k, v in ev.get('observables', {}).items()},
                         'logical_only': ev.get('logical_only'), 'endpoint': ev.get('endpoint')}
    if ev.get('status') != 'ok' or ev.get('endpoint') != 'syndrome' or 'logical_only' not in ev:
        probs.append(f'toy C_full window: {rep["toy_window"]}')
    # stored bundle artifacts
    rows = {}
    try:
        from cultiv import _surface_finish_artifacts as sfa
        for d in sf.DCOLORS:
            path = sfa.SF_DIR / sfa.bundle_name(d)
            if not path.exists():
                probs.append(f'd{d}: bundle artifact missing')
                continue
            data = sfa.read_data(sfa.bundle_name(d))
            tab = data['common_size_table']
            errs = sf.verify_common_size_table(tab)
            from cultiv._construction import _surface_finish_bundle as sfb
            from cultiv._construction import _surface_finish_timeline as sft
            n_chains = n_with_seam = n_cert = 0
            bad_chain = 0
            for key, det in data.get('per_dimension_detail', {}).items():
                for c, win in det.items():
                    for ch in win.get('chains', []):
                        n_chains += 1
                        if ch.get('C_full', {}).get('status') not in ('no_seam', None):
                            n_with_seam += 1
                            # C_full: diagnostics for all six phases, acceptance status never replaced by a model
                            if ('instrument' not in ch or ch['C_full'].get('acceptance_status') != sft.C_FULL_ACCEPTANCE_STATUS
                                    or sorted(ch['C_full'].get('diagnostics', {})) != [str(p) for p in sft.PHASES]):
                                bad_chain += 1
                        if ch.get('status') == 'certified':
                            n_cert += 1
                            bad_chain += 1          # impossible while the C_full mapping is unresolved
                    if win.get('status') == 'failed' and win.get('first_unresolved') is not None:
                        bad_chain += 1
            elim_bad = 0
            for e in data.get('witness_transfer_log', []):
                if not e.get('eliminated'):
                    continue
                basis = e.get('basis')
                ok_e = (basis in sfb.ELIMINATION_BASES
                        and (basis != 'E1_exact_information_loss_dpi' or e.get('identity_certificate', {}).get('classification') == 'information_loss')
                        and (basis != 'E2_direct_reinjection' or (e.get('reinjection', {}).get('transfer_verified')
                                                                   and e['reinjection'].get('prefix_identical'))))
                elim_bad += 0 if ok_e else 1
            rows[f'd{d}'] = {'common_size_adopted': tab.get('common_size_adopted'), 'minimality': tab.get('minimality'),
                             'per_dimension_status': data.get('per_dimension_status'), 'chains': n_chains, 'with_seam': n_with_seam,
                             'certified': n_cert, 'bad_chains': bad_chain, 'eliminations_without_evidence': elim_bad,
                             'coverage': data.get('coverage'), 'neighbour_rule': data.get('neighbour_rule'),
                             'rot_family': data.get('rot_family')}
            if errs:
                probs.append(f'd{d}: common-size table: {errs}')
            if bad_chain or elim_bad:
                probs.append(f'd{d}: chains without the required certificates / eliminations without evidence')
            if len(data.get('coverage', [])) != 4 or 'fixed before the winner is known' not in data.get('neighbour_rule', ''):
                probs.append(f'd{d}: coverage rows / neighbour rule')
    except Exception as ex:  # noqa: BLE001
        probs.append(f'stored bundle artifacts: {type(ex).__name__}: {ex}')
    rep['stored_bundles'] = rows
    _record('surface_finish_interface_tool_mismatch_count', probs, rep)
