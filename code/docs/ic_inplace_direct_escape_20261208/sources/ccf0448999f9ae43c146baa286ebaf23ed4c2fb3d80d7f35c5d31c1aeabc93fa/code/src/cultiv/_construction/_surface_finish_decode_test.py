"""Acceptance of the preparation-acceptance contract and decoder audit tools (plan-26 R5; metric
``surface_finish_decode_tool_mismatch_count``, shots=4, seed=0, asserted exactly 0).

Fixtures: judgement A (o / r / u) and judgement B (B1 / B2 / B3 with negatives) on a toy reference, (r)
never adopted, the legacy audit with the d2 / d4 negatives, the independent answer of the P-keep decoder
on a scheduled 3x3 memory, the Z-frame hand computation, the provenance / component ledgers, sampler
t1-t4, B1 / B4, and the P-keep controls (i) legacy == from_task, (iii) p2_colour / hidden-A forgery, (iv)
conditional-history counterexample, (vi-a) two-detector logical edge / gap forgery, (vi-b) RGB / coordinate
forgery, (vi-c) parallel observable conflict / G_cand reuse / conflict-as-pass / from_detector_error_model,
(vii) undecomposable inherited / N0 / skipped / tampered, (viii) new-region single faults, (ix)
fixture-only availability, F1 P3; the detector index mapping and neighbour persistence.  For every stored
cell circuit artifact: the P-keep ledger present and re-verified from the stored G_load, the verdict equal
to its re-derivation, legacy == from_task on R, H subset of A, full DEM coverage, no harness record in a
detector.  ``decode_available`` of an actual cell is a scientific result, not asserted true here.
"""

import collections
import json
import os
from pathlib import Path

import stim

from cultiv._construction import _surface_finish_circuit as sfc
from cultiv._construction import _surface_finish_decode as sfd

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
        p.with_name('surface_finish_decode_report.json').write_text(json.dumps({'problems': problems, **report}, indent=1, default=str) + '\n')
    assert not problems, problems[:10]


def _index_map_fixture() -> dict:
    """A fixed stream with two detectors merged with a neighbour: the fixed detector ordinals map to the
    production detector indices in order and the N_T detectors fill the gaps."""
    from cultiv._construction import _common_interface as ci
    from cultiv._construction import _packed_certification as cert
    from cultiv._construction import _surface_finish_interface as sfi
    fixed = stim.Circuit('M 0\nTICK\nM 0\nDETECTOR rec[-1] rec[-2]\nTICK\nM 0\nDETECTOR rec[-1] rec[-2]')
    s = sfc.parse_instructions(list(fixed.flattened()), tag='fixed')
    pcode, n = sfi.toy_patches(3, 1)
    keys = sorted({(0, 0)} | set(n.data) | {t.measure for t in n.tiles})
    q2i = {k: i for i, k in enumerate(keys)}
    q2i[0] = len(q2i)
    st = cert.CssState(list(q2i))
    nt = sfc.NeighbourMemory(n, q2i, st)
    prod = sfc.Production(q2i, {}, nt)
    gmap = prod.add_fixed(s, 'fixed')
    for _ in range(3):
        prod.add_layers(sfc.Scheduler(q2i, st, sfc.tile_centres([n])).stage_layers(ci.stage_m(cert._tile_paulis(n))), 'nt_round')
    fmap, n_all = sfc.fixed_detector_map(prod.stream)
    return {'gmap': gmap, 'fixed_map': fmap, 'n_detectors': n_all,
            'ok': gmap == [0, 1, 2] and sorted(fmap) == [0, 1] and fmap[0] < fmap[1] and n_all > 2 and all(v < n_all for v in fmap.values())}


def test_decode_tools():
    probs: list[str] = []
    rep: dict = {}
    fx = sfd.fixtures()
    rep['fixtures'] = {k: (v if k != 'independent_answer' else {kk: vv for kk, vv in v.items() if kk != 'rows'}) for k, v in fx.items()}
    for k, v in fx.items():
        if isinstance(v, dict) and not v.get('ok'):
            probs.append(f'decode fixture {k} failed')
    im = _index_map_fixture()
    rep['index_map'] = im
    if not im['ok']:
        probs.append(f'detector index mapping fixture: {im}')
    tm = sfc.timemap_fixtures()
    rep['neighbour_persistence'] = {k: tm[k] for k in ('continuity', 'restart')}
    if not tm['continuity']['ok'] or not tm['restart']['ok']:
        probs.append('neighbour persistence / negatives')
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
            aud = data.get('decoder_audit', {})
            ledger = data.get('decoder_ledger')
            derived = sfa.decode_derived(aud, ledger)
            pm = data.get('preparation_mask_contract', {})
            smp = data.get('sampler', {})
            if not smp.get('ok'):
                probs.append(f'{key}: sampler t1-t4 checks failed: {smp}')
            if 'provenance' not in aud or 'components' not in aud or 'pkeep' not in aud or not ledger:
                probs.append(f'{key}: decoder audit without the provenance / component ledger / P-keep ledger')
            probs.extend(sfa.decoder_problems(key, aud, ledger))
            if not aud.get('legacy_reference_check', {}).get('ok'):
                probs.append(f'{key}: legacy replica differs from from_task on the reference R')
            if not aud.get('H_subset_A'):
                probs.append(f'{key}: H is not a subset of the frozen preparation mask A')
            if not aud.get('ledger_covers_full_dem'):
                probs.append(f'{key}: the P-keep ledger does not cover the full DEM')
            if sorted(pm.get('frozen_mask_mapped', [])) != sorted(set(pm.get('frozen_mask_mapped', []))):
                probs.append(f'{key}: frozen mask not a set')
            if 'B1_alignment' not in pm or 'B4' not in pm:
                probs.append(f'{key}: preparation contract without the B1 instruction alignment / B4 fault response')
            pks = aud.get('pkeep', {})
            rows[key] = {'decode_available': aud.get('decode_available'), 'derived': derived, 'd1': aud.get('d1_dropped_mechanisms'),
                         'U': pks.get('U'), 'U_reasons': pks.get('U_reasons'), 'N0': pks.get('N0'),
                         'parallel_obs_conflicts': pks.get('parallel_obs_conflicts'), 'load_audit_ok': (pks.get('load_audit') or {}).get('ok'),
                         'read_cert_failures': pks.get('read_cert_failures'), 'new_region_single_faults': {
                             k: aud.get('new_region_single_faults', {}).get(k) for k in ('corrected', 'logical_error', 'rejected_by_frozen_mask')},
                         'd2': aud.get('d2_postselect_equals_frozen'), 'd4': aud.get('d4_no_harness_records'),
                         'policy_adopted_cell': pm.get('policy_adopted_cell'), 'A_counts': pm.get('judgement_A', {}).get('counts'),
                         'B': [pm.get('B1'), pm.get('B2'), pm.get('B3')]}
            if aud.get('decode_available') != derived:
                probs.append(f'{key}: decode_available differs from the d1-d4 derivation')
            if aud.get('harness_in_observable_only') is False and aud.get('d4_no_harness_records') is False:
                probs.append(f'{key}: harness record inside a detector')
            if pm.get('rule', '').find('no interface postselection') < 0 and not pm.get('no_interface_postselection'):
                probs.append(f'{key}: preparation mask contract without the no-interface-postselection rule')
    except Exception as ex:  # noqa: BLE001
        probs.append(f'stored circuit artifacts: {type(ex).__name__}: {ex}')
    rep['stored_cells'] = rows
    _record('surface_finish_decode_tool_mismatch_count', probs, rep)
