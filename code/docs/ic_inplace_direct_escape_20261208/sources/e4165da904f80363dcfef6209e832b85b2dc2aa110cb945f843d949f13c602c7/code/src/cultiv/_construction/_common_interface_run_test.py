"""Stage-0 generators (plan-10 R9 step 1): write the common-interface artifacts.

Invoked through the configured check with exact node ids, e.g.
``./collab.sh check pytest --target code/src/cultiv/_construction/_common_interface_run_test.py::test_gate[3x3]``.
These are generators, not acceptance tests: they write
``code/assets/gen/lifetime_cost/packing/{gate,candidates,protection}_<size>.json`` and
``negatives.json`` and fail if any record is a tool_error / not_run or if a fixed
fixture expectation is not met.  Scientific candidate outcomes are recorded,
never asserted.  Acceptance lives in ``_common_interface_gate_test.py``.
"""

import json
import os
import time
from pathlib import Path

import pytest

from cultiv import _packing_artifacts as pa
from cultiv._construction import _common_interface as ci


def _report(section: str, data) -> None:
    path = os.environ.get('COLLAB_METRICS_FILE')
    if not path:
        return
    p = Path(path).with_name('common_interface_run_report.json')
    try:
        existing = json.loads(p.read_text())
    except (OSError, ValueError):
        existing = {}
    existing[section] = data
    p.write_text(json.dumps(existing, indent=1, default=str) + '\n')


def _write(name: str, payload: dict, node: str, t0: float) -> list[dict]:
    payload = dict(payload, seconds=round(time.monotonic() - t0, 2))
    sha = pa.write(name, payload, generator=node)
    bad = [{'key': r['key'], 'status': r['execution_status'], 'error': r.get('error')}
           for r in payload['records'] if r['execution_status'] != 'completed']
    print(f'[{node}] wrote {name} sha256={sha} seconds={payload["seconds"]} bad={bad}')
    return bad


@pytest.mark.parametrize('size', list(ci.GATE_SIZES))
def test_gate(size):
    t0 = time.monotonic()
    payload = ci.gate_payload(size)
    bad = _write(pa.gate_name(size), payload, f'cultiv/_construction/_common_interface_run_test.py::test_gate[{size}]', t0)
    rec = payload['records'][0]
    if not bad:
        _report(f'gate/{size}', {
            'codes': {k: {'k': v['check']['k'], 'dX': v['distances']['X'].get('value'), 'dZ': v['distances']['Z'].get('value'),
                          'brute': [v['distances'][t].get('brute_force') for t in 'XZ'],
                          'stim': [v['distances'][t].get('stim_graphlike') for t in 'XZ']}
                      for k, v in rec['codes'].items()},
            'msc_equal': rec['make_surface_code_equivalence']['equal'],
            'xz_flip': rec['xz_flip_identity'], 'common_pair': rec['common_pair']['common_logical_pair'],
            's_sync': {k: {'T': v['T'], 'K': v['K'], 'endpoints': [v['endpoint_from_equal'], v['endpoint_to_equal']],
                           'all_k1': v['all_steps_commuting_k1'],
                           'steps': [(s['t'], s['check']['k'], s['check']['noncommuting_pairs'],
                                      None if not isinstance(s['distances'], dict) else
                                      (s['distances']['X'].get('value'), s['distances']['Z'].get('value')))
                                     for s in v['steps']]}
                       for k, v in rec['s_sync'].items()},
            'h1': rec['h1_map']})
    assert not bad, bad


@pytest.mark.parametrize('size', list(ci.CANDIDATE_SIZES))
def test_candidates(size):
    t0 = time.monotonic()
    payload = ci.candidates_payload(size)
    bad = _write(pa.candidates_name(size), payload,
                 f'cultiv/_construction/_common_interface_run_test.py::test_candidates[{size}]', t0)
    _report(f'candidates/{size}', {r['key']: {k: r.get(k) for k in (
        'execution_status', 'error', 'channel_validity', 'validity_reasons', 'distance_status', 'min_dX', 'min_dZ',
        'spatial_confinement', 'transfer_certification', 'legacy_plan09_ffix', 'schedule_T')} | {
        'map': (r.get('certificate') or {}).get('logical_map'),
        'reasons': (r.get('transfer') or {}).get('reasons')} for r in payload['records']})
    assert not bad, bad


@pytest.mark.parametrize('size', list(ci.PROTECTION_SIZES))
def test_protection(size):
    t0 = time.monotonic()
    payload = ci.protection_payload(size)
    bad = _write(pa.protection_name(size), payload,
                 f'cultiv/_construction/_common_interface_run_test.py::test_protection[{size}]', t0)
    _report(f'protection/{size}', {r['key']: {
        'status': r['execution_status'], 'error': r.get('error'), 'validity': r.get('channel_validity'),
        'comparison': r.get('protection_comparison'),
        'bases': {b: {'search': {k: v for k, v in row['search'].items() if k != 'witness'},
                      'static_from': row['static_distance_from'], 'graphlike': row['transition_graphlike_shortest']}
                  for b, row in (r.get('bases') or {}).items()}} for r in payload['records']})
    assert not bad, bad


def test_negatives():
    t0 = time.monotonic()
    payload = ci.negatives_payload()
    bad = _write(pa.NEGATIVES_NAME, payload, 'cultiv/_construction/_common_interface_run_test.py::test_negatives', t0)
    by = {r['key']: r for r in payload['records']}
    summary = {}
    if not bad:
        g3 = by['negatives/g3']['g3']
        summary['g3'] = {k: v.get('pass') for k, v in g3.items()}
        summary['probe'] = by['negatives/slot_swap_probe']['probe']['rows']
        r7 = by['negatives/r7']['r7']
        summary['r7'] = {k: [v['spatial_confinement'], v['transfer_certification'], v['reasons'],
                             v['channel_validity'], v['declaration_consistent'], v['legacy_plan09_ffix'],
                             v['matches_expectation']] for k, v in r7['fixtures'].items()}
        summary['g5'] = by['negatives/g5']['g5']
    _report('negatives', summary)
    assert not bad, bad
    assert all(v['pass'] for v in by['negatives/g3']['g3'].values()), summary.get('g3')
    assert by['negatives/slot_swap_probe']['probe']['reproduces_operator_probe']
    assert by['negatives/r7']['r7']['all_match'], summary.get('r7')
    g5 = by['negatives/g5']['g5']
    assert g5['genuine_passes'] and g5['all_rejected'], g5
