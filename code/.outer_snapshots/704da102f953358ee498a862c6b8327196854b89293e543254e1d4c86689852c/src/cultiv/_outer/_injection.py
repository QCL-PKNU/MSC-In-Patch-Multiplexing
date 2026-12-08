"""R8 all8 Y / ZZ injection tables and P3 (upper bounds by in-place re-injection), kept separate from P2.

``table_problems`` re-derives a stored per-cell table: every row ``as_expected``; the signed Y reconciliation
``consistent``; every P3 upper bound carries its re-injection verification; no counterexample to the three
P3 -> P2 conditions; P3 is never labelled P2.  N0 and parallel_obs_conflict are candidate evidence only.
"""

from __future__ import annotations

from typing import Any


def table_problems(t: dict[str, Any]) -> list[str]:
    probs = []
    if not t.get('injection_rows'):
        probs.append('empty injection table')
    # P3 evidence must exist; an evaluated source without a verified re-injection is reported (p3_unverified), never a bound
    if not t.get('p3_bounds') and not t.get('p3_sources_evaluated'):
        probs.append('no P3 evidence')
    for k in t.get('p3_unverified', {}):
        if k in t.get('p3_bounds', {}):
            probs.append(f'P3 source {k} both verified and unverified')
    for k, v in t.get('harness_deterministic', {}).items():
        if v is False:
            probs.append(f'{k} harness observable not deterministic')
    for k, r in t.get('injection_rows', {}).items():
        if r.get('response') != r.get('expected'):
            probs.append(f'injection {k}: {r.get("response")} != expected {r.get("expected")}')
    if t.get('y_status') != 'consistent':
        probs.append(f'signed Y reconciliation {t.get("y_status")!r} (only consistent passes)')
    for k, b in t.get('p3_bounds', {}).items():
        if not b.get('reinjection_verified'):
            probs.append(f'P3 bound {k} without in-place re-injection verification')
        if b.get('label') == 'P2':
            probs.append(f'P3 bound {k} labelled P2')
    if t.get('p3_p2_counterexamples', 0):
        probs.append(f'{t["p3_p2_counterexamples"]} counterexamples to the P3 -> P2 conditions')
    for k in ('N0', 'parallel_obs_conflict'):
        if t.get(k, {}).get('used_as_verdict'):
            probs.append(f'{k} used as a verdict (candidate evidence only)')
    want = not probs
    if t.get('as_expected') is not None and t['as_expected'] != want:
        probs.append(f'as_expected flag {t["as_expected"]} != derived {want}')
    return probs


def fixtures() -> dict[str, Any]:
    good = {'injection_rows': {'Y0': {'response': 'flip', 'expected': 'flip'}}, 'y_status': 'consistent',
            'p3_bounds': {'O1': {'value': 15, 'reinjection_verified': True, 'label': 'P3'}}, 'p3_p2_counterexamples': 0,
            'as_expected': True}
    forg = {'y_unresolved': dict(good, y_status='unresolved', as_expected=True),
            'p3_without_reinjection': dict(good, p3_bounds={'O1': {'value': 15, 'reinjection_verified': False, 'label': 'P3'}}),
            'p3_labelled_p2': dict(good, p3_bounds={'O1': {'value': 15, 'reinjection_verified': True, 'label': 'P2'}}),
            'counterexample': dict(good, p3_p2_counterexamples=1),
            'n0_as_verdict': dict(good, N0={'used_as_verdict': True}),
            'empty_tables_with_consistent_y': {'injection_rows': {}, 'y_status': 'consistent', 'p3_bounds': {}, 'as_expected': True},
            'unverified_listed_as_bound': dict(good, p3_unverified={'O1': {'status': 'unverified'}}),
            'nondeterministic_harness': dict(good, harness_deterministic={'ZZ': False}),
            'unexpected_response': dict(good, injection_rows={'Y0': {'response': 'silent', 'expected': 'flip'}})}
    rows = {'positive': {'ok': not table_problems(good)}}
    rows.update({k: {'rejected': bool(table_problems(v))} for k, v in forg.items()})
    return {'rows': rows, 'misses': [k for k, v in rows.items() if not v.get('ok', v.get('rejected'))]}
