"""R3: audit of the historical outer draft against the CURRENT source (never from past notes alone).

Each item is decided by fixtures executed on the current draft (read-only calls) and classified
``fixed_in_current_source`` (every fixture of the item passes) or ``defect`` (a fixture fails; then a
registered fork in ``_forks`` must exist and the defect must reproduce on the original only).

A1 deliberate fault injections preserved (``injection_strip_regression``); the outer layered view refuses
   to drop a probability-1 injection (``_production.layered`` raises).
A2 signed corrections: signed Y reconciliation fixtures; only ``consistent`` passes (``y_verdict_ok``).
A3 production schedule / pending records: TimeMap continuity, retry, restart fixtures.
A4 no family extrapolation: no ``representative_report_only`` verdict path and no ``chain_for_cell`` fallback
   used by the outer package; draft occurrences are listed (a search cap is unresolved, never failed).
A5 prefix / decoder correspondence: judgement A / B fixtures, B1-B4 fixtures, ledger fixtures, conditional
   fault history fixture.
"""

from __future__ import annotations

import re
import time
from typing import Any, Callable

from cultiv._outer import CODE_ROOT

ITEMS = ('A1', 'A2', 'A3', 'A4', 'A5')


def _run(fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Deterministic record of a fixture run (no timings: payloads must be identical on resume)."""
    try:
        r = fn()
        # fixtures without a top-level flag report per-row 'ok': the verdict is derived from every row
        ok = bool(r['ok']) if 'ok' in r else (any(isinstance(v, dict) for v in r.values())
                                              and all(v.get('ok') for v in r.values() if isinstance(v, dict)))
        return {'ok': ok, 'keys': sorted(r)[:20]}
    except Exception as ex:          # a crashing fixture is a defect finding, recorded verbatim
        return {'ok': False, 'error': f'{type(ex).__name__}: {ex}'[:300]}


def _draft_occurrences(pattern: str) -> list[str]:
    out = []
    for p in sorted((CODE_ROOT / 'src' / 'cultiv').rglob('*surface_finish*.py')):
        for i, line in enumerate(p.read_text().splitlines(), 1):
            if re.search(pattern, line):
                out.append(f'{p.name}:{i}')
    return out


def layered_refuses_injection() -> dict[str, Any]:
    from cultiv._outer import _production as prd
    from cultiv._construction import _surface_finish_circuit as sfc
    s = sfc.Stream()
    s.append_block([sfc.Op('R', [0], [], 'fixed')])
    s.append_block([sfc.Op('X_ERROR', [0], [1.0], sfc.INJECT_TAG)])
    s.append_block([sfc.Op('M', [0], [], 'fixed')])
    fake = {'noisy': s, 'segments': [{'label': 'IC_prefix', 'layers': [0, 1]}], 'boundaries': {}}
    try:
        prd.layered(fake)
        return {'ok': False, 'reason': 'injection silently dropped'}
    except prd.InjectionInLayeredView:
        return {'ok': True}


def audit() -> dict[str, Any]:
    from cultiv._construction import _surface_finish_circuit as sfc
    from cultiv._construction import _surface_finish_decode as sfd
    rows: dict[str, dict[str, Any]] = {}
    rows['A1'] = {'fixtures': {'injection_strip_regression': _run(sfc.injection_strip_regression),
                               'outer_layered_refuses_injection': _run(layered_refuses_injection)}}
    y_neg = {'unresolved_not_passed': not sfc.y_verdict_ok({'status': 'unresolved'}),
             'inconsistent_not_passed': not sfc.y_verdict_ok({'status': 'inconsistent'})}
    rows['A2'] = {'fixtures': {'y_reconciliation_fixtures': _run(sfc.y_reconciliation_fixtures),
                               'only_consistent_passes': {'ok': all(y_neg.values()), **y_neg}}}
    rows['A3'] = {'fixtures': {'timemap_fixtures': _run(sfc.timemap_fixtures)}}
    from cultiv._outer import _freeze
    scan = _freeze.static_scan()
    outer_uses_fallback = any('chain_for_cell' in x for x in scan['forbidden_calls'])
    rows['A4'] = {'fixtures': {'outer_no_chain_for_cell_fallback': {'ok': not outer_uses_fallback},
                               'outer_no_representative_report_only': {'ok': not any(
                                   'representative_report_only' in p.read_text() for p in (CODE_ROOT / 'src' / 'cultiv' / '_outer').glob('*.py')
                                   if p.name != '_audit.py')}},
                  'draft_occurrences': {'representative_report_only': _draft_occurrences(r'representative_report_only'),
                                        'chain_for_cell': _draft_occurrences(r'chain_for_cell\(')},
                  'note': 'the outer package never uses the draft fallback; draft occurrences are listed, not executed'}
    rows['A5'] = {'fixtures': {'judgement_A_B1_B2_B3_toy': _run(sfd.judgement_fixtures), 'B1_B4_toy': _run(sfd.b1_b4_fixtures),
                               'ledger_fixtures': _run(sfd.ledger_fixtures),
                               'conditional_history_fixture': _run(sfd.conditional_history_fixture)}}
    # obligations of the approved audit that no fixture above exercises: never reported as fixed
    unverified = {
        'A1': [], 'A2': [],
        'A3': ['production pending-record / N_T timeline check per actual cell (production_timeline_check not run per cell)'],
        'A4': ['768 candidates per objective on the actual search path', 'search cap reached -> unresolved on the actual search path'],
        'A5': ['G_load == G_read on actual cells', 'B1-B4 and the fault-history correspondence on actual cells (toys only)']}
    for k, r in rows.items():
        r['unverified_obligations'] = unverified[k]
        r['verdict'] = item_verdict(r)
    return {'rows': rows, 'ok': audit_ok(rows)}


def item_verdict(r: dict[str, Any]) -> str:
    if not all(f.get('ok') for f in r['fixtures'].values()):
        return 'defect'
    return 'incomplete_unverified_obligations' if r.get('unverified_obligations') else 'fixed_in_current_source'


def audit_ok(rows: dict[str, Any]) -> bool:
    return all(r['verdict'] == 'fixed_in_current_source' for r in rows.values()) or (
        forks_cover(rows) and not any(r['verdict'].startswith('incomplete') for r in rows.values()))


def forks_cover(rows: dict[str, Any]) -> bool:
    from cultiv._outer import _forks
    items = {f['audit_item'] for f in _forks.FORKS.values()}
    return all(r['verdict'] != 'defect' or k in items for k, r in rows.items())


def audit_problems(stored: dict[str, Any]) -> list[str]:
    probs = []
    if sorted(stored.get('rows', {})) != list(ITEMS):
        probs.append(f'audit items {sorted(stored.get("rows", {}))} != {list(ITEMS)}')
    for k, r in stored.get('rows', {}).items():
        if 'unverified_obligations' not in r:
            probs.append(f'{k}: obligation list missing')
        want = item_verdict(r)
        if r.get('verdict') != want:
            probs.append(f'{k}: stored verdict {r.get("verdict")} != derived {want}')
    if stored.get('ok') != audit_ok(stored.get('rows', {})):
        probs.append('audit ok flag differs from its derivation')
    return probs
