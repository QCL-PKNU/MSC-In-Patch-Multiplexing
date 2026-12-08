"""R4 cell evidence / nine-dimension evaluation and R5 P2 vs P2-T comparison (diagnostic only).

* ``dimension_rows``: every approved dimension is evaluated in objective order regardless of earlier
  outcomes (an unresolved smaller dimension never stops the larger ones); E0-E3 only; D0 / D1 / D2 recorded;
  no cap.  A search limit or a representative value yields ``unresolved``, never ``failed``.
* ``minimality(rows, i)``: ``minimal`` only if every smaller dimension is ``failed`` and dimension i passes,
  otherwise ``minimality_undetermined``.
* C_full is never labelled a P2 pass (``C_FULL_STATUS``); the P2-T comparison never enters acceptance.
"""

from __future__ import annotations

from typing import Any, Sequence

STATUSES = ('passed', 'failed', 'unresolved')
C_FULL_STATUS = 'unresolved_user_decision'


def minimality(rows: Sequence[dict[str, Any]], i: int) -> str:
    if rows[i]['status'] != 'passed':
        return 'not_applicable'
    return 'minimal' if all(r['status'] == 'failed' for r in rows[:i]) else 'minimality_undetermined'


def evaluate_dimensions(dims: Sequence[Any], evaluate) -> list[dict[str, Any]]:
    """Evaluate every dimension (no early stop); ``evaluate(dim)`` returns a row with 'status' and optional
    'reason' ('search_limit' / 'representative' map to unresolved)."""
    rows = []
    for d in dims:
        r = dict(evaluate(d))
        if r.get('reason') in ('search_limit', 'representative') and r['status'] == 'failed':
            r['status'] = 'unresolved'
            r['note'] = 'a search cap / representative value is not a failure'
        rows.append({'dimension': d, **r})
    for i, r in enumerate(rows):
        r['minimality'] = minimality(rows, i)
    return rows


def cell_problems(cell: dict[str, Any]) -> list[str]:
    probs = []
    rows = cell.get('dimensions', [])
    for i, r in enumerate(rows):
        if r.get('status') not in STATUSES:
            probs.append(f'dimension {r.get("dimension")}: status {r.get("status")!r}')
        if r.get('status') == 'failed' and r.get('reason') in ('search_limit', 'representative'):
            probs.append(f'dimension {r.get("dimension")}: failed from a cap / representative value')
        if r.get('minimality') != minimality(rows, i):
            probs.append(f'dimension {r.get("dimension")}: minimality label differs from the derivation')
    if cell.get('c_full_status') not in (None, C_FULL_STATUS) or cell.get('c_full_p2_pass'):
        probs.append('C_full labelled as a P2 pass')
    if cell.get('cell_ok') and not all(cell.get('corners_present', [False])):
        probs.append('cell adopted without all four corners')
    return probs


def p2_comparison_problems(rows: Sequence[dict[str, Any]]) -> list[str]:
    probs = []
    for r in rows:
        if r.get('d_glob') is not None and r.get('d_code') is not None and r['d_glob'] > r['d_code']:
            probs.append(f'window {r.get("window")}: d_glob {r["d_glob"]} > d_code {r["d_code"]}')
        if r.get('single_code_window') and r.get('d_glob') != r.get('d_code'):
            probs.append(f'window {r.get("window")}: single-code window with d_glob != d_code')
        if r.get('single_code_window') and r.get('single_code_circuits_equal') is False:
            probs.append(f'window {r.get("window")}: single-code window circuits differ between the models')
        if r.get('d_glob_le_d_code_flag') is False:
            probs.append(f'window {r.get("window")}: diagnostic reports d_glob > d_code')
        if r.get('locations') and r['locations'].get('D-code_subset_of_D-glob') is False:
            probs.append(f'window {r.get("window")}: D-code locations not a subset of D-glob')
        if r.get('used_in_acceptance'):
            probs.append(f'window {r.get("window")}: diagnostic used in acceptance')
    return probs


def fixtures() -> dict[str, Any]:
    seq = {1: ('unresolved', 'search_limit'), 2: ('failed', None), 3: ('passed', None), 4: ('passed', None)}
    calls = []

    def ev(d):
        calls.append(d)
        s, why = seq[d]
        return {'status': 'failed' if why == 'search_limit' else s, 'reason': why}
    rows = evaluate_dimensions([1, 2, 3, 4], ev)
    out = {'larger_dimensions_evaluated_after_unresolved': calls == [1, 2, 3, 4],
           'cap_is_unresolved': rows[0]['status'] == 'unresolved',
           'minimality_undetermined_after_unresolved': rows[2]['minimality'] == 'minimality_undetermined',
           'minimal_when_all_smaller_failed': evaluate_dimensions([2, 3], ev)[1]['minimality'] == 'minimal'}
    neg = {'cap_failed': bool(cell_problems({'dimensions': [{'dimension': 1, 'status': 'failed', 'reason': 'search_limit',
                                                             'minimality': 'not_applicable'}]})),
           'wrong_minimality': bool(cell_problems({'dimensions': [dict(rows[0]), dict(rows[1]), dict(rows[2], minimality='minimal')]})),
           'c_full_p2_pass': bool(cell_problems({'dimensions': [], 'c_full_p2_pass': True})),
           'd_glob_gt_d_code': bool(p2_comparison_problems([{'window': 0, 'd_glob': 16, 'd_code': 15}])),
           'single_window_mismatch': bool(p2_comparison_problems([{'window': 0, 'd_glob': 14, 'd_code': 15, 'single_code_window': True}])),
           'diagnostic_in_acceptance': bool(p2_comparison_problems([{'window': 0, 'used_in_acceptance': True}]))}
    return {'checks': out, 'negatives': neg,
            'misses': [k for k, v in {**out, **neg}.items() if not v]}
