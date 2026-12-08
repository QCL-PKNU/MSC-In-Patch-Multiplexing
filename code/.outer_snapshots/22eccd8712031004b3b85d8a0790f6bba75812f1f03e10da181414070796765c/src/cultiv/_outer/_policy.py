"""R7 preparation acceptance policy (existing rule of ``_surface_finish_decode.py:3-19``) and its derivation.

``policy_adopted_cell(row)`` iff every selected preparation detector is judged (o) (judgement A counts: no (r), no
(u), at least one (o)), B1-B4 hold, no interface detector is in the frozen selection mask (interface postselection
is not allowed) and the rule is verified on k = 0 and on every retry stream (``retry_streams_checked``: every
attempt's prefix projects losslessly onto the frozen prefix and the stream's record map / annotations verify, so
the frozen mask of the successful attempt is the k = 0 mask shifted).  (r) / (u) are never adopted.  Stored rows
are re-derived, forged rows are rejected.
"""

from __future__ import annotations

from typing import Any

B_KEYS = ('B1', 'B2', 'B3', 'B4')


def judgement_all_operational(counts: dict[str, int]) -> bool:
    return bool(counts) and counts.get('o', 0) > 0 and all(v == 0 for k, v in counts.items() if k != 'o')


def policy_adopted_cell(row: dict[str, Any]) -> bool:
    return (judgement_all_operational(row.get('judgement_A_counts', {})) and all(row.get(b) is True for b in B_KEYS)
            and not row.get('interface_observables_in_mask') and row.get('retry_streams_checked') is True)


def policy_problems(row: dict[str, Any]) -> list[str]:
    probs = []
    for f in ('judgement_A_counts', 'interface_observables_in_mask', 'retry_streams_checked') + B_KEYS:
        if f not in row:
            probs.append(f'policy row lacks {f}')
    if row.get('policy_adopted_cell') != policy_adopted_cell(row):
        probs.append(f'policy_adopted_cell {row.get("policy_adopted_cell")} != derived {policy_adopted_cell(row)}')
    if row.get('policy_adopted_cell') and row.get('interface_observables_in_mask'):
        probs.append('interface observable inside the frozen mask')
    if row.get('status') == 'complete' and not row.get('B3'):
        probs.append('B3 violated but marked complete')
    if row.get('status') == 'complete' and not row.get('policy_adopted_cell'):
        probs.append('status complete without an adopted policy')
    return probs


def fixtures() -> dict[str, Any]:
    good = {'judgement_A_counts': {'o': 2}, 'B1': True, 'B2': True, 'B3': True, 'B4': True, 'retry_streams_checked': True,
            'interface_observables_in_mask': [], 'policy_adopted_cell': True, 'status': 'complete'}
    forg = {
        'r_adopted': dict(good, judgement_A_counts={'o': 1, 'r': 1}),
        'u_adopted': dict(good, judgement_A_counts={'u': 1}),
        'B3_violation_complete': dict(good, B3=False),
        'B1_mismatch_pass': dict(good, B1=False),
        'interface_observable_in_mask': dict(good, interface_observables_in_mask=['O4']),
        'retry_streams_unchecked': dict(good, retry_streams_checked=False),
        'not_adopted_marked_complete': dict(good, B2=False, policy_adopted_cell=False),
    }
    rows = {'positive': {'ok': not policy_problems(good) and policy_adopted_cell(good)}}
    for k, v in forg.items():
        rows[k] = {'rejected': bool(policy_problems(v))}
    return {'rows': rows, 'misses': [k for k, v in rows.items() if not v.get('ok', v.get('rejected'))]}
