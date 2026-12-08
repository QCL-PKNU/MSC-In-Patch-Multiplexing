"""R7 policy acceptance: ``outer_preparation_policy_mismatch_count``.

The policy derivation accepts the positive row and rejects (r) / (u) adoption, B3 violations marked complete,
B1 mismatches marked pass, interface observables in the mask, unchecked retry streams and a non-adopted policy
marked complete.  Every cell needs a stored policy row; a missing row is counted (tool fixtures do not replace
actual evidence).  Stored rows re-derive, and their retry-stream verdict equals its re-derivation from the
current connection records (k = 0..6).  Whether a cell is adopted is a scientific outcome reported in the
status, never asserted here.
"""

from cultiv._outer import CELLS
from cultiv._outer import _evidence_circuit as ec
from cultiv._outer import _metrics
from cultiv._outer import _policy
from cultiv._outer import _store


def test_policy():
    fx = _policy.fixtures()
    probs = [f'policy fixture {k} not handled' for k in fx['misses']]
    st = _store.current()
    stored = dict(((k['d'], k['c']), row) for k, row in _store.payloads(st, 'policy'))
    rep = {}
    for (d, c), row in stored.items():
        probs += [f'd{d} c{c}: {x}' for x in _policy.policy_problems(row)]
        rs = ec.retry_streams_checked(st, d, c)
        if rs['ok'] != row.get('retry_streams_checked'):
            probs.append(f'd{d} c{c}: retry_streams_checked {row.get("retry_streams_checked")} != re-derived {rs["ok"]}')
        rep[f'd{d}c{c}'] = {k: row.get(k) for k in ('judgement_A_counts', 'B1', 'B2', 'B3', 'B4', 'retry_streams_checked',
                                                    'policy_adopted_cell', 'draft_policy_adopted_cell')}
    probs += [f'd{d} c{c}: actual policy evidence missing (judgement A, B1-B4 on k = 0 and retry streams)'
              for d, c in CELLS if (d, c) not in stored]
    _metrics.record('outer_preparation_policy_mismatch_count', 'policy', probs, {'fixtures': fx, 'n_stored': len(stored), 'rows': rep})
