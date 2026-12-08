"""R6 acceptance: ``outer_retry_continuity_mismatch_count``.

Toy retry streams (phase marker on N_T) verify and certify for k = 0..3; negatives (N_T restart, pending
deletion, failed-record reference, wrong wait layers, a wrong Phi premise set) are rejected; every stored
retry record re-derives from its own rows and is never marked ok without a proved Phi lemma.
"""

from cultiv._outer import _metrics
from cultiv._outer import _retry
from cultiv._outer import _store


def test_retry():
    probs, rep = [], {}
    fx = _retry.toy_fixtures()
    rep['toy'] = fx
    probs += [f'toy k={k}: {r["problems"]}' for k, r in fx['rows'].items() if not (r['stream_ok'] and r['certificate_ok'])]
    probs += [f'toy negative {k} not rejected' for k in fx['misses']]
    from cultiv._outer import CELLS
    stored = list(_store.payloads(_store.current(), 'retry'))
    for key, p in stored:
        probs += [f"d{key['d']} c{key['c']}: {x}" for x in _retry.retry_problems(p)]
    have = {(k['d'], k['c']) for k, _ in stored}
    probs += [f'd{d} c{c}: retry streams missing' for d, c in CELLS if (d, c) not in have]
    rep['n_stored'] = len(stored)
    rep['phi_proof_status'] = _retry.PHI_PROOF_STATUS
    _metrics.record('outer_retry_continuity_mismatch_count', 'retry', probs, rep)
