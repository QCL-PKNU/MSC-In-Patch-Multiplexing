"""R3 acceptance: ``outer_draft_audit_mismatch_count``.

The stored audit (``_run_test.py::test_audit``) must exist, its verdicts must be re-derived from its fixture
rows, a forged verdict must be rejected, the cheap fixtures are re-run here (A1 injection preservation, A1
outer layered view, A2 only-consistent rule), and no outer module may call a defective original.  An obligation
that no fixture exercises counts until actual-cell evidence of all eight cells discharges it
(``_obligations``); evidence revealing a draft defect is counted as such.
"""

import json

from cultiv._outer import _audit
from cultiv._outer import _metrics
from cultiv._outer import _store


def test_audit():
    probs, rep = [], {}
    st = _store.current()
    stored = [p for _, p in _store.payloads(st, 'audit')]
    if not stored:
        probs.append('audit record missing (run _run_test.py::test_audit)')
    for p in stored:
        probs += _audit.audit_problems(p)
        rep['verdicts'] = {k: r['verdict'] for k, r in p['rows'].items()}
        forged = json.loads(json.dumps(p))
        k0 = sorted(forged['rows'])[0]
        forged['rows'][k0]['fixtures'] = dict(forged['rows'][k0]['fixtures'], forged_failure={'ok': False})
        rep['forged_verdict_rejected'] = bool(_audit.audit_problems(forged))
        if not rep['forged_verdict_rejected']:
            probs.append('forged audit verdict not rejected')
    from cultiv._construction import _surface_finish_circuit as sfc
    rerun = {'A1_injection_strip_regression': sfc.injection_strip_regression()['ok'],
             'A1_outer_layered_refuses_injection': _audit.layered_refuses_injection()['ok'],
             'A2_unresolved_not_passed': not sfc.y_verdict_ok({'status': 'unresolved'})}
    rep['rerun'] = rerun
    probs += [f'{k} failed on re-run' for k, v in rerun.items() if not v]
    if stored and any(r['verdict'] == 'defect' for r in stored[0]['rows'].values()) and not _audit.forks_cover(stored[0]['rows']):
        probs.append('a defect has no registered fork')
    # obligations without an executing fixture are discharged only by actual-cell evidence of all eight cells
    from cultiv._outer import _obligations
    for p in stored:
        still, ev = _obligations.open_obligations(p, st)
        probs += still
        rep['obligation_evidence'] = ev
    _metrics.record('outer_draft_audit_mismatch_count', 'audit', probs, rep)
