"""R6 Φ acceptance (part of ``outer_retry_continuity_mismatch_count``).

Tool part (toy C_full family of the approved window builder, all six phases x both diagnostic models x n = 1..3):
every circuit-level mechanism of window(n+1) maps under Φ to a mechanism of window(n) whose symptom is M(symptom);
Φ2-Φ5 hold; the toy distances are monotone in n.  Negative controls: an R1 record inside an observable, the
preparation slice removed, a window from another builder configuration -- all rejected.  n_wait / φ derivation of
the retry streams matches the draft's ``c_full_specs`` rule.

Evidence part: Φ1-Φ6 on every ACTUAL cell x phase x model window and the Ψ transfer of the noiseless connection are
required by R6; until they are generated (stage B, ``test_phi[...]`` nodes) each is counted as missing evidence.
"""

from cultiv._outer import CELLS
from cultiv._outer import _metrics
from cultiv._outer import _phi


def test_phi_toy_family():
    fam = _phi.toy_family_check()
    probs = [f'toy {k}: {r["map"]["problems"][:2]} premises {r["premises"]} monotone {r["monotone"]}'
             for k, r in fam['rows'].items() if not r['ok']]
    probs += [f'Φ1 {k}: pin {v["pin_ok"]}, Θ failures {list(v["theta_failures"])[:3]}' for k, v in fam['phi1'].items() if not v['ok']]
    neg = _phi.negative_controls()
    probs += [f'negative control {k} not rejected' for k, v in neg.items() if not v]
    # n_wait / phase: the c_full_specs rule (layer_at_phase = start + ((phase - start) mod 6), n_wait = layer // 6)
    for b_prep, A in ((20, 41), (37, 96)):
        for k in range(7):
            w = _phi.wait_and_phase(b_prep, k, A)
            start = b_prep + k * A
            layer = start + ((w['phase'] - start) % 6)
            if layer // 6 != w['n_wait'] or w['phase'] != start % 6:
                probs.append(f'n_wait / phase derivation differs from the c_full_specs rule at k={k}')
    rep = {'n_pairs': len(fam['rows']), 'mechanisms_checked': sum(r['map']['n_mechanisms_checked'] for r in fam['rows'].values()),
           'negatives': neg, 'builder_pin': fam['builder_pin'],
           'sample': {k: {kk: r[kk] for kk in ('premises', 'distance_n', 'distance_n1', 'r1_labels')} for k, r in list(fam['rows'].items())[:3]}}
    _metrics.record('outer_retry_continuity_mismatch_count', 'phi_toy', probs, rep)


def test_phi_actual_evidence():
    """Actual-cell Φ1-Φ6 (every phase x model) and Ψ records are required (``_run_test.py::test_phi``).  A record
    is re-derived from its rows (ok only with every premise and Ψ); a missing record, a phase without a C_full
    window, a failed premise or a missing Ψ is counted -- never reported as proved."""
    from cultiv._outer import _store
    st = _store.current()
    stored = {(k['d'], k['c']): p for k, p in _store.payloads(st, 'phi')}
    probs, rep = [], {}
    for (d, c), p in sorted(stored.items()):
        # Ψ re-derived from the CURRENT connection records (the record is current only if those are its inputs)
        conn = {k: st.get('connection', {'d': d, 'c': c, 'attempts': k}) for k in range(7)}
        if _phi.psi_check(conn, (p.get('streams') or {}).get('attempt_layers', 0) or 1) != p.get('psi'):
            probs.append(f'd{d} c{c}: stored Ψ differs from its re-derivation from the current connection records')
        rows = p.get('phases', {})
        derived = len(rows) == _phi.PERIOD and all(r.get('status') == 'evaluated' and r.get('ok') and all(
            m.get('ok') == bool(m['phi1']['ok'] and m['phi6_independent_mechanism_model'] and all(x['ok'] for x in m['pairs'].values()))
            for m in r.get('models', {}).values()) for r in rows.values())
        if p.get('phi_premises_ok') != derived:
            probs.append(f'd{d} c{c}: stored phi_premises_ok differs from its rows')
        if p.get('ok') and (p.get('psi') or {}).get('status') != 'holds':
            probs.append(f'd{d} c{c}: ok without Ψ')
        if not p.get('proven_builder_pin_equal'):
            probs.append(f'd{d} c{c}: builder differs from the proven pin')
        probs += [f'd{d} c{c}: {x}' for x in p.get('blockers', [])] if not p.get('ok') else []
        rep[f'd{d}c{c}'] = {'phi_premises_ok': p.get('phi_premises_ok'), 'psi': (p.get('psi') or {}).get('status'),
                            'phases': {ph: r.get('status') for ph, r in rows.items()}}
    probs += [f'd{d} c{c}: actual Φ1-Φ6 (all phases x models) and Ψ evidence not generated' for d, c in CELLS if (d, c) not in stored]
    _metrics.record('outer_retry_continuity_mismatch_count', 'phi_actual', probs, rep)
