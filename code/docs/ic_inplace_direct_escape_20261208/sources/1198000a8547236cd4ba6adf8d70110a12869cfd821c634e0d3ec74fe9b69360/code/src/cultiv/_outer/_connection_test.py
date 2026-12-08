"""R2 acceptance: connection certificate tool on toy fixtures and the stored actual-cell certificates.

* ``outer_connection_certificate_mismatch_count``: every positive toy fixture passes (nontrivial input frame
  with identity, teleport, Y double counting, ideal ZZ instrument with the single Y_A Y_out recorded as not
  determined); every stored actual certificate is internally consistent and re-derivable from its own numbers.
* ``outer_connection_negative_control_miss_count``: every toy negative / rejected rule is rejected and every
  stored actual-cell negative control is rejected.
"""

from cultiv._outer import _connection as cn
from cultiv._outer import _metrics
from cultiv._outer import _store


def _stored():
    """Stage B: the two-section certificate rows stored with each current v2 connection record (``certificate``,
    evaluation chain) and, at k = 0, the auxiliary actual-cell negatives.  The certificate_v2 / REF_NT contract of
    the same records is checked (with recomputation) by ``_contract_test.test_contract_required_evidence``."""
    out = []
    for k, p in _store.payloads(_store.current(), 'connection'):
        cert = dict(p.get('certificate') or {'ok': False, 'problems': ['certificate rows missing'], 'section1': {}, 'section2': {}})
        if k.get('attempts', 0) == 0 and (p.get('auxiliary') or {}).get('legacy_negatives') is not None:
            cert['negatives'] = p['auxiliary']['legacy_negatives']
        out.append((k, cert))
    return out


def stored_certificate_problems(key: dict, cert: dict) -> list[str]:
    """Internal consistency of a stored certificate (no recomputation): verdict == no problems, every required
    flow holds with r_H == c_L, Y not required after IF-3, negatives all rejected."""
    probs = []
    tag = f"d{key['d']} c{key['c']} k{key.get('attempts', 0)}"
    if cert['ok'] != (not cert['problems']):
        probs.append(f'{tag}: stored ok flag differs from its problems')
    for L in cn.SECTION1:
        r = cert['section1'].get(L, {})
        if r.get('status') not in ('holds', 'opposite_sign') or not r.get('r_H_equals_c_L') or sorted(r.get('c_L', [])) != sorted(cn.C_L[L]):
            if cert['ok']:
                probs.append(f'{tag}: section 1 {L} row inconsistent with ok')
    if 'not_applicable' in cert['section2']:
        # IF-3 not built for this chain: the certificate must fail and say so
        if cert['ok'] or not any('IF-3 interface not built' in p for p in cert['problems']):
            probs.append(f'{tag}: IF-3 missing but the failure is not recorded')
        return probs
    for L in cn.SECTION2:
        r = cert['section2'].get(L, {})
        if (r.get('status') not in ('holds', 'opposite_sign') or not r.get('r_H_equals_c_L')) and cert['ok']:
            probs.append(f'{tag}: section 2 {L} row inconsistent with ok')
    if cert['section2'].get('Y_single_after_IF3', {}).get('required') is not False:
        probs.append(f'{tag}: single Y after IF-3 marked required')
    neg = cert.get('negatives', {})
    if neg.get('misses'):
        probs.append(f'{tag}: actual-cell negatives not rejected {neg["misses"]}')
    return probs


REQUIRED_K = tuple(range(7))
RECOMPUTE_CELL = (3, 0)


def inventory_problems(stored) -> list[str]:
    """Every cell needs a certificate at every retry boundary k = 0..6 (missing evidence is a mismatch); every
    built-interface certificate needs its production correction contract."""
    from cultiv._outer import CELLS
    have = {(k['d'], k['c'], k.get('attempts', 0)) for k, _ in stored}
    probs = [f'd{d} c{c} k{k}: certificate missing' for d, c in CELLS for k in REQUIRED_K if (d, c, k) not in have]
    for key, cert in stored:
        if 'not_applicable' not in cert['section2'] and not cert.get('production_contract', {}).get('present'):
            probs.append(f"d{key['d']} c{key['c']} k{key.get('attempts', 0)}: production correction contract missing")
    return probs


def _digest(cert: dict) -> dict:
    keep = lambda rows: {L: {k: r.get(k) for k in ('status', 'b', 'r_H', 'r_prod')} for L, r in rows.items() if isinstance(r, dict)}
    return {'ok': cert['ok'], 'problems': sorted(cert['problems']), 'section1': keep(cert['section1']),
            'section2': keep(cert['section2']), 'contract': {k: v.get('equivalent') for k, v in cert.get('production_contract', {}).items()
                                                            if isinstance(v, dict) and 'equivalent' in v}}


def recompute_problems(stored) -> list[str]:
    """Independent recomputation of one stored actual certificate (d3 c0, k = 0) from the current circuit."""
    from cultiv._outer import _production as prd
    d, c = RECOMPUTE_CELL
    rec = [(k, p) for k, p in stored if (k['d'], k['c'], k.get('attempts', 0)) == (d, c, 0)]
    if not rec:
        return [f'd{d} c{c} k0: no stored certificate to recompute']
    from cultiv._outer import _retry
    chain = prd.evaluation_chain(d, c)
    built = prd.build(d, c, chain)
    spec = cn.production_spec(d, c, chain, built=built)
    s, _ = _retry.retry_spec(spec, 0, frozenset(built['roles']['N_T']))
    fresh = cn.public(cn.certificate(s))          # same entry as the generator (no auxiliary cross-check in the verdict)
    a, b = _digest(rec[0][1]), _digest(fresh)
    return [] if a == b else [f'd{d} c{c} k0: stored certificate differs from the recomputation at '
                              f'{next(k for k in a if a[k] != b[k])}']


def test_connection_toy_and_stored():
    fx = cn.toy_fixtures()
    pos = [f'{k}: {v["problems"]}' for k, v in fx['rows'].items() if not v['ok']]
    if not fx['positives_ok'] and not pos:
        pos.append('positive fixture side conditions failed (Y cancellation / single Y recorded)')
    stored = _stored()
    for key, cert in stored:
        pos += stored_certificate_problems(key, cert)
    pos += inventory_problems(stored)
    pos += recompute_problems(stored)
    _metrics.record('outer_connection_certificate_mismatch_count', 'connection_certificate', pos,
                    {'toy': fx['rows'], 'n_stored_actual': len(stored),
                     'stored_actual': [{'key': k, 'ok': c['ok'], 'problems': c['problems'][:5]} for k, c in stored]})
    neg = [f'toy {k} not rejected' for k in fx['misses']]
    for key, cert in stored:
        neg += [f"d{key['d']} c{key['c']}: {m} not rejected" for m in cert.get('negatives', {}).get('misses', [])]
        if key.get('attempts', 0) == 0 and 'negatives' not in cert:      # actual-cell negatives run on the k = 0 stream
            neg.append(f"d{key['d']} c{key['c']}: actual-cell negatives missing")
    _metrics.record('outer_connection_negative_control_miss_count', 'connection_negatives', neg, {'toy': fx['negatives']})
