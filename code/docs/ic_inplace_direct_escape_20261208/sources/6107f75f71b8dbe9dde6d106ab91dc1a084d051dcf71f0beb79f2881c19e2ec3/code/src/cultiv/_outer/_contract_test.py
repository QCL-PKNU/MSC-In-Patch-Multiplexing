"""R2 production-contract acceptance (parts of ``outer_connection_certificate_mismatch_count`` and
``outer_connection_negative_control_miss_count``).

Required by plan-08 R2 (registered fork ``production_symbolic_refs``, ``_outer/_contract.py``): the B_if X/Z/Y and
B_out O1-O4 / ZZ / O_Y production correction contracts with a symbolic REF_NT, an unchanged physical circuit, and six
final-entry negative controls (logical X/Z inserted at B_conv, declared sign flipped, O2 record tampered, REF_NT
coupling tampered, O3 X_N record deleted, O_Y sign forged) on the evaluation and selected chains x all k.

* ``test_contract_toy``: IF-3 toy productions (identity / teleport / Y double counting) pass; the six final-entry
  negatives, wrong contracts, a tracker without v2 and a re-hashed stored-flag forgery are rejected.
* ``test_contract_fork_circuit_identity``: on all eight evaluation chains the fork's stream, noisy circuit with
  annotations, noiseless circuit, boundaries and draft-tracker relations equal the draft's.
* ``test_contract_representative``: d3 c0 evaluation chain, retry streams k = 0, 1, computed in memory (a
  development case: never counted as all8 evidence).
* ``test_contract_required_evidence``: the stored v2 certificates looked up by their CURRENT identity (kind
  fingerprint of the current sources, input digests, chain_ref): the evaluation chain all8 x k = 0..6 and the
  selected chain of the current selection record of each dcolor (4 corners x k = 0..6).  Each record is checked
  for flag consistency, the required chain, its content against a recomputation from the current circuit and
  tracker, and (k = 0) exactly the six final-entry negatives all rejected.  Every missing / superseded /
  unverifiable record is a mismatch, never a pass.
* ``test_contract_evidence_regressions``: the acceptance logic itself rejects a single selected-chain row standing
  for all8 x k, deleted / empty / not-applicable negative rows, a missing selection, and records of older sources or
  older selection inputs.
"""

from cultiv._outer import CELLS
from cultiv._outer import _connection as cn
from cultiv._outer import _contract
from cultiv._outer import _metrics

K_RANGE = tuple(range(7))
REPRESENTATIVE = (3, 0)


def test_contract_toy():
    fx = _contract.toy_fixtures()
    pos = [f'toy {k}: {v["problems"]}' for k, v in fx['rows'].items() if not v['ok']]
    _metrics.record('outer_connection_certificate_mismatch_count', 'contract_toy', pos, {'toy': fx['rows']})
    neg = [f'toy {k} not rejected' for k in fx['misses']]
    neg += [f'toy final-entry negative {n} not evaluated' for n in _contract.NEGATIVES if n not in fx['negatives']]
    _metrics.record('outer_connection_negative_control_miss_count', 'contract_toy_negatives', neg, {'toy': fx['negatives']})


def test_contract_fork_circuit_identity():
    from cultiv._outer import _production as prd
    probs, rep = [], {}
    for d, c in CELLS:
        try:
            r = _contract.fork_identity(d, c, prd.evaluation_chain(d, c))
        except Exception as ex:          # a build failure is recorded, never skipped
            probs.append(f'd{d} c{c}: fork / draft build failed: {type(ex).__name__}: {ex}')
            continue
        rep[f'd{d}c{c}'] = r
        probs += [f'd{d} c{c}: fork differs from the draft in {x}' for x in r['diffs']]
    _metrics.record('outer_connection_certificate_mismatch_count', 'contract_fork_identity', probs, rep)


def test_contract_representative():
    from cultiv._outer import _production as prd
    from cultiv._outer import _retry
    d, c = REPRESENTATIVE
    chain = prd.evaluation_chain(d, c)
    built = _contract.build_production_symbolic(d, c, chain, harness=False, noise=False)
    spec = _contract.production_spec_v2(d, c, chain, built=built)
    nt = frozenset(built['roles']['N_T'])
    probs, neg, rep = [], [], {'scope': 'representative development case (in memory), not all8 evidence',
                               'tracker_v2': {k: v for k, v in spec.tracker.items() if not k.endswith('_records')}}
    for k in (0, 1):
        s, rr = _retry.retry_spec(spec, k, nt)
        if not rr['ok']:
            probs.append(f'd{d} c{c} k{k}: retry stream does not verify')
        base = cn.certificate(s)
        cv2 = _contract.certificate_v2(s, base=base)
        p = _contract.payload(cv2)
        rep[f'k{k}'] = {'ok': cv2['ok'], 'certificate_ok': p['certificate_ok'], 'problems': cv2['problems'][:8],
                        'contract': {sec: {L: r.get('status') for L, r in p['production_contract_v2'][sec].items() if isinstance(r, dict)}
                                     for sec in ('section1', 'section2')}}
        if not cv2['ok']:
            probs.append(f'd{d} c{c} k{k}: certificate_v2 fails: {cv2["problems"][:4]}')
        if k == 0:
            n = _contract.final_entry_negatives(s, base)
            rep['negatives'] = n['rows']
            neg += [f'd{d} c{c} k0: final-entry negative {m} not rejected' for m in n['misses']]
            neg += [f'd{d} c{c} k0: final-entry negative {m} not applicable' for m, v in n['rows'].items() if isinstance(v, str)]
    _metrics.record('outer_connection_certificate_mismatch_count', 'contract_representative', probs, rep)
    _metrics.record('outer_connection_negative_control_miss_count', 'contract_representative_negatives', neg, {})


def _current_store(tmp_path):
    """The v2 store read with the kind fingerprints of the CURRENT sources (content-addressed snapshot of the
    worktree built in tmp_path; record snapshots are verified under the default snapshot root)."""
    from cultiv._outer import _provenance as pv
    from cultiv._outer import _snapshot
    _, snap = _snapshot.create(root=tmp_path / 'snaps')
    return pv.V2Store(snapshot=snap, snapshot_root=_snapshot.default_root())


def test_contract_required_evidence(tmp_path):
    from cultiv._outer import _production as prd
    store = _current_store(tmp_path)
    cert, neg = [], []
    try:
        selections, sp = _contract.current_selections(store)
    except Exception as ex:                          # an unverifiable store is never a pass
        selections, sp = {}, [f'v2 store does not verify: {type(ex).__name__}: {ex}']
    cert += sp
    items, ip = _contract.required_items(selections)
    cert += ip
    cache: dict = {}
    c2, n2 = _contract.evidence_problems(
        items, _contract.store_lookup(store), evaluation_chain=prd.evaluation_chain,
        recompute=lambda it, ch: _contract.recompute_payload(it['d'], it['c'], it['k'], ch, cache))
    cert += c2
    neg += n2
    rep = {'n_required': len(items), 'n_selected_required': sum(1 for it in items if it['chain_ref'] != 'evaluation')}
    _metrics.record('outer_connection_certificate_mismatch_count', 'contract', cert, rep, assert_zero=False)
    _metrics.record('outer_connection_negative_control_miss_count', 'contract_negatives', neg, {}, assert_zero=False)
    assert not cert and not neg, (cert[:3], neg[:3])


def _env(kind, key, fp, inputs, payload=None):
    from cultiv._outer import _provenance as pv
    payload = payload if payload is not None else {'v': [kind, key, fp, sorted(inputs.items())]}
    return {'kind': kind, 'key': key, 'kind_fp': fp, 'input_digests': dict(inputs), 'chain_ref': 'evaluation',
            'snapshot_id': 's', 'libs': {}, 'workers': [], 'payload': payload, 'payload_sha256': pv.sha(payload)}


def _selection_currency(rep):
    """F20: same selection sources, upstream input regenerated -> the old selection is not current."""
    import json
    from cultiv._outer import _provenance as pv
    dg, fp_of = pv.V2Store.digest, (lambda kind: 'cur')
    c_old, c_new = _env('conversions', {'d': 3}, 'old', {}), _env('conversions', {'d': 3}, 'cur', {})
    dkey = {'d': 3, 'dimension': '15x16'}
    dim_old = _env('dimension', dkey, 'cur', {'conversions': dg(c_old)})
    dim_new = _env('dimension', dkey, 'cur', {'conversions': dg(c_new)})
    name = f"dimension:{json.dumps(dkey, sort_keys=True)}"
    sel_old = _env('selection', {'d': 3}, 'cur', {name: dg(dim_old)}, {'bundle': 'old'})
    sel_new = _env('selection', {'d': 3}, 'cur', {name: dg(dim_new)}, {'bundle': 'new'})
    probs = []
    only_old, _ = _contract.resolve_selections([c_old, c_new, dim_old, dim_new, sel_old], fp_of)
    rep['stale_selection_used'] = only_old[3] is not None
    both, _ = _contract.resolve_selections([c_old, c_new, dim_old, dim_new, sel_old, sel_new], fp_of)
    rep['current_selection_found'] = (both[3] or {}).get('payload', {}).get('bundle') == 'new'
    dim_twin = _env('dimension', dkey, 'cur', {'conversions': dg(c_new)}, {'other': 1})
    amb, amb_p = _contract.resolve_selections([c_new, dim_new, dim_twin, sel_new], fp_of)
    rep['ambiguous_dimension_rejected'] = amb[3] is None and any('ambiguous' in p for p in amb_p)
    if rep['stale_selection_used']:
        probs.append('a selection derived from older dimension inputs is used as current')
    if not rep['current_selection_found']:
        probs.append('the selection derived from the current dimension inputs is not found')
    if not rep['ambiguous_dimension_rejected']:
        probs.append('two current dimension records of one key are not rejected as ambiguous')
    return probs


def _chain_identity(rep, items, good, chain):
    """F21: chains differing only in e_v_star (the N_T) are different chains, different cache entries, and the
    recomputation always uses the required chain."""
    probs = []
    other = dict(chain, e_v_star=chain['e_v_star'] + 1)
    rep['e_v_star_in_identity'] = _contract._chain_id(other) != _contract._chain_id(chain)
    rep['e_v_star_in_cache_key'] = _contract.chain_cache_key(3, 0, other) != _contract.chain_cache_key(3, 0, chain)
    one = next(it for it in items if it['chain_ref'] != 'evaluation')
    swapped = dict(good, chain=other)
    seen = []
    cp, _ = _contract.evidence_problems([one], lambda it: swapped,
                                        recompute=lambda it, ch: (seen.append(ch), good)[1])
    rep['swapped_e_v_star_rejected'] = any('stored chain differs' in p for p in cp)
    rep['recompute_uses_required_chain'] = bool(seen) and all(_contract._chain_id(ch) == _contract._chain_id(chain) for ch in seen)
    for k in ('e_v_star_in_identity', 'e_v_star_in_cache_key', 'swapped_e_v_star_rejected', 'recompute_uses_required_chain'):
        if not rep[k]:
            probs.append(f'chain identity: {k} fails')
    return probs


def _toy_payload():
    spec = _contract.toy_spec_v2('identity')
    base = cn.certificate(spec)
    return _contract.payload(_contract.certificate_v2(spec, base=base), _contract.final_entry_negatives(spec, base))


def test_contract_evidence_regressions(tmp_path):
    """F18 / F20 regressions of the acceptance logic itself (synthetic stores; no production evidence)."""
    import copy
    import json
    from cultiv._outer import _provenance as pv
    from cultiv._outer import _search
    good = _toy_payload()
    probs, rep = [], {}
    # the actual selection path: evaluate_chain rows (dimension = [w, h]) -> conditional_bundle (dimension 'WxH')
    unit = lambda w, h: {'win': {'chains': [{'status': 'unresolved', 'reasons': [_search.C_FULL_REASON], 'cid': 'C', 'rid': 'R',
                                             'band': None, 'dimension': [w, h], 'final_rect': None}]}}
    sel_payload = _search.conditional_bundle({('15x16', c): unit(15, 16) for c in range(4)}, [(15, 16)])
    chain, why = _contract.bundle_chain(sel_payload['bundle'], 0)
    rep['actual_bundle_chain'] = chain
    if chain is None or chain.get('e_v_star') != 1:
        probs.append(f'conditional_bundle -> bundle_chain does not yield the chain with e_v_star = 16 - 15 ({why})')
        chain = chain or {'cid': 'C', 'rid': 'R', 'band': None, 'e_v_star': 1}
    bad = dict(sel_payload['bundle'], chains={str(c): dict(sel_payload['bundle']['chains'][str(c)], dimension=[15, 17]) for c in range(4)})
    rep['other_dimension_rejected'] = _contract.bundle_chain(bad, 0)[0] is None
    if not rep['other_dimension_rejected']:
        probs.append('a chain of another dimension is accepted for the bundle')
    good['chain'] = chain
    sel = {d: {'digest': f'D{d}', 'payload': sel_payload} for d in (3, 5)}
    items, ip = _contract.required_items(sel)
    selected = [it for it in items if it['chain_ref'] != 'evaluation']
    if len(selected) != 2 * 4 * len(K_RANGE) or ip:
        probs.append(f'selected-chain requirement not all8 x k ({len(selected)} items, {ip})')
    # (a) a single selected-chain record present: every other selected item is still missing
    one = selected[0]
    cp, _ = _contract.evidence_problems(items, lambda it: good if it is one else None, evaluation_chain=lambda d, c: chain)
    rep['single_selected_row_missing'] = sum('not generated' in p for p in cp)
    if rep['single_selected_row_missing'] != len(items) - 1:
        probs.append('a single selected-chain record satisfies more than its own item')
    # (b) negatives: a deleted row, empty rows, a not-applicable row are each rejected; the genuine set passes
    for name, mut in (('row_deleted', lambda n: n['rows'].pop('o_y_sign_forged')),
                      ('rows_empty', lambda n: n.update(rows={}, misses=[])),
                      ('not_applicable', lambda n: n['rows'].update(o2_record_tampered='not_applicable_no_informative_record'))):
        n = copy.deepcopy(good['contract_negatives'])
        mut(n)
        rep[f'negatives_{name}_rejected'] = bool(_contract.negatives_problems('t', n))
        if not rep[f'negatives_{name}_rejected']:
            probs.append(f'negative-control completeness: {name} accepted')
    if _contract.negatives_problems('t', good['contract_negatives']):
        probs.append('genuine negative set rejected')
    # (c) missing selection / bundle never yields an empty requirement
    _, ip2 = _contract.required_items({3: None, 5: {'digest': 'x', 'payload': {'bundle': None}}})
    if len(ip2) != 2:
        probs.append(f'missing selection / bundle not reported ({ip2})')
    # (d) currency: a record of older sources (kind fingerprint) or an older selection input is not found
    d = tmp_path / 'store'
    old, new = pv.V2Store(d, fingerprints={'*': 'old'}), pv.V2Store(d, fingerprints={'*': 'new'})
    d.mkdir()
    it = dict(selected[0])
    for st in (old,):
        ident = st.identity(_contract.CONNECTION_KIND, _contract.connection_key(it['d'], it['c'], it['k']), it['input_digests'], it['chain_ref'])
        (d / st.name(ident)).write_text(json.dumps({'payload': good}))
    rep['old_fp_record_found_by_current_lookup'] = _contract.store_lookup(new)(it) is not None
    rep['old_selection_input_found'] = _contract.store_lookup(old)(dict(it, input_digests={'selection': 'other'})) is not None
    try:
        _contract.store_lookup(old)(it)
        rep['old_record_verifies'] = True
    except pv.ProvenanceError:
        rep['old_record_verifies'] = False
    if rep['old_fp_record_found_by_current_lookup'] or rep['old_selection_input_found'] or rep['old_record_verifies']:
        probs.append('a superseded / unverifiable record is used as current evidence')
    probs += _selection_currency(rep)
    probs += _chain_identity(rep, items, good, chain)
    _metrics.record('outer_connection_certificate_mismatch_count', 'contract_evidence_regressions', probs, rep)
