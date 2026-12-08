"""S6 evidence per actual cell (R7 policy / decoder, R8 injection / P3) on the explicit evaluation chain.

The body mirrors the draft's ``cell_circuit_payload`` composition with read-only draft functions, but the chain
is passed explicitly (``_production.evaluation_chain``; never ``chain_for_cell`` / SF_DIR) and the results are
split into three outer records of the cell:

* ``policy``    judgement A counts, B1 (instruction alignment), B2 (auxiliary DEM projection), B3 (suffix noise
                isolation), B4 (fault-history correspondence), the frozen mask and the interface detectors inside
                it, the draft's own verdict, the retry-stream verification (connection records k = 0..6) and the
                derived ``policy_adopted_cell``;
* ``decoder``   the ORIGINAL flattened DEM ledger (one row per DEM error instruction; digest + key hash), its
                correspondence with the P-keep mechanism list (XOR-merged per key), the stored P-keep ledger
                (G_load + per-mechanism certificates; zlib + base64 with its SHA-256) for independent
                re-verification, the G_read audit,
                decoder_available (re-derived by the draft rule) and the single-mechanism scientific record with
                the independent oracle;
* ``injection`` (key kind 'table') the all-harness injection table (Y and ZZ), the signed Y reconciliation, the
                P3 bounds (only re-injection-verified bounds are bounds), the P3 -> P2 three-condition check, N0 /
                parallel_obs_conflict as candidate evidence, and the C_full diagnostics of the production phase.
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
import zlib
from typing import Any, Iterable

from cultiv._outer import _decoder
from cultiv._outer import _injection
from cultiv._outer import _policy
from cultiv._outer import _store

K_REQUIRED = tuple(range(0, 7))


def _strip(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if k not in ('seconds', 'time') and not (isinstance(k, str) and k.startswith('_'))}
    if isinstance(x, (list, tuple)):
        return [_strip(v) for v in x]
    return x


def retry_streams_checked(st: _store.Store, d: int, c: int) -> dict[str, Any]:
    """The policy holds on every retry stream iff, for k = 0..6, the stream's record map / annotations verify
    (retry_stream ok) and every attempt's prefix projects losslessly onto the frozen prefix (the successful
    attempt then carries the k = 0 preparation detectors, shifted by the record map)."""
    rows, probs = {}, []
    for key, p in _store.payloads(st, 'connection'):
        if key.get('d') == d and key.get('c') == c:
            k = key.get('attempts')
            pp = p.get('prefix_projection', {})
            rows[k] = {'stream_ok': (p.get('retry_stream') or {}).get('ok'), 'prefix_problems': len(pp.get('problems', [])),
                       'attempts_equal': all(r.get('equal') for r in pp.get('rows', {}).values()) and bool(pp.get('rows'))}
    for k in K_REQUIRED:
        r = rows.get(k)
        if r is None:
            probs.append(f'k{k}: connection record missing')
        elif not (r['stream_ok'] and r['attempts_equal'] and not r['prefix_problems']):
            probs.append(f'k{k}: stream or prefix projection does not verify')
    return {'rows': {str(k): v for k, v in sorted(rows.items())}, 'problems': probs, 'ok': not probs}


def original_ledger_correspondence(dem_full, pk) -> dict[str, Any]:
    """The original DEM ledger (one row per error instruction) against the P-keep mechanism list: same key set and,
    per key, the XOR-combination of the original rows' probabilities equals the P-keep probability."""
    from cultiv._construction import _surface_finish_decode as sfd
    led = _decoder.ledger(dem_full)
    per: dict[tuple, float] = {}
    for r in led['rows']:
        k = (tuple(r['D']), sfd._mask(r['L']))
        per[k] = sfd.xor_combine(per[k], r['p']) if k in per else r['p']
    pkm = {(tuple(dets), L): p for dets, L, p in pk.mechs}
    bad_p = [k for k in per if k in pkm and abs(per[k] - pkm[k]) > 1e-12 + 1e-9 * pkm[k]]
    return {'n_rows': led['n'], 'dem_keys_sha256': led['dem_keys_sha256'], 'rows_sha256': _store.sha(led['rows']),
            'n_keys': len(per), 'n_pkeep_mechanisms': len(pkm), 'keys_equal': set(per) == set(pkm),
            'probability_mismatches': len(bad_p), 'ok': set(per) == set(pkm) and not bad_p}


def circuit_evidence(d: int, c: int) -> dict[str, Any]:
    from cultiv._construction import _common_interface as ci
    from cultiv._construction import _surface_finish_circuit as sfc
    from cultiv._construction import _surface_finish_decode as sfd
    from cultiv._outer import _production as prd
    t0 = time.time()
    chain = prd.evaluation_chain(d, c)
    prod = sfc.build_production(d, c, chain, harness=False, noise=True)
    timeline = sfc.production_timeline_check(prod)
    diag = sfc.c_full_diagnostics(d, c, chain, timeline['conversion_start_layer'])
    h = sfc.build_production(d, c, chain, harness=True, noise=True)
    pre = sfc.build_production(d, c, chain, harness=True, noise=True, variant='prefix_only_noise')
    suf = sfc.build_production(d, c, chain, harness=True, noise=True, variant='suffix_only_noise')
    tool_errors: dict[str, str] = {}

    def guarded(name: str, fn, fallback):
        """A tool exception of one sub-step is recorded verbatim (never hidden, never a pass)."""
        try:
            return fn()
        except (ci.ToolError, ValueError, RuntimeError, KeyError) as ex:
            tool_errors[name] = f'{type(ex).__name__}: {str(ex)[:300]}'
            return fallback
    pmc = guarded('preparation_mask_contract', lambda: sfc.preparation_mask_contract(d, c, h, pre, suf),
                  {'judgement_A': {'counts': {}, 'unresolved': [], 'replacement_candidates': []}, 'B1': False, 'B2': False,
                   'B3': False, 'B4': False, 'B1_alignment': None, 'B2_detail': None, 'B3_mechanisms_flipping_prep': None,
                   'B4_detail': None, 'policy_adopted_cell': False})
    try:
        ysr = sfc.y_sign_reconciliation(d, c, chain, b1_ok=pmc.get('B1'))
    except (ci.ToolError, ValueError) as ex:
        ysr = {'status': 'unresolved', 'reasons': [f'unresolved: tool {type(ex).__name__}: {str(ex)[:200]}']}
    fmap, _ = sfc.fixed_detector_map(h['stream'])
    s = sfc.production_sampler(d)
    n_ic_c = len(s.e2e_ic_det_per_corner[c])

    def map_ref(sel: Iterable[int]) -> list[int]:
        out: list[int] = []
        for i in sorted(sel):
            if i < n_ic_c:
                out.append(fmap[int(s.e2e_ic_det_per_corner[c][i])])
            elif i < n_ic_c + h['fixed']['suffix_detectors']:
                out.append(fmap[h['fixed']['ic_detectors'] + (i - n_ic_c)])
        return out
    mapped = map_ref(s.escape_decoders[c].postselected_detectors)
    ref_dem = s.e2e_noisy_local_circuits[c].detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)
    ref_cls = sfd.classify_detectors(ref_dem)
    rule_mapped = map_ref(ref_cls['postselected'])
    hidden_mapped = map_ref(set(ref_cls['p1_hidden']) | set(ref_cls['p3_obs_pairs']))
    aud = sfc.decoder_audit_payload(h, mapped, h['declared_observable'], built_pre=pre, built_suf=suf,
                                    rule_mapped=rule_mapped, hidden_mapped=hidden_mapped)
    pk, ledger = aud.pop('_decoder', None), aud.pop('_ledger', None)
    aud.pop('_t0', None)
    # the ORIGINAL flattened DEM (the decoder audit already records a DEM failure as decode_available = False)
    dem_full = guarded('original_dem', lambda: h['circuit'].detector_error_model(allow_gauge_detectors=False), None)
    fixed_set = set(fmap.values())
    new_region = sorted(k for k in range(h['circuit'].num_detectors) if k not in fixed_set)
    single = _decoder.cell_single_mechanism_records(pk, mapped) if pk is not None else {'decoded': False}
    corr = (original_ledger_correspondence(dem_full, pk) if pk is not None and dem_full is not None
            else {'ok': False, 'reason': tool_errors.get('original_dem') or aud.get('reason')})
    inj = guarded('injection_table', lambda: sfc.injection_table(d, c, chain), {'rows': {}, 'harnesses': {}, 'ok': False})
    p3 = guarded('p3_table', lambda: sfc.p3_table(d, c, chain, diag), {})
    return {'chain': chain, 'timeline': timeline, 'diag': diag, 'pmc': pmc, 'ysr': ysr, 'aud': aud, 'pk': pk, 'ledger': ledger,
            'frozen': sorted(mapped), 'new_region': new_region, 'single': single, 'corr': corr, 'inj': inj, 'p3': p3,
            'tool_errors': tool_errors, 'interface_built': prod['interface_built'], 'seconds': round(time.time() - t0, 1)}


def policy_payload(st: _store.Store, d: int, c: int, ev: dict[str, Any]) -> dict[str, Any]:
    pmc = ev['pmc']
    in_mask = sorted(set(ev['frozen']) & set(ev['new_region']))
    rs = retry_streams_checked(st, d, c)
    row = {'judgement_A_counts': pmc['judgement_A']['counts'], 'judgement_A_unresolved': pmc['judgement_A']['unresolved'],
           'judgement_A_replacement_candidates': pmc['judgement_A']['replacement_candidates'],
           'B1': bool(pmc['B1']), 'B2': bool(pmc['B2']), 'B3': bool(pmc['B3']), 'B4': bool(pmc['B4']),
           'B1_alignment': pmc['B1_alignment'], 'B2_detail': pmc['B2_detail'], 'B3_mechanisms_flipping_prep': pmc['B3_mechanisms_flipping_prep'],
           'B4_detail': pmc['B4_detail'], 'frozen_mask_size': len(ev['frozen']), 'frozen_mask_sha256': _store.sha(ev['frozen']),
           'interface_observables_in_mask': in_mask, 'no_interface_postselection': not in_mask,
           'draft_policy_adopted_cell': pmc['policy_adopted_cell'], 'retry_streams': rs, 'retry_streams_checked': rs['ok'],
           'chain': ev['chain'], 'interface_built': ev['interface_built'], 'production_timeline': ev['timeline'],
           'tool_errors': ev['tool_errors']}
    row['policy_adopted_cell'] = _policy.policy_adopted_cell(row)
    row['status'] = 'complete' if row['policy_adopted_cell'] else 'not_adopted'
    return _strip(row)


def pack_ledger(ledger: dict[str, Any]) -> dict[str, str]:
    """The P-keep ledger (hundreds of thousands of mechanisms) stored compactly: zlib + base64 of its canonical
    JSON, with the SHA-256 of that JSON."""
    raw = json.dumps(ledger, sort_keys=True, separators=(',', ':'), default=str).encode()
    return {'zlib_b64': base64.b64encode(zlib.compress(raw, 9)).decode(), 'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}


def unpack_ledger(packed: dict[str, Any]) -> dict[str, Any] | None:
    """The stored ledger, or None when its digest does not match (a corrupted / forged ledger)."""
    raw = zlib.decompress(base64.b64decode(packed['zlib_b64']))
    if hashlib.sha256(raw).hexdigest() != packed.get('sha256'):
        return None
    return json.loads(raw)


def decoder_payload(ev: dict[str, Any]) -> dict[str, Any]:
    from cultiv._construction import _surface_finish_decode as sfd
    aud, pk, ledger = ev['aud'], ev['pk'], ev['ledger']
    pks = aud.get('pkeep') or {}
    ledger = json.loads(json.dumps(ledger, default=str)) if ledger else None       # the stored (JSON) form is verified
    rec = sfd.verify_ledger(ledger, expected_n=(aud.get('provenance') or {}).get('n_full')) if ledger else None
    out = {'audit': aud, 'pkeep_ledger': pack_ledger(ledger) if ledger else None, 'ledger': {'original_dem': ev['corr']},
           'dem_keys_sha256': ev['corr'].get('dem_keys_sha256'), 'pkeep_dem_keys_sha256': (ledger or {}).get('dem_keys_sha256'),
           'ledger_recomputed': rec, 'g_read_verified': bool(pks.get('read_cert_failures') == 0 and (pks.get('load_audit') or {}).get('ok')),
           'decoder_available': bool(aud.get('decode_available')),
           'decoder_available_rederived': sfd.pkeep_available(aud, rec) if rec is not None else False,
           'single_mechanism': ev['single'], 'oracle_mismatch': (ev['single'].get('oracle') or {}).get('mismatch'),
           'frozen_mask_sha256': _store.sha(ev['frozen']), 'tool_errors': ev['tool_errors']}
    return _strip(out)


def injection_payload(ev: dict[str, Any]) -> dict[str, Any]:
    inj, p3, ysr = ev['inj'], ev['p3'], ev['ysr']
    pks = (ev['aud'].get('pkeep') or {})
    bounds, unverified = {}, {}
    for src in ('graphlike', 'heuristic'):
        r = p3.get(src) or {}
        if r.get('status') == 'upper_bound_reinjected':
            bounds[src] = {'value': r.get('weight'), 'reinjection_verified': bool((r.get('reinjection') or {}).get('verified')),
                           'reinjection': r.get('reinjection'), 'label': 'P3', 'faults': r.get('faults')}
        else:
            unverified[src] = {k: r.get(k) for k in ('status', 'weight', 'reason')}
    table = {'injection_rows': {k: {kk: v.get(kk) for kk in ('response', 'expected', 'detectors_fired', 'observable_flipped',
                                                              'weight', 'as_expected', 'error')} for k, v in inj['rows'].items()},
             'harnesses': inj.get('harnesses'), 'harness_deterministic': {k: (v or {}).get('deterministic') if isinstance(v, dict) else None
                                                                          for k, v in (inj.get('harnesses') or {}).items()},
             'y_status': ysr.get('status'), 'y_sign_reconciliation': ysr, 'p3_sources_evaluated': sorted(set(bounds) | set(unverified)),
             'p3_bounds': bounds, 'p3_unverified': unverified, 'p3_upper_bound': p3.get('upper_bound'),
             'p3_p2_counterexamples': p3.get('p2_counterexamples', 0), 'p3_p2_consistency': p3.get('p2_consistency'),
             'N0': {'count': pks.get('N0'), 'probability': pks.get('N0_probability'), 'used_as_verdict': False},
             'parallel_obs_conflict': {'count': pks.get('parallel_obs_conflicts'), 'used_as_verdict': False},
             'label_p3': 'P3 evidence (re-injected upper bounds); never P2', 'tool_errors': ev['tool_errors']}
    table['as_expected'] = not _injection.table_problems(dict(table, as_expected=None))
    return _strip({'table': table, 'c_full_diagnostics': ev['diag'], 'chain': ev['chain'], 'interface_built': ev['interface_built']})


def circuit_node(st: _store.Store, d: int, c: int) -> dict[str, Any]:
    keys = {'policy': {'d': d, 'c': c}, 'decoder': {'d': d, 'c': c}, 'injection': {'d': d, 'c': c, 'kind': 'table'}}
    if all(st.get(k, v) is not None for k, v in keys.items()):
        return {'resumed': True}
    t0 = time.time()
    ev = circuit_evidence(d, c)
    for kind, payload in (('decoder', decoder_payload(ev)), ('injection', injection_payload(ev)), ('policy', policy_payload(st, d, c, ev))):
        if st.get(kind, keys[kind]) is None:
            st.put(kind, keys[kind], payload)
    from cultiv._outer import _provenance as pv
    _store.progress({'node': 'circuit', 'cell': f'd{d}-c{c}', 'seconds': round(time.time() - t0, 1),
                     'single_mechanism_counts': (ev['single'] or {}).get('counts')}, pv.V2_PROGRESS_DIR)
    return {'resumed': False}


def circuit_entry(d: int, c: int) -> dict[str, Any]:
    """Snapshot entry (evaluation chain).  The policy record reads the connection records of the cell (k = 0..6),
    so those are its inputs; decoder / injection records carry the same input set (over-approximation)."""
    return circuit_node(_store.current(writes={'policy', 'decoder', 'injection'}), d, c)
