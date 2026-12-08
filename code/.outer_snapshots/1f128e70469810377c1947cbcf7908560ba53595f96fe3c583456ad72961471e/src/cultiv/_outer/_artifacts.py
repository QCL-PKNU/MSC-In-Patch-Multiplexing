"""R11 inventory / R12 status derivation.

``status(store)`` derives every status line from the stored records only (never from a stored status):

* ``stage_status``: per stage (freeze, internal configuration, audit, retry, connection development / final,
  policy, decoder, injection / P3, cells / dimensions, P2 comparison, packing, resources) one of
  ``complete`` / ``incomplete`` / ``not_generated`` with its reasons;
* ``full_goal_complete`` is true only if, for an adopted bundle, all eight cells satisfy every R12 condition:
  approved P2 C_pre, six-phase C_full and output distance >= 15; Phi proof + P1-P5; R2 section 1 and section 2
  with the record contract at every phase / retry boundary; R7 ``policy_adopted_cell`` and decoder_available;
  R8; R9; R10.  C_full unresolved (the approved P2 asynchronous mapping is an open user decision) forces false.
"""

from __future__ import annotations

from typing import Any

from cultiv._outer import CELLS
from cultiv._outer import _store

C_FULL_STATUS = 'unresolved_user_decision (approved P2 asynchronous mapping; comparison-first, plan-26 / 2026-11-06)'
REQUIRED_RETRY_K = tuple(range(0, 7))


def _by_cell(store: _store.Store, kind: str) -> dict[tuple, list[tuple[dict, Any]]]:
    out: dict[tuple, list] = {}
    for k, p in _store.payloads(store, kind):
        out.setdefault((k.get('d'), k.get('c')), []).append((k, p))
    return out


def status(store: _store.Store | None = None) -> dict[str, Any]:
    st = store if store is not None else _store.current()
    stages: dict[str, dict[str, Any]] = {}

    def stage(name, ok, reasons, evidence=None):
        stages[name] = {'status': 'complete' if ok else ('not_generated' if evidence == 0 else 'incomplete'),
                        'reasons': reasons, 'n_records': evidence}

    fr = list(_store.payloads(st, 'freeze'))
    stage('R0_freeze', bool(fr) and all(p['git_diff'].get('empty', False) for _, p in fr), [] if fr else ['freeze record not generated'], len(fr))
    ic = {k['d'] for k, _ in _store.payloads(st, 'internal_config')}
    stage('R1_internal_configuration', ic == {3, 5}, [] if ic == {3, 5} else [f'missing dcolor {sorted({3, 5} - ic)}'], len(ic))
    au = list(_store.payloads(st, 'audit'))
    from cultiv._outer import _audit, _obligations
    au_reasons = [] if au else ['audit not generated']
    for _, p in au:
        au_reasons += _audit.audit_problems(p)
        au_reasons += [f'{k}: defect without a registered fork' for k, r in p['rows'].items()
                       if r['verdict'] == 'defect' and not _audit.forks_cover(p['rows'])]
        au_reasons += _obligations.open_obligations(p, st)[0]
    stage('R3_audit', not au_reasons, au_reasons[:12], len(au))
    # R2 (plan-08): the certificate_v2 records (two sections + REF_NT production contract, k = 0 with the six
    # final-entry negatives), re-derived from their rows (``_contract.stored_problems``); evaluation chain (tool /
    # development line) and the selected chain of the current selection (final line) are separate stages
    from cultiv._outer import _contract
    sels = {}
    for d in (3, 5):
        e = st.env('selection', {'d': d}) if hasattr(st, 'env') else None
        if e is not None and e['payload'].get('bundle') and e['payload'].get('selection_digest'):
            sels[d] = {'digest': st.digest_of('selection', {'d': d}), 'payload': e['payload']}
        else:
            sels[d] = None
    items, sel_probs = _contract.required_items(sels)
    for line, want_eval in (('R2_connection_evaluation_chain', True), ('R2_connection_selected_chain', False)):
        reasons, n = ([] if want_eval else list(sel_probs)), 0
        for it in items:
            if (it['chain_ref'] == 'evaluation') != want_eval:
                continue
            tag = f"d{it['d']} c{it['c']} k{it['k']}"
            p = st.get('connection', _contract.connection_key(it['d'], it['c'], it['k']), it['chain_ref']) if hasattr(st, 'env') else None
            if p is None or 'production_contract_v2' not in p:
                reasons.append(f'{tag}: certificate_v2 record not generated')
                continue
            n += 1
            reasons += _contract.stored_problems(tag, p)
            if not p.get('ok'):
                reasons.append(f'{tag}: certificate_v2 fails ({len(p.get("problems", []))} problems)')
            if it['k'] == 0:
                reasons += _contract.negatives_problems(tag, p.get('contract_negatives'))
        stage(line, not reasons, reasons[:12], n)
    phi = {(k.get('d'), k.get('c')): p for k, p in _store.payloads(st, 'phi')}
    phi_reasons = [f'd{d} c{c}: actual Φ1-Φ6 / Ψ record not generated' for d, c in CELLS if (d, c) not in phi]
    phi_reasons += [f'd{d} c{c}: Φ / Ψ premises not established' for (d, c), p in phi.items() if not p.get('ok')]
    stage('R6_phi_actual', not phi_reasons, phi_reasons[:12], len(phi))
    rt = list(_store.payloads(st, 'retry'))
    rt_ok = bool(rt) and all(p.get('ok') for _, p in rt) and any(p.get('phi_proof_status') == 'proved' for _, p in rt)
    stage('R6_retry_phi', rt_ok, [] if rt_ok else ['retry streams / Phi premises incomplete (see retry records; N_T detector '
                                                     'regeneration and the general Phi proof obligations are open)'], len(rt))
    # per-cell evidence: re-derived from the detailed rows with the acceptance problem functions (never a stored flag)
    from cultiv._outer import _cells, _injection, _policy
    per_cell = {'R7_policy': ('policy', lambda p: _policy.policy_problems(p) + ([] if _policy.policy_adopted_cell(p) else ['not adopted'])),
                'R7_decoder': ('decoder', lambda p: [f'missing {f}' for f in ('ledger', 'dem_keys_sha256', 'g_read_verified', 'decoder_available')
                                                     if f not in p] + ([] if p.get('decoder_available') else ['decoder not available'])
                               + ([] if p.get('g_read_verified') else ['G_read not verified'])
                               + ([f'oracle mismatch {p.get("oracle_mismatch")}'] if p.get('oracle_mismatch') else [])),
                'R8_injection_p3': ('injection', lambda p: (_injection.table_problems(p['table'])
                                                            + [f'{h} injection rows missing' for h in ('Y', 'ZZ')
                                                               if not any(k.startswith(f'{h}:') for k in p['table'].get('injection_rows', {}))])
                                    if 'table' in p else ['no table']),
                'R4_cells': ('cell', lambda p: _cells.cell_problems(p) + ([] if p.get('cell_ok') else ['cell not adopted']))}
    for name, (kind, probs_of) in per_cell.items():
        rows = {k: p for k, p in _by_cell(st, kind).items() if k[1] is not None}
        reasons = []
        for d, c in CELLS:
            recs = rows.get((d, c), [])
            if not recs:
                reasons.append(f'd{d} c{c}: no {kind} evidence')
            for _, p in recs:
                reasons += [f'd{d} c{c}: {x}' for x in probs_of(p)]
        stage(name, not reasons, reasons[:12], sum(len(v) for v in rows.values()))
    # per-dcolor bundle evidence (keyed by d only), re-derived from the detailed rows
    from cultiv._outer import DCOLORS
    per_d = {'R4_selection': ('selection', lambda p: list(p.get('verify_problems', ['verify list missing']))
                              + ([] if p.get('adopted_bundle') else ['no common size adopted (C_full unresolved)'])),
             'R5_p2_comparison': ('p2_comparison', lambda p: _cells.p2_comparison_problems(p.get('rows', [])) + ([] if p.get('rows') else ['empty'])
                                  + (['coverage: chains after the first unresolved chain of a unit carry no D-glob / D-code']
                                     if 'stops at the first chain' in str(p.get('coverage_scope', '')) else [])),
             'R9_packing': ('packing', lambda p: list(p.get('collisions', ['collision list missing'])) + [
                 f'{k} not established' for k in ('projection_equal', 'cross_unit_mechanisms_zero', 'prefix_equal', 'r2_recomputed_equal')
                 if p.get(k) is not True] + ([] if (p.get('r9_status') or {}).get('R9_complete') else
                                             [f"R9_complete false (scope {(p.get('r9_status') or {}).get('scope')})"])),
             'R10_resources': ('resources', lambda p: _resource_reasons(p))}
    for name, (kind, probs_of) in per_d.items():
        recs = {k.get('d'): p for k, p in _store.payloads(st, kind) if k.get('c') is None}
        reasons = []
        for d in DCOLORS:
            if d not in recs:
                reasons.append(f'd{d}: no {kind} evidence')
            else:
                reasons += [f'd{d}: {x}' for x in probs_of(recs[d])]
        stage(name, not reasons, reasons[:12], len(recs))
    blockers = [f'{k}: {v["status"]}' for k, v in stages.items() if v['status'] != 'complete']
    blockers.append(f'C_full: {C_FULL_STATUS}')
    return {'stage_status': stages, 'C_full': C_FULL_STATUS, 'adopted_bundle': None,
            'full_goal_complete': False if blockers else True, 'blockers': blockers,
            'labels': {'distance_15': 'never claimed for an individual internal d3 / d5 IC',
                       'finite_failures': 'a failure inside a finite family is not a global impossibility',
                       'resources': 'IC-conditioned accounting; not an error-free output cost',
                       'statistics': 'internal Clifford IC statistics are not outer performance'}}


def _resource_reasons(p: dict[str, Any]) -> list[str]:
    from cultiv._outer import _cost
    out = [] if p.get('rows') else ['ledger missing']
    out += _cost.ledger_problems(p) + list(p.get('problems', []))
    if not p.get('comparison_rows'):
        out.append('no comparison rows: no certified configuration')
    return out


def status_problems(stored: dict[str, Any], derived: dict[str, Any]) -> list[str]:
    """A stored status must equal the derivation; a hidden failure (complete flag with a failed stage) is a
    forgery."""
    probs = []
    if stored.get('full_goal_complete') != derived['full_goal_complete']:
        probs.append('full_goal_complete differs from the derivation')
    for k, v in derived['stage_status'].items():
        if stored.get('stage_status', {}).get(k, {}).get('status') != v['status']:
            probs.append(f'stage {k}: stored {stored.get("stage_status", {}).get(k, {}).get("status")} != derived {v["status"]}')
    if stored.get('full_goal_complete') and (stored.get('C_full') != 'adopted' or stored.get('blockers')):
        probs.append('full_goal_complete with C_full unresolved or open blockers')
    return probs
