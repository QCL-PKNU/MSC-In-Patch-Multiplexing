"""Generator node bodies (stage B, v2 store; resumable and deterministic).

Every ``*_entry`` function runs inside an execution snapshot process (``_run_test.py`` launches it through
``_snapshot_bootstrap``); it opens the current-record view of the v2 store (``_store.current``), skips records that
are current already (resume) and writes new records bound to the snapshot and to the records they were derived
from.  Payloads carry no timings (timings go to ``code/.outer_locks/v2/progress.jsonl``).  Nodes never assert
scientific outcomes.

Connection records (kind ``connection``, key {d, c, attempts}): the plan-08 R2 payload of ``_contract`` (fork
``production_symbolic_refs``: ``certificate_v2`` = the two-section certificate and the REF_NT production contract;
k = 0 with the six final-entry negatives) on the explicit chain, plus the R1 / R6 evidence of the same retry stream
(every attempt's prefix projection, padding ledger, retry-stream verification, schedule digest) and auxiliary
cross-checks.  ``chain_ref`` 'evaluation' (input digests {}) or ``selection:<digest>`` (input digests
{'selection': digest of the selection record}), exactly as ``_contract.required_items`` requires.
"""

from __future__ import annotations

import time
from typing import Any

import stim

from cultiv._outer import _store
from cultiv._outer import _provenance as pv

PROGRESS_DIR = pv.V2_PROGRESS_DIR


def progress(event: dict[str, Any]) -> None:
    from cultiv._outer import _snapshot_bootstrap as sb
    act = sb.active()
    _store.progress(dict(event, snapshot_id=None if act is None else act['sid'][:16]), PROGRESS_DIR)


def freeze_node(st) -> dict[str, Any]:
    from cultiv._outer import _freeze
    rec = _freeze.write_freeze_record_once()
    key = {'record_combined': rec['combined']}
    if st.get('freeze', key) is None:
        st.put('freeze', key, {'counts': rec['counts'], 'combined': rec['combined'], 'git_diff': _freeze.git_diff_against_baseline()})
    for d in (3, 5):
        if st.get('internal_config', {'d': d}) is None:
            st.put('internal_config', {'d': d}, _freeze.internal_configuration(d))
    return {'freeze': key}


def audit_node(st) -> dict[str, Any]:
    from cultiv._outer import _audit
    key = {'items': list(_audit.ITEMS)}
    old = st.get('audit', key)
    if old is not None:
        return old
    res = _audit.audit()
    st.put('audit', key, res)
    return res


def injection_fixtures_node(st) -> dict[str, Any]:
    from cultiv._construction import _surface_finish_circuit as sfc
    from cultiv._outer import _audit
    key = {'kind': 'draft_fixtures'}
    old = st.get('injection', key)
    if old is not None:
        return old

    def p3_p2():
        # the draft returns per-row 'ok' only (no top-level flag): the verdict is derived from every row
        r = sfc.p3_p2_fixtures()
        return dict(r, ok=all(v.get('ok') for v in r.values() if isinstance(v, dict)))
    res = {'draft_fixtures': {'p3_fixtures': _audit._run(sfc.p3_fixtures), 'p3_p2_fixtures': _audit._run(p3_p2),
                              'y_reconciliation_fixtures': _audit._run(sfc.y_reconciliation_fixtures)},
           'scope': 'tool fixtures only; the per-cell all8 Y / ZZ tables and P3 bounds are separate records'}
    st.put('injection', key, res)
    return res


# ── connection / retry (R1 / R2 / R6 stream evidence) ─────────────────────

def _attempt_projection(s, pos, d: int, k: int, A: int) -> dict[str, Any]:
    from cultiv._outer import _freeze
    proj: dict[str, Any] = {'rows': {}, 'problems': []}
    for j in range(k + 1):
        att = []
        for li in range(j * A, (j + 1) * A):
            att += list(s.layers[li]) + ([stim.CircuitInstruction('TICK', [])] if li < (j + 1) * A - 1 else [])
        pr = _freeze.prefix_projection(att, pos, d)
        proj['rows'][j] = {'padding_ops_before_b_open': pr['padding_ops_before_b_open'],
                           'equal': all(r['equal'] for r in pr['rows'].values())}
        proj['problems'] += [f'attempt {j}: {x}' for x in pr['problems']]
    return proj


def connection_records(st, d: int, c: int, chain: dict[str, Any], *, chain_ref: str = 'evaluation',
                       input_digests: dict[str, str] | None = None) -> dict[str, Any]:
    """Connection records k = 0..6 of (d, c, chain) and the cell's retry record; resumable per k."""
    from cultiv._outer import _connection as cn
    from cultiv._outer import _contract
    from cultiv._outer import _freeze
    from cultiv._outer import _retry
    dig = dict(input_digests or {})
    built = _contract.build_production_symbolic(d, c, chain, harness=False, noise=False)
    spec = _contract.production_spec_v2(d, c, chain, built=built)
    nt = frozenset(built['roles']['N_T'])
    pos = dict(built['coords'])
    A = spec.boundaries['B_open']
    streams = {}
    for k in _retry.K_RANGE:
        t0 = time.time()
        s, rep = _retry.retry_spec(spec, k, nt)
        rep.pop('failed_records', None)
        streams[k] = rep
        key = _contract.connection_key(d, c, k)
        if st.get('connection', key, chain_ref) is not None:
            continue
        base = cn.certificate(s)
        cv2 = _contract.certificate_v2(s, base=base)
        neg = _contract.final_entry_negatives(s, base) if k == 0 else None
        p = _contract.payload(cv2, neg, chain)
        # R1 / R6 / R9 evidence of the same stream (never part of the R2 verdict fields compared by the acceptance)
        p['certificate'] = strip_volatile(cn.public(base))
        p['prefix_projection'] = _attempt_projection(s, pos, d, k, A)
        p['padding_ledger'] = _freeze.padding_ledger(s.layers, pos, d, s.boundaries['B_open'])
        p['retry_stream'] = {kk: v for kk, v in rep.items() if kk != 'restart_rule'}
        p['stream_layers_sha256'] = _store.sha(_retry.canon_layers(s.layers))
        if k == 0:
            p['noisy_prefix_projection'] = noisy_prefix_projection(d, c, chain)
            p['auxiliary'] = {'interface_false_y_readout': strip_volatile(cn.interface_false_crosscheck(d, c, chain)),
                              'interface_false_xz_contract': strip_volatile(cn.interface_false_contract(d, c, chain)),
                              'legacy_negatives': strip_volatile(cn.production_negatives(s, base)),
                              'role': 'auxiliary cross-checks (plan R2); the verdict is certificate_v2'}
        st.put('connection', key, strip_volatile(p), chain_ref=chain_ref, input_digests=dig)
        progress({'node': 'connection', 'cell': f'd{d}-c{c}', 'k': k, 'chain_ref': chain_ref[:24], 'ok': p['ok'],
                  'n_problems': len(p['problems']), 'seconds': round(time.time() - t0, 1)})
    rkey = {'d': d, 'c': c, 'chain': chain}
    if st.get('retry', rkey, chain_ref) is None:
        payload = {'streams': strip_volatile(streams), 'attempt_layers': A,
                   'restart_negative': strip_volatile(_retry.restarted_nt_negative(spec, 1, nt)),
                   'phi_proof_status': _retry.PHI_PROOF_STATUS, 'ok': False,
                   'open_items': ['Φ1-Φ6 / Ψ on the actual windows: separate phi records (R6)']}
        st.put('retry', rkey, payload, chain_ref=chain_ref, input_digests=dig)
    return {'d': d, 'c': c, 'chain_ref': chain_ref}


def noisy_prefix_projection(d: int, c: int, chain) -> dict[str, Any]:
    """Lossless projection of the NOISY production prefix (noise channels, measurement flips and IC annotations
    kept) of the k = 0 stream against the sampler's noisy merged prefix."""
    from cultiv._construction import _surface_finish_circuit as sfc
    from cultiv._outer import _freeze
    b = sfc.build_production(d, c, chain, harness=False, noise=True)
    A = next(s for s in b['segments'] if s['label'] == 'IC_prefix')['layers'][1]
    insts, ticks = [], 0
    for inst in b['circuit'].flattened():
        if inst.name == 'TICK':
            ticks += 1
            if ticks == A:
                break
        insts.append(inst)
    pr = _freeze.prefix_projection(insts, dict(b['coords']), d, noiseless=False)
    return {'equal': all(r['equal'] for r in pr['rows'].values()), 'padding_ops_before_b_open': pr['padding_ops_before_b_open'],
            'problems': pr['problems'], 'compared': 'noise channels, measurement flip arguments, detectors and records'}


VOLATILE = frozenset({'seconds', 'solver_seconds', 'timing'})


def strip_volatile(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: strip_volatile(v) for k, v in x.items() if k not in VOLATILE}
    if isinstance(x, (list, tuple)):
        return [strip_volatile(v) for v in x]
    return x


# ── snapshot entries ──────────────────────────────────────────────────────

def freeze_entry() -> dict[str, Any]:
    return freeze_node(_store.current(writes={'freeze', 'internal_config'}))


def audit_entry() -> dict[str, Any]:
    res = audit_node(_store.current(writes={'audit'}))
    return {'verdicts': {k: r.get('verdict') for k, r in res.get('rows', {}).items()}}


def injection_fixtures_entry() -> dict[str, Any]:
    res = injection_fixtures_node(_store.current(writes={'injection'}))
    return {k: v.get('ok') for k, v in res['draft_fixtures'].items()}


def connection_entry(d: int, c: int) -> dict[str, Any]:
    """Evaluation chain of (d, c): connection k = 0..6 and the retry record."""
    from cultiv._outer import _production as prd
    return connection_records(_store.current(writes={'connection', 'retry'}), d, c, prd.evaluation_chain(d, c))


def selected_connection_entry(d: int, c: int) -> dict[str, Any]:
    """Selected (C_full-conditional) chain of (d, c) from the CURRENT selection record of dcolor d."""
    from cultiv._outer import _contract
    st = _store.current(writes={'connection', 'retry'})
    sel = selection_of(st, d)
    if sel is None:
        raise RuntimeError(f'd{d}: no current selection with a C_full-conditional bundle; nothing to certify')
    ch, why = _contract.bundle_chain(sel['payload']['bundle'], c)
    if ch is None:
        raise RuntimeError(f'd{d} c{c}: {why}')
    return connection_records(st, d, c, ch, chain_ref=_contract.selection_chain_ref(sel['payload']['selection_digest']),
                              input_digests={'selection': sel['digest']})


def selection_of(st, d: int) -> dict[str, Any] | None:
    """The current selection record of dcolor d with its bundle, or None (no record / no bundle)."""
    env = st.env('selection', {'d': d})
    if env is None or not (env['payload'].get('bundle') and env['payload'].get('selection_digest')):
        return None
    return {'digest': st.digest_of('selection', {'d': d}), 'payload': env['payload']}


def manifest_entry() -> dict[str, Any]:
    from cultiv._outer import _artifacts
    st = _store.current(writes={'status'})
    stat = _artifacts.status(st)
    st.put('status', {'kind': 'derived_status'}, stat)
    st.store.write_manifest()
    return {'full_goal_complete': stat['full_goal_complete'], 'blockers': stat['blockers']}
