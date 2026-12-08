"""S7 / S8 evidence: cell conversions, the nine approved dimensions x four winners, cell records, the common-size
selection and the P2 vs P2-T (D-glob / D-code) comparison.  Generator bodies (called from ``_run_test.py``).

Every unit is computed by read-only draft functions on explicit inputs (never ``chain_for_cell`` / ``read_data``):

* ``conversions``  ``sf.evaluate_cell_conversions(d, c)`` (every conversion candidate; r_conv = 2 and 15);
* ``dimension``    one (winner c, finished dimension W x H) unit of the approved search:
                   ``_surface_finish_bundle._winner_job`` on the stored conversion rows of that dimension
                   (E0-E3 eliminations on the chain's actual target, D0 / D1 / D2 normalisation domains, C_pre,
                   identity, output, IF-3 instrument and the C_full D-glob / D-code diagnostics of the six N_T
                   phases).  Every unit of every dimension is evaluated (no stop at an adopted / unresolved
                   dimension) and stored atomically as it completes (resume skips stored units);
* ``cell``         the nine dimension rows of one winner (status passed / failed / unresolved, minimality
                   re-derived by ``_cells``); C_full stays ``unresolved_user_decision`` so no cell is adopted;
* ``selection``    the common-size table of one dcolor (``sf.common_size_table`` re-derived);
* ``p2_comparison`` one row per (chain, N_T phase, observable) C_full window: D-glob / D-code values, location
                   inclusion, detector / observable map identity, d_glob <= d_code, plus single-code windows.

Winner search scope (stage B): every unit runs the registered fork ``_search.winner_dimension_status_all`` (the
draft's order, eliminations and chain evaluation, but no stop at the first chain neither eliminated nor
certified; the winner verdict is replayed with the draft rule), so every chain carries its C_pre / identity /
output / instrument / C_full D-glob / D-code evidence.  The selection record carries both the approved
common-size table (no adoption while C_full is unresolved) and the C_full-conditional bundle
(``_search.conditional_bundle``; label ``conditional_on_C_full_decision``, never an adoption).

Entries (``*_entry``) run in an execution snapshot process (``_run_test.py``); records are written to the v2
store bound to their inputs (``_provenance.View``); dimension units carry the identities of the spawn workers that
computed them.
"""

from __future__ import annotations

import concurrent.futures
import multiprocessing
import os
import time
from typing import Any

from cultiv._outer import CORNERS, DCOLORS
from cultiv._outer import _cells
from cultiv._outer import _store

STATUS_OF_WINNER = {'adopted': 'passed', 'failed': 'failed', 'unresolved': 'unresolved'}
SEARCH_SCOPE = ('fork winner_dimension_status_all: draft unit order, E0-E3 only, every chain evaluated (no stop); winner '
                'verdict replayed with the draft rule')
WORKERS = 16


def dimensions() -> list[tuple[int, int]]:
    from cultiv._construction import _surface_finish as sf
    return list(sf.DIMENSIONS)


def dim_key(wh: tuple[int, int]) -> str:
    return f'{wh[0]}x{wh[1]}'


def strip_volatile(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: strip_volatile(v) for k, v in x.items() if k not in ('seconds', 'solver_seconds', 'timing', 'time')}
    if isinstance(x, (list, tuple)):
        return [strip_volatile(v) for v in x]
    return x


# ── conversions ───────────────────────────────────────────────────────────

def conversions_node(st: _store.Store, d: int, c: int) -> dict[str, Any]:
    from cultiv._construction import _surface_finish as sf
    key = {'d': d, 'c': c}
    old = st.get('conversions', key)
    if old is not None:
        return old
    t0 = time.time()
    res = strip_volatile(sf.evaluate_cell_conversions(d, c))
    st.put('conversions', key, res)
    _progress({'node': 'conversions', 'cell': f'd{d}-c{c}', 'n': res.get('n_evaluated'), 'seconds': round(time.time() - t0, 1)})
    return st.get('conversions', key)


# ── dimension units ───────────────────────────────────────────────────────

def _unit_job(job: tuple) -> tuple[tuple, dict[str, Any], dict[str, Any]]:
    """One (winner, dimension) unit in a spawn worker: the search fork (no chain cap) and the worker identity."""
    from cultiv._outer import _search
    from cultiv._outer import _snapshot_bootstrap as sb
    d, c, w, h, rows = job
    res = _search.unit_job((d, c, w, h, rows, None))
    return (d, c, w, h), res, sb.worker_identity()


def unit_payload(res: dict[str, Any]) -> dict[str, Any]:
    win = dict(res['win'])
    return strip_volatile({'win': win, 'transfer_log': res['transfer_log'], 'seam_records': res['seam_records'],
                           'norm_domains': res['norm_domains'], 'search_scope': SEARCH_SCOPE, 'fork': 'winner_dimension_status_all'})


def dimension_node(st: _store.Store, d: int) -> dict[str, Any]:
    """Every (dimension, winner) unit of dcolor d, in parallel worker processes; each unit is stored as soon as
    it completes (a resumed node computes only the missing units)."""
    rows_by_c = {}
    for c in CORNERS:
        conv = st.get('conversions', {'d': d, 'c': c})
        if conv is None:
            raise RuntimeError(f'd{d} c{c}: conversions not generated (run test_conversions first)')
        rows_by_c[c] = conv['candidates']
    jobs = []
    for (w, h) in dimensions():
        for c in CORNERS:
            if st.get('dimension', {'d': d, 'c': c, 'dimension': f'{w}x{h}'}) is None:
                rows = [r for r in rows_by_c[c] if tuple(r.get('e', (-1, -1))) == (w - 15, h - 15)]
                jobs.append((d, c, w, h, rows))
    # submission order only (every unit is evaluated; results do not depend on the order): the standard winner and
    # units with fewer passing conversion rows first, so that long exchanged-winner units never block short ones
    jobs.sort(key=lambda j: (j[1] != 0, sum(1 for r in j[4] if r.get('status') == 'pass'), dimensions().index((j[2], j[3])), j[1]))
    _progress({'node': 'dimension', 'd': d, 'missing_units': len(jobs), 'total_units': len(dimensions()) * len(CORNERS)})
    if jobs:
        n = min(WORKERS, os.cpu_count() or 1, len(jobs))
        with concurrent.futures.ProcessPoolExecutor(max_workers=n, mp_context=multiprocessing.get_context('spawn')) as ex:
            futs = {ex.submit(_unit_job, j): j for j in jobs}
            for f in concurrent.futures.as_completed(futs):
                (dd, c, w, h), res, ident = f.result()
                st.put('dimension', {'d': dd, 'c': c, 'dimension': f'{w}x{h}'}, unit_payload(res), workers=[ident])
                _progress({'node': 'dimension_unit', 'd': dd, 'c': c, 'dimension': f'{w}x{h}', 'status': res['win']['status'],
                           'chains_evaluated': res['win'].get('chains_evaluated'), 'seconds': res.get('seconds')})
    return {'d': d, 'computed_units': len(jobs)}


def _progress(event: dict[str, Any]) -> None:
    from cultiv._outer import _provenance as pv
    _store.progress(event, pv.V2_PROGRESS_DIR)


def dimension_row(unit: dict[str, Any] | None, wh: tuple[int, int]) -> dict[str, Any]:
    if unit is None:
        return {'status': 'unresolved', 'reason': 'not_generated', 'dimension_key': dim_key(wh)}
    win = unit['win']
    fu = win.get('first_unresolved') or {}
    row = {'status': STATUS_OF_WINNER[win['status']], 'winner_status': win['status'], 'dimension_key': dim_key(wh),
           'chains_evaluated': win.get('chains_evaluated'), 'basis_counts': win.get('basis_counts', {}),
           'n_conversion_rows': win.get('n_rows'), 'first_unresolved_reason': fu.get('reason')}
    if fu.get('reason') == 'chain budget':
        row['reason'] = 'search_limit'
    return row


# ── cells ─────────────────────────────────────────────────────────────────

def cell_payload(st: _store.Store, d: int, c: int) -> dict[str, Any]:
    dims = dimensions()
    units = {dim_key(wh): st.get('dimension', {'d': d, 'c': c, 'dimension': dim_key(wh)}) for wh in dims}
    rows = _cells.evaluate_dimensions(dims, lambda wh: dimension_row(units[dim_key(wh)], wh))
    for r in rows:
        r['dimension'] = list(r['dimension'])
    present = [all(st.get('dimension', {'d': d, 'c': cc, 'dimension': dim_key(wh)}) is not None for wh in dims) for cc in CORNERS]
    domains = {k: u['norm_domains'] for k, u in units.items() if u is not None}
    coverage = {k: {'chains_evaluated': (u or {}).get('win', {}).get('chains_evaluated'),
                    'stopped_at_first_unresolved': (u or {}).get('win', {}).get('coverage', {}).get('stopped_at_first_unresolved', True),
                    'search_scope': (u or {}).get('search_scope')} for k, u in units.items()}
    return {'dimensions': rows, 'c_full_status': _cells.C_FULL_STATUS, 'c_full_p2_pass': False, 'corners_present': present,
            'cell_ok': False, 'cell_ok_reason': 'C_full under the approved P2 is an unresolved user decision: no chain is certified',
            'normalisation_domains_D0_D1_D2': domains, 'coverage': coverage,
            'units_present': sorted(k for k, u in units.items() if u is not None)}


def cell_node(st: _store.Store, d: int, c: int) -> dict[str, Any]:
    key = {'d': d, 'c': c}
    old = st.get('cell', key)
    if old is not None:
        return old
    p = cell_payload(st, d, c)
    if len(p['units_present']) != len(dimensions()):
        raise RuntimeError(f'd{d} c{c}: dimension units missing ({len(p["units_present"])} of {len(dimensions())})')
    st.put('cell', key, p)
    return p


def cell_rederive_problems(st: _store.Store, d: int, c: int, stored: dict[str, Any]) -> list[str]:
    """The stored cell record must equal its derivation from the stored dimension units."""
    fresh = _store.sha(cell_payload(st, d, c))
    return [] if fresh == _store.sha(stored) else [f'd{d} c{c}: cell record differs from its re-derivation from the dimension units']


# ── selection ─────────────────────────────────────────────────────────────

def selection_payload(st: _store.Store, d: int) -> dict[str, Any]:
    """Common-size table from all 36 stored units (a unit that was not generated is never read as unresolved)."""
    from cultiv._construction import _surface_finish as sf
    from cultiv._outer import _search
    per_dim: dict[str, dict[int, str]] = {}
    units: dict[tuple[str, int], dict[str, Any]] = {}
    missing = []
    for wh in dimensions():
        for c in CORNERS:
            u = st.get('dimension', {'d': d, 'c': c, 'dimension': dim_key(wh)})
            if u is None:
                missing.append(f'{dim_key(wh)}/c{c}')
                continue
            per_dim.setdefault(dim_key(wh), {})[c] = u['win']['status']
            units[(dim_key(wh), c)] = u
    if missing:
        raise RuntimeError(f'd{d}: dimension units not generated: {missing[:6]} ({len(missing)} missing)')
    table = sf.common_size_table(per_dim)
    cb = _search.conditional_bundle(units, dimensions())
    return {'common_size_table': table, 'verify_problems': sf.verify_common_size_table(table), 'adopted_bundle': None
            if table['common_size_adopted'] is None else {'dimension': table['common_size_adopted']},
            'c_full_status': _cells.C_FULL_STATUS, 'scope': table['scope'],
            # C_full-conditional bundle (R4 (b)): never an adoption; R9 / R10 build only status / uncertified ledgers on it
            'label': cb['label'], 'adopted': False, 'bundle': cb['bundle'], 'selection_digest': cb['selection_digest'],
            'conditional_rows': cb['rows'], 'conditional_complete': cb['complete'], 'conditional_rule': cb['rule']}


def selection_node(st: _store.Store, d: int) -> dict[str, Any]:
    key = {'d': d}
    old = st.get('selection', key)
    if old is not None:
        return old
    p = selection_payload(st, d)
    st.put('selection', key, p)
    return p


# ── P2 vs P2-T comparison ─────────────────────────────────────────────────

def _exact(v: Any) -> int | None:
    return v.get('value') if isinstance(v, dict) and v.get('status') == 'exact' else None


def comparison_rows(src: str, c: int, chain_id: dict[str, Any], diag: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for ph, r in sorted(diag.items(), key=lambda x: int(x[0])):
        if r.get('status') not in (None, 'evaluated'):
            rows.append({'window': {'source': src, 'c': c, **chain_id, 'phase': int(ph)}, 'status': r.get('status'),
                         'reason': r.get('reason'), 'used_in_acceptance': False})
            continue
        dist = r.get('distances', {})
        dg, dc = dist.get('D-glob', {}), dist.get('D-code', {})
        obs = sorted({k for k in dg if isinstance(dg.get(k), dict)} | {k for k in dc if isinstance(dc.get(k), dict)})
        for o in obs:
            rows.append({'window': {'source': src, 'c': c, **chain_id, 'phase': int(ph), 'observable': o},
                         'd_glob': _exact(dg.get(o)), 'd_code': _exact(dc.get(o)),
                         'glob': {k: (dg.get(o) or {}).get(k) for k in ('status', 'value', 'L', 'U')},
                         'code': {k: (dc.get(o) or {}).get(k) for k in ('status', 'value', 'L', 'U')},
                         'locations': r.get('locations'), 'noiseless_identical': r.get('noiseless_identical'),
                         'detector_map_identical': r.get('detector_map_identical'),
                         'observable_map_identical': r.get('observable_map_identical'),
                         'd_glob_le_d_code_flag': r.get('d_glob_le_d_code'), 'single_code_window': False, 'used_in_acceptance': False})
    return rows


def p2_comparison_payload(st: _store.Store, d: int) -> dict[str, Any]:
    from cultiv._construction import _surface_finish_timeline as sft
    rows: list[dict[str, Any]] = []
    windows_without_diag = []
    for wh in dimensions():
        for c in CORNERS:
            u = st.get('dimension', {'d': d, 'c': c, 'dimension': dim_key(wh)})
            if u is None:
                windows_without_diag.append({'c': c, 'dimension': dim_key(wh), 'reason': 'unit not generated'})
                continue
            for ch in u['win'].get('chains', []):
                cid = {'dimension': dim_key(wh), 'cid': ch.get('cid'), 'rid': ch.get('rid')}
                cf = ch.get('C_full', {})
                if cf.get('status') == 'evaluated':
                    rows += comparison_rows('dimension_unit', c, cid, cf.get('diagnostics', {}))
                else:
                    windows_without_diag.append({'c': c, **cid, 'reason': cf.get('status')})
    for c in CORNERS:
        circ = st.get('injection', {'d': d, 'c': c, 'kind': 'table'})
        diag = (circ or {}).get('c_full_diagnostics')
        if diag:
            rows += comparison_rows('evaluation_chain_production_phase', c, {'chain': 'evaluation'}, diag.get('rows', {}))
    single = sft.timeline_fixtures()
    rows.append({'window': {'source': 'single_code_window_fixture'}, 'single_code_window': True,
                 'd_glob': None, 'd_code': None, 'single_code_circuits_equal': single['single_code_equal']['ok'],
                 'used_in_acceptance': False})
    return {'rows': rows, 'windows_without_c_full_diagnostics': windows_without_diag,
            'acceptance_status': _cells.C_FULL_STATUS, 'label': 'diagnostic only; never enters acceptance or completion',
            'coverage_scope': SEARCH_SCOPE, 'timeline_fixtures_ok': single['ok']}


def p2_comparison_node(st: _store.Store, d: int) -> dict[str, Any]:
    key = {'d': d}
    old = st.get('p2_comparison', key)
    if old is not None:
        return old
    p = p2_comparison_payload(st, d)
    gaps = [w for w in p['windows_without_c_full_diagnostics'] if w.get('reason') == 'unit not generated']
    if gaps:
        raise RuntimeError(f'd{d}: {len(gaps)} dimension units not generated; the comparison is built from all units only')
    st.put('p2_comparison', key, p)
    return p


# ── snapshot entries ──────────────────────────────────────────────────────

def conversions_entry(d: int, c: int) -> dict[str, Any]:
    res = conversions_node(_store.current(writes={'conversions'}), d, c)
    return {'n_evaluated': res.get('n_evaluated')}


def dimension_entry(d: int) -> dict[str, Any]:
    return dimension_node(_store.current(writes={'dimension'}), d)


def cell_entry(d: int, c: int) -> dict[str, Any]:
    p = cell_node(_store.current(writes={'cell'}), d, c)
    return {'statuses': [r['status'] for r in p['dimensions']]}


def selection_entry(d: int) -> dict[str, Any]:
    p = selection_node(_store.current(writes={'selection'}), d)
    return {'adopted_bundle': p['adopted_bundle'], 'conditional_bundle': p.get('bundle')}


def p2_comparison_entry(d: int) -> dict[str, Any]:
    p = p2_comparison_node(_store.current(writes={'p2_comparison'}), d)
    return {'n_rows': len(p['rows'])}


def summary(st: _store.Store) -> dict[str, Any]:
    out = {}
    for d in DCOLORS:
        sel = st.get('selection', {'d': d})
        out[d] = None if sel is None else [(r['dimension'], r['status']) for r in sel['common_size_table']['rows']]
    return out
