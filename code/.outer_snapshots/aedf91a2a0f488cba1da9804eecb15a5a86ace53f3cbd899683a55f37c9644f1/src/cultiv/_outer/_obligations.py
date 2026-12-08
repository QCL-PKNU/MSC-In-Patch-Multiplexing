"""R3 audit obligations discharged by actual-cell evidence (never by fixtures or past notes).

The stored audit lists, per item, the obligations its fixtures do not exercise.  An obligation is discharged only
by executed evidence of all eight cells in the current store:

* A3 pending records / N_T timeline per cell: the production event sequence equals the timeline model and the
  merge wait equals the model (``production_timeline_check``, policy records); a cell where they differ is a
  draft DEFECT finding, not a discharge;
* A4 search cap -> unresolved on the actual search path: every (winner, dimension) unit ran without a chain cap
  (``max_chains`` None) or, if a cap is reached, the row is unresolved (``search_limit``), never failed;
* A4 768 candidates per objective: the normalisation domain D0 = 768 (approved ROT id formula) on every actual
  target the search reached (dimension units, exchanged winners);
* A5 G_load == G_read on actual cells: the P-keep load audit of every cell's decoder record;
* A5 B1-B4 and the fault-history correspondence on actual cells: executed for every cell (policy records; the
  boolean outcomes are scientific results reported by R7, not audit verdicts).
"""

from __future__ import annotations

from typing import Any

from cultiv._outer import CELLS
from cultiv._outer import _store

OBLIGATION_KEYS = {
    'production pending-record / N_T timeline check per actual cell (production_timeline_check not run per cell)': 'A3_timeline',
    'search cap reached -> unresolved on the actual search path': 'A4_cap',
    '768 candidates per objective on the actual search path': 'A4_768',
    'G_load == G_read on actual cells': 'A5_g_read',
    'B1-B4 and the fault-history correspondence on actual cells (toys only)': 'A5_b1_b4',
}


def evidence(st: _store.Store) -> dict[str, dict[str, Any]]:
    pol = {(k['d'], k['c']): p for k, p in _store.payloads(st, 'policy')}
    dec = {(k['d'], k['c']): p for k, p in _store.payloads(st, 'decoder')}
    dims = [(k, p) for k, p in _store.payloads(st, 'dimension')]
    out: dict[str, dict[str, Any]] = {}
    missing = [f'd{d}c{c}' for d, c in CELLS if (d, c) not in pol]
    tl_bad = [f'd{d}c{c}' for (d, c), p in pol.items() if not (p.get('production_timeline') or {}).get('ok')]
    out['A3_timeline'] = {'discharged': not missing and not tl_bad, 'missing': missing, 'defect_cells': tl_bad,
                          'verdict': 'defect' if tl_bad else ('fixed_in_current_source' if not missing else 'open')}
    capped_failed = [k for k, p in dims if (p['win'].get('first_unresolved') or {}).get('reason') == 'chain budget'
                     and p['win'].get('status') == 'failed']
    n_expected = 9 * len(CELLS)
    # D0 = 768 normalisation ids (4 directions x 6 cases x 8 BR_E x 2 r_mid x 2 RECOLOUR) on every ACTUAL target
    # that the search reached (exchanged winners; standard winners use the identity, D0 = 1)
    doms = [(k, dk, v) for k, p in dims for dk, v in (p.get('norm_domains') or {}).items() if 'representative' not in dk]
    rot = [(k, dk, v) for k, dk, v in doms if v.get('D0') != 1]
    bad768 = [f'{dk}: D0 {v.get("D0")}' for _, dk, v in rot if v.get('D0') != 768]
    out['A4_768'] = {'discharged': len(dims) == 9 * len(CELLS) and bool(rot) and not bad768, 'n_actual_targets': len(rot),
                     'not_768': bad768[:5], 'verdict': 'defect' if bad768 else ('fixed_in_current_source' if rot else 'open')}
    out['A4_cap'] = {'discharged': len(dims) == n_expected and not capped_failed, 'n_units': len(dims), 'expected_units': n_expected,
                     'capped_failed': capped_failed[:5], 'verdict': 'defect' if capped_failed else
                     ('fixed_in_current_source' if len(dims) == n_expected else 'open')}
    dmiss = [f'd{d}c{c}' for d, c in CELLS if (d, c) not in dec]
    # a cell whose decoder could not be built (DEM failure recorded) has no G_load / G_read: not a defect, not discharged
    not_built = [f'd{d}c{c}' for (d, c), p in dec.items() if not (p.get('audit') or {}).get('pkeep')]
    gbad = [f'd{d}c{c}' for (d, c), p in dec.items() if (p.get('audit') or {}).get('pkeep')
            and not ((p['audit']['pkeep'].get('load_audit') or {}).get('ok'))]
    out['A5_g_read'] = {'discharged': not dmiss and not gbad and not not_built, 'missing': dmiss, 'decoder_not_built': not_built,
                        'defect_cells': gbad,
                        'verdict': 'defect' if gbad else ('fixed_in_current_source' if not dmiss and not not_built else 'open')}
    bmiss = [f'd{d}c{c}' for (d, c), p in pol.items() if any(b not in p for b in ('B1', 'B2', 'B3', 'B4'))] + missing
    out['A5_b1_b4'] = {'discharged': not bmiss, 'missing': bmiss, 'verdict': 'fixed_in_current_source' if not bmiss else 'open',
                       'outcomes': {f'd{d}c{c}': {b: p.get(b) for b in ('B1', 'B2', 'B3', 'B4')} for (d, c), p in pol.items()}}
    return out


def open_obligations(audit_payload: dict[str, Any], st: _store.Store) -> tuple[list[str], dict[str, Any]]:
    ev = evidence(st)
    still = []
    for item, row in audit_payload.get('rows', {}).items():
        for o in row.get('unverified_obligations', []):
            key = OBLIGATION_KEYS.get(o)
            if key is None or not ev[key]['discharged']:
                still.append(f'{item}: obligation not verified: {o}')
            elif ev[key]['verdict'] == 'defect':
                still.append(f'{item}: obligation executed, draft defect found: {o} ({ev[key].get("defect_cells") or ev[key].get("capped_failed")})')
    return still, ev
