"""R4 / R5 acceptance.

* ``outer_cell_evidence_tool_mismatch_count``: dimension evaluator fixtures (no early stop, cap = unresolved,
  minimality re-derivation, C_full never a P2 pass) and, as evidence, a stored cell record with all nine approved
  dimensions for every cell, equal to its re-derivation from the stored (winner, dimension) units, and a stored
  common-size selection per dcolor equal to its re-derivation; missing records are counted.
* ``outer_p2_comparison_tool_mismatch_count``: comparison fixtures and a stored P2 vs P2-T comparison per dcolor,
  non-empty, without d_glob > d_code / single-window / acceptance-use problems, equal to its re-derivation from
  the stored dimension units and circuit records; a missing comparison is counted.
"""

from cultiv._outer import CELLS, DCOLORS
from cultiv._outer import _cells
from cultiv._outer import _evidence_cells as ev
from cultiv._outer import _metrics
from cultiv._outer import _store

N_DIMENSIONS = 9
COMPARISON_FIXTURES = ('d_glob_gt_d_code', 'single_window_mismatch', 'diagnostic_in_acceptance')


def test_cells():
    fx = _cells.fixtures()
    probs = [f'cell tool fixture {k} failed' for k in fx['misses'] if k not in COMPARISON_FIXTURES]
    st = _store.current()
    stored = {(k['d'], k['c']): p for k, p in _store.payloads(st, 'cell')}
    for (d, c), p in stored.items():
        probs += [f'd{d} c{c}: {x}' for x in _cells.cell_problems(p)]
        if len(p.get('dimensions', [])) != N_DIMENSIONS:
            probs.append(f'd{d} c{c}: {len(p.get("dimensions", []))} dimensions evaluated, {N_DIMENSIONS} approved')
        probs += ev.cell_rederive_problems(st, d, c, p)
        # the fork enumerates every chain of every unit (no stop at the first unresolved chain)
        probs += [f'd{d} c{c} {k}: unit stopped at its first unresolved chain' for k, v in p.get('coverage', {}).items()
                  if v.get('stopped_at_first_unresolved') is not False]
    probs += [f'd{d} c{c}: actual cell evidence (nine dimensions, windows, distances) missing' for d, c in CELLS if (d, c) not in stored]
    sel = {k['d']: p for k, p in _store.payloads(st, 'selection')}
    for d, p in sel.items():
        probs += [f'd{d} selection: {x}' for x in p.get('verify_problems', ['verify list missing'])]
        if _store.sha(ev.selection_payload(st, d)) != _store.sha(p):
            probs.append(f'd{d}: selection differs from its re-derivation from the dimension units')
        if p.get('adopted_bundle') is not None:
            probs.append(f'd{d}: a bundle adopted while C_full is unresolved')
        # the C_full-conditional bundle is never an adoption and names exactly its chains (re-derived above)
        if p.get('adopted') is not False or p.get('label') != 'conditional_on_C_full_decision':
            probs.append(f'd{d}: conditional bundle labelled as an adoption or unlabelled')
    probs += [f'd{d}: common-size selection missing' for d in DCOLORS if d not in sel]
    rep = {'fixtures': fx, 'n_stored': len(stored), 'selection': {d: [(r['dimension'], r['status']) for r in p['common_size_table']['rows']]
                                                                 for d, p in sel.items()}}
    _metrics.record('outer_cell_evidence_tool_mismatch_count', 'cells', probs, rep)


def test_p2_comparison():
    fx = _cells.fixtures()
    probs = [f'comparison fixture {k} failed' for k in COMPARISON_FIXTURES if k in fx['misses']]
    st = _store.current()
    stored = {k.get('d'): p for k, p in _store.payloads(st, 'p2_comparison')}
    rep = {}
    for d, p in stored.items():
        rows = [r for r in p.get('rows', []) if not r.get('single_code_window')]
        if not rows:
            probs.append(f'd{d}: empty comparison')
        probs += [f'd{d}: {x}' for x in _cells.p2_comparison_problems(p.get('rows', []))]
        if _store.sha(ev.p2_comparison_payload(st, d)) != _store.sha(p):
            probs.append(f'd{d}: comparison differs from its re-derivation from the stored units / circuit records')
        rep[d] = {'n_rows': len(rows), 'windows_without_c_full_diagnostics': len(p.get('windows_without_c_full_diagnostics', []))}
    probs += [f'd{d}: actual P2 vs P2-T comparison missing' for d in DCOLORS if d not in stored]
    _metrics.record('outer_p2_comparison_tool_mismatch_count', 'p2_comparison', probs, {'fixtures': fx['negatives'], 'stored': rep})
