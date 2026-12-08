"""plan-16/20 R6 boundary-state tool (toy level; actual per-cell / per-side tables come with the four production).

``four_boundary_state_mismatch_count``: the derived table (four neighbours with their own offsets, every boundary,
P's frame) re-derives; round restart, rounding, pending deletion, a missing neighbour, a missing frame, dropped
failed-attempt waiting and an acceptance window starting at B_open are all rejected.
"""

from cultiv._outer import _four_timeline as ft
from cultiv._outer import _metrics


def test_four_timeline_toy():
    fx = ft.fixtures()
    probs = [f'boundary-state fixture {k} failed' for k in fx['misses']]
    _metrics.record('four_boundary_state_mismatch_count', 'four_timeline_toy', probs, {k: fx[k] for k in ('positives', 'negatives')})


def test_boundary_states_selected():
    """plan-33 rev 15 (P27 / P29): ``boundary_states_selected`` -- the spectators equal ``boundary_states``, the selected
    N is stopped over the merge and resumed from phase 0 after it, and the table equals the one read off the actual
    toy memories (``_four_seam`` FourProduction: completions, stop / resume events) with the LOCAL attempt length A,
    for k = 0, 1, 2 and nonzero offsets (global times aligned by T0 - off_s)."""
    from cultiv._outer import _four_seam as fs
    off = {'N': 0, 'S': 2, 'E': 4, 'W': 5}
    probs, rep = [], {}
    for k in (0, 1, 2):
        prog = fs._toy_program(off, k)
        A = prog['sch']['table']['A']
        sel = ft.boundary_states_selected(A, k, prog['seg'], ba=True, selected='N', offsets=off)
        base = ft.boundary_states(A, k, prog['seg'], ba=True, offsets=off)
        for b in base:
            for s in 'SEW':
                if sel[b]['neighbours'][s] != base[b]['neighbours'][s]:
                    probs.append(f'k{k} {b} {s}: spectator differs from boundary_states')
        if sel['B_merge_end']['neighbours']['N'].get('status') != 'stopped' or sel['B_split_end']['neighbours']['N'].get('status') != 'resumed':
            probs.append(f'k{k}: selected N not stopped / resumed')
        probs += [f'k{k}: {x}' for x in ft.state_problems(sel, prog['got'])]
        rep[f'k{k}'] = {'A': A, 'T_success': prog['sch']['table']['T_success'], 'wait': prog['wait'],
                        'N_at_merge_start': sel['B_merge_start']['neighbours']['N']}
    _metrics.record('four_boundary_state_mismatch_count', 'boundary_states_selected', probs, rep)
