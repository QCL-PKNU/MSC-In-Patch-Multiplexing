"""plan-16/20 R6 asynchronous boundary state (registered fork ``timemap_multi`` of
``_surface_finish_interface.TimeMap``).

Every neighbour N_s (s in N, S, E, W) runs its own memory from t = 0 with its own layer phase (it may start at an
offset).  ``TimeMapMulti`` records, at every named boundary (B_open, B_prep = end of Escape, B_P, B_H1,
B_merge_start, B_merge_end, B_split_end, B_H2), per neighbour: layers elapsed, completed rounds, layer phase,
pending flag, the accumulated waiting of failed attempts, and the frame of P ('original' or 'H' inside
[B_H1, B_H2)).  Rounds are never restarted or rounded; the H layers advance every neighbour by one layer.

Windows: the distance packaging window starts at B_prep (the approved C_pre start boundary); a window starting at
B_open is a diagnostic only and is refused as an acceptance record.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Sequence

from cultiv._construction import _surface_finish_interface as sfi

SIDES = ('N', 'S', 'E', 'W')
BOUNDARIES = ('B_open', 'B_prep', 'B_P', 'B_H1', 'B_merge_start', 'B_merge_end', 'B_split_end', 'B_H2')
ACCEPTANCE_WINDOW_START = 'B_prep'


@dataclasses.dataclass(frozen=True)
class TimeMapMulti:
    """One ``sfi.TimeMap`` per neighbour (layers from t = 0 of that neighbour's memory) and P's frame."""
    maps: tuple                     # ((side, sfi.TimeMap), ...) in SIDES order
    frame: str = 'original'

    @staticmethod
    def start(offsets: dict[str, int] | None = None) -> 'TimeMapMulti':
        off = offsets or {}
        return TimeMapMulti(tuple((s, sfi.TimeMap(off.get(s, 0), 0)) for s in SIDES))

    def advanced(self, layers: int) -> 'TimeMapMulti':
        return dataclasses.replace(self, maps=tuple((s, m.advanced(layers)) for s, m in self.maps))

    def after_failed_attempt(self, attempt_layers: int) -> 'TimeMapMulti':
        return dataclasses.replace(self, maps=tuple((s, m.after_failed_attempt(attempt_layers)) for s, m in self.maps))

    def with_frame(self, frame: str) -> 'TimeMapMulti':
        return dataclasses.replace(self, frame=frame)

    def json(self) -> dict[str, Any]:
        return {'frame': self.frame, 'neighbours': {s: m.json() for s, m in self.maps}}


def boundary_states(attempt_layers: int, k: int, segment_layers: dict[str, int], *, ba: bool, offsets: dict[str, int] | None = None) -> dict[str, Any]:
    """States at every boundary of a stream with k failed attempts.  ``segment_layers``: layers of each segment in
    production order: 'prefix' (B_open), 'escape' (-> B_prep), 'g_pad' (-> B_P), 'h1' (1 if BA), 'pre_merge',
    'merge', 'split', 'h2' (1 if BA)."""
    tm = TimeMapMulti.start(offsets)
    for _ in range(k):
        tm = tm.after_failed_attempt(attempt_layers)
    out: dict[str, Any] = {}
    tm = tm.advanced(segment_layers['prefix'])
    out['B_open'] = tm.json()
    tm = tm.advanced(segment_layers['escape'])
    out['B_prep'] = tm.json()
    tm = tm.advanced(segment_layers['g_pad'])
    out['B_P'] = tm.json()
    if ba:
        tm = tm.advanced(segment_layers['h1']).with_frame('H')
        out['B_H1'] = tm.json()
    tm = tm.advanced(segment_layers['pre_merge'])
    out['B_merge_start'] = tm.json()
    tm = tm.advanced(segment_layers['merge'])
    out['B_merge_end'] = tm.json()
    tm = tm.advanced(segment_layers['split'])
    out['B_split_end'] = tm.json()
    if ba:
        tm = tm.advanced(segment_layers['h2']).with_frame('original')
        out['B_H2'] = tm.json()
    return out


def boundary_states_selected(attempt_layers: int, k: int, segment_layers: dict[str, int], *, ba: bool, selected: str,
                             offsets: dict[str, int] | None = None) -> dict[str, Any]:
    """plan-33 rev 15 (P27 / P29): the states of ``boundary_states`` with the selected neighbour N_s stopped at
    B_merge_start (the merge measures its tiles) and resumed from phase 0 after B_merge_end.  The spectators equal
    ``boundary_states``; N_s equals it up to B_merge_start, is 'stopped' (its B_merge_start state frozen) at
    B_merge_end and 'resumed' afterwards (layers / rounds / phase counted from the resume, ``layers_before_stop``
    kept).  ``attempt_layers`` is the LOCAL attempt length A; offsets are the neighbours' elapsed layers at T0."""
    import copy
    out = copy.deepcopy(boundary_states(attempt_layers, k, segment_layers, ba=ba, offsets=offsets))
    s0 = out['B_merge_start']['neighbours'][selected]
    out['B_merge_end']['neighbours'][selected] = dict(s0, status='stopped')
    since = 0
    for b, seg in (('B_split_end', 'split'), ('B_H2', 'h2')):
        if b not in out:
            continue
        since += segment_layers[seg]
        out[b]['neighbours'][selected] = {'status': 'resumed', 'layers_before_stop': s0['layers'], 'layers': since,
                                          'completed_rounds': since // sfi.N_T_LAYERS_PER_ROUND, 'phase': since % sfi.N_T_LAYERS_PER_ROUND,
                                          'pending_round': since % sfi.N_T_LAYERS_PER_ROUND != 0,
                                          'wait_layers_failed_attempts': s0['wait_layers_failed_attempts'],
                                          'layers_per_round': sfi.N_T_LAYERS_PER_ROUND}
    return out


def state_problems(expected: dict[str, Any], got: dict[str, Any], *, window_start: str = ACCEPTANCE_WINDOW_START) -> list[str]:
    """A recorded boundary-state table must equal the derivation exactly (every neighbour, every boundary, the
    frame); an acceptance window must start at B_prep."""
    probs = []
    if window_start != ACCEPTANCE_WINDOW_START:
        probs.append(f'acceptance window starts at {window_start}, not {ACCEPTANCE_WINDOW_START}')
    for b in expected:
        if b not in got:
            probs.append(f'{b}: boundary state missing')
            continue
        e, g = expected[b], got[b]
        if g.get('frame') != e['frame']:
            probs.append(f'{b}: frame {g.get("frame")} != {e["frame"]}')
        for s in SIDES:
            if s not in g.get('neighbours', {}):
                probs.append(f'{b}: neighbour {s} missing')
            elif g['neighbours'][s] != e['neighbours'][s]:
                probs.append(f'{b} {s}: state differs ({g["neighbours"][s]} != {e["neighbours"][s]})')
    return probs


def fixtures() -> dict[str, Any]:
    seg = {'prefix': 41, 'escape': 23, 'g_pad': 12, 'h1': 1, 'pre_merge': 6, 'merge': 90, 'split': 3, 'h2': 1}
    off = {'N': 0, 'S': 2, 'E': 4, 'W': 5}
    exp = boundary_states(41, 2, seg, ba=True, offsets=off)
    import copy

    def mutated(f):
        g = copy.deepcopy(exp)
        f(g)
        return g
    rec = lambda g, b, s, **kw: g[b]['neighbours'][s].update(kw)
    neg = {
        'round_restart': mutated(lambda g: rec(g, 'B_P', 'S', layers=0, completed_rounds=0, phase=0, pending_round=False)),
        'rounding': mutated(lambda g: rec(g, 'B_merge_start', 'E', phase=0, pending_round=False)),
        'pending_deleted': mutated(lambda g: rec(g, 'B_prep', 'W', pending_round=False)),
        'neighbour_missing': mutated(lambda g: g['B_split_end']['neighbours'].pop('N')),
        'frame_missing': mutated(lambda g: g['B_H1'].update(frame='original')),
        'failed_wait_dropped': mutated(lambda g: rec(g, 'B_open', 'N', wait_layers_failed_attempts=0)),
    }
    rows = {k: bool(state_problems(exp, v)) for k, v in neg.items()}
    rows['window_start_b_open'] = bool(state_problems(exp, exp, window_start='B_open'))
    pos = {'genuine': not state_problems(exp, exp),
           'h_layers_advance_neighbours': exp['B_H1']['neighbours']['N']['layers'] == exp['B_P']['neighbours']['N']['layers'] + 1,
           'offsets_kept': len({exp['B_open']['neighbours'][s]['phase'] for s in SIDES}) > 1,
           'failed_attempts_accumulate': exp['B_open']['neighbours']['N']['wait_layers_failed_attempts'] == 82}
    return {'positives': pos, 'negatives': rows, 'misses': [k for k, v in {**pos, **rows}.items() if not v], 'example': exp}
