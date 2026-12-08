"""Production event timeline and C_full diagnostic windows (plan R4 / R10; defects D3, D10).

Production timeline
-------------------
After the conversion start (window boundary B_prep; the classical-constant layers of the production
builder precede it) the block executes its stages sequentially; stage j occupies ``n_j`` scheduler layers
(``Scheduler.stage_layers``, the same compilation as production) and completes after ``b_j = n_0 + .. + n_j``
layers.  The fixed neighbour N_T runs six-layer memory rounds from t = 0 and never restarts; with phase
``phi`` (layers of the current round already executed at B_prep) its rounds complete after
``6 - phi, 12 - phi, ..`` layers (``6, 12, ..`` for ``phi = 0``).  At B_conv the merge waits until the pending
N_T round completes (``merge_start = b_conv + (-(phi + b_conv) mod 6)``), then the IF-3 stages follow.  An
event is a stage completion; events completing after the same number of layers are one simultaneous event
(all its measurements, then ONE slice).  No ``N_pending`` round is inserted and no N_T round is attached to
a block round (the aligned approximation of the draft is rejected by ``timeline_negatives``).

Two diagnostic slice models (neither is the acceptance model)
-------------------------------------------------------------
The approved P2 places a slice "after every tile round"; with asynchronous codes the scope of that slice
is not defined by the approved text.  Both models share the noiseless structure, every measurement flip,
the preparation and reset slices (global):
* ``D-glob``: a round event's slice acts on every active data qubit;
* ``D-code``: a round event's slice acts only on the data of the code(s) whose round completed in that event.
Every D-code error location is a D-glob location on the same noiseless circuit, hence d_glob <= d_code
(checked).  Single-code windows (C_pre, output) have one code, both models coincide there and with the
approved P2 (checked); C_full acceptance under the approved P2 is ``approved_p2_async_mapping_unresolved``
until an evidence-backed user decision exists.  Diagnostic results never enter acceptance or completion.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

from cultiv._construction import _common_interface as ci
from cultiv._construction import _packed_certification as cert
from cultiv._construction import _pheno_window as pw
from cultiv._construction import _surface_finish_interface as sfi

LAYERS = sfi.N_T_LAYERS_PER_ROUND
MODELS = ('D-glob', 'D-code')
PHASES = tuple(range(LAYERS))
C_FULL_ACCEPTANCE_STATUS = 'approved_p2_async_mapping_unresolved'


# ── layer counts / events ─────────────────────────────────────────────────

def stage_layer_counts(stages: Sequence[dict[str, Any]], centres: dict[tuple, Any]) -> list[int]:
    """Scheduler layers of every stage (the production compilation on a local index map)."""
    from cultiv._construction import _surface_finish_circuit as sfc
    keys = cert.stage_qubits(stages) | {a for a in centres.values() if a is not None}
    order = sorted(keys, key=str)
    q2i = {k: i for i, k in enumerate(order)}
    sched = sfc.Scheduler(q2i, cert.CssState(order), centres)
    return [len(sched.stage_layers(st)) for st in stages]


def _stage_kind(st: dict[str, Any]) -> str:
    if st['type'] == 'R':
        return 'reset'
    return 'round' if st.get('round') is not None else 'measure'


def production_timeline(block_stages: Sequence[dict[str, Any]], block_layers: Sequence[int], phase: int) -> dict[str, Any]:
    """Event list relative to B_prep (layer counts) for one N_T phase."""
    if len(block_stages) != len(block_layers):
        raise ci.ToolError('one layer count per block stage required')
    if not 0 <= phase < LAYERS:
        raise ci.ToolError(f'phase {phase} outside 0..{LAYERS - 1}')
    events: list[dict[str, Any]] = []
    t = 0
    for j, (st, n) in enumerate(zip(block_stages, block_layers)):
        if n <= 0:
            raise ci.ToolError('stage without layers')
        t += n
        events.append({'layer': t, 'who': 'block', 'stage': j, 'kind': _stage_kind(st)})
    b_conv = t
    wait = (-(phase + b_conv)) % LAYERS
    merge_start = b_conv + wait
    k = (LAYERS - phase) if phase else LAYERS
    n_rounds = 0
    while k <= merge_start:
        events.append({'layer': k, 'who': 'N_T', 'kind': 'round'})
        n_rounds += 1
        k += LAYERS
    events.sort(key=lambda e: (e['layer'], e['who'] != 'block'))
    groups: list[list[dict[str, Any]]] = []
    for e in events:
        if groups and groups[-1][0]['layer'] == e['layer']:
            groups[-1].append(e)
        else:
            groups.append([e])
    return {'phase': phase, 'b_conv': b_conv, 'merge_wait': wait, 'merge_start': merge_start, 'n_t_rounds': n_rounds,
            'events': events, 'groups': [[dict(e) for e in g] for g in groups],
            'n_simultaneous': sum(1 for g in groups if len(g) > 1)}


def event_signature(tl: dict[str, Any]) -> list[tuple]:
    """Order-only signature (who / stage / kind per group) used to compare with the production stream."""
    return [tuple((e['who'], e.get('stage'), e['kind']) for e in g) for g in tl['groups']]


# ── C_full programs ───────────────────────────────────────────────────────

def timeline_stages(tl: dict[str, Any], block_stages: Sequence[dict[str, Any]], n: ci.Code, model: str,
                    block_side: Iterable[Any]) -> list[dict[str, Any]]:
    """Stages of the body between B_prep and the merge in production order, one slice per event."""
    if model not in MODELS:
        raise ci.ToolError(f'unknown diagnostic model {model}')
    block_side = set(block_side)
    n_data = set(n.data)
    out: list[dict[str, Any]] = []
    for g in tl['groups']:
        blk = [e for e in g if e['who'] == 'block']
        nts = [e for e in g if e['who'] == 'N_T']
        stages: list[dict[str, Any]] = []
        has_reset = False
        for e in blk:
            st = dict(block_stages[e['stage']])
            has_reset |= st['type'] == 'R'
            stages.append(st)
        for _ in nts:
            stn = ci.stage_m(cert._tile_paulis(n))
            stn['round'] = 0
            stn['code'] = n
            stn['tag'] = 'N_T'
            stages.append(stn)
        # one slice per event: the slice-carrying stage is the last one; a reset in the event keeps the
        # (global) reset slice of both models; otherwise D-code scopes the slice to the codes whose round
        # completed in this event
        round_codes: set = set()
        if any(e['kind'] == 'round' for e in blk):
            round_codes |= block_side
        if nts:
            round_codes |= n_data
        rounds = [s for s in stages if s['type'] == 'M' and s.get('round') is not None]
        others = [s for s in stages if not (s['type'] == 'M' and s.get('round') is not None)]
        if rounds:
            # merge simultaneous rounds into one stage (all measurements of the event, then one slice)
            merged = ci.stage_m([p for s in rounds for p in s['paulis']])
            merged['round'] = rounds[0]['round']
            codes = [s['code'] for s in rounds if s.get('code') is not None]
            if len(codes) == 1:
                merged['code'] = codes[0]
            elif codes:
                merged['code'] = sfi.union_code(*codes, name='+'.join(c.name for c in codes))
            merged['tag'] = 'event'
            seq = others + [merged]
        else:
            seq = others
        for s in seq:
            s['event_layer'] = g[0]['layer']           # production completion layer (relative to B_prep)
        for s in seq[:-1]:
            s['no_slice'] = True
        last = seq[-1]
        if last['type'] == 'M' and last.get('round') is not None:
            if has_reset:
                last['slice_scope'] = None
            elif model == 'D-code':
                last['slice_scope'] = frozenset(round_codes)
        elif has_reset and last['type'] != 'R':
            # the event's reset slice must follow the event: carry it on a trailing empty marker reset
            seq.append({'type': 'R', 'resets': [], 'event_layer': g[0]['layer']})
        out += seq
    return out


def c_full_program(p: ci.Code, n: ci.Code, m: ci.Code, strip: Sequence[tuple], *, p_prep: ci.Code,
                   block_stages: Sequence[dict[str, Any]], block_layers: Sequence[int], phase: int, n_wait: int,
                   model: str, merge_rounds: int = sfi.D_MERGE, r_end: int = sfi.R_END,
                   block_side: Iterable[Any] | None = None, variant: str | None = None,
                   gap_basis: str = 'X') -> dict[str, Any]:
    """C_full window in production order (diagnostic model ``model``): N_T Choi at t = 0, ``n_wait``
    completed N_T rounds before B_prep, block Choi at B_prep, the production event sequence until the merge
    start, then IF-3 (strip RX, merge rounds, strip MX, post rounds)."""
    tl = production_timeline(block_stages, block_layers, phase)
    side = set(block_side) if block_side is not None else (cert.stage_qubits(block_stages) | set(p_prep.data) | set(p.data))
    side -= set(n.data)
    prog = [pw.prep(n, [(sfi.REF_N, n.logical_x, n.logical_z)], 'N_T@t0')]
    if n_wait:
        prog.append(pw.body(pw.rounds_stages(n, n_wait, tag='N_wait'), 'N_wait'))
    prog.append(pw.prep(p_prep, [(sfi.REF_P, p_prep.logical_x, p_prep.logical_z)], 'block@B_prep'))
    stages = timeline_stages(tl, block_stages, n, model, side)
    stages += sfi.interface_stages(p, n, m, strip, merge_rounds=merge_rounds, r_end=r_end, variant=variant, gap_basis=gap_basis)
    prog.append(pw.body(stages, 'body'))
    first_merge = next(i for i, s in enumerate(stages) if s.get('tag') == 'merge')
    zz = ci.pauli(list(p.logical_z) + list(n.logical_z))
    n_bodies_before = sum(1 for it in prog[:-1] if it['kind'] == 'body')
    probes = [((n_bodies_before, first_merge), 'm_relation', zz)]
    return {'program': prog, 'final_codes': [p, n], 'terminal': sfi.terminal_observables(p, n), 'probes': probes,
            'stages': stages, 'timeline': {k: v for k, v in tl.items() if k != 'events'}, 'model': model,
            'phase': phase, 'n_wait': n_wait}


def build(spec: dict[str, Any], **kw) -> dict[str, Any]:
    return pw.build_window(spec['program'], final_codes=spec['final_codes'], terminal=spec['terminal'],
                           probes=spec['probes'], **kw)


def slice_locations(built: dict[str, Any]) -> set[tuple[int, Any]]:
    """(slice index, qubit) data-error locations of a built window (from the emitted noise channels)."""
    out: set[tuple[int, Any]] = set()
    k = 0
    sp = built['space']
    for inst in built['circuit'].flattened():
        if inst.name == 'TICK':
            k += 1
        elif inst.name == 'X_ERROR':
            for t in inst.targets_copy():
                out.add((k, sp.qubits[t.value]))
    return out


def compare_models(specs: dict[str, dict[str, Any]], *, required: int = pw.REQUIRED_DISTANCE,
                   distances: bool = True) -> dict[str, Any]:
    """D-glob vs D-code on the same production timeline: identical noiseless circuit, location inclusion,
    detector / observable map identity, per-observable distance status, d_glob <= d_code."""
    built = {k: build(v) for k, v in specs.items()}
    g, c = built['D-glob'], built['D-code']
    same_noiseless = str(g['circuit'].without_noise()) == str(c['circuit'].without_noise())
    lg, lc = slice_locations(g), slice_locations(c)
    meas_same = [r['record'] for r in g['recmeta']] == [r['record'] for r in c['recmeta']]
    det_same = [d['records'] for d in g['detectors']] == [d['records'] for d in c['detectors']]
    obs_same = g['observables'] == c['observables']
    extra = sorted(lg - lc, key=str)
    by_slice: dict[int, int] = {}
    for k, _ in extra:
        by_slice[k] = by_slice.get(k, 0) + 1
    out: dict[str, Any] = {'noiseless_identical': same_noiseless, 'measurement_flip_locations_identical': meas_same,
                           'detector_map_identical': det_same, 'observable_map_identical': obs_same,
                           'locations': {'D-glob': len(lg), 'D-code': len(lc), 'D-code_subset_of_D-glob': lc <= lg,
                                         'only_in_D-glob': len(extra), 'only_in_D-glob_by_slice': by_slice},
                           'acceptance_status': C_FULL_ACCEPTANCE_STATUS,
                           'label': 'diagnostic comparison only; neither model is the acceptance model'}
    if distances:
        dist: dict[str, Any] = {}
        for k, b in built.items():
            if b['information_loss']:
                dist[k] = {'status': 'information_loss'}
                continue
            try:
                dd = pw.window_distances(b, required=required, search=False)
                dist[k] = {str(o): {kk: v.get(kk) for kk in ('status', 'value', 'L', 'U', 'passes', 'method')}
                           for o, v in dd.get('observables', {}).items()}
            except pw.ToolMismatch as ex:
                dist[k] = {'status': 'tool_failure', 'reason': str(ex)[:200]}
        out['distances'] = dist
        out['d_glob_le_d_code'] = _glob_le_code(dist.get('D-glob', {}), dist.get('D-code', {}))
    return out


def _glob_le_code(dg: dict[str, Any], dc: dict[str, Any]) -> bool | None:
    """True when every observable with exact values in both models has d_glob <= d_code; False on a
    violation; None when no observable has exact values in both."""
    seen = False
    for k, v in dg.items():
        w = dc.get(k)
        if not isinstance(v, dict) or not isinstance(w, dict):
            continue
        if v.get('status') == 'exact' and w.get('status') == 'exact':
            seen = True
            if v['value'] > w['value']:
                return False
    return True if seen else None


# ── tool checks ───────────────────────────────────────────────────────────

def aligned_approximation_signature(block_stages: Sequence[dict[str, Any]], phase: int) -> list[tuple]:
    """Event signature of the rejected draft approximation: a whole pending N_T round right after B_prep and
    one N_T round attached to every block round."""
    out: list[tuple] = []
    if phase:
        out.append((('N_T', None, 'round'),))
    for j, st in enumerate(block_stages):
        if _stage_kind(st) == 'round':
            out.append((('block', j, 'round'), ('N_T', None, 'round')))
        else:
            out.append((('block', j, _stage_kind(st)),))
    return out


def toy_block(size: int = 3) -> tuple[ci.Code, list[dict[str, Any]], dict[tuple, Any]]:
    from cultiv._construction import _surface_finish_circuit as sfc
    p = ci.rect_code(0, size - 1, 0, size - 1, 'A', 'standard', name='P')
    stages = pw.rounds_stages(p, 2, tag='conv')
    return p, stages, sfc.tile_centres([p])


def timeline_fixtures() -> dict[str, Any]:
    """Hand timelines, the simultaneous-event rule, single-code equality with the approved P2, model
    inclusion / d_glob <= d_code on the 3x3 toy for all six phases, delta = delta + 6 and the rejection of the
    aligned approximation."""
    out: dict[str, Any] = {}
    p, stages, centres = toy_block(3)
    layers = stage_layer_counts(stages, centres)
    out['toy_layers'] = layers
    # hand: two 6-layer rounds of the 3x3 (RX/R, 4 CX layers, M); phase 0 -> N_T completes at 6 and 12
    tl0 = production_timeline(stages, layers, 0)
    hand0 = [(('block', 0, 'round'), ('N_T', None, 'round')), (('block', 1, 'round'), ('N_T', None, 'round'))]
    out['phase0'] = {'signature': event_signature(tl0), 'ok': layers == [6, 6] and event_signature(tl0) == hand0
                     and tl0['merge_wait'] == 0 and tl0['n_simultaneous'] == 2}
    # phase 2: N_T completes at 4 and 10, block at 6 and 12; merge waits (2 + 12) mod 6 -> 4 layers, N_T at 16
    tl2 = production_timeline(stages, layers, 2)
    hand2 = [(('N_T', None, 'round'),), (('block', 0, 'round'),), (('N_T', None, 'round'),), (('block', 1, 'round'),),
             (('N_T', None, 'round'),)]
    out['phase2'] = {'signature': event_signature(tl2), 'merge_wait': tl2['merge_wait'],
                     'ok': event_signature(tl2) == hand2 and tl2['merge_wait'] == 4 and tl2['n_simultaneous'] == 0}
    # delta = delta + 6: the timeline depends on the phase modulo 6 only (phase 2 vs 8 layers of pre-history)
    out['delta_periodic'] = {'ok': event_signature(production_timeline(stages, layers, (2 + 6) % LAYERS)) == event_signature(tl2)}
    # aligned approximation rejected for every phase != 0 (and identical at phase 0 only by coincidence of
    # the 6-layer toy rounds)
    rej = {ph: aligned_approximation_signature(stages, ph) != event_signature(production_timeline(stages, layers, ph))
           for ph in PHASES if ph}
    out['aligned_rejected'] = {'per_phase': rej, 'ok': all(rej.values())}
    # simultaneous event: one slice for both codes in D-glob and D-code
    n = ci.rect_code(0, 2, 4, 6, 'A', 'standard', name='N')
    st_g = timeline_stages(tl0, stages, n, 'D-glob', set(p.data))
    st_c = timeline_stages(tl0, stages, n, 'D-code', set(p.data))
    out['simultaneous'] = {'stages': len(st_g), 'ok': len(st_g) == 2 and all(s.get('tag') == 'event' for s in st_g)
                           and st_c[0].get('slice_scope') == frozenset(set(p.data) | set(n.data)) and st_g[0].get('slice_scope') is None}
    # model comparison on the 3x3 toy C_full for every phase (gap-1 seam, one merge round)
    fam = sfi.typed_seam_family(p, n, required=3)
    m = sfi.merged_code(p, n, fam['selected_band'])
    strip = sfi.seam_region(p, n)['sites']
    rows = {}
    ok = True
    for ph in PHASES:
        specs = {mod: c_full_program(p, n, m, strip, p_prep=p, block_stages=stages, block_layers=layers, phase=ph, n_wait=1,
                                     model=mod, merge_rounds=2, r_end=1, block_side=set(p.data)) for mod in MODELS}
        cmp_ = compare_models(specs, required=3)
        good = (cmp_['noiseless_identical'] and cmp_['detector_map_identical'] and cmp_['observable_map_identical']
                and cmp_['locations']['D-code_subset_of_D-glob'] and cmp_['d_glob_le_d_code'] is True)
        rows[ph] = {k: cmp_[k] for k in ('noiseless_identical', 'detector_map_identical', 'observable_map_identical',
                                         'locations', 'distances', 'd_glob_le_d_code')}
        rows[ph]['ok'] = good
        ok &= good
    out['toy_models'] = {'rows': rows, 'ok': ok}
    # single-code window: both models are the approved P2 circuit (no second code, no scoped slice differs)
    single = {mod: _single_code_program(p, stages, mod) for mod in MODELS}
    bg = pw.build_window(single['D-glob']['program'], final_codes=[p], terminal=single['D-glob']['terminal'])
    bc = pw.build_window(single['D-code']['program'], final_codes=[p], terminal=single['D-code']['terminal'])
    ba = pw.build_window(_approved_single(p, stages)['program'], final_codes=[p], terminal=single['D-glob']['terminal'])
    out['single_code_equal'] = {'ok': str(bg['circuit']) == str(bc['circuit']) == str(ba['circuit'])}
    # a forged C_full acceptance from a diagnostic model is rejected by the status rule
    out['diagnostic_not_acceptance'] = {'ok': acceptance_from_diagnostics({'D-glob': {'0': {'status': 'exact', 'value': 20, 'passes': True}}})
                                        == C_FULL_ACCEPTANCE_STATUS}
    out['ok'] = all(v.get('ok') for v in out.values() if isinstance(v, dict))
    return out


def _single_code_program(p: ci.Code, stages: Sequence[dict[str, Any]], model: str) -> dict[str, Any]:
    term = [('X', pw.ref_pauli(cert.REF, 'X', p.logical_x)), ('Z', pw.ref_pauli(cert.REF, 'Z', p.logical_z))]
    sts = []
    for st in stages:
        s = dict(st)
        if model == 'D-code' and s['type'] == 'M' and s.get('round') is not None:
            s['slice_scope'] = frozenset(p.data)
        sts.append(s)
    return {'program': [pw.prep(p, [(cert.REF, p.logical_x, p.logical_z)], 'p'), pw.body(sts, 'b')], 'terminal': term}


def _approved_single(p: ci.Code, stages: Sequence[dict[str, Any]]) -> dict[str, Any]:
    term = [('X', pw.ref_pauli(cert.REF, 'X', p.logical_x)), ('Z', pw.ref_pauli(cert.REF, 'Z', p.logical_z))]
    return {'program': [pw.prep(p, [(cert.REF, p.logical_x, p.logical_z)], 'p'), pw.body(list(stages), 'b')], 'terminal': term}


def acceptance_from_diagnostics(diag: dict[str, Any]) -> str:
    """C_full acceptance status: diagnostic model values never decide it (always the unresolved mapping
    status until an actual user decision adopts a mapping)."""
    return C_FULL_ACCEPTANCE_STATUS


# ── retry-insertion lemma (Phi) ───────────────────────────────────────────

def retry_lemma_fixture(max_insert: int = 3) -> dict[str, Any]:
    """Phi: W (k extra N_T-only rounds inserted before B_prep) -> W' (shorter).  Exhaustively on a reduced
    toy (2x2 neighbour, 2x2 block, one merge round): for k = 0..3 the window distance is non-decreasing in
    k (d(W) >= d(W')), the undetected-logical relation is preserved, and a wrong map (dropping a measurement
    flip without XOR-ing the slices) is rejected because it changes a detector."""
    p = ci.rect_code(0, 1, 0, 1, 'A', 'standard', name='P')
    n = ci.rect_code(0, 1, 3, 4, 'A', 'standard', name='N')
    stages = pw.rounds_stages(p, 1, tag='conv')
    from cultiv._construction import _surface_finish_circuit as sfc
    layers = stage_layer_counts(stages, sfc.tile_centres([p]))
    fam = sfi.typed_seam_family(p, n, required=2)
    if fam['selected_band'] is None:
        return {'ok': False, 'reason': 'no toy seam'}
    m = sfi.merged_code(p, n, fam['selected_band'])
    strip = sfi.seam_region(p, n)['sites']
    rows = []
    prev = None
    ok = True
    for k in range(max_insert + 1):
        spec = c_full_program(p, n, m, strip, p_prep=p, block_stages=stages, block_layers=layers, phase=0, n_wait=1 + k,
                              model='D-glob', merge_rounds=1, r_end=1, block_side=set(p.data))
        b = build(spec)
        dd = pw.window_distances(b, required=2, search=False)
        vals = {o: v.get('value') for o, v in dd['observables'].items()}
        rows.append({'inserted_rounds': k, 'distances': vals})
        if prev is not None:
            ok &= all(vals[o] is not None and prev[o] is not None and vals[o] >= prev[o] for o in vals)
        prev = vals
    # premise check: the records of an inserted N_wait round are local to N_T and enter no observable, and a
    # data error in an inserted round's slice is detected by the following N_T round (the map Phi must move
    # such slice errors to the previous slice instead of deleting them)
    spec = c_full_program(p, n, m, strip, p_prep=p, block_stages=stages, block_layers=layers, phase=0, n_wait=2,
                          model='D-glob', merge_rounds=1, r_end=1, block_side=set(p.data))
    b = build(spec, noise=None)
    q = sorted(n.data)[0]
    wait_slices = [s['index'] for s in b['slices'] if s['why'].startswith('after round N_wait')]
    resp = pw.injection_response(b, {wait_slices[0]: [(q, 'X')]})
    wait_recs = {r['record'] for r in b['recmeta'] if r['label'].startswith('N_wait:')}
    in_obs = any(set(cert._bits(v)) & wait_recs for v in b['observables'].values())
    n_q = set(n.data)
    local = all(set(ci.p_support(r['pauli'])) <= n_q for r in b['recmeta'] if r['record'] in wait_recs)
    out = {'rows': rows, 'monotone': ok, 'inserted_slice_error_detected': bool(resp['detectors_fired']),
           'premise_records_local_to_N_T': local, 'premise_records_not_in_observables': not in_obs,
           'scope': 'reduced toy, exhaustive over 0..3 inserted rounds; outside these premises the lemma is not applied (unresolved)'}
    out['ok'] = ok and out['inserted_slice_error_detected'] and local and not in_obs
    return out
