"""Approved D4 post cadence: two P stages, one native N round per stage.

The explicit assembly body below is copied from the preserved `_four_seam`
implementation; its only body change is the independent expected boundary
state calculation. A private function namespace selects PostProduction and
the active-layer ledger. Frozen code and historical evidence stay intact.
This module does not assert production-window correspondence or adoption.
"""

import hashlib
from functools import partial
from pathlib import Path

from cultiv._outer import _four_seam as fs
from cultiv._outer import _four_timeline as timeline
from cultiv._outer._four_d4_flow import _with_globals

SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
FROZEN_SOURCE_SHA256 = '1d620a6248780a731221483ecdbb078867914767c70d8b4ac7c525fb90809be2'


class PostProduction(fs.FourProduction):
    def __init__(self, *args, post_stage_layers=12, **kwargs):
        if post_stage_layers not in (12, 16):
            raise ValueError('only approved 12- or 16-layer post stages are supported')
        super().__init__(*args, **kwargs)
        self.post_stage_layers = post_stage_layers
        self.post_alignment_wait_omitted = 0
        self.post_side = None
        self.post_stage_start = None
        self.post_idle_intervals = []

    def resume(self, side, memory):
        if self.post_side is not None:
            raise ValueError('post cadence supports exactly one selected neighbour')
        super().resume(side, memory)
        self.post_side = side

    def _nt_ops(self):
        side = self.post_side
        hold = self.post_stage_start is not None and self.layer()-self.post_stage_start >= fs.PERIOD
        if hold:
            if side in self.hold:
                raise ValueError('selected neighbour already held')
            self.hold.add(side)
        try:
            return super()._nt_ops()
        finally:
            if hold:
                self.hold.remove(side)

    def add_layers(self, layers, label):
        if label != 'post_round':
            return super().add_layers(layers, label)
        from cultiv._outer import _four_interface as fi
        if fi.R_END != 2 or len(layers) != self.post_stage_layers or fs.PERIOD != 6:
            raise ValueError(f'approved post cadence requires two {self.post_stage_layers}-layer P stages and six-layer N rounds')
        if self.post_side is None or self.mem[self.post_side].layers_done != 0 or self.post_idle_intervals:
            raise ValueError('post cadence must begin on a freshly resumed neighbour')
        records = []
        for _ in range(2):
            self.post_stage_start = self.layer()
            self.post_idle_intervals.append([self.layer()+6, self.layer()+self.post_stage_layers])
            try:
                records.extend(super().add_layers(layers, label))
            finally:
                self.post_stage_start = None
        return records

    def idle(self, n, label):
        if label != 'post_wait':
            return super().idle(n, label)
        # The selected memory clock advances only on its active layers.
        # Elapsed-clock alignment would incorrectly append four N layers
        # after the approved32-layer c1 post, despite N already being phase0.
        if (self.post_side is None or len(self.post_idle_intervals) != 2
                or self.mem[self.post_side].layers_done != 12
                or self.layer() != self.start[self.post_side]+2*self.post_stage_layers
                or n != fs.wait_layers(self.layer(), self.start[self.post_side])):
            raise ValueError('post wait requires completed approved stages and selected N phase0')
        self.post_alignment_wait_omitted = n


def expected_states(attempt_layers, k, segments, *, ba, selected, offsets=None, post_stage_layers=12):
    """Independent policy arithmetic; spectators use the unchanged timeline."""
    if post_stage_layers not in (12, 16) or segments['split'] != 2*post_stage_layers:
        raise ValueError('post duration differs from the approved stage length')
    out = timeline.boundary_states_selected(attempt_layers, k, segments, ba=ba, selected=selected, offsets=offsets)
    for boundary in ('B_split_end', 'B_H2'):
        if boundary not in out:
            continue
        row = out[boundary]['neighbours'][selected]
        active = 12 + (segments.get('h2', 0) if boundary == 'B_H2' else 0)
        row.update(layers=active, completed_rounds=active//6, phase=active%6, pending_round=bool(active%6))
    return out


def post_segment_ledger(prod, mem, side, marks, *, gp_code, n_code):
    out = fs.post_segment_ledger(prod, mem, side, marks, gp_code=gp_code, n_code=n_code)
    start, end = prod.start[side], marks['B_split_end']
    active_ends = [t+1 for t in range(start, len(prod.active)) if side in prod.active[t]]
    completions = [active_ends[n-1] for n in mem.completions]
    active = sum(side in row for row in prod.active[start:end])
    out.update(n_completions=completions,
               n_rounds_completed_in_post=sum(start < t <= end for t in completions),
               n_phase_at_split_end=active % fs.PERIOD,
               selected_active_layers_in_post=active,
               selected_idle_intervals=[list(v) for v in prod.post_idle_intervals],
               elapsed_alignment_wait_omitted=prod.post_alignment_wait_omitted,
               cadence_policy=f'P{prod.post_stage_layers}; N6 then idle{prod.post_stage_layers-6}; repeat twice')
    return out


def actual_instance(*args, **kwargs):
    if kwargs.get('k', 0):
        # The full retry assembler verifies erasure and record isolation on
        # the complete emitted stream before running the same exact judges.
        from cultiv._outer import _four_d4_retry
        return _four_d4_retry.actual_instance(*args, **kwargs)
    if hashlib.sha256(Path(fs.__file__).read_bytes()).hexdigest() != FROZEN_SOURCE_SHA256:
        raise ValueError('frozen assembly source changed; explicit post implementation needs review')
    kwargs = dict(dict(k=0, offsets=None, merge_rounds=None, flow=True, window=True,
                       local_symbols=None, return_internals=False), **kwargs)
    d = args[0] if args else kwargs['d']
    c = args[1] if len(args) > 1 else kwargs['c']
    stage = 16 if (d, c) == (3, 1) else 12
    schedule = _with_globals(fs.production_schedule, FourProduction=partial(PostProduction, post_stage_layers=stage))
    run = _with_globals(_run, **dict(fs.__dict__, production_schedule=schedule,
                                   post_segment_ledger=post_segment_ledger,
                                   expected_states=partial(expected_states, post_stage_layers=stage)))
    try:
        return run(*args, **kwargs)
    except fs.BlockedPath as ex:
        return {'ok': False, 'status': ex.status, 'reason': ex.reason}


def _run(d, c, side, *, m_work, rc, ba, relabel, strip, n_code, ctx_layout, k, offsets, merge_rounds, flow, window,
                     local_symbols=None, return_internals=False):
    from cultiv import _packed_contract as pc
    from cultiv._construction import _surface_finish as sf
    from cultiv._construction import _surface_finish_circuit as sfc
    from cultiv._outer import _four_geometry as fg
    from cultiv._outer import _four_interface as fi
    # P32: the actual program, its certificates, the window and the production seam all use the approved merge
    # round count (no shortened default)
    merge_rounds = fi.MERGE_ROUNDS if merge_rounds is None else merge_rounds
    _progress('assembly:start', d=d, c=c, side=side, k=k, merge_rounds=merge_rounds)
    fx = sfc.fixed_stream(d, c)
    smp = sfc.production_sampler(d)
    q2i: dict[Any, int] = {pc.key(q): i for q, i in smp.master_q2i.items()}
    gp = fg.candidate_patch(d, c, 0, 0)
    wrap_gp, rc_gp = adopted_gpad_round(d, c, gp)          # rc_gp: the round dict (never the status wrapper)
    p_keys = {_k(q) for q in gp['code'].data}
    if not p_keys <= set(q2i):
        raise BlockedPath('blocked_prefix_map', 'G_pad data keys outside the master stream frame')
    res = _cached_reservation(d)
    codes = {side: n_code}
    for s, cd in (ctx_layout or {}).items():
        if s != side and cd is not None:
            lv = layout_neighbour(d, s, cd, res)
            if lv['status'] == 'valid':
                codes[s] = lv['n']
    mems, sideq = {}, {}
    try:
        for i, s in enumerate(SIDE_ORDER):
            if s in codes:
                mems[s], sideq[s] = neighbour_memory(codes[s], q2i, i, c, local_symbols=local_symbols)
    except (ci.ToolError, sfc.ConstructionUnavailable) as ex:
        raise BlockedPath('blocked_neighbour_schedule', f'{type(ex).__name__}: {str(ex)[:160]}')
    off = {s: (offsets or ACTUAL_OFFSETS)[s] for s in mems}
    try:
        sch = production_schedule(fx, mems, off, k, q2i=q2i, side_qubits=sideq)
    except (ci.ToolError, sfc.ConstructionUnavailable) as ex:
        raise BlockedPath('blocked_neighbour_schedule', f'{type(ex).__name__}: {str(ex)[:160]}')
    prod, tb = sch['prod'], sch['table']
    sprobs = schedule_problems(sch, fx, off, k)
    if sprobs:
        raise BlockedPath('blocked_schedule', sprobs[0])
    if k:
        rule = _restart_rule_of(fx)
        if rule != 'first_touch_reset':
            raise BlockedPath('blocked_restart', f'restart rule {rule} (k >= 1 needs first-touch resets)')
    qi = lambda key: q2i.setdefault(_k(key), len(q2i))
    seg: dict[str, int] = {'prefix': tb['A'], 'escape': fx['n_layers'] - tb['A']}
    marks = {'B_open': tb['B_open_global'], 'B_prep': tb['B_prep_global']}
    p_idx = sorted(qi(q) for q in gp['code'].data)
    # G_pad reset layer and the adopted G_pad round (original frame)
    lo = prod.layer()
    prod.add_layers([[sfc_op('RX' if b == 'X' else 'R', [qi(q)]) for q, b in gp['resets']]], 'g_pad_reset')
    gp_map = _round_index_map(rc_gp, q2i)
    gp_ops = _circuit_ops(rc_gp['circuit'], gp_map)
    prod.add_layers(gp_ops, 'g_pad_round')
    seg['g_pad'] = prod.layer() - lo
    marks['B_P'] = prod.layer()
    if ba:
        prod.add_layers([[sfc_op('H', p_idx)]], 'h1')
        seg['h1'] = 1
        marks['B_H1'] = prod.layer()
    lo = prod.layer()
    p_round = to_physical(rc_gp['circuit'], ba)              # P's round in its physical frame (P^H inside [H1, H2))
    prod.add_layers(_circuit_ops(p_round, gp_map), 'pre_merge_round')
    w = wait_layers(prod.layer(), prod.start[side])
    prod.idle(w, 'wait')
    seg['pre_merge'] = prod.layer() - lo
    marks['B_merge_start'] = prod.layer()
    prod.stop(side)
    lo = prod.layer()
    s_idx = sorted(qi(q) for q in strip)
    prep_op, meas_op = ('R', 'M') if relabel else ('RX', 'MX')        # work RX / MX in the physical frame
    prod.add_layers([[sfc_op(prep_op, s_idx)]], 'strip_prep')
    link = frame_link(rc['circuit'], ba=ba, relabel=relabel)
    m_map = _round_index_map(rc, q2i)
    phys_m = stim.Circuit(link['phys_circuit'])
    merge_recs = []
    for _ in range(merge_rounds):
        merge_recs.append(prod.add_layers(_circuit_ops(phys_m, m_map), 'merge_round'))
    prod.add_layers([[sfc_op(meas_op, s_idx)]], 'strip_measure')
    seg['merge'] = prod.layer() - lo
    marks['B_merge_end'] = prod.layer()
    try:
        mem2, _ = neighbour_memory(n_code, q2i, 4, c, local_symbols=local_symbols)
    except (ci.ToolError, sfc.ConstructionUnavailable) as ex:
        raise BlockedPath('blocked_neighbour_schedule', f'resume: {type(ex).__name__}')
    prod.resume(side, mem2)
    lo = prod.layer()
    prod.add_layers(_circuit_ops(p_round, gp_map), 'post_round')
    prod.idle(wait_layers(prod.layer(), prod.start[side]), 'post_wait')       # N_s completes its resumed round
    seg['split'] = prod.layer() - lo
    marks['B_split_end'] = prod.layer()
    if ba:
        prod.add_layers([[sfc_op('H', p_idx)]], 'h2')
        seg['h2'] = 1
        marks['B_H2'] = prod.layer()
    if sfc.layer_conflicts(prod.stream.blocks):
        raise BlockedPath('blocked_schedule', f'{sfc.layer_conflicts(prod.stream.blocks)} layer conflicts in the assembled program')
    from cultiv._outer import _four_timeline as tl
    in_h = {'B_H1', 'B_merge_start', 'B_merge_end', 'B_split_end'} if ba else set()
    got = derived_states(prod, tb, marks, frame_of=lambda b: 'H' if b in in_h else 'original')
    exp = expected_states(tb['A'], k, seg, ba=ba, selected=side, offsets=off)
    st_probs = tl.state_problems(exp, got)
    circ = prod.circuit()
    out: dict[str, Any] = {'table': {kk: v for kk, v in tb.items()}, 'segments': seg, 'wait': w, 'marks': marks,
                           'boundary_state_problems': st_probs, 'ledger': resource_ledger(sch, wait=w), 'frame': {kk: link[kk] for kk in
                           ('ba', 'relabel', 'h_eff', 'work_digest', 'phys_digest', 'h_layers')}, 'contract': phys_contract(ba, relabel),
                           'n_qubits': circ.num_qubits, 'n_records': circ.num_measurements, 'program_digest': ci._sha(str(circ))}
    # the assembled program as built (read from prod.segments; recorded before any early return)
    seg_layers = lambda lab: sum(sg['layers'][1] - sg['layers'][0] for sg in prod.segments if sg['label'] == lab)
    out['assembly'] = {'merge_rounds': merge_rounds, 'merge_blocks': sum(1 for sg in prod.segments if sg['label'] == 'merge_round'),
                       'g_pad_reset_layers': seg_layers('g_pad_reset'), 'g_pad_round_layers': seg_layers('g_pad_round'),
                       'adopted_gpad_round_layers': len(gp_ops), 'gpad_round': {'digest': wrap_gp['digest'], 'path': wrap_gp.get('path')}}
    if return_internals:
        out['_internals'] = _production_internals(prod, marks, circ)
    # rev 26-27: the production-window correspondence is an independent, UNVERIFIED technical item (pending, never
    # part of a certificate); its factual ledger and the diagnostic gap classification are recorded
    pled = post_segment_ledger(prod, mem2, side, marks, gp_code=gp['code'], n_code=n_code)
    out['production_window_correspondence'] = {'status': 'pending', 'reason': PWC_PENDING_REASON, 'ledger': pled,
                                               'gap': production_window_gap(pled)}
    _progress('assembly:done', n_qubits=out['n_qubits'], n_records=out['n_records'])
    # decomposition: every op after B_prep acts on the P-N part only or on one spectator only
    spect = {s: q for s, q in sideq.items() if s != side}
    allspec = set().union(*spect.values()) if spect else set()
    bad, pn_idx = 0, set()
    for t in range(tb['B_prep_global'], prod.layer()):
        for op in prod.stream.blocks[t]:
            qs = {x if isinstance(x, int) else x[1] for x in op.targets if isinstance(x, int) or (isinstance(x, tuple) and x[0] in 'xyz')}
            if qs & allspec and not any(qs <= v for v in spect.values()):
                bad += 1
            elif not qs & allspec:
                pn_idx |= qs
    out['decomposition'] = {'ok': bad == 0, 'mixed_ops': bad, 'spectators': sorted(spect)}
    i2key = {i: k_ for k_, i in q2i.items()}
    out['pn_keys'] = sorted((list(i2key[i]) for i in pn_idx if isinstance(i2key.get(i), tuple)), key=str)
    if bad:
        raise BlockedPath('blocked_decomposition', f'{bad} ops couple a spectator with another part')
    # P22 prefix contract on the assembled program
    _progress('prefix_contract:start', b_prep=tb['B_prep_global'])
    pcon = prefix_contract(d, c, circ, sch['gmap'], q2i, b_prep=tb['B_prep_global'])
    _progress('prefix_contract:done', status=pcon.get('status'), n_relations=pcon.get('n_relations'))
    out['prefix_contract'] = pcon
    if pcon['status'] != 'certified':
        raise BlockedPath(pcon['status'], pcon.get('reason') or 'prefix contract')
    out['physical_round_flows'] = phys_flow_problems(rc, relabel)
    if not flow:
        return dict(out, ok=False, status='pending', reason='flow certificate not requested')
    # the P-N part: P / strip ops from B_prep, N_s ops from its last round boundary <= B_prep
    n_q = sideq[side]
    t_n = tb['B_prep_global'] - ((tb['B_prep_global'] - (tb['T0'] - off[side])) % PERIOD)     # N_s's last round boundary
    keep = set(range(len(q2i))) - allspec
    sub, loc, rec_g = _pn_subcircuit(prod, lambda qs: t_n if set(qs) <= n_q else tb['B_prep_global'], keep)
    out['pn_part'] = {'n_qubits': sub.num_qubits, 'n_records': sub.num_measurements, 'n_cut_layer': t_n}
    _progress('pn_subcircuit:done', n_qubits=sub.num_qubits, n_records=sub.num_measurements)
    if sub.num_qubits > MAX_FLOW_QUBITS:
        raise BlockedPath('blocked_flow_size', f'P-N part of {sub.num_qubits} qubits above {MAX_FLOW_QUBITS}')
    fsp = flow_space(sub)
    _progress('flow_space:done', status=fsp.get('status'))
    if fsp['status'] != 'complete':
        raise BlockedPath('blocked_flow', f'P-N flow space not complete: {fsp.get("reason")}')
    n = sub.num_qubits
    s_act = sf.actual_input_code(d, c)
    bits = lambda pl: _key_bits(pl, q2i, loc)
    try:
        log_in = {'X_P': bits(s_act.logical_x), 'Z_P': bits(s_act.logical_z), 'X_N': bits(n_code.logical_x), 'Z_N': bits(n_code.logical_z)}
        log_out = {'X_P': bits(gp['code'].logical_x), 'Z_P': bits(gp['code'].logical_z), 'X_N': log_in['X_N'], 'Z_N': log_in['Z_N']}
        stabs_in = [bits(t.pauli) for t in s_act.tiles] + [bits(t.pauli) for t in n_code.tiles]
        stabs_out = [bits(t.pauli) for t in gp['code'].tiles] + [bits(t.pauli) for t in n_code.tiles]
    except KeyError as ex:
        raise BlockedPath('blocked_flow', f'logical / stabiliser qubit {ex} not in the P-N part')
    con = out['contract']
    ins = ideal_instrument_problems(fsp['flows'], n, log_in, log_out, stabs_in, stabs_out, con['target'])
    claim = _target_claim(fsp['flows'], n, _prod_vec(log_in, con['target'], n), stabs_in)
    claim_ok = claim is not None and flow_holds(sub, claim) and not flow_holds(sub, claim[:5] + (1 - claim[5],))
    pf = {'ok': bool(ins['ok'] and claim_ok and con['consistent'] and not out['physical_round_flows'] and not st_probs),
          'flow_space': {kk: fsp[kk] for kk in ('status', 'completeness', 'reason')}, 'logical_instrument': ins,
          'target_claim': {'ok': claim_ok, 'records': None if claim is None else [rec_g[i] for i in range(claim[4].bit_length()) if (claim[4] >> i) & 1],
                           'sign': None if claim is None else claim[5]},
          'frame': link, 'contract': con, 'schedule': {'table': out['table'], 'boundary_state_problems': st_probs[:4]},
          'prefix_contract': {kk: pcon.get(kk) for kk in ('status', 'n_relations', 'snapshot')},
          'merge_rounds': merge_rounds, 'merge_blocks': out['assembly']['merge_blocks']}
    pf['status'] = 'certified' if pf['ok'] else 'failed'
    _progress('instrument:done', status=pf['status'])
    out['program_flow'] = pf
    out['merge_rounds'] = merge_rounds
    if window:
        out['window_ledger'] = actual_window_ledger(d, c, side, m_work=m_work, rc=rc, rc_gp=rc_gp, ba=ba, relabel=relabel, strip=strip,
                                                    n_code=n_code, gp=gp, merge_rounds=merge_rounds, local_symbols=local_symbols)
    out['ok'] = bool(pf['ok'] and (not window or out['window_ledger'].get('ok')))
    out['status'] = 'certified' if out['ok'] else 'failed'
    _progress('actual_instance:done', status=out['status'])
    return out

