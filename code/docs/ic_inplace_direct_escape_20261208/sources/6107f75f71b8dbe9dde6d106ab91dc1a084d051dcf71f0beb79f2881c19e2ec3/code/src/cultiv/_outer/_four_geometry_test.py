"""plan-16/20 R2 (``four_patch_code_mismatch_count``, ``four_patch_distance_shortfall_count``): the side / slot
table of every W_c, the G_pad candidates with exact static distances, the signed map of every S_act generator with
its negative controls (review F29), the three distance methods cross-checked, checks 0-5 with the C_pre window from
B_prep and the common footprint (computed here, and from the stored four_patch records written by
``_four_run_test.py::test_four_patch`` / ``test_four_footprint``)."""

import json

from cultiv._outer import CELLS
from cultiv._outer import _four_geometry as fg
from cultiv._outer import _metrics


def test_side_tables():
    from cultiv._construction import _surface_finish as sf
    probs, rep = [], {}
    for d, c in CELLS:
        t = fg.corner_table(d, c)
        probs += [f'd{d} c{c}: {x}' for x in t['problems']]
        rep[f'd{d}c{c}'] = {'beta': {s: t[s]['beta'] for s in fg.SIDES}, 'irregular': {s: len(t[s]['irregular']) for s in fg.SIDES},
                            'slots': {s: len(t[s]['slots']) for s in fg.SIDES}, 'tracking_only': len(t['tracking_only']),
                            'w_c': t['w_c'], 'edge': {s: t[s]['edge_coordinate'] for s in fg.SIDES},
                            'grafted_irregular': {s: t[s]['irregular'] for s in fg.SIDES if t[s]['beta'] not in ('X', 'Z')},
                            'integer_edges': fg.integer_edges(sf.actual_input_code(d, c))}
    _metrics.record('four_patch_code_mismatch_count', 'side_tables', probs, rep)


def test_g_pad_candidates():
    """G_pad (construction, check 0 and static exact distance, check 5) for every corner: theta 0 / 1 / 2 on every
    side with a pure boundary type (the grafted side stays 0).  Recorded per candidate; candidate failures are
    results (never an impossibility); a tool exception is counted.  Window / C_pre (check 4) and the common
    footprint follow."""
    from cultiv._construction import _surface_finish as sf
    probs, rep = [], {}
    for d, c in CELLS:
        s_act = sf.actual_input_code(d, c)
        tbl = fg.side_table(s_act)
        pure = [s for s in fg.SIDES if tbl[s]['beta'] in ('X', 'Z')]
        for th in (0, 1, 2):
            theta = {s: (th if s in pure else 0) for s in fg.SIDES}
            key = f'd{d}c{c}/theta{th}'
            try:
                r = fg.g_pad(s_act, theta)
                row = {k: r.get(k) for k in ('status', 'reason', 'n_new', 'n_replaced', 'k', 'noncommuting_pairs', 'colouring', 'rect',
                                             'grafted_end_cells', 'grafted_end_choice', 'noncommuting_examples', 'logical_extension')}
                if r['status'] == 'constructed':
                    row['static_distance'] = fg.static_distance(r['code'])
                rep[key] = row
            except Exception as ex:                      # a tool failure is counted, never hidden
                probs.append(f'{key}: {type(ex).__name__}: {str(ex)[:160]}')
    _metrics.record('four_patch_code_mismatch_count', 'g_pad_candidates', probs, rep, assert_zero=False)
    # check 5 per corner: at least one padded candidate (theta > 0) with EXACT static dX, dZ >= 15; an upper bound only
    # is not a certificate (counted, never rounded up)
    short = []
    for d, c in CELLS:
        ok = [k for k, r in rep.items() if k.startswith(f'd{d}c{c}/') and not k.endswith('theta0') and r.get('static_distance')
              and all(r['static_distance'][b]['status'] == 'exact' and (r['static_distance'][b]['value'] or 0) >= 15 for b in 'XZ')]
        if not ok:
            short.append(f'd{d} c{c}: no padded candidate with exact static dX, dZ >= 15 '
                         f'({ {k.split("/")[1]: rep[k].get("static_distance") for k in rep if k.startswith(f"d{d}c{c}/")} })')
    _metrics.record('four_patch_distance_shortfall_count', 'g_pad_static_distance', short, {}, assert_zero=False)
    assert not probs and not short, (probs[:3], short[:3])


def test_g_pad_signed():
    """F29: the signed map of every corner's padded candidates (theta 1 / 2): every S_act generator (W_c tile with
    its compiler records and exactly derived b; g_c with its existing b and records) maps to one G_pad generator,
    changed relations hold exactly on producer + reset layer, the reset layer / strip rule / padding rectangle are
    recomputed.  Negatives (each must be rejected): g_c b flipped, g_c omitted, internal change, double
    initialisation, strip basis, padding boundary, a dropped record, swapped records."""
    from cultiv._construction import _surface_finish as sf
    probs, rep = [], {}
    for d, c in CELLS:
        s_act = sf.actual_input_code(d, c)
        pure = [s for s in fg.SIDES if fg.side_table(s_act)[s]['beta'] in ('X', 'Z')]
        claims = fg.signed_inputs(d, c)
        for th in (1, 2):
            key = f'd{d}c{c}/theta{th}'
            gp = fg.g_pad(s_act, {s: (th if s in pure else 0) for s in fg.SIDES})
            if gp['status'] != 'constructed':
                probs.append(f'{key}: {gp["status"]} {gp.get("reason")}')
                continue
            v = fg.validate(d, c, s_act, gp, claims)
            probs += [f'{key}: {x}' for x in v['problems']]
            rep[key] = {'n_rows': v['n_rows'], 'n_changed': v['n_changed'], 'digest': v['digest'],
                        'changed': [{k: r.get(k) for k in ('kind', 'producer', 'b', 'b_exact', 'relation')} | {'n_records': len(r.get('records') or []), 'n_added': len(r['added'])}
                                    for r in v['signed_map']]}
            if th != 1:
                continue
            # plan-28 N1 (all 8 corners): every required negative -- (i) not a no-op, (ii) rejected, (iii) the kind's
            # reason; record kinds with the oracle selection; flip_b_g_c with both exact signs
            neg = {}
            for kind in fg.required_negatives(d, c):
                ev = fg.negative_evidence(d, c, s_act, gp, claims, kind)
                neg[kind] = ev
                if not ev['passes']:
                    probs.append(f'{key}: negative {kind} fails (not_noop {ev["not_noop"]}, rejected {ev["rejected"]}, '
                                 f'reason {ev["reason_matches"]}, kind evidence {ev["kind_evidence"]}; {ev["detail"].get("unconstructible") and "unconstructible" or ""})')
            rep[key]['negatives'] = neg
            # diagnosis of the plan-27 record targets (the first changed row's first record dropped; row 0 given row 1's
            # records): (a) no-op, (b) a valid alternative relation (one sign holds exactly, accepted by 'derive'),
            # (c) a validate defect (no flow but accepted), (d) a tool disagreement
            done = [e for e in gp['extension'] if e['kind'] == 'measured' and e['added']]
            legacy = {}
            for kind in ('drop_record', 'swap_records'):
                if len(done) < 2:
                    legacy[kind] = {'class': 'not_applicable', 'rows': len(done)}
                    continue
                cl = claims[done[0]['input']]
                before = tuple(sorted(cl['records']))
                after = before[1:] if kind == 'drop_record' else tuple(sorted(claims[done[1]['input']]['records']))
                c2 = {k: dict(v) for k, v in claims.items()}
                c2[done[0]['input']] = dict(cl, records=after)
                accepted = not fg.validate(d, c, s_act, gp, c2)['problems']
                o = fg.record_oracle(d, c, cl['producer'], done[0]['input'], after)
                cls_ = ('a_noop' if after == before else 'd_tool_disagreement' if not o['agree'] else
                        'b_valid_alternative' if (o['exact_holds'] or o['exact_opposite']) else 'c_validate_defect' if accepted else 'rejected')
                legacy[kind] = {'records_before': list(before), 'records_after': list(after), 'oracle': o, 'validate_accepts': accepted, 'class': cls_}
            rep[key]['plan27_record_targets'] = legacy
            if any(v.get('class') == 'c_validate_defect' for v in legacy.values()):
                probs.append(f'{key}: validate accepts a record set with no flow (validate defect)')
    _metrics.record('four_patch_code_mismatch_count', 'g_pad_signed', probs, rep)


def _toy_e1():
    """A 3 x 3 rect P whose W slots are completed through a strip column u = -1 (fixed: P's other tiles and the
    4-body band cells), and a variant with an extra weight-2 'graft-like' boundary tile."""
    from cultiv._construction import _common_interface as ci
    p = ci.rect_code(0, 2, 0, 2, 'A', 'standard', name='P')
    strip = [(-1, 0), (-1, 1), (-1, 2)]
    boundary = [t for t in p.tiles if t.measure is not None and t.measure[0] < 0]
    keep = [t for t in p.tiles if t not in boundary]
    sites = set(p.data) | set(strip)
    band = []
    for v in range(-1, 3):
        corners = [(-1, v), (0, v), (-1, v + 1), (0, v + 1)]
        inside = [q for q in corners if q in sites]
        if len(inside) >= 3:
            band.append(ci.Tile(ci.pauli((q, ci.colour_basis(-0.5, v + .5, 'A')) for q in inside), (-0.5, v + .5)))
    toys = {'rect_w': (boundary, keep + band, strip)}
    graft = ci.Tile(ci.pauli([((0, 1), 'Z'), ((0, 2), 'Z')]), (-1.0, 1.5))
    toys['graft_like'] = (boundary + [graft], keep + band, strip)
    # a fixed tile on the strip itself in the boundary basis: adding it to a boundary tile keeps the group, so the
    # class reduction is non-trivial (classes < solutions)
    strip_tile = ci.Tile(ci.pauli((q, boundary[0].basis) for q in strip), (-1.5, 1.0))
    toys['fixed_span'] = (boundary, keep + band + [strip_tile], strip)
    return toys


def _rref(rows: list[int]) -> tuple:
    piv: dict[int, int] = {}
    for v in rows:
        while v and (v.bit_length() - 1) in piv:
            v ^= piv[v.bit_length() - 1]
        if v:
            piv[v.bit_length() - 1] = v
    for b in sorted(piv):                                  # full reduction: a canonical basis of the span
        for b2 in piv:
            if b2 != b and (piv[b2] >> b) & 1:
                piv[b2] ^= piv[b]
    return tuple(sorted(piv.values()))


def test_grafted_extension_toy():
    """plan-24 S2d tool checks (``four_grafted_side_construction_mismatch_count`` / negatives):
    E1 -- the solution set equals the exhaustive beta x y oracle with the full non-linear commutation check (no miss,
    no excess), every solution passes the full check (linearity), and the sequential asc / desc completion is in it;
    schedule search -- on toy schedule spaces the pruned search (K1 / K2 / K3) accepts exactly the digests of the
    unpruned exhaustive search; the ZZ-parity schedule whose single-CX partial flow fails is accepted by the search and
    rejected by the per-insertion (greedy) check; the hook-cancelling schedule is accepted; manifests with a K3 prune
    whose cone is still open, an out-of-list prune labelled failure, or forged coverage are rejected."""
    import stim
    from cultiv._construction import _common_interface as ci
    from cultiv._construction import _surface_finish_circuit as sfc
    probs, rep = [], {}
    # ── E1 ──
    for name, (boundary, fixed, strip) in _toy_e1().items():
        r = fg.e1_solutions(boundary, fixed, strip)
        got = set(r['solutions'])
        want = fg.e1_oracle(boundary, fixed, strip)
        rep[f'e1_{name}'] = {'n_solutions': len(got), 'n_oracle': len(want), 'prunes': r['prunes']}
        if got != want:
            probs.append(f'E1 {name}: {len(got - want)} excess, {len(want - got)} missing vs the oracle')
        allq = sorted({q for t in boundary + fixed for q, _ in t.pauli} | set(strip))
        sp = ci.Space(tuple(allq))
        fv = [sp.vec(t.pauli) for t in fixed]
        # group classes: the variants of all classes are exactly the solution set, and every variant generates the
        # same group as its class representative (so (a) / D1 per class are exact)
        rc = fg.e1_classes(boundary, fixed, strip)

        def group(sol):
            rows = fv + [sp.vec(t.pauli) for t in fg.complete_tiles(boundary, sol)]
            return _rref(rows)
        variants, same_group = set(), True
        for cls in rc['classes']:
            g0 = group(fg.e1_class_solution(boundary, rc['cands'], cls))
            for sol in fg.e1_variants(boundary, rc['cands'], rc['spaces'], cls, {}):
                variants.add(sol)
                same_group &= group(sol) == g0
        rep[f'e1_{name}']['classes'] = {'n_classes': len(rc['classes']), 'n_variants': len(variants), 'same_group': same_group}
        if variants != got:
            probs.append(f'E1 {name}: class variants {len(variants)} differ from the solution set {len(got)}')
        if not same_group:
            probs.append(f'E1 {name}: a variant generates a different group than its class')
        if name == 'fixed_span' and not len(rc['classes']) < len(variants):
            probs.append(f'E1 fixed_span: class reduction not exercised ({len(rc["classes"])} classes, {len(variants)} solutions)')
        for sol in got:
            vs = [sp.vec(t.pauli) for t in fg.complete_tiles(boundary, sol)]
            if not (all(sp.commute(a, b) for a in vs for b in fv) and all(sp.commute(a, b) for a in vs for b in vs)):
                probs.append(f'E1 {name}: a linear solution fails the full commutation check')
                break
        for order in ('asc', 'desc'):                    # the sequential completion (D4 rule) is one of the solutions
            taken, seq, ok = {}, [], True
            idx = sorted(range(len(boundary)), key=lambda i: (boundary[i].measure, boundary[i].pauli), reverse=order == 'desc')
            done = []
            for i in idx:
                t = boundary[i]
                cand = [s for s in sorted(strip) if any(abs(s[0] - q[0]) <= 2 and abs(s[1] - q[1]) <= 2 for q, _ in t.pauli)
                        and taken.get(s, t.basis) == t.basis]
                others = fv + [sp.vec(x.pauli) for x in done]
                tv = sp.vec(t.pauli)
                target = sum(1 << j for j, v in enumerate(others) if not sp.commute(tv, v))
                cols = [sum(1 << j for j, v in enumerate(others) if not sp.commute(sp.vec(ci.pauli([(s, t.basis)])), v)) for s in cand]
                sol = sfc._gf2_solve(cols, target) if target else []
                if sol is None:
                    ok = False
                    break
                qs = tuple(sorted(cand[j] for j in sol))
                taken.update({q: t.basis for q in qs})
                done.append(ci.Tile(ci.pauli(list(t.pauli) + [(q, t.basis) for q in qs]), t.measure))
                seq.append((i, qs))
            if ok and tuple(sorted(seq)) not in got:
                probs.append(f'E1 {name}: sequential {order} completion missing from the solution set')
    # ── schedule search toys ──
    # qubits a = 0, b = 1 (data), m = 2 (ancilla), c = 3, e = 4 (spectators), 5 = an idle filler qubit (its single-qubit
    # identity-like units only provide distinct insertion slots between the ancilla reset and its measurement)
    units = [(0, 'R', (2,), None), (1, 'Z', (5,), None), (2, 'Z', (5,), None), (3, 'M', (2,), 0), (4, 'MPP', ((0, 'X'), (1, 'X')), 1)]
    cx = lambda x, y, slot: ((('CX', (x, y)),), slot)
    variables = [{'name': 'sigma_a', 'domain': [cx(0, 2, 0), cx(0, 2, 1), cx(0, 2, 3)]},
                 {'name': 'sigma_b', 'domain': [cx(1, 2, 0), cx(1, 2, 1), cx(1, 2, 3)]},
                 {'name': 'sigma_c', 'domain': [cx(3, 4, 0), cx(4, 3, 0)]}]
    P = lambda s: stim.PauliString(s)
    flows = [{'name': 'zz_measure', 'start': P('ZZ____'), 'end': P('______'), 'records': [0]},
             {'name': 'zz_prepare', 'start': P('______'), 'end': P('ZZ____'), 'records': [0]},
             {'name': 'xx_nondestructive_hook', 'start': P('XX____'), 'end': P('______'), 'records': [1]},
             {'name': 'z_c_spectator', 'start': P('___Z__'), 'end': P('___Z__'), 'records': []}]
    accept = lambda circ, *_: fg.layer_conflicts(circ) == 0 and all(fg._flow_holds(circ, f, 6) for f in flows)
    pruned = fg.schedule_search(units, variables, flows, accept, nq=6)
    full = fg.schedule_search(units, variables, flows, accept, nq=6, prune=False, diagnostics=False)
    got = {a['digest'] for a in pruned['accepted']}
    want = {a['digest'] for a in full['accepted']}
    rep['schedule_toy'] = {'pruned': pruned['manifest'], 'n_accepted': len(got), 'n_oracle': len(want)}
    if got != want or not got:
        probs.append(f'schedule search: accepted {len(got)} vs exhaustive {len(want)} (must be equal and non-empty)')
    if pruned['manifest']['prunes']['K3'] == 0:
        probs.append('schedule search: the closed spectator flow never pruned (K3 not exercised)')
    if not pruned['manifest']['coverage_ok']:
        probs.append('schedule search: coverage does not add up')
    probs += [f'schedule manifest: {x}' for x in fg.check_manifest(units, variables, flows, pruned['manifest'], nq=6, claimed_status='accepted')]
    # ZZ parity: the complete schedule (CX a->m after the reset, CX b->m one layer later) is accepted; the per-insertion
    # (greedy) check rejects its first CX
    good = {0: 0, 1: 1, 2: 0}
    partial = fg._sched_build(units, variables, {0: 0})
    greedy_rejects = not fg._flow_holds(partial, flows[0], 6)
    search_accepts = any(a['assignment'] == good for a in pruned['accepted'])
    hook_partial_fails = not fg._flow_holds(partial, flows[2], 6)
    rep['zz_parity'] = {'greedy_rejects_partial': greedy_rejects, 'search_accepts_complete': search_accepts,
                        'hook_partial_fails': hook_partial_fails}
    if not (greedy_rejects and search_accepts and hook_partial_fails):
        probs.append(f'ZZ parity / hook positive cases not demonstrated: {rep["zz_parity"]}')
    # K2: a time-shared value without a reset is pruned by its value alone
    v2 = variables + [{'name': 'rho_noreset', 'domain': [((('CX', (3, 4)),), 0), ((('NORESET', (2,)),), 1)]}]
    k2 = fg.schedule_search(units, v2, flows, lambda *_: True, nq=6, diagnostics=False)
    if k2['manifest']['prunes']['K2'] == 0:
        probs.append('K2 (missing reset) not exercised')
    # K2 on a real rho cell: ancilla 2 re-used after its measurement (unit 3) needs its own reset; before the
    # measurement (slot 0, last operation R) no reset is required
    rho = {'name': 'rho_cell', 'kind': 'rho', 'ancilla': 2,
           'domain': [((('R', (2,)), ('CX', (3, 2)), ('M', (2,))), 3), ((('CX', (3, 2)), ('M', (2,))), 3), ((('CX', (3, 2)),), 0)]}
    k2_real = [fg._sched_k2(units, [rho], {0: a}, 0) for a in range(3)]
    rep['k2_rho'] = k2_real
    if k2_real != [False, True, False]:
        probs.append(f'K2 on a rho cell decided wrongly: {k2_real} (want [False, True, False])')
    k2m = fg.schedule_search(units, variables + [rho], flows, lambda *_: True, nq=6, diagnostics=False)
    probs += [f'K2 manifest: {x}' for x in fg.check_manifest(units, variables + [rho], flows, k2m['manifest'], nq=6, claimed_status='accepted')]
    # manifest negatives (review F36: every prune is evidenced and the coverage is recomputed from the evidence)
    neg = {}
    man = pruned['manifest']
    forged = dict(man, pruned=man['pruned'] + [{'rule': 'K3', 'prefix': [0], 'flow': 'zz_measure'}],
                  prunes=dict(man['prunes'], K3=man['prunes']['K3'] + 1))
    neg['k3_with_open_cone'] = bool(fg.check_manifest(units, variables, flows, forged, nq=6, claimed_status='accepted'))
    out_of_list = dict(man, prunes={'greedy_partial_flow': 3}, accepted=0)
    neg['out_of_list_prune_as_failure'] = bool(fg.check_manifest(units, variables, flows, out_of_list, nq=6,
                                                                 claimed_status='finite_family_failure'))
    cov = dict(man, leaves=man['leaves'] + 1)
    neg['coverage_forged'] = bool(fg.check_manifest(units, variables, flows, cov, nq=6, claimed_status='accepted'))
    neg['evidence_dropped'] = bool(fg.check_manifest(units, variables, flows, dict(man, pruned=[]), nq=6, claimed_status='accepted'))
    k1 = next(p for p in man['pruned'] if p['rule'] == 'K1')
    neg['counts_without_evidence'] = bool(fg.check_manifest(units, variables, flows, dict(
        man, pruned=[p for p in man['pruned'] if p is not k1]), nq=6, claimed_status='accepted'))
    neg['domain_sizes_forged'] = bool(fg.check_manifest(units, variables, flows, dict(man, domain_sizes=[3, 3, 1]), nq=6,
                                                        claimed_status='accepted'))
    neg['coverage_digest_forged'] = bool(fg.check_manifest(units, variables, flows, dict(man, coverage_digest='0' * 64), nq=6,
                                                           claimed_status='accepted'))
    neg['k1_relabelled_k3'] = bool(fg.check_manifest(units, variables, flows, dict(
        man, pruned=[dict(p, rule='K3', flow='zz_measure') if p is k1 else p for p in man['pruned']]), nq=6, claimed_status='accepted'))
    # code-review F36: an omitted leaf offset by a leaf equal to a full-length (legal) pruned branch, and a leaf outside
    # the actual domains, both with recounted leaves and a recomputed coverage digest
    v36 = [{'name': 'v0', 'domain': [cx(0, 2, 0)]}, {'name': 'v1', 'domain': [cx(0, 2, 0), cx(1, 3, 1)]}]
    m36 = fg.schedule_search(units, v36, [], lambda *_: True, nq=6, diagnostics=False)['manifest']
    full_k1 = [p for p in m36['pruned'] if len(p['prefix']) == 2]
    rep['f36_toy'] = {'pruned': m36['pruned'], 'leaves': m36['leaf_assignments'],
                      'genuine_legal': not fg.check_manifest(units, v36, [], m36, nq=6, claimed_status='accepted')}
    if not full_k1 or not rep['f36_toy']['genuine_legal']:
        probs.append(f'F36 toy: no legal full-length K1 prune ({rep["f36_toy"]})')
    else:
        pre = [list(full_k1[0]['prefix'])]
        dup = dict(m36, leaf_assignments=pre, accepted_leaves=[], accepted=0, accepted_digests=[],
                   coverage_digest=fg._coverage_digest([1, 2], m36['pruned'], [tuple(x) for x in pre], []))
        neg['leaf_equal_to_full_pruned_branch'] = bool(fg.check_manifest(units, v36, [], dup, nq=6, claimed_status='finite_family_failure'))
        out = [[0, 5]]
        dom = dict(m36, leaf_assignments=out, accepted_leaves=[], accepted=0, accepted_digests=[],
                   coverage_digest=fg._coverage_digest([1, 2], m36['pruned'], [tuple(x) for x in out], []))
        neg['leaf_outside_domain'] = bool(fg.check_manifest(units, v36, [], dom, nq=6, claimed_status='finite_family_failure'))
    rep['manifest_negatives'] = neg
    probs += [f'manifest negative {k} not rejected' for k, v in neg.items() if not v]
    _metrics.record('four_grafted_side_construction_mismatch_count', 'grafted_extension_toy', probs, rep)


def test_gext_negatives():
    """plan-24 G_ext negatives (each rejected): a beta-conflict E1 solution; a time-shared ancilla reused without a
    reset; a gate overlapping a production pair layer; a multi-CX insertion with an artificial edge; a multi-CX insertion
    with the wrong parity (the same ancilla twice); a connection cell centred on graft data; a delta = -1 strip on data /
    a production ancilla.  (The manifest forgeries -- K3 with an open cone, out-of-list prune as failure, forged
    coverage -- are in ``test_grafted_extension_toy``; tuple tampering in ``test_gext_tuple_reconstruction``.)"""
    from cultiv import _packed_contract as pc
    from cultiv._construction import _common_interface as ci
    neg, probs, rep = {}, [], {}
    boundary, fixed, strip = _toy_e1()['graft_like']
    sol = next(iter(fg.e1_oracle(boundary, fixed, strip)))
    used = [q for _, qs in sol for q in qs]
    xt = ci.Tile(ci.pauli([((0, 0), 'X'), ((0, 1), 'X')]), (-0.5, 0.5))
    if used:
        forged = tuple(sol) + ((len(boundary), (used[0],)),)
        neg['beta_conflict'] = any('beta conflict' in x for x in fg.e1_check_solution(boundary + [xt], fixed, strip, forged))
    else:
        neg['beta_conflict'] = False
        probs.append('toy solution uses no strip qubit (beta-conflict negative not exercised)')
    gp = fg.candidate_patch(3, 0, 1, 0)
    for v in ('reset_missing', 'pair_layer_overlap'):
        neg[v] = not fg.realisation(3, 0, gp, variant=v)['ok']
    # multi-CX insertions on the accepted greedy round: an artificial edge / the same ancilla twice (wrong parity)
    rc = fg.round_circuit(3, 0, gp)
    prim = rc['primitives'][0]
    a = rc['k2i'][prim['ancilla']]
    q0 = rc['k2i'][prim['tile'][0][0]]
    far = next(rc['k2i'][q] for q in gp['code'].data if abs(q[0] - prim['ancilla'][0]) > 2)
    import stim
    flat = list(rc['circuit'].flattened())
    k_meas = max(i for i, inst in enumerate(flat) if inst.name in ('M', 'MX') and any(t.value == a for t in inst.targets_copy()))
    k_cx = max(i for i, inst in enumerate(flat[:k_meas]) if inst.name == 'CX' and {t.value for t in inst.targets_copy()} == {q0, a})
    # (i) the needed CX q0 -- a plus a second CX from a far data qubit (artificial edge); (ii) the needed CX replaced by
    # the same CX twice (net parity 0 where parity 1 is needed)
    for name, repl in (('multi_cx_artificial_edge', lambda inst: [inst, ('CX', [far, a])]),
                       ('multi_cx_parity', lambda inst: [inst, inst])):
        c2 = stim.Circuit()
        for i, inst in enumerate(flat):
            if i == k_cx:
                for g in repl(inst):
                    c2.append('TICK')
                    c2.append(g) if not isinstance(g, tuple) else c2.append(g[0], g[1])
                c2.append('TICK')
                continue
            c2.append(inst)
        neg[name] = not fg.realisation(3, 0, gp, rc=dict(rc, circuit=c2))['ok']
    prod = set(pc.winner_ancillas(3, 0))
    graft = {(-0.5, 2.5), (-0.5, 3.5)}
    neg['graft_centred_connection_cell'] = bool(fg.gext_member_problems([], [[-0.5, 2.5]], data=set(gp['code'].data),
                                                                        production_ancillas=prod, graft_data=graft))
    neg['delta_minus_one_overlap'] = bool(fg.gext_member_problems([(-0.5, 2.5), sorted(prod)[0]], [], data=set(gp['code'].data) | graft,
                                                                  production_ancillas=prod, graft_data=graft))
    rep['negatives'] = neg
    probs += [f'negative {k} not rejected' for k, v in neg.items() if not v]
    _metrics.record('four_interface_negative_control_miss_count', 'gext_negatives', probs, rep)


def test_realisation_search_real():
    """plan-24 E2 on actual rounds: (a) regression -- where the greedy round passes, it is in the acceptance set of the
    complete search (theta 0 / 1 of d3 c0, theta 0 of d5 c0: the search base without variables reproduces the greedy
    circuit digest); (b) the d3 c0 grafted padding member whose greedy closure extension failed (theta_g 1 before the
    adaptive holes) is searched completely: status accepted / finite_family_failure / unresolved with a legal manifest
    (never a failure from a partial flow)."""
    from cultiv._construction import _surface_finish as sf
    from cultiv._construction import _packed_realisation as pr
    probs, rep = [], {}
    for d, c, th in ((3, 0, 0), (3, 0, 1), (5, 0, 0)):
        gp = fg.candidate_patch(d, c, th, 0)
        greedy = fg.realisation(d, c, gp)
        sp_ = fg.search_space(d, c, gp)
        # the greedy round = every variable at its first (greedy-position) value; it must be accepted by the search
        first = {i: 0 for i in range(len(sp_['variables']))}
        g_digest = ci_sha(fg._sched_build(sp_['units'], sp_['variables'], first))
        rs = fg.realisation_search(d, c, gp, greedy_first=False, budget=5000)
        rep[f'd{d}c{c}/theta{th}'] = {'greedy_ok': greedy['ok'], 'greedy_digest_reproduced': g_digest == greedy['digest'],
                                      'search_status': rs['status'], 'n_sigma': sum(1 for v in sp_['variables'] if v['kind'] == 'sigma'),
                                      'n_rho': sum(1 for v in sp_['variables'] if v['kind'] == 'rho'),
                                      'rho_domain': [len(v['domain']) for v in sp_['variables'] if v['kind'] == 'rho'][:4],
                                      'manifest_problems': rs['manifest']['legality_problems']}
        if greedy['ok'] and not (g_digest == greedy['digest'] and rs['status'] == 'accepted' and rs['digest'] == greedy['digest']):
            probs.append(f'd{d} c{c} theta {th}: the greedy round is not the first accepted schedule of the search')
        probs += [f'd{d} c{c} theta {th} manifest: {x}' for x in rs['manifest']['legality_problems']]
    s_act = sf.actual_input_code(3, 0)
    base = fg.g_pad(s_act, {s: 0 for s in fg.SIDES})
    gp = fg.pad_grafted(3, 0, base, 1)
    if gp['status'] != 'constructed':
        probs.append(f'd3 c0 grafted theta_g 1 member not constructed: {gp.get("reason")}')
    else:
        r = fg.realisation_search(3, 0, gp, budget=3000)
        rep['d3c0_grafted1_search'] = {k: r.get(k) for k in ('status', 'path', 'assignment', 'digest', 'manifest', 'variables')}
        if r['status'] not in ('accepted', 'finite_family_failure', 'unresolved'):
            probs.append(f'search status {r["status"]}')
        probs += [f'manifest: {x}' for x in r['manifest']['legality_problems']]
        # real-subspace oracle: a schedule space of at most 10^4 is also searched exhaustively without pruning
        if r['manifest']['total'] <= 10 ** 4:
            full = fg.realisation_search(3, 0, gp, budget=10 ** 5, prune=False)
            rep['d3c0_grafted1_oracle'] = {'status': full['status'], 'accepted': full['accepted_digests'], 'leaves': full['manifest']['leaves']}
            if set(full['accepted_digests']) != set(r['accepted_digests']):
                probs.append('real-subspace oracle: pruned and exhaustive acceptance sets differ')
    _metrics.record('four_hardware_realisation_mismatch_count', 'realisation_search_real', probs, rep)


def test_gext_verdict_review():
    """plan-26 S3d tool checks (V-items, toys): V4 applied -- two unjoined rect patches (k = 2): the logical quotient
    beyond P's logical pair has 2(k - 1) elements; a joined toy (k = 1) has none.  V4 not_applicable -- a reason table
    whose mode counts add up to the total, every reason linked, gives a verified failure; negatives: a table missing a
    mode, a reason linked to a defective item, an unlinked reason, are each refused by the gate."""
    from cultiv._construction import _common_interface as ci
    from cultiv._outer import _four_interface as fi
    probs, rep = [], {}
    p = ci.rect_code(0, 2, 0, 2, 'A', 'standard', name='P')
    n = ci.rect_code(0, 2, 5, 7, 'A', 'standard', name='N')
    both = ci.Code('PN', tuple(sorted(set(p.data) | set(n.data))), tuple(p.tiles) + tuple(n.tiles), p.logical_x, p.logical_z, None)
    lq = fi.logical_quotient(both, [p.logical_x, p.logical_z])
    lq1 = fi.logical_quotient(p, [p.logical_x, p.logical_z])
    rep['applied'] = {'k': lq['k'], 'dim_extra': lq['dim_extra'], 'expected': lq['expected'], 'k1_dim_extra': lq1['dim_extra'],
                      'rep_weights': [x['weight'] for x in lq['representatives']]}
    if not (lq['k'] == 2 and lq['dim_extra'] == 2 * (lq['k'] - 1) == lq['expected'] and lq1['dim_extra'] == 0):
        probs.append(f'V4 applied: logical quotient {rep["applied"]} (want 2(k-1) beyond the kept pair, 0 for k = 1)')
    if lq['representatives'] and not all(set(map(tuple, x['support'])) <= set(n.data) for x in lq['representatives']):
        probs.append('V4 applied: the extra logical of the unjoined toy is not localised on N')
    reasons = ['fixed_noncommuting'] * 3 + ['invalid: no strip site left'] * 2 + ['classes_all_noncommuting']
    cats = {fi.v7_category(x): {'status': 'agree'} for x in reasons}
    v7_ok = dict(fi.v7_status(cats, sorted(cats)), categories=cats)
    ok_items = dict({v: {'status': 'pass'} for v in ('V2', 'V3', 'V6', 'V8', 'E1')}, V5={'status': 'family_limit'}, V7=v7_ok)
    row = {'status': 'finite_family_failure', 'mode_reason': reasons, 'construction': {}}
    good = fi.v4_reason_table(reasons, ok_items, 6)
    v_good = fi.review_verdict(row, dict(ok_items, V4=good), 6)
    rep['not_applicable'] = {'table': good, 'verdict': v_good}
    if not (good['mode_coverage_complete'] and v_good['status'] == 'verified_family_failure'):
        probs.append(f'V4 not_applicable: complete linked table not verified: {v_good}')
    neg = {}
    refused = lambda r_, it: fi.review_verdict(r_, dict(it, V4=fi.v4_reason_table(list(r_.get('mode_reason') or []), it, 6)), 6)['status'] != 'verified_family_failure'
    neg['missing_mode'] = refused(dict(row, mode_reason=reasons[:-1]), ok_items)
    neg['defect_link'] = refused(row, dict(ok_items, V5={'status': 'defect'}))
    odd = reasons[:-1] + ['unexplained']
    neg['unlinked_reason'] = refused(dict(row, mode_reason=odd), ok_items)
    # plan-28 D1 / D2 gate negatives
    cats_ne = dict(cats, **{'fixed_noncommuting': {'status': 'not_evaluated'}})
    v7_inc = dict(fi.v7_status(cats_ne, sorted(cats_ne)), categories=cats_ne)
    neg['v7_incomplete'] = v7_inc['status'] == 'incomplete' and refused(row, dict(ok_items, V7=v7_inc))
    cats_miss = {k: v for k, v in cats.items() if k != 'classes_all_noncommuting'}
    v7_miss = dict(fi.v7_status(cats_miss, sorted(cats)), categories=cats_miss)
    neg['v7_category_missing'] = v7_miss['status'] == 'incomplete' and refused(row, dict(ok_items, V7=v7_miss))
    v7_none = dict(fi.v7_status({k: {'status': None} for k in cats}, sorted(cats)), categories={k: {'status': None} for k in cats})
    neg['v7_none_is_not_pass'] = v7_none['status'] != 'pass' and refused(row, dict(ok_items, V7=v7_none))
    a_fail = dict(row, mode_reason=['classes_a_fail'] * 6)
    neg['v8_not_applicable_linked'] = refused(a_fail, dict(ok_items, V8={'status': 'not_applicable'}))
    neg['v2_not_applicable_linked'] = refused(a_fail, dict(ok_items, V2={'status': 'not_applicable'}))
    neg['item_missing'] = refused(row, {k: v for k, v in ok_items.items() if k != 'V6'})
    neg['unknown_state'] = refused(row, dict(ok_items, V3={'status': 'looks_fine'}))
    neg['e1_item_missing'] = refused(row, {k: v for k, v in ok_items.items() if k != 'E1'})
    unres = lambda r_, it=ok_items: fi.review_verdict(r_, dict(it, V4=fi.v4_reason_table(list(r_.get('mode_reason') or []), it, 6)), 6)['status'] == 'unresolved'
    neg['e1_truncated'] = unres(dict(row, construction={'e1_truncated': 1}))
    neg['budget_stop'] = unres(dict(row, budget_stop=True))
    neg['e1_manifest_illegal'] = unres(dict(row, construction={'e1_manifest_illegal': 1}))
    neg['e1_manifest_item_illegal'] = unres(row, dict(ok_items, E1={'status': 'illegal_or_missing'}))
    neg['rank_disagreement'] = unres(dict(row, construction={'a_rank_disagreement': 1}))
    neg['realisation_unresolved'] = unres(dict(row, construction={'realisation_unresolved': 1}))
    neg['status_unresolved'] = unres(dict(row, status='unresolved'))
    rep['negatives'] = neg
    probs += [f'negative {k} not refused' for k, v in neg.items() if not v]
    _metrics.record('four_grafted_side_construction_mismatch_count', 'gext_verdict_review', probs, rep)


def _stream_modes(d, c, *, want=4, max_total=4096, th=0, tg=0, skip=0):
    """Modes of the grafted side of (d, c) on patch (th, tg) whose classes are enumerable (solvable domain), in order."""
    from cultiv._construction import _surface_finish as sf
    from cultiv._outer import _four_interface as fi
    side = fg.grafted_side(sf.actual_input_code(d, c))
    gp, bn, bc, p1 = fi._side_context(d, c, side, th, tg)
    out = []
    for mi, mode in enumerate(fi.gext_modes(d, c, gp['code'], bn, side)):
        if mi < skip:
            continue
        n, r = fi._mode_build(d, c, side, bn, bc, p1, mode)
        if r is None or r.get('class_stream') is None or not (1 < r['n_classes'] <= max_total):
            continue
        out.append((mi, r))
        if len(out) >= want:
            break
    return out


def test_e1_class_stream():
    """plan-28 D3 / D4.  (1) On enumerable d3 modes the stream's leaves are exactly the commuting classes of the
    materialised ``e1_classes`` order with the same numbers and k; its manifest passes ``check_e1_manifest``.  (2) On a
    real d5 mode with more than 4096 classes (the E1 truncation of the d5 c0 W expanded patch) the stream equals the
    unpruned exhaustive oracle (every class: ``class_commutes`` / ``class_k``).  (3) Resumed at many node budgets inside a
    mode, the stream gives the single-run manifest.  (4) ``check_e1_manifest`` rejects: an omission offset by a duplicate
    interval with recomputed counts and digest, a duplicated / skipped resume boundary, a pruned commuting prefix, a
    forged domain, a leaf inside a pruned interval, a forged k, a non-commuting class claimed as a leaf, a forged digest."""
    import copy
    import hashlib
    import itertools
    from cultiv._outer import _four_interface as fi
    probs, rep = [], {}

    def redigest(m):
        m['digest'] = hashlib.sha256(json.dumps({'domain_sizes': m['domain_sizes'], 'total': m['total'], 'intervals': m['intervals']},
                                                sort_keys=True).encode()).hexdigest()
        return m

    def recount(m):
        lv = [(x, k) for iv in m['intervals'] if iv['t'] == 'leaves' for x, k in zip(range(iv['a'], iv['b']), iv['k'])]
        kh = {}
        for _, k in lv:
            kh[str(k)] = kh.get(str(k), 0) + 1
        m['counts'] = {'leaves': len(lv), 'commuting': len(lv), 'pruned_weight': sum(iv['b'] - iv['a'] for iv in m['intervals'] if iv['t'] == 'pruned'),
                       'pruned': sum(1 for iv in m['intervals'] if iv['t'] == 'pruned'), 'k_hist': kh}
        return redigest(m)

    def negatives(man, chk):
        return _manifest_negatives(man, chk, recount, redigest)
    _e1_stream_d3(probs, rep, negatives)
    _e1_stream_d5(probs, rep, negatives)
    _metrics.record('four_grafted_side_construction_mismatch_count', 'e1_class_stream', probs, rep)


def _e1_stream_d3(probs, rep, negatives):
    # (1)
    mixed = None
    rep['order'] = []
    for mi, r in _stream_modes(3, 0, want=6):
        res = r['class_stream']()
        man = res['manifest']
        want = [(i, r['class_k'](r['class_solution'](cl))) for i, cl in enumerate(r['classes']) if r['class_commutes'](r['class_solution'](cl))]
        same = [tuple(x) for x in res['leaves']] == want and man['total'] == len(r['classes'])
        legal = r['check_e1_manifest'](man)
        rep['order'].append({'mode': mi, 'total': man['total'], 'leaves': len(want), 'same_order_numbers_k': same, 'legal': not legal})
        if not same:
            probs.append(f'd3 mode {mi}: stream leaves differ from the e1_classes order / numbers / k')
        if legal:
            probs.append(f'd3 mode {mi}: genuine manifest rejected: {legal[:2]}')
        has_p = any(iv['t'] == 'pruned' for iv in man['intervals'])
        if mixed is None and has_p and any(iv['t'] == 'leaves' for iv in man['intervals']) and len(man['domain_sizes']) >= 2:
            mixed = (mi, r, man)
    if not rep['order']:
        probs.append('no enumerable d3 mode (stream order not exercised)')
    # (3) resume inside a mode at many budgets
    if mixed is not None:
        mi, r, man = mixed
        bad, tried, overrun, leaf_resumes = [], 0, [], 0
        nb_ = len(man['domain_sizes'])
        for b in range(1, man['nodes'], max(1, man['nodes'] // 40)):
            st, n_ = None, 0
            while True:
                prev = int((st or {}).get('next', 0))
                leaf_resumes += int(bool(st and st['intervals'] and st['intervals'][-1]['t'] == 'leaves'))
                res = r['class_stream'](budget=b, resume=st)
                n_ += 1
                # code-review F41: every unit ends within b + depth nodes and makes progress, also when it resumes
                # inside a run of consecutive leaves (the last interval is extended, not added)
                if res['nodes_used'] > b + nb_ + 1 or (res['status'] == 'budget_stop' and int(res['state']['next']) <= prev):
                    overrun.append([b, n_, res['nodes_used']])
                if res['status'] == 'complete':
                    break
                st = json.loads(json.dumps(res['state']))
            tried += 1
            if res['manifest']['digest'] != man['digest'] or res['manifest']['counts'] != man['counts']:
                bad.append(b)
        rep['resume'] = {'mode': mi, 'nodes': man['nodes'], 'budgets_tried': tried, 'mismatching': bad, 'unit_overruns': overrun[:5],
                         'resumes_after_a_leaves_interval': leaf_resumes}
        if bad or not tried:
            probs.append(f'stream resume differs from the single run at budgets {bad[:5]}')
        if overrun:
            probs.append(f'stream units exceed budget + depth or make no progress: {overrun[:3]}')
        if not leaf_resumes:
            probs.append('no resume inside a run of leaves (F41 case not exercised)')
        neg = negatives(man, r['check_e1_manifest'])
        rep['negatives'] = neg
        probs += [f'negative {k} not rejected (d3 mode {mi})' for k, v in neg.items() if not v]
    else:
        probs.append('no d3 mode with both pruned intervals and leaves (resume / negatives not exercised)')


def _manifest_negatives(man, chk, recount, redigest):
    """Forged copies of a genuine E1 class manifest (plan-28 D3); value True = rejected by ``chk``."""
    import copy
    if True:
        neg = {}
        ivs = man['intervals']
        # omission offset by a duplicate of an equally long interval, counts and digest recomputed by the forger
        by_len: dict = {}
        for i, iv in enumerate(ivs):
            by_len.setdefault(iv['b'] - iv['a'], []).append(i)
        L = next((v for v in by_len.values() if len(v) >= 2), None)
        if L:
            f = copy.deepcopy(man)
            src = copy.deepcopy(f['intervals'][L[0]])
            f['intervals'][L[1]] = src
            neg['duplicate_offsets_omission'] = bool(chk(recount(f)))
        f = copy.deepcopy(man)
        f['intervals'].insert(1, copy.deepcopy(f['intervals'][0]))
        neg['resume_boundary_duplicate'] = bool(chk(recount(f)))
        f = copy.deepcopy(man)
        del f['intervals'][len(f['intervals']) // 2]
        neg['resume_boundary_skip'] = bool(chk(recount(f)))
        # a commuting class pruned: a leaf replaced by a deepest-level pruned interval with a commuting pair
        li = next(i for i, iv in enumerate(ivs) if iv['t'] == 'leaves')
        iv = ivs[li]
        sizes = man['domain_sizes']
        radix = [1] * len(sizes)
        for i in range(len(sizes) - 2, -1, -1):
            radix[i] = radix[i + 1] * sizes[i + 1]
        x = iv['a']
        digits = [(x // radix[i]) % sizes[i] for i in range(len(sizes))]
        f = copy.deepcopy(man)
        rest = [{'t': 'leaves', 'a': x + 1, 'b': iv['b'], 'k': iv['k'][1:]}] if iv['b'] > x + 1 else []
        f['intervals'][li:li + 1] = [{'t': 'pruned', 'a': x, 'b': x + 1, 'prefix': digits, 'pair': [0, len(sizes) - 1]}] + rest
        neg['commuting_prefix_pruned'] = bool(chk(recount(f))) if len(sizes) >= 2 else True
        f = copy.deepcopy(man)
        f['domain_sizes'] = [sizes[0] * 2] + list(sizes[1:])
        f['total'] = man['total'] * 2
        neg['forged_domain'] = bool(chk(redigest(f)))
        # a leaf placed inside a pruned interval
        pi = next(i for i, iv in enumerate(ivs) if iv['t'] == 'pruned')
        f = copy.deepcopy(man)
        p_ = f['intervals'][pi]
        f['intervals'].insert(pi + 1, {'t': 'leaves', 'a': p_['a'], 'b': p_['a'] + 1, 'k': [1]})
        neg['leaf_inside_pruned'] = bool(chk(recount(f)))
        f = copy.deepcopy(man)
        f['intervals'][li]['k'][0] = f['intervals'][li]['k'][0] + 1
        neg['forged_k'] = bool(chk(recount(f)))
        # a non-commuting class claimed as a leaf (a deepest-level pruned interval turned into a leaf)
        dp = next((i for i, iv in enumerate(ivs) if iv['t'] == 'pruned' and iv['b'] - iv['a'] == 1), None)
        if dp is not None:
            f = copy.deepcopy(man)
            f['intervals'][dp] = {'t': 'leaves', 'a': ivs[dp]['a'], 'b': ivs[dp]['b'], 'k': [1]}
            neg['noncommuting_leaf'] = bool(chk(recount(f)))
        f = copy.deepcopy(man)
        f['digest'] = '0' * 64
        neg['forged_digest'] = bool(chk(f))
        return neg


def _e1_stream_d5(probs, rep, negatives):
    # (2) real d5 mode with more than 4096 classes against the unpruned exhaustive oracle; the manifest negatives on it
    from cultiv._outer import _four_interface as fi
    from cultiv._construction import _surface_finish as sf
    side = fg.grafted_side(sf.actual_input_code(5, 0))
    target, found = '16e9ec3c', None
    for th, tg in sorted(fg.candidate_keys(), key=lambda k: k[1] > 0):      # the cheap pure-side patches first
        gp = fg.candidate_patch(5, 0, th, tg)
        if gp['status'] == 'constructed' and fi.ci._sha(str((gp['code'].data, gp['code'].tiles))).startswith(target):
            found = (th, tg)
            break
    rep['d5_patch'] = found
    if found is None:
        probs.append('d5 c0 patch 16e9ec3c (the E1 truncation of plan-27) not found among the candidate patches')
    else:
        gp, bn, bc, p1 = fi._side_context(5, 0, side, *found)
        modes = fi.gext_modes(5, 0, gp['code'], bn, side)
        cap = 1 << 18
        done = None
        for mi in range(1730, len(modes)):
            n, r = fi._mode_build(5, 0, side, bn, bc, p1, modes[mi])
            if r is None or r.get('class_stream') is None or r['n_classes'] <= 4096:
                continue
            if r['n_classes'] > cap:
                rep.setdefault('d5_over_cap', []).append([mi, r['n_classes']])
                if len(rep['d5_over_cap']) > 40:
                    break
                continue
            res = r['class_stream']()
            sizes = res['manifest']['domain_sizes']
            oracle = []
            for idx in range(r['n_classes']):
                cl = r['class_at'](idx)
                sol = r['class_solution'](cl)
                if r['class_commutes'](sol):
                    oracle.append((idx, r['class_k'](sol)))
            same = [tuple(x) for x in res['leaves']] == oracle
            legal = r['check_e1_manifest'](res['manifest'])
            # D4 on the real large mode: resumed inside the mode at several node budgets
            nodes, rbad = res['manifest']['nodes'], []
            for b in sorted({max(1, nodes // q) for q in (11, 5, 2)}):
                st, rr = None, None
                while True:
                    rr = r['class_stream'](budget=b, resume=st)
                    if rr['nodes_used'] > b + len(sizes) + 1:
                        rbad.append(f'unit overrun at budget {b}: {rr["nodes_used"]}')
                    if rr['status'] == 'complete':
                        break
                    st = json.loads(json.dumps(rr['state']))
                if rr['manifest']['digest'] != res['manifest']['digest']:
                    rbad.append(b)
            done = {'mode': mi, 'n_classes': r['n_classes'], 'sizes': sizes, 'leaves': len(oracle), 'pruned': res['manifest']['counts']['pruned'],
                    'same_as_oracle': same, 'legal': not legal, 'nodes': nodes, 'resume_mismatching_budgets': rbad}
            if rbad:
                probs.append(f'd5 mode {mi}: resumed stream differs at budgets {rbad}')
            if not same:
                probs.append(f'd5 mode {mi}: stream differs from the exhaustive oracle')
            if legal:
                probs.append(f'd5 mode {mi}: manifest rejected: {legal[:2]}')
            neg5 = negatives(res['manifest'], r['check_e1_manifest'])
            done['negatives'] = neg5
            probs += [f'negative {k} not rejected (d5 mode {mi})' for k, v in neg5.items() if not v]
            if len(neg5) != 9:                           # the nine kinds of ``_manifest_negatives``
                probs.append(f'only {len(neg5)} of the 9 manifest negatives constructible on d5 mode {mi}')
            break
        rep['d5_oracle'] = done
        if done is None:
            probs.append('no d5 mode with 4096 < classes <= 2^18 found from mode 1730 (oracle not exercised)')


def test_padding_candidate_status(tmp_path):
    """plan-28 F2 / F4.  (1) ``padding_status`` (pure): accepted, construction_rejected, padding_family_failure only for a
    complete legal search, padding_unresolved for a truncated search or an inexact distance, padding_unverified for the
    retry limit or a search without full coverage -- a retry-limit / illegal / unresolved member is never a family
    failure.  (2) The real padding schedule search of the d3 c0 theta_g 1 member (greedy closure failure) truncated after
    one unit and resumed from its saved manifest gives the single-run result.  (3) ``select_footprint`` on synthetic corner
    records: an unresolved earlier candidate and a later candidate passing at all four corners -> the later one is
    selected, construction_certified, minimality undetermined, no minimality / family-failure claim; with every earlier
    candidate decisively rejected -> minimality established; nothing accepted with an open candidate -> no family
    failure; every candidate decided -> family failure."""
    from cultiv._construction import _surface_finish as sf
    probs, rep = [], {}
    # (1)
    good_man = {'coverage_ok': True, 'legality_problems': []}
    real_fail = lambda man, st='finite_family_failure', mf='m.json': {'ok': False, 'search_status': st,
                                                                     'search': {'manifest': man, 'manifest_file': mf, 'manifest_verified': True}}

    def ci_sha_code(code):
        from cultiv._construction import _common_interface as ci
        return ci._sha(str((code.data, code.tiles)))
    exact = {b: {'status': 'exact', 'value': 15} for b in 'XZ'}
    cases = {
        'accepted': (([{'status': 'constructed'}], True, False), 'accepted'),
        'construction_rejected': (([{'status': 'construction_invalid', 'reason': 'x'}], False, False), 'construction_rejected'),
        'family_failure': (([{'status': 'constructed', 'realisation': real_fail(good_man)}], False, False), 'padding_family_failure'),
        'truncated_unresolved': (([{'status': 'constructed', 'realisation': real_fail({'truncated': True}, 'unresolved')}], False, False),
                                 'padding_unresolved'),
        'earlier_try_unresolved': (([{'status': 'constructed', 'realisation': real_fail({}, 'unresolved')},
                                     {'status': 'constructed', 'realisation': real_fail(good_man)}], False, False), 'padding_unresolved'),
        'retry_limit': (([{'status': 'constructed', 'realisation': real_fail(good_man)}] * 5, False, True), 'padding_unverified'),
        'no_full_coverage': (([{'status': 'constructed', 'realisation': real_fail({'coverage_ok': False, 'legality_problems': []})}], False, False),
                             'padding_unverified'),
        'illegal_manifest': (([{'status': 'constructed', 'realisation': real_fail({'coverage_ok': True, 'legality_problems': ['x']})}], False, False),
                             'padding_unverified'),
        # code-review F40: an earlier try with an illegal / incomplete / unreferenced manifest blocks a family failure
        'earlier_try_illegal': (([{'status': 'constructed', 'realisation': real_fail({'coverage_ok': True, 'legality_problems': ['x']})},
                                  {'status': 'constructed', 'realisation': real_fail(good_man)}], False, False), 'padding_unverified'),
        'earlier_try_incomplete': (([{'status': 'constructed', 'realisation': real_fail({'coverage_ok': False, 'legality_problems': []})},
                                     {'status': 'constructed', 'realisation': real_fail(good_man)}], False, False), 'padding_unverified'),
        'earlier_try_evidence_missing': (([{'status': 'constructed', 'realisation': real_fail(good_man, mf=None)},
                                           {'status': 'constructed', 'realisation': real_fail(good_man)}], False, False), 'padding_unverified'),
        'last_try_evidence_missing': (([{'status': 'constructed', 'realisation': real_fail(good_man, mf=None)}], False, False), 'padding_unverified'),
        'every_try_decided': (([{'status': 'constructed', 'realisation': real_fail(good_man)},
                                {'status': 'constructed', 'realisation': real_fail(good_man)}], False, False), 'padding_family_failure'),
        'inexact_distance': (([{'status': 'constructed', 'realisation': {'ok': True}, 'static': {'X': {'status': 'upper_bound_only'}, 'Z': exact['Z']}}],
                              False, False), 'padding_unresolved'),
    }
    got = {k: fg.padding_status(*args)[0] for k, (args, _) in cases.items()}
    rep['padding_status'] = got
    probs += [f'padding_status {k}: {got[k]} (want {want})' for k, (_, want) in cases.items() if got[k] != want]
    # (2)
    s_act = sf.actual_input_code(3, 0)
    base = fg.g_pad(s_act, {s: 0 for s in fg.SIDES})
    gp = fg.pad_grafted(3, 0, base, 1)
    if gp['status'] != 'constructed':
        probs.append(f'd3 c0 theta_g 1 member not constructed: {gp.get("reason")}')
    else:
        single = fg.realise(3, 0, gp, budget=10 ** 6)
        part = fg.realise(3, 0, gp, budget=5, checkpoint_dir=tmp_path, max_units=1)
        resumed = fg.realise(3, 0, gp, budget=5, checkpoint_dir=tmp_path)
        key = lambda r: (r.get('ok'), r.get('search_status'), (r.get('search') or {}).get('digest'), (r.get('search') or {}).get('assignment'))
        rep['realise'] = {'greedy_failed': single.get('path') == 'search', 'single': key(single), 'part_status': part.get('search_status'),
                          'resumed': key(resumed), 'units_resumed': (resumed.get('search') or {}).get('units'),
                          'checkpoint_files': len(list(tmp_path.glob('realise-*.json')))}
        if single.get('path') != 'search':
            rep['note'] = 'greedy passes on this member (unit resume exercised only if the search runs)'
        elif part.get('search_status') != 'unresolved' or not rep['realise']['checkpoint_files']:
            probs.append('the one-unit padding search was not truncated / not saved (resume not exercised)')
        elif key(resumed) != key(single):
            probs.append('the resumed padding search differs from the single run')
    # (2b) plan-28 F40: the kept manifest of a real searched member re-verified (``verify_padding_manifest``); deleted,
    # altered, replaced by another candidate's manifest, illegal, or mismatching the summary -> not verified, so never a
    # padding family failure; the same name with other bytes is refused at storage
    import shutil
    found = None
    for c_ in range(4):
        base_c = fg.g_pad(sf.actual_input_code(3, c_), {s: 0 for s in fg.SIDES})
        for order in fg.GRAFT_ORDERS:
            g_ = fg.pad_grafted(3, c_, base_c, 1, order=order)
            if g_['status'] == 'constructed' and not fg.realisation(3, c_, g_)['ok']:
                found = (c_, g_)
                break
        if found:
            break
    if found is None:
        probs.append('no d3 grafted member with a schedule search (manifest verification not exercised)')
    else:
        c_, g_ = found
        d0 = tmp_path / 'm0'
        rz_ = fg.realise(3, c_, g_, checkpoint_dir=d0)
        sm = rz_.get('search') or {}
        genuine = fg.verify_padding_manifest(3, c_, g_, sm, d0)
        mpath = d0 / 'manifests' / sm.get('manifest_file', 'none')

        def variant(tag, edit_file=None, summary=None, remove=False):
            dd = tmp_path / f'm_{tag}'
            shutil.copytree(d0, dd)
            p_ = dd / 'manifests' / mpath.name
            if remove:
                p_.unlink()
            elif edit_file is not None:
                obj = json.loads(p_.read_text())
                edit_file(obj)
                p_.write_text(json.dumps(obj, sort_keys=True) + '\n')
            return fg.verify_padding_manifest(3, c_, g_, summary or sm, dd)
        other = fg.candidate_patch(3, c_, 1, 0)['code']
        f40 = {'genuine_verified': not genuine,
               'deleted': bool(variant('del', remove=True)),
               'altered': bool(variant('alt', edit_file=lambda o: o['manifest'].update(leaf_assignments=o['manifest']['leaf_assignments'][:-1] or [[99]]))),
               'other_candidate': bool(variant('oth', edit_file=lambda o: o['key'].update(code=ci_sha_code(other)))),
               'illegal': bool(variant('ill', edit_file=lambda o: o['manifest'].update(
                   pruned=(o['manifest']['pruned'] or [{'rule': 'K1', 'prefix': [0]}])[:-1] + [{'rule': 'K9', 'prefix': [0]}]))),
               'summary_mismatch': bool(variant('sum', summary=dict(sm, manifest=dict(sm.get('manifest') or {},
                                                                                      pruned_weight=((sm.get('manifest') or {}).get('pruned_weight') or 0) + 1))))}
        try:
            key_ = json.loads(mpath.read_text())['key']
            man_ = json.loads(mpath.read_text())['manifest']
            fg.store_padding_manifest(d0, key_, dict(man_, leaves=(man_.get('leaves') or 0) + 1))
            f40['collision_refused'] = False
        except RuntimeError:
            f40['collision_refused'] = True
        # a try counts as decided only when its manifest is verified
        tr = lambda ok: [{'status': 'constructed', 'realisation': {'ok': False, 'search_status': 'finite_family_failure',
                                                                   'search': {'manifest': good_man, 'manifest_file': 'm.json', 'manifest_verified': ok}}}]
        f40['verified_try_decided'] = fg.padding_status(tr(True), False, False)[0] == 'padding_family_failure'
        f40['unverified_try_not_decided'] = fg.padding_status(tr(False), False, False)[0] == 'padding_unverified'
        rep['f40_manifest'] = dict(f40, member=f'd3 c{c_}', search_status=rz_.get('search_status'), genuine_problems=genuine[:3])
        probs += [f'F40 manifest check {k} fails' for k, v in f40.items() if not v]
    # (3)
    fp_ = {'along_graft': 30, 'across_graft': 31, 'n_data': 900, 'n_support': 1700, 'support_rect': [0, 1, 0, 1], 'grafted_side': 'N'}
    acc_row = {'status': 'constructed', 'problems': [], 'k': 1, 'footprint_problems': [], 'footprint': fp_,
               'realisation': {'2': {'ok': True}, '15': {'ok': True}}, 'identity': {'2': {'identity': True}, '15': {'identity': True}},
               'static': exact, 'c_pre': {str(r): {'all_pass': True, 'window_start': fg.WINDOW_START} for r in fg.R_PAD}}
    unres_row = {'status': 'grafted_padding_unresolved'}
    rej_row = {'status': 'construction_invalid'}
    keys = ['0/0', '1/0']
    corners_open = {str(c): {'0/0': unres_row, '1/0': acc_row} for c in range(4)}
    s1 = fg.select_footprint(corners_open, keys=keys)
    corners_rej = {str(c): {'0/0': rej_row, '1/0': acc_row} for c in range(4)}
    s2 = fg.select_footprint(corners_rej, keys=keys)
    corners_none = {str(c): {'0/0': unres_row, '1/0': rej_row} for c in range(4)}
    s3 = fg.select_footprint(corners_none, keys=keys)
    corners_dec = {str(c): {'0/0': rej_row, '1/0': rej_row} for c in range(4)}
    s4 = fg.select_footprint(corners_dec, keys=keys)
    rep['select_footprint'] = {'open_earlier': {k: s1[k] for k in ('construction_certified', 'minimality', 'family_failure')} | {'selected': s1['selection']['selected']},
                               'earlier_rejected': s2['minimality'], 'none_open': s3['family_failure'], 'none_decided': s4['family_failure']}
    checks = {
        'later_selected': s1['selection']['selected'] == '1/0',
        'construction_certified_kept': s1['construction_certified'] is True,
        'minimality_undetermined': s1['minimality']['status'] == 'undetermined' and not s1['minimality']['claim_allowed'],
        'no_family_failure_claim_when_selected': not s1['family_failure']['claimed'],
        'minimality_established_when_earlier_rejected': s2['minimality']['status'] == 'established' and s2['construction_certified'],
        'open_candidate_blocks_family_failure': not s3['family_failure']['claimed'] and s3['family_failure']['status'] == 'unresolved',
        'decided_family_failure': s4['family_failure']['claimed'] and s4['family_failure']['status'] == 'family_failure',
        'retry_limit_not_decisive': fg.candidate_state({'status': 'grafted_padding_unverified'}) == 'padding_unverified',
        'unresolved_not_decisive': fg.candidate_state(unres_row) not in fg.DECISIVE_REJECTIONS,
    }
    rep['checks'] = checks
    probs += [f'select_footprint / candidate_state: {k} fails' for k, v in checks.items() if not v]
    _metrics.record('four_patch_code_mismatch_count', 'padding_candidate_status', probs, rep)


def test_gext_review_pack():
    """plan-27 S4d, changed by plan-33 §E item 2 (user-approved: G_ext is a historical diagnostic): the G_ext review
    outputs (``gext_review_d3.json``, ``gext_review_d5.json``, ``gext_review_pack.md``) are kept byte for byte -- their
    current sha256 is in the append-only archive index and every archived copy verifies; the historical note
    ``code/docs/outer/gext_historical.md`` states that they are never used for any verdict; no verdict path refers to
    them (a G_ext row is rejected by the judge).  The pack keeps its sections (a)-(h) and the (h) statement; every
    reference still names an existing function (the line numbers belong to the archived source); the numbers block
    equals the extraction from the stored records apart from the currency fields, and the extraction states the records
    are NOT current (historical); per side the mode reasons add up to the mode count."""
    import hashlib
    import importlib
    import re
    from cultiv._outer import REPO_ROOT
    from cultiv._outer import _four_interface as fi
    probs, rep = [], {}
    docs = REPO_ROOT / 'code' / 'docs' / 'outer'
    idx_path = fi.review_archive_dir() / 'index.json'
    index = json.loads(idx_path.read_text()) if idx_path.exists() else {'entries': []}
    archived = {(e['name'], e['sha256']) for e in index.get('entries') or []}
    probs += fi.archive_problems()
    for name in fi.ARCHIVE_NAMES:
        p = docs / name
        if not p.exists():
            probs.append(f'{name} missing')
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        rep[name] = h
        if (name, h) not in archived:
            probs.append(f'{name}: current bytes not in the archive index (run test_gext_review_archive first)')
    note = docs / 'gext_historical.md'
    nt = note.read_text() if note.exists() else ''
    if 'historical' not in nt or 'never used for any verdict' not in nt:
        probs.append('historical note missing or without the never-used statement')
    if not any('historical' in x for x in fi.interface_problems({'d': 3, 'c': 0, 'side': 'W', 'grafted': True, 'family': 'G_ext',
                                                                  'status': 'evaluated', 'theta': {s: 0 for s in fi.SIDES}})):
        probs.append('a G_ext row is not rejected as historical by the judge')
    path = docs / 'gext_review_pack.md'
    if not path.exists():
        probs.append('review pack missing')
    else:
        text = path.read_text()
        for k in 'abcdefgh':
            if f'## ({k})' not in text:
                probs.append(f'section ({k}) missing')
        if 'internal review' not in text or 'not an independent approval' not in text:
            probs.append('(h) does not state that V1-V8 are an internal review')
        refs = re.findall(r'`(code/src/cultiv/_outer/([\w]+)\.py):(\d+)` \((\w+)\)', text)
        rep['n_refs'] = len(refs)
        for rel, mod, line, name in refs:
            if not hasattr(importlib.import_module(f'cultiv._outer.{mod}'), name):
                probs.append(f'reference {rel} ({name}) names no existing function')
        m = re.search(r'```json pack-numbers\n(.*?)\n```', text, re.S)
        stored = json.loads(m.group(1)) if m else None
        now = json.loads(json.dumps(fi.review_pack_numbers(), sort_keys=True, default=str))
        strip_cur = lambda x: None if x is None else {'records': {d_: {k: v for k, v in r_.items() if k != 'current'} for d_, r_ in x['records'].items()}}
        if strip_cur(stored) != strip_cur(now):
            probs.append('numbers block differs from the extraction from the stored review records')
        for d_, r_ in now['records'].items():
            rep[d_] = {'present': r_.get('present'), 'current': r_.get('current'),
                       'verdicts': {k: v['verdict'] for k, v in (r_.get('sides') or {}).items()}}
            if not r_.get('present'):
                probs.append(f'{d_}: review record missing')
                continue
            if r_.get('current'):
                probs.append(f'{d_}: a G_ext review record is reported current (must be historical)')
            for k, v in r_['sides'].items():
                if sum((v['mode_reason_counts'] or {}).values()) != v['modes']:
                    probs.append(f'{d_} {k}: mode reasons do not add up to the mode count')
    _metrics.record('four_grafted_side_construction_mismatch_count', 'gext_review_pack', probs, rep)


def test_gext_resume_midway(tmp_path):
    """Review F36 / plan-26 S3b: a search interrupted in the middle and resumed gives the single-run result.
    (1) Schedule level: the toy schedule space is truncated at EVERY node budget and resumed from its resume prefix;
    the evidence (prunes, leaves), the coverage digest and the accepted set equal the single run.  (2) G_ext level, on a
    regular d3 side whose first modes have k = 1 classes: a class-budget stop (mode level) and a member-budget stop
    (variant level) are resumed from the checkpoint with larger budgets; status, adopted tuple, tallies and the mode
    reason table equal the single run."""
    import stim
    from cultiv._outer import _four_interface as fi
    probs, rep = [], {}
    units = [(0, 'R', (2,), None), (1, 'Z', (5,), None), (2, 'Z', (5,), None), (3, 'M', (2,), 0), (4, 'MPP', ((0, 'X'), (1, 'X')), 1)]
    cx = lambda x, y, slot: ((('CX', (x, y)),), slot)
    variables = [{'name': 'sigma_a', 'domain': [cx(0, 2, 0), cx(0, 2, 1), cx(0, 2, 3)]},
                 {'name': 'sigma_b', 'domain': [cx(1, 2, 0), cx(1, 2, 1), cx(1, 2, 3)]},
                 {'name': 'sigma_c', 'domain': [cx(3, 4, 0), cx(4, 3, 0)]}]
    P = lambda s: stim.PauliString(s)
    flows = [{'name': 'zz_measure', 'start': P('ZZ____'), 'end': P('______'), 'records': [0]},
             {'name': 'z_c_spectator', 'start': P('___Z__'), 'end': P('___Z__'), 'records': []}]
    accept = lambda circ, *_: fg.layer_conflicts(circ) == 0 and all(fg._flow_holds(circ, f, 6) for f in flows)
    one = fg.schedule_search(units, variables, flows, accept, nq=6, diagnostics=False)['manifest']
    key = lambda m: (m['coverage_digest'], m['accepted_digests'], m['pruned'], m['leaf_assignments'], m['prunes'], m['pruned_weight'])
    bad = []
    for b in range(1, one['nodes']):
        part = fg.schedule_search(units, variables, flows, accept, nq=6, diagnostics=False, budget=b)['manifest']
        if not part['truncated']:
            continue
        res = fg.schedule_search(units, variables, flows, accept, nq=6, diagnostics=False, resume=json.loads(json.dumps(part)))['manifest']
        if key(res) != key(one) or res['truncated']:
            bad.append(b)
    rep['schedule_level'] = {'nodes': one['nodes'], 'budgets_tried': one['nodes'] - 1, 'mismatching_budgets': bad}
    if bad:
        probs.append(f'schedule resume differs from the single run at budgets {bad[:5]}')
    # (2) G_ext
    side, d, c = 'N', 3, 0
    gp = fg.candidate_patch(d, c, 0, 0)
    bn = fi.neighbour_bases(d)['beta_N'][side]
    modes = []
    for mode in fi.gext_modes(d, c, gp['code'], bn, side):
        if len(modes) == 3:
            break
        if _mode_has_k1(d, c, gp['code'], bn, side, mode):
            modes.append(mode)
    rep['gext_modes'] = len(modes)
    if not modes:
        probs.append('no regular-side mode with a k = 1 class (G_ext resume not exercised)')
    else:
        kw = dict(prior=gp['extension'], instrument=False, window=False, modes=modes)
        single = fi.gext_case(d, c, gp['code'], bn, side, **kw)
        pick = lambda r: (r['status'], r.get('member_tuple'), r['construction'], r.get('mode_reason'), r.get('commuting_class_k'))
        out = {}
        for tag, stop_kw in (('class_budget', {'class_budget': 0}), ('member_budget', {'member_budget': 0})):
            dd = tmp_path / tag
            first = fi.gext_case(d, c, gp['code'], bn, side, checkpoint_dir=dd, **kw, **stop_kw)
            again = fi.gext_case(d, c, gp['code'], bn, side, checkpoint_dir=dd, **kw)
            out[tag] = {'first_status': first['status'], 'budget_stop': first.get('budget_stop'), 'resumed_from': again.get('resumed_from'),
                        'equal_to_single': pick(again) == pick(single)}
            if not first.get('budget_stop'):
                probs.append(f'{tag}: the first call did not stop at its budget (midway resume not exercised)')
            elif not out[tag]['equal_to_single']:
                probs.append(f'{tag}: the resumed search differs from the single run')
        # plan-28 D4: stops INSIDE a mode's class stream (small node budgets), resumed call after call from the checkpoint,
        # on grafted d3 c0 modes whose class domain has more than one class (no adoption: every mode is fully searched)
        from cultiv._construction import _surface_finish as sf
        gside = fg.grafted_side(sf.actual_input_code(3, 0))
        gp2, bn2, bc2, p12 = fi._side_context(3, 0, gside)
        allm = fi.gext_modes(3, 0, gp2['code'], bn2, gside)
        gmodes = [allm[mi] for mi, _ in _stream_modes(3, 0, want=3, skip=455)]
        kw_g = dict(prior=gp2['extension'], instrument=False, window=False, modes=gmodes)
        single_g = fi.gext_case(3, 0, gp2['code'], bn2, gside, **kw_g)
        pick_g = lambda r: (r['status'], r['construction'], r.get('mode_reason'), r.get('commuting_class_k'),
                            [m['digest'] for m in r.get('e1_manifests') or []])
        inner = {'modes': len(gmodes)}
        for b in (1, 3, 7, 20):
            dd = tmp_path / f'nodes{b}'
            calls, stops_inside, last = 0, 0, None
            while calls < 10000:
                last = fi.gext_case(3, 0, gp2['code'], bn2, gside, checkpoint_dir=dd, class_budget=b, **kw_g)
                calls += 1
                st_ = fi.ckpt_load(dd, fi._ckpt_key(3, 0, gp2['code'], bn2, gside, gp2['extension'], gmodes)) or {}
                stops_inside += int(((st_.get('pos') or {}).get('stage')) == 'classes')
                if not last.get('budget_stop'):
                    break
            inner[b] = {'calls': calls, 'stops_inside_a_mode': stops_inside, 'equal_to_single': pick_g(last) == pick_g(single_g)}
            if not inner[b]['equal_to_single']:
                probs.append(f'node budget {b}: the search resumed inside modes differs from the single run')
        inner = {k: v for k, v in inner.items()}
        stops = [v['stops_inside_a_mode'] for k, v in inner.items() if k != 'modes']
        inner['single_status'] = single_g['status']
        if not any(stops):
            probs.append('no stop inside a mode occurred (in-mode resume not exercised)')
        rep['gext_level'] = dict(out, single_status=single['status'], inside_mode=inner)
    _metrics.record('four_grafted_side_construction_mismatch_count', 'gext_resume_midway', probs, rep)


def _mode_has_k1(d, c, p0, bn, side, mode) -> bool:
    from cultiv._outer import _four_interface as fi
    bc = fg.boundary_classification(p0)[side]
    p1 = fi.hadamard(p0, 'P^H') if bc['beta'] != bn else p0
    delta, lateral, e3, gap, off, ncol, band = mode
    sg = {'N': 1, 'S': -1, 'E': 1, 'W': -1}[side]
    n_edge = int(bc['edge'] + sg * (int(bc['max_protrusion']) + 1)) + sg * gap
    n = fi.neighbour_at(side, bn, n_edge, (0 + off, 14 + off), ncol)
    if n is None:
        return False
    r = fg.gext_construct(d, c, p1, n, side, gap, dict(band), delta=delta, lateral=lateral, e3=e3, lazy=True)
    if r['status'] != 'enumerated' or r['fixed_noncommuting']['count'] or r['e1'].get('truncated'):
        return False
    return any(r['class_commutes'](r['class_solution'](cl)) and r['class_k'](r['class_solution'](cl)) == 1 for cl in r['classes'])


def test_realisation_search_rho_real():
    """Review F35 / plan-26 S3a: rho cells with the ancilla choice and the sigma centre-primitive record.  The actual
    d3 c0 theta-0 round has no rho cell (recorded), so the check uses the minimal production-chunk configuration: two
    tiles of the patch whose centre is a kept production ancilla with unit-diagonal edges to every qubit are
    re-measured as rho cells after the round.  The pruned search accepts exactly the digests of the unpruned
    exhaustive search, the greedy-position leaf is accepted, the manifest is legal.  Negatives: a rho value on a
    production ancilla without unit edges, and a centre primitive with an artificial edge, are rejected."""
    from cultiv._construction import _common_interface as ci
    from cultiv._construction import _packed_realisation as pr
    probs, rep = [], {}
    gp = fg.candidate_patch(3, 0, 0, 0)
    base = fg.round_circuit(3, 0, gp, search_base=True)
    sp0 = fg.search_space(3, 0, gp, base=base)
    rep['actual'] = {'rho_cells': len(base['rho_cells']), 'centre_primitive': sp0['centre_primitive']}
    prod = base['production_ancillas']
    cells = []
    for t in gp['code'].tiles:
        if t.measure is not None and t.measure in prod and all(pr.is_unit_edge(t.measure, q) for q, _ in t.pauli):
            cells.append({'tile': t.pauli, 'ancilla': t.measure, 'basis': t.basis, 'anchor_m': base['circuit'].num_measurements})
        if len(cells) == 2:
            break
    if len(cells) < 2:
        probs.append('minimal configuration: fewer than two production-ancilla cells')
        _metrics.record('four_hardware_realisation_mismatch_count', 'realisation_search_rho_real', probs, rep)
        return
    sp = fg.search_space(3, 0, gp, base=dict(base, rho_cells=list(base['rho_cells']) + cells))
    rho_vars = [v for v in sp['variables'] if v['kind'] == 'rho']
    rep['minimal'] = {'n_rho': len(rho_vars), 'k_max': sp['k_max'], 'domain_sizes': [len(v['domain']) for v in rho_vars],
                      'ancilla_choices': [v['ancilla_choices'] for v in rho_vars], 'rho_excluded_ancillas': sp['rho_excluded_ancillas']}

    def accept(circ, assign):
        return fg.realisation(3, 0, gp, rc=fg.scheduled_rc(sp, assign))['ok']
    args = (sp['units'], sp['variables'], sp['flows'], accept)
    pruned = fg.schedule_search(*args, nq=sp['n'], budget=10 ** 5, diagnostics=False)
    full = fg.schedule_search(*args, nq=sp['n'], budget=10 ** 6, diagnostics=False, prune=False)
    got, want = {a['digest'] for a in pruned['accepted']}, {a['digest'] for a in full['accepted']}
    greedy_leaf = {i: 0 for i in range(len(sp['variables']))}
    g_ok = accept(fg._sched_build(sp['units'], sp['variables'], greedy_leaf), greedy_leaf)
    legal = fg.check_manifest(sp['units'], sp['variables'], sp['flows'], pruned['manifest'], nq=sp['n'], claimed_status='accepted')
    rep['minimal'].update(n_accepted=len(got), n_oracle=len(want), prunes=pruned['manifest']['prunes'], leaves=pruned['manifest']['leaves'],
                          oracle_leaves=full['manifest']['leaves'], greedy_leaf_accepted=g_ok, manifest_problems=legal)
    if got != want or not got:
        probs.append(f'rho search: accepted {len(got)} vs exhaustive {len(want)} (must be equal and non-empty)')
    if not g_ok:
        probs.append('rho search: the greedy-position leaf is not accepted')
    if pruned['manifest']['prunes']['K2'] == 0:
        probs.append('rho search: K2 (reuse without reset) not exercised on a real round')
    probs += [f'rho manifest: {x}' for x in legal]
    # negatives
    neg = {}
    v0 = rho_vars[0]
    far = next((a for a in sorted(prod, key=str) if not all(pr.is_unit_edge(a, q) for q, _ in cells[0]['tile'])), None)
    k2i = base['k2i']
    if far is not None:
        ai = k2i[far]
        b = cells[0]['basis']
        bad = ((({'X': 'RX', 'Z': 'R'}[b], (ai,)),) + tuple(('CX', (ai, k2i[q]) if b == 'X' else (k2i[q], ai)) for q, _ in cells[0]['tile'])
               + (({'X': 'MX', 'Z': 'M'}[b], (ai,)),), v0['domain'][0][1])
        vars_bad = [dict(v, domain=[bad]) if v is v0 else v for v in sp['variables']]
        sp_bad = dict(sp, variables=vars_bad)
        neg['rho_non_unit_ancilla'] = not fg.realisation(3, 0, gp, rc=fg.scheduled_rc(sp_bad, greedy_leaf))['ok']
    far_q = max(gp['code'].data, key=lambda q: abs(q[0] - cells[0]['ancilla'][0]) + abs(q[1] - cells[0]['ancilla'][1]))
    ai, b = k2i[cells[0]['ancilla']], cells[0]['basis']
    tile_bad = list(cells[0]['tile']) + [(far_q, b)]
    prim_bad = ((({'X': 'RX', 'Z': 'R'}[b], (ai,)),) + tuple(('CX', (ai, k2i[q]) if b == 'X' else (k2i[q], ai)) for q, _ in tile_bad)
                + (({'X': 'MX', 'Z': 'M'}[b], (ai,)),), v0['domain'][0][1])
    base_bad = dict(base, rho_cells=list(base['rho_cells']) + [dict(cells[0], tile=ci.pauli(tile_bad))] + cells[1:])
    sp_cp = fg.search_space(3, 0, gp, base=base_bad)
    vars_cp = [dict(v, domain=[prim_bad]) if v['kind'] == 'rho' and v['cell'] == len(base['rho_cells']) else v for v in sp_cp['variables']]
    neg['centre_primitive_artificial_edge'] = not fg.realisation(3, 0, gp, rc=fg.scheduled_rc(dict(sp_cp, variables=vars_cp), greedy_leaf))['ok']
    rep['negatives'] = neg
    if len(neg) < 2:
        probs.append('a negative control could not be built')
    probs += [f'negative {k} not rejected' for k, v in neg.items() if not v]
    _metrics.record('four_hardware_realisation_mismatch_count', 'realisation_search_rho_real', probs, rep)


def ci_sha(circ) -> str:
    from cultiv._construction import _common_interface as ci
    return ci._sha(str(circ))


def test_footprint_support():
    """Review F31: the footprint is the actual realised support (graft protrusion, production / extension / primitive
    ancillas included); a footprint computed from the data rect only, or one dropping the protrusion, is rejected."""
    from cultiv._construction import _surface_finish as sf
    probs, rep = [], {}
    for d, c, tg in ((3, 0, 0), (3, 0, 1), (5, 0, 1)):
        s_act = sf.actual_input_code(d, c)
        gp = fg.candidate_patch(d, c, 0, tg)
        rz = fg.realisation(d, c, gp)
        fp = fg.footprint(gp, rz, fg.grafted_side(s_act))
        rep[f'd{d}c{c}/0/{tg}'] = fp
        probs += [f'd{d} c{c} tg{tg}: {x}' for x in fg.footprint_problems(fp, gp, rz)]
        data_only = dict(fp, support_rect=[0, 14, 0, 14])               # the W_c rect: protrusion / ancillas dropped
        if not fg.footprint_problems(data_only, gp, rz):
            probs.append(f'd{d} c{c} tg{tg}: a data-rect footprint was not rejected')
        u0, u1, v0, v1 = fp['support_rect']
        shrunk = dict(fp, support_rect=[u0 + 1, u1, v0, v1] if fp['grafted_side'] == 'W' else [u0, u1 - 1, v0, v1])
        if not fg.footprint_problems(shrunk, gp, rz):
            probs.append(f'd{d} c{c} tg{tg}: a footprint dropping the grafted side was not rejected')
    _metrics.record('four_patch_code_mismatch_count', 'footprint_support', probs, rep)


def test_common_footprint():
    """Checks 0-5 with the C_pre window (check 4, start B_prep, r in R_PAD) at all four corners: the smallest uniform
    theta with one common footprint per dcolor.  No accepted theta is a distance shortfall of this finite family
    (never an impossibility); a tool exception is a code mismatch."""
    probs, short, rep = [], [], {}
    for d in (3, 5):
        try:
            r = fg.common_footprint(d)
        except Exception as ex:                          # a tool failure is counted, never hidden
            probs.append(f'd{d}: {type(ex).__name__}: {str(ex)[:200]}')
            continue
        rep[f'd{d}'] = r
        if r['selected_theta'] is None:
            short.append(f'd{d}: no (theta, theta_g) passes checks 0-5 at all four corners with a common footprint')
            continue
        if not r['footprint']:
            probs.append(f'd{d}: selected candidate without a footprint')
        sel = next(t for t in r['tried'] if (t['theta'], t['theta_g']) == (r['selected_theta'], r['selected_theta_g']))
        for c, row in sel['corners'].items():
            if any(w['window_start'] != fg.WINDOW_START for w in row['c_pre'].values()):
                probs.append(f'd{d} c{c}: distance window does not start at B_prep')
            probs += [f'd{d} c{c}: {x}' for x in row.get('footprint_problems') or []]
        # every grafted candidate was evaluated (never excluded before enumeration)
        if not any(t['theta_g'] for t in r['tried']):
            probs.append(f'd{d}: no grafted-side candidate evaluated')
    _metrics.record('four_patch_code_mismatch_count', 'common_footprint', probs, rep, assert_zero=False)
    _metrics.record('four_patch_distance_shortfall_count', 'c_pre_common_footprint', short, {}, assert_zero=False)
    assert not probs and not short, (probs[:3], short[:3])


def test_boundary_classification():
    """plan-21 D1: every side of every S_act classified by its integer edge slots, the graft beyond it, the logical
    running along its outer layer (GF(2)) and K; a conflict between (a) and (c) is counted.  Every corner has
    exactly one grafted side, and it gets a single beta (never relabelled: beta comes from (a) and must agree with
    (c))."""
    from cultiv import _packed_contract as pc
    from cultiv._construction import _surface_finish as sf
    probs, rep = [], {}
    for d, c in CELLS:
        s_act = sf.actual_input_code(d, c)
        bc = fg.boundary_classification(s_act, production_ancillas=pc.winner_ancillas(d, c))
        rep[f'd{d}c{c}'] = bc
        g = [s for s in fg.SIDES if bc[s]['grafted']]
        if len(g) != 1:
            probs.append(f'd{d} c{c}: {len(g)} grafted sides')
        probs += [f'd{d} c{c} {s}: beta {bc[s]["beta"]} (slots {bc[s]["slot_bases"]}, along {bc[s]["logical_along"]})'
                  for s in fg.SIDES if bc[s]['beta'] not in ('X', 'Z')]
    _metrics.record('four_patch_code_mismatch_count', 'boundary_classification', probs, rep)


def grafted_candidates(d: int, c: int) -> dict:
    """Every theta_g of the grafted side on the theta-0 G_pad: construction, signed validation, hardware realisation
    (production closure / primitive / closure extension) and the exact static distances -- each candidate either
    accepted or recorded as a finite-family failure with its reason."""
    from cultiv._construction import _surface_finish as sf
    s_act = sf.actual_input_code(d, c)
    base = fg.g_pad(s_act, {s: 0 for s in fg.SIDES})
    rows = {f'{tg}/{order}': fg.grafted_candidate(d, c, base, tg, order) for tg in fg.THETA_G for order in fg.GRAFT_ORDERS}
    return {'n_candidates': len(rows), 'accepted': [k for k, r in rows.items() if r['accepted']], 'candidates': rows}


def test_grafted_side_padding():
    """plan-21 D4 (``four_grafted_side_construction_mismatch_count``): the grafted side of every corner padded by the
    native finite family (theta_g in 1..3); per side the candidate count and the accepted candidates or the
    finite-family failure reasons are recorded; a tool exception is a mismatch; a failure is never an impossibility."""
    probs, rep = [], {}
    for d, c in CELLS:
        try:
            rep[f'd{d}c{c}'] = grafted_candidates(d, c)
        except Exception as ex:                          # a tool failure is counted, never hidden
            import traceback
            where = traceback.extract_tb(ex.__traceback__)[-3:]
            probs.append(f'd{d} c{c}: {type(ex).__name__}: {str(ex)[:160]} at {[(f.name, f.lineno) for f in where]}')
    _metrics.record('four_grafted_side_construction_mismatch_count', 'grafted_side_padding', probs, rep)


def test_grafted_side_negatives():
    """plan-21 R2 negatives for the grafted side (d3 c0, theta_g 1): beta relabelled, the guard removed without the
    completion step, a graft data qubit used as a tile centre, and a D1 classification conflict -- each rejected."""
    from cultiv._construction import _common_interface as ci
    from cultiv._construction import _surface_finish as sf
    d, c = 3, 0
    s_act = sf.actual_input_code(d, c)
    base = fg.g_pad(s_act, {s: 0 for s in fg.SIDES})
    cand = fg.grafted_candidate(d, c, base, 1)
    gp = fg._pad_grafted_excl(d, c, base, 1, 'asc', [tuple(q) for q in cand['excluded']])
    neg, probs = {}, []
    neg['positive_accepted'] = gp['status'] == 'constructed' and not fg.validate(d, c, s_act, gp)['problems'] and fg.realisation(d, c, gp)['ok']
    if not neg['positive_accepted']:
        probs.append('positive (accepted grafted member) not reproduced')
    relab = dict(gp, beta_grafted='X' if gp['beta_grafted'] == 'Z' else 'Z')
    neg['beta_relabel'] = bool(fg.validate(d, c, s_act, relab)['problems'])
    neg['guard_removed_only'] = fg.pad_grafted_once(d, c, base, 1, skip_completion=True)['status'] != 'constructed'
    graft = [q for q in gp['code'].data if not (float(q[0]).is_integer() and float(q[1]).is_integer())]
    tiles = list(gp['code'].tiles)
    j = next(i for i, t in enumerate(tiles) if t.measure is not None and t.pauli not in s_act.tile_paulis)     # a new strip tile
    tiles[j] = ci.Tile(tiles[j].pauli, graft[0])
    bad = dict(gp, code=ci.Code(gp['code'].name, gp['code'].data, tuple(tiles), gp['code'].logical_x, gp['code'].logical_z, gp['code'].rect))
    neg['graft_qubit_as_centre'] = not fg.realisation(d, c, bad)['ok']
    side = gp['grafted_side']
    flip = {'X': 'Z', 'Z': 'X'}
    ie = fg.integer_edges(s_act)[side]
    swapped = tuple(ci.Tile(ci.pauli((q, flip[b]) for q, b in t.pauli), t.measure)
                    if t.measure is not None and len(t.pauli) == 2 and ie['n_slots'] and t.basis == ie['slot_bases'][0]
                    and all(q[fg._OUT[side][0]] == ie['edge'] for q, _ in t.pauli) and (t.measure[fg._OUT[side][0]] - ie['edge']) * fg._OUT[side][1] > 0
                    else t for t in s_act.tiles)
    conflict = ci.Code('conflict', s_act.data, swapped, s_act.logical_x, s_act.logical_z, s_act.rect)
    cbase = dict(base, code=conflict)
    neg['classification_conflict'] = fg.pad_grafted_once(d, c, cbase, 1)['status'] != 'constructed'
    probs += [f'negative {k} not rejected' for k, v in neg.items() if k != 'positive_accepted' and not v]
    _metrics.record('four_patch_code_mismatch_count', 'grafted_side_negatives', probs, neg)


def test_realisation_model():
    """plan-21 D2 (``four_hardware_realisation_mismatch_count``): the round circuit of theta 0 (S_act itself, the
    actual production round) passes the realisation check at all 8 corners (positive control: a failure is an
    adapter defect, never a science result); the theta 1 rounds are recorded; the six negatives (artificial edge,
    missing closure gate, ancilla on data, layer conflict, CX direction, sign error) are rejected on d3 c0 theta 1."""
    from cultiv._construction import _surface_finish as sf
    probs, rep = [], {}
    for d, c in CELLS:
        s_act = sf.actual_input_code(d, c)
        pure = [s for s in fg.SIDES if fg.side_table(s_act)[s]['beta'] in ('X', 'Z')]
        for th in (0, 1):
            key = f'd{d}c{c}/theta{th}'
            try:
                gp = fg.g_pad(s_act, {s: (th if s in pure else 0) for s in fg.SIDES})
                r = fg.realisation(d, c, gp)
            except Exception as ex:                      # a tool failure is counted, never hidden
                import traceback
                where = traceback.extract_tb(ex.__traceback__)[-2:]
                probs.append(f'{key}: {type(ex).__name__}: {str(ex)[:160]} at {[(f.name, f.lineno) for f in where]}')
                continue
            rep[key] = r
            if th == 0 and not r['ok']:
                probs.append(f'{key}: theta 0 production round fails the realisation model: {r["problems"]}')
    s_act = sf.actual_input_code(3, 0)
    gp = fg.g_pad(s_act, {'N': 1, 'S': 1, 'E': 1, 'W': 0})
    neg = {}
    for v in fg.REALISATION_VARIANTS:
        try:
            r = fg.realisation(3, 0, gp, variant=v)
            neg[v] = {'rejected': not r['ok'], 'problems': r['problems'][:2]}
        except Exception as ex:
            neg[v] = {'rejected': False, 'error': f'{type(ex).__name__}: {str(ex)[:120]}'}
        if not neg[v]['rejected']:
            probs.append(f'negative {v} not rejected')
    rep['negatives_d3c0_theta1'] = neg
    _metrics.record('four_hardware_realisation_mismatch_count', 'realisation_model', probs, rep)


def test_four_patch_records():
    """R2 acceptance from the stored evidence: every cell has exactly one current four_patch corner record that the
    judge accepts (recomputed construction / signed map / footprint, acceptance re-derived from the check fields,
    negatives rejected); each dcolor has a current common-footprint record whose selection re-derives from the
    current corner records."""
    from cultiv._outer import _store
    from cultiv._outer import _four_status as fs
    probs, rep = fs.required('four_patch', 'cell', '_four_geometry', 'patch_problems')
    recs = rep.pop('records')
    short = []
    st = _store.current()
    for d in (3, 5):
        fp = st.get('four_patch', {'d': d, 'footprint': 'common'})
        if fp is None:
            probs.append(f'd{d}: common footprint record not generated')
            continue
        sel = None
        for th, tg in fg.candidate_keys():
            ck = f'{th}/{tg}'
            rows = [r['candidates'].get(ck) or {} for t, r in recs.items() if t.startswith(f'd{d} ')]
            fps = {fg.fp_signature(x.get('footprint')) for x in rows}
            if len(rows) == 4 and all(fg.accepted_from_checks(x) for x in rows) and len(fps) == 1:
                sel = ck
                break
        if sel != fp.get('selected'):
            probs.append(f'd{d}: stored common footprint {fp.get("selected")} != re-derived {sel}')
        if sel is not None and not fp.get('footprint'):
            probs.append(f'd{d}: selected candidate {sel} stored without its footprint')
        if sel is None:
            short.append(f'd{d}: no (theta, theta_g) accepted at all four corners with one footprint')
        rep[f'd{d}_footprint'] = {'selected': fp.get('selected'), 'footprint': fp.get('footprint')}
    _metrics.record('four_patch_code_mismatch_count', 'four_patch_records', [p for p in probs if 'no candidate passes' not in p], rep,
                    assert_zero=False)
    _metrics.record('four_patch_distance_shortfall_count', 'four_patch_records', short + [p for p in probs if 'no candidate passes' in p],
                    {}, assert_zero=False)
    assert not probs and not short, (probs[:4], short[:2])


def test_distance_methods_cross_check():
    """Three exact static-distance methods agree: graphlike BFS, the T-join split (``split_distance``) and the MILP
    with a proven optimum, on graphlike padded candidates (d3 c0 / c1, theta 1) and on the non-graphlike d5 c0
    theta 1 X type (split vs MILP); every witness re-verifies."""
    import time
    from cultiv._construction import _surface_finish as sf
    probs, rep = [], {}
    for d, c in ((3, 0), (3, 1), (5, 0)):
        s_act = sf.actual_input_code(d, c)
        pure = [s for s in fg.SIDES if fg.side_table(s_act)[s]['beta'] in ('X', 'Z')]
        gp = fg.g_pad(s_act, {s: (1 if s in pure else 0) for s in fg.SIDES})
        bfs = fg.static_distance(gp['code'], milp_fallback=False)
        row = {'bfs': bfs}
        for lt in 'XZ':
            vals = {'bfs': bfs[lt]['value'] if bfs[lt]['status'] == 'exact' else None}
            for nm, fn in (('split', fg.split_distance), ('milp', fg.milp_distance)):
                t0 = time.time()
                m = fn(gp['code'], lt)
                m.pop('witness', None)
                row[f'{nm}_{lt}'] = dict(m, seconds=round(time.time() - t0, 1))
                # on a graphlike type every method must be exact; on a non-graphlike one the split may stay
                # unresolved (too many non-graphlike qubits, recorded) but the MILP must prove its optimum
                if m['status'] != 'exact' and (vals['bfs'] is not None or nm == 'milp'):
                    probs.append(f'd{d} c{c} {lt}: {nm} {m["status"]} ({m.get("reason")})')
                vals[nm] = m.get('value') if m['status'] == 'exact' else None
            exact_vals = {v for v in vals.values() if v is not None}
            if len(exact_vals) != 1:
                probs.append(f'd{d} c{c} {lt}: methods disagree or none exact {vals}')
        rep[f'd{d}c{c}/theta1'] = row
    _metrics.record('four_patch_code_mismatch_count', 'distance_methods_cross_check', probs, rep)


def test_pad_candidates_construction():
    """Construction step only (recorded, never an acceptance): every corner's S_act padded with uniform theta 1 and
    2 on all four sides; constructed / construction_invalid with reason.  A tool problem (exception) is counted."""
    from cultiv._construction import _surface_finish as sf
    probs, rep = [], {}
    for d, c in CELLS:
        s_act = sf.actual_input_code(d, c)
        for th in (1, 2):
            key = f'd{d}c{c}/theta{th}'
            try:
                r = fg.pad_candidate(s_act, {s: th for s in fg.SIDES})
            except Exception as ex:                      # a tool failure is counted, never hidden
                probs.append(f'{key}: {type(ex).__name__}: {str(ex)[:120]}')
                continue
            rep[key] = {k: r.get(k) for k in ('status', 'reason', 'n_new_sites', 'n_tiles', 'n_dropped_slots', 'colouring')}
    _metrics.record('four_patch_code_mismatch_count', 'pad_candidates_construction', probs, rep)
