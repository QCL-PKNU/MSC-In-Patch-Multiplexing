"""R6: actual retry streams and the premises of the insertion map Phi (proof: ``code/docs/outer/phi_lemma.md``).

Retry stream with k failed attempts:  [merged four-IC prefix]^k -> successful attempt -> loser reset ->
Escape -> conversion / normalisation -> merge_wait' -> IF-3 -> maintenance, with N_T running continuously
from t = 0 (its six-layer rounds are never restarted or rounded).  The restart rule is extracted from the
source: the sampler restarts a failed shot from a fresh state; in a continuous stream this equals re-running
the merged prefix only if every qubit touched by the prefix is first touched by a reset (``first_touch_reset``);
otherwise the rule is ``unresolved`` and no retry stream is built.  Because the attempt length A is not a
multiple of 6, the N_T phase at B_conv changes with k and merge_wait' = (-B_conv') mod 6 is recomputed (the
pending round completes where it completes); k = 0..6 covers every phase residue and one +6-layer period.

Premises of Phi, checked mechanically on every stream (cell x phase; they are properties of the stream, the
same for every window model / window of that stream):
  P1  every operation of an inserted interval that touches N_T acts on N_T qubits only;
  P2  no success-path annotation (detector / observable / correction) references a failed-attempt record;
  P3  the N_T schedule is 6-periodic before B_if (identical operations every round);
  P4  inserted N_T rounds carry the same per-round operations (hence the same noise channels) as any round;
  P5  no operation couples N_T and the block before B_if.
The exhaustive toy check, witness re-injection and distance monotonicity are cross-checks only.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Sequence

import stim

from cultiv import _ic_internal_packing as ip
from cultiv._outer import _connection as cn

PERIOD = 6
K_RANGE = tuple(range(0, 7))


def split_ops(layer: Sequence[stim.CircuitInstruction], nt: frozenset) -> tuple[list, list, int]:
    """(block ops, N_T ops, mixed count) of one layer (target groups split; a group on both sets is mixed)."""
    blk, ntl, mixed = [], [], 0
    for inst in layer:
        gb, gn = [], []
        for g in ip._groups(inst.name, inst.targets_copy()):
            qs = {t.qubit_value for t in g if not t.is_combiner and not t.is_measurement_record_target}
            if qs and qs <= nt:
                gn.append(g)
            elif qs & nt:
                mixed += 1
                gb.append(g)
            else:
                gb.append(g)
        for gs, out in ((gb, blk), (gn, ntl)):
            if gs:
                tg = []
                for g in gs:
                    for k, t in enumerate(g):
                        if k and inst.name in ip.PRODUCT_GATES:
                            tg.append(stim.target_combiner())
                        tg.append(t)
                out.append(stim.CircuitInstruction(inst.name, tg, inst.gate_args_copy()))
    return blk, ntl, mixed


def restart_rule(layers: Sequence[Sequence[stim.CircuitInstruction]], n_prefix: int) -> dict[str, Any]:
    first: dict[int, str] = {}
    for layer in layers[:n_prefix]:
        for inst in layer:
            for t in inst.targets_copy():
                if t.is_combiner or t.is_measurement_record_target:
                    continue
                first.setdefault(t.qubit_value, inst.name)
    bad = sorted(q for q, nm in first.items() if not (stim.gate_data(nm).is_reset and not stim.gate_data(nm).produces_measurements))
    return {'status': 'first_touch_reset' if not bad else 'unresolved', 'n_qubits': len(first), 'not_reset_first': bad[:10],
            'source': 'SharedQubitCultivationSampler restarts a failed shot from a fresh simulator (_run_ic_batch)'}


def retry_spec(spec: cn.Spec, k: int, nt: frozenset) -> tuple[cn.Spec, dict[str, Any]]:
    """The retry stream with k failed attempts as a connection Spec, and its verification report."""
    A = spec.boundaries['B_open']
    bconv, bif, bout = spec.boundaries['B_conv'], spec.boundaries['B_if'], spec.boundaries['B_out']
    split = [split_ops(L, nt) for L in spec.layers]
    rep: dict[str, Any] = {'k': k, 'attempt_layers': A, 'mixed_before_B_if': sum(s[2] for s in split[:bif])}
    rule = restart_rule([s[0] for s in split], A)
    rep['restart_rule'] = rule
    nt_l = [s[1] for s in split]
    per = [i for i in range(PERIOD, bif) if [str(x) for x in nt_l[i]] != [str(x) for x in nt_l[i - PERIOD]]]
    rep['nt_periodic_before_B_if'] = not per
    rep['nt_period_breaks'] = per[:5]
    blk = [s[0] for s in split]
    new_block = blk[:A] * k + blk[:bconv]
    bconv2 = bconv + k * A
    # merge_wait exists only when IF-3 is built (production pads to the next N_T round boundary)
    wait2 = (-bconv2) % PERIOD if spec.interface.get('built', True) else 0
    new_block += [[] for _ in range(wait2)]
    bif2 = bconv2 + wait2
    tail = spec.layers[bif:]
    template = nt_template(nt_l)
    layers = [list(new_block[t]) + list(template(t)) for t in range(bif2)]
    layers += [list(L) for L in tail]
    rep['nt_continuity_problems'] = continuity_problems(layers, nt, bif2, template)
    rep['layers'] = len(layers)
    rep['wait_layers_failed_attempts'] = k * A
    rep['merge_wait'] = wait2
    rep['phase_at_B_prep'] = (spec.boundaries['B_prep'] + k * A) % PERIOD
    # complete record map (success-path block records, N_T records by rounds from B_if, tail records) and
    # the regenerated annotations of the extended stream (nothing is dropped: an unmappable annotation is an error)
    rmap = full_record_map(spec.layers, layers, nt, k, A, bif, bif2)
    anns, ann_rep = regenerate_annotations(spec.annotations, rmap, len(layers))
    rep.update(ann_rep)
    rep['record_map'] = {'delta_nt_rounds': rmap['delta'], 'nt_rounds_old': rmap['rounds_old'], 'nt_rounds_new': rmap['rounds_new'],
                         'n_failed_block_records': len(rmap['failed_records'])}
    rep['failed_records'] = rmap['failed_records']
    bad_ann = failed_references(anns, rmap['failed_records'])
    rep['success_annotations_referencing_failed_records'] = bad_ann
    if k == 0:
        rep['k0_layers_equal_production'] = canon_layers(layers) == canon_layers(spec.layers)
        rep['k0_annotations_equal_production'] = canon_annotations(anns) == canon_annotations(spec.annotations)
        rep['k0_equals_production'] = rep['k0_layers_equal_production'] and rep['k0_annotations_equal_production']
    rep['determinism'] = determinism_check(layers, anns)
    rep['premises'] = {'P1_inserted_ops_local_to_N_T': rep['mixed_before_B_if'] == 0,
                       'P2_failed_records_not_referenced': bad_ann == 0,
                       'P3_nt_periodic': rep['nt_periodic_before_B_if'],
                       'P4_same_round_operations': rep['nt_periodic_before_B_if'],
                       'P5_no_coupling_before_B_if': rep['mixed_before_B_if'] == 0}
    declared = {}
    unmapped_decl = []
    for L, (b, recs) in spec.declared.items():
        if all(r in rmap['map'] for r in recs):
            declared[L] = (b, [rmap['map'][r] for r in recs])
        else:
            unmapped_decl.append(L)
    rep['declared_unmapped'] = unmapped_decl
    tracker = None
    if spec.tracker is not None:
        tracker = {kk: ([rmap['map'].get(r, -1) for r in v] if isinstance(v, list) and kk.endswith('_records') else v)
                   for kk, v in spec.tracker.items()}
        tracker['b_prep_layer'] = spec.tracker['b_prep_layer'] + k * A
        if any(-1 in v for kk, v in tracker.items() if kk.endswith('_records')):
            unmapped_decl.append('tracker')
    rep['ok'] = derive_stream_ok(rep)
    tm = {b: {'layers': v, 'wait_layers_failed_attempts': k * A}
          for b, v in (('B_prep', spec.boundaries['B_prep'] + k * A), ('B_conv', bconv2), ('B_if', bif2))}
    prep = None
    if spec.prep is not None:
        prep = dict(spec.prep, frame=[rmap['map'][r] for r in spec.prep['frame'] if r in rmap['map']])
        if len(prep['frame']) != len(spec.prep['frame']):
            unmapped_decl.append('prep_frame')
            rep['ok'] = False
    new = dataclasses.replace(spec, name=f'{spec.name}_k{k}', layers=layers, annotations=anns,
                              boundaries={'B_open': (k + 1) * A, 'B_prep': spec.boundaries['B_prep'] + k * A, 'B_conv': bconv2,
                                          'B_if': bif2, 'B_out': bif2 + (bout - bif)},
                              declared=declared, tracker=tracker, time_maps=tm, prep=prep)
    return new, rep


def derive_stream_ok(rep: dict[str, Any]) -> bool:
    """A retry stream verifies only if the restart rule is extracted, every premise holds, N_T is continuous,
    every annotation is regenerated, the k = 0 stream equals production, the noiseless stream's detectors are
    deterministic and the detector count matches its derivation."""
    return bool(rep['restart_rule']['status'] == 'first_touch_reset' and all(rep['premises'].values())
                and not rep['nt_continuity_problems'] and not rep.get('unmapped_annotations')
                and rep.get('nt_pattern_steady', False) and rep.get('k0_equals_production', True)
                and rep.get('detector_count_ok', False) and not rep.get('declared_unmapped')
                and rep.get('determinism', {}).get('deterministic', False))


def canon_layers(layers) -> list[list[str]]:
    """Group-level canonical form (instruction fusion by stim is irrelevant; order and arguments are kept)."""
    out = []
    for L in layers:
        row = []
        for inst in L:
            for g in ip._groups(inst.name, inst.targets_copy()):
                row.append(f'{inst.name}|{list(inst.gate_args_copy())}|{[str(t) for t in g]}')
        out.append(row)
    return out


def canon_annotations(anns) -> list[tuple]:
    """Multiset of (name, records, coordinates) (an annotation's layer is where its last record is measured)."""
    return sorted((n, tuple(r), tuple(round(x, 9) for x in a)) for L in anns for n, r, a in L)


def classify_records(layers, nt: frozenset, bif: int) -> list[tuple[int, str, Any]]:
    """Per record: (layer, kind, key) with kind 'block' (layer < B_if, block qubits), 'nt' (layer < B_if, N_T
    qubits; key = (round, ordinal in the round)) or 'tail' (layer >= B_if)."""
    out = []
    nt_count: dict[int, int] = {}
    nb = nt_tail = 0
    for li, L in enumerate(layers):
        for inst in L:
            if not stim.gate_data(inst.name).produces_measurements:
                continue
            for g in ip._groups(inst.name, inst.targets_copy()):
                qs = {t.qubit_value for t in g if not t.is_combiner}
                if li >= bif:
                    out.append((li, 'tail', nt_tail))
                    nt_tail += 1
                elif qs <= nt:
                    r = li // PERIOD
                    o = nt_count.get(r, 0)
                    nt_count[r] = o + 1
                    out.append((li, 'nt', (r, o)))
                else:
                    out.append((li, 'block', nb))
                    nb += 1
    return out


def full_record_map(old_layers, new_layers, nt, k, A, bif, bif2) -> dict[str, Any]:
    old = classify_records(old_layers, nt, bif)
    new = classify_records(new_layers, nt, bif2)
    new_block = [i for i, (li, kd, _) in enumerate(new) if kd == 'block']
    n_fail = sum(1 for i in new_block if new[i][0] < k * A)
    new_nt = {key: i for i, (li, kd, key) in enumerate(new) if kd == 'nt'}
    new_tail = [i for i, (li, kd, _) in enumerate(new) if kd == 'tail']
    rounds_old = len({key[0] for _, kd, key in old if kd == 'nt'})
    rounds_new = len({key[0] for _, kd, key in new if kd == 'nt'})
    delta = rounds_new - rounds_old
    mapping, nt_key = {}, {}
    for i, (li, kd, key) in enumerate(old):
        if kd == 'block' and n_fail + key < len(new_block):
            mapping[i] = new_block[n_fail + key]
        elif kd == 'tail' and key < len(new_tail):
            mapping[i] = new_tail[key]
        elif kd == 'nt':
            nt_key[i] = key
            if (key[0] + delta, key[1]) in new_nt:
                mapping[i] = new_nt[(key[0] + delta, key[1])]
    rec_layer = [li for li, _, _ in new]
    return {'map': mapping, 'nt_key': nt_key, 'new_nt': new_nt, 'delta': delta, 'rounds_old': rounds_old,
            'rounds_new': rounds_new, 'failed_records': new_block[:n_fail], 'rec_layer': rec_layer}


def regenerate_annotations(old_anns, rmap: dict[str, Any], n_layers: int) -> tuple[list, dict[str, Any]]:
    """Old annotations mapped through the complete record map; round-0 N_T detectors stay at round 0; the steady
    N_T detector patterns of old round 1 are re-emitted for the Delta inserted rounds.  The steady pattern must be
    identical in every old round >= 1 (else unresolved)."""
    delta, nt_key, new_nt = rmap['delta'], rmap['nt_key'], rmap['new_nt']
    anns = [[] for _ in range(n_layers)]
    unmapped = 0
    patterns: dict[int, list] = {}
    n_old = 0

    def place(name, recs, args):
        anns[max(rmap['rec_layer'][r] for r in recs)].append((name, recs, args))

    for li, L in enumerate(old_anns):
        for name, recs, args in L:
            n_old += 1
            if not recs:
                anns[min(li, n_layers - 1)].append((name, [], args))
                continue
            if all(r in nt_key for r in recs):
                rmax = max(nt_key[r][0] for r in recs)
                if rmax == 0:
                    new = [new_nt.get(nt_key[r]) for r in recs]
                else:
                    patterns.setdefault(rmax, []).append((name, sorted((rmax - nt_key[r][0], nt_key[r][1]) for r in recs), args))
                    new = [new_nt.get((nt_key[r][0] + delta, nt_key[r][1])) for r in recs]
            else:
                new = [rmap['map'].get(r) for r in recs]
            if any(x is None for x in new):
                unmapped += 1
                continue
            place(name, new, args)
    steady = sorted(patterns)
    sigs = {r: sorted((n, tuple(p)) for n, p, _ in patterns[r]) for r in steady}
    steady_ok = len({tuple(v) for v in sigs.values()}) <= 1
    n_added = 0
    if delta > 0:
        if not steady or not steady_ok:
            unmapped += 1
        else:
            for j in range(1, delta + 1):
                for name, pat, args in patterns[steady[0]]:
                    new = [new_nt.get((j - dr, o)) for dr, o in pat]
                    if any(x is None for x in new):
                        unmapped += 1
                        continue
                    place(name, new, args)
                    n_added += 1
    n_steady = len(patterns[steady[0]]) if steady else 0
    n_new = sum(len(L) for L in anns)
    return anns, {'unmapped_annotations': unmapped, 'nt_pattern_steady': steady_ok, 'n_annotations_old': n_old,
                  'n_annotations_new': n_new, 'n_steady_patterns_per_round': n_steady,
                  'detector_count_expected': n_old + delta * n_steady,
                  'detector_count_ok': n_new == n_old + delta * n_steady and unmapped == 0}


def determinism_check(layers, anns) -> dict[str, Any]:
    """Noiseless stream with its annotations: every detector must be deterministic (stim DEM analysis raises on a
    non-deterministic detector / observable)."""
    circ = stim.Circuit()
    n = 0
    for li, L in enumerate(layers):
        for inst in L:
            circ.append(inst)
            n += ip._count_meas(inst)
        for name, recs, args in anns[li]:
            if name != 'DETECTOR':
                continue
            circ.append('DETECTOR', [stim.target_rec(r - n) for r in recs], args)
        if li < len(layers) - 1:
            circ.append('TICK')
    try:
        circ.detector_error_model(allow_gauge_detectors=False)
        return {'deterministic': True, 'n_detectors': circ.num_detectors}
    except ValueError as ex:
        return {'deterministic': False, 'n_detectors': circ.num_detectors, 'error': str(ex)[:300]}


PHI_PROOF_STATUS = 'not_proved: one-direction draft (code/docs/outer/phi_lemma.md); premise P6 unverified; review pending'


def toy_retry_spec() -> cn.Spec:
    """Toy with a phase marker on N_T (an identity gate every 6 layers before B_if) so a restart is visible."""
    s = cn.toy_spec('identity')
    layers = [list(L) for L in s.layers]
    for t in range(s.boundaries['B_if']):
        if t % PERIOD == 0:
            layers[t].append(stim.CircuitInstruction('I', [stim.GateTarget(2)]))
    pad = (-s.boundaries['B_if']) % PERIOD
    layers = layers[:s.boundaries['B_if']] + [[] for _ in range(pad)] + layers[s.boundaries['B_if']:]
    b = dict(s.boundaries, B_conv=s.boundaries['B_if'], B_prep=s.boundaries['B_open'])
    b['B_if'] += pad
    b['B_out'] += pad
    b['B_conv'] = b['B_if'] - pad
    return dataclasses.replace(s, layers=layers, boundaries=b, declared={})


def toy_fixtures() -> dict[str, Any]:
    base = toy_retry_spec()
    nt = frozenset({2})
    rows, neg = {}, {}
    for k in range(0, 4):
        s, rep = retry_spec(base, k, nt)
        c = cn.certificate(s)
        rows[k] = {'stream_ok': rep['ok'], 'certificate_ok': c['ok'], 'problems': c['problems'][:3] + rep['nt_continuity_problems'][:2],
                   'phase_at_B_prep': rep['phase_at_B_prep']}
    neg['N_T_restart'] = restarted_nt_negative(base, 1, nt)['rejected']
    s, rep = retry_spec(base, 1, nt)
    neg['pending_deletion'] = bool(continuity_problems([L for i, L in enumerate(s.layers) if i != 3], nt, s.boundaries['B_if'] - 1,
                                                       nt_template([split_ops(L, nt)[1] for L in base.layers])))
    neg['failed_record_referenced'] = failed_references(s.annotations + [[('DETECTOR', [rep['failed_records'][0]], [])]],
                                                        rep['failed_records']) > 0 if rep['failed_records'] else False
    s2 = dataclasses.replace(s, time_maps={'B_if': {'layers': s.boundaries['B_if'] - 1, 'wait_layers_failed_attempts': 0}})
    neg['wrong_wait_layers'] = not cn.certificate(s2)['ok']
    neg['wrong_phi_inserted_record_in_observable'] = not phi_premises({'P1_inserted_ops_local_to_N_T': True,
                                                                       'P2_failed_records_not_referenced': False,
                                                                       'P3_nt_periodic': True, 'P4_same_round_operations': True,
                                                                       'P5_no_coupling_before_B_if': True})
    return {'rows': rows, 'negatives': neg, 'ok': all(r['stream_ok'] and r['certificate_ok'] for r in rows.values()),
            'misses': [k for k, v in neg.items() if not v]}


def failed_references(annotations, failed_records: Sequence[int]) -> int:
    fail = set(failed_records)
    return sum(1 for L in annotations for _, recs, _ in L if set(recs) & fail)


def phi_premises(prem: dict[str, bool]) -> bool:
    return all(prem.get(k) for k in ('P1_inserted_ops_local_to_N_T', 'P2_failed_records_not_referenced', 'P3_nt_periodic',
                                     'P4_same_round_operations', 'P5_no_coupling_before_B_if'))


def retry_problems(stored: dict[str, Any]) -> list[str]:
    """Re-derivation of a stored retry record from its own rows."""
    probs = []
    streams = stored.get('streams', {})
    missing = [k for k in K_RANGE if str(k) not in streams and k not in streams]
    if missing:
        probs.append(f'retry streams missing for k = {missing}')
    for k, rep in streams.items():
        want = derive_stream_ok(rep)
        if rep['ok'] != want:
            probs.append(f'k={k}: stored ok {rep["ok"]} != derived {want}')
        if rep['wait_layers_failed_attempts'] != int(k) * rep['attempt_layers']:
            probs.append(f'k={k}: wait layers {rep["wait_layers_failed_attempts"]} != k * A')
    phases = {rep['phase_at_B_prep'] for rep in stored.get('streams', {}).values()}
    if stored.get('streams') and len(phases) < min(PERIOD, len(stored['streams'])) and stored.get('attempt_layers', 1) % PERIOD:
        probs.append(f'phase residues covered {sorted(phases)}')
    if stored.get('ok') and stored.get('phi_proof_status') != 'proved':
        probs.append('retry marked ok without a proved Phi lemma')
    return probs


def nt_template(nt_l: Sequence[Sequence[stim.CircuitInstruction]]):
    """N_T operations at global layer t (round 0 as produced, every later round = the steady round 1)."""
    def at(t: int):
        return nt_l[t] if t < PERIOD else nt_l[PERIOD + (t % PERIOD)]
    return at


def continuity_problems(layers, nt: frozenset, bif: int, template) -> list[str]:
    """N_T is continuous: its operations at every layer t < B_if equal the template at t (never restarted,
    never rounded, no pending round deleted)."""
    probs = []
    for t in range(bif):
        _, ntl, _ = split_ops(layers[t], nt)
        if [str(x) for x in ntl] != [str(x) for x in template(t)]:
            probs.append(f'layer {t}: N_T operations differ from the continuous schedule (phase {t % PERIOD})')
            if len(probs) >= 5:
                break
    return probs


def restarted_nt_negative(spec: cn.Spec, k: int, nt: frozenset) -> dict[str, Any]:
    """Negative: N_T restarted at the successful attempt (phase reset) must be rejected by the continuity check."""
    s, rep = retry_spec(spec, k, nt)
    split = [split_ops(L, nt) for L in spec.layers]
    template = nt_template([x[1] for x in split])
    A = spec.boundaries['B_open']
    bad = []
    for t, L in enumerate(s.layers[:s.boundaries['B_if']]):
        blk, _, _ = split_ops(L, nt)
        tt = t - k * A if t >= k * A else t
        bad.append(blk + list(template(tt)))
    return {'rejected': bool(continuity_problems(bad, nt, s.boundaries['B_if'], template)) or (k * A) % PERIOD == 0,
            'note': 'trivially continuous when k*A is a multiple of 6' if (k * A) % PERIOD == 0 else None}


