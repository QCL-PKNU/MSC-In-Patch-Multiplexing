"""R1 (plan-16) noisy-projection canonical form.

* ``outer_noisy_projection_negative_control_miss_count``: positives (identical, disjoint measurement swap with
  record remap, disjoint gate / noise swap, detector / noise order inside one block) equal; negatives (measurement
  swap without remap, noise probability, deleted DEPOLARIZE1, measurement noise argument, detector deleted /
  duplicated / moved past a measurement, noise / gate and gate / gate swap on one qubit, correlated chain
  reordered, SHIFT_COORDS missing, feedforward changed, an added channel) rejected.
* block26 atom7 diagnosis (part of ``outer_internal_freeze_mismatch_count``): the k = 0 NOISY production prefix of
  every cell (current circuits) against the sampler's merged prefix, per IC: the order-sensitive serial difference
  and the canonical difference.  A serial-only difference is (a) serialisation; a canonical difference is (b) a
  physical difference and is counted (generator defect to fix, never hidden).  plan-19 (user answer 2026-11-10:
  compare by record preservation): the sampler's open-fragment OBSERVABLE_INCLUDE lines leave this literal
  comparison; everything else must still be canonically equal.
* ``outer_fragment_record_preservation_mismatch_count`` (plan-19 R1): toy positives p1-p5 (p5: SWAP on the code
  Z0 Z1 = +1, a logical identity only on the code space) pass, negatives n1-n17 are rejected; on every cell x IC x
  retry stream k = 0..6 the reference sign b_ref is derived exactly, the relation is preserved exactly on the
  production prefix (has_flow / two-seed Tableau agree) and the record map is complete.
* The contract part (2) is completed with the four production (S7); until then every cell counts a
  ``pending_contract`` line in ``outer_internal_freeze_mismatch_count`` (R1 is never shown as passed).
"""

from cultiv._outer import CELLS
from cultiv._outer import _metrics
from cultiv._outer import _noisy_projection as npj


def test_noisy_projection_fixtures():
    fx = npj.fixtures()
    _metrics.record('outer_noisy_projection_negative_control_miss_count', 'noisy_projection_fixtures', fx['misses'], fx)


def test_block26_atom7_diagnosis():
    from cultiv._construction import _surface_finish_circuit as sfc
    from cultiv._outer import _freeze
    probs, rep = [], {}
    for d, c in CELLS:
        b = sfc.build_production(d, c, sfc.default_chain(d, c), harness=False, noise=True)
        A = next(s for s in b['segments'] if s['label'] == 'IC_prefix')['layers'][1]
        insts, ticks = [], 0
        for inst in b['circuit'].flattened():
            if inst.name == 'TICK':
                ticks += 1
                if ticks == A:
                    break
            insts.append(inst)
        pr = _freeze.prefix_projection(insts, dict(b['coords']), d, noiseless=False)
        diag = _without_observables(insts, dict(b['coords']), d)
        rows = {}
        for ic, r in pr['rows'].items():
            serial_block = _block_of(r.get('serial_difference'))
            canon_block = _block_of(r['first_difference'])
            rows[ic] = {'serial_difference': r.get('serial_difference'), 'canonical_difference': r['first_difference'],
                        'block26_atom7': ('a_serialisation' if serial_block == 26 and canon_block != 26 else
                                          'b_physical' if canon_block == 26 else 'not_at_block26'),
                        # diagnosis only (never the verdict): the canonical comparison with every OBSERVABLE_INCLUDE removed
                        'canonical_difference_without_observables': diag[ic],
                        'classification': ('equal' if r['equal'] else 'serialisation_only' if r.get('serialisation_only') else
                                           'observable_annotations_only' if diag[ic] is None else 'physical')}
            if rows[ic]['classification'] == 'physical':
                probs.append(f'd{d} c{c} IC{ic}: physical noisy-prefix difference {diag[ic]}')
        rep[f'd{d}c{c}'] = {'rows': rows, 'padding_ops_before_b_open': pr['padding_ops_before_b_open']}
        probs += [f'd{d} c{c}: {x}' for x in pr['problems']]
    rep['summary'] = sorted({r['classification'] for v in rep.values() if isinstance(v, dict) and 'rows' in v
                             for r in v['rows'].values()})
    _metrics.record('outer_internal_freeze_mismatch_count', 'noisy_block26_diagnosis', probs, rep)


def test_fragment_record_preservation_fixtures():
    fx = npj.record_preservation_fixtures()
    _metrics.record('outer_fragment_record_preservation_mismatch_count', 'fragment_fixtures', fx['misses'],
                    {k: fx[k] for k in ('positives', 'negatives', 'base')})


def test_reference_provenance():
    """plan-20 S1c: the actual relation A_true of every IC fragment (d3, d5) from the sampler's compiled E2E circuit,
    compared with the call-062 A and classified (i)-(v); d3 regression (A_true == call-062 A, same b_ref);
    provenance negatives (suffix records dropped, another observable index) and n18 / n19."""
    import stim
    probs, rep = [], {}
    for d in (3, 5):
        for ic in range(4):
            p = npj.fragment_flow_provenance(d, ic)
            rep[f'd{d}/IC{ic}'] = {k: p.get(k) for k in ('status', 'classification', 'P_cut', 'A_true', 'compare', 'reason', 'n_F_true', 'n_G')}
            if p.get('status') != 'derived' or p['A_true']['b'] is None:
                probs.append(f'd{d} IC{ic}: actual relation not derived ({p.get("status")}: {p.get("reason")})')
            elif not p['A_true'].get('agrees'):
                probs.append(f'd{d} IC{ic}: has_flow / Tableau cross-check disagrees')
            if d == 3 and p.get('classification') not in ('equal_to_call062', 'equivalent_to_call062'):
                probs.append(f'd3 IC{ic}: regression -- A_true differs from the call-062 relation ({p.get("classification")})')
    # compiler Flow provenance (review F23): chunk-by-chunk composition of the observable flow against the compiled
    # suffix relation -- records, both relations, signed equivalence (incl. the call-062 b_ref where it holds)
    for d in (3, 5):
        for ic in range(4):
            cp = npj.chunk_flow_provenance(d, ic)
            rep[f'chunks d{d}/IC{ic}'] = {k: cp.get(k) for k in (
                'chunks', 't_s', 't_s_layer', 'P_start', 'E_chunk', 'P_cut', 'F_chunk', 'F_true', 'start_boundary_records',
                'chunk_sign_xor', 'unsigned_chunk_flows', 'flow_sign_matches_exact', 'sign_source', 'whole_observable_deterministic',
                'whole_observable_value',
                'composition_breaks', 'A_chunk', 'signed_connection_holds', 'connection_record_free', 'record_difference',
                'classification', 'o2i', 'call062_b_ref', 'call062_signed_equivalent', 'provenance_digest', 'problems')}
            probs += [f'd{d} IC{ic} provenance: {x}' for x in cp['problems']]
    # provenance negatives: the chunk validator itself must reject each one (a non-empty problem list)
    for name, kw in (('chunk_omitted', {'skip_chunk': 1}), ('o2i_changed', {'observable_of': 1}),
                     ('suffix_records_dropped', {'drop_suffix_records': 1}), ('chunk_sign_flipped', {'flip_chunk_sign': 1})):
        bad = npj.chunk_flow_provenance(3, 0, **kw)
        rep[f'negative_{name}'] = bad.get('problems')
        if not bad.get('problems'):
            probs.append(f'provenance negative {name} not rejected by the validator')
    _metrics.record('outer_fragment_reference_provenance_mismatch_count', 'reference_provenance', probs, rep, assert_zero=False)
    ctrl = []
    # n18: multiplying a candidate relation by an exact valid relation (Pauli, records, sign) never changes validity
    c = stim.Circuit('R 0 1 2 3\nH 0\nCX 0 1\nTICK\nCX 0 2 0 3 1 3\nM 2 3')
    h = (stim.PauliString('ZZ__'), [1], 0)                     # valid: Z0 Z1 xor rec1, sign +
    for name, a in (('valid_A', (stim.PauliString('Z___'), [0], 0)), ('invalid_A', (stim.PauliString('X___'), [0], 0))):
        ok_a = npj.flow_check(c, stim.PauliString(4), a[0], a[1], a[2])['ok']
        prod = a[0] * h[0]
        recs = sorted(set(a[1]) ^ set(h[1]))
        ok_ah = npj.derive_sign(c, stim.PauliString(4), prod, recs)['b'] is not None
        rep[f'n18_{name}'] = {'A_valid': ok_a, 'A_times_H_valid': ok_ah}
        if ok_a != ok_ah:
            ctrl.append(f'n18: stabilizer-product invariance violated on {name}')
    # n19: a relation is never assumed from the label of the prepared state (|+> labelled as a Y eigenstate)
    lab = stim.Circuit('R 0\nH 0')
    rr = npj.reference_relation(lab, stim.PauliString('Y'), [], [])
    rep['n19_label_assumption'] = {'b': rr['b']}
    if rr['b'] is not None:
        ctrl.append('n19: a Y eigenvalue assumed from a label')
    _metrics.record('outer_fragment_record_preservation_mismatch_count', 'reference_controls_n18_n19', ctrl,
                    {k: v for k, v in rep.items() if k.startswith('n1')}, assert_zero=False)
    assert not probs and not ctrl, (probs[:4], ctrl)


def test_reference_trace_d5():
    """call-062 diagnosis, kept reproducible: with the label representative (uniform Y from ``ic_output_logicals``)
    the d5 relation has no flow (backward propagation stops at an RX reset of an L-support data qubit) while d3 closes.
    plan-20 S1c replaced that representative by the compiled boundary Pauli (``test_reference_provenance``)."""
    rows = {f'IC{ic}': npj.reference_trace(5, ic) for ic in range(4)}
    rows['d3_IC0'] = npj.reference_trace(3, 0)
    probs = [f'd5 {k}: call-062 diagnosis not reproduced ({v.get("status")})' for k, v in rows.items()
             if k != 'd3_IC0' and not (v.get('status') == 'stopped' and (v.get('stop_qubit') or {}).get('in_L_support'))]
    if rows['d3_IC0']['reference']['b'] is None:
        probs.append('d3 IC0: call-062 relation no longer closes')
    _metrics.record('outer_fragment_record_preservation_mismatch_count', 'reference_trace', probs, rows)


def test_fragment_record_preservation_cells():
    probs, pending, rep = [], [], {}
    for d, c in CELLS:
        r = npj.cell_fragment_rows(d, c)
        for key, row in r['rows'].items():
            probs += [f'd{d} c{c} {key}: {x}' for x in row['problems']]
            if row['b_ref'] is None:
                probs.append(f'd{d} c{c} {key}: b_ref not derived')
            if row['contract'] != npj.PENDING_CONTRACT and not row.get('contract_verified'):
                probs.append(f'd{d} c{c} {key}: contract part marked done without verification')
        pending.append(f'd{d} c{c}: R1 (2) contract reflection {r["contract_status"]} (four production, S7)')
        rep[f'd{d}c{c}'] = {k: {'b_ref': v['b_ref'], 'physical': v['physical']['status'], 'mu': v['mu']}
                            for k, v in r['rows'].items() if k.startswith('k0/') or k.startswith('k6/')}
    _metrics.record('outer_fragment_record_preservation_mismatch_count', 'fragment_cells', probs, rep, assert_zero=False)
    _metrics.record('outer_internal_freeze_mismatch_count', 'fragment_contract_pending', pending, {}, assert_zero=False)
    assert not probs and not pending, (probs[:4], pending[:2])


def _block_of(diff):
    if not diff or not str(diff).startswith('block '):
        return None
    return int(str(diff).split()[1])


def _without_observables(insts, pos_of, d):
    """Diagnosis: per IC, the canonical difference after removing every OBSERVABLE_INCLUDE from both sides."""
    from cultiv import _ic_internal_packing as ip
    from cultiv._outer import _production as prd
    s = prd.sampler(d)
    layout = ip.paper_layout(d, s.master_q2i.keys())
    sup = layout.supports()
    ref_pos = {i: ip.geo.canon(q) for q, i in s.master_q2i.items()}
    strip = lambda xs: [x for x in xs if x.name != 'OBSERVABLE_INCLUDE']
    at_ref = ip.atomize(strip(list(s.e2e_ic_instructions)), ref_pos)
    at_new = ip.atomize(strip(list(insts)), pos_of)
    out = {}
    for ic in sup:
        cmp_ = npj.compare_restricted(ip.restrict(at_new, sup[ic], ic, sup), ip.restrict(at_ref, sup[ic], ic, sup))
        out[ic] = None if cmp_['equal'] else cmp_['canonical_difference'] or str(cmp_['fails'])
    return out
