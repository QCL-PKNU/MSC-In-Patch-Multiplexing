"""plan-16/20 R3 native seam: toy level (standard rect P) and the S4 grafted representatives d3 c0 / c1 with their
four d15 neighbours (direct / BA, instrument, independent original-frame group, merge windows), plus the theta-vector
exploration of seam feasibility.

``four_interface_certificate_mismatch_count``: matched-input regression (standard rect P + draft-geometry N above:
byte-identical to the draft ``merged_code``); on every side the rho_s construction equals the direct physical
construction, the merged code has k = 1 and commuting tiles, and split restores P and N with their interior kept.
``four_interface_negative_control_miss_count`` (seam part): an interior tile of K changed, a seam tile deleted,
a rebuilt band colouring -- detected.
"""

import json

from cultiv._outer import _four_interface as fi
from cultiv._outer import _metrics


def test_tracking_only_generator_actual_d5():
    """Review F25: the real d5 S_act (W_c plus its centre-less signed generator) goes through rho_s transforms and a
    native merge without a sort error and without losing the tracking-only generator (construction only; the
    merged code's validity is a later S3 question and is only recorded)."""
    from cultiv._construction import _common_interface as ci
    from cultiv._construction import _surface_finish as sf
    s_act = sf.actual_input_code(5, 0)
    track = [t for t in s_act.tiles if t.measure is None]
    probs, rep = [], {'n_tracking_only': len(track)}
    if not track:
        probs.append('d5 S_act has no tracking-only generator to exercise')
    for s in fi.SIDES:
        back = fi.transform_code(fi.transform_code(s_act, fi._FWD[s]), fi._INV[s])
        if set(back.tiles) != set(s_act.tiles) or set(back.data) != set(s_act.data):
            probs.append(f'{s}: transform round trip changes S_act')
    u0, u1, v0, v1 = s_act.rect
    n = ci.rect_code(u0, u1, v1 + 2, v1 + 16, 'A', 'standard', name='N')
    try:
        m = fi.merged_code_oriented(s_act, n, ('A', 'A'), 'N')
        rep['merged'] = {'n_tiles': len(m.tiles), 'tracking_only_kept': all(t in set(m.tiles) for t in track),
                         'check': {k: v for k, v in ci.code_check(m).items() if k in ('k', 'noncommuting_pairs')}}
        if not rep['merged']['tracking_only_kept']:
            probs.append('tracking-only generator lost in the native merge')
    except TypeError as ex:
        probs.append(f'native merge fails on a centre-less tile: {ex}')
    _metrics.record('four_interface_certificate_mismatch_count', 'tracking_only_actual_d5', probs, rep)


# tentative (representative stage): theta 0 comes first in the approved objective order (fewest added rows) and has
# static 15 / 15 with every non-grafted seam D1 / P1 (theta exploration 2026-11-10 20:24); (S1, E1) / (S1, W1) were
# the earlier tentative vectors (all non-grafted cases passed there too, merge windows 15-16)
REP_THETA = {0: {'N': 0, 'S': 0, 'E': 0, 'W': 0}, 1: {'N': 0, 'S': 0, 'E': 0, 'W': 0}}


def test_representatives_d3():
    """S4 first working representatives: d3 c0 and d3 c1 on G_pad (theta 1), each side with its d15 neighbour
    (beta_s^N by majority before the winner), direct or BA, the native seam, D1 / Pi / P1 / K / split / rho_s vs
    direct and the signed instrument.  Every case is recorded; a case that fails a check is a representative
    result (never a family claim); a grafted side is reported as such."""
    probs, rep = [], {'beta_N': fi.neighbour_bases(3), 'theta': REP_THETA}
    for c in (0, 1):
        try:
            r = fi.representative(3, c, REP_THETA[c], instrument=True, window=True, realisation_negatives=True)
        except Exception as ex:                          # a tool failure is counted, never hidden
            import traceback
            where = traceback.extract_tb(ex.__traceback__)[-3:]
            probs.append(f'd3 c{c}: {type(ex).__name__}: {str(ex)[:200]} at {[(f.name, f.lineno) for f in where]}')
            continue
        rep[f'd3c{c}'] = r
        # review F32: the four sides are seamed on one and the same input patch
        if len({row.get('input_patch_digest') for row in (r.get('cases') or {}).values()}) != 1:
            probs.append(f'd3 c{c}: sides seamed on different input patches')
        for s, row in (r.get('cases') or {}).items():
            if row.get('grafted') and row.get('family') == 'G_ext':
                # plan-26 S3e: the side status (accepted / verified_family_failure / unverified_failure / unresolved)
                # from the review gate, and the untruncated member manifests
                if row.get('status') != 'evaluated':
                    items = fi.gext_review(3, c, s, row)
                    rep[f'd3c{c}/{s}/review'] = items
                    status = items['verdict']['status']
                else:
                    status = 'accepted'
                rep[f'd3c{c}/{s}/side_status'] = status
                if status not in ('accepted', 'verified_family_failure', 'unverified_failure', 'unresolved'):
                    probs.append(f'd3 c{c} {s}: unknown side status {status}')
                if len(row.get('members') or []) != (row.get('n_members') or len(row.get('members') or [])):
                    probs.append(f'd3 c{c} {s}: truncated member manifests')
                if status != 'accepted':
                    probs.append(f'd3 c{c} {s}: {status} ({row.get("reason")})')
                    continue
            elif row.get('status') != 'evaluated':
                probs.append(f'd3 c{c} {s}: {row.get("status")} ({row.get("reason")})')
                continue
            bad = [k for k in ('d1', 'p1_ok') if not row.get(k)]
            if not row.get('grafted'):
                bad += [] if row.get('oriented_equals_direct') else ['oriented_equals_direct']
                bad += [] if row['split']['restored'] else ['split']
                bad += [] if row['merge_certificate']['ok'] else ['merge_certificate']
            # review F30: the merge round's hardware realisation (plan-21 D2) is required
            bad += [] if (row.get('realisation') or {}).get('ok') else [f'realisation {(row.get("realisation") or {}).get("problems")}']
            bad += [f'realisation negative {k} not rejected' for k, v in (row.get('realisation_negatives') or {}).items() if not v]
            bad += [] if (row.get('instrument') or {}).get('ok') else ['instrument']
            bad += [] if (row.get('instrument') or {}).get('window_all_pass') else ['merge window']
            if bad or not fi.case_ok(row):
                probs.append(f'd3 c{c} {s} ({row.get("map")}, Pi {row.get("pi")}): {bad or "case_ok false"}')
        if not any(row.get('realisation_negatives') for row in (r.get('cases') or {}).values() if row.get('status') == 'evaluated'):
            probs.append(f'd3 c{c}: realisation negatives not run on a seam')
    _metrics.record('four_interface_certificate_mismatch_count', 'representatives_d3', probs, rep, assert_zero=False)
    assert not probs, probs[:8]


def test_case_acceptance_negatives(monkeypatch):
    """Review F34: the acceptance of a (d, c, s) row never trusts the grafted flag.  A passing regular row and a
    passing grafted row are accepted; a regular row with a failed split / merge certificate flagged grafted, a grafted
    row without its structural certificate or with K / seam / split tampered, and a regular row carrying a grafted
    certificate are rejected; the judge recomputes the construction kind and rejects a forged flag."""
    import copy
    common = {'status': 'evaluated', 'd1': True, 'p1_ok': True, 'realisation': {'ok': True},
              'instrument': {'ok': True, 'window_all_pass': True}}
    regular = dict(common, oriented_equals_direct=True, split={'restored': True}, merge_certificate={'ok': True})
    grafted = dict(common, grafted=True, grafted_structure={'k_kept': True, 'seam_complete': True, 'split_restored': True, 'ok': True})
    neg, probs = {}, []
    pos = {'regular_accepted': fi.case_ok(regular), 'grafted_accepted': fi.case_ok(grafted)}
    bad = copy.deepcopy(regular)
    bad.update(split={'restored': False}, grafted=True)
    neg['flag_forged_on_failed_split'] = not fi.case_ok(bad)
    bad = copy.deepcopy(regular)
    bad.update(merge_certificate={'ok': False}, grafted=True)
    neg['flag_forged_on_failed_merge_certificate'] = not fi.case_ok(bad)
    bad = copy.deepcopy(grafted)
    bad.pop('grafted_structure')
    neg['grafted_without_certificate'] = not fi.case_ok(bad)
    for k in ('k_kept', 'seam_complete', 'split_restored'):
        bad = copy.deepcopy(grafted)
        bad['grafted_structure'][k] = False
        neg[f'grafted_{k}_tampered'] = not fi.case_ok(bad)
    bad = dict(regular, grafted_structure=grafted['grafted_structure'])
    neg['regular_with_grafted_certificate'] = not fi.case_ok(bad)
    # the judge recomputes the construction kind (d3 c0: W is the grafted side, N is regular)
    neg['judge_rejects_forged_flag'] = any('construction kind' in x for x in
                                           fi.interface_problems(dict(regular, d=3, c=0, side='N', grafted=True, theta={s: 0 for s in fi.SIDES})))
    neg['judge_rejects_dropped_flag'] = any('construction kind' in x for x in
                                            fi.interface_problems(dict(grafted, d=3, c=0, side='W', grafted=False, theta={s: 0 for s in fi.SIDES})))
    # plan-33: TCMS / common-layout rows -- a historical G_ext row, a layout row without a current layout of its d
    # (fail-closed) and a TCMS row without its design tuple are rejected by the judge
    from cultiv._outer import _four_seam as fsm
    certs = fsm.toy_gate_certificates()              # genuine toy certificates (judge fixture only)
    tcms = dict(grafted, family='TCMS', d=3, c=0, side='W', theta={s: 0 for s in fi.SIDES}, theta_g=0, gate_certificates=certs)
    ctx = fsm.toy_context()                          # P42: the current input context of the toy certificates
    case = lambda r: fi.case_ok(r, ctx)
    pos['tcms_row_case_ok'] = case(tcms)
    # rev 22 P42: without a current context (none rebuildable for a row without its design tuple) a row is pending,
    # never accepted; another instance's self-consistent certificate and ledger are rejected against this context
    neg['tcms_without_context_pending'] = not fi.case_ok(tcms)
    import tempfile
    built_o, _ = fsm._toy_window(15)
    go, gmo = fsm._toy_gate(built_o, shared=True)
    other = fsm.window_correspondence(built_o, go, gmo, cache=fsm.WindowCache('injected:toy-fixture', root=tempfile.mkdtemp(prefix='tcms-other-')),
                                      merge_rounds=15)
    neg['other_instance_certificate_rejected'] = not case(dict(tcms, gate_certificates=dict(certs, window_ledger=json.loads(json.dumps(other, default=str)))))
    wl0 = certs['window_ledger']
    neg['manifest_missing_rejected'] = not case(dict(tcms, gate_certificates=dict(certs, window_ledger=dict(wl0, manifests={}))))
    neg['independent_missing_rejected'] = not case(dict(tcms, gate_certificates=dict(certs, window_ledger=dict(
        wl0, independent_check=dict(wl0.get('independent_check') or {}, missing=1)))))
    # review F48 / F44: summary-only certificates (ok flags without the ledgers / instrument comparison) are rejected
    neg['tcms_summary_only_window_certificate'] = not case(dict(tcms, gate_certificates=dict(certs, window_ledger={'ok': True})))
    neg['tcms_summary_only_program_certificate'] = not case(dict(tcms, gate_certificates=dict(certs, program_flow={'ok': True})))
    # plan-33 rev 10 A3: a TCMS row with any of the three gate-path certificates missing or failing is rejected
    neg['tcms_without_gate_certificates'] = not case({k: v for k, v in tcms.items() if k != 'gate_certificates'})
    for k in certs:
        neg[f'tcms_{k}_missing'] = not case(dict(tcms, gate_certificates={x: y for x, y in certs.items() if x != k}))
        neg[f'tcms_{k}_failing'] = not case(dict(tcms, gate_certificates=dict(certs, **{k: {'ok': False}})))
    # plan-33 rev 15 (P28 / P22): the program certificate's physical-frame link is required and re-derived byte for
    # byte; a blocked_prefix_map program certificate (or row) is never accepted
    pf = certs['program_flow']
    neg['tcms_phys_link_missing'] = not case(dict(tcms, gate_certificates=dict(certs, program_flow={k: v for k, v in pf.items() if k != 'frame'})))
    bad_frame = dict(pf['frame'], phys_circuit=pf['frame']['phys_circuit'] + 'X 0\n')
    neg['tcms_phys_bytes_mismatch'] = not case(dict(tcms, gate_certificates=dict(certs, program_flow=dict(pf, frame=bad_frame))))
    neg['tcms_phys_digest_unlinked'] = not case(dict(tcms, gate_certificates=dict(certs, round_circuit=dict(certs['round_circuit'], digest='0' * 64))))
    neg['tcms_blocked_prefix_map'] = not case(dict(tcms, gate_certificates=dict(certs, program_flow={'ok': False, 'status': 'blocked_prefix_map'})))
    neg['blocked_row_status'] = not case(dict(tcms, status='blocked'))
    # rev 16-19: merge-round disagreement, a window certificate without its stored ledger file / identity or made
    # outside a snapshot, and a D3 adoption record not rebuilding to the certified digest are rejected
    neg['merge_rounds_mismatch'] = not case(dict(tcms, gate_certificates=dict(certs, program_flow=dict(pf, merge_rounds=14))))
    wl = certs['window_ledger']
    neg['ledger_file_missing'] = not case(dict(tcms, gate_certificates=dict(certs, window_ledger={k: v for k, v in wl.items() if k != 'ledger_path'})))
    neg['ledger_identity_mismatch'] = not case(dict(tcms, gate_certificates=dict(certs, window_ledger=dict(wl, ledger_identity='0' * 64))))
    neg['window_outside_snapshot'] = not case(dict(tcms, gate_certificates=dict(certs, window_ledger=dict(wl, cache='disabled_no_snapshot'))))
    rcd = dict(certs['round_circuit'], path='d3_composite', adoption={'composite_digest': 'other'})
    neg['d3_adoption_digest_mismatch'] = not case(dict(tcms, gate_certificates=dict(certs, round_circuit=rcd)))
    # P21: a (5) row without (or with a failed) context re-verification is rejected.  rev 28 (PR8): judged in a
    # restricted context where ONLY the rev 27 correspondence gate passes, so the context condition keeps its
    # discriminating power; each negative has a paired control (the same row with a passing re-verification accepted)
    original_gate = fsm.production_correspondence_problems
    with monkeypatch.context() as m:
        m.setattr(fsm, 'production_correspondence_problems', lambda row: [])
        no_fcr = dict(tcms, layout_digest='x')
        failed_fcr = dict(tcms, layout_digest='x', final_context_reverification={'ok': False})
        neg['final_row_without_context_reverification'] = not case(no_fcr)
        neg['final_row_context_reverification_failed'] = not case(failed_fcr)
        pos['final_row_with_context_reverification'] = case(dict(tcms, layout_digest='x', final_context_reverification={'ok': True}))
        pos['pair_without_context_reverification'] = case(dict(no_fcr, final_context_reverification={'ok': True}))
        pos['pair_context_reverification_failed'] = case(dict(failed_fcr, final_context_reverification={'ok': True}))
    # rev 27 (PR6): outside the context the real gate is back; a final row with a passing re-verification is still
    # rejected when its production-window correspondence is missing / pending / only labelled certified
    neg['correspondence_gate_restored'] = fsm.production_correspondence_problems is original_gate
    fin = dict(tcms, layout_digest='x', final_context_reverification={'ok': True})
    neg['final_tcms_correspondence_missing'] = not case(fin)
    neg['final_tcms_correspondence_pending'] = not case(dict(fin, production_correspondence={'status': 'pending', 'reason': 'unverified'}))
    neg['final_tcms_correspondence_label_only'] = not case(dict(fin, production_correspondence={'status': 'certified'}))
    neg['final_regular_correspondence_pending'] = not fi.case_ok(dict(regular, layout_digest='x', final_context_reverification={'ok': True},
                                                                      production_correspondence={'status': 'pending', 'reason': 'unverified'}))
    # a regular layout row of d3 c0 N with its reproduced layout neighbour (the judge reports the gate's problem)
    lc_n = fsm.layout_neighbour(3, 'N', 'g1o0kA')
    lay_ok = dict(regular, d=3, c=0, side='N', theta={s: 0 for s in fi.SIDES}, layout={'cand': 'g1o0kA', 'n_digest': lc_n.get('n_digest')},
                  layout_digest='x', final_context_reverification={'ok': True}, seam_workspace_in_reservation=True,
                  production_correspondence={'status': 'pending', 'reason': 'unverified'})
    neg['layout_row_reports_correspondence'] = lc_n.get('status') == 'valid' and any(
        'production_correspondence' in x for x in fi.interface_problems(lay_ok))
    neg['gext_row_historical'] = any('historical' in x for x in fi.interface_problems(dict(tcms, family='G_ext')))
    lay = dict(tcms, layout={'cand': 'g1o0kA', 'n_digest': 'x'}, layout_digest='forged', seam_workspace_in_reservation=True)
    neg['layout_row_without_current_layout'] = bool(fi.interface_problems(lay))
    neg['tcms_row_without_design_tuple'] = any('TCMS design' in x or 'layout' in x for x in fi.interface_problems(lay))
    probs += [f'positive {k} rejected' for k, v in pos.items() if not v]
    probs += [f'negative {k} not rejected' for k, v in neg.items() if not v]
    _metrics.record('four_interface_negative_control_miss_count', 'case_acceptance_negatives', probs, {'positives': pos, 'negatives': neg})


def test_neighbour_layout():
    """plan-33 §A1b / R3L (``four_neighbour_layout_mismatch_count``): common frame of the four corners, R_d and the
    Res lemma; every valid layout candidate's neighbour lies in Res_s with beta_s^N; negatives: a neighbour moved into
    R_d, a seam site outside Res_s u R_d, a corner-specific (winner-moved) neighbour digest, another d's layout."""
    from cultiv._outer import _four_seam as fsm
    probs, rep = [], {}
    for d in (3, 5):
        res = fsm.reservation(d)
        rep[f'd{d}'] = {'status': res['status'], 'frame': res.get('frame'), 'R_d': res.get('R_d')}
        if res['status'] != 'ok':
            probs.append(f'd{d}: reservation {res["status"]}')
            continue
        lem = fsm.res_lemma(res['R_d'])
        rep[f'd{d}']['res_lemma'] = lem
        if not lem['ok']:
            probs.append(f'd{d}: Res slabs overlap')
        valid = {}
        for s in fi.SIDES:
            for cand in fsm.CANDIDATES:
                lc = fsm.layout_neighbour(d, s, cand, res)
                valid[f'{s}/{cand}'] = lc['status']
                if lc['status'] == 'valid':
                    bad = [q for q in lc['n'].data if not fsm.in_res(q, s, res['R_d'])]
                    if bad or lc['beta_N'] != fi.neighbour_bases(d)['beta_N'][s]:
                        probs.append(f'd{d} {s}/{cand}: valid neighbour outside Res or wrong beta')
        rep[f'd{d}']['candidates'] = valid
        if not any(v == 'valid' for v in valid.values()):
            probs.append(f'd{d}: no valid layout candidate at all')
    # negatives (d3)
    res = fsm.reservation(3)
    r = res['R_d']
    neg = {}
    inside = (r[0] + 1, r[2] + 1)
    neg['neighbour_in_R_d'] = not any(fsm.in_res(inside, s, r) for s in fi.SIDES)
    out_site = (r[0] - 1, r[3] + 3)                       # beyond W but outside its lateral clip
    neg['seam_site_outside_reservation'] = not fsm.seam_support_ok([out_site], 'W', r)
    lc = fsm.layout_neighbour(3, 'N', fsm.CANDIDATES[0], res)
    row = {'d': 3, 'c': 1, 'side': 'N', 'grafted': True, 'family': 'TCMS', 'status': 'evaluated', 'theta': {s: 0 for s in fi.SIDES},
           'layout': {'cand': fsm.CANDIDATES[0], 'n_digest': 'winner-moved'}, 'seam_workspace_in_reservation': True}
    neg['winner_moved_neighbour'] = lc['status'] != 'valid' or any('neighbour not reproduced' in x or 'layout' in x
                                                                      for x in fi.interface_problems(row))
    rep['negatives'] = neg
    probs += [f'negative {k} not rejected' for k, v in neg.items() if not v]
    _metrics.record('four_neighbour_layout_mismatch_count', 'neighbour_layout', probs, rep)


def test_layout_store_contract(tmp_path, monkeypatch):
    """plan-33 §C (``outer_artifact_verify_mismatch_count``): the five-kind store contract on the REAL ``V2Store`` /
    ``View`` / ``resolved_records`` with fixture fingerprints (the snapshot guard and the snapshot provenance are the
    only parts replaced): (1) a later-order (3) does not change (4) or (5); (2) a (3) is never read as four_interface;
    (3) distinct identities coexist, the same identity with another payload is a RecordConflict; (4) a (5) naming an
    unrequested (4) is rejected; (5) another d's (4) is rejected; (6) a forged second (4) makes (4) and (5) unresolved
    and the status readers report them missing; (7) a missing (3) blocks the selection; (8) the readers return exactly
    the (5) rows; (9) a changed kind fingerprint makes the old (4) / (5) non-current."""
    from cultiv._outer import CELLS
    from cultiv._outer import _artifacts
    from cultiv._outer import _four_seam as fsm
    from cultiv._outer import _four_status
    from cultiv._outer import _provenance as pv
    monkeypatch.setattr(pv, 'snapshot_guard', lambda workers=(): {'sid': 'fixture-snapshot', 'libs': {}})
    monkeypatch.setattr(pv.V2Store, 'provenance_problems', lambda self, env: [])
    # the toy TCMS rows carry the toy gate certificates: their current context is the toy context (P42 fixture)
    monkeypatch.setattr(fsm, 'expected_window_context_for_row', lambda row: fsm.toy_context())
    store = pv.V2Store(tmp_path / 'v2', fingerprints={'*': 'f1'})
    view = lambda st=store: pv.View(st)
    common = {'status': 'evaluated', 'd1': True, 'p1_ok': True, 'realisation': {'ok': True}, 'instrument': {'ok': True, 'window_all_pass': True},
              'seam_workspace_in_reservation': True}
    reg = dict(common, oriented_equals_direct=True, split={'restored': True}, merge_certificate={'ok': True})
    gra = dict(common, grafted=True, family='TCMS', grafted_structure={'k_kept': True, 'seam_complete': True, 'split_restored': True, 'ok': True},
               gate_certificates=fsm.toy_gate_certificates())
    d = 3
    v = view()
    v.put('four_reservation', {'d': d}, {'status': 'ok'}, input_digests={})
    first = fsm.CANDIDATES[0]
    for c in [c for dd, c in CELLS if dd == d]:
        for s in fi.SIDES:
            row = dict(gra if fi.construction_kind(d, c, s) == 'grafted' else reg, d=d, c=c, side=s, cand=first)
            v.put('four_interface_eval', {'d': d, 'c': c, 'side': s, 'cand': first}, row,
                  input_digests={pv.input_name('four_reservation', {'d': d}): v.digest_of('four_reservation', {'d': d})})
    get = lambda st_: (lambda c, s, cd: st_.get('four_interface_eval', {'d': d, 'c': c, 'side': s, 'cand': cd}))
    v = view()
    sel = fsm.select_layout(d, get(v))
    out, rep = {}, {'selection': {k: sel.get(k) for k in ('status', 'layout', 'candidates_per_side')}}
    out['selected'] = sel['status'] == 'selected'
    if sel['status'] == 'selected':
        consumed = {pv.input_name('four_interface_eval', {'d': d, 'c': c, 'side': s, 'cand': cd}):
                    v.digest_of('four_interface_eval', {'d': d, 'c': c, 'side': s, 'cand': cd}) for c, s, cd in sel['consumed']}
        consumed[pv.input_name('four_reservation', {'d': d})] = v.digest_of('four_reservation', {'d': d})
        v.put('four_layout', {'d': d}, sel, input_digests=consumed)
        lay_dg = v.digest_of('four_layout', {'d': d})
        ekey = {'d': d, 'c': 0, 'side': 'N', 'cand': sel['layout']['N']}
        ev = v.get('four_interface_eval', ekey)
        fin = dict(ev, layout={'cand': sel['layout']['N']}, layout_digest=lay_dg,
                   final_context_reverification=fsm.final_context_reverification(ev, sel['layout'], d=d))
        v.put('four_interface', {'d': d, 'c': 0, 'side': 'N'}, fin,
              input_digests={pv.input_name('four_layout', {'d': d}): lay_dg, pv.input_name('four_interface_eval', ekey): v.digest_of('four_interface_eval', ekey)})
        # (1) a later-order evaluation leaves (4) and (5)
        v.put('four_interface_eval', {'d': d, 'c': 0, 'side': 'N', 'cand': fsm.CANDIDATES[1]}, dict(reg, d=d, c=0, side='N', cand=fsm.CANDIDATES[1]),
              input_digests={})
        v2 = view()
        sel2 = fsm.select_layout(d, get(v2))
        out['later_eval_keeps_layout'] = json.dumps(sel2, sort_keys=True, default=str) == json.dumps(sel, sort_keys=True, default=str) \
            and v2.digest_of('four_layout', {'d': d}) == lay_dg and v2.get('four_interface', {'d': d, 'c': 0, 'side': 'N'}) is not None
        # (2) an evaluation is never a four_interface row
        out['eval_not_four_interface'] = all(k.get('cand') is None for k, _ in v2.payloads('four_interface')) and len(v2.payloads('four_interface')) == 1
        # (3) RecordConflict on the same identity with another payload
        try:
            v2.put('four_interface_eval', {'d': d, 'c': 0, 'side': 'N', 'cand': fsm.CANDIDATES[1]}, {'other': 1}, input_digests={})
            out['record_conflict'] = False
        except pv.RecordConflict:
            out['record_conflict'] = True
        # (4) a (5) naming an unrequested layout; (5) another d's layout
        out['unrequested_layout_rejected'] = any('another four_layout' in x for x in fsm.layout_problems(dict(fin, layout_digest='bogus'), v2))
        v2.put('four_layout', {'d': 5}, {'status': 'exhausted'}, input_digests={})
        out['other_d_layout_rejected'] = any('another four_layout' in x for x in
                                             fsm.layout_problems(dict(fin, layout_digest=v2.digest_of('four_layout', {'d': 5})), v2))
        # (8) the readers return exactly the (5) rows
        probs8, rep8 = _four_status.required('four_interface', 'case', '_four_interface', 'interface_problems', store=view())
        out['readers_see_only_final'] = rep8['n_present'] == 1 and list(rep8['records']) == ['d3 c0 sideN']
        st8 = _artifacts.status(view())['stage_status']['R3_four_interface']
        out['artifacts_status_counts_final'] = st8['n_records'] == 1
        # (6) a forged second layout: both unresolved, the readers report the row missing
        v3 = view()
        forged_inputs = {k: x for k, x in consumed.items() if not k.startswith('four_reservation')}      # another identity, still current
        v3.put('four_layout', {'d': d}, dict(sel, forged=True), input_digests=forged_inputs)
        v4 = view()
        out['forged_layout_unresolved'] = v4.digest_of('four_layout', {'d': d}) is None and v4.get('four_interface', {'d': d, 'c': 0, 'side': 'N'}) is None
        _, rep6 = _four_status.required('four_interface', 'case', '_four_interface', 'interface_problems', store=v4)
        out['forged_layout_readers_missing'] = rep6['n_present'] == 0 and _artifacts.status(v4)['stage_status']['R3_four_interface']['n_records'] == 0
        # (9) a changed kind fingerprint makes the old records non-current
        v9 = pv.View(pv.V2Store(tmp_path / 'v2', fingerprints={'*': 'f2'}))
        out['changed_source_non_current'] = v9.get('four_layout', {'d': 5}) is None and v9.get('four_interface', {'d': d, 'c': 0, 'side': 'N'}) is None
    # (7) a missing evaluation blocks the selection
    st7 = pv.View(pv.V2Store(tmp_path / 'v2b', fingerprints={'*': 'f1'}))
    out['missing_eval_blocks'] = fsm.select_layout(d, get(st7))['status'] == 'blocked'
    # plan-33 rev 10 A4: a footprint not bound to its four current corners is refused by the readers of the layout
    from cultiv._outer import _store
    for c in range(4):
        st7.put('four_patch', {'d': d, 'c': c}, {'c': c}, input_digests={})
    st7.put('four_patch', {'d': d, 'footprint': 'common'}, {'selected': '0/0'}, input_digests={})
    out['footprint_without_parents_refused'] = bool(_store.footprint_parent_problems(pv.View(st7.store), d)) and \
        any('footprint' in x for x in fsm.layout_problems({'d': d, 'side': 'N', 'layout_digest': 'x', 'layout': {'cand': 'g1o0kA'}},
                                                           pv.View(st7.store)))
    rep['checks'] = out
    probs = [f'store contract {k} fails' for k, v_ in out.items() if not v_]
    _metrics.record('outer_artifact_verify_mismatch_count', 'layout_store_contract', probs, rep)


def test_gext_tuple_reconstruction():
    """plan-24 R11 / negatives: a G_ext member tuple (mode, E1 solution, sigma) of the d3 c0 grafted side rebuilds M,
    its structural certificate and its round-circuit digest byte for byte; a tampered tuple (a different E1 solution or
    a changed mode) does not reproduce them."""
    from cultiv._construction import _surface_finish as sf
    from cultiv._outer import _four_geometry as fg
    probs, rep = [], {}
    s_act = sf.actual_input_code(3, 0)
    side = fg.grafted_side(s_act)
    gp = fg.candidate_patch(3, 0, 0, 0)
    bn = fi.neighbour_bases(3)['beta_N'][side]
    bc = fg.boundary_classification(gp['code'])[side]
    ba = bc['beta'] != bn
    p1 = fi.hadamard(gp['code'], 'P^H') if ba else gp['code']
    found = None
    for mode in fi.gext_modes(3, 0, gp['code'], bn, side):
        delta, lateral, e3, gap, off, ncol, band = mode
        sg = -1 if side in ('S', 'W') else 1
        ax = 1 if side in ('N', 'S') else 0
        n_edge = int(bc['edge'] + sg * (int(bc['max_protrusion']) + 1)) + sg * gap
        n = fi.neighbour_at(side, bn, n_edge, (0 + off, 14 + off), ncol)
        if n is None:
            continue
        r = fg.gext_construct(3, 0, p1, n, side, gap, dict(band), delta=delta, lateral=lateral, e3=e3)
        if r.get('status') == 'enumerated' and r.get('members') and not r['fixed_noncommuting']['count']:
            found = (mode, r['members'], n)
            break
    if found is None:
        probs.append('no G_ext mode with an E1 solution for d3 c0 (tuple reconstruction not exercised)')
    else:
        mode, members, n = found
        mem = members[0]
        gpl = {'code': mem['code'], 'extension': fi._compose(gp['extension'], mem['extension'], ba), 'h_frame': ba}
        digest = fg.realisation(3, 0, gpl)['digest']
        tup = {'mode': [list(x) if isinstance(x, tuple) else x for x in mode[:6]] + [[list(b) for b in mode[6]]],
               'solution': [[i, [list(q) for q in qs]] for i, qs in mem['solution']], 'sigma': None}
        tup['mode'] = list(mode[:6]) + [[list(b) for b in mode[6]]]
        rb = fi.gext_reconstruct(3, 0, gp['code'], bn, side, tup, prior=gp['extension'])
        ok = rb['ok'] and rb['structure'] == mem['structure'] and rb['digest'] == digest
        rep['reconstruction'] = {'mode': list(mode[:6]), 'n_members': len(members), 'reproduced': ok}
        if not ok:
            probs.append(f'tuple reconstruction differs: {rb.get("reason")}')
        bad = dict(tup, solution=tup['solution'][:-1] + [[tup['solution'][-1][0], [[99, 99]]]])
        rb2 = fi.gext_reconstruct(3, 0, gp['code'], bn, side, bad, prior=gp['extension'])
        rep['tampered_solution_rejected'] = not rb2['ok'] or rb2['digest'] != digest
        if not rep['tampered_solution_rejected']:
            probs.append('a tampered E1 solution reproduced the stored member')
        bad_mode = dict(tup, mode=[tup['mode'][0], tup['mode'][1], tup['mode'][2], tup['mode'][3], tup['mode'][4] + 1, tup['mode'][5], tup['mode'][6]])
        rb3 = fi.gext_reconstruct(3, 0, gp['code'], bn, side, bad_mode, prior=gp['extension'])
        rep['tampered_mode_rejected'] = not rb3['ok'] or rb3['digest'] != digest or rb3['structure'] != mem['structure']
        if not rep['tampered_mode_rejected']:
            probs.append('a tampered mode reproduced the stored member')
    _metrics.record('four_interface_negative_control_miss_count', 'gext_tuple_reconstruction', probs, rep)


def test_gext_checkpoint_resume(tmp_path):
    """Review F36: the G_ext progress is saved atomically after every mode under a writer lock; a second call with the
    same key resumes after the last finished mode with every tally restored; a corrupt checkpoint is ignored (fresh
    start); a held lock refuses a concurrent writer."""
    from cultiv._construction import _surface_finish as sf
    from cultiv._outer import _four_geometry as fg
    from cultiv._outer import _store
    probs, rep = [], {}
    side = fg.grafted_side(sf.actual_input_code(3, 0))
    gp = fg.candidate_patch(3, 0, 0, 0)
    bn = fi.neighbour_bases(3)['beta_N'][side]
    modes = fi.gext_modes(3, 0, gp['code'], bn, side)[:3]
    kw = dict(prior=gp['extension'], instrument=False, window=False, modes=modes, member_budget=50, checkpoint_dir=tmp_path)
    r1 = fi.gext_case(3, 0, gp['code'], bn, side, **kw)
    r2 = fi.gext_case(3, 0, gp['code'], bn, side, **kw)
    rep['first'] = {k: r1.get(k) for k in ('status', 'construction', 'resumed_from')}
    rep['second'] = {k: r2.get(k) for k in ('status', 'construction', 'resumed_from')}
    if r1['status'] == 'evaluated':
        rep['note'] = 'adopted within the first modes (resume of a finished search not exercised)'
    elif (r2.get('resumed_from') or {}).get('mode') != len(modes) or r2['construction'] != r1['construction'] or r2['status'] != r1['status']:
        probs.append('second call did not resume from the stored progress with identical tallies')
    files = sorted(tmp_path.glob('gext-*.json'))
    rep['n_checkpoints'] = len(files)
    if files:
        files[0].write_text('{"key": {}, "state": {}, "state_sha256": "0"}\n')
        r3 = fi.gext_case(3, 0, gp['code'], bn, side, **kw)
        rep['corrupt_ignored'] = r3.get('resumed_from') is None
        if not rep['corrupt_ignored']:
            probs.append('a corrupt checkpoint was resumed')
    key = fi._ckpt_key(3, 0, gp['code'], bn, side, gp['extension'], modes)
    try:
        with _store.writer_lock(f'gext-{_store.sha(key)[:20]}', tmp_path):
            fi.gext_case(3, 0, gp['code'], bn, side, **kw)
        rep['lock_refused'] = False
        probs.append('a held writer lock did not refuse a concurrent G_ext writer')
    except _store.LockHeld:
        rep['lock_refused'] = True
    # plan-28 D4: a node-budget stop inside a mode's class stream is saved (stage 'classes', stream state) and resumed;
    # the E1 manifests are stored content-addressed and the result equals the uninterrupted search
    dd = tmp_path / 'inner'
    bc = fg.boundary_classification(gp['code'])[side]
    p1 = fi.hadamard(gp['code'], 'P^H') if bc['beta'] != bn else gp['code']
    allm = fi.gext_modes(3, 0, gp['code'], bn, side)
    modes_c = []
    for mode in allm[455:]:                              # modes whose class domain has more than one class
        n_, r_ = fi._mode_build(3, 0, side, bn, bc, p1, mode)
        if r_ is not None and r_.get('class_stream') is not None and r_['n_classes'] > 1:
            modes_c.append(mode)
        if len(modes_c) == 3:
            break
    kw2 = dict(kw, checkpoint_dir=dd, modes=modes_c)
    key = fi._ckpt_key(3, 0, gp['code'], bn, side, gp['extension'], modes_c)
    ref = fi.gext_case(3, 0, gp['code'], bn, side, **dict(kw2, checkpoint_dir=None))
    first = fi.gext_case(3, 0, gp['code'], bn, side, class_budget=1, **kw2)
    st = fi.ckpt_load(dd, key) or {}
    whole = fi.gext_case(3, 0, gp['code'], bn, side, class_budget=25, until_done=True, **kw2)
    pick = lambda r: (r['status'], r['construction'], r.get('mode_reason'), [m['digest'] for m in r.get('e1_manifests') or []])
    rep['inner'] = {'first_budget_stop': first.get('budget_stop'), 'saved_stage': (st.get('pos') or {}).get('stage'),
                    'units': whole.get('units'), 'equal': pick(whole) == pick(ref), 'e1_files': len(list((dd / 'e1').glob('*.json')))}
    if not first.get('budget_stop') or (st.get('pos') or {}).get('stage') != 'classes':
        probs.append('a one-node budget did not stop inside a mode with the stream state saved')
    if pick(whole) != pick(ref):
        probs.append('the search resumed unit by unit inside modes differs from the uninterrupted search')
    if ref.get('e1_manifests') and not rep['inner']['e1_files']:
        probs.append('E1 manifests not stored under the checkpoint directory')
    # the durable review cache: a finished review is not recomputed; a corrupt entry is recomputed; another key misses
    calls_ = []
    rc_dir = tmp_path / 'review'
    comp = lambda: calls_.append(1) or {'status': 'pass', 'n': len(calls_)}
    a = fi.review_cached('review', {'row': 'x'}, comp, directory=rc_dir)
    b = fi.review_cached('review', {'row': 'x'}, comp, directory=rc_dir)
    fi.review_cached('review', {'row': 'y'}, comp, directory=rc_dir)
    for f_ in rc_dir.glob('review-*.json'):
        if '"x"' in f_.read_text():
            f_.write_text('{"key": {}, "value": {}, "value_sha256": "0"}\n')
    c_ = fi.review_cached('review', {'row': 'x'}, comp, directory=rc_dir)
    rep['review_cache'] = {'calls': len(calls_), 'reused': a == b, 'recomputed_after_corruption': c_['n'] == 3}
    if not (a == b and len(calls_) == 3 and c_['n'] == 3):
        probs.append(f'review cache: {rep["review_cache"]}')
    # code-review F39: the external evidence a cached review read (E1 manifest files) deleted, altered or replaced
    # after the cache entry was written -> the review is recomputed (it re-verifies the manifests), never reused
    ev_dir = tmp_path / 'e1ev'
    ev_dir.mkdir()
    ev = ev_dir / 'aaaa.json'
    ev.write_text('{"digest": "aaaa", "intervals": []}\n')
    ev_calls = []
    comp2 = lambda: ev_calls.append(1) or {'n': len(ev_calls)}
    k2 = {'row': 'z'}
    base_ = fi.review_cached('review', k2, comp2, directory=rc_dir, evidence=[ev])
    same_ = fi.review_cached('review', k2, comp2, directory=rc_dir, evidence=[ev])
    ev_res = {'reused_while_unchanged': same_ == base_}
    ev.unlink()
    ev_res['recomputed_after_delete'] = fi.review_cached('review', k2, comp2, directory=rc_dir, evidence=[ev])['n'] != base_['n']
    ev.write_text('{"digest": "aaaa", "intervals": [{"t": "pruned"}]}\n')
    ev_res['recomputed_after_alter'] = fi.review_cached('review', k2, comp2, directory=rc_dir, evidence=[ev])['n'] > 2
    ev.write_text('{"digest": "bbbb", "intervals": []}\n')
    ev_res['recomputed_after_replace'] = fi.review_cached('review', k2, comp2, directory=rc_dir, evidence=[ev])['n'] > 3
    rep['review_cache_evidence'] = dict(ev_res, calls=len(ev_calls))
    probs += [f'review cache evidence: {k} fails' for k, v in ev_res.items() if not v]
    _metrics.record('four_interface_negative_control_miss_count', 'gext_checkpoint_resume', probs, rep)


def test_gext_v7_coverage():
    """plan-28 D1.  (1) Real d3 (c0 grafted side, theta 0, every mode): V7 has one entry per reason category of
    the mode table ('invalid' split by sub-reason), every entry has a definite status (agree / mismatch / not_evaluated /
    trivial / not_applicable) and the V7 status follows ``v7_status``.  (2) The three plan-27 d5 V7 records whose
    comparison was skipped (more than 4096 unreduced solutions; c0/W mode 6, c1/N mode 11, c2/N mode 0, all classes_a_fail,
    stored as agree None and counted as pass by the old code) become 'incomplete' and the side gate refuses a verified
    failure."""
    from cultiv._construction import _surface_finish as sf
    from cultiv._outer import _four_geometry as fg
    probs, rep = [], {}
    side = fg.grafted_side(sf.actual_input_code(3, 0))
    gp, bn, bc, p1 = fi._side_context(3, 0, side)
    modes = fi.gext_modes(3, 0, gp['code'], bn, side)
    row = fi.gext_case(3, 0, gp['code'], bn, side, prior=gp['extension'], instrument=False, window=False, modes=modes)
    if len(set(fi.v7_category(x) for x in row['mode_reason'])) < 3:
        probs.append('fewer than three reason categories on the real side (V7 category coverage weakly exercised)')
    reasons = row['mode_reason']
    v7 = fi.v7_review(3, 0, side, reasons, modes, bn, bc, p1)
    req = sorted({fi.v7_category(x) for x in reasons})
    rep['d3'] = {'required': req, 'categories': {k: v.get('status') for k, v in v7['categories'].items()}, 'status': v7['status'],
                 'mode_reason_counts': row.get('mode_reason_counts')}
    if sorted(v7['categories']) != req:
        probs.append(f'V7 categories {sorted(v7["categories"])} differ from the reason categories {req}')
    bad = [k for k, v in v7['categories'].items() if v.get('status') not in ('agree', 'mismatch', 'not_evaluated', 'trivial', 'not_applicable')]
    if bad:
        probs.append(f'V7 categories without a definite status: {bad}')
    if v7['status'] != fi.v7_status(v7['categories'], req)['status']:
        probs.append('V7 status does not follow v7_status')
    if v7['status'] == 'pass' and any(v.get('status') == 'not_evaluated' for v in v7['categories'].values()):
        probs.append('V7 pass with a not_evaluated category')
    # (2) the plan-27 d5 records (inline fixture: the stored entries of gext_review_d5.json, db2d3f8cd5.../ab53efa0c4...)
    old = {'c0/W': {'reason': 'classes_a_fail', 'mode_index': 6, 'unreduced': 'more than 4096 solutions (skipped)', 'agree': None},
           'c1/N': {'reason': 'classes_a_fail', 'mode_index': 11, 'unreduced': 'more than 4096 solutions (skipped)', 'agree': None},
           'c2/N': {'reason': 'classes_a_fail', 'mode_index': 0, 'unreduced': 'more than 4096 solutions (skipped)', 'agree': None}}
    out = {}
    for k, e in old.items():
        old_status = 'defect' if int(e['agree'] is False) else 'pass'             # the plan-27 rule
        cats = {'fixed_noncommuting': {'status': 'agree'}, e['reason']: {'status': 'not_evaluated', 'skipped': [e['mode_index']]}}
        req_ = sorted(cats)
        st = fi.v7_status(cats, req_)
        items = {'V2': {'status': 'pass'}, 'V3': {'status': 'pass'}, 'V5': {'status': 'family_limit'}, 'V6': {'status': 'pass'},
                 'V7': dict(st, categories=cats), 'V8': {'status': 'pass'}, 'E1': {'status': 'pass'}}
        rs = ['fixed_noncommuting', e['reason']]
        items['V4'] = fi.v4_reason_table(rs, items, 2)
        vd = fi.review_verdict({'status': 'finite_family_failure', 'mode_reason': rs, 'construction': {}}, items, 2)
        out[k] = {'old_rule': old_status, 'new_v7': st['status'], 'verdict': vd['status']}
        if st['status'] != 'incomplete':
            probs.append(f'd5 {k}: skipped comparison gives V7 {st["status"]} (want incomplete)')
        if vd['status'] == 'verified_family_failure':
            probs.append(f'd5 {k}: a verified failure with a skipped V7 comparison')
    rep['d5_plan27_records'] = out
    _metrics.record('four_gext_verdict_review_mismatch_count', 'gext_v7_coverage', probs, rep)


def test_side_verdict_aggregation():
    """plan-28 D5 / F4 (pure ``side_verdict``): a padding_unresolved candidate -> unresolved even when every evaluated patch
    is verified; an unverified / unevaluated / review-less patch -> unverified_failure; a retry-limit padding ->
    unverified; an earlier unresolved patch and a later adopted one -> accepted_candidate_on_patch (judged by its own
    evidence) with minimality undetermined and no family failure; all earlier decisive -> minimality established;
    every patch decided -> verified_family_failure of the listed set."""
    probs, rep = [], {}
    V = lambda v: {'state': 'evaluated', 'verdict': v}
    cases = {
        'padding_unresolved': ([('0/0', V('verified_family_failure')), ('0/1', {'state': 'padding_unresolved'})], 'unresolved', None),
        'patch_unresolved': ([('0/0', V('unresolved')), ('1/0', V('verified_family_failure'))], 'unresolved', None),
        'unverified_patch': ([('0/0', V('unverified_failure')), ('1/0', V('verified_family_failure'))], 'unverified_failure', None),
        'review_missing': ([('0/0', {'state': 'evaluated'}), ('1/0', V('verified_family_failure'))], 'unverified_failure', None),
        'not_evaluated': ([('0/0', V('verified_family_failure')), ('1/0', {'state': 'not_evaluated'})], 'unverified_failure', None),
        'retry_limit': ([('0/0', V('verified_family_failure')), ('0/1', {'state': 'padding_unverified'})], 'unverified_failure', None),
        'accepted_after_open': ([('0/0', V('unresolved')), ('1/0', V('accepted'))], 'accepted_candidate_on_patch', 'undetermined'),
        'accepted_after_decisive': ([('0/0', V('verified_family_failure')), ('0/1', {'state': 'construction_rejected'}),
                                     ('1/0', V('accepted'))], 'accepted_candidate_on_patch', 'established'),
        'all_decided': ([('0/0', V('verified_family_failure')), ('0/1', {'state': 'padding_family_failure'}),
                         ('1/0', {'state': 'construction_rejected'})], 'verified_family_failure', None),
    }
    for k, (patches, want, mini) in cases.items():
        r = fi.side_verdict(patches)
        rep[k] = r
        if r['status'] != want:
            probs.append(f'{k}: {r["status"]} (want {want})')
        if mini is not None and r.get('minimality') != mini:
            probs.append(f'{k}: minimality {r.get("minimality")} (want {mini})')
        if want != 'verified_family_failure' and r.get('family_failure_claim'):
            probs.append(f'{k}: family failure claimed')
    if fi.side_verdict(cases['accepted_after_open'][0]).get('patch') != '1/0':
        probs.append('the adopted construction on the later patch is not the one reported for certification')
    _metrics.record('four_gext_verdict_review_mismatch_count', 'side_verdict_aggregation', probs, rep)


def test_gext_review_archive_fixture(tmp_path):
    """plan-28 F3: ``archive_review_outputs`` keeps the bytes (name-sha256 copy, sha256 verified), writes one append-only
    index entry per (name, sha256) marked non_current, keeps an identical archive, refuses a colliding one with different
    bytes, and a regenerated output leaves the earlier archive byte-identical; ``archive_problems`` detects a tampered
    archive."""
    import hashlib
    probs, rep = [], {}
    docs, ad = tmp_path / 'docs', tmp_path / 'archive'
    docs.mkdir()
    f = docs / 'gext_review_d3.json'
    v1 = json.dumps({'inputs': {'source_fingerprint': 'aa' * 32}, 'x': 1}).encode()
    f.write_bytes(v1)
    a1 = fi.archive_review_outputs([f], archive_dir=ad)
    h1 = hashlib.sha256(v1).hexdigest()
    arch1 = ad / f'gext_review_d3.json-{h1[:16]}'
    idx = json.loads((ad / 'index.json').read_text())['entries']
    checks = {'bytes_preserved': arch1.exists() and arch1.read_bytes() == v1,
              'index_entry': len(idx) == 1 and idx[0]['sha256'] == h1 and idx[0]['non_current'] and idx[0]['source_fingerprint'] == 'aa' * 32
              and '+09:00' in idx[0]['archived_at_kst']}
    fi.archive_review_outputs([f], archive_dir=ad)
    checks['idempotent'] = len(json.loads((ad / 'index.json').read_text())['entries']) == 1
    v2 = json.dumps({'inputs': {'source_fingerprint': 'bb' * 32}, 'x': 2}).encode()
    f.write_bytes(v2)
    fi.archive_review_outputs([f], archive_dir=ad)
    idx2 = json.loads((ad / 'index.json').read_text())['entries']
    checks['regenerated_keeps_old'] = arch1.read_bytes() == v1 and len(idx2) == 2 and idx2[0] == idx[0]
    arch2 = ad / f'gext_review_d3.json-{hashlib.sha256(v2).hexdigest()[:16]}'
    arch2.write_bytes(b'different')
    try:
        fi.archive_review_outputs([f], archive_dir=ad)
        checks['collision_refused'] = False
    except RuntimeError:
        checks['collision_refused'] = True
    checks['tamper_detected'] = bool(fi.archive_problems(ad))
    arch2.write_bytes(v2)
    checks['clean_after_restore'] = not fi.archive_problems(ad)
    rep = {'checks': checks, 'first': a1}
    probs += [f'archive: {k} fails' for k, v in checks.items() if not v]
    _metrics.record('outer_baseline_preservation_mismatch_count', 'gext_review_archive_fixture', probs, rep)


def test_gext_v1_regular_d3():
    """plan-26 V1 (constructor positive control): on each of the six regular d3 sides of c0 / c1, G_ext gives a member
    with k = 1, commuting tiles and the structural certificate, and a member with the native seam's group."""
    from cultiv._construction import _surface_finish as sf
    from cultiv._outer import _four_geometry as fg
    probs, rep = [], {}
    for c in (0, 1):
        g = fg.grafted_side(sf.actual_input_code(3, c))
        for s in fi.SIDES:
            if s == g:
                continue
            r = fi.v1_regular(3, c, s)
            rep[f'c{c}/{s}'] = r
            if r['status'] != 'pass':
                probs.append(f'V1 d3 c{c} {s}: {r["status"]} (positive {bool(r["positive_member"])}, native group {bool(r["native_group_member"])})')
    _metrics.record('four_grafted_side_construction_mismatch_count', 'gext_v1_regular_d3', probs, rep)


def test_gext_v1_s_side_diagnostic():
    """Recorded diagnostic of the V1 S-side defect: the first modes of d3 c0 S -- the fixed-set pairs, G_ext's band
    tiles and the P tiles near the edge, against the native seam's removed P tiles and band tiles."""
    probs, rep = [], {}
    try:
        rep['d3c0S'] = fi.v1_regular(3, 0, 'S', max_modes=2)
    except Exception as ex:                              # a tool failure is counted, never hidden
        probs.append(f'{type(ex).__name__}: {str(ex)[:200]}')
    _metrics.record('four_grafted_side_construction_mismatch_count', 'gext_v1_s_side_diagnostic', probs, rep)


def test_neighbour_at_orientation():
    """plan-26 V1 defect regression: for every side and both colourings / bases, the neighbour built by
    ``neighbour_at`` has its facing data row exactly at the requested outward coordinate and over exactly the requested
    physical lateral range (the S / E lateral axis is reversed in the top frame)."""
    probs, rep = [], {}
    for side in fi.SIDES:
        ax = 1 if side in ('N', 'S') else 0
        sg = {'N': 1, 'S': -1, 'E': 1, 'W': -1}[side]
        facing = 16 if sg > 0 else -2
        for basis in 'XZ':
            for col in 'AB':
                for lat in ((0, 14), (-1, 13), (1, 15)):
                    n = fi.neighbour_at(side, basis, facing, lat, col)
                    if n is None:
                        continue
                    row = sorted(int(q[1 - ax]) for q in n.data if q[ax] == facing)
                    beyond = all((q[ax] - facing) * sg >= 0 for q in n.data)
                    ok = row == list(range(lat[0], lat[1] + 1)) and beyond
                    rep[f'{side}/{basis}/{col}/{lat}'] = ok
                    if not ok:
                        probs.append(f'{side} {basis} {col} {lat}: facing row {row[:3]}..{row[-3:]} (beyond {beyond})')
    if not rep:
        probs.append('no neighbour built')
    _metrics.record('four_interface_negative_control_miss_count', 'neighbour_at_orientation', probs, rep)


def test_gext_review_smoke():
    """plan-26 S3d on real sides (smoke; the full review is the generator node ``test_gext_review_d3``): V1 on the
    regular side d3 c0 N, and V2-V8 with the verdict on d3 c3 S (no class: V4 not_applicable with its reason
    table).  Recorded; tool failures are problems."""
    from cultiv._construction import _surface_finish as sf
    from cultiv._outer import _four_geometry as fg
    probs, rep = [], {}
    try:
        rep['v1_d3c0N'] = fi.v1_regular(3, 0, 'N')
        side = fg.grafted_side(sf.actual_input_code(3, 3))
        gp, bn, bc, p1 = fi._side_context(3, 3, side)
        row = fi.gext_case(3, 3, gp['code'], bn, side, prior=gp['extension'], instrument=False, window=False)
        rep['d3c3'] = {'row': {k: row.get(k) for k in ('status', 'construction', 'mode_reason_counts', 'v4_target')},
                       'review': fi.gext_review(3, 3, side, row)}
    except Exception as ex:                              # a tool failure is counted, never hidden
        import traceback
        where = traceback.extract_tb(ex.__traceback__)[-3:]
        probs.append(f'{type(ex).__name__}: {str(ex)[:200]} at {[(f.name, f.lineno) for f in where]}')
    _metrics.record('four_grafted_side_construction_mismatch_count', 'gext_review_smoke', probs, rep)


def test_gext_call_graph(monkeypatch):
    """Review F37 / plan-26 S3c, plan-33 S5 (entry switch): the call relations are asserted at run time.
    ``case_payload``, ``seam_case`` and ``representative`` route the grafted side to TCMS (``_four_seam.tcms_case``,
    ``grafted_seam_case(method='tcms')``) and never to ``gext_case`` (historical only, reachable by
    ``method='gext'``); ``case_entry`` goes to the layout-based final row (``_four_seam.final_entry``); the padding
    candidates (``corner_candidate``, ``grafted_candidate``) realise their round through ``realise`` (greedy first,
    then the complete search).  The expensive callees are replaced by recorders (stubs) only to observe the call."""
    from cultiv._construction import _surface_finish as sf
    from cultiv._outer import _four_geometry as fg
    from cultiv._outer import _four_seam as fsm
    probs, rep = [], {}
    calls = {'gext_case': [], 'tcms_case': [], 'final_entry': [], 'realise': []}

    def fake_gext(d, c, p0, beta_n, side, **kw):
        calls['gext_case'].append((d, c, side))
        return {'d': d, 'c': c, 'side': side, 'grafted': True, 'family': 'G_ext', 'status': 'gext_stub'}

    def fake_tcms(d, c, side, cand, **kw):
        calls['tcms_case'].append((d, c, side, cand))
        return {'d': d, 'c': c, 'side': side, 'grafted': True, 'family': 'TCMS', 'status': 'stub'}
    monkeypatch.setattr(fi, 'gext_case', fake_gext)
    monkeypatch.setattr(fsm, 'tcms_case', fake_tcms)
    monkeypatch.setattr(fsm, 'final_entry', lambda d, c, side: calls['final_entry'].append((d, c, side)) or {'status': 'stub'})
    side = fg.grafted_side(sf.actual_input_code(3, 0))
    gp = fg.candidate_patch(3, 0, 0, 0)
    bn = fi.neighbour_bases(3)['beta_N'][side]
    out = {}
    out['case_payload'] = fi.case_payload(3, 0, side, {s: 0 for s in fi.SIDES}, 0, window=False).get('status') == 'stub'
    out['seam_case'] = fi.seam_case(gp['code'], 3, 0, side, bn, instrument=False, prior=gp['extension']).get('status') == 'stub'
    r = fi.representative(3, 0, {s: 0 for s in fi.SIDES}, instrument=False, window=False, sides=(side,))
    out['representative'] = ((r.get('cases') or {}).get(side) or {}).get('status') == 'stub'
    out['case_entry_final'] = fi.case_entry(3, 0, side).get('status') == 'stub' and len(calls['final_entry']) == 1
    out['tcms_calls'] = len(calls['tcms_case'])
    out['gext_not_called_by_default'] = not calls['gext_case']
    out['gext_historical_path'] = fi.grafted_seam_case(3, 0, gp['code'], bn, side=side, prior=gp['extension'], method='gext',
                                                       instrument=False).get('status') == 'gext_stub'
    out['gext_row_rejected_by_judge'] = any('historical' in x for x in fi.interface_problems(
        {'d': 3, 'c': 0, 'side': side, 'grafted': True, 'family': 'G_ext', 'status': 'evaluated', 'theta': {s: 0 for s in fi.SIDES}}))

    class _Seen(Exception):
        pass
    real_realise = fg.realise

    def spy_realise(d, c, g, **kw):
        calls['realise'].append((d, c))
        raise _Seen
    monkeypatch.setattr(fg, 'realise', spy_realise)
    for name, fn in (('corner_candidate', lambda: fg.corner_candidate(3, 0, 0, 0, with_window=False)),
                     ('grafted_candidate', lambda: fg.grafted_candidate(3, 0, fg.candidate_patch(3, 0, 0, 0), 1))):
        n0 = len(calls['realise'])
        try:
            fn()
        except _Seen:
            pass
        out[name] = len(calls['realise']) > n0
    monkeypatch.setattr(fg, 'realise', real_realise)
    rep['calls'] = out
    probs += [f'{k} does not route through its approved path' for k, v in out.items() if v is False]
    if out['tcms_calls'] < 3:
        probs.append(f'TCMS reached {out["tcms_calls"]} times (case_payload, seam_case, representative expected)')
    _metrics.record('four_interface_negative_control_miss_count', 'gext_call_graph', probs, rep)


def test_gext_case_d3():
    _gext_cases(3, (0, 1))


def test_gext_case_d5():
    _gext_cases(5, (0, 1))


def test_gext_candidates_d3c0():
    """S11 evidence: G_ext on the grafted side of d3 c0 for EVERY candidate patch (theta, theta_g) of the objective
    order (``candidate_keys``), not only theta 0: status, construction tallies and the k of the commuting classes."""
    from cultiv._construction import _surface_finish as sf
    from cultiv._outer import _four_geometry as fg
    probs, rep = [], {}
    side = fg.grafted_side(sf.actual_input_code(3, 0))
    bn = fi.neighbour_bases(3)['beta_N'][side]
    for th, tg in fg.candidate_keys():
        gp = fg.candidate_patch(3, 0, th, tg)
        if gp['status'] != 'constructed':
            rep[f'{th}/{tg}'] = {'patch': gp['status']}
            continue
        try:
            r = fi.gext_case(3, 0, gp['code'], bn, side, prior=gp['extension'], instrument=True, window=True)
        except Exception as ex:                          # a tool failure is counted, never hidden
            probs.append(f'{th}/{tg}: {type(ex).__name__}: {str(ex)[:200]}')
            continue
        rep[f'{th}/{tg}'] = {k: r.get(k) for k in ('status', 'construction', 'commuting_class_k', 'best_construction', 'reason')}
    _metrics.record('four_grafted_side_construction_mismatch_count', 'gext_candidates_d3c0', probs, rep)


def test_gext_case_d3_c23():
    _gext_cases(3, (2, 3))


def test_gext_case_d5_c23():
    _gext_cases(5, (2, 3))


def _gext_cases(d: int, corners) -> None:
    """plan-24 S2e: G_ext (E1 x E3 x E4 x E5 modes, complete realisation search, P1, instrument with merge window) for
    the grafted sides of c0 / c1 on the theta-0 patch.  Per case: status, mode / solution / member counts, E1 and
    K1-K3 rule totals; an adopted member must rebuild byte for byte from its tuple and pass ``case_ok``.  A
    finite_family_failure or unresolved status is recorded, never hidden and never an impossibility."""
    from cultiv._construction import _surface_finish as sf
    from cultiv._outer import _four_geometry as fg
    probs, rep = [], {}
    for c in corners:
        side = fg.grafted_side(sf.actual_input_code(d, c))
        gp = fg.candidate_patch(d, c, 0, 0)
        bn = fi.neighbour_bases(d)['beta_N'][side]
        try:
            r = fi.gext_case(d, c, gp['code'], bn, side, prior=gp['extension'], instrument=True, window=True)
        except Exception as ex:                          # a tool failure is counted, never hidden
            import traceback
            where = traceback.extract_tb(ex.__traceback__)[-3:]
            probs.append(f'd{d} c{c}: {type(ex).__name__}: {str(ex)[:200]} at {[(f.name, f.lineno) for f in where]}')
            continue
        out = {k: r.get(k) for k in ('status', 'map', 'construction', 'fixed_noncommuting', 'commuting_class_k', 'unsolvable_tiles', 'e1_rules', 'k_rules',
                                     'n_members', 'best_construction', 'mode_reason_counts', 'mode_reason', 'v4_target', 'budget_stop',
                                     'member_budget', 'class_budget', 'reason', 'mode', 'pi', 'p1', 'member_tuple', 'members_tried')}
        out['members'] = r.get('members') or []          # untruncated (plan-26 S3b)
        if r['status'] == 'evaluated':
            out['case_ok'] = fi.case_ok(r)
            rb = fi.gext_reconstruct(d, c, gp['code'], bn, side, r['member_tuple'], prior=gp['extension'])
            out['reconstructed'] = bool(rb['ok'] and rb['structure'] == r['grafted_structure'] and rb['digest'] == r['realisation']['digest'])
            out['instrument'] = {k: (r.get('instrument') or {}).get(k) for k in ('ok', 'window_all_pass', 'window')}
            if not out['case_ok']:
                probs.append(f'd{d} c{c}/{side}: adopted G_ext member fails case_ok')
            if not out['reconstructed']:
                probs.append(f'd{d} c{c}/{side}: adopted G_ext member does not rebuild from its tuple ({rb.get("reason")})')
        rep[f'd{d}c{c}/{side}'] = out
    _metrics.record('four_grafted_side_construction_mismatch_count', f'gext_case_d{d}_c{"".join(map(str, corners))}', probs, rep)


def test_grafted_seams_d3():
    _grafted_seams(3, (0, 1))


def test_grafted_seams_d5():
    """S5 preview of the same grafted-side seams on d5 c0 / c1."""
    _grafted_seams(5, (0, 1))


def _grafted_seams(d: int, corners) -> None:
    """plan-21 S4' (grafted side, no early exclusion): the grafted side seamed (a) directly on the theta-0 G_pad and
    (b) on the accepted theta_g = 1 grafted padding; every case is either evaluated (D1 / P1 / realisation /
    instrument) or a recorded finite-family failure with its family size and best member."""
    probs, rep = [], {}
    from cultiv._outer import _four_geometry as fg
    from cultiv._construction import _surface_finish as sf
    for c in corners:
        g = fg.grafted_side(sf.actual_input_code(d, c))
        for tag, kw in (('theta0', {}), ('grafted1', {'grafted': 1})):
            try:
                r = fi.representative(d, c, {s: 0 for s in fi.SIDES}, instrument=True, window=True, sides=(g,), **kw)
            except Exception as ex:                      # a tool failure is counted, never hidden
                import traceback
                where = traceback.extract_tb(ex.__traceback__)[-3:]
                probs.append(f'd{d} c{c} {tag}: {type(ex).__name__}: {str(ex)[:160]} at {[(f.name, f.lineno) for f in where]}')
                continue
            row = (r.get('cases') or {}).get(g, r)
            row.pop('tried', None)
            rep[f'd{d}c{c}/{g}/{tag}'] = row
    _metrics.record('four_interface_certificate_mismatch_count', f'grafted_seams_d{d}', probs, rep, assert_zero=False)
    assert not probs, probs[:4]


TARGETED = {0: [{'N': 1, 'S': 0, 'E': 1, 'W': 0}, {'N': 0, 'S': 1, 'E': 1, 'W': 0}, {'N': 2, 'S': 0, 'E': 2, 'W': 0}, {'N': 0, 'S': 2, 'E': 2, 'W': 0}],
            1: [{'N': 0, 'S': 1, 'E': 1, 'W': 0}, {'N': 0, 'S': 1, 'E': 0, 'W': 1}, {'N': 0, 'S': 2, 'E': 2, 'W': 0}, {'N': 0, 'S': 2, 'E': 0, 'W': 2}]}


def test_theta_vectors_targeted_d3():
    """Exploration (recorded): theta vectors with at most one padded lateral side per facing side (the one-end notch
    works, a two-end notch does not) for d3 c0 / c1 -- G_pad static distances and the seam D1 / P1 per side."""
    probs, rep = [], {}
    for c, vecs in TARGETED.items():
        small = [v for v in fi.theta_vectors(3, c) if max(v.values()) <= 1]          # every 0 / 1 vector too
        for th in small + [v for v in vecs if v not in small]:
            key = f'd3c{c}/' + ''.join(f'{s}{th[s]}' for s in fi.SIDES)
            try:
                rep[key] = fi.seam_family(3, c, th)
            except Exception as ex:                      # a tool failure is counted, never hidden
                import traceback
                where = traceback.extract_tb(ex.__traceback__)[-2:]
                probs.append(f'{key}: {type(ex).__name__}: {str(ex)[:160]} at {[(f.name, f.lineno) for f in where]}')
    _metrics.record('four_interface_certificate_mismatch_count', 'theta_vectors_targeted_d3', probs, rep)


def test_four_interface_toy():
    fx = fi.fixtures()
    pos = [f'native seam {k} failed' for k, v in fx['positives'].items() if not v]
    neg = [f'native seam negative {k} not detected' for k, v in fx['negatives'].items() if not v]
    _metrics.record('four_interface_certificate_mismatch_count', 'four_interface_toy', pos, {'positives': fx['positives'], 'rows': fx['rows']})
    _metrics.record('four_interface_negative_control_miss_count', 'four_interface_toy_negatives', neg, {'negatives': fx['negatives']})
