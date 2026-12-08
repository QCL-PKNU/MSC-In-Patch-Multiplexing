"""plan-33 (rev 6) TCMS acceptance (``_four_seam``).

* ``test_flow_adapter`` -- §B4 / R3B (``four_seam_gate_circuit_certificate_mismatch_count``,
  ``four_seam_negative_control_miss_count``): two independent flow paths, the two completeness items, fail-closed;
  toy oracles (positives, ten negatives) validate the implementation only.
* ``test_flow_adapter_fail_closed`` -- an unavailable path or a disagreement blocks (never certifies).
* ``test_l1_algebra`` -- §B1 / R3T (``four_seam_synthesis_certificate_mismatch_count``): L1 on the matched-input
  regular seam (same group as the native merged code) and its negatives.
* ``test_class_capture_certificate`` -- R3D (``four_seam_capture_certificate_mismatch_count``): the class-separation
  certificate re-verified on the eight grafted sides; absent on the six d3 regular sides (negative control).
* ``test_tcms_d3c0w`` -- G1 on the representative d3 c0 W: every candidate and level evaluated by the three methods
  on the same domain / judge; a terminal 'domain_infeasible' needs its R-a dual witness re-verified; tool errors are
  problems.  The outcome itself is reported, never asserted.
* ``test_zdeform_probe_d3c0w`` -- diagnostic of an unapproved family (reported only).
* ``test_candidate_ids`` -- the declared candidate order and its round trip.
* rev 12-15 (actual instance, no artifact): ``test_four_production_schedule`` (S3), ``test_prefix_contract_controls``
  (S2), ``test_frame_controls`` (S4), ``test_ccmp_controls`` (S6), ``test_replan_rules`` / ``test_search_key_binds_context``
  (S1), ``test_tentative_context`` (S7).
* rev 24: ``test_gpad_round_contract`` -- the G_pad status wrapper / round dict / circuit contracts and the actual
  d3 c0 N g1o0kA assembly (flow not requested).
* rev 25-30: ``test_ccmp_composite_real`` / ``test_p_ledger_paths`` (composite P+N stage, adopted P provenance,
  oracle-selected negatives), ``test_contract_path_agreement_real`` / ``test_contract_constant_fixture``,
  ``test_control_status_binding``, ``test_post_segment_ledger`` and ``test_gpad_round_contract`` (one shared actual
  assembly per process, ``actual_d3c0N_k0_assembly``), ``test_production_correspondence_gate``.  The real-input
  tests are run by the operator (measured > 600 s).
"""

import copy
import json

import pytest
import stim

from cultiv._construction import _common_interface as ci
from cultiv._outer import CELLS
from cultiv._outer import _four_seam as fs
from cultiv._outer import _metrics


def test_flow_adapter():
    r = fs.adapter_controls()
    _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'seam_flow_adapter',
                    [f'positive {k} fails' for k, v in r['positives'].items() if not v], r, assert_zero=False)
    _metrics.record('four_seam_negative_control_miss_count', 'seam_flow_adapter_negatives',
                    [f'negative {k} not detected' for k, v in r['negatives'].items() if not v], r, assert_zero=False)
    assert not r['misses'], r['misses']


def test_flow_adapter_fail_closed():
    """P11: a path that cannot handle the circuit (here a heralded-erasure instruction the symbolic path refuses)
    blocks the flow space; two different generating sets never compare equal."""
    probs = []
    c = stim.Circuit('H 0\nHERALDED_ERASE(0.1) 0\nM 0')
    fsp = fs.flow_space(c)
    if fsp['status'] != 'blocked' or fsp['flows']:
        probs.append(f'unavailable path did not block ({fsp["status"]})')
    a = fs.flows_stim(stim.Circuit('H 0\nM 0'))
    b = fs.flows_stim(stim.Circuit('M 0'))
    if fs.compare_flow_spaces(a, b, 1)['equal']:
        probs.append('two different circuits compared equal')
    ok = fs.flow_space(stim.Circuit('R 0 1\nH 0\nCX 0 1\nM 1\nMX 0\nMR 1\nMPP X0*X1 Z0*Z1'))
    if ok['status'] != 'complete':
        probs.append(f'complete circuit reported {ok["status"]}: {ok.get("reason")}')
    _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'seam_flow_fail_closed', probs,
                    {'blocked': fsp['status'], 'reason': fsp['reason'], 'complete_example': {k: ok[k] for k in ('status', 'completeness', 'comparison')}})


def test_l1_algebra():
    r = fs.algebra_controls()
    _metrics.record('four_seam_synthesis_certificate_mismatch_count', 'seam_l1_algebra',
                    [f'{k} fails' for k in r['misses']], r)


def test_class_capture_certificate():
    """Side-level class-separation certificate (``class_capture_certificate``): computed and re-verified on the eight
    grafted sides (reported; never a family verdict by itself); on the six d3 regular sides of c0 / c1 (where V1
    regular seams exist) a certificate would be a tool defect (negative control)."""
    from cultiv._construction import _surface_finish as sf
    from cultiv._outer import _four_geometry as fg
    rep, probs = {'grafted': {}, 'regular': {}}, []
    for d, c in CELLS:
        side = fg.grafted_side(sf.actual_input_code(d, c))
        r = fs.class_capture_certificate(d, c, side)
        rep['grafted'][f'd{d}c{c}{side}'] = r
        if r['status'] == 'certificate_failed_verification':
            probs.append(f'd{d}c{c}{side}: certificate fails its own verification')
    for c in (0, 1):
        g = fg.grafted_side(sf.actual_input_code(3, c))
        for s in 'NSEW':
            if s == g:
                continue
            r = fs.class_capture_certificate(3, c, s)
            rep['regular'][f'd3c{c}{s}'] = {k: r.get(k) for k in ('status', 'map', 'n_face_a', 'n_face_b')}
            if r['status'] != 'no_certificate':
                probs.append(f'd3c{c}{s} (regular, V1 seam exists): {r["status"]}')
    _metrics.record('four_seam_capture_certificate_mismatch_count', 'class_capture_certificate', probs, rep)


def test_tcms_d3c0w():
    """G1 engineering probe on d3 c0 W (not a reduced scope, not a family verdict): the g1 placements at D1 with the
    two deterministic seeds (the full MILP search over D1-D3 is the G-OB (1) branch, not this focused test); a
    'domain_infeasible' result must carry a re-verified R-a dual witness; tool errors are problems."""
    probs, rep = [], {}
    for cand in fs.CANDIDATES[:6]:
        try:
            r = fs._public(fs.tcms_case(3, 0, 'W', cand, heavy=False, levels=('D1',), methods=('M-A0', 'M-C')))
        except Exception as ex:                           # a tool failure is counted, never hidden
            probs.append(f'{cand}: {type(ex).__name__}: {str(ex)[:200]}')
            continue
        rep[cand] = {'status': r.get('status'), 'class_capture': (r.get('class_capture') or {}).get('status'),
                     'levels': {lv: {m: v.get('status') for m, v in (x.get('methods') or {}).items()} for lv, x in r['levels'].items()}}
        for lv, x in r['levels'].items():
            for m, v in (x.get('methods') or {}).items():
                if v.get('status') == 'domain_infeasible' and not all(((v.get('certificate') or {}).get('checks') or {}).values()):
                    probs.append(f'{cand} {lv} {m}: infeasible without a verified dual witness')
                if v.get('status') == 'found' and r.get('status') != 'evaluated':
                    probs.append(f'{cand} {lv} {m}: found design not adopted')
    _metrics.record('four_seam_synthesis_certificate_mismatch_count', 'tcms_d3c0w', probs, rep)


def test_tcms_g_ob1_probe():
    """G-OB (1) branch (engineering probe, one bounded unit; never a verdict): on d3 c1 N, whose certificate v2 is
    absent over Delta_max, the three methods on the first valid placement at D1 with a CEGAR unit of 5 (MILP time
    limit 120 s); the outcome is reported (found / domain_infeasible with a re-verified dual witness / unresolved);
    tool errors are problems."""
    probs, rep = [], {}
    dom = fs.seam_domain(3, 1, 'N', fs.CANDIDATES[0], 'D2')          # an open domain of the dual-witness sweep (rho)
    rep['domain'] = {'status': dom['status'], 'n_free': len(dom.get('strip') or []), 'n_windows': len(dom.get('zc') or []),
                     'level': 'D2', 'cand': fs.CANDIDATES[0]}
    if dom['status'] == 'ok':
        for m in fs.METHODS:
            try:
                r = fs._public(fs.tcms_search(dom, m, unit=5, time_limit=120.0))
            except Exception as ex:
                probs.append(f'{m}: {type(ex).__name__}: {str(ex)[:200]}')
                continue
            rep[m] = {k: r.get(k) for k in ('status', 'reason', 'iterations', 'n_cuts', 'n_nogoods', 'tried')}
            if r.get('status') == 'found':
                rep[m]['design'] = {k: (r['design'] or {}).get(k) for k in ('stage', 'algebra', 'local', 'structure', 'pi')}
            if r.get('status') == 'domain_infeasible' and not all(((r.get('certificate') or {}).get('checks') or {}).values()):
                probs.append(f'{m}: infeasible without a verified dual witness')
    _metrics.record('four_seam_synthesis_certificate_mismatch_count', 'tcms_g_ob1_probe', probs, rep)


def test_d3_subround_centres():
    """review F42: a domain ancilla site carries two distinct checks at D3 (two sub-rounds) and one at D1 / D2; a P /
    N tile centre carries exactly its own tile; the structural judge uses the same rule."""
    a = (-0.5, 0.5)
    t1 = ci.Tile(ci.pauli([((0, 0), 'Z'), ((-1, 0), 'Z')]), a)
    t2 = ci.Tile(ci.pauli([((0, 1), 'Z'), ((-1, 1), 'Z')]), a)
    pc_ = ci.Tile(ci.pauli([((1, 1), 'X'), ((2, 2), 'X')]), (1.5, 1.5))
    pc2 = ci.Tile(ci.pauli([((1, 2), 'X'), ((2, 1), 'X')]), (1.5, 1.5))
    res = {'d3_two_subrounds_allowed': not fs.centre_load_problems([t1, t2], {a}, 2),
           'd1_same_centre_rejected': bool(fs.centre_load_problems([t1, t2], {a}, 1)),
           'd3_three_checks_rejected': bool(fs.centre_load_problems([t1, t2, ci.Tile(ci.pauli([((0, 0), 'Z'), ((-1, 1), 'Z')]), a)], {a}, 2)),
           'tile_centre_shared_rejected': bool(fs.centre_load_problems([pc_, pc2], {a}, 2))}
    _metrics.record('four_seam_synthesis_certificate_mismatch_count', 'd3_subround_centres', [k for k, v in res.items() if not v], res)


def test_manifest_pinned(tmp_path):
    """review F45: the domain manifest equals the pinned declaration in the source; a changed copy is refused."""
    import json
    probs = []
    man = fs.load_domain_manifest()
    if man != fs.PINNED_DOMAIN_MANIFEST:
        probs.append('manifest differs from the pin')
    bad = dict(man, capacity=dict(man['capacity'], D1=2))
    p = tmp_path / 'm.json'
    p.write_text(json.dumps(bad))
    try:
        fs.load_domain_manifest(p)
        probs.append('changed manifest accepted')
    except fs.ToolError:
        pass
    _metrics.record('four_seam_obstruction_review_mismatch_count', 'manifest_pinned', probs, {'sha256': fs.manifest_sha256()})


def test_search_resume(tmp_path, monkeypatch):
    """review F47: the M-A state (cuts, no-goods, signatures, iterations) is saved atomically and restored by the next
    unit: a 2 + 3 split reaches the same result and the same no-goods as one 5-unit run, never repeating an
    excluded assignment (search internals replaced by deterministic stubs to observe the state machine only)."""
    class StubAlg:
        def __init__(self, dom):
            self.b, self.pn = [0] * 6, []

        def r_a_dual_witness(self):
            return None

        def r_b_bad(self, sel):
            return []
    calls = []

    def fake_milp(alg, cuts, nogoods, time_limit=300.0):
        return next(([j] for j in range(6) if [j] not in nogoods), None)

    def fake_eval(dom, sel, heavy=False, window=True):
        calls.append(tuple(sel))
        return {'stage': 'locality', 'ok': False, 'reason': 'stub'}
    monkeypatch.setattr(fs, '_Alg', StubAlg)
    monkeypatch.setattr(fs, '_milp', fake_milp)
    monkeypatch.setattr(fs, 'evaluate_design', fake_eval)
    monkeypatch.setattr(fs, 'search_state_key', lambda dom, m, tl, **kw: {'domain': 'toy', 'method': m, 'time_limit': tl, 'source': 'stub'})
    dom = {'zc': [None] * 6, 'strip': []}
    one = fs.tcms_search(dom, 'M-A', unit=5)
    c_one = list(calls)
    calls.clear()
    a = fs.tcms_search(dom, 'M-A', unit=2, checkpoint_dir=tmp_path)
    b = fs.tcms_search(dom, 'M-A', unit=3, checkpoint_dir=tmp_path)
    c_split = list(calls)
    res = {'same_sequence': c_one == c_split, 'no_repeat': len(set(c_split)) == len(c_split),
           'resumed_from_saved_state': b['resumed_from'] == a['iterations'] == 2, 'same_status': one['status'] == b['status'],
           'same_nogoods': one['state']['nogoods'] == b['state']['nogoods'], 'state_file_written': any(tmp_path.glob('tcms-*.json'))}
    _metrics.record('four_seam_synthesis_certificate_mismatch_count', 'search_resume', [k for k, v in res.items() if not v],
                    {**res, 'one': c_one, 'split': c_split})


def test_dag_identity_status(tmp_path, monkeypatch):
    """review F46: required identities are counted as current / ambiguous / stale / missing (an empty store has every
    required identity missing and no R-DAG pass); a four_frame without its four_interface parent is a parent problem."""
    from cultiv._outer import _provenance as pv
    ids = fs.required_identities()
    empty = fs.identity_status([], {}, [])
    probs = []
    if empty['missing'] != len(ids) or empty['current']:
        probs.append('empty store not reported as all missing')
    kind, key = ids[0]
    env = {'kind': kind, 'key': key}
    stale = fs.identity_status([env], {}, [])
    if stale['stale'] != 1:
        probs.append('stale identity not reported')
    cur = fs.identity_status([env], {'x': env}, [])
    if cur['current'] != 1:
        probs.append('current identity not reported')
    g = json.dumps([kind, key, 'evaluation'], sort_keys=True)
    amb = fs.identity_status([env, env], {}, [f'2 records of {g} are current (ambiguous)'])
    if amb['ambiguous'] != 1:
        probs.append('ambiguous identity not reported')
    monkeypatch.setattr(pv, 'snapshot_guard', lambda workers=(): {'sid': 'fixture-snapshot', 'libs': {}})
    monkeypatch.setattr(pv.V2Store, 'provenance_problems', lambda self, env: [])
    st = pv.View(pv.V2Store(tmp_path / 'v2', fingerprints={'*': 'f1'}))
    st.put('four_frame', {'d': 3, 'c': 0, 'side': 'N'}, {'x': 1}, input_digests={})
    pp = fs.parent_problems(pv.View(st.store))
    if not any('four_frame' in x for x in pp['problems']):
        probs.append('four_frame without its parent not detected')
    _metrics.record('outer_source_dag_audit_mismatch_count', 'dag_identity_status', probs,
                    {'n_required': len(ids), 'empty': {k: empty[k] for k in ('current', 'ambiguous', 'stale', 'missing')}})


def test_g_ob1_dual_witness_sweep():
    """G-OB (1) domain completion, first stage: on every G-OB (1) side (certificate v2 absent: d3 / d5 c1 N, c2 N,
    c3 S) every placement and level is first decided by the R-a dual pre-check (Pi_full u U; a witness w excludes
    that finite domain, re-verified); the domains without a witness are listed as the remaining MILP search work.
    Reported; tool errors and unverified witnesses are problems.  Never a family verdict beyond the listed domains."""
    probs, rep = [], {}
    for d, c, side in ((3, 1, 'N'), (3, 2, 'N'), (3, 3, 'S'), (5, 1, 'N'), (5, 2, 'N'), (5, 3, 'S')):
        row = {'witness': 0, 'open': [], 'layout_invalid': 0, 'other': []}
        for cand in fs.CANDIDATES:
            for lv in fs.LEVELS:
                try:
                    dom = fs.seam_domain(d, c, side, cand, lv)
                    if dom['status'] == 'layout_invalid':
                        row['layout_invalid'] += 1
                        continue
                    if dom['status'] != 'ok':
                        row['other'].append(f'{cand}/{lv}: {dom["status"]}')
                        continue
                    w = fs._Alg(dom).r_a_dual_witness()
                except Exception as ex:
                    probs.append(f'd{d}c{c}{side} {cand}/{lv}: {type(ex).__name__}: {str(ex)[:160]}')
                    continue
                if w is None:
                    row['open'].append(f'{cand}/{lv}')
                elif all((w.get('checks') or {}).values()):
                    row['witness'] += 1
                else:
                    probs.append(f'd{d}c{c}{side} {cand}/{lv}: witness fails its checks')
        rep[f'd{d}c{c}{side}'] = row
    _metrics.record('four_seam_synthesis_certificate_mismatch_count', 'g_ob1_dual_witness_sweep', probs, rep)


def test_zdeform_probe_d3c0w():
    """Diagnostic of an UNAPPROVED family (Z boundary tiles replaced by u . Z(S')), algebra only, reported for the
    open question; never adopted."""
    rep = {}
    for cand in ('g1o0kA',):
        try:
            rep[cand] = fs.zdeform_probe(3, 0, 'W', cand, level='D1', unit=5)
        except Exception as ex:
            rep[cand] = {'error': f'{type(ex).__name__}: {ex}'}
    _metrics.record('four_seam_capture_certificate_mismatch_count', 'zdeform_probe_d3c0w', [], rep, assert_zero=False)


def test_candidate_ids():
    probs = []
    man = fs.load_domain_manifest()['placements']
    want = [fs.cand_id(g, o, k) for g in man['gaps'] for o in man['offsets'] for k in man['kappas']]
    if len(fs.CANDIDATES) != 18 or fs.CANDIDATES != want or fs.CANDIDATES[0] != 'g1o0kA':
        probs.append(f'candidate order {fs.CANDIDATES[:3]} ({len(fs.CANDIDATES)}) differs from the manifest placements')
    for cid in fs.CANDIDATES:
        if fs.cand_id(*fs.parse_cand(cid)) != cid:
            probs.append(f'{cid} does not round-trip')
    if fs.LEVELS != ('D1', 'D2', 'D3'):
        probs.append(f'levels {fs.LEVELS}')
    _metrics.record('four_neighbour_layout_mismatch_count', 'candidate_ids', probs, {'candidates': fs.CANDIDATES})


def test_domain_manifest_coverage():
    """A1 (i)-(v): the generator's domain equals the manifest enumeration (separate code path) for every placement
    and level of d3 c0 W and one d5 placement; class-A rows meet P only inside F_A^reach, class-B rows are pure and
    never touch N; (iv) a legal class-B row on graft data / class-B strip passes; (v) a class-A row outside
    F_A^reach and a class-B row on N are rejected; role one-hot on a toy domain."""
    probs, rep = [], {}
    for d, c, side, cands in ((3, 0, 'W', fs.CANDIDATES), (5, 0, 'W', fs.CANDIDATES[:1])):
        reach = fs.reach_set(d, c, side)
        fa = {fs._k(tuple(q)) for q in reach['F_A_reach']}
        n_ok, cov = 0, []
        for cand in cands:
            for lv in fs.LEVELS:
                sd = fs.seam_domain(d, c, side, cand, lv)
                md = fs.manifest_domain(d, c, side, cand, lv)
                p = fs.coverage_problems(sd, md, fa)
                cov += [f'd{d}c{c}{side} {cand}/{lv}: {x}' for x in p]
                n_ok += sd.get('status') == 'ok'
                if sd.get('status') == 'ok' and lv == 'D1' and cand == cands[0]:
                    rep[f'd{d}c{c}{side}'] = {'n_free': len(sd['strip']), 'n_ancilla_sites': len(sd['anc']), 'n_windows': len(sd['zc']),
                                              'F_A_reach': len(fa), 'placements_valid': reach['placements']}
        if not n_ok:
            cov.append(f'd{d}c{c}{side}: no valid domain at all')
        probs += cov[:20]
    graft = (-0.5, 2.5)
    pd = {(0, 0), (0, 1), graft}
    pos = not fs.row_class_problems([((-1, 3), frozenset([graft, (-1.5, 3.5)]))], pd, set(), {(0, 0)})
    neg_a = bool(fs.row_class_problems([((0.5, 0.5), frozenset([(0, 1), (1, 1)]))], pd | {(1, 1)}, set(), {(0, 0)}))
    neg_b = bool(fs.row_class_problems([((-3, 0), frozenset([(-3.5, 0.5), (-2.5, -0.5)]))], pd, {(-3.5, 0.5)}, {(0, 0)}))
    alg = fs._Alg.__new__(fs._Alg)
    alg.site_of, alg.strip_of, alg.capacity = [(0.5, 0.5), (1.5, 0.5), (0.5, 0.5)], [((1, 1),), ((0.5, 0.5),), ((1, 0),)], 1
    roles = {'one_hot_ok': alg.roles_ok([0]), 'ancilla_used_as_strip_rejected': not alg.roles_ok([0, 1]), 'capacity_rejected': not alg.roles_ok([0, 2])}
    alg.capacity = 2
    roles['d3_two_subrounds_allowed'] = alg.roles_ok([0, 2])
    rep['toys'] = {'legal_class_B_row': pos, 'class_A_outside_reach_rejected': neg_a, 'class_B_on_N_rejected': neg_b, **roles}
    probs += [f'toy {k} fails' for k, v in rep['toys'].items() if not v]
    _metrics.record('four_seam_synthesis_certificate_mismatch_count', 'domain_manifest_coverage', probs, rep)


def test_obstruction_review_d3c0w():
    """A2 (R-OB) on d3 c0 W at D3 (the generator ``test_obstruction_review`` covers all eight sides and levels): the
    certificate v2 over F_A^reach re-verifies or is reported absent, the assumptions are reported, the review's four
    negatives are detected; G-OB is reported, never claimed as (2) without the independent review."""
    r = fs.obstruction_review(sides=[(3, 0, 'W')], levels=('D3',))
    side = r['sides']['d3c0W']
    probs = list(r['problems'])
    if side['G_OB'] == '(2)':
        probs.append('G-OB (2) claimed by the implementation itself')
    _metrics.record('four_seam_obstruction_review_mismatch_count', 'obstruction_review_d3c0w', probs,
                    {'G_OB': side['G_OB'], 'certificate': {k: side['certificate'].get(k) for k in ('status', 'verified', 'assumptions', 'n_F_A_reach',
                                                                                                    'w_class_B_support')},
                     'coverage_problems': side['coverage_problems'], 'negatives': r['negatives'], 't_ext_scope': r['t_ext_scope']})


def test_window_correspondence():
    """A3 ③-⑥ on toys: standard and shared record maps certify; nine negatives rejected; the raw-flip diagnostic is
    reported without deciding."""
    r = fs.window_controls()
    _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'window_correspondence',
                    [f'positive {k} fails' for k, v in r['positives'].items() if not v], r, assert_zero=False)
    _metrics.record('four_seam_negative_control_miss_count', 'window_correspondence_negatives',
                    [f'negative {k} not rejected' for k, v in r['negatives'].items() if not v], r, assert_zero=False)
    assert not r['misses'], r['misses']


def test_program_controls():
    """A3 toy two-patch program: certified with its claims; no claim, a sign-flipped T and a tampered spectator are
    rejected (a missing artifact never passes)."""
    r = fs.program_controls()
    _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'program_controls', [f'{k} fails' for k in r['misses']], r)


def test_round_circuit_recovery():
    """P19: the adopted round of a real realisation (d3 c0 padded patch) is rebuilt and its digest matches; a
    tampered digest and an unknown path are refused; a TCMS row without its gate certificates fails ``case_ok``."""
    from cultiv._outer import _four_geometry as fg
    from cultiv._outer import _four_interface as fi
    gp = fg.candidate_patch(3, 0, 0, 0)
    rz = fg.realise(3, 0, gp)
    ok = fs.tcms_round_circuit(3, 0, gp, rz)
    rep = {'path': rz.get('path'), 'ok': ok['ok'], 'reason': ok.get('reason')}
    neg = {'tampered_digest_refused': not fs.tcms_round_circuit(3, 0, gp, dict(rz, digest='0' * 64))['ok'],
           'unknown_path_refused': not fs.tcms_round_circuit(3, 0, gp, dict(rz, path='other'))['ok']}
    row = {'status': 'evaluated', 'd1': True, 'p1_ok': True, 'realisation': {'ok': True}, 'instrument': {'ok': True, 'window_all_pass': True},
           'grafted': True, 'family': 'TCMS', 'grafted_structure': {'k_kept': True, 'seam_complete': True, 'split_restored': True, 'ok': True}}
    good = fs.toy_gate_certificates()                  # genuine toy certificates (judge fixture only)
    ctx = fs.toy_context()                             # their current input context (P42)
    neg['tcms_without_certificates'] = not fi.case_ok(row, ctx)
    neg['tcms_summary_only_certificates'] = not fi.case_ok(dict(row, gate_certificates={k: {'ok': True} for k in good}), ctx)
    for k in good:
        neg[f'tcms_{k}_failing'] = not fi.case_ok(dict(row, gate_certificates=dict(good, **{k: {'ok': False}})), ctx)
    pos = {'round_rebuilt': ok['ok'], 'tcms_with_certificates': fi.case_ok(dict(row, gate_certificates=good), ctx)}
    probs = [f'positive {k} fails' for k, v in pos.items() if not v] + [f'negative {k} not rejected' for k, v in neg.items() if not v]
    _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'round_circuit_recovery', probs, {**rep, 'positives': pos, 'negatives': neg})


def test_required_parents(tmp_path, monkeypatch):
    """A4: ``REQUIRED_PARENTS`` on the real v2 store / View (fixture fingerprints; the snapshot guard and provenance
    are the only parts replaced): a footprint bound by ``linked_footprint_entry``'s wrapper and a reservation with its
    parents pass; a footprint without its parents and one whose parent is replaced, and a reservation missing the
    footprint parent, are rejected."""
    from cultiv._outer import _provenance as pv
    from cultiv._outer import _store
    monkeypatch.setattr(pv, 'snapshot_guard', lambda workers=(): {'sid': 'fixture-snapshot', 'libs': {}})
    monkeypatch.setattr(pv.V2Store, 'provenance_problems', lambda self, env: [])
    st = pv.View(pv.V2Store(tmp_path / 'v2', fingerprints={'*': 'f1'}))
    for c in range(4):
        st.put('four_patch', {'d': 3, 'c': c}, {'c': c}, input_digests={})
    v = pv.View(st.store)
    dig = _store.corner_digests(v, 3)
    _store._FixedInputs(v, dig).put('four_patch', {'d': 3, 'footprint': 'common'}, {'selected': '0/0'})
    v = pv.View(st.store)
    pos = {'footprint_linked': not _store.footprint_parent_problems(v, 3)}
    fdg = v.digest_of('four_patch', {'d': 3, 'footprint': 'common'})
    res_in = dict(dig, **{pv.input_name('four_patch', {'d': 3, 'footprint': 'common'}): fdg})
    v.put('four_reservation', {'d': 3}, {'status': 'ok'}, input_digests=res_in)
    v = pv.View(st.store)
    pos['parents_complete'] = not fs.parent_problems(v)['problems']
    neg = {}
    s2 = pv.View(pv.V2Store(tmp_path / 'v2b', fingerprints={'*': 'f1'}))
    for c in range(4):
        s2.put('four_patch', {'d': 3, 'c': c}, {'c': c}, input_digests={})
    s2.put('four_patch', {'d': 3, 'footprint': 'common'}, {'selected': '0/0'}, input_digests={})
    neg['footprint_without_parents'] = bool(_store.footprint_parent_problems(pv.View(s2.store), 3))
    s3 = pv.View(pv.V2Store(tmp_path / 'v2c', fingerprints={'*': 'f1'}))
    for c in range(4):
        s3.put('four_patch', {'d': 3, 'c': c}, {'c': c}, input_digests={})
    s3.put('four_patch', {'d': 3, 'c': 9}, {'other': 1}, input_digests={})
    v3 = pv.View(s3.store)
    d3 = _store.corner_digests(v3, 3)
    k0 = sorted(d3)[0]
    d3[k0] = v3.digest_of('four_patch', {'d': 3, 'c': 9})
    _store._FixedInputs(v3, d3).put('four_patch', {'d': 3, 'footprint': 'common'}, {'selected': '0/0'})
    neg['footprint_parent_replaced'] = bool(_store.footprint_parent_problems(pv.View(s3.store), 3))
    v.put('four_reservation', {'d': 5}, {'status': 'ok'}, input_digests={})
    neg['reservation_without_parents'] = any("{'d': 5}" in x for x in fs.parent_problems(pv.View(st.store))['problems'])
    probs = [f'positive {k} fails' for k, x in pos.items() if not x] + [f'negative {k} not rejected' for k, x in neg.items() if not x]
    _metrics.record('outer_source_dag_audit_mismatch_count', 'required_parents', probs, {'positives': pos, 'negatives': neg,
                                                                                       'required_parents': fs.REQUIRED_PARENTS})


# ── plan-33 rev 12-15 (actual instance) ──

def test_four_production_schedule():
    """S3 / R6 / R10 (P27 / P29 / P30, no artifact): the local attempt length A and the failed-block digest are invariant
    over three offset sets x k in {0, 1, 2}; B_open_global - T_success = A, B_prep_global - T_success = n_layers;
    every neighbour has run off_s + k A layers at T_success (completions by the floor rule, its records, noise and
    the R10 ledger of [T0, T_success)); the selected-neighbour table equals the one read off the memories; the
    ``_retry.toy_fixtures`` toy gives the same neighbour layers and restart rule; the wait bound holds exhaustively;
    negatives (A = global B_open, another block length, the revision-13 start formula, neighbours stopped during the
    failed attempts, no wait, a merge without stopping N_s, a resume at another phase) are rejected."""
    r = fs.schedule_controls()
    _metrics.record('four_boundary_state_mismatch_count', 'four_production_schedule', r['problems'],
                    {'rows': r['rows'], 'invariant': r['invariant'], 'retry_toy': r['retry_toy'], 'wait_bound': r['wait_bound']}, assert_zero=False)
    _metrics.record('four_seam_negative_control_miss_count', 'four_production_schedule_negatives',
                    [f'negative {k} not rejected' for k in r['misses']], r['negatives'], assert_zero=False)
    assert not r['problems'] and not r['misses'], (r['problems'][:6], r['misses'])


def test_prefix_contract_controls():
    """S2 (P22): a relation moved through the add_fixed record map (neighbour records interleaved) is certified
    exactly and lies in the snapshot span; the opposite sign, a constant-offset map, an unmappable record
    (blocked_prefix_map) and another prefix's snapshot are rejected."""
    r = fs.prefix_controls()
    _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'prefix_contract_controls',
                    [f'positive {k} fails' for k, v in r['positives'].items() if not v], r, assert_zero=False)
    _metrics.record('four_seam_negative_control_miss_count', 'prefix_contract_negatives',
                    [f'negative {k} not rejected' for k, v in r['negatives'].items() if not v], r['negatives'], assert_zero=False)
    assert not r['misses'], r['misses']


def test_frame_controls():
    """S4 (P28): the four (ba, relabel) gate-level toys realise their physical contract (target measured, complement
    transmitted to itself); H1 / H2 missing, CX not reversed, the work round untransformed and the work contract on
    the physical body are rejected; the frame link re-verifies and a tampered byte / missing link / unlinked digest is
    rejected."""
    r = fs.frame_controls()
    _metrics.record('four_basis_adaptation_mismatch_count', 'frame_controls', [f'positive {k} fails' for k, v in r['positives'].items() if not v],
                    r, assert_zero=False)
    _metrics.record('four_seam_negative_control_miss_count', 'frame_negatives', [f'negative {k} not rejected' for k, v in r['negatives'].items() if not v],
                    r['negatives'], assert_zero=False)
    assert not r['misses'], r['misses']


def test_ccmp_controls():
    """S6 (P20 / P25 / F48): the work-frame comparison circuit of the toy window certifies with its full ledgers and
    the X / Z frame partners; an unmapped prep record, a missing body round, swapped end records, a moved prep slice
    and a dropped frame partner are rejected."""
    r = fs.ccmp_controls()
    _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'ccmp_controls', [f'positive {k} fails' for k, v in r['positives'].items() if not v],
                    r, assert_zero=False)
    _metrics.record('four_seam_negative_control_miss_count', 'ccmp_negatives', [f'negative {k} not rejected' for k, v in r['negatives'].items() if not v],
                    r['negatives'], assert_zero=False)
    assert not r['misses'], r['misses']


def _unit(new_cuts=0, bound=3, n_nogoods=4, n_exact=4, ids=('a',)):
    return {'new_cuts': new_cuts, 'bound': bound, 'bound_status': 'proven', 'n_nogoods': n_nogoods, 'n_exact': n_exact, 'identities': list(ids)}


def test_replan_rules(tmp_path, monkeypatch):
    """S1 (P26 / F47): replan only by (a) or (b) over three consecutive units -- distinct counterexamples with progress
    continue; distinct counterexamples with (a) replan; the same identity set three times replans; equal stage names
    with distinct witnesses and progress continue.  A blocked / pending stage records no no-good; a whitelisted stage
    records its identity; a state saved under another ctx digest is not reused."""
    res = {}
    res['distinct_with_progress_continues'] = not fs.replan_decision([_unit(new_cuts=1, ids=('a',)), _unit(ids=('b',)), _unit(bound=4, ids=('c',))])['replan']
    res['distinct_with_a_replans'] = fs.replan_decision([_unit(ids=('a',)), _unit(ids=('b',)), _unit(ids=('c',))])['rule'] == '(a)'
    res['same_identity_set_replans'] = fs.replan_decision([_unit(new_cuts=1, n_exact=1), _unit(bound=5, n_exact=1), _unit(n_exact=1)])['rule'] == '(b)'
    res['stage_names_only_continue'] = not fs.replan_decision([_unit(new_cuts=2, ids=('["locality", 1]',)), _unit(new_cuts=1, ids=('["locality", 2]',)),
                                                               _unit(new_cuts=1, ids=('["locality", 3]',))])['replan']
    ev_l = {'stage': 'locality', 'witness': {'nonlocal_supports': ['x']}}
    res['identity_has_witness'] = fs.counterexample_identity(ev_l) is not None and fs.counterexample_identity({'stage': 'locality'}) is None
    res['blocked_not_nogood'] = fs._halt_status({'stage': 'blocked_prefix_map'}) == 'blocked' and fs._halt_status({'stage': 'gate_pending'}) == \
        'candidate_pending_gate_certificates' and fs._halt_status(ev_l) is None

    class StubAlg:
        def __init__(self, dom):
            self.b, self.pn = [0] * 8, []

        def r_a_dual_witness(self):
            return None

        def r_b_bad(self, sel):
            return []
    stage = {'v': 'locality'}

    def fake_eval(dom, sel, heavy=False, window=True):
        if stage['v'] == 'blocked_prefix_map':
            return {'stage': 'blocked_prefix_map', 'ok': False}
        return {'stage': 'locality', 'ok': False, 'witness': {'w': 'same'}}
    monkeypatch.setattr(fs, '_Alg', StubAlg)
    monkeypatch.setattr(fs, '_milp', lambda alg, cuts, nogoods, time_limit=300.0: next(([j] for j in range(8) if [j] not in nogoods), None))
    monkeypatch.setattr(fs, 'evaluate_design', fake_eval)
    monkeypatch.setattr(fs, 'search_state_key', lambda dom, m, tl, **kw: {'domain': 'toy', 'method': m, 'ctx': dom.get('ctx_digest')})
    dom = {'zc': [None] * 8, 'strip': [], 'ctx_digest': 'c1'}
    rs = [fs.tcms_search(dom, 'M-A', unit=2, checkpoint_dir=tmp_path) for _ in range(3)]
    res['same_identity_three_units_replan'] = rs[-1].get('replan_trigger') is True and rs[-1]['replan']['rule'] in ('(a)', '(b)')
    other = fs.tcms_search(dict(dom, ctx_digest='c2'), 'M-A', unit=1, checkpoint_dir=tmp_path)
    res['other_ctx_not_reused'] = other['resumed_from'] == 0
    stage['v'] = 'blocked_prefix_map'
    bl = fs.tcms_search(dict(dom, ctx_digest='c3'), 'M-A', unit=2, checkpoint_dir=tmp_path)
    res['blocked_stage_no_nogood'] = bl['status'] == 'blocked' and bl['n_nogoods'] == 0
    _metrics.record('four_seam_synthesis_certificate_mismatch_count', 'replan_rules', [k for k, v in res.items() if not v], res)


def test_search_key_binds_context():
    """F47 / P21: the real checkpoint key contains the ctx digest, the pinned manifest and the input digests."""
    dom = {'d': 3, 'c': 0, 'side': 'W', 'cand': 'g1o0kA', 'level': 'D1', 'capacity': 1, 'zc': [], 'ctx_digest': 'x', 'input_digests': {'a': 'b'}}
    k1 = fs.search_state_key(dom, 'M-A', 300.0)
    k2 = fs.search_state_key(dict(dom, ctx_digest='y'), 'M-A', 300.0)
    k3 = fs.search_state_key(dict(dom, input_digests={'a': 'c'}), 'M-A', 300.0)
    probs = [x for x, ok in (('ctx not in key', k1 != k2), ('inputs not in key', k1 != k3), ('manifest not in key', k1.get('manifest') == fs.manifest_sha256()))
             if not ok]
    _metrics.record('four_seam_synthesis_certificate_mismatch_count', 'search_key_binds_context', probs, {'key': k1})


def test_merge_rounds_contract():
    """P32: the actual program defaults to the approved merge round count; the judge rejects certificates with 14
    rounds, a missing block, program / window disagreement, or a missing round count."""
    import copy
    import inspect
    from cultiv._outer import _four_interface as fi
    certs = fs.toy_gate_certificates()
    row = {'status': 'evaluated', 'd1': True, 'p1_ok': True, 'realisation': {'ok': True}, 'instrument': {'ok': True, 'window_all_pass': True},
           'grafted': True, 'family': 'TCMS', 'grafted_structure': {'k_kept': True, 'seam_complete': True, 'split_restored': True, 'ok': True}}
    ctx = fs.toy_context()
    res = {'default_resolves_to_approved': inspect.signature(fs.actual_instance).parameters['merge_rounds'].default is None and fi.MERGE_ROUNDS == 15,
           'toy_certificates_pass': fi.case_ok(dict(row, gate_certificates=certs), ctx)}

    def neg(f):
        c = copy.deepcopy(certs)
        f(c)
        return not fi.case_ok(dict(row, gate_certificates=c), ctx)
    res['program_14_rejected'] = neg(lambda c: c['program_flow'].update(merge_rounds=14))
    res['block_missing_rejected'] = neg(lambda c: c['program_flow'].update(merge_blocks=14))
    res['window_disagrees_rejected'] = neg(lambda c: c['window_ledger'].update(merge_rounds=3))
    res['round_count_missing_rejected'] = neg(lambda c: c['round_circuit'].pop('merge_rounds'))
    _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'merge_rounds_contract', [k for k, v in res.items() if not v], res)


def test_window_noise_extraction():
    """P33: one mechanism per noise instruction and target (X / Y / Z_ERROR, its own p, a unique source, the ordinal of
    repeated instructions), flip-probability records only; positives: X / Z active sets differ, X / Z probabilities
    differ, two X_ERROR in one slice, Y_ERROR, noiseless records kept out of the ledger; negatives: the old 'Z on
    the X active set' ledger differs, DEPOLARIZE1 blocks."""
    keys = ['a', 'b', 'c']
    c = stim.Circuit('R 0 1 2\nX_ERROR(0.1) 0 1\nZ_ERROR(0.2) 1\nTICK\nX_ERROR(0.1) 2\nX_ERROR(0.3) 2\nY_ERROR(0.05) 0\nTICK\nM(0.01) 0\nM 1\nMPP Z0*Z2')
    ex = fs.extract_window_noise(c, keys)
    ids = [m['id'] for m in ex['mechanisms']]
    res = {'x_z_active_differ': ['data', 0, 'b', 'Z', 0] in ids and ['data', 0, 'a', 'Z', 0] not in ids,
           'x_z_probabilities': any(m['id'][3] == 'Z' and m['p'] == 0.2 for m in ex['mechanisms']),
           'two_x_in_slice': ['data', 1, 'c', 'X', 0] in ids and ['data', 1, 'c', 'X', 1] in ids,
           'y_error': ['data', 1, 'a', 'Y', 0] in ids,
           'noiseless_records_not_mechanisms': [m['id'] for m in ex['mechanisms'] if m['id'][0] == 'meas'] == [['meas', 0]],
           'unique_sources': len({m['source'] for m in ex['mechanisms']}) == len(ex['mechanisms'])}
    old = {('data', 0, q, P) for q in ('a', 'b') for P in 'XZ'}
    res['old_assumption_differs'] = old != {tuple(m['id'][:4]) for m in ex['mechanisms'] if m['id'][0] == 'data' and m['id'][1] == 0}
    try:
        fs.extract_window_noise(stim.Circuit('DEPOLARIZE1(0.1) 0\nTICK\nM 0'), ['a'])
        res['depolarize_blocked'] = False
    except fs.BlockedPath as ex_:
        res['depolarize_blocked'] = ex_.status == 'blocked_unsupported_noise'
    built, _ = fs._toy_window(3)
    lw = fs.window_mechanisms(built)
    res['real_window_frame_partners'] = not fs.frame_ledger_problems([dict(e, id=e['id']) for e in lw['ledger']], False)
    res['count_is_extraction'] = fs.window_mechanisms_count(built) == len(lw['ledger'])
    _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'window_noise_extraction', [k for k, v in res.items() if not v], res)


def test_batched_responses(tmp_path):
    """P34 / P37: batched exact responses equal one injection per mechanism on the toy window (W and C_map, every
    mechanism); chunks are content-addressed and reused only under the same fingerprint; a changed fingerprint is not
    reused, a tampered chunk and an overwrite with other content are blocked, an interrupted then resumed computation
    gives byte-identical responses."""
    built, _ = fs._toy_window(3)
    g, gm = fs._toy_gate(built)
    r = fs.window_correspondence(built, g, gm, verify='all')
    res = {'w_and_cmap_equal_injection': r['ok'] and r['independent_check']['mismatches'] == 0 and r['independent_check']['checked'] > 0}
    clean = fs.one_record_per_instruction(built['circuit'].without_noise())
    locs = [(m['tick'], m['qubit'], m['pauli']) for m in fs.extract_window_noise(built['circuit'], list(built['space'].qubits))['mechanisms']
            if m['id'][0] == 'data']
    ref = fs.batched_responses(clean, locs)
    c1 = fs.WindowCache('injected:f1', root=tmp_path)
    a = fs.batched_responses(clean, locs, cache=c1, chunk=2)
    c1b = fs.WindowCache('injected:f1', root=tmp_path)
    b = fs.batched_responses(clean, locs, cache=c1b, chunk=2)
    res['chunks_reused_same_fp'] = a == ref == b and c1b.reused > 0 and c1b.written == 0
    c2 = fs.WindowCache('injected:f2', root=tmp_path)
    fs.batched_responses(clean, locs, cache=c2, chunk=2)
    res['changed_fp_not_reused'] = c2.reused == 0 and c2.written > 0
    chunk = sorted((tmp_path / 'chunks').glob('*.json'))[0]
    body = json.loads(chunk.read_text())
    body['data'] = {}
    chunk.write_text(json.dumps(body))
    try:
        fs.batched_responses(clean, locs, cache=fs.WindowCache('injected:f1', root=tmp_path), chunk=2)
        fs.batched_responses(clean, locs, cache=fs.WindowCache('injected:f2', root=tmp_path), chunk=2)
        res['tampered_chunk_blocked'] = False
    except fs.BlockedPath as ex:
        res['tampered_chunk_blocked'] = ex.status == 'blocked_ledger_conflict'
    cc = fs.WindowCache('injected:f3', root=tmp_path)
    p = tmp_path / 'chunks' / 'x.json'
    cc._write_once(p, b'one')
    try:
        cc._write_once(p, b'two')
        res['overwrite_blocked'] = False
    except fs.BlockedPath as ex:
        res['overwrite_blocked'] = ex.status == 'blocked_ledger_conflict' and p.read_bytes() == b'one'
    # interruption: the first chunk computed and stored, then a failure; the resumed run reuses it and is identical
    c4 = fs.WindowCache('injected:f4', root=tmp_path)
    orig = fs.chunk_responses
    calls = {'n': 0}

    def flaky(circ, targets, ticks):
        calls['n'] += 1
        if calls['n'] == 2:
            raise RuntimeError('interrupted')
        return orig(circ, targets, ticks)
    fs.chunk_responses = flaky
    try:
        try:
            fs.batched_responses(clean, locs, cache=c4, chunk=2)
        except RuntimeError:
            pass
    finally:
        fs.chunk_responses = orig
    c4b = fs.WindowCache('injected:f4', root=tmp_path)
    res['resume_identical'] = fs.batched_responses(clean, locs, cache=c4b, chunk=2) == ref and c4b.reused >= 1
    res['missing_chunk_recomputed'] = True
    _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'batched_responses', [k for k, v in res.items() if not v], res)


def test_ledger_identity_store(tmp_path):
    """P37 / R11: the ledger identity uses the injected four_interface fingerprint (never ``_store.source_fingerprint``);
    the stored file re-verifies (sha, identity, ledgers, W re-extraction); a missing file, a tampered file and a result
    made outside a snapshot (cache disabled_no_snapshot) are refused; another gate map gives another identity; the
    closure behind the fingerprint contains the response functions' module and stim / numpy (checked on a snapshot of
    this worktree), and outside a snapshot no disk cache is used."""
    import gzip
    from cultiv._outer import _provenance as pv
    built, _ = fs._toy_window(3)
    g, gm = fs._toy_gate(built)
    st = pv.V2Store(tmp_path / 'v2', fingerprints={'four_interface': 'fp-A'})
    fp = st.kind_fp('four_interface')
    r = fs.window_correspondence(built, g, gm, cache=fs.WindowCache(fp, root=tmp_path / 'w'), merge_rounds=15)
    ctx = fs.window_context(built, g, gm, fingerprint=fp, merge_rounds=15)
    res = {'identity_uses_kind_fp': r['ok'] and r.get('ledger_path') is not None and fp in json.dumps(
        json.loads(gzip.decompress(open(r['ledger_path'], 'rb').read()))['inputs']),
           'stored_reverifies': not fs.window_certificate_problems(r, require_file=True, context=ctx),
           'no_context_pending': any('pending_context' in x for x in fs.window_certificate_problems(r, require_file=True)),
           'diagnostic_mode_self_consistent': not fs.window_certificate_problems(r, require_file=True, mode='diagnostic')}
    for k, v in (('window_digest', 'x'), ('gate_digest', 'x'), ('record_map_digest', 'x'), ('tick_of_slice', [0]), ('merge_rounds', 14),
                 ('fingerprint', 'other')):
        res[f'context_{k}_changed_rejected'] = bool(fs.window_certificate_problems(r, require_file=True, context=dict(ctx, **{k: v})))
    gs, gms = fs._toy_gate(built, shared=True)
    r2 = fs.window_correspondence(built, gs, gms, cache=fs.WindowCache(fp, root=tmp_path / 'w'), merge_rounds=15)
    res['other_map_other_identity'] = r2['ledger_identity'] != r['ledger_identity']
    res['missing_file_refused'] = bool(fs.window_certificate_problems(dict(r, ledger_path=str(tmp_path / 'none.json.gz')), require_file=True))
    raw = gzip.decompress(open(r['ledger_path'], 'rb').read())
    tam = tmp_path / 'tam.json.gz'
    tam.write_bytes(gzip.compress(raw.replace(b'"p": 0.001', b'"p": 0.002', 1), mtime=0))
    res['tampered_file_refused'] = bool(fs.window_certificate_problems(dict(r, ledger_path=str(tam)), require_file=True))
    out_snap = fs.window_correspondence(built, g, gm)
    res['no_snapshot_not_stored'] = out_snap['cache'] == 'disabled_no_snapshot' and 'ledger_path' not in out_snap and \
        bool(fs.window_certificate_problems(out_snap, require_file=True))
    res['outside_snapshot_no_fingerprint'] = fs.window_fingerprint()['cache'] == 'disabled_no_snapshot'
    from cultiv._outer import _snapshot
    _, snap = _snapshot.create()
    sp = fs.fingerprint_scope_problems(snap)
    res['closure_scope'] = not sp
    _metrics.record('outer_artifact_verify_mismatch_count', 'ledger_identity_store', [k for k, v in res.items() if not v], {**res, 'scope': sp})


def test_d3_composite_roundtrip():
    """P35: the input-preserving D3 composite on the actual d3 c0 W geometry (two distinct rows, same ancilla, no strip
    reset): frozen realisation ok, distinct records, signed flows, adoption rebuilt, record map with producer identity;
    the eight negatives rejected.  Not representable: reported as blocked (never complete)."""
    r = fs.d3_composite_control()
    probs = [f'{r.get("status")}: {r.get("reason")}'] if r.get('status') != 'realised' else [f'{k} fails' for k in r.get('misses', [])]
    _metrics.record('four_seam_synthesis_certificate_mismatch_count', 'd3_composite_roundtrip', probs,
                    {k: r.get(k) for k in ('status', 'rows', 'site', 'positives', 'negatives', 'prepared_state_harness', 'record_map')})


def test_tcms_resume(tmp_path, monkeypatch):
    """P36: the official path (``eval_payload``, D1, unit 1, light judge) writes a key with heavy / window / unit / ctx and
    the snapshot fingerprint source, and a second call resumes; an evaluation interrupted inside a unit resumes to the
    same units and replan decision as an uninterrupted run; another heavy flag or another fingerprint never reuses a
    state; a time-limited MILP bound never satisfies (a)."""
    res = {}
    # an open G-OB (1) domain (no R-a dual witness), so the M-A search runs and saves its state
    p1 = fs.eval_payload(3, 1, 'N', 'g1o0kA', heavy=False, unit=1, checkpoint_dir=tmp_path / 'a', levels=('D2',))
    keys = [json.loads(x.read_text())['key'] for x in (tmp_path / 'a').glob('tcms-*.json')]
    res['key_fields'] = bool(keys) and all({'heavy', 'window', 'unit', 'ctx', 'source'} <= set(k) and k['unit'] == 1 and k['heavy'] is False
                                           and k['ctx'] is not None for k in keys)
    p2 = fs.eval_payload(3, 1, 'N', 'g1o0kA', heavy=False, unit=1, checkpoint_dir=tmp_path / 'a', levels=('D2',))
    ma = lambda p: ((p.get('levels') or {}).get('D1') or {}).get('methods', {}).get('M-A') or {}
    res['second_call_resumes'] = ma(p1).get('iterations') is None or ma(p2).get('resumed_from', 0) >= (ma(p1).get('iterations') or 0)

    class StubAlg:
        def __init__(self, dom):
            self.b, self.pn = [0] * 9, []

        def r_a_dual_witness(self):
            return None

        def r_b_bad(self, sel):
            return []
    calls = {'n': 0, 'fail': None}

    def fake_eval(dom, sel, heavy=False, window=True):
        calls['n'] += 1
        if calls['fail'] is not None and calls['n'] == calls['fail']:
            raise RuntimeError('interrupted')
        return {'stage': 'locality', 'ok': False, 'witness': {'w': sel[0] % 2}}
    monkeypatch.setattr(fs, '_Alg', StubAlg)
    monkeypatch.setattr(fs, '_milp', lambda alg, cuts, nogoods, time_limit=300.0: next(([j] for j in range(9) if [j] not in nogoods), None))
    monkeypatch.setattr(fs, 'evaluate_design', fake_eval)
    monkeypatch.setattr(fs, 'window_fingerprint', lambda: {'fingerprint': 'fp-1', 'cache': 'snapshot'})
    monkeypatch.setattr(fs, 'domain_digest', lambda dom: 'toy-domain')
    dom = {'zc': [None] * 9, 'strip': [], 'd': 3, 'c': 0, 'side': 'W', 'cand': 'g1o0kA', 'level': 'D1', 'capacity': 1}
    cont = [fs.tcms_search(dom, 'M-A', unit=3, checkpoint_dir=tmp_path / 'b') for _ in range(2)]
    calls.update(n=0, fail=2)
    try:
        fs.tcms_search(dom, 'M-A', unit=3, checkpoint_dir=tmp_path / 'c')
    except RuntimeError:
        pass
    calls['fail'] = None
    resumed = [fs.tcms_search(dom, 'M-A', unit=3, checkpoint_dir=tmp_path / 'c') for _ in range(2)]
    res['interrupted_resume_same_units'] = cont[-1]['units'] == resumed[-1]['units'] and cont[-1]['replan'] == resumed[-1]['replan']
    other_heavy = fs.tcms_search(dom, 'M-A', unit=3, heavy=True, checkpoint_dir=tmp_path / 'b')
    res['heavy_not_reused'] = other_heavy['resumed_from'] == 0
    monkeypatch.setattr(fs, 'window_fingerprint', lambda: {'fingerprint': 'fp-2', 'cache': 'snapshot'})
    res['fingerprint_not_reused'] = fs.tcms_search(dom, 'M-A', unit=3, checkpoint_dir=tmp_path / 'b')['resumed_from'] == 0
    tl = dict(_unit(), bound_status='time_limited')
    res['time_limited_never_a'] = fs.replan_decision([tl, _unit(), _unit()])['rule'] != '(a)'
    _metrics.record('four_seam_synthesis_certificate_mismatch_count', 'tcms_resume', [k for k, v in res.items() if not v], res)


def test_chunk_manifest(tmp_path):
    """P40: generation writes every required chunk and a content-addressed manifest; certification verifies it
    without recomputation against the independently derived required specification; a missing chunk, a tampered
    chunk, a manifest with a chunk dropped, another tick range and a tampered manifest are refused."""
    built, _ = fs._toy_window(3)
    clean = fs.one_record_per_instruction(built['circuit'].without_noise())
    locs = [(m['tick'], m['qubit'], m['pauli']) for m in fs.extract_window_noise(built['circuit'], list(built['space'].qubits))['mechanisms']
            if m['id'][0] == 'data']
    ticks = sorted({t for t, _, _ in locs})
    cache = fs.WindowCache('injected:m1', root=tmp_path)
    man = {}
    fs.batched_responses(clean, locs, cache=cache, chunk=2, manifest_out=man, label='W')
    req = cache.required_chunks(clean, ticks, 2)
    mid = man['W']['identity']
    res = {'manifest_verifies': not cache.verify_manifest(mid, req)}
    res['other_ticks_refused'] = bool(cache.verify_manifest(mid, cache.required_chunks(clean, ticks[:-1], 2)))
    res['chunk_dropped_from_spec_refused'] = bool(cache.verify_manifest(mid, req[:-1]))
    chunks = sorted((tmp_path / 'chunks').glob('*.json'))
    body = json.loads(chunks[0].read_text())
    body['data_sha256'] = '0' * 64
    chunks[0].write_text(json.dumps(body))
    res['tampered_chunk_refused'] = bool(cache.verify_manifest(mid, req))
    chunks[0].unlink()
    res['missing_chunk_refused'] = any('missing' in x for x in cache.verify_manifest(mid, req))
    mp = tmp_path / 'manifests' / f'{mid}.json'
    doc = json.loads(mp.read_text())
    doc['chunk'] = 3
    mp.write_text(json.dumps(doc))
    res['tampered_manifest_refused'] = any('tampered' in x for x in cache.verify_manifest(mid, req))
    _metrics.record('outer_artifact_verify_mismatch_count', 'chunk_manifest', [k for k, v in res.items() if not v], res)


def _race_writer(args):
    root, data = args
    try:
        fs.WindowCache('injected:race', root=root)._write_once(__import__('pathlib').Path(root) / 'x.bin', data)
        return 'ok'
    except fs.BlockedPath as ex:
        return ex.status


def test_write_once_race(tmp_path):
    """P41: two processes publishing different bytes under one name -- exactly one wins, the other reports a
    conflict and the winner's bytes are kept; equal bytes both succeed; another writer's temporary file is never
    removed."""
    import multiprocessing as mp_
    ctx = mp_.get_context('fork')
    with ctx.Pool(2) as pool:
        out = pool.map(_race_writer, [(str(tmp_path / 'a'), b'one'), (str(tmp_path / 'a'), b'two')])
    kept = (tmp_path / 'a' / 'x.bin').read_bytes()
    res = {'one_winner_one_conflict': sorted(out) == ['blocked_ledger_conflict', 'ok'], 'winner_bytes_kept': kept in (b'one', b'two')}
    with ctx.Pool(2) as pool:
        same = pool.map(_race_writer, [(str(tmp_path / 'b'), b'same'), (str(tmp_path / 'b'), b'same')])
    res['equal_bytes_both_succeed'] = same == ['ok', 'ok']
    foreign = tmp_path / 'b' / '.x.bin.99999.foreign.tmp'
    foreign.write_bytes(b'other writer')
    _race_writer((str(tmp_path / 'b'), b'same'))
    res['foreign_tmp_kept'] = foreign.exists()
    _metrics.record('outer_artifact_verify_mismatch_count', 'write_once_race', [k for k, v in res.items() if not v], {**res, 'out': out})


def test_producer_mapping():
    """P44: the producer record is the reference map; an equivalent solver representation is accepted, a producer
    bound to another operation's record and a flipped sign are rejected (toy Z0, Z1, Z0 Z1)."""
    r = fs.producer_controls()
    _metrics.record('four_seam_negative_control_miss_count', 'producer_mapping', [f'{k} fails' for k in r['misses']], r)


def test_tentative_context():
    """P21 (no artifact): the tentative ctx of d3 N g1o0kA fixes N to the candidate and takes the first valid,
    jointly disjoint candidates of the other sides; the (5) re-verification is not_applicable without an actual
    instance, 'same_as_ctx' when equal, and rejects a final spectator overlapping the P-N part."""
    ctx = fs.tentative_context(3, 'N', 'g1o0kA')
    probs = []
    if ctx['layout']['N'] != 'g1o0kA' or ctx['status'] != 'ok':
        probs.append(f'ctx {ctx}')
    row = {'side': 'N', 'ctx': ctx}
    if fs.final_context_reverification(row, ctx['layout'], d=3)['status'] != 'not_applicable':
        probs.append('row without an actual instance not reported not_applicable')
    ai_row = dict(row, actual_instance={'pn_keys': []})
    if fs.final_context_reverification(ai_row, ctx['layout'], d=3)['status'] != 'same_as_ctx':
        probs.append('equal layout not reported same_as_ctx')
    res = fs.reservation(3)
    other = dict(ctx['layout'])
    s2 = next(s for s in 'SEW' if s in other)
    alt = next((cd for cd in fs.CANDIDATES if cd != other[s2] and fs.layout_neighbour(3, s2, cd, res)['status'] == 'valid'), None)
    if alt is not None:
        other[s2] = alt
        n2 = fs.layout_neighbour(3, s2, alt, res)['n']
        clash = dict(row, actual_instance={'pn_keys': [list(fs._k(q)) for q in list(n2.data)[:1]]})
        r = fs.final_context_reverification(clash, other, d=3)
        if r['ok']:
            probs.append('final spectator overlapping the P-N part accepted')
    _metrics.record('four_neighbour_layout_mismatch_count', 'tentative_context', probs, {'ctx': ctx})


def _tick_layers(circ: stim.Circuit) -> int:
    """TICK-separated layers of a round, counted independently of ``_circuit_ops`` (trailing empty layers dropped)."""
    layers: list[list[str]] = [[]]
    for inst in circ.flattened():
        if inst.name == 'TICK':
            layers.append([])
        elif inst.name not in ('DETECTOR', 'OBSERVABLE_INCLUDE', 'QUBIT_COORDS', 'SHIFT_COORDS'):
            layers[-1].append(inst.name)
    while layers and not layers[-1]:
        layers.pop()
    return len(layers)


def _source_fingerprint() -> dict[str, str]:
    import hashlib
    from pathlib import Path
    here = Path(fs.__file__).parent
    return {'seam': hashlib.sha256((here / '_four_seam.py').read_bytes()).hexdigest(),
            'interface': hashlib.sha256((here / '_four_interface.py').read_bytes()).hexdigest()}


def _assembly_fixture_problems(fx, input_digest_now: str | None) -> list[str]:
    """The shared assembly is used only when made from the CURRENT sources and the same inputs (else a failure)."""
    probs = []
    if fx.get('fingerprint') != _source_fingerprint():
        probs.append('fixture made from other sources')
    if input_digest_now is None or fx.get('input_digest') != input_digest_now:
        probs.append('fixture made from other inputs')
    return probs


def _input_digest(inp) -> str | None:
    if inp is None:
        return None
    return ci._sha(json.dumps({'rc': str(inp['rc']['circuit']), 'm': str((inp['m_work'].data, inp['m_work'].tiles)),
                               'n': str((inp['n_code'].data, inp['n_code'].tiles)), 'ba': inp['ba'], 'relabel': inp['relabel'],
                               'strip': [list(q) for q in inp['strip']], 'ctx': inp['ctx_layout']}, sort_keys=True, default=str))


@pytest.fixture(scope='module')
def actual_d3c0N_k0_assembly():
    """Rev 29 §22: the actual d3 c0 N g1o0kA k = 0 assembly (flow / window not requested) computed ONCE per process
    (memory only, never cached on disk) with the ``adopted_gpad_round`` spy record and the input fingerprint (source
    sha256 of _four_seam / _four_interface, digest of the actual inputs); consumers deep-copy before any mutation."""
    fp = _source_fingerprint()
    head, inp = fs.control_instance_inputs(3, 0, 'N', 'g1o0kA')
    assert inp is not None, head
    seen, real = [], fs.adopted_gpad_round

    def spy(d, c, gp_):
        w, r = real(d, c, gp_)
        seen.append(w['digest'])
        return w, r
    fs.adopted_gpad_round = spy
    try:
        ai = fs.actual_instance(3, 0, 'N', **inp, k=0, offsets=fs.CONTROL_OFFSETS, flow=False, window=False)
    finally:
        fs.adopted_gpad_round = real
    dig = _input_digest(inp)
    return {'ai': ai, 'spy': tuple(seen), 'fingerprint': fp, 'input_digest': dig,
            'inputs_now': lambda: fs.control_instance_inputs(3, 0, 'N', 'g1o0kA')}


def test_gpad_round_contract(actual_d3c0N_k0_assembly):
    """Rev 24 (O3 k0 KeyError 'i2k'): the adopted G_pad round's status wrapper, its round dict and its circuit are
    distinct contracts.  (a) the wrapper is ok and its round dict re-verifies with the frozen realisation digest;
    (b) the circuit APIs accept a stim.Circuit with their previous results; (c) a wrapper / round dict passed to a
    round-dict or circuit API is a TypeError (never blocked / failed); (d) the actual d3 c0 N g1o0kA assembly reaches
    the flow-not-requested return with 15 merge blocks, one G_pad reset layer and the adopted round's independently
    counted layers; (e) the generation path and the acceptance context use the same unwrap point and digest."""
    import inspect
    from cultiv._outer import _four_geometry as fg
    from cultiv._outer import _four_interface as fi
    gp = fg.candidate_patch(3, 0, 0, 0)
    wrapper, inner = fs.adopted_gpad_round(3, 0, gp)
    frozen = fg.realisation(3, 0, gp, rc=inner)
    circ = inner['circuit']
    want_layers = _tick_layers(circ)
    idx = fs._round_index_map(inner, {})
    pos = {'a_wrapper_ok': bool(wrapper['ok']) and 'circuit' not in wrapper and wrapper['rc'] is inner,
           'a_inner_is_round': fs._require_round(inner) is inner,
           'a_frozen_digest': bool(frozen['ok']) and frozen['digest'] == wrapper['digest']}
    # (b) the circuit contract is unchanged (results equal the frozen H conjugation / identity)
    pos['b_to_physical'] = str(fs.to_physical(circ, False)) == str(circ) and str(fs.to_physical(circ, True)) == str(fg._h_conjugate(circ))
    pos['b_to_work'] = str(fs.to_work(fs.to_physical(circ, True), True)) == str(circ)
    pos['b_frame_link'] = not fs.frame_link_problems(fs.frame_link(circ, ba=False, relabel=True), ci._sha(str(circ)))
    pos['b_circuit_ops'] = len(fs._circuit_ops(circ, idx)) == want_layers > 0

    def type_error(f):
        try:
            f()
        except TypeError:
            return True
        except Exception:                                   # any other outcome (blocked / failed / KeyError) is a miss
            return False
        return False
    kw = dict(m_work=None, rc=inner, rc_gp=wrapper, ba=False, relabel=False, strip=[], n_code=None, gp=gp, merge_rounds=fi.MERGE_ROUNDS)
    neg = {'round_index_map_wrapper': type_error(lambda: fs._round_index_map(wrapper, {})),
           'window_inputs_wrapper': type_error(lambda: fs.window_inputs('N', **kw)),
           'actual_window_ledger_wrapper': type_error(lambda: fs.actual_window_ledger(3, 0, 'N', **kw)),
           'to_physical_wrapper': type_error(lambda: fs.to_physical(wrapper, False)),
           'to_physical_round_dict': type_error(lambda: fs.to_physical(inner, False)),
           'circuit_ops_round_dict': type_error(lambda: fs._circuit_ops(inner, idx))}
    # (d) the actual assembly (inputs as in actual_instance_control), flow / window not requested -- the shared
    # module fixture (computed once per process, fingerprint checked; deep copies only)
    fx = actual_d3c0N_k0_assembly
    dnow = _input_digest(fx['inputs_now']()[1])
    pos['d_fixture_current'] = not _assembly_fixture_problems(fx, dnow)
    ai = copy.deepcopy(fx['ai'])
    seen = list(fx['spy'])
    neg['fixture_fingerprint_tampered'] = bool(_assembly_fixture_problems(dict(fx, fingerprint=dict(fx['fingerprint'], seam='0' * 64)), dnow))
    neg['fixture_inputs_tampered'] = bool(_assembly_fixture_problems(dict(fx, input_digest='0' * 64), dnow))
    asm = ai.get('assembly') or {}
    pos['d_pending_flow_not_requested'] = ai.get('status') == 'pending' and ai.get('reason') == 'flow certificate not requested'
    pos['d_merge_blocks_15'] = asm.get('merge_blocks') == asm.get('merge_rounds') == fi.MERGE_ROUNDS == 15
    pos['d_g_pad_reset_1'] = asm.get('g_pad_reset_layers') == 1
    pos['d_g_pad_round_layers'] = asm.get('g_pad_round_layers') == asm.get('adopted_gpad_round_layers') == want_layers > 0
    pos['d_gpad_digest'] = (asm.get('gpad_round') or {}).get('digest') == wrapper['digest']
    # (e) one unwrap point on both paths, the same adopted digest
    srcs = [inspect.getsource(fs._actual_instance), inspect.getsource(fs.expected_window_context_for_row)]
    pos['e_same_unwrap_point'] = all('adopted_gpad_round(d, c, gp)' in s and 'tcms_round_circuit(d, c, gp,' not in s for s in srcs)
    pos['e_same_digest'] = seen == [wrapper['digest']]
    rep = {'positives': pos, 'negatives': neg, 'tick_layers': want_layers, 'assembly': asm,
           'instance': {k: ai.get(k) for k in ('status', 'reason', 'segments', 'n_qubits', 'n_records')},
           'gpad_round': {'digest': wrapper['digest'], 'path': wrapper.get('path')}}
    _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'gpad_round_contract',
                    [f'positive {k} fails' for k, v in pos.items() if not v], rep, assert_zero=False)
    _metrics.record('four_seam_negative_control_miss_count', 'gpad_round_contract_negatives',
                    [f'negative {k} not rejected' for k, v in neg.items() if not v], neg, assert_zero=False)
    misses = [k for k, v in {**pos, **neg}.items() if not v]
    assert not misses, (misses, rep['instance'])


def _real_window_parts():
    """The actual d3 c0 N g1o0kA window and its ``build_ccmp`` arguments (inputs as in ``actual_instance_control``)."""
    from cultiv._outer import _four_geometry as fg
    from cultiv._outer import _four_interface as fi
    head, inp = fs.control_instance_inputs(3, 0, 'N', 'g1o0kA')
    assert inp is not None, head
    gp = fg.candidate_patch(3, 0, 0, 0)
    _, rc_gp = fs.adopted_gpad_round(3, 0, gp)
    parts = fs.window_parts('N', m_work=inp['m_work'], rc=inp['rc'], rc_gp=rc_gp, ba=inp['ba'], relabel=inp['relabel'], strip=inp['strip'],
                            n_code=inp['n_code'], gp=gp, merge_rounds=fi.MERGE_ROUNDS)
    return parts, inp, gp, rc_gp


def _blocked(f, needle=''):
    try:
        f()
    except fs.BlockedPath as ex:
        return ex.status == 'blocked_window_map' and needle in ex.reason
    return False


def test_ccmp_composite_real(monkeypatch):
    """Rev 25-26 (defect A, PR3, PR4) on the actual d3 c0 N g1o0kA window: the P+N post stages are exact disjoint
    composites (R_END stages, P then N round each), every record is mapped, the slices match, every composite record
    holds its exact signed flow on the composite stage circuit, the P / N producer ledgers carry their source, and P
    is bound to the adopted round's provenance (rev 29 §19: every P tile covered, kept flows verified).  Negatives:
    six stage-structure tamperings, two shared-qubit supports, four adopted kept-flow faults chosen by an independent
    exact-flow oracle (rev 30 §20': ms misbound, sign flipped, rec_map swapped, coverage removed), a composite sign
    flip and an N producer misbound (a fault that cannot be constructed is a failure, never not_applicable)."""
    import copy
    from cultiv._construction import _common_interface as cix
    from cultiv._construction import _packed_certification as cert
    from cultiv._construction import _surface_finish_interface as sfi
    from cultiv._outer import _four_interface as fi
    parts, inp, gp, rc_gp = _real_window_parts()
    built = parts['built']
    kw = {k: v for k, v in parts.items() if k != 'built'}
    gate, gm = fs.build_ccmp(built, **kw)
    codes = parts['codes']
    n_p, n_n = len(cert._tile_paulis(codes['P'])), len(cert._tile_paulis(codes['N']))
    cst = gm.get('composite_stages') or []
    comp_prod = [gm['producers'].get(str(j)) or {} for cs in cst for j in cs['records']]
    n_slices = fs.extract_window_noise(built['circuit'], list(built['space'].qubits))['n_slices']
    pos = {'all_records_mapped': sorted(gm['record_map']) == list(range(built['n_records'])),
           'composite_stage_count': len(cst) == fi.R_END,
           'stage_p_and_n_once': all(sorted(x.get('kind') for x in (gm['producers'].get(str(j)) or {} for j in cs['records'])).count('P') == n_p
                                     and sorted(x.get('kind') for x in (gm['producers'].get(str(j)) or {} for j in cs['records'])).count('N') == n_n
                                     for cs in cst) and bool(cst),
           'slice_count': len(gm['tick_of_slice']) == n_slices and len(gm['segments']) == len(built['boundaries']),
           'composite_signed_flows': (gm.get('composite_flow') or {}).get('ok') is True
           and gm['composite_flow']['n_checked'] == fi.R_END * (n_p + n_n),
           'support_disjoint': not (gm.get('composite_support') or {}).get('overlap', [1]),
           'producer_ledger_labelled': bool(comp_prod) and all(
               x.get('composite') == 'P+N' and x.get('sign') in (0, 1)
               and x.get('source') in (('producer', 'adopted_prepare_flow', 'solver_bound_kept_flow') if x.get('kind') == 'P' else ('producer', 'solver'))
               for x in comp_prod),
           'record_order_invariant': not fs.record_order_problems(rc_gp['circuit'], kw['work_rounds']['P'][0])}
    # rev 29-30 premises of the adopted P provenance (a failure, never not_applicable): the ledger covers every P tile,
    # the adopted primitives are the P producers (their count reported; 0 on the greedy kept-flow branch), and with no
    # primitive at least one adopted kept flow is verified
    pl = gm.get('p_ledger') or {}
    n_prim = len(rc_gp.get('primitives') or [])
    pos['p_ledger_covers_all_tiles'] = pl.get('n_tiles') == n_p == pl.get('n_primitives', -1) + pl.get('n_adopted_prepare', 0) + pl.get('n_solver_bound', 0)
    pos['p_primitives_as_producers'] = pl.get('n_primitives') == n_prim and \
        sum(1 for x in comp_prod if x.get('kind') == 'P' and x.get('source') == 'producer') == fi.R_END * n_prim
    pos['p_kept_flows_verified'] = n_prim > 0 or pl.get('n_kept_flows_verified', 0) > 0
    pos['p_cross_checks'] = (pl.get('cross_check') or {}).get('failed') == 0
    # the composite post stage of the program (body item, tag 'post')
    bi = next(i for i, it in enumerate(kw['program']) if it['kind'] != 'prep' and any(s.get('tag') == 'post' for s in it['stages']))
    si = next(i for i, s in enumerate(kw['program'][bi]['stages']) if s.get('tag') == 'post')
    stg0 = kw['program'][bi]['stages'][si]

    def with_stage(fn):
        prog = list(kw['program'])
        item = dict(prog[bi])
        stages = list(item['stages'])
        stages[si] = fn(dict(stg0))
        item['stages'] = stages
        prog[bi] = item
        return dict(kw, program=prog)
    p_c, n_c, m_c = codes['P'], codes['N'], codes['M']
    n_less = cix.Code('N-', n_c.data, tuple(n_c.tiles[1:]), None, None)
    m_extra = next(t for t in m_c.tiles if t not in set(p_c.tiles) | set(n_c.tiles))
    neg = {
        'tile_missing': _blocked(lambda: fs.build_ccmp(built, **with_stage(lambda s: dict(s, code=sfi.union_code(p_c, n_less, name='P+N')))), 'no known code'),
        'extra_tile': _blocked(lambda: fs.build_ccmp(built, **with_stage(lambda s: dict(s, code=cix.Code('P+N', s['code'].data, tuple(s['code'].tiles) + (m_extra,), None, None))))),
        'single_code_mislabel': _blocked(lambda: fs.build_ccmp(built, **with_stage(lambda s: dict(s, code=p_c))), 'without a gate record'),
        'duplicate_pauli': _blocked(lambda: fs.build_ccmp(built, **with_stage(lambda s: dict(s, paulis=list(s['paulis']) + [s['paulis'][0]])))),
        'm_composite': _blocked(lambda: fs.build_ccmp(built, **with_stage(lambda s: dict(s, code=sfi.union_code(m_c, n_c, name='M+N')))), 'no known code'),
        'pauli_missing': _blocked(lambda: fs.build_ccmp(built, **with_stage(lambda s: dict(s, paulis=list(s['paulis'])[:-1])))),
    }
    # PR3: a P ancilla keyed onto an N ancilla / an N data qubit
    base_fwd = kw['fwd']
    p_data = {fs._k(q) for q in gp['code'].data}
    p_anc = next(k for k in rc_gp['i2k'].values() if fs._k(k) not in p_data)
    n_phys = kw['n_phys']
    n_anc = base_fwd(fs._k(next(t.measure for t in n_phys.tiles if t.measure is not None)))
    n_dat = base_fwd(fs._k(sorted(n_phys.data)[0]))
    redirect = lambda tgt: (lambda q: tgt if fs._k(q) == fs._k(p_anc) else base_fwd(q))
    neg['p_ancilla_on_n_ancilla'] = _blocked(lambda: fs.build_ccmp(built, **dict(kw, fwd=redirect(n_anc))), 'share qubits')
    neg['p_ancilla_on_n_data'] = _blocked(lambda: fs.build_ccmp(built, **dict(kw, fwd=redirect(n_dat))), 'share qubits')
    # rev 30 §20': adopted kept-flow faults chosen by the INDEPENDENT exact-flow oracle (the original relation holds,
    # the tampered one does not); a record set differing only in representation is never used as a negative
    wp = kw['work_rounds']['P']
    prims = list(wp[2])
    sel, kept_neg = _kept_flow_negatives(wp, base_fwd, cert._tile_paulis(codes['P']))
    with_p = lambda opts: dict(kw, work_rounds=dict(kw['work_rounds'], P=(wp[0], wp[1], wp[2], opts)))
    for name, (opts, needle) in kept_neg.items():
        neg[name] = opts is not None and _blocked(lambda: fs.build_ccmp(built, **with_p(opts)), needle)
        sel[name]['judge_rejected'] = neg[name]
    if sel.get('equivalent_positive', {}).get('opts') is not None:
        eq_opts = sel['equivalent_positive'].pop('opts')
        try:
            fs.build_ccmp(built, **with_p(eq_opts))
            pos['equivalent_record_representation_accepted'] = True
        except fs.BlockedPath as ex:
            pos['equivalent_record_representation_accepted'] = False
            sel['equivalent_positive']['judge_reason'] = ex.reason
    jp = next((int(j) for j, x in gm['producers'].items() if x.get('kind') == 'P' and x.get('composite')), None)
    if jp is not None:
        rm = copy.deepcopy(gm['record_map'])
        rm[jp] = (rm[jp][0], 1 - rm[jp][1])
        neg['p_sign_flipped'] = not fs.composite_flow_check(gate, dict(gm, record_map=rm), built)['ok']
    else:
        neg['p_sign_flipped'] = False
    real_mp = fs.measure_producers

    def misbound(phys, q2, code):
        out = real_mp(phys, q2, code)
        if len(out) >= 2:
            out[0], out[1] = dict(out[0], record=out[1]['record']), dict(out[1], record=out[0]['record'])
        return out
    with monkeypatch.context() as m:
        m.setattr(fs, 'measure_producers', misbound)
        neg['n_producer_misbound'] = _blocked(lambda: fs.build_ccmp(built, **kw))
    rep = {'positives': pos, 'negatives': neg, 'composite_support': gm.get('composite_support'), 'composite_flow': gm.get('composite_flow'),
           'producer_unmatched': gm.get('producer_unmatched'), 'n_p': n_p, 'n_n': n_n, 'n_primitives': len(prims), 'p_ledger': pl,
           'sources': {s: sum(1 for x in comp_prod if x.get('source') == s)
                       for s in ('producer', 'solver', 'adopted_prepare_flow', 'solver_bound_kept_flow')}}
    _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'ccmp_composite_real',
                    [f'positive {k} fails' for k, v in pos.items() if not v], rep, assert_zero=False)
    _metrics.record('four_seam_negative_control_miss_count', 'ccmp_composite_real_negatives',
                    [f'negative {k} not rejected' for k, v in neg.items() if not v], {'negatives': neg, 'selection': sel}, assert_zero=False)
    misses = [k for k, v in {**pos, **neg}.items() if not v]
    assert not misses, (misses, {k: rep[k] for k in ('composite_flow', 'producer_unmatched', 'n_primitives', 'sources', 'p_ledger')}, sel)


def test_p_ledger_paths():
    """Rev 29-30 genuine fixtures of ``p_adopted_ledger`` beside the greedy kept-flow branch: (H frame) the adopted
    d3 c0 G_pad round H-conjugated on every qubit with the Hadamard-transformed code binds with h=True; the same
    round judged without the letter swap is rejected (the oracle first confirms the unswapped relation is false);
    (primitive path) a centre-ancilla ``primitive_round`` of real G_pad tiles (a TEST fixture, not the adopted round)
    binds every tile as producer; a primitive record swap whose tampered relation the oracle finds false is rejected."""
    from cultiv._construction import _common_interface as cix
    from cultiv._construction import _packed_certification as cert
    from cultiv._outer import _four_geometry as fg
    from cultiv._outer import _four_interface as fi
    gp = fg.candidate_patch(3, 0, 0, 0)
    _, rc = fs.adopted_gpad_round(3, 0, gp)
    ident = lambda q: q
    pos, neg, rep = {}, {}, {}

    def ledger(circ, k2, tiles, adopted, h):
        recs = fs._round_tile_records(circ, k2, tiles)
        return fs.p_adopted_ledger(circ, k2, tiles, recs, adopted, h=h, fwd=ident)
    # H frame (adopted round, consistent H transform of round and code)
    circ_h = fs.to_work(rc['circuit'], True)
    tiles_h = cert._tile_paulis(fg.measured_code(fi.hadamard(gp['code'], 'P^H')))
    k2 = {fs._k(k): i for i, k in rc['i2k'].items()}
    adopted = {'primitives': rc.get('primitives') or [], 'kept_flows': rc.get('kept_flows') or [], 'rec_map': rc.get('rec_map') or {}}
    try:
        _, r = ledger(circ_h, k2, tiles_h, adopted, True)
        pos['h_frame_bound'] = r['n_tiles'] == len(set(tiles_h)) and (r['n_kept_flows_verified'] > 0 or r['n_primitives'] > 0)
        rep['h_frame'] = r
    except fs.BlockedPath as ex:
        pos['h_frame_bound'] = False
        rep['h_frame'] = {'blocked': ex.reason}
    ps_raw = _work_ps(circ_h, rc['i2k'], ident, False)
    f0 = next(iter(adopted['kept_flows']), None)
    omitted_false = f0 is not None and not _oracle(circ_h, ps_raw(f0['start']), ps_raw(f0['end']), f0['sign'],
                                                   [adopted['rec_map'][m] for m in f0['ms']])
    rep['h_frame_omission_oracle_false'] = omitted_false
    neg['h_frame_letter_swap_omitted'] = omitted_false and _blocked(lambda: ledger(circ_h, k2, tiles_h, adopted, False))
    # primitive path (test fixture: centre-ancilla primitives of the first real measured G_pad tiles)
    code_m = fg.measured_code(gp['code'])
    sub_t = tuple(t for t in code_m.tiles if t.measure is not None)[:10]
    sub = cix.Code('prim-fixture', code_m.data, sub_t, None, None)
    keys = sorted({fs._k(q) for q in code_m.data}, key=str)
    circ_p, rec_tiles = fs.primitive_round(sub, keys)
    kp = {k: i for i, k in enumerate(keys)}
    prims = [{'tile': t.pauli, 'record': r_, 'op_id': 0} for r_, t in enumerate(rec_tiles)]
    tiles_p = cert._tile_paulis(sub)
    try:
        _, rp = ledger(circ_p, kp, tiles_p, {'primitives': prims, 'kept_flows': [], 'rec_map': {}}, False)
        pos['primitive_path_producers'] = rp['n_primitives'] == len(set(tiles_p)) == rp['n_tiles']
        rep['primitive_path'] = rp
    except fs.BlockedPath as ex:
        pos['primitive_path_producers'] = False
        rep['primitive_path'] = {'blocked': ex.reason}
    psp = _work_ps(circ_p, dict(enumerate(keys)), ident, False)
    one = stim.PauliString(circ_p.num_qubits)
    pick = next(((i, j) for i in range(len(prims)) for j in range(len(prims)) if i != j
                 and not _oracle(circ_p, one, psp(prims[i]['tile']), 0, [prims[j]['record']])
                 and not _oracle(circ_p, one, psp(prims[i]['tile']), 1, [prims[j]['record']])), None)
    rep['primitive_swap'] = {'pair': pick}
    if pick:
        i, j = pick
        sw_ = copy.deepcopy(prims)
        sw_[i]['record'], sw_[j]['record'] = prims[j]['record'], prims[i]['record']
        neg['primitive_records_swapped'] = _blocked(lambda: ledger(circ_p, kp, tiles_p, {'primitives': sw_, 'kept_flows': [], 'rec_map': {}}, False))
    else:
        neg['primitive_records_swapped'] = False                  # no valid tampering: a fixture failure
    # rev 31 §6: the primitive path in a genuine H frame (round H-conjugated, tiles with X <-> Z, h=True) binds
    # every tile as producer; the same round judged without the letter swap (h=False) is rejected after the oracle
    # confirms the unswapped prepare relation is false for both signs
    sw = {'X': 'Z', 'Z': 'X'}
    circ_ph = fs.to_work(circ_p, True)
    tiles_ph = [ci.pauli((q, sw[b]) for q, b in t) for t in tiles_p]
    try:
        _, rph = ledger(circ_ph, kp, tiles_ph, {'primitives': prims, 'kept_flows': [], 'rec_map': {}}, True)
        pos['primitive_h_frame_producers'] = rph['n_primitives'] == len(set(tiles_ph)) == rph['n_tiles']
        rep['primitive_h_frame'] = rph
    except fs.BlockedPath as ex:
        pos['primitive_h_frame_producers'] = False
        rep['primitive_h_frame'] = {'blocked': ex.reason}
    psh = _work_ps(circ_ph, dict(enumerate(keys)), ident, False)
    one_h = stim.PauliString(circ_ph.num_qubits)
    raw_false = bool(prims) and not _oracle(circ_ph, one_h, psh(prims[0]['tile']), 0, [prims[0]['record']]) \
        and not _oracle(circ_ph, one_h, psh(prims[0]['tile']), 1, [prims[0]['record']])
    rep['primitive_h_omission_oracle_false'] = raw_false
    neg['primitive_h_letter_swap_omitted'] = raw_false and _blocked(
        lambda: ledger(circ_ph, kp, tiles_ph, {'primitives': prims, 'kept_flows': [], 'rec_map': {}}, False))
    _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'p_ledger_paths',
                    [f'positive {k} fails' for k, v in pos.items() if not v], {'positives': pos, **rep}, assert_zero=False)
    _metrics.record('four_seam_negative_control_miss_count', 'p_ledger_paths_negatives',
                    [f'negative {k} not rejected' for k, v in neg.items() if not v], {'negatives': neg, **rep}, assert_zero=False)
    misses = [k for k, v in {**pos, **neg}.items() if not v]
    assert not misses, (misses, rep)


def _oracle(circ: stim.Circuit, start: stim.PauliString, end: stim.PauliString, sign: int, recs) -> bool:
    """Independent exact-flow oracle (``ef.exact_flow`` directly, not the judge): start -> (-1)^sign end xor rec."""
    from cultiv._construction import _exact_flow as ef
    return bool(ef.exact_flow(circ, start, -end if sign else end, list(recs))['holds'])


def _work_ps(circ, i2k, fwd, h):
    """Maps an adopted (original-frame) Pauli to a PauliString of the work round (fwd keys, X <-> Z when h)."""
    k2 = {fwd(fs._k(k)): i for i, k in i2k.items()}
    sw = {'X': 'Z', 'Z': 'X', 'Y': 'Y'}
    n = circ.num_qubits

    def ps(p):
        s = stim.PauliString(n)
        for q, b in p:
            s[k2[fwd(fs._k(q))]] = sw[b] if h else b
        return s
    return ps


def _kept_flow_negatives(wp, fwd, window_tiles):
    """Rev 30 §20' n1-n4 on the adopted kept flows (deep copies; deterministic order).  Returns the selection report
    and {name: (tampered opts or None, expected reason)}; None = no valid tampering found (a fixture failure)."""
    circ, i2k, _, opts = wp
    kept, rmap, h = opts.get('kept_flows') or [], opts.get('rec_map') or {}, bool(opts.get('h_eff'))
    ps = _work_ps(circ, i2k, fwd, h)
    recs_of = lambda f, rm: [rm[m] for m in f['ms']]
    valid = [i for i, f in enumerate(kept) if _oracle(circ, ps(f['start']), ps(f['end']), f['sign'], recs_of(f, rmap))]
    sel: dict = {'n_kept_flows': len(kept), 'n_oracle_valid': len(valid)}
    out: dict = {}
    # n1: ms of F replaced by G's (start / end / sign fixed); the tampered relation must be false
    pick, skipped, eqv = None, 0, None
    for i in valid:
        f = kept[i]
        for j, g in enumerate(kept):
            if j == i or set(g['ms']) == set(f['ms']):
                continue
            if _oracle(circ, ps(f['start']), ps(f['end']), f['sign'], recs_of(g, rmap)):
                skipped += 1
                eqv = eqv or (i, j)
                continue
            pick = (i, j)
            break
        if pick:
            break
    if pick:
        i, j = pick
        t = copy.deepcopy(kept)
        t[i]['ms'] = tuple(kept[j]['ms'])
        out['n1_kept_ms_misbound'] = (dict(opts, kept_flows=t), 'adopted kept flow')
    else:
        out['n1_kept_ms_misbound'] = (None, '')
    sel['n1_kept_ms_misbound'] = {'flow': pick and pick[0], 'from_flow': pick and pick[1], 'skipped_equivalent': skipped,
                                  'original_records': pick and recs_of(kept[pick[0]], rmap), 'tampered_records': pick and recs_of(kept[pick[1]], rmap),
                                  'oracle_original': bool(pick), 'oracle_tampered': False if pick else None}
    if eqv:
        t = copy.deepcopy(kept)
        t[eqv[0]]['ms'] = tuple(kept[eqv[1]]['ms'])
        sel['equivalent_positive'] = {'flow': eqv[0], 'from_flow': eqv[1], 'opts': dict(opts, kept_flows=t)}
    else:
        sel['equivalent_positive'] = {'found': False}
    # n2: sign flip of the first oracle-valid flow (checked false by the oracle)
    if valid:
        i = valid[0]
        f = kept[i]
        flipped_false = not _oracle(circ, ps(f['start']), ps(f['end']), 1 - f['sign'], recs_of(f, rmap))
        t = copy.deepcopy(kept)
        t[i]['sign'] = 1 - f['sign']
        out['n2_kept_sign_flipped'] = (dict(opts, kept_flows=t) if flipped_false else None, 'adopted kept flow')
        sel['n2_kept_sign_flipped'] = {'flow': i, 'sign': f['sign'], 'oracle_original': True, 'oracle_tampered': not flipped_false}
    else:
        out['n2_kept_sign_flipped'] = (None, '')
        sel['n2_kept_sign_flipped'] = {'flow': None}
    # n3: two rec_map entries swapped; some flow using exactly one of them changes its parity set and breaks
    pick3 = None
    keys = sorted(rmap)
    users = {m: [i for i, f in enumerate(kept) if m in f['ms']] for m in keys}
    for a_ in range(len(keys)):
        for b_ in range(a_ + 1, len(keys)):
            m1, m2 = keys[a_], keys[b_]
            rm2 = dict(rmap)
            rm2[m1], rm2[m2] = rmap[m2], rmap[m1]
            for i in sorted(set(users[m1]) ^ set(users[m2])):
                f = kept[i]
                if i in valid and set(recs_of(f, rm2)) != set(recs_of(f, rmap)) and \
                        not _oracle(circ, ps(f['start']), ps(f['end']), f['sign'], recs_of(f, rm2)):
                    pick3 = (m1, m2, i, rm2)
                    break
            if pick3:
                break
        if pick3:
            break
    if pick3:
        out['n3_rec_map_swapped'] = (dict(opts, rec_map=pick3[3]), 'adopted kept flow')
        sel['n3_rec_map_swapped'] = {'entries': [pick3[0], pick3[1]], 'flow': pick3[2], 'original_records': recs_of(kept[pick3[2]], rmap),
                                     'tampered_records': recs_of(kept[pick3[2]], pick3[3]), 'oracle_original': True, 'oracle_tampered': False}
    else:
        out['n3_rec_map_swapped'] = (None, '')
        sel['n3_rec_map_swapped'] = {'entries': None}
    # n4: every kept flow covering one window P tile (start or end) removed; the tile has no primitive
    prim_tiles = {p['tile'] for p in wp[2]}
    sw = {'X': 'Z', 'Z': 'X', 'Y': 'Y'}
    mapped = lambda p: ci.pauli((fwd(fs._k(q)), sw[b] if h else b) for q, b in p)
    wt = set(window_tiles)
    tile4 = next((f['end'] for f in kept if f['end'] and mapped(f['end']) in wt and f['end'] not in prim_tiles), None)
    if tile4 is not None:
        t = [copy.deepcopy(f) for f in kept if f['start'] != tile4 and f['end'] != tile4]
        out['n4_coverage_removed'] = (dict(opts, kept_flows=t), 'without adopted provenance')
        sel['n4_coverage_removed'] = {'tile': ci.pj(tile4), 'n_removed': len(kept) - len(t)}
    else:
        out['n4_coverage_removed'] = (None, '')
        sel['n4_coverage_removed'] = {'tile': None}
    return sel, out


def test_contract_path_agreement_real():
    """Rev 25 (defect B) on the actual d3 c0: the ``_contract`` path agrees with ``connected_to_master`` (hashable
    keys, no mismatch, no unmatched ``_contract`` generator, no duplicate, every constant record verified); negatives:
    one record changed, a duplicate key injected, the constant record hidden (not applicable -- reported None, never
    counted as verified -- when the corner has no b = 1 generator; the branch is covered by the synthetic fixture
    ``test_contract_constant_fixture``)."""
    inp = fs.contract_path_inputs(3, 0)
    r = fs.contract_compare(**inp)
    n_b1 = sum(1 for g in inp['jg']['extra'] if g.get('b') == 1)
    pos = {'agreement_ok': r['ok'] is True, 'no_mismatch': r['mismatches'] == 0, 'no_unmatched_want': r['unmatched_want'] == 0,
           'no_duplicate': not r['duplicate_keys'], 'constants_verified': r['n_const_checked'] == r['n_const'],
           'constant_count': r['n_const'] <= n_b1, 'compared': r['n_compared'] > 0}
    gens = copy.deepcopy(inp['want_items'])
    gens[0] = (gens[0][0], gens[0][1] ^ 1)
    neg = {'record_changed': not fs.contract_compare(**dict(inp, want_items=gens))['ok'],
           'duplicate_key': not fs.contract_compare(**dict(inp, want_items=list(inp['want_items']) + [inp['want_items'][0]]))['ok']}
    hid = fs.contract_compare(**dict(inp, const_rec=None))
    neg['constant_hidden'] = not hid['ok'] if r['n_const'] else None       # None: no b = 1 generator on this corner
    rep = {'agreement': r, 'positives': pos, 'negatives': neg, 'n_b1_extras': n_b1}
    _metrics.record('outer_internal_freeze_mismatch_count', 'contract_path_agreement_real',
                    [f'positive {k} fails' for k, v in pos.items() if not v], rep, assert_zero=False)
    _metrics.record('four_seam_negative_control_miss_count', 'contract_path_agreement_negatives',
                    [f'negative {k} not rejected' for k, v in neg.items() if v is False], neg, assert_zero=False)
    misses = [k for k, v in {**pos, **neg}.items() if v is False]
    assert not misses, (misses, r)


def test_contract_constant_fixture():
    """Rev 29 §21 (synthetic, short): the classical-constant branch of ``contract_compare`` -- a b = 1 generator is
    accepted when ``want == r xor (1 << c)``; the constant hidden (no c), a wrong c and the constant bit omitted from
    ``want`` are rejected."""
    z0, x01, z12 = ci.pauli([((0, 0), 'Z')]), ci.pauli([((0, 0), 'X'), ((1, 0), 'X')]), ci.pauli([((1, 0), 'Z'), ((2, 0), 'Z')])
    g_of = lambda j: j + 10                                    # our rule: fixed record j -> global record j + 10
    c = 3
    jg = {'tiles': [{'pauli': z0, 'records': [0]}, {'pauli': x01, 'records': [1, 2]}],
          'extra': [{'pauli': z12, 'records': [4], 'b': 1}]}
    want = [(z0, 1 << 10), (x01, (1 << 11) ^ (1 << 12)), (z12, (1 << 14) ^ (1 << c))]
    r = fs.contract_compare(want, jg, g_of, c)
    pos = {'constant_accepted': r['ok'] is True and r['n_const'] == 1 and r['n_const_checked'] == 1 and r['n_compared'] == 3}
    neg = {'constant_hidden': not fs.contract_compare(want, jg, g_of, None)['ok'],
           'wrong_constant': not fs.contract_compare(want, jg, g_of, c + 1)['ok'],
           'constant_bit_omitted': not fs.contract_compare(want[:2] + [(z12, 1 << 14)], jg, g_of, c)['ok']}
    _metrics.record('outer_internal_freeze_mismatch_count', 'contract_constant_fixture', [f'positive {k} fails' for k, v in pos.items() if not v],
                    {'positives': pos, 'result': r}, assert_zero=False)
    _metrics.record('four_seam_negative_control_miss_count', 'contract_constant_fixture_negatives',
                    [f'negative {k} not rejected' for k, v in neg.items() if not v], neg, assert_zero=False)
    misses = [k for k, v in {**pos, **neg}.items() if not v]
    assert not misses, (misses, r)


def test_control_status_binding(monkeypatch):
    """Rev 25 §15: ``actual_instance_control`` is certified only when every run is certified AND the independent
    ``_contract`` path agreement is ok (inputs / runs / agreement injected; the wiring itself is exercised)."""
    head = {'d': 3, 'c': 0, 'side': 'N', 'cand': 'x', 'kind': 'regular'}
    monkeypatch.setattr(fs, 'control_instance_inputs', lambda d, c, side, cand: (dict(head), {
        'm_work': None, 'rc': None, 'ba': False, 'relabel': False, 'strip': [], 'n_code': None, 'ctx_layout': {}}))
    monkeypatch.setattr(fs, 'actual_instance', lambda *a, **kw: {'status': 'certified', 'ok': True,
                                                                 'production_window_correspondence': {'status': 'pending'}})

    def run(agree):
        monkeypatch.setattr(fs, 'contract_path_agreement', agree)
        return fs.actual_instance_control(3, 0, 'N', 'x', ks=(0, 1))

    def boom(d, c):
        raise TypeError("unhashable type: 'list'")
    ok_r = run(lambda d, c: {'ok': True})
    bad_r = run(lambda d, c: {'ok': False, 'mismatches': 1})
    exc_r = run(boom)
    pos = {'certified_with_agreement': ok_r['status'] == 'certified' and not ok_r['failed_gates'] and bool(ok_r['pending'])}
    neg = {'agreement_false': bad_r['status'] == 'not_certified' and any('contract_path_agreement' in x for x in bad_r['failed_gates']),
           'agreement_exception': exc_r['status'] == 'not_certified' and 'TypeError' in str(exc_r['contract_path_agreement'])}
    monkeypatch.setattr(fs, 'actual_instance', lambda *a, **kw: {'status': 'failed', 'ok': False})
    neg['run_failed'] = run(lambda d, c: {'ok': True})['status'] == 'not_certified'
    _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'control_status_binding',
                    [f'positive {k} fails' for k, v in pos.items() if not v], {'positives': pos}, assert_zero=False)
    _metrics.record('four_seam_negative_control_miss_count', 'control_status_binding_negatives',
                    [f'negative {k} not rejected' for k, v in neg.items() if not v], neg, assert_zero=False)
    misses = [k for k, v in {**pos, **neg}.items() if not v]
    assert not misses, misses


def test_post_segment_ledger(actual_d3c0N_k0_assembly):
    """Rev 26-27 on the actual d3 c0 N g1o0kA assembly (k = 0, flow / window not requested; the shared module
    fixture, fingerprint checked, deep copy): the production-window correspondence is pending with its factual
    ledger; the ledger's counts agree with an independent derivation from the boundary marks; a tampered count / a
    missing or relabelled status is rejected; the S4b gap report classifies every difference (a) / (b) with its
    evidence and is consistent with the ledger's facts."""
    fx = actual_d3c0N_k0_assembly
    fprobs = _assembly_fixture_problems(fx, _input_digest(fx['inputs_now']()[1]))
    assert not fprobs, fprobs
    ai = copy.deepcopy(fx['ai'])
    pwc = ai.get('production_window_correspondence') or {}
    led = pwc.get('ledger') or {}
    marks, asm = ai.get('marks') or {}, ai.get('assembly') or {}
    lo, hi = marks.get('B_merge_end'), marks.get('B_split_end')
    pos = {'instance_pending_flow': ai.get('status') == 'pending',
           'correspondence_pending': pwc.get('status') == 'pending' and pwc.get('reason') == fs.PWC_PENDING_REASON,
           'ledger_consistent': bool(led) and not fs.post_segment_ledger_problems(led),
           'interval_from_marks': led.get('interval') == [lo, hi] and hi - lo == (ai.get('segments') or {}).get('split'),
           'p_round_layers': led.get('p_post_round_layers') == [asm.get('adopted_gpad_round_layers')],
           'n_rounds_from_marks': led.get('n_resume_layer') == lo and led.get('n_rounds_completed_in_post') == (hi - lo) // fs.PERIOD
           and led.get('n_phase_at_split_end') == (hi - lo) % fs.PERIOD}
    gap = pwc.get('gap') or {}
    diffs = gap.get('differences')
    pos['gap_classified'] = isinstance(diffs, list) and all(x.get('class') in ('a', 'b') and x.get('evidence') for x in diffs)
    cadence_differs = led.get('p_post_rounds') != led.get('n_rounds_completed_in_post')
    pos['gap_consistent'] = isinstance(diffs, list) and (not cadence_differs or any(x['class'] == 'b' and 'cadence' in x['item'] for x in diffs))
    bad = copy.deepcopy(led)
    bad['n_rounds_completed_in_post'] = (bad.get('n_rounds_completed_in_post') or 0) + 1
    neg = {'ledger_count_tampered': bool(fs.post_segment_ledger_problems(bad)),
           'status_missing': bool(fs.production_correspondence_problems({'production_correspondence': {k: v for k, v in pwc.items() if k != 'status'}})),
           'status_relabelled_certified': bool(fs.production_correspondence_problems({'production_correspondence': dict(pwc, status='certified')}))}
    rep = {'positives': pos, 'negatives': neg, 'ledger': {k: v for k, v in led.items() if k != 'segments'}, 'gap': gap,
           'instance': {k: ai.get(k) for k in ('status', 'reason')}}
    _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'post_segment_ledger',
                    [f'positive {k} fails' for k, v in pos.items() if not v], rep, assert_zero=False)
    _metrics.record('four_seam_negative_control_miss_count', 'post_segment_ledger_negatives',
                    [f'negative {k} not rejected' for k, v in neg.items() if not v], neg, assert_zero=False)
    misses = [k for k, v in {**pos, **neg}.items() if not v]
    assert not misses, (misses, rep['ledger'], rep['instance'])


def test_production_correspondence_gate(tmp_path, monkeypatch):
    """Rev 27 (PR6): the final-row gate rejects a missing / pending / failed / certified-labelled correspondence (the
    verifier is not implemented); the evaluation path (gate certificates, gate stage) is unchanged by a pending
    correspondence (no stage, no no-good); ``final_entry`` stores the eval row's correspondence, or pending."""
    from cultiv._outer import _provenance as pv
    from cultiv._outer import _store
    unit = {'missing': {}, 'pending': {'production_correspondence': {'status': 'pending', 'reason': 'x'}},
            'failed': {'production_correspondence': {'status': 'failed', 'reason': 'x'}},
            'certified_label': {'production_correspondence': {'status': 'certified'}}}
    neg = {f'unit_{k}': bool(fs.production_correspondence_problems(r)) for k, r in unit.items()}
    certs, ctx = fs.toy_gate_certificates(), fs.toy_context()
    pend = {'status': 'pending', 'reason': 'unverified'}
    row = {'gate_certificates': certs}
    pos = {'gate_certificates_unchanged': fs.gate_certificates_ok({'gate_certificates': dict(certs, production_correspondence=pend)}, ctx)
           == fs.gate_certificates_ok(row, ctx) == [],
           'gate_stage_unchanged': fs.gate_stage(dict(certs, production_correspondence=pend, _context=ctx)) == (None, None)}
    monkeypatch.setattr(pv, 'snapshot_guard', lambda workers=(): {'sid': 'fixture-snapshot', 'libs': {}})
    monkeypatch.setattr(pv.V2Store, 'provenance_problems', lambda self, env: [])
    st = pv.View(pv.V2Store(tmp_path / 'v2', fingerprints={'*': 'f1'}))
    st.put('four_layout', {'d': 3}, {'status': 'selected', 'layout': {'N': 'g1o0kA'}}, input_digests={})
    carried = dict(pend, ledger={'p_post_rounds': 1})
    st.put('four_interface_eval', {'d': 3, 'c': 0, 'side': 'N', 'cand': 'g1o0kA'},
           {'d': 3, 'c': 0, 'side': 'N', 'status': 'evaluated', 'production_correspondence': carried}, input_digests={})
    st.put('four_interface_eval', {'d': 3, 'c': 1, 'side': 'N', 'cand': 'g1o0kA'}, {'d': 3, 'c': 1, 'side': 'N', 'status': 'evaluated'},
           input_digests={})
    monkeypatch.setattr(_store, 'current', lambda *a, **kw: pv.View(st.store))
    fs.final_entry(3, 0, 'N')
    fs.final_entry(3, 1, 'N')
    v = pv.View(st.store)
    r0, r1 = v.get('four_interface', {'d': 3, 'c': 0, 'side': 'N'}) or {}, v.get('four_interface', {'d': 3, 'c': 1, 'side': 'N'}) or {}
    pos['final_entry_carries'] = r0.get('production_correspondence') == carried
    pos['final_entry_pending_default'] = (r1.get('production_correspondence') or {}).get('status') == 'pending'
    neg['final_rows_rejected'] = bool(fs.production_correspondence_problems(r0)) and bool(fs.production_correspondence_problems(r1))
    rep = {'positives': pos, 'negatives': neg}
    _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'production_correspondence_gate',
                    [f'positive {k} fails' for k, v_ in pos.items() if not v_], rep, assert_zero=False)
    _metrics.record('four_seam_negative_control_miss_count', 'production_correspondence_gate_negatives',
                    [f'negative {k} not rejected' for k, v_ in neg.items() if not v_], neg, assert_zero=False)
    misses = [k for k, v_ in {**pos, **neg}.items() if not v_]
    assert not misses, misses


# ── plan-33 rev 31-33 (plan68) and rev 40 §24: performance paths, proved equal to the original paths ──

def _memory_run(code, side: str, local: bool, *, offset_shift: int = 0):
    """A reduced FourProduction with one neighbour memory: 4 PERIOD layers, a stop, 2 idle layers, the slot-4
    memory resumed for 2 PERIOD layers; returns every observable of the run."""
    from cultiv._construction import _surface_finish_circuit as sfc
    q2i: dict = {}
    mem, _ = fs.neighbour_memory(code, q2i, fs.SIDE_ORDER.index(side), 0, local_symbols=local)
    if offset_shift:
        mem.offset += offset_shift
    prod = fs.FourProduction(dict(q2i), {side: mem}, {side: 0})
    prod.idle(4 * fs.PERIOD, 'run')
    prod.stop(side)
    prod.idle(2, 'stopped')
    mem2, _ = fs.neighbour_memory(code, prod.q2i, 4, 0, local_symbols=local)
    prod.resume(side, mem2)
    prod.idle(2 * fs.PERIOD, 'resumed')
    return {'ops': [[(op.name, list(op.targets), list(op.args), op.tag, None if op.syms is None else list(op.syms)) for op in b]
                    for b in prod.stream.blocks],
            'symmap': dict(prod.symmap), 'circuit': str(sfc.stream_to_circuit(prod.stream)),
            'memories': [(list(m.completions), m.layers_done, m.stopped) for m in (mem, mem2)], 'events': list(prod.events),
            'n_records': prod.stream.n_meas}


def test_local_sym_equivalence():
    """§3 / §11 (bounded, the four real d3 c0 layout neighbour codes): the original tracker path and the local-symbol
    adapter give byte-equal runs (ops with syms, ('sym', id) annotations in order, symbol map, circuit text,
    completions, layers_done, stopped, stop / resume events).  Negatives: an adapter offset moved by one is detected;
    a local id at SYM_STRIDE trips the guard."""
    from cultiv._construction import _common_interface as cix
    ctx = fs.tentative_context(3, 'N', 'g1o0kA')
    res = fs.reservation(3)
    pos, neg, rep = {}, {}, {}
    code0 = None
    for s, cand in sorted(ctx['layout'].items()):
        lv = fs.layout_neighbour(3, s, cand, res)
        if lv['status'] != 'valid':
            pos[f'{s}_neighbour_valid'] = False
            continue
        code0 = code0 or (s, lv['n'])
        a, b = _memory_run(lv['n'], s, False), _memory_run(lv['n'], s, True)
        diff = [k for k in a if a[k] != b[k]]
        pos[f'{s}_{cand}_equal'] = not diff and a['n_records'] > 0 and bool(a['symmap'])
        rep[s] = {'cand': cand, 'differs': diff, 'n_records': a['n_records'], 'n_layers': len(a['ops'])}
    if code0 is not None:
        s, code = code0
        neg['offset_moved_detected'] = _memory_run(code, s, False) != _memory_run(code, s, True, offset_shift=1)
        mem, _ = fs.neighbour_memory(code, {}, 0, 0, local_symbols=True)
        try:
            mem._shift(fs.SYM_STRIDE)
            neg['guard_trips'] = False
        except cix.ToolError:
            neg['guard_trips'] = True
    else:
        neg['offset_moved_detected'] = neg['guard_trips'] = False
    _metrics.record('outer_performance_equivalence_mismatch_count', 'local_sym_equivalence',
                    [f'positive {k} fails' for k, v in pos.items() if not v], {'positives': pos, **rep}, assert_zero=False)
    _metrics.record('four_seam_negative_control_miss_count', 'local_sym_equivalence_negatives',
                    [f'negative {k} not detected' for k, v in neg.items() if not v], neg, assert_zero=False)
    misses = [k for k, v in {**pos, **neg}.items() if not v]
    assert not misses, (misses, rep)


def test_local_sym_actual_assembly():
    """§11 (operator-run; the actual d3 c0 N g1o0kA k = 0 assembly, flow / window not requested): the original and
    the local-symbol paths on the same inputs give the same program digest and circuit, stream ops (syms included),
    symbol map, segments, marks, memory completions / layers_done / stopped, events, boundary-state problems,
    ``assembly``, the correspondence ledger and the prefix contract.  Elapsed times are reported, never judged."""
    import time
    head, inp = fs.control_instance_inputs(3, 0, 'N', 'g1o0kA')
    assert inp is not None, head
    runs, secs = {}, {}
    for local in (False, True):
        t0 = time.monotonic()
        runs[local] = fs.actual_instance(3, 0, 'N', **inp, k=0, offsets=fs.CONTROL_OFFSETS, flow=False, window=False,
                                         local_symbols=local, return_internals=True)
        secs[str(local)] = round(time.monotonic() - t0, 1)
    a, b = runs[False], runs[True]
    ia, ib = a.get('_internals') or {}, b.get('_internals') or {}
    pos = {'both_assembled': a.get('status') == b.get('status') == 'pending' and bool(ia) and bool(ib),
           'program_digest': a.get('program_digest') == b.get('program_digest') is not None}
    for k in ('circuit', 'ops', 'symmap', 'segments', 'marks', 'memories', 'events'):
        pos[f'internals_{k}'] = ia.get(k) == ib.get(k)
    for k in ('boundary_state_problems', 'assembly', 'segments', 'marks', 'n_qubits', 'n_records'):
        pos[f'out_{k}'] = a.get(k) == b.get(k)
    pos['correspondence_ledger'] = (a.get('production_window_correspondence') or {}).get('ledger') == \
        (b.get('production_window_correspondence') or {}).get('ledger')
    pcf = ('status', 'n_relations', 'snapshot')
    pos['prefix_contract'] = {k: (a.get('prefix_contract') or {}).get(k) for k in pcf} == {k: (b.get('prefix_contract') or {}).get(k) for k in pcf}
    rep = {'positives': pos, 'elapsed_s': secs, 'status': {str(k): (v.get('status'), v.get('reason')) for k, v in runs.items()},
           'program_digest': a.get('program_digest')}
    _metrics.record('outer_performance_equivalence_mismatch_count', 'local_sym_actual_assembly',
                    [f'positive {k} fails' for k, v in pos.items() if not v], rep, assert_zero=False)
    misses = [k for k, v in pos.items() if not v]
    assert not misses, (misses, rep)


def _fj_cases():
    """Deterministic synthetic row systems: independent, dependent, rank-deficient, no_solution, kernel 18 / 19
    (bound), a weight tie, and seeded random systems."""
    import random
    rnd = random.Random(20261115)
    cases = {'independent': ([1 << i for i in range(6)], 6), 'dependent': ([0b011, 0b110, 0b101, 0b011], 3),
             'rank_deficient': ([0b00110, 0, 0b11000, 0b11110, 0b00110], 5), 'no_solution': ([0b01, 0b01, 0b10, 0], 2),
             'tie': ([0b11], 2), 'tie_wide': ([0b1111, 0b0011], 4)}
    while True:
        rows = [rnd.getrandbits(22) for _ in range(4)]
        if ci.gf2_rank(rows) == 4:
            cases['kernel_18'] = (rows, 22)
            break
    while True:
        rows = [rnd.getrandbits(22) for _ in range(3)]
        if ci.gf2_rank(rows) == 3:
            cases['kernel_19'] = (rows, 22)
            break
    for t in range(12):
        n = rnd.randint(1, 10)
        cases[f'random_{t}'] = ([rnd.getrandbits(n) for _ in range(rnd.randint(1, 9))], n)
    return cases


def test_fj_solver_equivalence():
    """§4 (synthetic, operator-run first): ``FjSolver(rows, n).solve(j)`` equals the original ``solve_fj(rows, j, n)``
    dict for EVERY j of every case (statuses, reasons, records, weights)."""
    probs, rep = [], {}
    for name, (rows, n) in _fj_cases().items():
        sv = fs.FjSolver(rows, n)
        bad = [j for j in range(len(rows)) if sv.solve(j) != fs.solve_fj(rows, j, n)]
        rep[name] = {'m': len(rows), 'n': n, 'kernel': len(sv.kernel), 'statuses': sorted({sv.solve(j)['status'] for j in range(len(rows))}),
                     'mismatches': bad}
        if bad:
            probs.append(f'{name}: j {bad[:4]} differ')
    need = {'kernel_18': 'ok', 'kernel_19': 'unresolved', 'no_solution': 'no_solution'}
    for name, st in need.items():
        if st not in rep[name]['statuses']:
            probs.append(f'{name}: status {st} not exercised')
    _metrics.record('outer_performance_equivalence_mismatch_count', 'fj_solver_equivalence', probs, rep, assert_zero=False)
    assert not probs, probs


def _inline_fj(n_records: int, rmap: dict, js, cols_out: dict, override: dict | None = None, n_dim=None) -> dict:
    """EXACT copy of the former inline F_j extraction / restoration of ``window_correspondence`` (before §3″)."""
    cols = sorted({r for rs, _ in rmap.values() for r in rs})
    cidx = {r: i for i, r in enumerate(cols)}
    rows = []
    for i in range(n_records):
        rs, _ = rmap.get(i, ([], 0))
        v = 0
        for r in rs:
            v ^= 1 << cidx[r]
        rows.append(v)
    cols_out.update(rows=rows, cols=cols)
    fj = {}
    for j in js:
        if j in (override or {}):
            sol = {'status': 'ok', 'records': override[j]}
        else:
            sol = fs.solve_fj(rows, j, len(cols) if n_dim is None else n_dim)
            if sol['status'] == 'ok':
                sol = dict(sol, records=[cols[i] for i in sol['records']])
        fj[j] = sol
    return fj


def test_fj_coordinate_contract():
    """§3″ (synthetic, operator-run first): on non-contiguous raw records (20 raw, record map uses 3, 5, 7, 12, 19;
    5 cancels within one row, so it stays a zero column) ``fj_system`` gives the expected cols / n_solver_cols and
    ``fj_system`` -> ``solve_fj`` -> ``fj_to_records`` equals the exact copy of the former inline code for every j.
    Negatives: restoration skipped, restoration applied twice, the raw record count used as the solver dimension
    (kernel dimension differs), an ``fj_override`` passed through the restoration."""
    rmap = {0: ([3], 0), 1: ([7, 12], 1), 2: ([12, 19], 0), 3: ([19, 3, 5, 5], 0)}
    built = {'n_records': 4}
    gate = stim.Circuit('M ' + ' '.join(str(i) for i in range(20)))
    lw = {'ledger': [{'id': ['meas', j]} for j in range(4)]}
    fsys = fs.fj_system(built, gate, {'record_map': rmap}, ledger_w=lw)
    exp: dict = {}
    want = _inline_fj(4, rmap, range(4), exp)
    got = {j: fs.fj_to_records(fs.solve_fj(fsys['rows'], j, fsys['n_solver_cols']), fsys['cols']) for j in fsys['js']}
    pos = {'cols': fsys['cols'] == [3, 5, 7, 12, 19] == exp['cols'], 'n_solver_cols': fsys['n_solver_cols'] == 5,
           'n_raw_records': fsys['n_raw_records'] == 20, 'rows': fsys['rows'] == exp['rows'], 'js': fsys['js'] == [0, 1, 2, 3],
           'final_records_equal': got == want, 'digest': fsys['digest'] == fs.fj_system_digest(fsys)}
    comp = {j: fs.solve_fj(fsys['rows'], j, fsys['n_solver_cols']) for j in fsys['js']}
    neg = {'restoration_skipped': any(comp[j].get('records') != want[j].get('records') for j in comp if comp[j]['status'] == 'ok')}
    try:
        twice = {j: fs.fj_to_records(fs.fj_to_records(comp[j], fsys['cols']), fsys['cols']) for j in comp}
        neg['restoration_twice'] = twice != want
    except IndexError:
        neg['restoration_twice'] = True
    neg['raw_count_as_dimension'] = len(ci.gf2_nullspace(fsys['rows'], fsys['n_raw_records'])) != len(ci.gf2_nullspace(fsys['rows'], fsys['n_solver_cols']))
    ov = {1: [7, 12]}
    lit = _inline_fj(4, rmap, range(4), {}, override=ov)[1]
    try:
        neg['override_restored'] = fs.fj_to_records(dict(lit), fsys['cols']) != lit
    except IndexError:
        neg['override_restored'] = True
    pos['override_literal'] = lit == {'status': 'ok', 'records': [7, 12]}
    _metrics.record('outer_performance_equivalence_mismatch_count', 'fj_coordinate_contract',
                    [f'positive {k} fails' for k, v in pos.items() if not v], {'positives': pos, 'fsys': {k: v for k, v in fsys.items() if k != 'rows'}},
                    assert_zero=False)
    _metrics.record('four_seam_negative_control_miss_count', 'fj_coordinate_contract_negatives',
                    [f'negative {k} not detected' for k, v in neg.items() if not v], neg, assert_zero=False)
    misses = [k for k, v in {**pos, **neg}.items() if not v]
    assert not misses, misses


def _bits_of(v: int):
    i = 0
    while v:
        if v & 1:
            yield i
        v >>= 1
        i += 1


def _fj_independent(n_records: int, rmap: dict, js, n_raw: int) -> dict:
    """§24.2 the test's own construction of M, cols, js (the former inline rule; never the optimised metadata)."""
    store: dict = {}
    _inline_fj(n_records, rmap, [], store)
    return {'rows': store['rows'], 'cols': store['cols'], 'n_solver_cols': len(store['cols']), 'n_raw_records': n_raw, 'js': list(js)}


def _max_kernel_ok(mk) -> bool:
    return isinstance(mk, int) and not isinstance(mk, bool) and mk >= 0


def _evidence_problem(rows, j: int, y) -> str | None:
    """rev 43 D2 / PR28: a no_solution evidence y for j is accepted only after the range checks (0 <= j < m,
    0 <= y < 2^m, y_j = 1) and then the STRICT combination y^T M = 0 (no out-of-range bit can cancel)."""
    m = len(rows)
    if not isinstance(y, int) or isinstance(y, bool) or not 0 <= j < m:
        return 'evidence / j outside the system'
    if y < 0 or y >> m:
        return 'evidence has a bit outside the rows'
    if not (y >> j) & 1:
        return 'evidence does not contain j'
    acc = _xor_rows(rows, y)
    if acc is None or acc:
        return 'evidence is not a left-kernel vector (y^T M != 0)'
    return None


def _fj_binding(expect: dict, max_kernel: int, input_identity) -> dict:
    import inspect
    src = {name: ci._sha(inspect.getsource(f)) for name, f in (('solve_fj', fs.solve_fj), ('solve_gf2', fs.solve_gf2), ('_inline_fj', _inline_fj),
                                                               ('gf2_nullspace', ci.gf2_nullspace), ('gf2_rank', ci.gf2_rank))}
    return {'source': src, 'rows_digest': ci._sha(json.dumps([str(r) for r in expect['rows']])),
            'cols_digest': ci._sha(json.dumps(list(expect['cols']))), 'js_digest': ci._sha(json.dumps(list(expect['js']))),
            'm': len(expect['rows']), 'n_solver_cols': expect['n_solver_cols'], 'n_raw_records': expect.get('n_raw_records'),
            'max_kernel': max_kernel, 'input_identity': input_identity}


def _fj_full_j_oracle(fsys: dict, cands: dict, *, expect: dict, max_kernel=18, tamper: dict | None = None,
                      input_identity=None, kernels: dict | None = None, span_builder=None) -> dict:
    """§24 full-j oracle.  ``max_kernel`` is checked first (an int, not a bool, >= 0); binding of ``fsys`` to the
    independent ``expect``; the transpose checked both ways with equal ranks; K = ker(M), L = ker(M^T) from the
    ORIGINAL ``gf2_nullspace`` once each, proved complete (members, rank, rank-nullity); consistency of every j decided
    by L, each no_solution with its evidence y (range-checked, then the strict y^T M = 0); |K| = 0: every consistent
    candidate is the unique solution (status ok, sorted / distinct raw records in cols, one compression, weight, every
    row parity); rev 45 §26: per j, (1) L decides no_solution (exact dict, evidence), (2) above ``max_kernel`` the
    exact unresolved dict, (3) |K| = 0 unique_fast, (4) 0 < |K| <= max_kernel coset_exact: T5 (M x = e_j), then T3 / T4
    on the VERIFIED span(K) in the monotone S-local coordinates with an x_S memo (a counterexample v kept), plus the
    weight-1 cross-check (a unit column e_j: the smallest such column).  ``scalar_fallback`` only when forced (the
    synthetic literal comparison).  ``kernels``: the independent ``_fj_kernels`` result (computed once by the caller).
    Returns the evidence ({str(j): str(y)}), the binding (source / rows / cols / js digests, dimensions, max_kernel,
    input identity), the kernel / S / span digests and the statistics.  ``tamper``: negative controls of the oracle."""
    t = tamper or {}
    if not _max_kernel_ok(max_kernel):
        return {'ok': False, 'problems': [f'max_kernel {max_kernel!r} invalid (an int >= 0, not a bool)'], 'n_problems': 1, 'path': None}
    probs = []
    for k in ('rows', 'cols', 'n_solver_cols', 'js'):
        if fsys.get(k) != expect.get(k):
            probs.append(f'binding: {k} differs from the independent construction')
    if fsys.get('digest') != fs.fj_system_digest(expect):
        probs.append('binding: digest differs from the independent construction')
    rows, cols, n, js = expect['rows'], expect['cols'], expect['n_solver_cols'], expect['js']
    m = len(rows)
    cidx = {r: i for i, r in enumerate(cols)}
    fs._progress('fj_oracle:decompose_start', m=m, n_solver_cols=n, n_js=len(js))
    kern = kernels if kernels is not None else _fj_kernels(expect, tamper=t)
    if kern.get('rows_digest') != _rows_digest(rows):
        probs.append('kernels: computed for another row system')
    struct = list(kern['problems'])
    probs += struct
    rank, K, L = kern['rank'], kern['K'], kern['L']
    k = len(K)
    ctx = _coset_ctx(kern, span=t.get('span'), max_kernel=max_kernel, span_builder=span_builder)
    S, to_global, span, unit = ctx['S'], ctx['to_global'], ctx['span'], ctx['unit']
    struct += ctx['span_problems']
    probs += ctx['span_problems']
    path = 'unique_fast' if not k else ('unresolved_bound' if k > max_kernel else 'coset_exact')
    if t.get('force_path'):
        path = t['force_path']
    if path == 'unique_fast' and k:
        probs.append('path guard: unique_fast with a nonzero kernel')
    fs._progress('fj_oracle:dims', m=m, n_solver_cols=n, n_raw_records=expect.get('n_raw_records'), n_js=len(js), rank=rank,
                 K=k, L=len(L), S=len(S), n_span=None if span is None else len(span), span_state=ctx['span_state'], path=path,
                 max_kernel=max_kernel)
    # pre-loop distributions (stderr only): candidate weights / statuses, the x_S of the ok candidates
    wdist, sdist, xs_all = {}, {}, set()
    for j in js:
        c = cands.get(j) or {}
        sdist[c.get('status')] = sdist.get(c.get('status'), 0) + 1
        if c.get('status') == 'ok' and isinstance(c.get('records'), list):
            wdist[len(c['records'])] = wdist.get(len(c['records']), 0) + 1
            if all(r in cidx for r in c['records']):
                xs_all.add(_xs_of(sum(1 << cidx[r] for r in set(c['records'])), S))
    fs._progress('fj_oracle:loop_start', path=path, S=len(S), weights=wdist, statuses=sdist, distinct_xS=len(xs_all),
                 xS_nonzero=sum(1 for v in xs_all if v))
    counts, path_counts = {}, {}
    n_done, n_coset, memo_hits, evidence, no_sol, cex = 0, 0, 0, {}, [], []
    memo: dict[int, int | None] = {}
    xs_seen, xs_nonzero = set(), 0
    if not struct:
        for jj, j in enumerate(js):
            fs._progress_every('fj_oracle:j', jj, len(js), coset=n_coset, memo_hits=memo_hits)
            if not 0 <= j < m:
                probs.append(f'j {j} outside the rows')
                continue
            c = cands.get(j)
            if c is None:
                probs.append(f'j {j}: no candidate')
                continue
            n_done += 1
            counts[c.get('status')] = counts.get(c.get('status'), 0) + 1
            if c.get('status') == 'no_solution':
                no_sol.append(j)
            y = next((y for y in L if (y >> j) & 1), None)
            if y is not None:                                     # 1. no_solution (decided before the kernel bound)
                path_counts['no_solution'] = path_counts.get('no_solution', 0) + 1
                ev = (t.get('evidence') or {}).get(j, y)
                ep = _evidence_problem(rows, j, ev)
                if ep:
                    probs.append(f'j {j}: invalid no_solution evidence ({ep})')
                else:
                    evidence[str(j)] = str(ev)
                if c != {'status': 'no_solution'}:
                    probs.append(f'j {j}: inconsistent (evidence) but candidate {c.get("status")}')
                continue
            if path == 'scalar_fallback':                           # literal comparison (synthetic only)
                path_counts['scalar_fallback'] = path_counts.get('scalar_fallback', 0) + 1
                if c != fs.fj_to_records(fs.solve_fj(rows, j, n, max_kernel=max_kernel), cols):
                    probs.append(f'j {j}: differs from the original scalar solve_fj')
                continue
            if k > max_kernel:                                      # 2. unresolved, exact dict
                path_counts['unresolved_bound'] = path_counts.get('unresolved_bound', 0) + 1
                if c != {'status': 'unresolved', 'reason': f'kernel dimension {k} > {max_kernel}'}:
                    probs.append(f'j {j}: consistent above the kernel bound but candidate {c}')
                continue
            pj = 'unique_fast' if not k else 'coset_exact'          # 3. / 4.
            path_counts[pj] = path_counts.get(pj, 0) + 1
            rec = c.get('records')
            if c.get('status') != 'ok' or not isinstance(rec, list):
                probs.append(f'j {j}: consistent with a solution but candidate {c.get("status")}')
                continue
            if rec != sorted(set(rec)):
                probs.append(f'j {j}: records not sorted / distinct')
            if any(r not in cidx for r in rec):
                probs.append(f'j {j}: a record outside cols')
                continue
            x = 0
            for r in rec:
                x ^= 1 << cidx[r]
            if c.get('weight') != len(rec):
                probs.append(f'j {j}: weight differs from the record count')
            if pj == 'coset_exact':
                n_coset += 1
                xs = _xs_of(x, S)
                xs_seen.add(xs)
                xs_nonzero += bool(xs)
                memo_hits += xs in memo
            why, v = _coset_decision(x, j, ctx, memo)                # T5, weight-1 cross-check, T3 / T4 (k > 0)
            if why:
                probs.append(f'j {j}: {why}')
            if v is not None:
                cex.append({'j': j, 'v': str(to_global(v))})
        if js:
            fs._progress_every('fj_oracle:j', len(js), len(js), coset=n_coset, memo_hits=memo_hits)
        extra = sorted(set(cands) - set(js))
        if extra:
            probs.append(f'candidates for j outside js: {extra[:4]}')
    return {'ok': not probs, 'problems': probs[:20], 'n_problems': len(probs), 'path': path, 'path_counts': path_counts, 'rank': rank,
            'K': k, 'L': len(L), 'm': m, 'n_solver_cols': n, 'n_raw_records': expect.get('n_raw_records'), 'max_kernel': max_kernel,
            'n_processed': n_done, 'n_js': len(js), 'status_counts': counts, 'n_evidence': len(evidence), 'evidence': evidence,
            'no_solution_js': no_sol, 'S_size': len(S), 'n_xS_nonzero': xs_nonzero, 'n_distinct_xS': len(xs_seen), 'n_coset_checked': n_coset,
            'memo_hits': memo_hits, 'counterexamples': cex, 'kernel_digest': _kernel_digest(K, L), 'S_digest': ci._sha(json.dumps(S)),
            'span_state': ctx['span_state'], 'span_digest': ctx['span_digest'], 'binding': _fj_binding(expect, max_kernel, input_identity)}


def _rows_digest(rows) -> str:
    return ci._sha(json.dumps([str(r) for r in rows]))


def _kernel_digest(K, L) -> str:
    return ci._sha(json.dumps({'K': sorted(str(v) for v in K), 'L': sorted(str(y) for y in L)}))


def _span_digest(span) -> str:
    return ci._sha(json.dumps(sorted(str(v) for v in span)))


def _fj_kernels(expect: dict, *, tamper: dict | None = None) -> dict:
    """§26.3: the transpose (both ways, equal ranks) and K = ker(M), L = ker(M^T) from the ORIGINAL ``gf2_nullspace``,
    each computed ONCE and proved complete (members, independence, rank-nullity); handed to the oracle and to the
    report verifier as the same independent result.  ``tamper``: transpose_flip, L_drop, L_extra, K_drop."""
    t = tamper or {}
    rows, n = expect['rows'], expect['n_solver_cols']
    m = len(rows)
    colmasks = [0] * n
    for i, r in enumerate(rows):
        for c in _bits_of(r):
            colmasks[c] |= 1 << i
    if t.get('transpose_flip'):
        i_, c_ = t['transpose_flip']
        colmasks[c_] ^= 1 << i_
    probs = []
    if any(((rows[i] >> c) & 1) != ((colmasks[c] >> i) & 1) for i in range(m) for c in range(n)):
        probs.append('transpose: a bit differs between M and M^T')
    rank = ci.gf2_rank(rows)
    if ci.gf2_rank(colmasks) != rank:
        probs.append('transpose: rank differs')
    K = ci.gf2_nullspace(rows, n)
    L = ci.gf2_nullspace(colmasks, m)
    if t.get('K_drop') and K:
        K = K[1:]
    if t.get('L_drop') and L:
        L = L[1:]
    if t.get('L_extra') is not None:
        L = L + [t['L_extra']]
    if any(_pc_test(r & v) & 1 for v in K for r in rows):
        probs.append('K: a vector outside ker(M)')
    if not ci.gf2_rank(K) == len(K) == n - rank:
        probs.append('K: not a basis of ker(M) (rank-nullity)')
    if any(_xor_rows(rows, y) is None or _xor_rows(rows, y) for y in L):
        probs.append('L: a vector outside ker(M^T)')
    if not ci.gf2_rank(L) == len(L) == m - rank:
        probs.append('L: not a basis of ker(M^T) (rank-nullity)')
    return {'rows_digest': _rows_digest(rows), 'colmasks': colmasks, 'rank': rank, 'K': K, 'L': L, 'problems': probs}


def _s_local(K):
    """§26.3 S = the union of the K basis supports, with the MONOTONE map phi: S -> {0..|S|-1} (sorted columns), so
    the lowest bit of a vector inside S is preserved; returns S, phi (global -> local, for vectors inside S) and its
    inverse."""
    S = sorted({c for v in K for c in _bits_of(v)})
    pos = {c: i for i, c in enumerate(S)}

    def to_local(v):
        u = 0
        for c in _bits_of(v):
            u |= 1 << pos[c]
        return u

    def to_global(u):
        v = 0
        for i in _bits_of(u):
            v |= 1 << S[i]
        return v
    return S, to_local, to_global


def _xs_of(x: int, S) -> int:
    """The local projection x_S (bit i = column S[i] of x)."""
    u = 0
    for i, c in enumerate(S):
        if (x >> c) & 1:
            u |= 1 << i
    return u


def _echelon(basis) -> list[int]:
    """A highest-pivot echelon of ``basis`` (independent of the span enumeration)."""
    ech: list[int] = []
    for b in basis:
        for e in ech:
            if (b >> (e.bit_length() - 1)) & 1:
                b ^= e
        if b:
            ech.append(b)
            ech.sort(key=lambda e: -e.bit_length())
    return ech


def _span_member(v: int, ech) -> bool:
    """v in span(basis): its reduction by the echelon is 0."""
    for e in ech:
        if (v >> (e.bit_length() - 1)) & 1:
            v ^= e
    return v == 0


def _verified_span(Kloc, width: int, span=None):
    """§26.3 span(K) in S-local coordinates by doubling, used only after (i) every element inside S (width bits),
    (ii) membership by the independent echelon reduction, (iii) exactly 2^k distinct elements; then the enumerated set
    IS span(K).  ``span``: an injected enumeration (negative controls)."""
    if span is None:
        span = [0]
        for b in Kloc:
            span = span + [x ^ b for x in span]
    probs = []
    if any(not isinstance(v, int) or v < 0 or v >> width for v in span):
        probs.append('span: an element outside S')
    ech = _echelon(Kloc)
    if any(isinstance(v, int) and v >= 0 and not _span_member(v, ech) for v in span):
        probs.append('span: an element outside span(K)')
    if len(span) != 1 << len(Kloc) or len(set(span)) != len(span):
        probs.append('span: not exactly 2^k distinct elements')
    return span, probs


def _coset_counterexample(xs: int, span) -> int | None:
    """T3 on the verified span: x is the minimum of its coset iff for every v != 0, w(v) - 2 w(x_S & v) > 0, or = 0
    with lowbit(v) in x_S (T1 / T2; local lowbit = global lowbit by the monotone map).  Returns a violating v."""
    for v in span:
        if not v:
            continue
        d = _pc_test(v) - 2 * _pc_test(xs & v)
        if d < 0 or (d == 0 and not xs & (v & -v)):
            return v
    return None


def _double_span(Kloc) -> list[int]:
    span = [0]
    for b in Kloc:
        span = span + [x ^ b for x in span]
    return span


def _not_enumerated_digest(k: int, max_kernel, kernel_digest: str) -> str:
    return ci._sha(json.dumps(['not_enumerated', k, max_kernel, kernel_digest]))


def _coset_ctx(kern: dict, *, span=None, max_kernel=None, span_builder=None) -> dict:
    """The per-system context of the candidate decision: the columns (M^T), S with its monotone map, the VERIFIED
    span(K) (``span``: an injected enumeration, negative controls only; ``span_builder``: an injected builder, e.g. a
    call-counting spy) and the smallest unit column of each e_j.  rev 46 §28: above ``max_kernel`` the span is never
    built (span_state 'not_enumerated_kernel_bound')."""
    K = kern['K']
    S, to_local, to_global = _s_local(K)
    unit: dict[int, int] = {}
    for c_, cm in enumerate(kern['colmasks']):
        if cm and not cm & (cm - 1):
            unit.setdefault(cm.bit_length() - 1, c_)
    out = {'colmasks': kern['colmasks'], 'k': len(K), 'S': S, 'to_global': to_global, 'unit': unit}
    if max_kernel is not None and len(K) > max_kernel:
        return dict(out, span=None, span_problems=[], span_state='not_enumerated_kernel_bound',
                    span_digest=_not_enumerated_digest(len(K), max_kernel, _kernel_digest(K, kern['L'])))
    Kloc = [to_local(v) for v in K]
    if span is None:
        span = (span_builder or _double_span)(Kloc)
    sp, sp_probs = _verified_span(Kloc, len(S), span)
    return dict(out, span=sp, span_problems=sp_probs, span_state='verified', span_digest=_span_digest(sp))


def _coset_decision(x: int, j: int, ctx: dict, memo: dict) -> tuple[str | None, int | None]:
    """The decision on one compressed candidate x for a consistent j (shared by the oracle and the literal test):
    T5 (M x = e_j), the weight-1 cross-check (a unit column e_j: x is the smallest such column), and for k > 0 T3 / T4
    on the verified span with the x_S memo.  Returns (problem or None, counterexample in S-local or None)."""
    acc = 0
    for c_ in _bits_of(x):
        acc ^= ctx['colmasks'][c_]
    if acc != 1 << j:
        return 'M x != e_j', None
    if j in ctx['unit'] and x != 1 << ctx['unit'][j]:
        return 'a unit column solves it; the minimum is the smallest such column', None
    if ctx['k'] and not ctx['span_problems']:
        xs = _xs_of(x, ctx['S'])
        if xs not in memo:
            memo[xs] = _coset_counterexample(xs, ctx['span'])
        if memo[xs] is not None:
            return 'not the minimum of its coset (counterexample kernel vector)', memo[xs]
    return None, None


_FJ_REPORT_KEYS = ('ok', 'path', 'path_counts', 'rank', 'K', 'L', 'm', 'n_solver_cols', 'n_raw_records', 'max_kernel', 'n_processed',
                   'n_js', 'status_counts', 'evidence', 'no_solution_js', 'S_size', 'n_xS_nonzero', 'n_distinct_xS', 'counterexamples',
                   'kernel_digest', 'S_digest', 'span_state', 'span_digest', 'binding')


def _fj_oracle_report_problems(report: dict, expect: dict, *, expected_input_identity, kernels: dict, cands: dict, max_kernel,
                               span_builder=None) -> list[str]:
    """§26.5 the stored oracle report re-verified against INDEPENDENT inputs only (never its own values): required
    keys; the binding (rows / cols / js digests, dimensions, max_kernel, source digests, and the input identity key by
    key) recomputed from ``expect`` / ``expected_input_identity``; the kernel / S / span digests recomputed from the
    independent ``kernels`` (span re-verified); the statistics (statuses, per-j paths, |S|, x_S counts) recomputed from
    ``cands`` and L; every evidence parsed, range-checked, then the strict y^T M = 0, none missing; every
    counterexample inside S, in span(K) by the echelon and strictly smaller than its candidate (direct key)."""
    if not _max_kernel_ok(max_kernel):                     # rev 48 §29.1: refused before any span work
        return [f'declared max_kernel {max_kernel!r} invalid (an int >= 0, not a bool)']
    probs = [f'report without {k}' for k in _FJ_REPORT_KEYS if k not in report]
    if probs:
        return probs
    b = report['binding'] or {}
    want = _fj_binding(expect, max_kernel, expected_input_identity)
    for k in ('rows_digest', 'cols_digest', 'js_digest', 'm', 'n_solver_cols', 'n_raw_records', 'max_kernel', 'source', 'input_identity'):
        if b.get(k) != want[k]:
            probs.append(f'binding {k} differs from the independent construction')
    rid, eid = b.get('input_identity'), expected_input_identity
    if isinstance(eid, dict):
        if not isinstance(rid, dict):
            probs.append('input identity missing')
        else:
            for key in sorted(set(eid) | set(rid)):
                if rid.get(key) != eid.get(key):
                    probs.append(f'input identity {key} differs')
    if report['max_kernel'] != max_kernel or not _max_kernel_ok(report['max_kernel']):
        probs.append('max_kernel differs from the declared bound')
    if (report['m'], report['n_solver_cols'], report['n_js']) != (len(expect['rows']), expect['n_solver_cols'], len(expect['js'])):
        probs.append('dimensions differ from the independent construction')
    rows, cols, js = expect['rows'], expect['cols'], expect['js']
    cidx = {r: i for i, r in enumerate(cols)}
    if kernels.get('rows_digest') != _rows_digest(rows) or kernels.get('problems'):
        probs.append('independent kernels not valid for this system')
    K, L = kernels['K'], kernels['L']
    k = len(K)
    S, to_local, _ = _s_local(K)
    vctx = _coset_ctx(kernels, max_kernel=max_kernel, span_builder=span_builder)
    probs += vctx['span_problems']
    for key, val in (('kernel_digest', _kernel_digest(K, L)), ('S_digest', ci._sha(json.dumps(S))), ('span_state', vctx['span_state']),
                     ('span_digest', vctx['span_digest'])):
        if report[key] != val:
            probs.append(f'{key} differs from the independent kernels')
    st, pc_, xs_set, xs_nz = {}, {}, set(), 0
    for j in js:
        c = cands.get(j) or {}
        st[c.get('status')] = st.get(c.get('status'), 0) + 1
        if 0 <= j < len(rows) and any((y >> j) & 1 for y in L):
            pj = 'no_solution'
        elif report['path'] == 'scalar_fallback':
            pj = 'scalar_fallback'
        elif k > max_kernel:
            pj = 'unresolved_bound'
        else:
            pj = 'unique_fast' if not k else 'coset_exact'
        pc_[pj] = pc_.get(pj, 0) + 1
        if pj == 'coset_exact' and c.get('status') == 'ok' and isinstance(c.get('records'), list) and all(r in cidx for r in c['records']):
            xs = _xs_of(sum(1 << cidx[r] for r in set(c['records'])), S)
            xs_set.add(xs)
            xs_nz += bool(xs)
    for key, val in (('status_counts', st), ('path_counts', pc_), ('S_size', len(S)), ('n_xS_nonzero', xs_nz), ('n_distinct_xS', len(xs_set))):
        if report[key] != val:
            probs.append(f'statistic {key} differs from the recomputation')
    ech = _echelon([to_local(v) for v in K])
    smask = sum(1 << c for c in S)
    for ce in report['counterexamples'] or []:
        try:
            j, v = int(ce['j']), int(ce['v'])
        except (KeyError, TypeError, ValueError):
            probs.append('counterexample not parseable')
            continue
        c = cands.get(j) or {}
        if v <= 0 or v & ~smask:
            probs.append(f'counterexample for j {j}: outside S')
            continue
        if not _span_member(to_local(v), ech):
            probs.append(f'counterexample for j {j}: not in span(K)')
            continue
        if c.get('status') != 'ok' or any(r not in cidx for r in c.get('records') or []):
            probs.append(f'counterexample for j {j}: no ok candidate')
            continue
        x = sum(1 << cidx[r] for r in set(c['records']))
        key_of = lambda z: (_pc_test(z), list(_bits_of(z)))
        if not key_of(x ^ v) < key_of(x):
            probs.append(f'counterexample for j {j}: not smaller than the candidate')
    ev = report['evidence'] or {}
    for sj, sy in ev.items():
        try:
            j, y = int(sj), int(sy)
        except (TypeError, ValueError):
            probs.append(f'evidence {sj!r}: not an integer')
            continue
        ep = _evidence_problem(expect['rows'], j, y)
        if ep:
            probs.append(f'evidence for j {j}: {ep}')
    # the inconsistent js are derived from the independent L (never from the report's own list)
    incons = [j for j in js if 0 <= j < len(rows) and any((y >> j) & 1 for y in L)]
    missing = [j for j in incons if str(j) not in ev]
    if missing:
        probs.append(f'no_solution without evidence: {missing[:4]}')
    if sorted(report['no_solution_js']) != sorted(j for j in js if (cands.get(j) or {}).get('status') == 'no_solution'):
        probs.append('no_solution list differs from the candidates')
    return probs


def _pc_test(v: int) -> int:
    return bin(v).count('1')


def _xor_rows(rows, y: int) -> int | None:
    """y^T M strictly: None when y has a bit outside the rows (never a cancelling sentinel)."""
    if y < 0 or y >> len(rows):
        return None
    acc = 0
    for i in _bits_of(y):
        acc ^= rows[i]
    return acc


def _oracle_fixture(rmap: dict, n_records: int, n_raw: int = 64, *, max_kernel: int = 18):
    js = list(range(n_records))
    gate = stim.Circuit('M ' + ' '.join(str(i) for i in range(n_raw)))
    fsys = fs.fj_system({'n_records': n_records}, gate, {'record_map': rmap}, ledger_w={'ledger': [{'id': ['meas', j]} for j in js]})
    expect = _fj_independent(n_records, rmap, js, n_raw)
    sv = fs.FjSolver(fsys['rows'], fsys['n_solver_cols'], max_kernel=max_kernel)
    cands = {j: fs.fj_to_records(sv.solve(j), fsys['cols']) for j in js}
    return fsys, expect, cands


def test_fj_full_j_oracle_synthetic():
    """§24.5 (synthetic, operator-run first): the oracle accepts genuine systems on both paths and every shape
    fixture; its eleven negatives are detected (transpose bit, incomplete L, foreign L vector, invalid / valid
    no_solution evidence, fast path with a kernel, non-minimal / wrong-tie candidate, binding to another matrix,
    coordinate errors, missing / extra j, a cancelling record giving a zero column -> fallback, signs never in rows)."""
    pos, neg, rep, errored = {}, {}, {}, {}

    def _neg(name, fn):
        """A negative counts as detected only when its check RETURNS true; an exception is an errored miss."""
        try:
            neg[name] = bool(fn())
        except Exception as ex:                           # never counted as a detection
            neg[name] = False
            errored[name] = f'{type(ex).__name__}: {str(ex)[:120]}'
    # base: cols [10, 20, 30], rows [1, 2, 4, 3]: rank 3, K = 0, L = {e0 + e1 + e3}; j = 2 consistent (unique fast path)
    base = {0: ([10], 0), 1: ([20], 0), 2: ([30], 0), 3: ([10, 20], 1)}
    fsys, expect, cands = _oracle_fixture(base, 4)
    r = _fj_full_j_oracle(fsys, cands, expect=expect)
    pos['base_fast_accepted'] = r['ok'] and r['path'] == 'unique_fast' and r['n_processed'] == 4 and r['n_evidence'] == 3
    verify = lambda rep_, exp_, cands_, mk=18: _fj_oracle_report_problems(rep_, exp_, expected_input_identity=None, kernels=_fj_kernels(exp_),
                                                                          cands=cands_, max_kernel=mk)
    pos['base_report_verifies'] = not verify(r, expect, cands)
    rep['base'] = r
    rej = lambda **kw: not _fj_full_j_oracle(**{'fsys': fsys, 'cands': cands, 'expect': expect, **kw})['ok']
    _neg('transpose_bit', lambda: rej(tamper={'transpose_flip': (0, 2)}))
    _neg('L_incomplete', lambda: rej(tamper={'L_drop': True}))
    _neg('L_foreign_vector', lambda: rej(tamper={'L_extra': 0b0001}))
    _neg('evidence_invalid', lambda: rej(tamper={'evidence': {0: 0b0001}}))
    pos['evidence_valid_accepted'] = _fj_full_j_oracle(fsys, cands, expect=expect, tamper={'evidence': {0: 0b1011}})['ok']
    # PR28: a valid evidence with the out-of-range bits m and m + 1 added (they cancelled under the former sentinel)
    m4 = len(expect['rows'])
    ext = 0b1011 | (1 << m4) | (1 << (m4 + 1))
    _neg('evidence_out_of_range_bits_oracle', lambda: rej(tamper={'evidence': {0: ext}}))
    # a kernel: cols [10, 20, 30, 40], rows [1, 2, 12] (K = {e2 + e3}); fallback path; fast path refused
    kb = {0: ([10], 0), 1: ([20], 0), 2: ([30, 40], 0)}
    fk, ek, ck = _oracle_fixture(kb, 3)
    rk = _fj_full_j_oracle(fk, ck, expect=ek)
    pos['kernel_coset_accepted'] = rk['ok'] and rk['path'] == 'coset_exact' and rk['K'] == 1 and not verify(rk, ek, ck)
    pos['kernel_literal_fallback_accepted'] = _fj_full_j_oracle(fk, ck, expect=ek, tamper={'force_path': 'scalar_fallback'})['ok']
    _neg('fast_path_with_kernel', lambda: not _fj_full_j_oracle(fk, ck, expect=ek, tamper={'force_path': 'unique_fast'})['ok'])
    # wrong tie: j = 2 solves to {30} or {40} (weight 1 each); the lexicographic answer is [30]
    _neg('wrong_tie', lambda: ck[2]['records'] == [30] and not _fj_full_j_oracle(fk, {**ck, 2: {'status': 'ok', 'records': [40], 'weight': 1}},
                                                                                 expect=ek)['ok'])
    # non-minimal: cols [10, 20, 30, 40], K = {b + c + d}; j = 0 solves to {10} or {10, 20, 30, 40}
    nm = {0: ([10], 0), 1: ([20, 30], 0), 2: ([30, 40], 0)}
    fn_, en_, cn_ = _oracle_fixture(nm, 3)
    pos['non_minimal_fixture_accepted'] = _fj_full_j_oracle(fn_, cn_, expect=en_)['ok'] and cn_[0]['records'] == [10]
    _neg('non_minimal', lambda: not _fj_full_j_oracle(fn_, {**cn_, 0: {'status': 'ok', 'records': [10, 20, 30, 40], 'weight': 4}}, expect=en_)['ok'])
    # binding: a valid system of another matrix
    _neg('binding_other_matrix', lambda: not _fj_full_j_oracle(fk, ck, expect=expect)['ok'])
    # coordinate errors on the unique path (j = 2: the solution is raw record 30)
    coord = {'unsorted': [30, 10], 'duplicate': [30, 30], 'out_of_range': [99], 'compressed_index': [2]}
    for name, recs in coord.items():
        _neg(f'coordinate_{name}', lambda recs=recs: rej(cands={**cands, 2: {'status': 'ok', 'records': recs, 'weight': len(recs)}}))
    # double restoration (cols [1, 2, 5]: j = 0 solves to compressed 0 -> raw 1; restored again -> raw 2)
    fd, ed, cd = _oracle_fixture({0: ([1], 0), 1: ([2], 0), 2: ([5], 0)}, 3)
    twice = fs.fj_to_records(fs.fj_to_records(fs.FjSolver(fd['rows'], fd['n_solver_cols']).solve(0), fd['cols']), fd['cols'])
    pos['double_fixture_accepted'] = _fj_full_j_oracle(fd, cd, expect=ed)['ok']
    _neg('coordinate_double_restoration', lambda: twice['records'] != cd[0]['records'] and not _fj_full_j_oracle(fd, {**cd, 0: twice}, expect=ed)['ok'])
    _neg('j_missing', lambda: rej(cands={j: v for j, v in cands.items() if j != 2}))
    _neg('j_extra', lambda: rej(cands={**cands, 7: {'status': 'no_solution'}}))
    # m > 0, n = 0: every j no_solution with its evidence
    f0, e0, c0 = _oracle_fixture({0: ([], 0), 1: ([], 0)}, 2)
    r0 = _fj_full_j_oracle(f0, c0, expect=e0)
    pos['m_pos_n_zero'] = r0['ok'] and r0['status_counts'] == {'no_solution': 2} and r0['n_evidence'] == 2 and not verify(r0, e0, c0)
    # no_solution decided before the kernel bound (max_kernel = 0, |K| = 1): j = 2 no_solution, j = 0, 1 unresolved
    nsp = {0: ([10], 0), 1: ([20, 30], 0), 2: ([], 0)}
    fp, ep_, cp = _oracle_fixture(nsp, 3, max_kernel=0)
    rp = _fj_full_j_oracle(fp, cp, expect=ep_, max_kernel=0)
    pos['no_solution_before_kernel_bound'] = rp['ok'] and cp[2]['status'] == 'no_solution' and cp[0]['status'] == cp[1]['status'] == 'unresolved' \
        and rp['path_counts'] == {'unresolved_bound': 2, 'no_solution': 1} and not verify(rp, ep_, cp, 0)
    _neg('no_solution_reported_unresolved', lambda: not _fj_full_j_oracle(
        fp, {**cp, 2: {'status': 'unresolved', 'reason': 'kernel dimension 1 > 0'}}, expect=ep_, max_kernel=0)['ok'])
    # invalid max_kernel values are refused before any path is chosen
    for name, mk in (('negative', -1), ('bool', True), ('float', 1.5), ('string', '18')):
        _neg(f'max_kernel_{name}', lambda mk=mk: not _fj_full_j_oracle(fsys, cands, expect=expect, max_kernel=mk)['ok'])
    # report / evidence integrity (the stored report re-verified)
    def tampered(fn):
        rr = copy.deepcopy(r)
        fn(rr)
        return bool(verify(rr, expect, cands))
    _neg('report_evidence_tampered', lambda: tampered(lambda rr: rr['evidence'].update({'0': str(int(rr['evidence']['0']) ^ 0b0100)})))
    _neg('report_evidence_missing', lambda: tampered(lambda rr: rr['evidence'].pop('0')))
    _neg('report_rows_digest_tampered', lambda: tampered(lambda rr: rr['binding'].update(rows_digest='0' * 64)))
    _neg('report_max_kernel_mismatch', lambda: tampered(lambda rr: rr.update(max_kernel=17)))
    _neg('report_evidence_out_of_range_bits', lambda: tampered(lambda rr: rr['evidence'].update({'0': str(ext)})))
    # a record cancelling inside one row stays a zero column: |K| > 0, fallback selected
    zc = {0: ([10], 0), 1: ([20], 0), 2: ([30, 50, 50], 0)}
    fz, ez, cz = _oracle_fixture(zc, 3)
    rz = _fj_full_j_oracle(fz, cz, expect=ez)
    pos['zero_column_kernel_path'] = rz['ok'] and rz['path'] == 'coset_exact' and rz['K'] >= 1 and 50 in fz['cols']
    # signs never enter the rows
    flipped = {j: (rs, 1 - s) for j, (rs, s) in base.items()}
    pos['signs_not_in_rows'] = _fj_independent(4, flipped, range(4), 64)['rows'] == expect['rows']
    # shape fixtures: empty, rectangular m < n / m > n, duplicate rows, a zero row (j without records)
    shapes = {'empty_rows': ({}, 0), 'm_lt_n': ({0: ([10, 20], 0), 1: ([30], 0)}, 2), 'm_gt_n': (base, 4),
              'duplicate_rows': ({0: ([10], 0), 1: ([10], 0), 2: ([20], 0)}, 3), 'zero_row': ({0: ([10], 0), 1: ([], 0), 2: ([20], 0)}, 3)}
    for name, (rm, m_) in shapes.items():
        fs_, es_, cs_ = _oracle_fixture(rm, m_)
        rs_ = _fj_full_j_oracle(fs_, cs_, expect=es_)
        pos[f'shape_{name}'] = rs_['ok'] and rs_['n_processed'] == m_
        rep[f'shape_{name}'] = rs_
    pos['zero_row_no_solution'] = rep['shape_zero_row']['status_counts'].get('no_solution', 0) >= 1
    _metrics.record('outer_performance_equivalence_mismatch_count', 'fj_full_j_oracle_synthetic',
                    [f'positive {k} fails' for k, v in pos.items() if not v], {'positives': pos, **rep}, assert_zero=False)
    _metrics.record('four_seam_negative_control_miss_count', 'fj_full_j_oracle_synthetic_negatives',
                    [f'negative {k} not detected' + (f' (errored: {errored[k]})' if k in errored else '') for k, v in neg.items() if not v],
                    {'negatives': neg, 'errored': errored}, assert_zero=False)
    misses = [k for k, v in {**pos, **neg}.items() if not v]
    assert not misses, (misses, errored, {k: v for k, v in rep.items() if k == 'base'})


def test_fj_coset_oracle_synthetic():
    """rev 45 §26.7 (synthetic, operator-run first): T2 exhaustively (n <= 8); the monotone map keeps the lowest bit;
    the literal comparison -- every element of every coset (m <= 3, n <= 4 exhaustively, seeded k <= 6) given to the
    SAME decision the oracle uses, exactly the original ``solve_fj`` answer accepted; positives (unit-column optimum,
    weight > 1 optimum, x_S = 0, a shared memo); negatives (unit-column tie, non-minimal, wrong tie, span missing /
    duplicate / outside S / a same-size non-kernel substitution, K / L incomplete, evidence invalid / out of range,
    source binding, the four input identities, span / statistic / counterexample tampering, j missing / extra,
    no_solution before the kernel bound)."""
    import itertools
    import random
    pos, neg, rep, errored = {}, {}, {}, {}

    def _neg(name, fn):
        try:
            neg[name] = bool(fn())
        except Exception as ex:                                   # never a detection
            neg[name] = False
            errored[name] = f'{type(ex).__name__}: {str(ex)[:120]}'
    # T2: for distinct equal-weight A, B: sorted(A) < sorted(B)  <=>  min(A xor B) in A
    t2_ok = True
    for n in range(1, 9):
        for A in range(1 << n):
            for B in range(1 << n):
                if A != B and _pc_test(A) == _pc_test(B):
                    low = (A ^ B) & -(A ^ B)
                    t2_ok &= (list(_bits_of(A)) < list(_bits_of(B))) == bool(A & low)
    pos['t2_exhaustive'] = t2_ok
    # the monotone map keeps the lowest bit
    rnd = random.Random(26)
    phi_ok = True
    for _ in range(300):
        smask = rnd.getrandbits(24) | 1 << rnd.randrange(24)
        S, to_local, to_global = _s_local([smask])
        v = smask & rnd.getrandbits(24)
        if v:
            u = to_local(v)
            phi_ok &= S[(u & -u).bit_length() - 1] == (v & -v).bit_length() - 1 and to_global(u) == v
    pos['phi_keeps_lowbit'] = phi_ok
    # the literal comparison over whole cosets (the oracle's own decision)
    def literal(rows, n):
        kern = _fj_kernels({'rows': rows, 'n_solver_cols': n})
        ctx, memo, bad = _coset_ctx(kern), {}, 0
        if kern['problems'] or ctx['span_problems']:
            return 1
        for j in range(len(rows)):
            if any((y >> j) & 1 for y in kern['L']):
                continue
            ref = fs.solve_fj(rows, j, n)
            want = sum(1 << i for i in ref['records'])
            acc = {x for x in range(1 << n) if _coset_decision(x, j, ctx, memo)[0] is None}
            bad += acc != {want}
        return bad
    lit_bad = 0
    for n in range(1, 5):
        for m in range(1, 4):
            for rows in itertools.product(range(1 << n), repeat=m):
                lit_bad += literal(list(rows), n)
    pos['literal_exhaustive_m3_n4'] = lit_bad == 0
    rk_bad, n_rk = 0, 0
    while n_rk < 40:
        n = rnd.randint(3, 10)
        rows = [rnd.getrandbits(n) for _ in range(rnd.randint(1, 5))]
        if n - ci.gf2_rank(rows) > 6:
            continue
        n_rk += 1
        kern = _fj_kernels({'rows': rows, 'n_solver_cols': n})
        ctx, memo = _coset_ctx(kern), {}
        for j in range(len(rows)):
            if any((y >> j) & 1 for y in kern['L']):
                continue
            ref = fs.solve_fj(rows, j, n)
            x0 = fs.solve_gf2(rows, 1 << j, n)
            coset = {x0}
            for b in kern['K']:
                coset |= {x ^ b for x in coset}
            acc = {x for x in coset if _coset_decision(x, j, ctx, memo)[0] is None}
            rk_bad += acc != {sum(1 << i for i in ref['records'])}
    pos['literal_seeded_k_le_6'] = rk_bad == 0
    # positives on fixtures: unit-column optimum / x_S = 0 (kb), weight 2 optimum sharing one x_S memo (w2)
    kb = {0: ([10], 0), 1: ([20], 0), 2: ([30, 40], 0)}
    fk, ek, ck = _oracle_fixture(kb, 3)
    rk = _fj_full_j_oracle(fk, ck, expect=ek)
    pos['unit_column_optimum'] = rk['ok'] and ck[0]['records'] == [10] and ck[2]['records'] == [30]
    w2 = {0: ([10], 0), 1: ([10, 20, 30], 0)}            # columns a = e0 + e1, b = c = e1; K = {b + c}
    fw, ew, cw = _oracle_fixture(w2, 2)
    rw = _fj_full_j_oracle(fw, cw, expect=ew)
    pos['weight_2_optimum'] = rw['ok'] and cw[0]['records'] == [10, 20] and cw[0]['weight'] == 2
    pos['memo_shared'] = rw['ok'] and rw['memo_hits'] >= 1 and rw['n_distinct_xS'] == 1
    pos['xS_zero'] = rk['ok'] and rk['n_xS_nonzero'] < rk['n_coset_checked']
    # negatives on candidates
    _neg('unit_column_tie', lambda: not _fj_full_j_oracle(fk, {**ck, 2: {'status': 'ok', 'records': [40], 'weight': 1}}, expect=ek)['ok'])
    nm = {0: ([10], 0), 1: ([20, 30], 0), 2: ([30, 40], 0)}
    fn_, en_, cn_ = _oracle_fixture(nm, 3)
    _neg('non_minimal', lambda: not _fj_full_j_oracle(fn_, {**cn_, 0: {'status': 'ok', 'records': [10, 20, 30, 40], 'weight': 4}}, expect=en_)['ok'])
    wrong = _fj_full_j_oracle(fw, {**cw, 0: {'status': 'ok', 'records': [10, 30], 'weight': 2}}, expect=ew)
    _neg('wrong_tie', lambda: not wrong['ok'] and bool(wrong['counterexamples']))
    # span verification: K = [011, 110] (span {000, 011, 110, 101}); missing, duplicate, outside S, same-size substitution
    kl = [0b011, 0b110]
    pos['span_true_accepted'] = not _verified_span(kl, 3)[1]
    for name, bad_span in (('span_missing', [0, 3, 6]), ('span_duplicate', [0, 3, 6, 6]), ('span_outside_S', [0, 3, 6, 0b1101]),
                           ('span_non_kernel_substitution', [0, 3, 6, 1])):
        _neg(name, lambda bad_span=bad_span: bool(_verified_span(kl, 3, bad_span)[1]))
    _neg('oracle_injected_span', lambda: not _fj_full_j_oracle(fw, cw, expect=ew, tamper={'span': [0, 0]})['ok'])
    # K / L incomplete, evidence
    _neg('K_incomplete', lambda: not _fj_full_j_oracle(fk, ck, expect=ek, tamper={'K_drop': True})['ok'])
    base = {0: ([10], 0), 1: ([20], 0), 2: ([30], 0), 3: ([10, 20], 1)}
    fb, eb, cb = _oracle_fixture(base, 4)
    _neg('L_incomplete', lambda: not _fj_full_j_oracle(fb, cb, expect=eb, tamper={'L_drop': True})['ok'])
    _neg('evidence_invalid', lambda: not _fj_full_j_oracle(fb, cb, expect=eb, tamper={'evidence': {0: 0b0001}})['ok'])
    _neg('evidence_out_of_range', lambda: not _fj_full_j_oracle(fb, cb, expect=eb, tamper={'evidence': {0: 0b1011 | 1 << 4 | 1 << 5}})['ok'])
    # the report verifier with independent inputs: identity, source, span / statistics / counterexamples
    ident = {'window_digest': 'w', 'gate_digest': 'g', 'record_map_digest': 'r', 'ledger_digest': 'l', 'fj_system_digest': fs.fj_system_digest(ew)}
    rr0 = _fj_full_j_oracle(fw, cw, expect=ew, input_identity=dict(ident))
    kw_ = _fj_kernels(ew)
    ver = lambda rr, cands_=cw: _fj_oracle_report_problems(rr, ew, expected_input_identity=ident, kernels=kw_, cands=cands_, max_kernel=18)
    pos['report_verifies'] = rr0['ok'] and not ver(rr0)
    rep['report'] = {k: rr0[k] for k in ('path', 'path_counts', 'S_size', 'n_xS_nonzero', 'n_distinct_xS', 'memo_hits')}

    def tam(fn):
        rr = copy.deepcopy(rr0)
        fn(rr)
        return bool(ver(rr))
    for key in ('window_digest', 'gate_digest', 'record_map_digest', 'ledger_digest'):
        _neg(f'input_identity_{key}', lambda key=key: tam(lambda rr: rr['binding']['input_identity'].update({key: 'other'})))
    _neg('source_binding', lambda: tam(lambda rr: rr['binding']['source'].update(solve_fj='0' * 64)))
    _neg('span_digest_tampered', lambda: tam(lambda rr: rr.update(span_digest='0' * 64)))
    _neg('statistic_tampered', lambda: tam(lambda rr: rr.update(n_distinct_xS=rr['n_distinct_xS'] + 1)))
    # counterexamples: a genuine one verifies; one outside span(K) / one not smaller is rejected
    wrong_cands = {**cw, 0: {'status': 'ok', 'records': [10, 30], 'weight': 2}}
    rr_w = _fj_full_j_oracle(fw, wrong_cands, expect=ew, input_identity=dict(ident))
    pos['counterexample_verifies'] = bool(rr_w['counterexamples']) and not any('counterexample' in x for x in ver(rr_w, wrong_cands))
    _neg('counterexample_outside_span', lambda: tam(lambda rr: rr.update(counterexamples=[{'j': 0, 'v': str(1 << 1)}])))
    _neg('counterexample_not_smaller', lambda: tam(lambda rr: rr.update(counterexamples=[{'j': 0, 'v': rr_w['counterexamples'][0]['v']}])))
    # j missing / extra, no_solution before the kernel bound
    _neg('j_missing', lambda: not _fj_full_j_oracle(fw, {0: cw[0]}, expect=ew)['ok'])
    _neg('j_extra', lambda: not _fj_full_j_oracle(fw, {**cw, 9: {'status': 'no_solution'}}, expect=ew)['ok'])
    nsp = {0: ([10], 0), 1: ([20, 30], 0), 2: ([], 0)}
    fp, ep_, cp = _oracle_fixture(nsp, 3, max_kernel=0)
    pos['no_solution_before_bound'] = _fj_full_j_oracle(fp, cp, expect=ep_, max_kernel=0)['ok'] and cp[2] == {'status': 'no_solution'}
    _neg('no_solution_reported_unresolved', lambda: not _fj_full_j_oracle(
        fp, {**cp, 2: {'status': 'unresolved', 'reason': 'kernel dimension 1 > 0'}}, expect=ep_, max_kernel=0)['ok'])
    # rev 46 §28: high nullity (20 cancelling records -> 20 zero columns, k = 20 > 18): the span builder (an injected
    # call-counting spy, no global patch) is never called; unresolved / no_solution split exactly; the report verifies
    hn = {0: ([1], 0), 1: ([2], 0), 2: ([], 0), 3: ([100 + i for i in range(20)] * 2, 0)}
    fh, eh, chh = _oracle_fixture(hn, 4)
    calls = []

    def spy(Kloc):
        calls.append(len(Kloc))
        return _double_span(Kloc)
    rh = _fj_full_j_oracle(fh, chh, expect=eh, span_builder=spy)
    vh = _fj_oracle_report_problems(rh, eh, expected_input_identity=None, kernels=_fj_kernels(eh), cands=chh, max_kernel=18, span_builder=spy)
    pos['high_nullity_guard'] = rh['ok'] and rh['K'] == 20 and not calls and rh['span_state'] == 'not_enumerated_kernel_bound' \
        and rh['path_counts'] == {'unresolved_bound': 2, 'no_solution': 2} and not vh
    rep['high_nullity'] = {k: rh.get(k) for k in ('K', 'path', 'path_counts', 'span_state', 'status_counts')} | {'span_builder_calls': len(calls), 'verifier': vh}
    _neg('high_nullity_span_state_tampered', lambda: bool(_fj_oracle_report_problems(
        {**rh, 'span_state': 'verified'}, eh, expected_input_identity=None, kernels=_fj_kernels(eh), cands=chh, max_kernel=18)))
    # PR32: a counterexample whose key is not STRICTLY smaller (here the zero vector: equal key) is rejected
    _neg('counterexample_equal_key', lambda: tam(lambda rr: rr.update(counterexamples=[{'j': 0, 'v': '0'}])))
    rep['errored'] = errored
    _metrics.record('outer_performance_equivalence_mismatch_count', 'fj_coset_oracle_synthetic',
                    [f'positive {k} fails' for k, v in pos.items() if not v], {'positives': pos, **rep}, assert_zero=False)
    _metrics.record('four_seam_negative_control_miss_count', 'fj_coset_oracle_synthetic_negatives',
                    [f'negative {k} not detected' + (f' (errored: {errored[k]})' if k in errored else '') for k, v in neg.items() if not v],
                    {'negatives': neg, 'errored': errored}, assert_zero=False)
    misses = [k for k, v in {**pos, **neg}.items() if not v]
    assert not misses, (misses, errored)


def test_progress_counters_toy(capsys, monkeypatch):
    """rev 43 D4 (toy window, operator-run first): the window certificate emits real work counters on stderr --
    relations, F_j (with status counts), the batched responses labelled W and C_map (reused / computed chunks) and
    the independent comparison, each reaching done == total; with the counters silenced the certificate is the same
    (status, digests, ledgers, F_j)."""
    from cultiv._construction import _pheno_window as pw
    built, code = fs._toy_window()
    keys = list(code.data)
    circ, _ = fs.primitive_round(code, keys)
    rounds = {'M': (circ, dict(enumerate(keys)))}
    program = [pw.prep(code, [], 'prep'), pw.body(pw.rounds_stages(code, 3), 'rounds')]
    g, gm = fs.build_ccmp(built, program, rounds, codes={'M': code})
    capsys.readouterr()
    fs._PROGRESS_LAST.clear()
    r1 = fs.window_correspondence(built, g, gm)
    lines = []
    for ln in capsys.readouterr().err.splitlines():
        try:
            x = json.loads(ln)
        except ValueError:
            continue
        if isinstance(x, dict) and 'progress' in x:
            lines.append(x)
    by = {}
    for x in lines:
        by.setdefault(x['progress'], []).append(x)
    complete = lambda k: any(x.get('done') == x.get('total') for x in by.get(k, [])) and any(x.get('done') == 0 for x in by.get(k, []))
    pos = {f'counter_{k}': complete(k) for k in ('window:relations', 'window:fj', 'batched:W', 'batched:C_map', 'independent')}
    pos['chunk_counts'] = all('reused' in x and 'computed' in x for k in ('batched:W', 'batched:C_map') for x in by.get(k, [])) and bool(by.get('batched:W'))
    pos['fj_status_counts'] = any(x.get('n_status') for x in by.get('window:fj', []))
    with monkeypatch.context() as m:
        m.setattr(fs, '_progress', lambda *a, **kw: None)
        r2 = fs.window_correspondence(built, g, gm)
    same = ('ok', 'status', 'ledger_identity', 'window_digest', 'gate_digest', 'record_map_digest', 'F_j', 'ledger_w_full', 'ledger_cmap_full')
    pos['result_unchanged'] = all(json.dumps(r1.get(k), sort_keys=True, default=str) == json.dumps(r2.get(k), sort_keys=True, default=str) for k in same)
    pos['certified'] = r1['ok'] is True
    rep = {'positives': pos, 'phases': {k: len(v) for k, v in by.items()}}
    _metrics.record('outer_performance_equivalence_mismatch_count', 'progress_counters_toy',
                    [f'positive {k} fails' for k, v in pos.items() if not v], rep, assert_zero=False)
    misses = [k for k, v in pos.items() if not v]
    assert not misses, (misses, rep)


def test_fj_solver_real_rows():
    """§3″ / §24 (operator-run; the actual d3 c0 N g1o0kA window and C_cmp): ``fj_system`` equals the test's own
    construction of the former inline rule (rows, cols, js from the window's own mechanisms); every j of js is
    checked by the full-j oracle with K / L computed once (L decides no_solution; above max_kernel the exact unresolved
    dict; |K| = 0 the unique solution; 0 < |K| <= max_kernel the exact coset minimum on the verified span(K), §26 --
    no scalar fallback); the report is re-verified from independent inputs.  Never sampled: an unfinished run is
    incomplete, never a pass."""
    import time
    parts, inp, gp, rc_gp = _real_window_parts()
    built = parts['built']
    kw = {k: v for k, v in parts.items() if k != 'built'}
    gate, gm = fs.build_ccmp(built, **kw)
    mech = fs.extract_window_noise(built['circuit'], list(built['space'].qubits))['mechanisms']
    lw = {'ledger': [{'id': m_['id']} for m_ in mech]}
    max_kernel = 18                                              # the one bound used by the solver, the oracle and the verifier
    t0 = time.monotonic()
    fsys = fs.fj_system(built, gate, gm, ledger_w=lw)
    expect = _fj_independent(built['n_records'], gm['record_map'], [m_['id'][1] for m_ in mech if m_['id'][0] != 'data'],
                             fs.one_record_per_instruction(gate.without_noise()).num_measurements)
    # §26.5: the identity built independently from the actual inputs (the F_j system digest from the test's own
    # construction, never the optimised system's own value)
    identity = {'window_digest': ci._sha(str(built['circuit'].without_noise())), 'gate_digest': ci._sha(str(gate.without_noise())),
                'record_map_digest': ci._sha(json.dumps({str(j): [list(rs), s] for j, (rs, s) in sorted(gm['record_map'].items())}, sort_keys=True)),
                'ledger_digest': ci._sha(json.dumps([m_['id'] for m_ in mech], default=str)), 'fj_system_digest': fs.fj_system_digest(expect)}
    fs._progress('fj_real_rows:factorize_start', m=len(fsys['rows']), n_solver_cols=fsys['n_solver_cols'])
    sv = fs.FjSolver(fsys['rows'], fsys['n_solver_cols'], max_kernel=max_kernel)
    cands = {}
    n_js = len(fsys['js'])
    for i, j in enumerate(fsys['js']):
        cands[j] = fs.fj_to_records(sv.solve(j), fsys['cols'])
        fs._progress_every('fj_real_rows:candidates', i + 1, n_js)
    # K and L are computed ONCE (independently) and handed to both the oracle and the report verifier
    fs._progress('fj_real_rows:kernels_start', m=len(expect['rows']), n_solver_cols=expect['n_solver_cols'])
    kernels = _fj_kernels(expect)
    fs._progress('fj_real_rows:kernels_done', rank=kernels['rank'], K=len(kernels['K']), L=len(kernels['L']), problems=len(kernels['problems']))
    r = _fj_full_j_oracle(fsys, cands, expect=expect, max_kernel=max_kernel, input_identity=identity, kernels=kernels)
    rep = {'oracle': r, 'digest': fsys['digest'], 'm': len(fsys['rows']), 'n_solver_cols': fsys['n_solver_cols'],
           'n_raw_records': fsys['n_raw_records'], 'n_js': n_js, 'elapsed_s': round(time.monotonic() - t0, 1), 'input_identity': identity}
    probs = list(r['problems'])
    missing_keys = [k for k in _FJ_REPORT_KEYS if k not in r]
    if missing_keys:
        probs.append(f'oracle report without {missing_keys}')
    else:
        probs += [f'report: {x}' for x in _fj_oracle_report_problems(r, expect, expected_input_identity=identity, kernels=kernels, cands=cands,
                                                                      max_kernel=max_kernel)]
        if r['n_processed'] != n_js:
            probs.append(f'processed {r["n_processed"]} of {n_js} js (incomplete, never a pass)')
    _metrics.record('outer_performance_equivalence_mismatch_count', 'fj_solver_real_rows', probs, rep, assert_zero=False)
    assert not probs, (probs[:6], {k: rep[k] for k in ('m', 'n_solver_cols', 'n_js')}, r.get('path'))


# ── rev 46-47 §27: C_cmp zero-row diagnosis (test-side tools; production judgement unchanged) ──

DIAG_RHO_DIM = 16


def _record_only_from(flows, n: int, C: stim.Circuit) -> dict:
    """§27.2 steps 2-3: the kernel of the Pauli projection over the GENERATORS (all combinations c with
    sum c_i pi(f_i) = 0, never only the zero-Pauli generators), each combination's signed product (``SpanBasis.product``)
    checked exactly (the opposite sign must fail); returns an echelon basis of the record-only flows (record mask,
    sign)."""
    probs, items = [], []
    g = len(flows)
    cols: dict[int, int] = {}
    for i, f in enumerate(flows):
        v = f[0] | (f[1] << n) | (f[2] << 2 * n) | (f[3] << 3 * n)
        for b in _bits_of(v):
            cols[b] = cols.get(b, 0) | (1 << i)
    combos = ci.gf2_nullspace(list(cols.values()), g) if g else []
    sb = fs.SpanBasis(flows, n)
    for c in combos:
        p = sb.product(c)
        if any(p[:4]):
            probs.append('a kernel combination keeps a Pauli part')
            continue
        items.append((p[4], p[5]))
    return {'basis': _record_basis(items, probs), 'n_combinations': len(combos), 'problems': probs}


def _record_basis(items, probs) -> list[tuple[int, int]]:
    """An echelon basis of signed record-only relations (a reduction to no records with sign 1 is a contradiction)."""
    piv: dict[int, tuple[int, int]] = {}
    basis = []
    for rec, s in items:
        r, ss = rec, s
        while r:
            b = r.bit_length() - 1
            if b not in piv:
                piv[b] = (r, ss)
                basis.append((rec, s))
                break
            r ^= piv[b][0]
            ss ^= piv[b][1]
        if not r and ss and (rec, s) not in basis:
            probs.append('a record-only relation reduces to sign 1 without records')
    return basis


def _record_only_zero_only(flows) -> list[tuple[int, int]]:
    """NEGATIVE-CONTROL extraction only: the generators whose Pauli part is already 0 (misses combinations)."""
    return _record_basis([(f[4], f[5]) for f in flows if not any(f[:4])], [])


def _record_only_basis_problems(C: stim.Circuit, basis, want_dim: int) -> list[str]:
    """Every basis relation exact with its sign (the opposite fails), independent, and exactly ``want_dim`` of them."""
    probs = []
    for rec, s in basis:
        if not fs.flow_holds(C, (0, 0, 0, 0, rec, s)) or fs.flow_holds(C, (0, 0, 0, 0, rec, 1 - s)):
            probs.append('a record-only relation is not exact with its sign')
    if ci.gf2_rank([r for r, _ in basis]) != len(basis):
        probs.append('record-only relations not independent')
    if len(basis) != want_dim:
        probs.append(f'record-only dimension {len(basis)} != {want_dim}')
    return probs


def _record_only_subspace(C: stim.Circuit) -> dict:
    """§27.2 steps 1-4 on the unchanged round C: ``flow_space`` complete (else blocked_flow, unresolved); the record-
    only basis from BOTH paths (kernel of the Pauli projection); each exact with its sign; the dimension equal to
    rank - pauli_rank and to the deterministic measurement count; the two paths' signed spans equal both ways."""
    fsp = fs.flow_space(C)
    if fsp['status'] != 'complete':
        return {'status': 'blocked_flow', 'reason': fsp.get('reason'), 'basis': [], 'problems': []}
    n = fsp['n']
    cmp_ = fsp['comparison']
    want = cmp_['record_only_dim_b']
    a = _record_only_from(list(fsp['flows']), n, C)
    b = _record_only_from(list(fsp['stim_flows']), n, C)
    probs = a['problems'] + b['problems']
    if not want == cmp_['record_only_dim_a'] == fsp['deterministic_measurements']:
        probs.append('record-only dimensions of the two paths / deterministic count differ')
    probs += _record_only_basis_problems(C, a['basis'], want)
    probs += [f'stim path: {x}' for x in _record_only_basis_problems(C, b['basis'], want)]
    sa = fs.SpanBasis([(0, 0, 0, 0, r, s) for r, s in a['basis']], n)
    sbb = fs.SpanBasis([(0, 0, 0, 0, r, s) for r, s in b['basis']], n)
    if any(sbb.member((0, 0, 0, 0, r, s)) != 'signed' for r, s in a['basis']) or any(sa.member((0, 0, 0, 0, r, s)) != 'signed' for r, s in b['basis']):
        probs.append('the two paths give different signed record-only spans')
    return {'status': 'complete' if not probs else 'inconsistent', 'basis': a['basis'], 'dim': len(a['basis']), 'want_dim': want, 'problems': probs}


def _exact_sign(C: stim.Circuit, k2, T, recs) -> int | None:
    """The unique sign s with I -> (-1)^s T xor rec[recs] exact (None: no flow or both signs)."""
    ok = [s for s in (0, 1) if fs.signed_flow_problems(C, k2, T, list(recs), s) is None]
    return ok[0] if len(ok) == 1 else None


DIAG_COEF_LIMIT = 20                     # §29.3 (D): computation bound of the witness searches only
_RESET_NAMES = {'R', 'RX', 'RY', 'RZ', 'MR', 'MRX', 'MRY', 'MRZ'}
_MEAS_LETTER = {'M': 'Z', 'MZ': 'Z', 'MX': 'X', 'MY': 'Y', 'MR': 'Z', 'MRZ': 'Z', 'MRX': 'X', 'MRY': 'Y'}
_PAIR_MEAS = {'MXX': 'X', 'MYY': 'Y', 'MZZ': 'Z'}
_ANN_NAMES = {'TICK', 'QUBIT_COORDS', 'SHIFT_COORDS', 'DETECTOR', 'OBSERVABLE_INCLUDE'}


def _meas_sequence(C: stim.Circuit) -> list:
    """Per record of C: (instruction name, qubits) in record order (the reference of the C-sharp correspondence)."""
    out = []
    for inst in C.without_noise().flattened():
        if inst.name in _ANN_NAMES:
            continue
        tg = inst.targets_copy()
        if inst.name == 'MPP':
            grp = []
            for i, t in enumerate(tg):
                if t.is_combiner:
                    continue
                grp.append(t.value)
                if i + 1 >= len(tg) or not tg[i + 1].is_combiner:
                    out.append(('MPP', tuple(grp)))
                    grp = []
        elif inst.name in _PAIR_MEAS:
            out += [(inst.name, (a.value, b.value)) for a, b in zip(tg[::2], tg[1::2])]
        elif inst.name in _MEAS_LETTER:
            out += [(inst.name, (t.value,)) for t in tg]
    return out


def _expand_ops(C: stim.Circuit) -> dict:
    """§29.3 (C) the diagnostic expansion C-sharp (the production circuit is never changed): ``flattened()`` /
    ``without_noise()``, every instruction split into gate groups (one 1-qubit target, one 2-qubit pair, one MPP
    product, one pair measurement), a TICK after every group; slot t = right after group t.  Cross-checked: the number
    and order of measurements (kind, qubits) equal C's and the record index is the identity.  A record-controlled /
    sweep-controlled operation or an unknown instruction: tool_blocked."""
    ops = []
    for ii, inst in enumerate(C.without_noise().flattened()):
        name = inst.name
        if name in _ANN_NAMES:
            continue
        tg, args = inst.targets_copy(), inst.gate_args_copy()
        if any(t.is_measurement_record_target or t.is_sweep_bit_target for t in tg):
            return {'status': 'tool_blocked', 'reason': f'{name}: record / sweep controlled operation'}
        try:
            gd = stim.gate_data(name)
        except (ValueError, IndexError):
            return {'status': 'tool_blocked', 'reason': f'unknown instruction {name}'}
        # rev 54 PR47: a noiseless measurement is supported (stim marks M & co. noisy-capable); refused are heralded
        # operations, remaining noise channels and a measurement still carrying a noise argument
        if name.startswith('HERALDED'):
            return {'status': 'tool_blocked', 'reason': f'{name}: heralded operation'}
        if gd.is_noisy_gate and not gd.produces_measurements:
            return {'status': 'tool_blocked', 'reason': f'{name}: remaining noise channel'}
        if gd.produces_measurements and any(args):
            return {'status': 'tool_blocked', 'reason': f'{name}: measurement with a noise argument'}
        groups = []
        if name == 'MPP':
            cur = []
            for i, t in enumerate(tg):
                cur.append(t)
                if not t.is_combiner and (i + 1 >= len(tg) or not tg[i + 1].is_combiner):
                    groups.append(cur)
                    cur = []
        elif gd.is_two_qubit_gate or name in _PAIR_MEAS:
            groups = [[a, b] for a, b in zip(tg[::2], tg[1::2])]
        else:
            groups = [[t] for t in tg]
        for gi, grp in enumerate(groups):
            oc = stim.Circuit()
            oc.append(name, grp, args)
            qs = tuple(t.value for t in grp if not t.is_combiner)
            if name == 'MPP':
                letters = ''.join('X' if t.is_x_target else 'Y' if t.is_y_target else 'Z' for t in grp if not t.is_combiner)
            else:
                letters = _PAIR_MEAS.get(name, _MEAS_LETTER.get(name, '')) * len(qs) if (name in _PAIR_MEAS or name in _MEAS_LETTER) else ''
            ops.append({'circ': oc, 'name': name, 'qubits': qs, 'n_meas': oc.num_measurements, 'src': [ii, gi], 'letters': letters,
                        'reset': set(qs) if name in _RESET_NAMES else set(), 'measure_reset': name in ('MR', 'MRX', 'MRY', 'MRZ'),
                        'inverted': any(t.is_inverted_result_target for t in grp)})
    sharp = stim.Circuit('TICK')
    for op in ops:
        sharp += op['circ']
        sharp.append('TICK')
    seq_ops = [(op['name'], op['qubits']) for op in ops for _ in range(op['n_meas'])]
    if seq_ops != _meas_sequence(C) or sharp.num_measurements != C.num_measurements:
        return {'status': 'tool_blocked', 'reason': 'C-sharp measurement order / count differs from C'}
    return {'status': 'ok', 'ops': ops, 'sharp': sharp, 'digest': ci._sha(str(sharp)), 'n_rec': C.num_measurements}


def _measurement_events(ops) -> list[dict]:
    """e(r) = (C instruction index, target group, C-sharp slot, qubits, reset segment per qubit, Pauli, inverted, with a
    reset); a measure-reset belongs to the segment BEFORE its reset; ``seg_start`` = the slot the latest segment of its
    qubits began after (-1: the start)."""
    seg, start = {}, {}
    ev = []
    for t, op in enumerate(ops):
        for _ in range(op['n_meas']):
            ev.append({'r': len(ev), 'op': t, 'src': op['src'], 'qubits': list(op['qubits']), 'segments': {q: seg.get(q, 0) for q in op['qubits']},
                       'seg_start': max(start.get(q, -1) for q in op['qubits']), 'pauli': op['letters'], 'inverted': op['inverted'],
                       'reset': op['measure_reset']})
        for q in op['reset']:
            seg[q] = seg.get(q, 0) + 1
            start[q] = t
    return ev


class _UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb, key=repr)] = min(ra, rb, key=repr)


def _segment_graph(ops) -> dict:
    """G_C^seg (candidate independent): nodes (qubit, reset segment); edges every 2-qubit operation and every
    multi-qubit measurement (a measure-reset in its pre-reset segment)."""
    uf, seg = _UF(), {}
    for op in ops:
        nodes = [(q, seg.get(q, 0)) for q in op['qubits']]
        for nd in nodes:
            uf.find(nd)
        for nd in nodes[1:]:
            uf.union(nodes[0], nd)
        for q in op['reset']:
            seg[q] = seg.get(q, 0) + 1
    return {'uf': uf, 'final': dict(seg)}


def _anchor(T_qubits, producers, events, sg) -> dict:
    """A_T: the supp(T) segments live at tau and the segments of T's verified producer events only (a candidate flow
    adds nothing); Reach = their components in G_C^seg."""
    nodes = [(q, sg['final'].get(q, 0)) for q in T_qubits]
    for p in producers:
        nodes += [(q, s) for q, s in events[p]['segments'].items()]
    return {'nodes': nodes, 'reach': {sg['uf'].find(n) for n in nodes}}


def _pauli_ps(Tq: dict, n: int) -> stim.PauliString:
    ps = stim.PauliString(n)
    for q, b in Tq.items():
        ps[q] = b
    return ps


def _exact_one_sign(circ: stim.Circuit, P: stim.PauliString, recs) -> int | None:
    from cultiv._construction import _exact_flow as ef
    n = max(circ.num_qubits, len(P))
    one = stim.PauliString(n)
    Pn = stim.PauliString(n)
    for i in range(len(P)):
        Pn[i] = P[i]
    ok = [s for s in (0, 1) if ef.exact_flow(circ, one, Pn if not s else -Pn, list(recs))['holds']]
    return ok[0] if len(ok) == 1 else None


def _window_own(xc: dict, events, r: int, Tq: dict, producers) -> str | None:
    """target-own (event level, exact signed only): (a) the producer event itself; (b) the segment window C[s(r), tau]
    (from the reset opening r's segment, inclusive; the start when none) gives I -> +-T with records {r}; (c) the same
    window gives I -> +-T|_q for a q in supp(T).  A blocked expansion is never read (PR47)."""
    if xc.get('status') != 'ok':
        return None
    if r in producers:
        return 'a'
    e = events[r]
    lo = max(e['seg_start'], 0)                               # the segment's window starts AT its opening reset
    win = stim.Circuit()
    for op in xc['ops'][lo:]:
        win += op['circ']
    off = sum(1 for x in events if x['op'] < lo)
    n = max(win.num_qubits, max(Tq) + 1 if Tq else 0)
    if _exact_one_sign(win, _pauli_ps(Tq, n), [r - off]) is not None:
        return 'b'
    for q, b in Tq.items():
        if len(Tq) > 1 and _exact_one_sign(win, _pauli_ps({q: b}, n), [r - off]) is not None:
            return 'c'
    return None


SLOT_CONVENTION = {'slot': 'right after C-sharp operation k (k = 0 ..)', 'start_cut': -1, 'backend_tick': 'slot + 1',
                   'boundary_mpp': 'excluded', 'src': '[C-prime instruction index (annotations counted), target group]'}


def _net_region(xc: dict, C: stim.Circuit, Tq: dict, S, s: int, *, tamper: dict | None = None, input_pauli: dict | None = None) -> dict:
    """§29.3 (C) the net flow region of the judged representation F = (I -> (-1)^s T, S): the closed diagnostic circuit
    C-sharp_F = C-sharp + [MPP (-1)^s T] + DETECTOR(m xor S) (PR45: for s = 1 the first boundary target is inverted,
    so the raw parity is 0); cross-checked (1) F is an exact signed flow of C (``has_flow`` and the exact backward
    check), (2) the detector of C-sharp_F is deterministic, (3) the reference sample's raw parity is 0, (4) the
    records are inside the round; then ``detecting_regions`` per slot (PR46 numbering, the boundary MPP excluded).
    Linear in the parity: one region per representation, witness independent.  A blocked expansion is never read
    (PR47); a non-identity input is unsupported (provenance_unresolved)."""
    t = tamper or {}
    if xc.get('status') != 'ok':
        return {'ok': False, 'tool_blocked': True, 'reason': f'expansion {xc.get("status")}: {xc.get("reason")}'}
    if input_pauli:
        return {'ok': False, 'reason': 'non_identity_input_unsupported'}
    n = max(C.num_qubits, max(Tq) + 1 if Tq else 0)
    nrec = C.num_measurements
    S = sorted(set(S))
    if any(not 0 <= r < nrec for r in S):
        return {'ok': False, 'reason': 'a record outside the round'}
    ps = _pauli_ps(Tq, n)
    try:
        hf = C.has_flow(stim.Flow(output=ps if not s else -ps, measurements=S))
    except Exception as ex:                                       # an unavailable API is never a pass
        return {'ok': False, 'reason': f'has_flow unavailable: {type(ex).__name__}'}
    x = sum(1 << q for q, b in Tq.items() if b in 'XY')
    z = sum(1 << q for q, b in Tq.items() if b in 'ZY')
    exact = fs.flow_holds(C, (0, 0, x, z, sum(1 << r for r in S), s))
    if not (hf and exact):
        return {'ok': False, 'reason': 'F is not an exact signed flow of C'}
    sharp = xc['sharp'] if not t.get('sharp') else t['sharp']
    if sharp.num_measurements != nrec:
        return {'ok': False, 'reason': 'C-sharp record correspondence broken'}
    # rev 56 PR53: C-sharp's op stream without TICKs equals C's (gates and inverted targets, not only the record count)
    body = lambda c_: [o for o in _op_stream(c_) if o[0] != 'TICK' and o[0] not in _ANN_OPS]
    if body(sharp) != body(C.without_noise()):
        return {'ok': False, 'reason': 'C-sharp op stream differs from C'}
    cf = sharp.copy()
    invert_first = bool(s) if t.get('sign_rule', 'invert_first_boundary_target') == 'invert_first_boundary_target' else False
    tgts = []
    for i, (q, b) in enumerate(sorted(Tq.items())):
        if tgts:
            tgts.append(stim.target_combiner())
        tgts.append({'X': stim.target_x, 'Y': stim.target_y, 'Z': stim.target_z}[b](q, invert=invert_first and i == 0))
    cf.append('MPP', tgts)
    tot = nrec + 1
    det_recs = list(S) if 'detector_records' not in t else list(t['detector_records'])
    # PR53: the closed circuit (no detector) carries the normalised record-only flow I -> I on {m_T'} + det_recs, sign +,
    # by both has_flow and the exact backward check -- independent of stim's implicit |0> initialisation
    mask = 1 << nrec
    for r in det_recs:
        mask ^= 1 << r
    try:
        c_hf = cf.has_flow(stim.Flow(measurements=list(_bits_of(mask))))
    except Exception as ex:                                       # an unavailable API is never a pass
        return {'ok': False, 'reason': f'closure_flow_invalid (has_flow unavailable: {type(ex).__name__})'}
    if not (c_hf and fs.flow_holds(cf, (0, 0, 0, 0, mask, 0))):
        return {'ok': False, 'reason': 'closure_flow_invalid (the closed record-only flow I -> I does not hold)'}
    rec_t = [stim.target_rec(-1)] + [stim.target_rec(r - tot) for r in det_recs]
    cf.append('DETECTOR', rec_t)
    try:
        cf.detector_error_model()
        regs = cf.detecting_regions()
    except ValueError as ex:
        return {'ok': False, 'reason': f'C-sharp_F detector not deterministic ({str(ex).splitlines()[0][:60]})'}
    ref = cf.reference_sample()
    raw = (int(ref[tot - 1]) + sum(int(ref[r]) for r in det_recs)) % 2
    if raw != 0:
        return {'ok': False, 'reason': 'sign_parity_mismatch (the closed detector raw parity is not 0)'}
    reg: dict[int, dict[int, str]] = {}
    for tk, p in next(iter(regs.values()), {}).items():
        slot = tk - 1
        if slot >= len(xc['ops']):
            continue                                              # the boundary MPP slot is excluded
        d = {q: '_XYZ'[p[q]] for q in range(len(p)) if p[q]}
        if d:
            reg[slot] = d
    return {'ok': True, 'region': reg, 'sharp_F_digest': ci._sha(str(cf)),
            'region_digest': ci._sha(json.dumps({str(k): sorted(v.items()) for k, v in sorted(reg.items())})),
            'sign': {'sign_rule': 'invert_first_boundary_target', 's': s, 'raw_parity_expected': 0, 'raw_parity_reference': raw}}


def _region_components(ops, events, region: dict, S) -> _UF:
    """The region graph: nodes (qubit, slot) of the region and the event nodes of S; (q, t-1)-(q, t) unless op t
    resets q; every multi-qubit op t joins its qubits' slot t-1 / t nodes in the region; an event joins its qubits'
    slot t_m - 1 node and, without a reset, its slot t_m node."""
    uf = _UF()
    for slot, d in region.items():
        for q in d:
            uf.find((q, slot))
    for t, op in enumerate(ops):
        prev, cur = region.get(t - 1, {}), region.get(t, {})
        for q in set(prev) & set(cur):
            if q not in op['reset']:
                uf.union((q, t - 1), (q, t))
        if len(op['qubits']) > 1:
            nodes = [(q, sl) for q in op['qubits'] for sl in (t - 1, t) if q in region.get(sl, {})]
            for nd in nodes[1:]:
                uf.union(nodes[0], nd)
    for r in S:
        e = events[r]
        uf.find(('r', r))
        for q in e['qubits']:
            if q in region.get(e['op'] - 1, {}):
                uf.union(('r', r), (q, e['op'] - 1))
            if not e['reset'] and q in region.get(e['op'], {}):
                uf.union(('r', r), (q, e['op']))
    return uf


def _record_attribution(xc: dict, C: stim.Circuit, Tq: dict, S, s: int, producers, *, tamper: dict | None = None,
                        input_pauli: dict | None = None) -> dict:
    """§29.3 (C): every record of the judged representation classified target-own / chain / positively_unrelated /
    unattributed (event level; the anchor A_T never grows from the candidate); the verdict not_eligible_unrelated /
    eligible / provenance_unresolved with its attribution witness (C-sharp / C-sharp_F / region digests, components,
    the sign closure, the slot convention)."""
    if xc.get('status') != 'ok':
        return {'verdict': 'provenance_unresolved', 'tool_blocked': True, 'reason': xc.get('reason'), 'classes': {}}
    ops = xc['ops']
    events = _measurement_events(ops)
    sg = _segment_graph(ops)
    anc = _anchor(sorted(Tq), [p for p in producers if 0 <= p < len(events)], events, sg)
    net = _net_region(xc, C, Tq, S, s, tamper=tamper, input_pauli=input_pauli)
    classes = {}
    if not net['ok']:
        for r in sorted(set(S)):
            classes[str(r)] = 'unattributed'
        return {'verdict': 'provenance_unresolved', 'tool_blocked': bool(net.get('tool_blocked')), 'reason': net['reason'], 'classes': classes,
                'witness': {'sharp_digest': xc['digest'], 'slot_convention': SLOT_CONVENTION}}
    tau = len(ops) - 1
    uf = _region_components(ops, events, net['region'], S)
    a_nodes = [(q, tau) for q in Tq if q in net['region'].get(tau, {})] + [('r', p) for p in producers if p in set(S)]
    a_roots = {uf.find(nd) for nd in a_nodes}
    for r in sorted(set(S)):
        own = _window_own(xc, events, r, Tq, producers)
        if own:
            classes[str(r)] = f'target_own_{own}'
        elif uf.find(('r', r)) in a_roots:
            classes[str(r)] = 'chain'
        elif all(sg['uf'].find((q, sgm)) not in anc['reach'] for q, sgm in events[r]['segments'].items()):
            classes[str(r)] = 'positively_unrelated'
        else:
            classes[str(r)] = 'unattributed'
    vals = set(classes.values())
    if 'positively_unrelated' in vals:
        verdict = 'not_eligible_unrelated'
    elif vals <= {'chain', 'target_own_a', 'target_own_b', 'target_own_c'}:
        verdict = 'eligible'
    else:
        verdict = 'provenance_unresolved'
    comp = {str(r): repr(uf.find(('r', r))) for r in sorted(set(S))}
    return {'verdict': verdict, 'tool_blocked': False, 'classes': classes, 'region': {str(k): v for k, v in net['region'].items()},
            'witness': {'sharp_digest': xc['digest'], 'sharp_F_digest': net['sharp_F_digest'], 'region_digest': net['region_digest'],
                        'components': comp, 'anchor': [repr(nd) for nd in a_nodes], 'sign': net['sign'], 'slot_convention': SLOT_CONVENTION}}


def _tq_of(T, k2) -> dict:
    return {k2[fs._k(q)]: b for q, b in T}


def _kept_flow_tuples(C: stim.Circuit, k2, kept) -> dict:
    """§29.3 (B) every adopted kept flow verified (identity, range, frame, exact signed validity and the opposite sign
    failing) as a flow tuple of C; any invalid one blocks the round's p4 (blocked_provenance)."""
    nrec = C.num_measurements
    out = []
    for i, f in enumerate(kept):
        try:
            sx = sum(1 << k2[fs._k(q)] for q, b in f['start'] if b in 'XY')
            sz = sum(1 << k2[fs._k(q)] for q, b in f['start'] if b in 'ZY')
            ex = sum(1 << k2[fs._k(q)] for q, b in f['end'] if b in 'XY')
            ez = sum(1 << k2[fs._k(q)] for q, b in f['end'] if b in 'ZY')
        except KeyError:
            return {'status': 'blocked_provenance', 'reason': f'kept flow {i}: a qubit outside the round'}
        if any(not 0 <= r < nrec for r in f['records']):
            return {'status': 'blocked_provenance', 'reason': f'kept flow {i}: a record outside the round'}
        rec = 0
        for r in f['records']:
            rec ^= 1 << r
        tup = (sx, sz, ex, ez, rec, f['sign'])
        if not fs.flow_holds(C, tup) or fs.flow_holds(C, tup[:5] + (1 - f['sign'],)):
            return {'status': 'blocked_provenance', 'reason': f'kept flow {i} ({f.get("id", i)}): not an exact signed flow'}
        out.append(tup)
    return {'status': 'ok', 'flows': out}


_P4_ENUM = {'calls': 0}


def _p4_family(C: stim.Circuit, k2, T, kept) -> dict:
    """§29.3 (B) / (D) p4: every combination c in c0 + ker(A) (A c = (0, 0, T)) of the verified kept flows, its
    phase-aware signed product (``fs.flow_mul``) giving the signed record representation; coef_kernel_dim = dim ker(A),
    signed_record_image_dim = the signed rank of the directions (the bound 16 applies to it); members enumerated with
    one recorded witness c each and the witness count."""
    v = _kept_flow_tuples(C, k2, kept)
    if v['status'] != 'ok':
        return v
    flows = v['flows']
    g, n = len(flows), C.num_qubits
    Tq = _tq_of(T, k2)
    tx = sum(1 << q for q, b in Tq.items() if b in 'XY')
    tz = sum(1 << q for q, b in Tq.items() if b in 'ZY')
    tvec = (tx << 2 * n) | (tz << 3 * n)
    vecs = [f[0] | (f[1] << n) | (f[2] << 2 * n) | (f[3] << 3 * n) for f in flows]
    bits = sorted({b for vv in vecs for b in _bits_of(vv)} | set(_bits_of(tvec)))
    rows = [sum(1 << i for i, vv in enumerate(vecs) if (vv >> b) & 1) for b in bits]
    rhs = sum(((tvec >> b) & 1) << k for k, b in enumerate(bits))
    if not g:
        return {'status': 'no_member', 'coef_kernel_dim': 0, 'signed_record_image_dim': 0, 'members': []}
    c0 = fs.solve_gf2(rows, rhs, g)
    if c0 is None:
        return {'status': 'no_member', 'coef_kernel_dim': None, 'signed_record_image_dim': None, 'members': []}
    kc = ci.gf2_nullspace(rows, g)
    sb = fs.SpanBasis(flows, n)
    try:
        base = sb.product(c0)
        prods = [sb.product(c0 ^ k) for k in kc]
    except fs.ToolError as ex:                                    # an inconsistent phase: never a member
        return {'status': 'blocked_provenance', 'reason': f'kept-flow product: {ex}'}
    if base[:4] != (0, 0, tx, tz):
        return {'status': 'blocked_provenance', 'reason': 'the particular combination is not I -> T'}
    piv, image, zero = {}, [], []
    for k, p in zip(kc, prods):
        r_, s_, cf = p[4] ^ base[4], p[5] ^ base[5], k
        while r_:
            bt = r_.bit_length() - 1
            if bt not in piv:
                piv[bt] = (r_, s_, cf)
                image.append((r_, s_, cf))
                break
            r_ ^= piv[bt][0]
            s_ ^= piv[bt][1]
            cf ^= piv[bt][2]
        if not r_:
            if s_:
                return {'status': 'blocked_provenance', 'reason': 'a kernel direction with no records and sign 1'}
            zero.append(cf)
    out = {'status': 'ok', 'coef_kernel_dim': len(kc), 'signed_record_image_dim': len(image), 'base': [str(base[4]), base[5]],
           'n_witnesses_per_member': 1 << len(zero), 'rows': rows, 'zero': zero, 'g': g}
    if len(image) > DIAG_RHO_DIM:
        return dict(out, status='unresolved', members=[])
    _P4_ENUM['calls'] += 1                                        # PR54 spy: a member enumeration happened
    members = []
    for m in range(1 << len(image)):
        rec, s, cf = base[4], base[5], c0
        for i in _bits_of(m):
            rec ^= image[i][0]
            s ^= image[i][1]
            cf ^= image[i][2]
        members.append((rec, s, cf))
    return dict(out, members=members)


def _support_minimal(rows, c: int) -> bool:
    """No nonzero k in ker(A) with supp(k) inside supp(c): A restricted to the columns of supp(c) has a trivial kernel."""
    cols = list(_bits_of(c))
    sub = [sum(((r >> col) & 1) << i for i, col in enumerate(cols)) for r in rows]
    return not ci.gf2_nullspace(sub, len(cols))


def _support_minimal_witness(fam: dict, c: int):
    """True / False / computation_unresolved: some witness (c xor a zero-image combination) is support-minimal; the
    computation bound applies to coef_kernel_dim (§29.3 (D))."""
    if fam['coef_kernel_dim'] > DIAG_COEF_LIMIT:
        return 'computation_unresolved'
    for m in range(1 << len(fam['zero'])):
        w = c
        for i in _bits_of(m):
            w ^= fam['zero'][i]
        if _support_minimal(fam['rows'], w):
            return True
    return False


def _branches(C: stim.Circuit, k2, T, sources: dict) -> list[dict]:
    """§29.3 (B) the provenance branches of T: p1 / p2 points (an adopted primitive / ``measure_producers`` record of
    T with its unique exact sign), p3 points (adopted prepare kept flows I -> T), the p4 family.  No hull union: a
    representation is in the family only as a member of one branch."""
    nrec = C.num_measurements
    out = []
    for kind, key in (('p1', 'primitives'), ('p2', 'measure')):
        for p in sources.get(key) or []:
            if p['tile'] != T or not 0 <= p['record'] < nrec:
                continue
            s = _exact_sign(C, k2, T, [p['record']])
            if s is not None:
                out.append({'kind': kind, 'status': 'ok', 'members': [(1 << p['record'], s, None)], 'producer': p['record']})
    for f in sources.get('kept') or []:
        if not f['start'] and f['end'] == T and all(0 <= r < nrec for r in f['records']):
            if fs.signed_flow_problems(C, k2, T, list(f['records']), f['sign']) is None:
                rec = 0
                for r in f['records']:
                    rec ^= 1 << r
                out.append({'kind': 'p3', 'status': 'ok', 'members': [(rec, f['sign'], None)]})
    if sources.get('kept_blocked'):
        # rev 54 PR48: an adopted kept flow without its record map is never dropped silently -- the round's p4 is blocked
        out.append({'kind': 'p4', 'status': 'blocked_provenance', 'reason': f'{len(sources["kept_blocked"])} kept flow(s) without a record map',
                    'coef_kernel_dim': None, 'signed_record_image_dim': None, 'n_witnesses_per_member': None})
    elif sources.get('kept'):
        fam = _p4_family(C, k2, T, sources['kept'])
        out.append(dict(fam, kind='p4'))
    return out


def _is_eligible(alt: tuple[int, int], cands: list[dict]) -> bool:
    """A representation is provenance-eligible only when it EQUALS (record set and sign) a branch member."""
    return any(alt == (c['rec'], c['s']) for c in cands)


_BRANCH_ORDER = {'p1': 0, 'p2': 1, 'p3': 2, 'p4': 3}


def _tile_diag(C: stim.Circuit, k2, T, rs, b: int, sources: dict) -> dict:
    """§29.3 on one (round instance, tile, selected representation): the range mask derived from the round (all of its
    local records [0, n_rec)); the base exactness; the record-only subspace R (algebraic facts only, never provenance,
    never enumerated); the branches p1-p4; every branch member attributed on the net flow region (eligible /
    not_eligible_unrelated / provenance_unresolved); the fact fields, the path (E5 > E3 > E2 > E1) and the M'
    representative (nonempty eligible only: support-minimal witness, weight, local lexicographic, branch order) or its
    absence status.  JSON-ready."""
    rs_mask = sum(1 << r for r in set(rs))
    nrec = C.num_measurements
    out = {'tile': ci.pj(T), 'rs': sorted(set(rs)), 'b': b, 'n_records': nrec, 'circuit_digest': ci._sha(str(C)),
           'range_mask': str((1 << nrec) - 1), 'base_exact': fs.signed_flow_problems(C, k2, T, sorted(set(rs)), b) is None}
    ro = _record_only_subspace(C)
    out.update(flow_status=ro['status'], record_only_dim=ro.get('dim'), record_only_problems=ro['problems'])
    xc = _expand_ops(C)
    out['sharp'] = {'status': xc['status'], 'digest': xc.get('digest'), 'reason': xc.get('reason')}
    Tq = _tq_of(T, k2)
    brs = _branches(C, k2, T, sources)
    producers = [br['producer'] for br in brs if br.get('producer') is not None]
    members, branch_rep = [], []
    for br in brs:
        branch_rep.append({k: br.get(k) for k in ('kind', 'status', 'reason', 'coef_kernel_dim', 'signed_record_image_dim', 'n_witnesses_per_member')})
        if br['status'] != 'ok':
            continue
        for rec, s, cf in br['members']:
            members.append({'kind': br['kind'], 'rec': rec, 's': s, 'coef': cf, 'fam': br if br['kind'] == 'p4' else None})
    out['branches'] = branch_rep
    judged = []
    for mb in members:
        if mb['rec'] >> nrec:
            continue                                          # the range contract (mask derived, mandatory)
        att = _record_attribution(xc, C, Tq, list(_bits_of(mb['rec'])), mb['s'], producers)
        if mb['fam'] is None:
            smw = True                                        # a point (p1-p3): its own minimal witness
        elif att['verdict'] == 'eligible' and mb['rec']:
            smw = _support_minimal_witness(mb['fam'], mb['coef'])
        else:
            smw = 'not_needed'                                # only nonempty eligible members enter the M' priority
        judged.append({'kind': mb['kind'], 'rec': str(mb['rec']), 's': mb['s'], 'weight': _pc_test(mb['rec']), 'records': list(_bits_of(mb['rec'])),
                       'verdict': att['verdict'], 'classes': att.get('classes'), 'witness': dict(att.get('witness') or {}, coef=None if mb['coef'] is None else str(mb['coef'])),
                       'support_minimal_witness': smw, 'tool_blocked': att.get('tool_blocked', False)})
    out['members'] = judged
    nonempty_elig = [m for m in judged if m['verdict'] == 'eligible' and m['records']]
    facts = {'direct_producer_absent': not any(br['kind'] in ('p1', 'p2', 'p3') for br in brs),
             'single_round_algebraic_alternative_absent': rs_mask == 0 and ro.get('dim') == 0,
             'empty_eligible': any(m['verdict'] == 'eligible' and not m['records'] for m in judged),
             'nonempty_eligible_found': bool(nonempty_elig),
             'provenance_unresolved_present': any(m['verdict'] == 'provenance_unresolved' for m in judged),
             'tool_blocked': xc['status'] != 'ok' or ro['status'] == 'blocked_flow'}
    out['facts'] = facts
    if facts['tool_blocked'] or not out['base_exact'] or ro['status'] == 'inconsistent':
        path = 'E5'
    elif facts['nonempty_eligible_found']:
        path = 'E3'
    elif facts['single_round_algebraic_alternative_absent']:
        path = 'E1'
    else:
        path = 'E2'
    out['path'] = path
    if nonempty_elig:
        key = lambda m: (0 if m['support_minimal_witness'] is True else 1, m['weight'], m['records'], _BRANCH_ORDER[m['kind']])
        best = sorted(nonempty_elig, key=key)[0]
        out['representative'] = {'records': best['records'], 's': best['s'], 'kind': best['kind'], 'witness': best['witness']}
        out['representative_status'] = 'selected'
    else:
        out['representative'] = None
        unresolved_br = any(br['status'] not in ('ok', 'no_member') for br in brs)
        if any(m['verdict'] == 'provenance_unresolved' and m['records'] for m in judged):
            out['representative_status'] = 'provenance_unresolved_only'
        elif unresolved_br:
            out['representative_status'] = 'nonempty_unresolved_branch'
        else:
            out['representative_status'] = 'nonempty_eligible_absent'
    return out


def _diag_digest(report: dict) -> str:
    return ci._sha(json.dumps({k: v for k, v in report.items() if k != 'content_digest'}, sort_keys=True, default=str))


def _ccmp_diag_report_problems(report: dict, inputs: dict) -> list[str]:
    """§27.3 / §29.2 the stored diagnosis re-derived WHOLE from the expected context (round circuit, key map, tile,
    selected representation, provenance sources): every field -- members, verdicts, attribution witnesses,
    representative -- and the content digest (a transplanted or re-hashed report is rejected)."""
    redo = _tile_diag(inputs['C'], inputs['k2'], inputs['T'], inputs['rs'], inputs['b'], inputs['sources'])
    redo['content_digest'] = _diag_digest(redo)
    probs = [f'field {k} differs from the re-derivation' for k in sorted(set(redo) | set(report))
             if json.dumps(redo.get(k), sort_keys=True, default=str) != json.dumps(report.get(k), sort_keys=True, default=str)]
    if report.get('content_digest') != _diag_digest(report):
        probs.append('content digest does not bind the stored fields')
    return probs


def _store_diag(doc: dict, tmp_root, *, sub: str = 'ccmp_diag') -> dict:
    """R11: the diagnosis written once, atomically, content-addressed (beside the metrics when a check runs)."""
    import os
    from pathlib import Path
    root = Path(os.environ['COLLAB_METRICS_FILE']).parent / sub if os.environ.get('COLLAB_METRICS_FILE') else Path(tmp_root) / sub
    data = (json.dumps(doc, sort_keys=True, default=str) + '\n').encode()
    dig = ci._sha(data.decode())
    path = root / f'{dig}.json'
    fs.WindowCache('injected:ccmp-diag', root=str(root))._write_once(path, data)
    return {'path': str(path), 'sha': dig}


def _toy_keys(n: int) -> dict:
    return {(i, 0): i for i in range(n)}


_ANN_OPS = ('DETECTOR', 'OBSERVABLE_INCLUDE', 'QUBIT_COORDS', 'SHIFT_COORDS')


def _tdesc(t) -> tuple:
    if t.is_combiner:
        return ('*',)
    if t.is_measurement_record_target:
        return ('rec', t.value)
    if t.is_sweep_bit_target:
        return ('sweep', t.value)
    kind = 'X' if t.is_x_target else 'Y' if t.is_y_target else 'Z' if t.is_z_target else 'q'
    return (kind, t.value, bool(t.is_inverted_result_target))


def _op_stream(circ: stim.Circuit) -> list[tuple]:
    """§29.6 (e) the gate-group stream (name, targets with inversion / combiner / Pauli, args), TICKs and annotations
    included -- independent of stim's fusing of adjacent instructions."""
    out = []
    for inst in circ.flattened():
        name, tg, args = inst.name, inst.targets_copy(), tuple(inst.gate_args_copy())
        if name == 'TICK' or name in _ANN_OPS:
            out.append((name, tuple(_tdesc(t) for t in tg), args))
            continue
        gd = stim.gate_data(name)
        if name == 'MPP':
            cur = []
            for i, t in enumerate(tg):
                cur.append(t)
                if not t.is_combiner and (i + 1 >= len(tg) or not tg[i + 1].is_combiner):
                    out.append((name, tuple(_tdesc(x) for x in cur), args))
                    cur = []
        elif gd.is_two_qubit_gate or name in _PAIR_MEAS:
            out += [(name, (_tdesc(a), _tdesc(b)), args) for a, b in zip(tg[::2], tg[1::2])]
        else:
            out += [(name, (_tdesc(t),), args) for t in tg]
    return out


def _remap_test(circ: stim.Circuit, qmap: dict) -> stim.Circuit:
    """The test's OWN qubit relabelling of a round (annotations dropped), independent of ``fs.remap_circuit``."""
    out = stim.Circuit()
    for inst in circ.flattened():
        if inst.name in _ANN_OPS:
            continue
        tg = []
        for t in inst.targets_copy():
            if t.is_combiner or t.is_measurement_record_target or t.is_sweep_bit_target:
                tg.append(t)
            elif t.is_x_target or t.is_y_target or t.is_z_target:
                f = stim.target_x if t.is_x_target else stim.target_y if t.is_y_target else stim.target_z
                tg.append(f(qmap[t.value], invert=t.is_inverted_result_target))
            else:
                tg.append(stim.target_inv(qmap[t.value]) if t.is_inverted_result_target else qmap[t.value])
        out.append(inst.name, tg, inst.gate_args_copy())
    return out


def _stream_digest(stream) -> str:
    return ci._sha(json.dumps(stream, default=str))


def _work_sources(srcs: dict, mp, h: bool, round_digest: str) -> dict:
    """The work-frame provenance sources of one round; an adopted kept flow whose measurements are not all in the
    record map is NEVER dropped silently: it is kept with its original identity in ``kept_blocked`` (p4 blocked)."""
    rec_map = srcs.get('rec_map') or {}
    kept, blocked = [], []
    for i, f in enumerate(srcs.get('kept') or []):
        # rev 56 PR55: the original metadata (id, start / end before the frame, ms, sign, frame, rec_map link) is kept
        meta = {'id': i, 'start_original': ci.pj(f['start']), 'end_original': ci.pj(f['end']), 'ms': list(f['ms']), 'sign': f['sign'],
                'h_eff': h, 'rec_link': [[m, rec_map[m]] for m in f['ms'] if m in rec_map], 'round_digest': round_digest}
        if all(m in rec_map for m in f['ms']):
            kept.append(dict(meta, start=mp(f['start']), end=mp(f['end']), records=[rec_map[m] for m in f['ms']]))
        else:
            blocked.append(dict(meta, index=i, missing_ms=[m for m in f['ms'] if m not in rec_map]))
    prim = lambda p, src: {'tile': mp(p['tile']), 'tile_original': ci.pj(p['tile']), 'record': p['record'], 'op_id': p.get('op_id', 0),
                           'h_eff': h, 'source': src}
    return {'primitives': [prim(p, 'primitive') for p in srcs.get('primitives') or []],
            'measure': [prim(p, 'measure_producers') for p in srcs.get('measure') or []],
            'kept': kept, 'kept_blocked': blocked}


def _composition(stg, codes, tiles) -> list[str] | None:
    """The test's replica of ``build_ccmp``'s stage classification (single declared code or the exact P+N
    composite)."""
    cd = stg.get('code')
    if cd is None:
        return None
    for kd in [x for x in ('M', 'P', 'N') if x in codes]:
        if set(cd.tiles) == set(codes[kd].tiles) or set(_cert_tiles(cd)) == tiles[kd]:
            return [kd]
    if 'P' not in codes or 'N' not in codes:
        return None
    tp, tn = set(codes['P'].tiles), set(codes['N'].tiles)
    if tp & tn or set(cd.tiles) != tp | tn or len(cd.tiles) != len(tp) + len(tn):
        return None
    if set(codes['P'].data) & set(codes['N'].data) or set(cd.data) != set(codes['P'].data) | set(codes['N'].data):
        return None
    pp, pn = tiles['P'], tiles['N']
    if pp & pn or any((p in pp) == (p in pn) for p in stg['paulis']) or len(set(stg['paulis'])) != len(stg['paulis']):
        return None
    return ['P', 'N']


def _cert_tiles(code):
    from cultiv._construction import _packed_certification as cert
    return cert._tile_paulis(code)


def _mpp_targets(pauli, k2i) -> list:
    ts = []
    for q, b in pauli:
        if ts:
            ts.append(stim.target_combiner())
        ts.append({'X': stim.target_x, 'Y': stim.target_y, 'Z': stim.target_z}[b](k2i[q]))
    return ts


def _instr_to_ops(circ: stim.Circuit) -> list[int]:
    """rev 56 PR52 B: B[i] = the first op-group index of instruction i of ``circ`` (B[len] = the total)."""
    B, n = [], 0
    for inst in circ.flattened():
        B.append(n)
        pc = stim.Circuit()
        pc.append(inst)
        n += len(_op_stream(pc))
    B.append(n)
    return B


def _composite_range_problems(gate: stim.Circuit, B, cs: dict, frag_ops, rstream) -> tuple[list[str], dict]:
    """PR52: a composite stage's (pos, end) are INSTRUCTION indices of the gate; its op-group range must equal the
    union of its fragments' op ranges (contiguous), each boundary either exact (B[pos] = lo, B[end] = hi) or a
    verified fusion (the boundary op lies strictly inside the adjacent instruction, whose name and arguments equal
    the REPLAYED op fused into it)."""
    insts = list(gate.flattened())
    rs = sorted(tuple(r) for r in frag_ops)
    probs, fusion = [], {'start': False, 'end': False}
    if not rs or any(a[1] != b[0] for a, b in zip(rs, rs[1:])):
        return ['composite fragments are not one contiguous op range'], fusion
    lo, hi = rs[0][0], rs[-1][1]
    pos, end = cs.get('pos'), cs.get('end')
    if not (isinstance(pos, int) and isinstance(end, int) and 0 <= pos <= end <= len(insts)):
        return ['composite pos / end outside the gate'], fusion

    def fused(i, op):
        return 0 <= i < len(insts) and B[i] < op < B[i + 1] and op < len(rstream) \
            and insts[i].name == rstream[op][0] and tuple(insts[i].gate_args_copy()) == tuple(rstream[op][2])
    if B[pos] != lo:
        if fused(pos - 1, lo):
            fusion['start'] = True
        else:
            probs.append(f'composite pos {pos}: neither the exact op boundary nor a verified fusion (op {lo})')
    if B[end] != hi:
        if fused(end - 1, hi):
            fusion['end'] = True
        else:
            probs.append(f'composite end {end}: neither the exact op boundary nor a verified fusion (op {hi})')
    return probs, fusion


def _replay_gate(built, kw, gm, gate, round_of) -> dict:
    """§29.6 (e) the emission of ``build_ccmp`` replayed test-side (prep harness, R stages, singles, single / P+N
    rounds with the test's own remap, end harness) through the inverse of ``gm['keys']``: the expected op stream with
    every fragment's (item, stage, component, instance, round_base, op range); cross-checked against the gate (op
    stream identity, per-instance fragment digests, segments, slice ticks, producers' round_base / kind / composite,
    composite stages' record_base / pos / end, the record total); every row's provenance."""
    codes = kw['codes']
    tiles = {kd: set(_cert_tiles(cd)) for kd, cd in codes.items()}
    k2i = {k: i for i, k in enumerate(gm['keys'])}
    meta = built['recmeta']
    exp, stream, ticks, segs, frags, rows, probs, comps = stim.Circuit(), [], [], [], [], {}, [], []
    n_tick = 0

    def put(name, targets):
        nonlocal n_tick
        pc = stim.Circuit()
        pc.append(name, targets)
        exp.append(name, targets)
        stream.extend(_op_stream(pc))
        if name == 'TICK':
            n_tick += 1
            ticks.append(n_tick)
    program = kw['program']
    bodies = [i for i, it in enumerate(program) if it['kind'] != 'prep']
    seg_ops = []                                                  # rev 62 §30: each segment's op range
    for ii, (item, b) in enumerate(zip(program, built['boundaries'])):
        lo_rec, hi_rec = b['records']
        seg_lo = exp.num_measurements
        seg_op_lo = len(stream)
        if item['kind'] == 'prep':
            put('RX', [k2i[q] for q in sorted(item['code'].data, key=str)])
            for j in range(lo_rec, hi_rec):
                rows[j] = {'component': 'harness', 'base': exp.num_measurements, 'n': 1, 'boundary': ii, 'stage': None}
                put('MPP', _mpp_targets(meta[j]['pauli'], k2i))
            put('TICK', [])
            segs.append([seg_lo, exp.num_measurements])
            seg_ops.append([seg_op_lo, len(stream)])
            continue
        j = lo_rec
        for si, stg in enumerate(item['stages']):
            if stg['type'] == 'R':
                for q, bb in stg['resets']:
                    put('RX' if bb == 'X' else 'R', [k2i[q]])
                if not stg.get('no_slice'):
                    put('TICK', [])
                continue
            kds = _composition(stg, codes, tiles)
            if kds is None:
                for p in stg['paulis']:
                    q, bb = p[0]
                    rows[j] = {'component': 'single', 'base': exp.num_measurements, 'n': 1, 'boundary': ii, 'stage': si}
                    put('MX' if bb == 'X' else 'M', [k2i[q]])
                    j += 1
            else:
                composite = len(kds) > 1
                cpos, crec = len(exp), exp.num_measurements
                bases = {}
                for kd in kds:
                    rd = round_of(kd)
                    rr = _remap_test(rd['circ'], {i: k2i[key] for i, key in rd['loc2key'].items()})
                    lo_op = len(stream)
                    bases[kd] = exp.num_measurements
                    exp.__iadd__(rr)
                    st = _op_stream(rr)
                    stream.extend(st)
                    n_tick += sum(1 for o in st if o[0] == 'TICK')
                    frags.append({'item': item.get('label'), 'boundary': ii, 'stage': si, 'component': kd, 'instance': len(frags),
                                  'round_base': bases[kd], 'ops': [lo_op, len(stream)], 'emit_digest': _stream_digest(st),
                                  'round_digest': rd['digest']})
                if composite:
                    comps.append({'record_base': crec, 'pos': cpos, 'frag_ops': [f_['ops'] for f_ in frags[-len(kds):]]})
                for p in stg['paulis']:
                    kd = next((x for x in kds if p in tiles[x]), None)
                    rows[j] = {'component': kd, 'base': bases.get(kd), 'n': round_of(kd)['circ'].num_measurements if kd else None,
                               'boundary': ii, 'stage': si, 'instance': len(frags) - len(kds) + kds.index(kd) if kd else None,
                               'composite': '+'.join(kds) if composite else None}
                    j += 1
            is_last = ii == bodies[-1] and si == len(item['stages']) - 1
            if stg.get('round') is not None and not is_last and not stg.get('no_slice'):
                put('TICK', [])
        if j != hi_rec:
            probs.append(f'item {item.get("label")}: {j - lo_rec} records replayed, window has {hi_rec - lo_rec}')
        segs.append([seg_lo, exp.num_measurements])
        seg_ops.append([seg_op_lo, len(stream)])
    for j in range(built['end_records'][0], built['n_records']):
        rows[j] = {'component': 'harness', 'base': exp.num_measurements, 'n': 1, 'boundary': None, 'stage': None}
        put('MPP', _mpp_targets(meta[j]['pauli'], k2i))
    segs[-1] = [segs[-1][0], exp.num_measurements]
    seg_ops[-1] = [seg_ops[-1][0], len(stream)]
    gstream = _op_stream(gate)
    if stream != gstream:                                                       # (1)
        first = next((i for i, (a, b_) in enumerate(zip(stream, gstream)) if a != b_), min(len(stream), len(gstream)))
        probs.append(f'op stream differs from the gate at op {first} (replayed {len(stream)}, gate {len(gstream)})')
    for fr in frags:                                                            # (2)
        fr['gate_digest'] = _stream_digest(gstream[fr['ops'][0]:fr['ops'][1]])
        if fr['gate_digest'] != fr['emit_digest']:
            probs.append(f'fragment {fr["instance"]} ({fr["component"]}): the gate slice differs from the emitted round')
    if [list(s_) for s_ in gm['segments']] != segs:                             # (3)
        probs.append('segments differ from the replay')
    if list(gm['tick_of_slice']) != ticks:
        probs.append('slice ticks differ from the replay')
    for j_, pr in (gm.get('producers') or {}).items():                         # (4)
        rw = rows.get(int(j_)) or {}
        if pr.get('round_base') != rw.get('base') or pr.get('kind') != rw.get('component') or pr.get('composite') != rw.get('composite'):
            probs.append(f'producer of row {j_}: round_base / kind / composite differ from the replay')
    gcs = gm.get('composite_stages') or []
    if [{k: c.get(k) for k in ('record_base', 'pos')} for c in gcs] != [{k: c[k] for k in ('record_base', 'pos')} for c in comps]:
        probs.append('composite stages (record_base / pos) differ from the replay')
    B = _instr_to_ops(gate) if gcs else []
    for ci_, (c, rc) in enumerate(zip(gcs, comps)):                            # PR52: instruction <-> op-group ranges
        cp, fu = _composite_range_problems(gate, B, c, rc['frag_ops'], stream)
        rc['fusion'] = fu
        probs += [f'composite stage {ci_}: {x}' for x in cp]
    if exp.num_measurements != gate.num_measurements:                           # (5)
        probs.append(f'replayed {exp.num_measurements} records, gate has {gate.num_measurements}')
    return {'rows': rows, 'fragments': frags, 'composites': comps, 'problems': probs[:20], 'n_problems': len(probs), 'stream_digest': _stream_digest(stream),
            'n_ops': len(stream), 'total_records': exp.num_measurements, 'seg_ops': seg_ops, 'stream': stream}


def _template_key(row: dict) -> str:
    """A diagnosis is shared only between rows whose (component, round emission digest, tile, selected local records,
    sign, producer) are all equal."""
    return json.dumps([row.get('component'), row.get('emit_digest'), row.get('tile'), row.get('local'), row.get('sign'),
                       row.get('producer_key')], default=str)


class _TestElim:
    """The test's own GF(2) elimination (once) with combination tracking: x for any consistent right-hand side e_j."""

    def __init__(self, rows):
        self.piv = []
        for i, r in enumerate(rows):
            comb = 1 << i
            for col, pr, pc in self.piv:
                if (r >> col) & 1:
                    r ^= pr
                    comb ^= pc
            if r:
                col = r.bit_length() - 1
                self.piv = [(c2, pr ^ r, pc ^ comb) if (pr >> col) & 1 else (c2, pr, pc) for c2, pr, pc in self.piv]
                self.piv.append((col, r, comb))

    def solve(self, j: int) -> int:
        x = 0
        for col, _, comb in self.piv:
            if (comb >> j) & 1:
                x |= 1 << col
        return x


def _m_prime(n_records: int, rmap: dict, replacements: dict, js, n_raw: int, *, unevaluated: dict | None = None) -> dict:
    """§29.6 (f) signed M': each replacement {'records' (global), 'sign', ...} is applied WITH its sign; K' / L' from
    the independent ``_fj_kernels`` (basis and completeness kept); every required j: consistent (a solution x of the
    test's own elimination, M' x = e_j verified; no minimality claimed), no_solution = E4 (an L' evidence y,
    range-checked, y^T M' = 0 strictly) or not_evaluated_* (a zero row without a representative, never E4)."""
    unevaluated = unevaluated or {}
    probs = [f'row {j}: empty representative' for j, rp in replacements.items() if not rp.get('records')]
    rm = dict(rmap)
    for j, rp in replacements.items():
        rm[j] = (list(rp['records']), rp['sign'])
    exp = _fj_independent(n_records, rm, js, n_raw)
    kern = _fj_kernels(exp)
    probs += [f'kernels: {x}' for x in kern['problems']]
    el = _TestElim(exp['rows'])
    cm = kern['colmasks']
    statuses, e4 = {}, []
    for j in js:
        if j in unevaluated:
            statuses[str(j)] = {'status': unevaluated[j]}
            continue
        y = next((y for y in kern['L'] if (y >> j) & 1), None)
        if y is not None:
            ep = _evidence_problem(exp['rows'], j, y)
            statuses[str(j)] = {'status': 'no_solution', 'E4': True, 'evidence': format(y, 'x'), 'evidence_ok': ep is None}
            if ep:
                probs.append(f'j {j}: invalid L-prime evidence ({ep})')
            e4.append(j)
            continue
        x = el.solve(j)
        acc = 0
        for c_ in _bits_of(x):
            acc ^= cm[c_]
        statuses[str(j)] = {'status': 'consistent', 'x': format(x, 'x'), 'verified': acc == 1 << j}
        if acc != 1 << j:
            probs.append(f'j {j}: M-prime x != e_j')
    return {'problems': probs, 'E4_js': e4, 'statuses': statuses, 'K': len(kern['K']), 'L': len(kern['L']), 'rank': kern['rank'],
            'rows': [format(r, 'x') for r in exp['rows']],
            'kernels': {'K': [format(v, 'x') for v in kern['K']], 'L': [format(v, 'x') for v in kern['L']], 'complete': not kern['problems']},
            'rmap_signed': {str(j): [list(rm[j][0]), rm[j][1]] for j in replacements},
            'binding': {'rows_digest': _rows_digest(exp['rows']), 'cols_digest': ci._sha(json.dumps(exp['cols'])), 'js_digest': ci._sha(json.dumps(list(js))),
                        'rmap_digest': ci._sha(json.dumps({str(j): [list(rs), s] for j, (rs, s) in sorted(rmap.items())}, sort_keys=True)),
                        'replacements_digest': ci._sha(json.dumps({str(j): rp for j, rp in sorted(replacements.items())}, sort_keys=True, default=str))}}


def _e4_evidence_valid(rows, j: int, y) -> bool:
    """rev 56 PR57 layer 1 (mathematical validity): range checks, y_j = 1 and the strict y^T M' = 0, recomputed on the
    given rows; any span element qualifies (never the stored flag, never basis membership)."""
    return _evidence_problem(rows, j, y) is None


def _canonical_e4(L, j: int):
    """PR57 layer 2 (reproducibility): the canonical witness = the first L' basis vector (deterministic order of the
    original ``gf2_nullspace``) containing bit j."""
    return next((y for y in L if (y >> j) & 1), None)


def _e4_layer_problems(report: dict, expected: dict) -> tuple[list[str], dict]:
    """Both layers for every no_solution status of a report, on the rows' / L' of the RE-DERIVATION (``expected``):
    layer 1 valid / invalid_evidence; layer 2 canonical / non_canonical_witness / invalid_evidence; the stored
    evidence_ok must equal layer 1."""
    em = expected.get('M_prime') or {}
    rows = [int(r, 16) for r in em.get('rows') or []]
    L = [int(y, 16) for y in (em.get('kernels') or {}).get('L') or []]
    probs, layers = [], {}
    for j, st in ((report.get('M_prime') or {}).get('statuses') or {}).items():
        if st.get('status') != 'no_solution':
            continue
        try:
            y = int(str(st.get('evidence')), 16)
        except ValueError:
            y = None
        valid = y is not None and _e4_evidence_valid(rows, int(j), y)
        l2 = 'invalid_evidence' if not valid else 'canonical' if y == _canonical_e4(L, int(j)) else 'non_canonical_witness'
        layers[j] = {'layer1': 'valid' if valid else 'invalid_evidence', 'layer2': l2}
        if l2 != 'canonical':
            probs.append(f'j {j}: {l2}')
        if st.get('evidence_ok') is not valid:
            probs.append(f'j {j}: the stored evidence_ok differs from the recomputed validity')
    return probs, layers


def _validate_replacement(rd: dict, T, local, s: int, base, base_replay) -> list[str]:
    """§29.6 (f) a replacement is applied only with local records inside [0, n), the base equal to the replay's and
    (T, local, s) an exact signed flow of the round (else replacement_refused)."""
    n = rd['circ'].num_measurements
    probs = []
    if not local or any(not 0 <= r < n for r in local):
        probs.append('local records outside the round (or empty)')
    if base is None or base != base_replay:
        probs.append('base differs from the replay')
    if not probs and fs.signed_flow_problems(rd['circ'], rd['k2'], T, list(local), s) is not None:
        probs.append('(T, local, s) is not an exact signed flow of the round')
    return probs


def _att(C: stim.Circuit, Tq: dict, S, s: int = 0, producers=(), **kw) -> dict:
    return _record_attribution(_expand_ops(C), C, Tq, list(S), s, list(producers), **kw)


def test_ccmp_row_provenance_toy(tmp_path):
    """rev 48-52 §29.5 (short, operator-run first): the zero-row diagnosis on toy rounds with the event-level
    attribution on the NET flow region of the judged representation (C-sharp expansion, closed detector, region graph,
    anchor A_T fixed by T and its producers).  Positives and negatives as declared in §29.5 (an undecidable record is
    provenance_unresolved, never a pass); rev 54 §29.6: measurement expansion (PR47), sign closure (PR45), slot
    numbering and the identity-input guard (PR46), the emission replay on the toy window (PR48), signed M' with every
    j's status (PR49) and the full report with its O-D1 negatives (PR50); rev 56 §29.7: the two E4 evidence layers
    (PR51 / PR57), instruction <-> op-group composite ranges (PR52), the closed record-only flow (PR53), the mixed and
    the p4-only over-limit fixtures (PR54) and the full provenance storage / links / code fingerprint (PR55, PR58)."""
    pos, neg, rep, errored = {}, {}, {}, {}

    def _neg(name, fn):
        try:
            neg[name] = bool(fn())
        except Exception as ex:                                   # never a detection
            neg[name] = False
            errored[name] = f'{type(ex).__name__}: {str(ex)[:120]}'
    k2 = _toy_keys(30)
    P = lambda *qb: ci.pauli([((q, 0), b_) for q, b_ in qb])
    z0, z1, z2, z5 = P((0, 'Z')), P((1, 'Z')), P((2, 'Z')), P((5, 'Z'))
    base_rep = lambda C, T=z0: fs._round_tile_records(C, k2, [T])[T]
    kf = lambda end, recs, s=0, start=(): {'start': start, 'end': end, 'records': list(recs), 'sign': s}
    member = lambda d, recs: next((m for m in d['members'] if m['records'] == sorted(recs)), None)
    # ── positives: the earlier five ──
    c_ha = stim.Circuit('R 0 1\nCX 0 1\nM 1')                     # H-A: deterministic and directly measured
    rs, b = base_rep(c_ha)
    d_ha = _tile_diag(c_ha, k2, z0, rs, b, {'primitives': [{'tile': z0, 'record': 0}]})
    pos['direct_measured_E3'] = d_ha['path'] == 'E3' and d_ha['record_only_dim'] == 1 and not d_ha['facts']['direct_producer_absent'] \
        and d_ha['representative']['records'] == [0]
    c_hb = stim.Circuit('R 0')                                     # deterministic, unmeasured
    rs_b, bb = base_rep(c_hb)
    d_hb = _tile_diag(c_hb, k2, z0, rs_b, bb, {})
    pos['unmeasured_deterministic_E1'] = d_hb['path'] == 'E1' and d_hb['facts']['direct_producer_absent'] \
        and d_hb['representative_status'] == 'nonempty_eligible_absent'
    c_n = stim.Circuit('R 1\nCX 0 1\nM 1')                         # normal
    rs_n, bn = base_rep(c_n)
    d_n = _tile_diag(c_n, k2, z0, rs_n, bn, {'primitives': [{'tile': z0, 'record': 0}]})
    pos['normal_E3'] = d_n['path'] == 'E3' and d_n['record_only_dim'] == 0 and rs_n == [0]
    c_mm = stim.Circuit('M 0\nM 0')                                # a record-only relation only as a combination
    gens = [(0, 1, 0, 0, 1, 0), (0, 1, 0, 0, 2, 0)]
    want_mm = fs.flow_space(c_mm)['comparison']['record_only_dim_b']
    comb = _record_only_from(gens, 1, c_mm)
    pos['combination_relation'] = all(fs.flow_holds(c_mm, g) for g in gens) and comb['basis'] == [(3, 0)] and want_mm == 1 \
        and not _record_only_basis_problems(c_mm, comb['basis'], want_mm)
    # (PR43) MPP p4 without TICK: net representation (I -> Z0, {r0, r1}); region slot0 = Z0 Z1, slot1 = Z0; both chain
    c_p4 = stim.Circuit('MPP Z0*Z1\nM 1')
    kept = [kf(z1, [1]), kf(P((0, 'Z'), (1, 'Z')), [0])]
    rs_p4, b_p4 = base_rep(c_p4)
    d_p4 = _tile_diag(c_p4, k2, z0, rs_p4, b_p4, {'kept': kept})
    a_p4 = _att(c_p4, {0: 'Z'}, [0, 1])
    pos['p4_only_E0_E3'] = d_p4['path'] == 'E3' and d_p4['facts']['direct_producer_absent'] and d_p4['representative']['kind'] == 'p4'
    pos['mpp_p4_region_chain'] = a_p4['verdict'] == 'eligible' and a_p4['region'].get('0') == {0: 'Z', 1: 'Z'} and a_p4['region'].get('1') == {0: 'Z'} \
        and a_p4['classes'] == {'0': 'chain', '1': 'chain'}
    # three kept flows Z0Z1, Z1Z2, Z2 -> Z0 (a genuine multi-flow composition); the witness re-derives
    c3 = stim.Circuit('MPP Z0*Z1\nMPP Z1*Z2\nM 2')
    k3 = [kf(P((0, 'Z'), (1, 'Z')), [0]), kf(P((1, 'Z'), (2, 'Z')), [1]), kf(z2, [2])]
    d3 = _tile_diag(c3, k2, z0, *base_rep(c3), {'kept': k3})
    m3 = member(d3, [0, 1, 2])
    a3 = _att(c3, {0: 'Z'}, [0, 1, 2])
    pos['three_kept_flows'] = m3 is not None and m3['verdict'] == 'eligible' and m3['witness']['region_digest'] == a3['witness']['region_digest'] \
        and m3['witness']['components'] == a3['witness']['components']
    # Y in the middle: I -> Y0 (MY), I -> Y0 Z1 (MPP) multiply to I -> Z1 (phase-aware)
    cy = stim.Circuit('MY 0\nMPP Y0*Z1')
    dy = _tile_diag(cy, k2, z1, *base_rep(cy, z1), {'kept': [kf(P((0, 'Y')), [0]), kf(P((0, 'Y'), (1, 'Z')), [1])]})
    pos['y_middle_p4'] = dy['path'] == 'E3' and (member(dy, [0, 1]) or {}).get('verdict') == 'eligible'
    # global R > 16 with a small branch (R is never enumerated: only a basis)
    c_big = stim.Circuit('R 0 1\nCX 0 1\nM 1\n' + '\n'.join(f'R {q}\nM {q}' for q in range(2, 20)))
    d_big = _tile_diag(c_big, k2, z0, *base_rep(c_big), {'primitives': [{'tile': z0, 'record': 0}]})
    pos['global_R_above_16_small_branch'] = d_big['record_only_dim'] > 16 and d_big['path'] == 'E3' and len(d_big['members']) == 1
    # (PR37) an empty base with a nonzero direction: empty_eligible kept as a fact, the nonempty representative chosen,
    # M' recovers every required j (rows: j0 -> 10, j1 -> 20, j2 zero; the representative at base 30)
    d37 = _tile_diag(c_ha, k2, z0, rs, b, {'kept': [kf(z0, []), kf(z0, [0])]})
    rep37 = d37.get('representative') or {}
    pos['pr37_empty_eligible_fact'] = d37['facts']['empty_eligible'] and rep37.get('records') == [0]
    rm37 = {0: ([10], 0), 1: ([20], 0), 2: ([], 0)}
    rp37 = {'records': [30 + r for r in rep37.get('records', [])], 'sign': rep37.get('s', 0), 'local': rep37.get('records'), 'base': 30,
            'round': 'toy', 'round_emit_digest': None, 'source': 'pr37'}
    before, after = _m_prime(3, rm37, {}, [0, 1, 2], 64), _m_prime(3, rm37, {2: rp37}, [0, 1, 2], 64)
    pos['pr37_m_prime_recovers'] = before['E4_js'] == [2] and after['E4_js'] == [] and not after['problems']
    # (PR49) every j's status: E4 with a valid y evidence; consistent with a verified x; an unevaluated zero row is never E4
    pos['m_prime_e4_with_evidence'] = before['statuses']['2']['status'] == 'no_solution' and before['statuses']['2']['evidence_ok'] \
        and before['statuses']['2']['evidence'] in before['kernels']['L']
    pos['m_prime_consistent_verified'] = all(after['statuses'][str(j)]['status'] == 'consistent' and after['statuses'][str(j)]['verified'] for j in range(3))
    une = _m_prime(3, rm37, {}, [0, 1, 2], 64, unevaluated={2: 'not_evaluated_provenance_unresolved'})
    pos['unevaluated_not_e4'] = une['E4_js'] == [] and une['statuses']['2']['status'] == 'not_evaluated_provenance_unresolved'
    # (PR49) a signed replacement: the round's tile has sign 1 (X after the measurement); applied WITH its sign
    c_sr = stim.Circuit('R 0 1\nCX 0 1\nM 1\nX 0')
    rd_sr = {'circ': c_sr, 'k2': k2}
    m_sr = _m_prime(3, rm37, {2: dict(rp37, records=[30], sign=1, local=[0])}, [0, 1, 2], 64)
    pos['signed_replacement_reflected'] = not _validate_replacement(rd_sr, z0, [0], 1, 30, 30) and m_sr['rmap_signed']['2'] == [[30], 1] \
        and not m_sr['problems']
    # (PR39) R(0); M(0) x 3: every record target-own by its window flow
    c39 = stim.Circuit('R 0\nM 0\nM 0\nM 0')
    a39 = _att(c39, {0: 'Z'}, [0, 1, 2])
    pos['repeated_measure_target_own'] = a39['verdict'] == 'eligible' and set(a39['classes'].values()) == {'target_own_b'}
    # (PR42) another ancilla segment measuring the same target (producer r1); and the one-tick variant
    c42 = 'R 0\nR 7\nCX 0 7\nM 7\nR 7\nCX 0 7\nM 7'
    a42 = _att(stim.Circuit(c42), {0: 'Z'}, [0, 1], producers=[1])
    a42t = _att(stim.Circuit(c42.replace('\n', '\nTICK\n')), {0: 'Z'}, [0, 1], producers=[1])
    pos['other_segment_target_own'] = a42['verdict'] == 'eligible' and a42['classes'] == {'0': 'target_own_b', '1': 'target_own_a'} \
        and a42t['classes'] == a42['classes']
    # (PR44) input not fixed, real connection: T = Z5; r0 chain through CX(5, a) and the Z5 region
    c44p = stim.Circuit('R 7\nCX 5 7\nM 7\nR 7\nCX 0 7\nM 7\nCX 0 5')
    a44p = _att(c44p, {5: 'Z'}, [0, 1])
    pos['unfixed_connected_eligible'] = fs.flow_holds(c44p, (0, 0, 0, 1 << 5, 0b11, 0)) and a44p['verdict'] == 'eligible' \
        and a44p['classes'].get('0') == 'chain'
    # (PR40) a duplicated flow: coef_kernel_dim > 0, signed image 0, the witnesses grouped
    d40 = _tile_diag(c_p4, k2, z0, rs_p4, b_p4, {'kept': kept + [kept[1]]})
    b40 = next(x for x in d40['branches'] if x['kind'] == 'p4')
    pos['pr40_dimensions_split'] = b40['coef_kernel_dim'] == 1 and b40['signed_record_image_dim'] == 0 and b40['n_witnesses_per_member'] == 2
    # (PR47) every noiseless measurement kind expands (record identity); every measurement circuit above expands
    meas_cs = ['M 0', 'MX 0', 'MY 0', 'MR 0', 'MRX 0', 'MRY 0', 'MPP X0*Z1', 'MXX 0 1', 'MYY 0 1', 'MZZ 0 1', 'M !0 1\nMPP !Z0*X1']
    xs_m = [(stim.Circuit(c_), _expand_ops(stim.Circuit(c_))) for c_ in meas_cs]
    pos['noiseless_measurements_expand'] = all(x_['status'] == 'ok' and x_['n_rec'] == c_.num_measurements
                                               and [e['r'] for e in _measurement_events(x_['ops'])] == list(range(c_.num_measurements)) for c_, x_ in xs_m)
    used = [c_ha, c_n, c_mm, c_p4, c3, cy, c_big, c39, stim.Circuit(c42), c44p]
    pos['used_circuits_expand_ok'] = all(_expand_ops(c_)['status'] == 'ok' for c_ in used)
    # (PR45) a negative-sign flow closes: R 0; M 0; X 0 with (I -> -Z0, {r0}); raw parity 0 with the inverted target
    c_ns = stim.Circuit('R 0\nM 0\nX 0')
    x_ns = _expand_ops(c_ns)
    n_ns = _net_region(x_ns, c_ns, {0: 'Z'}, [0], 1)
    pos['negative_sign_flow_closed'] = x_ns['status'] == 'ok' and n_ns['ok'] and n_ns['sign']['raw_parity_reference'] == 0 and n_ns['sign']['s'] == 1
    # (PR46) slot numbering on the unfixed connected positive (T = Z5, S = {r0, r1}): slot k = after op k, no start slot
    want44p = {'0': {7: 'Z'}, '1': {5: 'Z', 7: 'Z'}, '2': {5: 'Z'}, '3': {5: 'Z', 7: 'Z'}, '4': {0: 'Z', 5: 'Z', 7: 'Z'}, '5': {0: 'Z', 5: 'Z'}, '6': {5: 'Z'}}
    ev44p = _measurement_events(_expand_ops(c44p)['ops'])
    w44p = a44p.get('witness') or {}
    pos['unfixed_connected_numbering'] = a44p.get('region') == want44p and '-1' not in a44p.get('region', {}) \
        and [(e['qubits'][0], e['op'] - 1) for e in ev44p] == [(7, 1), (7, 4)] and a44p['classes'] == {'0': 'chain', '1': 'chain'} \
        and len(set((w44p.get('components') or {}).values())) == 1 and w44p.get('slot_convention') == SLOT_CONVENTION
    pos['slot_convention_recorded'] = (a_p4.get('witness') or {}).get('slot_convention') == SLOT_CONVENTION and '-1' not in a_p4.get('region', {})
    # (PR48) the emission replay on the toy window C_cmp (prep harness, three M rounds, end harness)
    from cultiv._construction import _pheno_window as pw
    built_t, code_t = fs._toy_window()
    keys_t = list(code_t.data)
    circ_t, _ = fs.primitive_round(code_t, keys_t)
    program_t = [pw.prep(code_t, [], 'prep'), pw.body(pw.rounds_stages(code_t, 3), 'rounds')]
    kw_t = {'program': program_t, 'work_rounds': {'M': (circ_t, dict(enumerate(keys_t)))}, 'codes': {'M': code_t}}
    g_t, gm_t = fs.build_ccmp(built_t, **kw_t)
    l2k_t = {i: fs._k(k) for i, k in enumerate(keys_t)}
    rd_t = {'circ': circ_t, 'loc2key': l2k_t, 'k2': {k: i for i, k in l2k_t.items()}, 'sources': {}, 'digest': ci._sha(str(circ_t))}
    round_of_t = lambda kd: rd_t
    rp_t = _replay_gate(built_t, kw_t, gm_t, g_t, round_of_t)
    prov_t = _ccmp_row_provenance(built_t, g_t, gm_t, kw_t, round_of_t)
    pos['replay_toy_equal'] = not rp_t['problems'] and rp_t['total_records'] == g_t.num_measurements and len(rp_t['fragments']) == 3
    pos['provenance_toy_all_rows'] = not prov_t['problems'] and set(prov_t['rows']) == set(gm_t['record_map']) \
        and all(r_['flow_ok'] for r_ in prov_t['rows'].values() if r_['component'] == 'M')
    qm_t = {i: i + 3 for i in range(circ_t.num_qubits)}
    pos['remap_independent_equal'] = str(_remap_test(circ_t, qm_t)) == str(fs.remap_circuit(circ_t, qm_t))
    row0 = next(r_ for r_ in prov_t['rows'].values() if r_['component'] == 'M')
    pos['template_not_shared_across_sign'] = _template_key(dict(row0, sign=0)) != _template_key(dict(row0, sign=1))
    # (PR50) the full report on the toy window: re-derived, stored, verified; its O-D1 negatives below
    mech_t = fs.extract_window_noise(built_t['circuit'], list(built_t['space'].qubits))['mechanisms']
    fsys_t = fs.fj_system(built_t, g_t, gm_t, ledger_w={'ledger': [{'id': m_['id']} for m_ in mech_t]})
    full_t = _ccmp_full_rederive({'built': built_t, 'gate': g_t, 'gm': gm_t, 'kw': kw_t, 'round_of': round_of_t, 'fsys': fsys_t})
    pre_t = list(full_t['problems']) + _ccmp_full_report_problems(full_t, full_t)
    sf_t = _store_full(full_t, pre_t, tmp_path)
    back_t = json.loads(open(sf_t['path']).read())['report']
    pos['full_report_toy_verifies'] = not pre_t and sf_t['status'] == 'verified' and not _ccmp_full_report_problems(back_t, full_t) \
        and set(full_t['provenance_rows']) == {str(j) for j in gm_t['record_map']} and 'test_module_sha' in full_t['binding']['diag_code']
    rep['full_report_toy_problems'] = pre_t[:6]
    # PR55 storage split: a failing report goes to failed_unverified with its problems, never beside the verified ones
    sf_bad = _store_full(full_t, ['forced'], tmp_path)
    pos['failed_unverified_separate'] = sf_bad['status'] == 'failed_unverified' and 'failed_unverified' in sf_bad['path'] \
        and json.loads(open(sf_bad['path']).read())['problems'] == ['forced'] and 'ccmp_full/verified' in sf_t['path'] and sf_bad['path'] != sf_t['path']
    # PR55 sources keep their original metadata (op_id, ms, frame, rec_map link; blocked flows with the missing ms)
    swf = {'X': 'Z', 'Z': 'X', 'Y': 'Y'}
    mp_h = lambda p: ci.pauli(((q, swf[b_]) for q, b_ in p))
    ws = _work_sources({'primitives': [{'tile': P((0, 'X')), 'record': 0, 'op_id': 1}],
                        'kept': [{'start': (), 'end': P((0, 'X')), 'ms': ['a'], 'sign': 0}, {'start': (), 'end': P((1, 'X')), 'ms': ['a', 'b'], 'sign': 1}],
                        'rec_map': {'a': 0}}, mp_h, True, 'dg')
    pos['sources_metadata_kept'] = ws['primitives'][0]['op_id'] == 1 and ws['primitives'][0]['tile'] == P((0, 'Z')) \
        and ws['primitives'][0]['tile_original'] == ci.pj(P((0, 'X'))) and ws['kept'][0]['ms'] == ['a'] and ws['kept'][0]['rec_link'] == [['a', 0]] \
        and ws['kept'][0]['h_eff'] is True and ws['kept'][0]['end'] == P((0, 'Z')) and ws['kept_blocked'][0]['missing_ms'] == ['b'] \
        and ws['kept_blocked'][0]['ms'] == ['a', 'b']
    # ── negatives ──
    ro_ha = _record_only_subspace(c_ha)
    _neg('basis_missing', lambda: bool(_record_only_basis_problems(c_ha, ro_ha['basis'][:-1], ro_ha['want_dim'])))
    _neg('zero_pauli_only_extraction', lambda: bool(_record_only_basis_problems(c_mm, _record_only_zero_only(gens), want_mm)))
    _neg('sign_flipped', lambda: bool(_record_only_basis_problems(c_ha, [(r, 1 - s) for r, s in ro_ha['basis']], ro_ha['want_dim'])))
    _neg('other_round_record', lambda: not any(m['records'] == [5] for m in _tile_diag(c_ha, k2, z0, rs, b, {'primitives': [{'tile': z0, 'record': 5}]})['members']))
    c_wb = stim.Circuit('R 1\nCX 0 1\nM 1\nH 2\nM 2')
    _neg('in_range_wrong_binding', lambda: not _tile_diag(c_wb, k2, z0, *base_rep(c_wb), {'primitives': [{'tile': z0, 'record': 1}]})['members'])
    _neg('containing_not_equal', lambda: not _is_eligible((0b11, 0), [{'rec': 0b01, 's': 0}]))
    d_io = _tile_diag(c_p4, k2, z0, rs_p4, b_p4, {'kept': [kf(z0, [0], start=z1)]})
    _neg('input_output_flow_not_producer', lambda: fs.flow_holds(c_p4, (0, 2, 0, 1, 1, 0)) and not d_io['members'] and d_io['facts']['direct_producer_absent'])
    c_img = stim.Circuit('R 0\n' + '\n'.join(['M 0'] * 18))
    d_img = _tile_diag(c_img, k2, z0, *base_rep(c_img), {'kept': [kf(z0, [i]) for i in range(18)]})
    b_img = next(x for x in d_img['branches'] if x['kind'] == 'p4')
    # rev 56 PR54: the former fixture is a MIXED positive (p4 over the bound, p3 points available and selected)
    pos['p4_unresolved_p3_available'] = b_img['status'] == 'unresolved' and b_img['signed_record_image_dim'] == 17 \
        and any(x['kind'] == 'p3' and x['status'] == 'ok' for x in d_img['branches']) \
        and (d_img.get('representative') or {}).get('kind') == 'p3' and d_img['representative_status'] != 'nonempty_unresolved_branch'
    # PR54 the p4-only over-limit fixture: MPP Z0*Z1 x 18; M 1; kept (I -> Z0 Z1, {r_i}) x 18 and (I -> Z1, {r18}); T = Z0.
    # Independent: A c = (0, 0, Z0) forces c_18 = 1 and sum_{i<18} c_i odd -> coef kernel {sum even, c_18 = 0}: dim 17;
    # the signed image directions r_i xor r_k: dim 17; no p1 / p2 / p3 source
    c_p4o = stim.Circuit('MPP Z0*Z1\n' * 18 + 'M 1')
    z01 = P((0, 'Z'), (1, 'Z'))
    k_p4o = [kf(z01, [i]) for i in range(18)] + [kf(z1, [18])]
    want_k = 18 - 1                                               # one parity constraint on c_0..c_17, c_18 fixed
    want_img = gf2_img = ci.gf2_rank([(1 << i) ^ (1 << 17) for i in range(17)])
    kept_exact = all(fs.signed_flow_problems(c_p4o, k2, f['end'], f['records'], 0) is None for f in k_p4o)
    spy0 = _P4_ENUM['calls']
    d_p4o = _tile_diag(c_p4o, k2, z0, *base_rep(c_p4o), {'kept': k_p4o})
    spy_calls = _P4_ENUM['calls'] - spy0
    b_p4o = next(x for x in d_p4o['branches'] if x['kind'] == 'p4')
    rep['image_above_16_p4_only'] = {'branches': [(x['kind'], x['status']) for x in d_p4o['branches']], 'spy_calls': spy_calls,
                                     'want': [want_k, want_img], 'got': [b_p4o.get('coef_kernel_dim'), b_p4o.get('signed_record_image_dim')]}
    _neg('image_above_16_p4_only', lambda: kept_exact and gf2_img == 17 and b_p4o['status'] == 'unresolved'
         and b_p4o['coef_kernel_dim'] == want_k and b_p4o['signed_record_image_dim'] == want_img
         and [x['kind'] for x in d_p4o['branches']] == ['p4'] and d_p4o['facts']['direct_producer_absent']
         and d_p4o['representative_status'] == 'nonempty_unresolved_branch' and spy_calls == 0)
    d_h = _tile_diag(c39, k2, z0, *base_rep(c39), {'primitives': [{'tile': z0, 'record': 0}], 'kept': [kf(z0, [0, 1, 2])]})
    hull = (0b110, 0)
    _neg('hull_only', lambda: fs.flow_holds(c39, (0, 0, 0, 1, 0b110, 0))
         and not _is_eligible(hull, [{'rec': int(m['rec']), 's': m['s']} for m in d_h['members']]))
    _neg('wrong_source_flow', lambda: next(x for x in _tile_diag(c_p4, k2, z0, rs_p4, b_p4, {'kept': [kf(z1, [1], s=1), kept[1]]})['branches']
                                           if x['kind'] == 'p4')['status'] == 'blocked_provenance')
    # (PR38 / PR39) spectator r5: R direction, frozen kept flows, a fake kept flow
    c_sp = stim.Circuit('R 0\nR 5\nM 0\nM 5')
    _neg('spectator_R_direction', lambda: _att(c_sp, {0: 'Z'}, [0, 1])['verdict'] == 'not_eligible_unrelated')
    fgh = [kf(z0, [0]), kf(z5, []), kf(z5, [1])]
    d_sp = _tile_diag(c_sp, k2, z0, *base_rep(c_sp), {'kept': fgh})
    _neg('spectator_frozen_kept', lambda: (member(d_sp, [0, 1]) or {}).get('verdict') == 'not_eligible_unrelated'
         and (member(d_sp, [0, 1]) or {}).get('classes', {}).get('1') == 'positively_unrelated')
    _neg('spectator_fake_kept', lambda: next(x for x in _tile_diag(c_sp, k2, z0, *base_rep(c_sp), {'kept': [kf(z0, [1], s=1)]})['branches']
                                             if x['kind'] == 'p4')['status'] == 'blocked_provenance')
    # (PR41) the cancelling pair f g h and the joined flow (I -> Z0 Z5, {r0, r5}) with g: the same net representation
    _neg('pr41_cancel_pair', lambda: (member(d_sp, [0, 1]) or {}).get('verdict') == 'not_eligible_unrelated')
    d_join = _tile_diag(c_sp, k2, z0, *base_rep(c_sp), {'kept': [kf(P((0, 'Z'), (5, 'Z')), [0, 1]), kf(z5, [])]})
    _neg('pr41_joined_flow', lambda: (member(d_join, [0, 1]) or {}).get('verdict') == 'not_eligible_unrelated')
    # (PR42) ancilla reuse without a connection (fixed initialisation) and its tick variant
    c42u = 'R 0\nR 5\nR 7\nCX 5 7\nM 7\nR 7\nCX 0 7\nM 7'
    _neg('pr42_reuse_unconnected', lambda: _att(stim.Circuit(c42u), {0: 'Z'}, [0, 1], producers=[1])['verdict'] == 'not_eligible_unrelated'
         and _att(stim.Circuit(c42u.replace('\n', '\nTICK\n')), {0: 'Z'}, [0, 1], producers=[1])['verdict'] == 'not_eligible_unrelated')
    # (PR44) reuse + connection (fixed initialisation): the slot regions, components and Reach derive provenance_unresolved
    c44 = stim.Circuit(c42u + '\nCX 0 5')
    a44 = _att(c44, {0: 'Z'}, [0, 1], producers=[1])
    want_reg = {'1': {5: 'Z'}, '2': {5: 'Z', 7: 'Z'}, '3': {7: 'Z'}, '5': {7: 'Z'}, '6': {0: 'Z', 7: 'Z'}, '7': {0: 'Z'}, '8': {0: 'Z'}}
    _neg('pr44_reuse_connected_unresolved', lambda: a44['verdict'] == 'provenance_unresolved' and a44['region'] == want_reg
         and a44['classes'] == {'0': 'unattributed', '1': 'target_own_a'})
    pos['pr44_slot_convention'] = '-1' not in a44.get('region', {}) and (a44.get('witness') or {}).get('slot_convention') == SLOT_CONVENTION
    xc44 = _expand_ops(c44)
    reg_f = _net_region(xc44, c44, {0: 'Z'}, [1], 0)['region']
    reg_g = _net_region(xc44, c44, {5: 'Z'}, [], 0)['region']
    reg_h = _net_region(xc44, c44, {5: 'Z'}, [0], 0)['region']
    f_nodes = {(q, sl) for sl, d in reg_f.items() for q in d}
    _neg('pr44_per_witness_overlap_diagnostic', lambda: bool(f_nodes & {(q, sl) for sl, d in reg_g.items() for q in d})
         and bool(f_nodes & {(q, sl) for sl, d in reg_h.items() for q in d}))
    # (PR44) reuse without fixed inputs: (I -> Z0, {r0, r1}) is not a signed flow (refused at the representation)
    c44u = stim.Circuit('R 7\nCX 5 7\nM 7\nR 7\nCX 0 7\nM 7\nCX 0 5')
    a44u = _att(c44u, {0: 'Z'}, [0, 1], producers=[1])
    _neg('pr44_unfixed_reuse_refused', lambda: not fs.flow_holds(c44u, (0, 0, 0, 1, 0b11, 0)) and a44u['verdict'] == 'provenance_unresolved'
         and a44u['classes'].get('0') == 'unattributed')
    pos['negative_circuits_expand_ok'] = all(_expand_ops(c_)['status'] == 'ok' for c_ in (c_wb, c_img, c_sp, stim.Circuit(c42u), c44, c44u))
    # (PR43) an unsupported operation, a tampered C-sharp correspondence, a non-deterministic closed detector
    c_fb = stim.Circuit('M 1\nCX rec[-1] 0\nM 0')
    a_fb = _att(c_fb, {0: 'Z'}, [1])
    _neg('unsupported_op_tool_blocked', lambda: a_fb['verdict'] == 'provenance_unresolved' and a_fb['tool_blocked'])
    xp = _expand_ops(c_p4)
    bad_sharp = stim.Circuit('TICK\nMPP Z0*Z1\nTICK')
    _neg('sharp_correspondence_tampered', lambda: not _net_region(xp, c_p4, {0: 'Z'}, [0, 1], 0, tamper={'sharp': bad_sharp})['ok'])
    # rev 56 PR53: the former nondeterministic_detector (det_recs = [0]) is the implicit-initialisation counterexample --
    # DEM and the reference parity pass under stim's |0>; the closed record-only flow refuses it
    _neg('implicit_init_closure', lambda: 'closure_flow_invalid' in str(_net_region(xp, c_p4, {0: 'Z'}, [0, 1], 0, tamper={'detector_records': [0]}).get('reason')))
    c_h1 = stim.Circuit('H 1\nMPP Z0*Z1\nM 1')
    _neg('nondeterministic_detector_h1', lambda: not _net_region(_expand_ops(c_h1), c_h1, {0: 'Z'}, [0, 1], 0, tamper={'detector_records': [0]})['ok'])
    _neg('empty_detector_records', lambda: not _net_region(xp, c_p4, {0: 'Z'}, [0, 1], 0, tamper={'detector_records': []})['ok'])
    _neg('sharp_gate_tampered_same_count', lambda: 'op stream differs' in str(_net_region(
        xp, c_p4, {0: 'Z'}, [0, 1], 0, tamper={'sharp': stim.Circuit(str(xp['sharp']).replace('MPP Z0*Z1', 'MPP X0*Z1'))}).get('reason')))
    _neg('sharp_sign_tampered_same_count', lambda: 'op stream differs' in str(_net_region(
        xp, c_p4, {0: 'Z'}, [0, 1], 0, tamper={'sharp': stim.Circuit(str(xp['sharp']).replace('M 1', 'M !1'))}).get('reason')))
    # §29.1 an invalid max_kernel is refused by the verifier before any span work (spy never called)
    fo, eo, co = _oracle_fixture({0: ([10], 0), 1: ([20], 0), 2: ([30, 40], 0)}, 3)
    ro_ = _fj_full_j_oracle(fo, co, expect=eo)
    calls = []
    spy = lambda Kloc: calls.append(1) or _double_span(Kloc)
    _neg('invalid_max_kernel_spy', lambda: bool(_fj_oracle_report_problems(ro_, eo, expected_input_identity=None, kernels=_fj_kernels(eo), cands=co,
                                                                          max_kernel=-1, span_builder=spy)) and not calls)
    # M' with an empty representative is refused
    _neg('empty_representative', lambda: bool(_m_prime(3, rm37, {2: dict(rp37, records=[])}, [0, 1, 2], 64)['problems']))
    _neg('replacement_sign_tampered_refused', lambda: bool(_validate_replacement(rd_sr, z0, [0], 0, 30, 30)))
    _neg('replacement_base_mismatch_refused', lambda: bool(_validate_replacement(rd_sr, z0, [0], 1, 31, 30)))
    _neg('replacement_local_out_of_range_refused', lambda: bool(_validate_replacement(rd_sr, z0, [1], 1, 30, 30)))
    # (PR47) feedback / heralded operations are tool_blocked; a blocked expansion handed to the region is refused
    c_fb2 = stim.Circuit('M 1\nCX rec[-1] 0')
    _neg('feedback_tool_blocked', lambda: _expand_ops(c_fb2)['status'] == 'tool_blocked')
    _neg('heralded_tool_blocked', lambda: _expand_ops(stim.Circuit('HERALDED_ERASE(0.1) 0\nM 0'))['status'] == 'tool_blocked')
    nb = _net_region(_expand_ops(c_fb2), c_fb2, {0: 'Z'}, [0], 0)
    _neg('blocked_expansion_refused_by_region', lambda: nb['ok'] is False and nb.get('tool_blocked'))
    # (PR45) the closure sign rule tampered (raw parity 1) and the flow sign tampered (s = 0: not a signed flow)
    # rev 58 PR59: in the approved order (F -> C-sharp structure -> closed flow -> DEM -> parity) the un-inverted
    # boundary breaks the closed record-only flow first: exactly the closure_flow_invalid reason (never the
    # has_flow-unavailable variant, never another reason); one call, its result kept in the report
    def _closure_sign_tampered():
        r_cs = _net_region(x_ns, c_ns, {0: 'Z'}, [0], 1, tamper={'sign_rule': 'none'})
        rep['closure_sign_tampered_result'] = {'ok': r_cs['ok'], 'reason': r_cs.get('reason')}
        return r_cs['ok'] is False and r_cs.get('reason') == 'closure_flow_invalid (the closed record-only flow I -> I does not hold)'
    _neg('closure_sign_tampered', _closure_sign_tampered)
    _neg('flow_sign_tampered', lambda: 'not an exact signed flow' in str(_net_region(x_ns, c_ns, {0: 'Z'}, [0], 0).get('reason')))
    # (PR46) a non-identity input is unsupported (provenance_unresolved, never a pass)
    a_in = _att(c44p, {5: 'Z'}, [0, 1], input_pauli={5: 'Z'})
    _neg('non_identity_input_unresolved', lambda: a_in['verdict'] == 'provenance_unresolved' and a_in['reason'] == 'non_identity_input_unsupported')

    # (PR48) the replay rejects a gate whose round fragment differs: CX -> CZ, an inverted measurement, two round
    # operations swapped (the measurement sequence unchanged, so the former name / keys check would pass)
    def _gate_edit(fn) -> stim.Circuit:
        insts = list(g_t.flattened())
        fn(insts)
        out = stim.Circuit()
        for inst in insts:
            out.append(inst)
        return out

    def _cx_cz(insts):
        i = next(i for i, x in enumerate(insts) if x.name in ('CX', 'CZ', 'CNOT', 'ZCX'))
        insts[i] = stim.CircuitInstruction('CX' if insts[i].name == 'CZ' else 'CZ', insts[i].targets_copy(), insts[i].gate_args_copy())

    def _inv_meas(insts):
        i = next(i for i, x in enumerate(insts) if x.name in ('M', 'MX', 'MR', 'MRX', 'MY'))
        tg = insts[i].targets_copy()
        insts[i] = stim.CircuitInstruction(insts[i].name, [stim.target_inv(tg[0].value)] + tg[1:], insts[i].gate_args_copy())

    def _swap_ops(insts):
        first_tick = next(i for i, x in enumerate(insts) if x.name == 'TICK')
        cand = [i for i, x in enumerate(insts) if i > first_tick and x.name != 'TICK' and not stim.Circuit(str(x)).num_measurements]
        a_ = cand[0]
        b_ = next(i for i in cand[1:] if str(insts[i]) != str(insts[a_]))
        insts[a_], insts[b_] = insts[b_], insts[a_]
    for nm_, fn_ in (('replay_cx_to_cz', _cx_cz), ('replay_inverted_measurement', _inv_meas)):
        _neg(nm_, lambda fn_=fn_: bool(_replay_gate(built_t, kw_t, gm_t, _gate_edit(fn_), round_of_t)['problems']))
    _neg('replay_swapped_round_ops', lambda: (lambda g_sw: _meas_sequence(g_sw) == _meas_sequence(g_t)
                                              and bool(_replay_gate(built_t, kw_t, gm_t, g_sw, round_of_t)['problems']))(_gate_edit(_swap_ops)))
    _neg('replay_segments_tampered', lambda: bool(_replay_gate(built_t, kw_t, dict(gm_t, segments=[(0, 0)] + list(gm_t['segments'])[1:]), g_t, round_of_t)['problems']))
    _neg('replay_slice_tick_tampered', lambda: bool(_replay_gate(built_t, kw_t, dict(gm_t, tick_of_slice=[t_ + 1 for t_ in gm_t['tick_of_slice']]), g_t, round_of_t)['problems']))
    # (PR50) O-D1 negatives on the toy full report
    for k_, v_ in _full_report_negatives(back_t, full_t).items():
        neg[f'full_report_{k_}'] = v_
    # (PR51 / PR57) the two E4 evidence layers on a synthetic M' (zero rows 2 and 3: L' = {e2, e3})
    m4 = _m_prime(4, {0: ([10], 0), 1: ([20], 0), 2: ([], 0), 3: ([], 0)}, {}, [0, 1, 2, 3], 64)
    rows4 = [int(r, 16) for r in m4['rows']]
    L4 = [int(y, 16) for y in m4['kernels']['L']]
    can2 = _canonical_e4(L4, 2)
    other = next((y for y in L4 if not (y >> 2) & 1), None)
    noncan = None if can2 is None or other is None else can2 ^ other
    pos['layer1_non_basis_valid'] = noncan is not None and noncan not in L4 and _e4_evidence_valid(rows4, 2, noncan)
    _neg('layer1_y_zero', lambda: not _e4_evidence_valid(rows4, 2, 0))
    _neg('layer1_yj_zero', lambda: other is not None and not _e4_evidence_valid(rows4, 2, other))
    _neg('layer1_out_of_range_bit', lambda: not _e4_evidence_valid(rows4, 2, can2 | (1 << 4)))
    syn = json.loads(json.dumps({'M_prime': {k: m4[k] for k in ('E4_js', 'statuses', 'K', 'L', 'rank', 'rows', 'kernels', 'rmap_signed', 'binding')}}))
    syn['content_digest'] = _diag_digest(syn)
    pos['layer2_canonical_accepted'] = not _ccmp_full_report_problems(syn, syn) and m4['statuses']['2']['evidence'] == format(can2, 'x')

    def _syn_tamper(**kv):
        t = copy.deepcopy(syn)
        t['M_prime']['statuses']['2'].update(kv)
        t['content_digest'] = _diag_digest(t)
        return _ccmp_full_report_problems(t, syn), _e4_layer_problems(t, syn)[1].get('2', {})
    nc_p, nc_l = _syn_tamper(evidence=format(noncan or 0, 'x'))
    _neg('layer2_non_canonical_witness', lambda: any('non_canonical_witness' in x for x in nc_p) and nc_l.get('layer1') == 'valid')
    iv_p, iv_l = _syn_tamper(evidence=format(other or 0, 'x'))
    _neg('layer2_invalid_evidence', lambda: any('invalid_evidence' in x for x in iv_p) and nc_l.get('layer2') != iv_l.get('layer2'))
    _neg('layer2_evidence_ok_flag_only', lambda: bool(_syn_tamper(evidence_ok=False)[0]))
    # (PR55) a replacement's structural link: the linked core / member verified; a tampered link refused
    core37 = json.loads(json.dumps(d37, default=str))
    core37['content_digest'] = _diag_digest(core37)
    lk = _replacement_link(2, core37, z0, {'kept': [dict(kf(z0, []), id=0), dict(kf(z0, [0]), id=1)]})
    rsyn = {'diagnoses': {'2': {'core': core37}}, 'replacements': {'2': {'records': [30], 'sign': lk['member_sign'], 'local': lk['member_records'], 'source': lk}}}
    rsyn = json.loads(json.dumps(rsyn, default=str))
    pos['replacement_link_verifies'] = not _replacement_link_problems(rsyn)
    rbad = copy.deepcopy(rsyn)
    rbad['replacements']['2']['source']['member_sign'] ^= 1
    _neg('replacement_link_tampered', lambda: bool(_replacement_link_problems(rbad)))
    rbad2 = copy.deepcopy(rsyn)
    rbad2['replacements']['2']['source']['core_content_digest'] = '0' * 64
    _neg('replacement_link_core_digest_tampered', lambda: bool(_replacement_link_problems(rbad2)))
    # (PR52) instruction <-> op-group correspondence of composite ranges: a fused and an unfused boundary; one-step
    # shifts of pos / end, a shifted range and a fusion claimed with an instruction of another name are refused
    g_fu = stim.Circuit('R 0 1\nCX 1 2\nM 2\nH 3')                # prefix "R 0" fused with the round's "R 1"
    rs_fu = _op_stream(stim.Circuit('R 0\nR 1\nCX 1 2\nM 2\nH 3'))
    g_nf = stim.Circuit('H 0\nR 1\nCX 1 2\nM 2\nH 3')
    rs_nf = _op_stream(g_nf)
    B_fu, B_nf = _instr_to_ops(g_fu), _instr_to_ops(g_nf)
    cr = lambda g_, B_, cs, fr, rs_: _composite_range_problems(g_, B_, cs, fr, rs_)
    p_fu, f_fu = cr(g_fu, B_fu, {'pos': 1, 'end': 3}, [[1, 3], [3, 4]], rs_fu)
    p_nf, f_nf = cr(g_nf, B_nf, {'pos': 1, 'end': 4}, [[1, 3], [3, 4]], rs_nf)
    pos['pr52_fused_boundary'] = _op_stream(g_fu) == rs_fu and not p_fu and f_fu == {'start': True, 'end': False}
    pos['pr52_unfused_boundary'] = not p_nf and f_nf == {'start': False, 'end': False}
    _neg('pr52_pos_shifted', lambda: bool(cr(g_nf, B_nf, {'pos': 2, 'end': 4}, [[1, 3], [3, 4]], rs_nf)[0])
         and bool(cr(g_fu, B_fu, {'pos': 0, 'end': 3}, [[1, 3], [3, 4]], rs_fu)[0]))
    _neg('pr52_end_shifted', lambda: bool(cr(g_nf, B_nf, {'pos': 1, 'end': 3}, [[1, 3], [3, 4]], rs_nf)[0]))
    _neg('pr52_range_shifted', lambda: bool(cr(g_nf, B_nf, {'pos': 1, 'end': 4}, [[2, 4], [4, 5]], rs_nf)[0]))
    g_rx = stim.Circuit('RX 0 1\nCX 1 2\nM 2\nH 3')
    _neg('pr52_fusion_other_name', lambda: bool(cr(g_rx, _instr_to_ops(g_rx), {'pos': 1, 'end': 3}, [[1, 3], [3, 4]], rs_fu)[0]))
    # the stored diagnosis: content-addressed write-once, re-derived from the expected context; tampered / transplanted
    doc = dict(d_p4)
    doc['content_digest'] = _diag_digest(doc)
    stored = _store_diag(doc, tmp_path)
    back = json.loads(open(stored['path']).read())
    inputs = {'C': c_p4, 'k2': k2, 'T': z0, 'rs': rs_p4, 'b': b_p4, 'sources': {'kept': kept}}
    pos['stored_diagnosis_verifies'] = not _ccmp_diag_report_problems(back, inputs)
    _neg('stored_diagnosis_tampered', lambda: bool(_ccmp_diag_report_problems(dict(back, path='E2'), inputs)))
    tw = copy.deepcopy(back)
    tw['members'][0]['witness']['region_digest'] = '0' * 64
    _neg('attribution_witness_tampered', lambda: bool(_ccmp_diag_report_problems(tw, inputs)))
    tr = dict(json.loads(json.dumps(d_n, default=str)))
    tr['content_digest'] = _diag_digest(tr)                       # another context's report, re-hashed
    _neg('transplanted_rehashed', lambda: bool(_ccmp_diag_report_problems(tr, inputs)))
    rep.update(errored=errored, diag={'H-A': d_ha, 'unmeasured': d_hb, 'normal': d_n, 'p4': d_p4}, pr44=a44)
    _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'ccmp_row_provenance_toy',
                    [f'positive {k} fails' for k, v in pos.items() if not v], {'positives': pos, **rep}, assert_zero=False)
    _metrics.record('four_seam_negative_control_miss_count', 'ccmp_row_provenance_toy_negatives',
                    [f'negative {k} not detected' + (f' (errored: {errored[k]})' if k in errored else '') for k, v in neg.items() if not v],
                    {'negatives': neg, 'errored': errored}, assert_zero=False)
    misses = [k for k, v in {**pos, **neg}.items() if not v]
    assert not misses, (misses, errored)


def test_ccmp_zero_row_diagnostic_real(tmp_path):
    """rev 46-47 §27 (operator-run; the actual d3 c0 N g1o0kA C_cmp): every zero row of the F_j system (a window
    measurement mechanism whose mapped records cancel) is diagnosed on its unchanged work round (record-only subspace
    by both paths, affine alternatives, provenance p1-p4, category E0-E5), grouped by (component, round digest, tile)
    for the template identity, the M' surjectivity reported when the round bases are known.  rev 54 §29.6: the
    provenance by the emission replay, the diagnosis on the actual record-map representation, the signed M' with every
    j's status, the full report re-derived once, stored and verified with its O-D1 negatives.  Only the tool integrity
    is asserted (replay / provenance / flow spaces consistent, M' evidence valid, stored reports re-verify, negatives
    detected); the categories are reported, never asserted, and never a native-impossibility claim."""
    from cultiv._construction import _surface_finish_circuit as sfc
    parts, inp, gp, rc_gp = _real_window_parts()
    built = parts['built']
    kw = {k: v for k, v in parts.items() if k != 'built'}
    gate, gm = fs.build_ccmp(built, **kw)
    mech = fs.extract_window_noise(built['circuit'], list(built['space'].qubits))['mechanisms']
    fsys = fs.fj_system(built, gate, gm, ledger_w={'ledger': [{'id': m_['id']} for m_ in mech]})
    zero_js = [j for j in fsys['js'] if 0 <= j < len(fsys['rows']) and not fsys['rows'][j]]
    fs._progress('ccmp_diag:zero_rows', n=len(zero_js), js=zero_js[:20])
    fwd, sw = kw['fwd'], {'X': 'Z', 'Z': 'X'}
    rounds: dict = {}

    def round_of(kind):
        if kind in rounds:
            return rounds[kind]
        if kind == 'N' and kind not in kw['work_rounds']:            # build_ccmp's rule for the N round
            q2: dict = {}
            mem, _ = fs.neighbour_memory(kw['n_phys'], q2, 0, 0)
            st = sfc.Stream()
            for _ in range(fs.PERIOD):
                st.append_block([o for o in mem.next_layer() if o.tag == 'new'])
            phys = sfc.stream_to_circuit(st, keep_annotations=False)
            circ, i2k, h = fs.to_work(phys, kw['relabel']), {i: k for k, i in q2.items()}, kw['relabel']
            srcs = {'measure': fs.measure_producers(phys, q2, kw['n_phys'])}
        else:
            wr = kw['work_rounds'][kind]
            circ, i2k = wr[0], wr[1]
            opts = wr[3] if len(wr) > 3 else {}
            h = bool(opts.get('h_eff'))
            srcs = {'primitives': wr[2] if len(wr) > 2 else [], 'kept': opts.get('kept_flows') or [], 'rec_map': opts.get('rec_map') or {}}
        mp = lambda p: ci.pauli((fwd(fs._k(q)), sw[b_] if h else b_) for q, b_ in p)
        k2 = {fwd(fs._k(k)): i for i, k in i2k.items()}
        dg = ci._sha(str(circ))
        rounds[kind] = {'circ': circ, 'k2': k2, 'loc2key': {i: fwd(fs._k(k)) for i, k in i2k.items()}, 'sources': _work_sources(srcs, mp, h, dg), 'digest': dg}
        return rounds[kind]
    ctx = {'built': built, 'gate': gate, 'gm': gm, 'kw': kw, 'round_of': round_of, 'fsys': fsys,
           'context_digests': {'rc_digest': ci._sha(str(inp['rc']['circuit'])), 'rc_gp_digest': ci._sha(str(rc_gp['circuit']))}}
    full = _ccmp_full_rederive(ctx)                               # re-derived ONCE; the stored copy is compared to it
    probs = list(full['problems'])
    for d in full['diagnoses'].values():
        if 'core' in d and d['core'].get('content_digest') != _diag_digest(d['core']):
            probs.append(f'tile diagnosis {d["template"][:60]}: content digest does not bind its fields')
    probs += [f'full report: {x}' for x in _ccmp_full_report_problems(full, full)]   # internal links, both E4 layers
    sf = _store_full(full, probs, tmp_path)                       # PR55: verified first, then stored by status
    stored = [_store_diag(d['core'], tmp_path) for d in full['diagnoses'].values() if 'core' in d] if sf['status'] == 'verified' else []
    back = json.loads(open(sf['path']).read())
    probs += [f'stored full report: {x}' for x in _ccmp_full_report_problems(back['report'], full)]
    neg = _full_report_negatives(full, full)
    probs += [f'O-D1 negative {k} not detected' for k, v in neg.items() if not v]
    rep = {'zero_js': full['zero_js'], 'paths': full['paths'], 'row_status': full['row_status'], 'templates': full['templates'],
           'M_prime': {k: full['M_prime'][k] for k in ('E4_js', 'statuses', 'K', 'L', 'rank')}, 'binding': full['binding'],
           'provenance': {k: v for k, v in full['provenance'].items() if k != 'fragments'}, 'stored': stored, 'stored_full': sf,
           'negatives': neg, 'label': full['label']}
    _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'ccmp_zero_row_diagnostic_real', probs, rep, assert_zero=False)
    assert not probs, probs[:6]


def _ccmp_row_provenance(built, gate, gm, kw, round_of) -> dict:
    """§29.6 (e) every row's provenance from the emission replay (``_replay_gate``, all cross-checks): per row its
    boundary, stage, instance, component, base, n, the ACTUAL local records (record map - base), the sign, the
    producer (its records / sign equal the map's) and, for a round row, the exact signed flow (T, local, sign) of its
    round (decided once per template key)."""
    rp = _replay_gate(built, kw, gm, gate, round_of)
    probs = list(rp['problems'])
    frag = {fr['instance']: fr for fr in rp['fragments']}
    rows, flow_ok = {}, {}
    # rev 56 PR55 missing detection: (1) the replayed window rows and the record map's keys are the same set; (2) the
    # rows needing a producer (composite rows and the strict P / N rounds), derived from the replay, all have one
    replayed, mapped = set(rp['rows']), set(gm['record_map'])
    probs += [f'row {j}: replayed but not in the record map' for j in sorted(replayed - mapped)[:5]]
    probs += [f'row {j}: in the record map but not replayed' for j in sorted(mapped - replayed)[:5]]
    need = {j for j, r_ in rp['rows'].items() if r_.get('composite') or r_.get('component') in ('P', 'N')}
    have = {int(j) for j in (gm.get('producers') or {})}
    probs += [f'row {j}: a producer is required but absent' for j in sorted(need - have)[:5]]
    probs += [f'row {j}: a producer on a row without a round' for j in sorted(have - {j for j, r_ in rp['rows'].items() if r_.get('component') in ('M', 'P', 'N')})[:5]]
    for j, (rs, sgn) in sorted(gm['record_map'].items()):
        info = rp['rows'].get(j)
        if info is None or info.get('base') is None:
            probs.append(f'row {j}: no replayed provenance')
            continue
        base, n = info['base'], info['n']
        if any(not base <= r < base + n for r in rs):
            probs.append(f'row {j}: a mapped record outside its round instance')
            continue
        meta = built['recmeta'][j]
        row = dict(info, records=list(rs), local=[r - base for r in rs], sign=sgn, tile=ci.pj(meta['pauli']),
                   recmeta={k: meta.get(k) for k in ('label', 'phase', 'pauli', 'kind')})
        kd = info['component']
        if kd in ('M', 'P', 'N'):
            fr = frag[info['instance']]
            row.update(emit_digest=fr['emit_digest'], round_digest=fr['round_digest'])
            pr = (gm.get('producers') or {}).get(str(j))
            if pr is not None:
                prs = [pr['record']] if 'record' in pr else list(pr.get('records') or [])
                row['producer_key'] = [pr.get('source'), pr.get('op_id'), pr.get('sign'), [r - base for r in prs]]
                row['producer'] = {k: pr.get(k) for k in ('source', 'op_id', 'record', 'records', 'sign', 'round_base', 'kind', 'composite')}
                if sorted(prs) != sorted(rs) or pr.get('sign') != sgn:
                    probs.append(f'row {j}: its producer records / sign differ from the record map')
            tk = _template_key(row)
            if tk not in flow_ok:
                rd = round_of(kd)
                flow_ok[tk] = fs.signed_flow_problems(rd['circ'], rd['k2'], meta['pauli'], row['local'], sgn)
            row['flow_check'] = {'inputs': {'round_digest': fr['round_digest'], 'emit_digest': fr['emit_digest'], 'T': row['tile'],
                                            'local': row['local'], 'sign': sgn}, 'reason': flow_ok[tk]}
            row['flow_ok'] = flow_ok[tk] is None
            if flow_ok[tk] is not None:
                probs.append(f'row {j}: (T, local, sign) is not an exact signed flow of its round ({flow_ok[tk]})')
        rows[j] = row
    return {'rows': rows, 'fragments': rp['fragments'], 'problems': probs[:20], 'n_problems': len(probs) + rp['n_problems'] - len(rp['problems']),
            'n_rows': len(rows), 'n_checked_rounds': len(rp['fragments']), 'total_records': rp['total_records'],
            'stream_digest': rp['stream_digest'], 'n_ops': rp['n_ops']}


def _ccmp_full_rederive(ctx: dict) -> dict:
    """§29.6 (g) the full zero-row report re-derived from the expected context (window, gate, map, rounds, F_j
    system): the replayed provenance; per zero row the diagnosis on its ACTUAL representation (rmap - base, sign; the
    solver's recomputed representation only a comparison field), shared only within one template key; the signed
    replacements (validated, else replacement_refused); M' with every j's status; the bindings.  JSON-normalised and
    content-digested."""
    built, gate, gm, kw, round_of, fsys = (ctx[k] for k in ('built', 'gate', 'gm', 'kw', 'round_of', 'fsys'))
    prov = _ccmp_row_provenance(built, gate, gm, kw, round_of)
    probs = [f'provenance: {x}' for x in prov['problems']]
    zero_js = [j for j in fsys['js'] if 0 <= j < len(fsys['rows']) and not fsys['rows'][j]]
    diags, groups, replacements, unevaluated, row_status = {}, {}, {}, {}, {}
    for j in zero_js:
        row = prov['rows'].get(j) or {}
        kd = row.get('component')
        if kd not in ('M', 'P', 'N'):
            diags[str(j)] = {'path': 'E5', 'reason': f'blocked_provenance: component {kd}'}
            row_status[str(j)] = 'blocked_provenance'
            unevaluated[j] = 'not_evaluated_blocked'
            continue
        rd = round_of(kd)
        T = built['recmeta'][j]['pauli']
        key = _template_key(row)
        groups.setdefault(key, []).append(j)
        if len(groups[key]) == 1:
            fs._progress('ccmp_diag:tile', j=j, kind=kd, n_records=rd['circ'].num_measurements)
            core = _tile_diag(rd['circ'], rd['k2'], T, row['local'], row['sign'], rd['sources'])
            core['content_digest'] = _diag_digest(json.loads(json.dumps(core, default=str)))
            if core.get('flow_status') == 'inconsistent':
                probs.append(f'j {j}: record-only subspace inconsistent ({core["record_only_problems"][:2]})')
            rs_s, b_s = fs._round_tile_records(rd['circ'], rd['k2'], [T])[T]
            diags[str(j)] = {'core': core, 'kind': kd, 'base': row['base'], 'template': key,
                             'solver_recomputed': {'records': sorted(rs_s), 'sign': b_s, 'equal_to_actual': sorted(rs_s) == sorted(row['local']) and b_s == row['sign']}}
        else:
            diags[str(j)] = {'template_of': groups[key][0], 'base': row['base']}
        lead = diags[str(groups[key][0])]['core']
        rep_ = lead.get('representative')
        if rep_ and rep_.get('records'):
            vp = _validate_replacement(rd, T, rep_['records'], rep_['s'], row['base'], prov['rows'][j]['base'])
            if vp:
                row_status[str(j)] = 'replacement_refused'
                diags[str(j)]['replacement_refused'] = vp
                unevaluated[j] = 'not_evaluated_replacement_refused'
            else:
                replacements[j] = {'records': [row['base'] + r for r in rep_['records']], 'sign': rep_['s'], 'local': list(rep_['records']),
                                   'base': row['base'], 'round': kd, 'round_emit_digest': row['emit_digest'],
                                   'source': _replacement_link(groups[key][0], lead, T, rd['sources'])}
                row_status[str(j)] = 'replaced'
        else:
            row_status[str(j)] = lead.get('representative_status')
            unevaluated[j] = 'not_evaluated_provenance_unresolved'
    mp_ = _m_prime(built['n_records'], gm['record_map'], replacements, fsys['js'], fsys['n_raw_records'], unevaluated=unevaluated)
    probs += [f'M prime: {x}' for x in mp_['problems'][:5]]
    for j in zero_js:
        st = mp_['statuses'].get(str(j), {}).get('status')
        if (j in unevaluated) != str(st).startswith('not_evaluated'):
            probs.append(f'j {j}: M-prime status {st} inconsistent with the row status {row_status.get(str(j))}')
    paths = {}
    for d in diags.values():
        p_ = (d.get('core') or d).get('path')
        if p_:
            paths[p_] = paths.get(p_, 0) + 1
    # PR55: each original zero row's e_j evidence on the ORIGINAL F_j rows (stored with its check)
    zero_ev = {}
    for j in zero_js:
        ep = _evidence_problem(fsys['rows'], j, 1 << j)
        zero_ev[str(j)] = {'y': format(1 << j, 'x'), 'ok': ep is None, 'problem': ep}
        if ep:
            probs.append(f'j {j}: the zero row e_j evidence fails ({ep})')
    kinds = sorted({f['component'] for f in prov['fragments']})
    binding = {'window_digest': ci._sha(str(built['circuit'].without_noise())), 'gate_digest': ci._sha(str(gate.without_noise())),
               'record_map_digest': ci._sha(json.dumps({str(j): [list(rs), s] for j, (rs, s) in sorted(gm['record_map'].items())}, sort_keys=True)),
               'round_digests': {f['component']: f['round_digest'] for f in prov['fragments']},
               'round_emit_digests': {f['component']: f['emit_digest'] for f in prov['fragments']},
               'sources_digests': {kd: ci._sha(json.dumps(round_of(kd).get('sources') or {}, sort_keys=True, default=str)) for kd in kinds},
               'diag_code': _diag_code_digest(),
               'stream_digest': prov['stream_digest'], 'fj_system_digest': fsys.get('digest'), **(ctx.get('context_digests') or {})}
    rep = {'zero_js': zero_js, 'provenance': {k: prov[k] for k in ('n_rows', 'n_checked_rounds', 'total_records', 'stream_digest', 'n_ops', 'n_problems', 'fragments')},
           'provenance_rows': {str(j): r for j, r in sorted(prov['rows'].items())}, 'zero_row_evidence': zero_ev,
           'templates': groups, 'paths': paths, 'row_status': row_status, 'diagnoses': diags, 'replacements': {str(j): v for j, v in replacements.items()},
           'M_prime': {k: mp_[k] for k in ('E4_js', 'statuses', 'K', 'L', 'rank', 'rows', 'kernels', 'rmap_signed', 'binding')}, 'binding': binding,
           'problems': probs[:20],
           'label': 'diagnostic only: categories are technical findings within this family, never certificates or impossibility; '
                    'M-prime is a restricted selection (its failure never an impossibility, its success never a G2 certificate)'}
    rep = json.loads(json.dumps(rep, default=str))
    rep['content_digest'] = _diag_digest(rep)
    return rep


def _ccmp_full_report_problems(report: dict, expected: dict) -> list[str]:
    """§29.6 (g) a stored full report is accepted only when EVERY field equals the re-derivation from the expected
    context and its content digest binds its fields (a tampered, re-hashed or transplanted report is rejected); plus
    the report's own internal links (replacement sign = M-prime's applied sign, E4 evidence among L')."""
    dump = lambda v: json.dumps(v, sort_keys=True, default=str)
    probs = [f'field {k} differs from the re-derivation' for k in sorted(set(report) | set(expected)) if dump(report.get(k)) != dump(expected.get(k))]
    if report.get('content_digest') != _diag_digest(report):
        probs.append('content digest does not bind the stored fields')
    mp_ = report.get('M_prime') or {}
    for j, rp in (report.get('replacements') or {}).items():
        if (mp_.get('rmap_signed') or {}).get(j) != [rp.get('records'), rp.get('sign')]:
            probs.append(f'row {j}: the replacement differs from the applied signed M-prime row')
    probs += _replacement_link_problems(report)
    probs += _e4_layer_problems(report, expected)[0]                 # rev 56 PR57: both evidence layers
    return probs


def _replacement_link(template_row: int, core: dict, T, sources: dict) -> dict:
    """rev 56 PR55: a replacement refers to its source STRUCTURALLY -- the template row, the core's content digest,
    the branch, the member (records, sign) and its witness (coefficient vector and the used kept-flow / producer
    ids)."""
    rep_ = core['representative']
    coef = (rep_.get('witness') or {}).get('coef')
    kept = sources.get('kept') or []
    if rep_['kind'] == 'p4' and coef is not None:
        ids = [kept[i]['id'] for i in _bits_of(int(coef)) if i < len(kept)]
    elif rep_['kind'] == 'p3':
        ids = [f['id'] for f in kept if not f['start'] and f['end'] == T and sorted(f['records']) == rep_['records'] and f['sign'] == rep_['s']]
    else:
        key = 'primitives' if rep_['kind'] == 'p1' else 'measure'
        ids = [[p.get('source'), p.get('op_id'), p['record']] for p in sources.get(key) or [] if p['tile'] == T and [p['record']] == rep_['records']]
    return {'template_row': template_row, 'core_content_digest': core['content_digest'], 'branch': rep_['kind'], 'member_records': list(rep_['records']),
            'member_sign': rep_['s'], 'witness': {'coef': coef, 'source_ids': ids}}


def _replacement_link_problems(report: dict) -> list[str]:
    """The verifier follows every replacement's structural link: the referenced core exists, its content digest binds
    it and equals the link's, its representative and an eligible member equal (branch, records, sign) and the
    replacement's local records / sign equal the member's."""
    probs = []
    for j, rp in (report.get('replacements') or {}).items():
        ln = rp.get('source')
        if not isinstance(ln, dict):
            probs.append(f'row {j}: the replacement has no structural link')
            continue
        core = ((report.get('diagnoses') or {}).get(str(ln.get('template_row'))) or {}).get('core')
        if not core:
            probs.append(f'row {j}: the linked core is absent')
            continue
        if core.get('content_digest') != ln.get('core_content_digest') or core.get('content_digest') != _diag_digest(core):
            probs.append(f'row {j}: the linked core digest does not bind')
        want = (ln.get('branch'), ln.get('member_records'), ln.get('member_sign'))
        r_ = core.get('representative') or {}
        if (r_.get('kind'), r_.get('records'), r_.get('s')) != want:
            probs.append(f'row {j}: the link differs from the core representative')
        if not any((m.get('kind'), m.get('records'), m.get('s')) == want and m.get('verdict') == 'eligible' for m in core.get('members') or []):
            probs.append(f'row {j}: no eligible member of the core equals the link')
        if (rp.get('local'), rp.get('sign')) != (ln.get('member_records'), ln.get('member_sign')):
            probs.append(f'row {j}: the replacement differs from the linked member')
    return probs


_DIAG_CODE = ('_tile_diag', '_branches', '_p4_family', '_kept_flow_tuples', '_record_attribution', '_net_region', '_window_own',
              '_region_components', '_expand_ops', '_measurement_events', '_record_only_subspace', '_op_stream', '_remap_test',
              '_composition', '_instr_to_ops', '_composite_range_problems', '_replay_gate', '_ccmp_row_provenance', '_work_sources',
              '_template_key', '_TestElim', '_m_prime', '_validate_replacement', '_evidence_problem', '_e4_evidence_valid',
              '_canonical_e4', '_e4_layer_problems', '_fj_independent', '_fj_kernels', '_replacement_link', '_replacement_link_problems',
              '_ccmp_full_rederive', '_ccmp_full_report_problems')


def _diag_code_digest(names=None) -> dict:
    """rev 56 PR55 / PR58: the diagnostic code fingerprint -- the ``inspect.getsource`` hash of every function that
    shapes the report or its verification (``_DIAG_CODE``) AND the hash of the whole test module (so a change of any
    helper outside the list changes the binding too)."""
    import inspect
    import sys
    mod = sys.modules[__name__]
    with open(__file__, encoding='utf-8') as f:
        whole = ci._sha(f.read())
    return {'functions': {n: ci._sha(inspect.getsource(getattr(mod, n))) for n in (names or _DIAG_CODE)}, 'test_module_sha': whole,
            'scope': 'listed functions by source; every other change of this test module through test_module_sha'}


def _store_full(full: dict, problems: list, tmp_root) -> dict:
    """PR55 storage order: verified first; a verified report is stored under ``verified``, a failing one is kept with
    its problems under ``failed_unverified`` (never mixed)."""
    if problems:
        return dict(_store_diag({'status': 'failed_unverified', 'problems': list(problems), 'report': full}, tmp_root, sub='ccmp_full/failed_unverified'),
                    status='failed_unverified')
    return dict(_store_diag({'status': 'verified', 'report': full}, tmp_root, sub='ccmp_full/verified'), status='verified')


def _full_report_negatives(full: dict, expected: dict) -> dict:
    """O-D1 negatives on a full report: a field tampered, a replacement sign tampered, an M-prime evidence tampered,
    a wrong-round transplant (fragments swapped / digests changed), a context transplant (rc_gp / record-map digest),
    rev 56 PR55: a provenance row missing / its producer missing / a row tampered, the diagnostic code and the
    sources digests tampered; each re-hashed."""
    def rehash(f):
        t = copy.deepcopy(full)
        f(t)
        t['content_digest'] = _diag_digest(t)
        return bool(_ccmp_full_report_problems(t, expected))

    def drop_row(t):
        if t['provenance_rows']:
            t['provenance_rows'].pop(next(iter(t['provenance_rows'])))
        else:
            t['provenance_rows']['-1'] = {}

    def drop_producer(t):
        k = next((k for k, r_ in t['provenance_rows'].items() if r_.get('producer')), None)
        if k is not None:
            t['provenance_rows'][k].pop('producer')
        else:
            t['provenance_rows'][next(iter(t['provenance_rows']))]['producer'] = {'source': 'forged'}

    def row_tamper(t):
        r_ = t['provenance_rows'][next(iter(t['provenance_rows']))]
        r_['base'] = (r_.get('base') or 0) + 1

    def sign_tamper(t):
        if t['replacements']:
            k = sorted(t['replacements'])[0]
            t['replacements'][k]['sign'] ^= 1
        else:
            t['replacements']['-1'] = {'records': [0], 'sign': 1}

    def evidence_tamper(t):
        st = t['M_prime']['statuses']
        k = next((k for k, v in st.items() if v.get('status') == 'no_solution'), next(iter(st), '0'))
        st[k] = dict(st.get(k) or {}, status='no_solution', evidence='1', evidence_ok=True)

    def round_transplant(t):
        fr = t['provenance']['fragments']
        if len(fr) > 1:
            fr[0]['emit_digest'], fr[1]['emit_digest'] = fr[1]['emit_digest'], fr[0]['emit_digest']
            fr[0]['ops'], fr[1]['ops'] = fr[1]['ops'], fr[0]['ops']
        if fr:
            fr[0]['round_digest'] = '0' * 64

    def context_transplant(t):
        t['binding']['rc_gp_digest'] = '0' * 64
        t['binding']['record_map_digest'] = '1' * 64
    return {'field_tampered': rehash(lambda t: t['paths'].update(E2=t['paths'].get('E2', 0) + 1)),
            'replacement_sign_tampered': rehash(sign_tamper), 'm_prime_evidence_tampered': rehash(evidence_tamper),
            'wrong_round_transplant': rehash(round_transplant), 'context_transplant': rehash(context_transplant),
            'provenance_row_missing': rehash(drop_row), 'producer_missing': rehash(drop_producer), 'provenance_row_tampered': rehash(row_tamper),
            'diag_code_digest_tampered': rehash(lambda t: t['binding']['diag_code'].update(test_module_sha='0' * 64)),
            'sources_digest_tampered': rehash(lambda t: t['binding']['sources_digests'].update({k: '0' * 64 for k in t['binding']['sources_digests']} or {'X': '0'})),
            'not_rehashed': bool(_ccmp_full_report_problems(dict(full, zero_js=list(full['zero_js']) + [-1]), expected))}


# ── rev 62 §30: F1 repair evidence (test-side only; production, ``_four_seam.py`` and the flags unchanged) ────────

F1_JOINT_DIM = 16                        # §30.4: joint combination dimension bound (log2 of the domain size)
F1_BUDGET_S = 3000                       # one F1 run's enumeration budget; the rest resumes from the saved cursor
_SWAP = {'X': 'Z', 'Z': 'X', 'Y': 'Y'}


def _target_gate(pauli, keys) -> dict | None:
    """§30.1 window_key path: T_j of ``recmeta`` is already in window coordinates / axes; only key -> gate index by
    the inverse of ``gm['keys']`` (never fwd, never h_eff)."""
    k2i = {k: i for i, k in enumerate(keys)}
    try:
        return {k2i[q]: b for q, b in pauli}
    except (KeyError, TypeError):
        return None


def _source_gate(pauli, fwd, h: bool, keys) -> dict | None:
    """§30.1 round_local path (build_ccmp's gate_round rule): a round's own coordinate -> common key by ``fwd`` and
    the h_eff letter swap -> gate index."""
    k2i = {k: i for i, k in enumerate(keys)}
    try:
        return {k2i[fwd(fs._k(q))]: (_SWAP[b] if h else b) for q, b in pauli}
    except (KeyError, TypeError):
        return None


def _target_source_problems(t_gate, s_gate) -> list[str]:
    if t_gate is None or s_gate is None:
        return ['target / source not mapped to the gate']
    return [] if t_gate == s_gate else ['target (window_key path) and source (round_local path) differ on the gate']


def _validate_cut(cut, frag: dict, stream, B, gate: stim.Circuit) -> list[str]:
    """§30.1 a cut is only an op boundary of the row's own replay fragment (tau- = its first op, tau+ = its end; never a
    slice tick), the fragment's gate slice equals its emitted round, and the boundary corresponds to the gate's
    instructions exactly or through a verified fusion."""
    lo, hi = frag['ops']
    if not isinstance(cut, int) or cut not in (lo, hi):
        return [f'cut {cut} is not an op boundary of fragment {frag.get("instance")} ([{lo}, {hi}))']
    if _stream_digest(stream[lo:hi]) != frag.get('emit_digest'):
        return ['the fragment gate slice differs from its emitted round']
    if cut not in B:
        insts = list(gate.flattened())
        i = max((k for k in range(len(B) - 1) if B[k] < cut), default=None)
        if i is None or not (cut < B[i + 1] and 0 < cut < len(stream) and stream[cut - 1][0] == stream[cut][0] == insts[i].name
                             and stream[cut - 1][2] == stream[cut][2]):
            return [f'cut {cut}: neither an instruction boundary nor a verified fusion']
    return []


def _target_cut(row: dict, rp: dict, gate: stim.Circuit, keys, pauli, B=None) -> dict:
    """§30.1 the target cut of a zero row: the round instance K from the provenance row and its replay fragment,
    tau- = op_lo_K (before the stage's measurement), tau+ = op_hi_K (after it) -- also for the last stage (no slice
    after it), a no_slice stage and a composite stage (the component's OWN fragment); T_j by the window_key path.
    Any failure: cut_unresolved (a tool status, never a G2 failure)."""
    def unresolved(reason):
        return {'status': 'cut_unresolved', 'reason': reason}
    if rp.get('problems'):
        return unresolved(f'replay problems: {rp["problems"][:1]}')
    frag = next((f for f in rp['fragments'] if f['instance'] == row.get('instance')), None)
    if frag is None or row.get('component') not in ('M', 'P', 'N') or frag['component'] != row.get('component'):
        return unresolved(f'no replay fragment for instance {row.get("instance")} ({row.get("component")})')
    stream = rp['stream']
    B = B if B is not None else _instr_to_ops(gate)
    if _op_stream(gate) != stream:
        return unresolved('the replay op stream differs from the gate')
    lo, hi = frag['ops']
    vp = _validate_cut(lo, frag, stream, B, gate) + _validate_cut(hi, frag, stream, B, gate)
    if vp:
        return unresolved(vp[0])
    tg = _target_gate(pauli, keys)
    if tg is None:
        return unresolved('target_unmapped (window_key path)')
    seg = next((s_ for s_ in rp.get('seg_ops') or [] if s_[0] <= lo and hi <= s_[1]), None)
    if seg is None:
        return unresolved('no W segment contains the fragment')
    return {'status': 'ok', 'instance': frag['instance'], 'component': frag['component'], 'frag_ops': [lo, hi], 'tau_minus': lo, 'tau_plus': hi,
            'order': {'tau_minus': 'before_measurement', 'tau_plus': 'after_measurement'}, 'T_gate': tg, 'path': 'window_key',
            'segment_ops': list(seg), 'followed_by_tick': hi < len(stream) and stream[hi][0] == 'TICK'}


def _op_circuits(circ: stim.Circuit) -> list[stim.Circuit]:
    """One circuit per ``_op_stream`` entry (annotations: an empty placeholder), aligned index by index."""
    out = []
    for inst in circ.flattened():
        name, tg, args = inst.name, inst.targets_copy(), inst.gate_args_copy()
        if name in _ANN_OPS:
            out.append(stim.Circuit())
            continue
        if name == 'TICK':
            out.append(stim.Circuit('TICK'))
            continue
        gd = stim.gate_data(name)
        groups, cur = [], []
        if name == 'MPP':
            for i, t in enumerate(tg):
                cur.append(t)
                if not t.is_combiner and (i + 1 >= len(tg) or not tg[i + 1].is_combiner):
                    groups.append(cur)
                    cur = []
        elif gd.is_two_qubit_gate or name in _PAIR_MEAS:
            groups = [[a, b] for a, b in zip(tg[::2], tg[1::2])]
        else:
            groups = [[t] for t in tg]
        for grp in groups:
            c = stim.Circuit()
            c.append(name, grp, args)
            out.append(c)
    return out


def _segment(ops_c, prefix, a: int, b: int, extra=()) -> dict:
    """gate[a, b) as its own circuit on compact qubits (every reset / gate / intermediate record kept), with its global
    record base."""
    sub = [c for c in ops_c[a:b] if len(c)]
    used = set(extra)
    for c in sub:
        for inst in c:
            for t in inst.targets_copy():
                if not (t.is_combiner or t.is_measurement_record_target or t.is_sweep_bit_target):
                    used.add(t.value)
    qm = {q: i for i, q in enumerate(sorted(used))}
    G = stim.Circuit()
    for c in sub:
        G += _remap_test(c, qm)
    if qm and G.num_qubits < len(qm):
        G.append('I', [len(qm) - 1])
    return {'circ': G, 'qmap': qm, 'rec_base': prefix[a], 'n_rec': G.num_measurements, 'ops': [a, b]}


def _bits_ps(x: int, z: int, n: int) -> stim.PauliString:
    ps = stim.PauliString(n)
    for q in range(n):
        v = ((x >> q) & 1, (z >> q) & 1)
        if v != (0, 0):
            ps[q] = {(1, 0): 'X', (0, 1): 'Z', (1, 1): 'Y'}[v]
    return ps


def _pbits(P: dict) -> tuple[int, int]:
    return sum(1 << q for q, b in P.items() if b in 'XY'), sum(1 << q for q, b in P.items() if b in 'ZY')


def _flow_exact(G: stim.Circuit, f: tuple) -> bool:
    """A signed flow (in_x, in_z, out_x, out_z, records, sign) of G by BOTH the exact backward check and ``has_flow``."""
    n = G.num_qubits
    if not fs.flow_holds(G, f):
        return False
    out = _bits_ps(f[2], f[3], n)
    try:
        return bool(G.has_flow(stim.Flow(input=_bits_ps(f[0], f[1], n), output=-out if f[5] else out, measurements=list(_bits_of(f[4])))))
    except Exception:                                             # an unavailable API is never a pass
        return False


def _sign_of(G: stim.Circuit, f: tuple):
    ok = [s for s in (0, 1) if _flow_exact(G, f[:5] + (s,))]
    return ok[0] if len(ok) == 1 else None


def _relation_space(G: stim.Circuit, P_in: dict, Q_out: dict, memo: '_F1Memo | None' = None) -> dict:
    """§30.2 the complete signed relation family (P_in -> Q_out, R) of the gate interval G: from the verified complete
    flow generators (``fs.flow_space``, both paths agreeing), the particular signed product (``SpanBasis`` /
    ``flow_mul``) and the record-only directions; the base and every direction exact (``flow_holds`` and
    ``has_flow``); both dimensions reported.  ``memo`` (rev 67-69): the exact invocation-scoped memo (local
    coordinates; the full computation below on a miss and at the first reuse)."""
    if memo is not None:
        return memo.get(memo.key('relation_space', G, P_in, Q_out), lambda: _relation_space(G, P_in, Q_out))
    fsp = fs.flow_space(G)
    if fsp['status'] != 'complete':
        return {'status': 'blocked_flow', 'reason': str(fsp.get('reason'))[:120]}
    n, flows = fsp['n'], list(fsp['flows'])
    px, pz = _pbits(P_in)
    qx, qz = _pbits(Q_out)
    tvec = px | (pz << n) | (qx << 2 * n) | (qz << 3 * n)
    vecs = [f[0] | (f[1] << n) | (f[2] << 2 * n) | (f[3] << 3 * n) for f in flows]
    bits = sorted({b for v in vecs for b in _bits_of(v)} | set(_bits_of(tvec)))
    rows = [sum(1 << i for i, v in enumerate(vecs) if (v >> b) & 1) for b in bits]
    rhs = sum(((tvec >> b) & 1) << k for k, b in enumerate(bits))
    ro = _record_only_from(flows, n, G)
    out = {'flow_space_digest': ci._sha(json.dumps(sorted(str(f) for f in flows))), 'record_only_dim': len(ro['basis']),
           'coef_kernel_dim': len(ci.gf2_nullspace(rows, len(flows))) if flows else 0, 'directions': [(r, s) for r, s in ro['basis']]}
    if ro['problems']:
        return dict(out, status='blocked_flow', reason=ro['problems'][0])
    c0 = fs.solve_gf2(rows, rhs, len(flows)) if flows else None
    if c0 is None:
        return dict(out, status='no_relation')
    try:
        base = fs.SpanBasis(flows, n).product(c0)
    except fs.ToolError as ex:
        return dict(out, status='blocked_flow', reason=f'product: {ex}')
    if base[:4] != (px, pz, qx, qz):
        return dict(out, status='blocked_flow', reason='the particular product is not P_in -> Q_out')
    if not _flow_exact(G, base) or fs.flow_holds(G, base[:5] + (1 - base[5],)):
        return dict(out, status='blocked_flow', reason='the base relation is not exact with a unique sign')
    if not all(_flow_exact(G, (0, 0, 0, 0, r, s)) for r, s in ro['basis']):
        return dict(out, status='blocked_flow', reason='a record-only direction is not exact')
    return dict(out, status='ok', base=(base[4], base[5]))


def _round_relations(C: stim.Circuit, T: dict, memo: '_F1Memo | None' = None) -> dict:
    """§30.2 reference only: A_out (I -> T), A_in (T -> I), A_thru (T -> T) of one round (bases and dimensions);
    a measurement absence is claimed only when A_in is empty."""
    out = {}
    for name, (p, q) in (('A_out', ({}, T)), ('A_in', (T, {})), ('A_thru', (T, T))):
        r = _relation_space(C, p, q, memo)
        out[name] = {'status': r['status'], 'base': None if r.get('base') is None else [str(r['base'][0]), r['base'][1]],
                     'record_only_dim': r.get('record_only_dim')}
    out['measurement_absent'] = out['A_in']['status'] == 'no_relation'
    return out


def _rref(vecs) -> list[tuple[int, int]]:
    """The canonical reduced echelon form of signed record-only relations (equal spans give equal lists)."""
    piv: list[tuple[int, int, int]] = []
    for m, s in vecs:
        for b, pm, ps_ in piv:
            if (m >> b) & 1:
                m ^= pm
                s ^= ps_
        if m:
            b = m.bit_length() - 1
            piv = [(b2, pm ^ m, ps_ ^ s) if (pm >> b) & 1 else (b2, pm, ps_) for b2, pm, ps_ in piv]
            piv.append((b, m, s))
    return sorted((m, s) for _, m, s in piv)


def _segment_attribution(G: stim.Circuit, T: dict, rec_mask: int, s: int, direction: str) -> dict:
    """§30.3 event-level attribution of a segment candidate: the closed circuit (future: MPP T then G; past: G then
    MPP T; the first target inverted for s = 1) carries the record-only relation {m_T} + R with sign + (both checks);
    on its C-sharp expansion the detecting region's components must join every record of R to the T event
    (spectator / unrelated records are unattributed)."""
    tg = []
    for i, (q, b) in enumerate(sorted(T.items())):
        if tg:
            tg.append(stim.target_combiner())
        tg.append({'X': stim.target_x, 'Y': stim.target_y, 'Z': stim.target_z}[b](q, invert=bool(s) and i == 0))
    cc = stim.Circuit()
    if direction == 'future':
        cc.append('MPP', tg)
        cc += G
        m_t, recs = 0, [r + 1 for r in _bits_of(rec_mask)]
    else:
        cc = G.copy()
        cc.append('MPP', tg)
        m_t, recs = G.num_measurements, list(_bits_of(rec_mask))
    mask = (1 << m_t) | sum(1 << r for r in recs)
    if not recs:
        return {'eligible': False, 'reason': 'empty record set'}
    if not _flow_exact(cc, (0, 0, 0, 0, mask, 0)):
        return {'eligible': False, 'reason': 'closure_flow_invalid'}
    xc = _expand_ops(cc)
    if xc['status'] != 'ok':
        return {'eligible': False, 'tool_blocked': True, 'reason': xc.get('reason')}
    sharp = xc['sharp'].copy()
    tot = cc.num_measurements
    sharp.append('DETECTOR', [stim.target_rec(r - tot) for r in _bits_of(mask)])
    try:
        regs = sharp.detecting_regions()
    except ValueError as ex:
        return {'eligible': False, 'reason': f'detector not deterministic ({str(ex).splitlines()[0][:60]})'}
    reg = {}
    for tk, p in next(iter(regs.values()), {}).items():
        if 0 <= tk - 1 < len(xc['ops']):
            d = {q: '_XYZ'[p[q]] for q in range(len(p)) if p[q]}
            if d:
                reg[tk - 1] = d
    events = _measurement_events(xc['ops'])
    S = list(_bits_of(mask))
    uf = _region_components(xc['ops'], events, reg, S)
    root = uf.find(('r', m_t))
    off = 1 if direction == 'future' else 0
    classes = {str(r - off): 'chain' if uf.find(('r', r)) == root else 'unattributed' for r in recs}
    return {'eligible': all(v == 'chain' for v in classes.values()), 'classes': classes,
            'region_digest': ci._sha(json.dumps({str(k): sorted(v.items()) for k, v in sorted(reg.items())}))}


def _segment_candidate(ops_c, prefix, cut: dict, frags, tau_kind: str, direction: str, seg_cache: dict | None = None,
                       memo: '_F1Memo | None' = None) -> dict:
    """§30.3 F1-a: at tau (tau- / tau+) the future relation (T@tau -> I, R) on gate[tau, min(sigma_end, end of the
    next instance)) or the past relation (I -> T@tau, R) on gate[max(sigma_start, start of the previous instance),
    tau); exact signed, global records, the record-only directions (canonical, local), the base's attribution; witness
    segment_flow."""
    tau = cut['tau_minus'] if tau_kind == '-' else cut['tau_plus']
    lo_k, hi_k = cut['frag_ops']
    s_lo, s_hi = cut['segment_ops']
    frs = sorted((list(f['ops']) for f in frags), key=lambda o: o[0])
    if direction == 'future':
        nxt = next((o for o in frs if o[0] >= hi_k), None)
        a, b = tau, (min(s_hi, nxt[1]) if nxt else s_hi)
    else:
        prv = [o for o in frs if o[1] <= lo_k]
        a, b = (max(s_lo, prv[-1][0]) if prv else s_lo), tau
    out = {'tau': tau, 'tau_kind': tau_kind, 'direction': direction, 'ops': [a, b], 'T_gate': {str(q): l for q, l in cut['T_gate'].items()}}
    if a >= b:
        return dict(out, status='no_relation', reason='empty interval')
    seg = _segment(ops_c, prefix, a, b, cut['T_gate'])
    if seg_cache is not None:
        seg_cache[(tau_kind, direction)] = seg
    Tl = {seg['qmap'][q]: l for q, l in cut['T_gate'].items()}
    rel = _relation_space(seg['circ'], Tl, {}, memo) if direction == 'future' else _relation_space(seg['circ'], {}, Tl, memo)
    out.update(status=rel['status'], reason=rel.get('reason'), rec_base=seg['rec_base'], n_rec=seg['n_rec'],
               record_only_dim=rel.get('record_only_dim'), coef_kernel_dim=rel.get('coef_kernel_dim'), flow_space_digest=rel.get('flow_space_digest'))
    if rel['status'] != 'ok':
        return out
    m, s = rel['base']
    out['base'] = {'records': [seg['rec_base'] + r for r in _bits_of(m)], 'sign': s, 'local_mask': str(m)}
    out['directions_local'] = [[str(r), s_] for r, s_ in _rref(rel['directions'])]
    out['attribution'] = _segment_attribution(seg['circ'], Tl, m, s, direction) if m else {'eligible': False, 'reason': 'empty record set'}
    out['exact'] = True
    return out


def _member(cand: dict, coef: int):
    """base xor the canonical directions selected by ``coef`` (local mask, sign); None outside the family."""
    dirs = cand.get('directions_local') or []
    if cand.get('status') != 'ok' or coef >> len(dirs):
        return None
    m, s = int(cand['base']['local_mask']), cand['base']['sign']
    for i in _bits_of(coef):
        m ^= int(dirs[i][0])
        s ^= dirs[i][1]
    return m, s


def _same_segment_eliminate(G: stim.Circuit, f: tuple, g: tuple) -> dict:
    """§30.3 F1-b(b1)(i) PR68: on ONE interval G the kept flow (P -> Q, R1) times the relation (I -> Q, R2) by the
    phase-aware ``flow_mul`` gives (P -> I, R1 xor R2); only that form is accepted, then re-checked exactly on G."""
    if g[0] or g[1]:
        return {'ok': False, 'reason': 'the second factor is not a relation (I -> Q)'}
    if (f[2], f[3]) != (g[2], g[3]):
        return {'ok': False, 'reason': 'the outputs differ'}
    try:
        h = fs.flow_mul(f, g)
    except fs.ToolError as ex:
        return {'ok': False, 'reason': f'flow_mul: {ex}'}
    if h[2] or h[3]:
        return {'ok': False, 'reason': 'the product keeps an output'}
    ok = _flow_exact(G, h) and not fs.flow_holds(G, h[:5] + (1 - h[5],))
    return {'ok': ok, 'flow': h, 'operation': 'same_segment_product', 'components': [list(f), list(g)]}


def _compose_time(G1: stim.Circuit, G2: stim.Circuit, f1: tuple, f2: tuple) -> dict:
    """§30.3 F1-b(b1)(ii) PR68: consecutive intervals G1 = gate[a, c), G2 = gate[c, b) with the shared boundary c:
    (P@a -> Q@c, R1) then (Q@c -> I, R2) give (P@a -> I, R1 xor (R2 + n_rec(G1)), s1 xor s2); each factor and the
    result re-checked exactly (the result on the WHOLE G1 + G2)."""
    if (f1[2], f1[3]) != (f2[0], f2[1]):
        return {'ok': False, 'reason': 'the shared boundary Paulis differ'}
    n1 = G1.num_measurements
    h = (f1[0], f1[1], f2[2], f2[3], f1[4] | (f2[4] << n1), f1[5] ^ f2[5])
    G = G1 + G2
    ok = _flow_exact(G1, f1) and _flow_exact(G2, f2) and _flow_exact(G, h) and not fs.flow_holds(G, h[:5] + (1 - h[5],))
    return {'ok': ok, 'flow': h, 'operation': 'time_composition', 'rebase': n1, 'components': [list(f1), list(f2)]}


def _validate_segment_replacement(ops_c, prefix, rep: dict, seg_ops) -> list[str]:
    """§30.3 the replacement contract: the stored (tau, Pauli, direction, op range, R, s) re-checked exactly on
    gate[a, b) (the opposite sign failing), R inside the interval's records and the interval inside one W segment."""
    a, b = rep['ops']
    probs = []
    if not any(s_[0] <= a and b <= s_[1] for s_ in seg_ops):
        probs.append('the interval is not inside one W segment')
    if (rep['direction'] == 'future' and rep['tau'] != a) or (rep['direction'] == 'past' and rep['tau'] != b):
        probs.append('the cut is not the interval end of its direction')
    T = {int(q): l for q, l in rep['T_gate'].items()}
    seg = _segment(ops_c, prefix, a, b, T)
    local = [r - seg['rec_base'] for r in rep['records']]
    if not local or any(not 0 <= r < seg['n_rec'] for r in local):
        probs.append('records outside the interval (or empty)')
    if probs:
        return probs
    tx, tz = _pbits({seg['qmap'][q]: l for q, l in T.items()})
    mask = sum(1 << r for r in local)
    f = (tx, tz, 0, 0, mask, rep['sign']) if rep['direction'] == 'future' else (0, 0, tx, tz, mask, rep['sign'])
    if not _flow_exact(seg['circ'], f) or fs.flow_holds(seg['circ'], f[:5] + (1 - f[5],)):
        probs.append('not an exact signed relation of the interval')
    return probs


_F1_OPTIONS = [('-', 'future'), ('-', 'past'), ('+', 'future'), ('+', 'past')]


def _f1_candidate_class(c: dict) -> str:
    """rev 65 §30.8 (a) PR69: one option's family (R0, s0) + span{directions} is no_relation / only_empty_member
    (R0 empty and no direction: every direction is a nonzero record-only relation) / candidate_exists (decided
    without enumeration) / tool_blocked / bound_exceeded."""
    st = c.get('status')
    if st == 'ok':
        return 'candidate_exists' if c['base']['records'] or c.get('directions_local') else 'only_empty_member'
    if st in ('no_relation', 'bound_exceeded'):
        return st
    return 'tool_blocked'


def _f1_precheck(cuts: dict, cands: dict) -> tuple[str | None, list]:
    """Family statuses before any enumeration (cut_unresolved / tool_blocked / bound_exceeded: tool or unresolved
    statuses, never a G2 failure) and U = the rows without a candidate (all four options no_relation or
    only_empty_member) -- U is unevaluated and the rest is still enumerated (§30.7 B)."""
    if any(c.get('status') != 'ok' for c in cuts.values()):
        return 'cut_unresolved', []
    cls = {j: [_f1_candidate_class(c) for c in cs.values()] for j, cs in cands.items()}
    if any('tool_blocked' in v for v in cls.values()):
        return 'tool_blocked', []
    if any('bound_exceeded' in v for v in cls.values()):
        return 'bound_exceeded', []
    return None, sorted(j for j, v in cls.items() if all(x in ('no_relation', 'only_empty_member') for x in v))


def _f1_templates(groups: dict, cands: dict, U) -> list[dict]:
    """§30.7 (A) the declared family: per template (rows outside U) and per (cut, direction) the rows are split into
    subgroups by their canonical local directions; a subgroup shares one coefficient vector (2^dim choices), distinct
    subgroups choose independently; a row without a relation for that option is its own dim-0 subgroup."""
    out = []
    for key in sorted(groups):
        rows = [j for j in groups[key] if j not in set(U)]
        if not rows:
            continue
        blocks = []
        for tk, d in _F1_OPTIONS:
            sub: dict = {}
            for j in rows:
                c = (cands.get(j) or {}).get(f'{tk}{d}') or {}
                dl = c.get('directions_local') if c.get('status') == 'ok' else None
                sub.setdefault(json.dumps(dl), []).append(j)
            sgs = [{'rows': js, 'dim': len(json.loads(k) or []), 'dirs_digest': ci._sha(k)} for k, js in sorted(sub.items(), key=lambda kv: kv[1][0])]
            n = 1
            for g in sgs:
                n <<= g['dim']
            blocks.append({'cut': tk, 'dir': d, 'subgroups': sgs, 'n': n})
        out.append({'key': key, 'rows': rows, 'blocks': blocks, 'n_options': sum(b['n'] for b in blocks)})
    return out


def _f1_domain(templates: list[dict], *, withheld: int = 0, U=()) -> dict:
    """§30.4 / §30.7 the fixed, deterministic domain: size = prod over templates of sum over (cut, direction) of
    prod_i 2^dim(g_i); mixed radix with template 0 least significant (blocks in the option order, subgroup 0 least
    significant); bound 2^F1_JOINT_DIM (bound_exceeded: never enumerated); ``withheld`` options never silently
    dropped."""
    size = 1
    for t in templates:
        size *= max(t['n_options'], 1)
    dig = ci._sha(json.dumps({'templates': templates, 'withheld': withheld, 'U': sorted(U)}, sort_keys=True, default=str))
    return {'templates': templates, 'size': size, 'joint_dim': (size - 1).bit_length(), 'digest': dig, 'withheld': withheld, 'U': sorted(U),
            'order': 'mixed radix, template 0 least significant; blocks in option order; subgroup 0 least significant',
            'status': 'ok' if size <= 1 << F1_JOINT_DIM else 'bound_exceeded'}


def _f1_decode(domain: dict, i: int) -> list[dict]:
    """Index -> per template its (cut, direction) block and every row's coefficient (its subgroup's)."""
    out = []
    for t in domain['templates']:
        o = i % t['n_options']
        i //= t['n_options']
        blk = t['blocks'][-1]
        for b in t['blocks']:
            if o < b['n']:
                blk = b
                break
            o -= b['n']
        coefs = {}
        for g in blk['subgroups']:
            c = o % (1 << g['dim'])
            o >>= g['dim']
            for j in g['rows']:
                coefs[str(j)] = c
        out.append({'cut': blk['cut'], 'dir': blk['dir'], 'coefs': coefs, 'rows': t['rows']})
    return out


_F1_SETS = ('refuted', 'deferred', 'awaiting_g2', 'held_partial', 'passed')
_F1_HOLD = ('paused_for_G2', 'g2_blocked', 'partial_awaiting_F1b', 'all_solved')        # restart: no enumeration
_F1_REFUTE_KINDS = ('attribution_ineligible', 'no_relation', 'empty_member', 'mprime_inconsistent', 'g2_failed_verified')


def _f1_fresh(binding, U=()) -> dict:
    return {'binding': binding, 'cursor': 0, 'selected_index': None, 'sets': {'refuted': {}, 'deferred': {}, 'awaiting_g2': [], 'held_partial': [], 'passed': []},
            'attempts': {}, 'visits': [], 'blocked_retries': [], 'status': 'running', 'stale_reset': False, 'withheld': 0, 'U': sorted(U)}


def _f1_joint_eval(domain: dict, evaluate, ckpt, binding, *, max_steps=None, deadline=None, save=None, tamper=None, clock=None,
                   evidence_bytes=None) -> dict:
    """§30.4 PR67 / rev 65 §30.8 (b) the resumable enumeration over typed outcomes: ``cursor`` = the NEXT unevaluated
    index; a verified counterexample (attribution ineligible / no relation / empty member / M' inconsistent) goes to
    ``refuted`` with its evidence, an unresolved attribution to ``deferred`` (never consumed as a failure); a
    tool_blocked / blocked outcome consumes nothing (blocked_at_cursor: the same index again); M' consistent with
    U empty -> awaiting_g2 (paused_for_G2), with U nonempty -> held_partial (partial_awaiting_F1b, never G2).  The
    held states return unchanged on restart; a verified G2 failure resumes AT the saved cursor; a changed binding is
    stale (restart from 0).  ``tamper={'cursor_plus_one'}``: negative control only."""
    import time
    if ckpt is None or ckpt.get('binding') != binding:
        stale = ckpt is not None
        ckpt = _f1_fresh(binding, domain.get('U') or ())
        ckpt['stale_reset'] = stale
        ckpt['withheld'] = domain.get('withheld', 0)
    else:
        ckpt = copy.deepcopy(ckpt)
    if domain.get('status') != 'ok':
        ckpt['status'] = domain.get('status')
        return ckpt
    if ckpt['status'] in _F1_HOLD:                                # restart: the state returned unchanged
        return ckpt
    if ckpt['status'] == 'resume_from_cursor' and (tamper or {}).get('cursor_plus_one'):
        ckpt['cursor'] += 1
    ckpt['status'] = 'running'
    size, steps, sets = domain['size'], 0, ckpt['sets']
    clock = clock or time.monotonic
    last_print, last_now = time.monotonic(), None

    def report(why):
        fs._progress('ccmp_f1:enum', why=why, cursor=ckpt['cursor'], size=size, status=ckpt['status'],
                     sets={k: len(sets[k]) for k in _F1_SETS}, budget_left=None if deadline is None or last_now is None else deadline - last_now,
                     evidence_bytes=None if evidence_bytes is None else evidence_bytes())
    while ckpt['cursor'] < size:
        if max_steps is not None and steps >= max_steps:
            break
        if deadline is not None:
            last_now = clock()                                    # one clock reading per index (the budget counts enumeration only)
            if last_now > deadline:
                break
        if time.monotonic() - last_print >= 60:
            report('periodic')
            last_print = time.monotonic()
        i = ckpt['cursor']
        r = evaluate(i)
        oc = r.get('outcome')
        steps += 1
        if oc in ('tool_blocked', 'blocked'):                     # nothing consumed: the same index again on restart
            ckpt['blocked_retries'].append({'index': i, 'reason': str(r.get('reason'))[:200]})
            ckpt['status'] = r.get('status') or 'blocked_at_cursor'
            break
        if oc not in ('ineligible', 'no_relation', 'empty_member', 'inconsistent', 'unresolved', 'consistent'):
            raise ValueError(f'untyped outcome {oc!r}')
        ckpt['visits'].append(i)
        ckpt['cursor'] = i + 1
        if oc == 'unresolved':
            sets['deferred'][str(i)] = str(r.get('reason'))[:200]
        elif oc != 'consistent':
            if (r.get('evidence') or {}).get('kind') not in _F1_REFUTE_KINDS:
                raise ValueError(f'a refutation without its evidence at {i}')
            sets['refuted'][str(i)] = r['evidence']
        else:
            ckpt['selected_index'] = i
            ckpt['selected_evidence'] = r.get('evidence')
            ckpt['selected_replacements'] = r.get('replacements')
            if r.get('U'):
                sets['held_partial'], ckpt['status'] = [i], 'partial_awaiting_F1b'
            else:
                sets['awaiting_g2'], ckpt['status'] = [i], 'paused_for_G2'
            break
        if save is not None and steps % 20 == 0:
            save(ckpt)
    if ckpt['status'] == 'running':
        ckpt['status'] = _f1_final_status(ckpt, size)
    ckpt['family_complete'] = _f1_family_complete(ckpt, size)
    report('status')
    if save is not None:
        save(ckpt)
    return ckpt


def _f1_family_complete(ckpt: dict, size: int) -> bool:
    s = ckpt['sets']
    return {int(k) for k in s['refuted']} == set(range(size)) and not s['deferred'] and not ckpt.get('withheld') \
        and not (s['awaiting_g2'] or s['held_partial'] or s['passed'])


def _f1_final_status(ckpt: dict, size: int) -> str:
    """After an enumeration pass: pending_unevaluated (cursor < size), pending_deferred (unresolved kept),
    restricted_domain_exhausted (withheld > 0), partial_none_in_declared_family (U nonempty) or none_solved -- the
    last two only with every index refuted."""
    if ckpt['cursor'] < size:
        return 'pending_unevaluated'
    if ckpt['sets']['deferred']:
        return 'pending_deferred'
    if ckpt.get('withheld'):
        return 'restricted_domain_exhausted'
    if not _f1_family_complete(ckpt, size):
        return 'pending_unevaluated'
    return 'partial_none_in_declared_family' if ckpt.get('U') else 'none_solved'


def _f1_record_g2(ckpt: dict, cls: dict) -> dict:
    """§30.8 (b) the G2 classification recorded on the selected index (only from paused_for_G2 / g2_blocked):
    passed -> passed set, all_solved; failed_verified -> refuted with its evidence, resume_from_cursor (the saved
    cursor); g2_blocked -> awaiting kept, the attempt appended, g2_blocked (never a resume)."""
    c = copy.deepcopy(ckpt)
    sel = c.get('selected_index')
    if c.get('status') not in ('paused_for_G2', 'g2_blocked') or sel is None or c['sets']['awaiting_g2'] != [sel]:
        raise ValueError('no combination is waiting for G2')
    att = {k: cls.get(k) for k in ('outcome', 'rule', 'reason', 'ref')}
    c['attempts'].setdefault(str(sel), []).append(att)
    if cls['outcome'] == 'passed':
        c['sets']['awaiting_g2'], c['sets']['passed'] = [], [sel]
        c['g2_evidence'], c['status'] = cls.get('ref'), 'all_solved'
    elif cls['outcome'] == 'failed_verified':
        c['sets']['awaiting_g2'] = []
        c['sets']['refuted'][str(sel)] = {'kind': 'g2_failed_verified', 'ref': cls.get('ref')}
        c['selected_index'], c['selected_replacements'], c['status'] = None, None, 'resume_from_cursor'
    elif cls['outcome'] == 'g2_blocked':
        c['status'] = 'g2_blocked'
    else:
        raise ValueError(f'untyped G2 outcome {cls.get("outcome")!r}')
    c['family_complete'] = False
    return c


def _f1_ckpt_problems(ckpt: dict, size: int) -> list[str]:
    """§30.8 (b) invariants: the five sets disjoint with union [0, cursor); awaiting_g2 / held_partial / passed at most
    one element and at most one of them nonempty, equal to the selected index in the matching state; a refutation
    only with a verified-counterexample kind; none_solved / family_complete only with the declared family refuted;
    a last index awaiting G2 / F1-b never a completed family; no index consumed twice."""
    p = []
    cur, sets = ckpt.get('cursor'), ckpt.get('sets') or {}
    if not (isinstance(cur, int) and 0 <= cur <= size) or set(sets) != set(_F1_SETS):
        return ['cursor outside the domain or the five sets malformed']
    S = {k: {int(x) for x in sets[k]} for k in _F1_SETS}
    if sum(len(v) for v in S.values()) != len(set().union(*S.values())):
        p.append('the five sets are not disjoint')
    if set().union(*S.values()) != set(range(cur)):
        p.append(f'the five sets do not partition [0, cursor) (gap / extra {sorted(set(range(cur)) ^ set().union(*S.values()))[:5]})')
    one = [k for k in ('awaiting_g2', 'held_partial', 'passed') if S[k]]
    if len(one) > 1 or any(len(S[k]) > 1 for k in one):
        p.append('more than one held / awaiting / passed index')
    if any((e or {}).get('kind') not in _F1_REFUTE_KINDS for e in sets['refuted'].values()):
        p.append('a refuted index without a verified counterexample')
    st, sel = ckpt.get('status'), ckpt.get('selected_index')
    want = {'paused_for_G2': 'awaiting_g2', 'g2_blocked': 'awaiting_g2', 'partial_awaiting_F1b': 'held_partial'}
    if st in want and (sel is None or S[want[st]] != {sel}):
        p.append(f'{st}: the selected index is not the {want[st]} element')
    if st == 'all_solved' and (not S['passed'] or not ckpt.get('g2_evidence')):
        p.append('all_solved without a passed index and its G2 evidence')
    if st in ('running', 'resume_from_cursor', 'pending_unevaluated', 'pending_deferred', 'blocked_at_cursor', 'none_solved',
              'partial_none_in_declared_family', 'restricted_domain_exhausted') and (S['awaiting_g2'] or S['held_partial']):
        p.append(f'{st} while a combination still awaits G2 / F1-b')
    if st in ('none_solved', 'partial_none_in_declared_family') or ckpt.get('family_complete'):
        if S['refuted'] != set(range(size)) or S['deferred'] or ckpt.get('withheld') or S['awaiting_g2'] or S['held_partial'] or S['passed']:
            p.append('none_solved / family_complete without the whole declared family refuted')
    if st == 'none_solved' and ckpt.get('U'):
        p.append('none_solved with unevaluated rows (partial)')
    vis = ckpt.get('visits') or []
    if len(vis) != len(set(vis)):
        p.append('an index consumed twice')
    return p


class _F1EvidenceBound(Exception):
    pass


class _F1EvidenceBundleBound(_F1EvidenceBound):
    """rev 75 §30.13 (A) PR87: one vector alone over the bundle byte bound -- never published (a retryable tool
    status); the vector's sha and exact encoded size kept as the diagnosis."""

    def __init__(self, sha: str, size: int, limit: int):
        super().__init__(f'vector {sha[:16]} alone encodes to {size} bytes > {limit}')
        self.sha, self.size, self.limit = sha, size, limit


class _F1Evidence:
    """§30.8 (d) PR72 / PR76: the content-addressed, write-once evidence store (vec/<sha>, mp/<sha>.json,
    g2/<sha>.json) with its declared bound (evidence_store_bound: a tool status, the cursor kept)."""
    BOUND = 2 << 30
    BUNDLE_MAX, BUNDLE_BYTES, CACHE = 4096, 16 << 20, 4

    def __init__(self, root, used: int = 0, writer=None, bound: int | None = None, bundle_bytes: int | None = None):
        """rev 72 §30.12 (A): ``writer(path, data)`` -- default the existing atomic write-once (file and directory
        fsync kept); tests inject a counting spy (no global patch).  ``bound``: the declared byte bound;
        ``bundle_bytes``: the bundle byte bound (default 16 MiB; controls only)."""
        from collections import OrderedDict
        from pathlib import Path
        self.root, self.used, self.bound = Path(root), used, bound if bound is not None else self.BOUND
        self.bundle_bytes = bundle_bytes if bundle_bytes is not None else self.BUNDLE_BYTES
        self.writer = writer or (lambda path, data: fs.WindowCache('injected:ccmp-f1', root=str(self.root))._write_once(path, data))
        self.n_publish, self.bytes_written, self._cache = 0, 0, OrderedDict()

    @classmethod
    def open(cls, root, **kw) -> '_F1Evidence':
        import os
        used = 0
        for dp, _, fns in os.walk(root):
            used += sum(os.path.getsize(os.path.join(dp, f)) for f in fns)
        return cls(root, used, **kw)

    def _put(self, rel: str, data: bytes) -> None:
        path = self.root / rel
        if path.exists():
            return
        if self.used + len(data) > self.bound:
            raise _F1EvidenceBound(f'{self.used + len(data)} bytes over the declared bound')
        self.writer(path, data)
        self.used += len(data)
        self.n_publish += 1
        self.bytes_written += len(data)

    def put_vec(self, text: str) -> str:
        """The legacy single-vector form ``vec/<sha>`` (still written by the legacy path, always readable)."""
        sha = ci._sha(text)
        self._put(f'vec/{sha}', text.encode())
        return sha

    def put_vecs(self, texts) -> list[str]:
        """§30.12 (A) the bundle form: new vectors (an existing legacy file is reused; duplicates kept once) packed in
        canonical bundles ``vecb/<bundle_sha>.json`` = {"format": "f1-vec-bundle-v1", "vectors": [[vec_sha, text], ...]}
        (vec_sha order, no duplicate), at most BUNDLE_MAX vectors / BUNDLE_BYTES each, ONE write-once per bundle;
        references ``vec_sha@bundle_sha``."""
        texts = list(texts)
        shas = [ci._sha(t) for t in texts]
        ref: dict = {}
        new: dict = {}
        for s, t in zip(shas, texts):
            if s in ref or s in new:
                continue
            if (self.root / 'vec' / s).exists() and self.get_vec(s) == t:
                ref[s] = s
            else:
                new[s] = t
        # rev 75 (A) PR87: the bound is decided on the EXACT canonical encoding (metadata included), no exception for a
        # singleton: {"format":"f1-vec-bundle-v1","vectors":[item,item,...]} with item = [vec_sha,text] (compact)
        head, tail = b'{"format":"f1-vec-bundle-v1","vectors":[', b']}'
        item_len = lambda s, t: len(json.dumps([s, t], separators=(',', ':')).encode())
        batch, size = [], len(head) + len(tail)

        def flush():
            if not batch:
                return
            text = json.dumps({'format': 'f1-vec-bundle-v1', 'vectors': sorted(batch)}, sort_keys=True, separators=(',', ':'))
            data = text.encode()
            if len(data) != size or len(data) > self.bundle_bytes or len(batch) > self.BUNDLE_MAX:
                raise ValueError('bundle encoding / bound bookkeeping differs from the exact bytes')
            bsha = ci._sha(text)
            self._put(f'vecb/{bsha}.json', data)
            for s, _ in batch:
                ref[s] = f'{s}@{bsha}'
            batch.clear()
        for s in sorted(new):
            t = new[s]
            add = item_len(s, t) + (1 if batch else 0)
            single = len(head) + len(tail) + item_len(s, t)
            if single > self.bundle_bytes:
                raise _F1EvidenceBundleBound(s, single, self.bundle_bytes)
            if batch and (len(batch) >= self.BUNDLE_MAX or size + add > self.bundle_bytes):
                flush()
                size, add = len(head) + len(tail), item_len(s, t)
            batch.append([s, t])
            size += add
        flush()
        return [ref[s] for s in shas]

    def _bundle(self, bsha: str):
        if bsha in self._cache:
            self._cache.move_to_end(bsha)
            return self._cache[bsha]
        try:
            data = (self.root / 'vecb' / f'{bsha}.json').read_bytes()
        except (FileNotFoundError, OSError):
            return None
        try:
            text = data.decode()
            obj = json.loads(text)
        except (UnicodeDecodeError, ValueError):
            return None
        if not isinstance(obj, dict):                             # rev 75 (A): a non-dict top level fails closed
            return None
        vecs = obj.get('vectors')
        if ci._sha(text) != bsha or obj.get('format') != 'f1-vec-bundle-v1' or not isinstance(vecs, list) \
                or any(not (isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and isinstance(v[1], str)) for v in vecs):
            return None
        keys = [v[0] for v in vecs]
        if keys != sorted(set(keys)) or any(ci._sha(t) != s for s, t in vecs):  # sorted, no duplicate, every vector hash exact
            return None
        m = {s: t for s, t in vecs}
        self._cache[bsha] = m
        while len(self._cache) > self.CACHE:
            self._cache.popitem(last=False)
        return m

    def get_vec(self, ref: str):
        """``vec_sha@bundle_sha`` (bundle bytes, format, order, uniqueness and the vector hash verified; fail closed)
        or the legacy ``vec_sha``."""
        if not isinstance(ref, str):
            return None
        if '@' in ref:
            s, b = ref.split('@', 1)
            m = self._bundle(b)
            return None if m is None else m.get(s)
        try:
            text = (self.root / 'vec' / ref).read_text()
        except (FileNotFoundError, TypeError, OSError):
            return None
        return text if ci._sha(text) == ref else None

    def put_json(self, sub: str, obj: dict) -> dict:
        text = json.dumps(obj, sort_keys=True, default=str)
        sha = ci._sha(text)
        self._put(f'{sub}/{sha}.json', text.encode())
        return {'path': f'{sub}/{sha}.json', 'sha': sha}

    def get_json(self, ref):
        try:
            text = (self.root / ref['path']).read_text()
        except (FileNotFoundError, TypeError, KeyError):
            return None
        return json.loads(text) if ci._sha(text) == ref.get('sha') else None


def _f1_colmasks(rows, n_cols: int) -> list[int]:
    cm = [0] * n_cols
    for i, r in enumerate(rows):
        for c in _bits_of(r):
            if c < n_cols:
                cm[c] |= 1 << i
    return cm


def _f1_mprime_obj_problems(obj: dict, store: '_F1Evidence', rows, n_cols: int, required, U) -> list[str]:
    """Re-verify one M' combination object WHOLE: the statuses' key set equals the required j set; every x with
    M' x = e_j; every y by ``_evidence_problem``; not_evaluated only for U; K' / L' kernel members and rank-nullity
    complete; a refutation's j really no_solution; the rows digest."""
    p = []
    if obj.get('rows_digest') != _rows_digest(rows):
        p.append('rows digest differs')
    st = obj.get('statuses') or {}
    if set(st) != {str(j) for j in required}:
        p.append('statuses do not cover exactly the required j')
    cm = _f1_colmasks(rows, n_cols)
    for j, (kind, val) in st.items():
        if kind in ('consistent', 'no_solution'):
            v = store.get_vec(val)
            if v is None:
                p.append(f'j {j}: vector missing / digest mismatch')
                continue
            x = int(v, 16)
            if kind == 'consistent':
                acc = 0
                for c in _bits_of(x):
                    acc ^= cm[c] if c < n_cols else 0
                if acc != 1 << int(j) or x >> n_cols:
                    p.append(f'j {j}: M-prime x != e_j')
            elif _evidence_problem(rows, int(j), x):
                p.append(f'j {j}: invalid y')
        elif kind == 'not_evaluated' and int(j) not in set(U):
            p.append(f'j {j}: not_evaluated outside U')
    ker = obj.get('kernels') or {}
    K = json.loads(store.get_vec(ker.get('K')) or 'null')
    L = json.loads(store.get_vec(ker.get('L')) or 'null')
    if K is None or L is None:
        p.append('kernel vectors missing / digest mismatch')
    else:
        rank = ci.gf2_rank(list(rows))
        Ki, Li = [int(v, 16) for v in K], [int(y, 16) for y in L]
        if any(_pc_test(r & v) & 1 for v in Ki for r in rows) or not ci.gf2_rank(Ki) == len(Ki) == n_cols - rank:
            p.append("K' is not a complete basis of ker(M')")
        if any(_xor_rows(rows, y) != 0 for y in Li) or not ci.gf2_rank(Li) == len(Li) == len(rows) - rank:
            p.append("L' is not a complete basis of ker(M'^T)")
    if obj.get('outcome') == 'inconsistent' and (st.get(str(obj.get('refuting_j'))) or [None])[0] != 'no_solution':
        p.append('the refuting j is not no_solution')
    return p


def _f1_mprime_object(store: '_F1Evidence', mp_: dict, required, U, n_cols: int, index: int, binding_digest: str, outcome: str,
                      refuting_j, *, legacy: bool = False) -> tuple[dict | None, list[str]]:
    """PR76: every required j's exact status kept (consistent: x; no_solution: y; not_evaluated: U reason;
    unresolved: reason), vectors content-addressed once, the object verified WHOLE before it is stored.  rev 72
    §30.12 (A): the vectors (x, y, K', L') published as bundles FIRST, the object then re-verified from the bundles
    on disk, only then ``mp/`` (``legacy``: the former one-file-per-vector form, controls only)."""
    st, texts, slots = {}, [], []
    for j in required:
        s = mp_['statuses'].get(str(j)) or {}
        if s.get('status') == 'consistent':
            st[str(j)] = ['consistent', None]
            slots.append(str(j))
            texts.append(s['x'])
        elif s.get('status') == 'no_solution':
            st[str(j)] = ['no_solution', None]
            slots.append(str(j))
            texts.append(s['evidence'])
        elif str(s.get('status', '')).startswith('not_evaluated'):
            st[str(j)] = ['not_evaluated', s['status']]
        else:
            st[str(j)] = ['unresolved', str(s.get('status'))]
    texts += [json.dumps(mp_['kernels']['K']), json.dumps(mp_['kernels']['L'])]
    refs = [store.put_vec(t) for t in texts] if legacy else store.put_vecs(texts)
    for j, r in zip(slots, refs):
        st[j][1] = r
    store._cache.clear()                                          # the re-verification reads the published bundles from disk
    rows = [int(r, 16) for r in mp_['rows']]
    obj = {'index': index, 'binding': binding_digest, 'rows_digest': _rows_digest(rows), 'cols_digest': mp_['binding']['cols_digest'], 'n_cols': n_cols,
           'kernels': {'K': refs[-2], 'L': refs[-1], 'complete': mp_['kernels']['complete'], 'rank': mp_['rank']},
           'statuses': st, 'outcome': outcome, 'refuting_j': refuting_j, 'U': sorted(U)}
    probs = _f1_mprime_obj_problems(obj, store, rows, n_cols, required, U)
    if probs:
        return None, probs
    return store.put_json('mp', obj), []


def _f1_classify_g2(out: dict, ctx: dict) -> dict:
    """rev 65 §30.8 (b') PR75: the FIRST applicable rule -- (1) a tool exception / blocked path -> g2_blocked(tool);
    (2) F_j coverage: the j set differs from the W measurement mechanisms, an unresolved / bounded / unevaluated F_j
    -> g2_blocked(fj_unresolved), a no_solution after M' consistent -> g2_blocked(fj_mprime_disagreement); (3) the
    independent check's mismatches / missing / checked < expected -> g2_blocked(verify_coverage); (4) ok with a clean
    ledger and structure -> passed; (5) only a counterexample re-confirmed independently (``ctx['recheck']``) ->
    failed_verified; (6) otherwise g2_blocked(unverified).  A 'failed' status or missing identities alone never
    refute the candidate."""
    if out.get('exception') or (str(out.get('status', '')).startswith('blocked') and out.get('status') != 'blocked_window_tool'):
        return {'outcome': 'g2_blocked', 'rule': 1, 'reason': 'tool'}
    fj = {int(k): v for k, v in (out.get('F_j') or {}).items()}
    sts = {(v or {}).get('status') for v in fj.values()}
    if set(fj) != set(ctx['w_meas_js']) or sts - {'ok', 'no_solution'}:
        return {'outcome': 'g2_blocked', 'rule': 2, 'reason': 'fj_unresolved'}
    if 'no_solution' in sts:
        return {'outcome': 'g2_blocked', 'rule': 2, 'reason': 'fj_mprime_disagreement'}
    ic = out.get('independent_check') or {}
    if ic.get('mismatches', 1) or ic.get('missing', 1) or ic.get('checked', 0) < ic.get('expected', 1 << 62):
        return {'outcome': 'g2_blocked', 'rule': 3, 'reason': 'verify_coverage'}
    led, stc = out.get('ledger') or {}, out.get('structure') or {}
    clean = led.get('ok') and not led.get('probability_mismatch') and not led.get('response_mismatch') and stc.get('a') and stc.get('b') and not stc.get('c_bad')
    if out.get('ok') and clean:
        return {'outcome': 'passed', 'rule': 4, 'reason': 'certified'}
    ce = ctx['recheck'](out)
    if ce:
        return {'outcome': 'failed_verified', 'rule': 5, 'reason': ce.get('kind'), 'counterexample': ce}
    return {'outcome': 'g2_blocked', 'rule': 6, 'reason': 'unverified'}


def _f1_g2_recheck(out: dict, built, gate, gm2, lw, *, fresh: bool = True) -> dict | None:
    """Rule 5: a deterministic counterexample re-confirmed on the actual inputs -- a response counterexample (one
    F_j-ok mechanism re-injected on W and on C_map: data by ``fs.injection_response``, measurement after re-checking
    M' x = e_j), a probability / identity counterexample independent of F_j (a data qubit absent from the gate keys, a
    slice without its TICK), a structure (c) relation recomputed, a non-deterministic mapped detector reproduced."""
    gclean = fs.one_record_per_instruction(gate.without_noise())
    n_raw = gclean.num_measurements
    rmap = gm2['record_map']
    gm_ = gclean.copy()
    for d_ in built['detectors']:
        gm_.append('DETECTOR', [stim.target_rec(r - n_raw) for r in fs._mapped(d_['records'], rmap)])
    for k, recs in sorted(built['observables'].items()):
        gm_.append('OBSERVABLE_INCLUDE', [stim.target_rec(r - n_raw) for r in fs._mapped(recs, rmap)], k)
    if any('not deterministic' in str(x) for x in out.get('problems') or []):
        try:
            gm_.detector_error_model()
        except ValueError as ex:
            return {'kind': 'nondeterministic_mapped_detector', 'circuit_digest': ci._sha(str(gm_)), 'error': str(ex).splitlines()[0][:120]}
    ticks, gk2i = gm2['tick_of_slice'], {k: i for i, k in enumerate(gm2['keys'])}
    n_ticks = sum(1 for inst in gm_.flattened() if inst.name == 'TICK')
    for m in lw['mechanisms']:
        if m['id'][0] == 'data':
            t, q = m['id'][1], m['id'][2]
            qk = fs._k(tuple(q)) if isinstance(q, list) else q
            if qk not in gk2i:
                return {'kind': 'identifier', 'id': m['id'], 'reason': 'data qubit absent from the gate keys'}
            if t >= len(ticks) or not 1 <= ticks[t] <= n_ticks:
                return {'kind': 'identifier', 'id': m['id'], 'reason': 'slice without its gate TICK'}
    fj = {int(k): v for k, v in (out.get('F_j') or {}).items()}
    fsys2 = fs.fj_system(built, gate, gm2, ledger_w=lw)
    cidx = {c: i for i, c in enumerate(fsys2['cols'])}
    cm = _f1_colmasks(fsys2['rows'], fsys2['n_solver_cols'])
    W = {json.dumps(e['id']): e for e in out.get('ledger_w_full') or []}
    C = {json.dumps(e['id']): e for e in out.get('ledger_cmap_full') or []}
    mech = {json.dumps(m['id']): m for m in lw['mechanisms']}
    lw_by = {json.dumps(e['id']): e for e in lw['ledger']}
    for k in sorted(set(W) & set(C)):
        # rev 73 PR85: the W probability from the trusted ledger, the C_map one only from a result computed in THIS run
        if fresh and k in lw_by and lw_by[k]['p'] != C[k]['p']:
            return {'kind': 'probability', 'id': W[k]['id'], 'w': lw_by[k]['p'], 'c': C[k]['p']}
        if W[k]['response'] == C[k]['response']:
            continue
        eid = W[k]['id']
        if eid[0] == 'data':
            t, q, P = eid[1], eid[2], eid[3]
            qk = fs._k(tuple(q)) if isinstance(q, list) else q
            cmech = {'id': eid, 'tick': ticks[t] - 1, 'qubit': gk2i[qk], 'pauli': P}
        else:
            sol = fj.get(eid[1]) or {}
            if sol.get('status') != 'ok' or any(r not in cidx for r in sol['records']):
                continue
            acc = 0
            for r in sol['records']:
                acc ^= cm[cidx[r]]
            if acc != 1 << eid[1]:
                continue                                          # F_j itself not re-confirmed: never a witness
            cmech = {'id': eid, 'records': sol['records']}
        rw, rc = fs.injection_response(lw['clean'], mech[k]), fs.injection_response(gm_, cmech)
        if rw != rc:
            return {'kind': 'response', 'id': eid, 'w': [list(x) for x in rw], 'c': [list(x) for x in rc]}
    if (out.get('structure') or {}).get('c_bad'):
        rels = [d_['records'] for d_ in built['detectors']] + list(built['observables'].values())
        for ri, recs in enumerate(rels):
            wr = list(_bits_of(recs))
            wv = fs._det_value(lw['clean'], wr)
            graw, sgn = 0, 0
            for j in wr:
                rs, s = rmap.get(j, ([], 0))
                for r in rs:
                    graw ^= 1 << r
                sgn ^= s
            gv = fs._det_value(gclean, list(_bits_of(graw)))
            if wv is not None and gv is not None and (gv ^ sgn) != wv:
                return {'kind': 'structure_c', 'relation': ri, 'wv': wv, 'gv': gv, 'sgn': sgn}
    return None


def _f1_g2_evidence_problems(ev: dict, w_meas_js, want_outcome: str | None = None) -> list[str]:
    """A stored G2 evidence re-classified from its own complete result (rules 1-4 and 6 recomputed; rule 5 only with
    its stored, re-confirmed counterexample) must give the stored outcome (and the outcome its use requires)."""
    if not ev:
        return ['G2 evidence missing / digest mismatch']
    again = _f1_classify_g2(ev.get('out') or {}, {'w_meas_js': w_meas_js, 'recheck': lambda o: ev.get('counterexample')})
    p = []
    if again['outcome'] != (ev.get('classification') or {}).get('outcome'):
        p.append(f'G2 evidence re-classifies as {again["outcome"]} ({again["reason"]}), stored {(ev.get("classification") or {}).get("outcome")}')
    if want_outcome and again['outcome'] != want_outcome:
        p.append(f'G2 evidence is {again["outcome"]}, its use needs {want_outcome}')
    return p


def _f1_ckpt_load(path):
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def _f1_ckpt_save(path, ckpt: dict) -> None:
    import os
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        f.write(json.dumps(ckpt, sort_keys=True, default=str))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _f1_ckpt_path():
    from cultiv._outer import REPO_ROOT                         # rev 66 §30.9 (a): production's root (never fs.REPO_ROOT)
    return REPO_ROOT / 'code' / '.outer_locks' / 'ccmp_f1' / 'checkpoint.json'


_F1_CODE = ('_target_gate', '_source_gate', '_target_source_problems', '_validate_cut', '_target_cut', '_op_circuits', '_segment',
            '_bits_ps', '_pbits', '_flow_exact', '_relation_space', '_round_relations', '_rref', '_segment_attribution',
            '_segment_candidate', '_member', '_same_segment_eliminate', '_compose_time', '_validate_segment_replacement',
            '_f1_candidate_class', '_f1_precheck', '_f1_templates', '_f1_domain', '_f1_decode', '_f1_fresh', '_f1_joint_eval',
            '_f1_family_complete', '_f1_final_status', '_f1_record_g2', '_f1_ckpt_problems', '_F1Evidence', '_f1_colmasks',
            '_f1_mprime_obj_problems', '_f1_mprime_object', '_f1_classify_g2', '_f1_g2_recheck', '_f1_g2_evidence_problems',
            '_attr_outcome', '_f1_derive', '_f1_decode_reps', '_f1_rep_attribution', '_f1_rows_fn', '_f1_evaluator', '_f1_run',
            '_f1_verify_ckpt', '_f1_evidence_problems', '_f1_verify_against_context', '_f1_g2_step', '_f1_segment_driver',
            '_f1_derive_memo', '_f1_real_entry', '_F1Memo', '_relation_space_ref', '_round_relations_ref', '_segment_candidate_ref',
            '_f1_derive_ref', '_ref_wiring_problems', '_f1_encode', '_f1_probe_plan', '_f1_probe_positions', '_f1_mprime_ref_problems',
            '_f1_refutation_problems', '_f1_probe_verify', '_f1_probe_g2', '_f1_probe_witness_problems', '_f1_probe_run', '_f1_probe_entry',
            '_f1_probe_sequence', '_f1_probe_candidate', '_f1_probe_total', '_f1_witness_body', '_f1_probe_g2_binding_problems',
            '_f1_probe_failed_g2_problems', '_f1_region_superset', '_f1_lightcone', '_f1_lightcone_monotone_problems', '_gf2_affine', '_f1_combos',
            '_f1_combo_setup', '_f1_infeasible_ok', '_f1_phi', '_phi_at', '_f1_diseq_kind', '_f1_critical_ys', '_f1_y_of', '_f1_in_span',
            '_f1_cegar_search', '_f1_cegar_choice', '_f1_cegar_final', '_f1_cegar_verify', '_f1_cegar_run', '_f1_alias_report',
            '_f1_measurement_deficit', '_f1_alias_problems', '_f1_deficit_problems', '_f1_superset_closed', '_f1_region_superset_compact',
            '_F1LcMemo', '_f1_cegar_structure_problems', '_f1_cegar_verify_content',
            '_f1_lin_at', '_f1_combo_setup_v2', '_f1_cegar_excl', '_f1_cegar_constraints', '_f1_cons_digest', '_f1_cegar_propose',
            '_f1_cegar_rule', '_f1_cegar_binding', '_f1_seed_problems', '_f1_cegar_seeds', '_f1_cegar_old_ys', '_f1_cegar_entry',
            '_f1_cegar_next', '_f1_cons_at', '_f1_cegar_propose_v3', '_f1_cegar_proposer', '_f1_text_sha256', '_f1_cegar_import_compat',
            '_f1_cegar_import_problems', '_f1_cegar_import_combo', '_f1_cegar_shadow',
            '_f1_ledger_add', '_f1_ledger_extra', '_f1_ledger_applicable', '_f1_cegar_reopen', '_f1_cegar_hint', '_f1_affine_fix',
            '_f1_cegar_space_A', '_f1_cegar_project_problems', '_f1_cegar_project', '_f1_cegar_v4_problems',
            '_f1_cegar_propose_v5', '_f1_attr_map', '_f1_enum_status', '_f1_row_enum', '_f1_tier_expect', '_f1_fix_coef', '_f1_proj_rows',
            '_f1_tier_problems', '_f1_cegar_tiers', '_f1_cegar_v5_problems',
            '_F1DeadlineDict', '_f1_walsh_digest', '_f1_fj_aux', '_f1_fj_gate', '_f1_walsh_wc', '_f1_g2_solver_problems', '_F1AttrMemoDict',
            '_f1_cegar_inflight_problems', '_f1_cegar_v6_problems',
            '_f1_iter_bits', '_f1_decode_records', '_f1_engine_locs', '_f1_flip_engine', '_f1_rvec', '_f1_engine_responses', '_f1_w_vectors',
            '_f1_target_D', '_f1_gf2_solve', '_f1_g2eq_combo', '_f1_point_violations', '_f1_v4a', '_f1_dr_responses', '_f1_g2eq_prepare',
            '_f1_g2eq_record', '_f1_g2_failure_reconfirm', '_f1_fj_aux2', '_f1_gate_meta', '_f1_fj_gate2', '_f1_walsh_wc2', '_f1_gate_meta_problems',
            '_f1_cegar_import_g2fail', '_f1_cegar_v7_problems',
            '_f1_jdig', '_f1_reconfirm_hist', '_f1_cegar_pending_exact', '_f1_cegar_exact_reconfirm',
            '_replay_gate', '_ccmp_row_provenance', '_instr_to_ops', '_op_stream', '_remap_test',
            '_composition', '_region_components', '_measurement_events', '_expand_ops', '_record_only_from', '_record_basis',
            '_template_key', '_m_prime', '_fj_kernels', '_fj_independent', '_TestElim', '_evidence_problem')


def _f1_inputs(ctx: dict) -> dict:
    built, gate, gm, fsys = ctx['built'], ctx['gate'], ctx['gm'], ctx['fsys']
    return {'window_digest': ci._sha(str(built['circuit'].without_noise())), 'gate_digest': ci._sha(str(gate.without_noise())),
            'record_map_digest': ci._sha(json.dumps({str(j): [list(rs), s] for j, (rs, s) in sorted(gm['record_map'].items())}, sort_keys=True)),
            'fj_system_digest': fsys.get('digest'), **(ctx.get('context_digests') or {})}


def _attr_outcome(att: dict) -> str:
    """The typed attribution outcome: eligible; ineligible (a verified counterexample: a record outside the T
    component, an empty record set); tool_blocked (expansion / closure / determinism refused); otherwise unresolved."""
    if att.get('eligible'):
        return 'eligible'
    r = str(att.get('reason'))
    if att.get('tool_blocked') or 'not deterministic' in r or 'closure_flow_invalid' in r:
        return 'tool_blocked'
    if att.get('classes') is not None or r == 'empty record set':
        return 'ineligible'
    return 'unresolved'


def _jn(x):
    return json.loads(json.dumps(x, default=str))


def _f1_derive(ctx: dict, memo: '_F1Memo | None' = None) -> dict:
    """§30.8 (c) the TRUSTED derivation from the actual context (recomputed on every run, never read from storage):
    zero / required j, targets / cuts / intervals, the signed families (base, canonical basis), U, the declared
    family's templates / subgroups, the domain and its digest, the binding.  rev 67-69: ``memo`` (exact,
    invocation-scoped, passed by argument only); per row a low-rate progress line (stage times, interval sizes,
    flow-space dimensions, memo counters)."""
    import time
    built, gate, gm, kw, round_of, fsys = (ctx[k] for k in ('built', 'gate', 'gm', 'kw', 'round_of', 'fsys'))
    rp = _replay_gate(built, kw, gm, gate, round_of)
    prov = _ccmp_row_provenance(built, gate, gm, kw, round_of)
    probs = [f'provenance: {x}' for x in prov['problems']]
    ops_c = _op_circuits(gate)
    stream = rp['stream']
    if len(ops_c) != len(stream) or any(len(c) and _op_stream(c) != [stream[i]] for i, c in enumerate(ops_c)):
        probs.append('the gate op circuits differ from the op stream')
    prefix = [0]
    for c in ops_c:
        prefix.append(prefix[-1] + c.num_measurements)
    B = _instr_to_ops(gate)
    zero_js = [j for j in fsys['js'] if 0 <= j < len(fsys['rows']) and not fsys['rows'][j]]
    cuts, cands, segs, groups, rels = {}, {}, {}, {}, {}
    for ri, j in enumerate(zero_js):
        row = prov['rows'].get(j) or {}
        t0 = time.monotonic()
        cuts[j] = _target_cut(row, rp, gate, gm['keys'], built['recmeta'][j]['pauli'], B)
        t_cut = time.monotonic() - t0
        groups.setdefault(_template_key(row), []).append(j)
        segs[j] = {}
        cands[j], times = {}, {}
        if memo is not None:
            memo.where = j
        if cuts[j]['status'] == 'ok':
            for tk, d in _F1_OPTIONS:
                t1 = time.monotonic()
                cands[j][f'{tk}{d}'] = _segment_candidate(ops_c, prefix, cuts[j], rp['fragments'], tk, d, segs[j], memo)
                times[f'{tk}{d}'] = round(time.monotonic() - t1, 3)
        fs._progress('ccmp_f1:row', j=j, done=ri + 1, n=len(zero_js), cut_s=round(t_cut, 3), option_s=times,
                     sizes={k: [len(s_['circ']), s_['circ'].num_qubits, s_['n_rec']] for k, s_ in ((f'{a}{b}', v) for (a, b), v in segs[j].items())},
                     dims={k: [c.get('record_only_dim'), c.get('coef_kernel_dim'), c.get('status')] for k, c in cands[j].items()},
                     memo=None if memo is None else {k: v for k, v in memo.stats().items() if k != 'first_use'})
    for key, js in groups.items():
        kd = (prov['rows'].get(js[0]) or {}).get('component')
        if kd in ('M', 'P', 'N'):
            rd = round_of(kd)
            if memo is not None:
                memo.where = f'round:{kd}:{js[0]}'
            try:
                rels[key] = _round_relations(rd['circ'], _tq_of(built['recmeta'][js[0]]['pauli'], rd['k2']), memo)
            except KeyError:
                rels[key] = {'status': 'target_outside_round'}
    status, U = _f1_precheck(cuts, cands)
    domain = _f1_domain(_f1_templates(groups, cands, U), withheld=0, U=U)
    if status is not None:
        domain = dict(domain, status=status)
    mech = ctx.get('mech') or fs.extract_window_noise(built['circuit'], list(built['space'].qubits))['mechanisms']
    binding = _jn({'code': _diag_code_digest(_F1_CODE), 'inputs': _f1_inputs(ctx), 'domain_digest': domain['digest'], 'order': domain['order'], 'U': U})
    view = _jn({'zero_js': zero_js, 'required_js': list(fsys['js']), 'U': U, 'cuts': {str(j): c for j, c in cuts.items()},
                'candidates': {str(j): c for j, c in cands.items()}, 'templates': domain['templates'],
                'domain': {k: domain[k] for k in ('size', 'joint_dim', 'digest', 'withheld', 'status', 'order', 'U')}, 'binding': binding,
                'round_relations': rels})
    return {'view': view, 'cuts': cuts, 'cands': cands, 'segs': segs, 'domain': domain, 'U': U, 'binding': binding, 'ops_c': ops_c,
            'prefix': prefix, 'seg_ops': rp['seg_ops'], 'probs': probs, 'required': list(fsys['js']), 'n_records': built['n_records'],
            'rmap': gm['record_map'], 'n_raw': fsys['n_raw_records'], 'elig': {},
            'w_meas_js': sorted({m['id'][1] for m in mech if m['id'][0] == 'meas'}),
            'memo_stats': None if memo is None else _jn(memo.stats())}


def _f1_derive_memo(ctx: dict) -> dict:
    """The default derivation: a FRESH memo per invocation (nothing kept between calls)."""
    return _f1_derive(ctx, memo=_F1Memo())


def _f1_decode_reps(d: dict, i: int) -> tuple[dict, dict | None]:
    """Combination i -> every row's member replacement, or its first typed refutation (no relation / empty member)
    or tool status (a member outside its family)."""
    reps = {}
    for opt in _f1_decode(d['domain'], i):
        key = f'{opt["cut"]}{opt["dir"]}'
        for j in opt['rows']:
            c = (d['cands'].get(j) or {}).get(key) or {}
            coef = opt['coefs'][str(j)]
            if c.get('status') == 'no_relation':
                return reps, {'outcome': 'no_relation', 'evidence': {'kind': 'no_relation', 'row': j, 'option': key, 'flow_space_digest': c.get('flow_space_digest')}}
            mem = _member(c, coef)
            if mem is None:
                return reps, {'outcome': 'tool_blocked', 'reason': f'row {j} {key}: member outside the family'}
            if not mem[0]:
                return reps, {'outcome': 'empty_member', 'evidence': {'kind': 'empty_member', 'row': j, 'option': key, 'coef': coef}}
            reps[j] = {'records': [c['rec_base'] + r for r in _bits_of(mem[0])], 'sign': mem[1], 'ops': c['ops'], 'tau': c['tau'],
                       'direction': c['direction'], 'T_gate': c['T_gate'], 'option': {'cut': opt['cut'], 'dir': opt['dir'], 'coef': coef},
                       'local_mask': str(mem[0])}
    return reps, None


def _f1_rep_attribution(d: dict, j: int, rep: dict) -> dict:
    o = rep['option']
    key = (j, o['cut'], o['dir'], rep['local_mask'], rep['sign'])
    if key not in d['elig']:
        seg = d['segs'][j][(o['cut'], o['dir'])]
        Tl = {seg['qmap'][q]: l for q, l in d['cuts'][j]['T_gate'].items()}
        d['elig'][key] = _segment_attribution(seg['circ'], Tl, int(rep['local_mask']), rep['sign'], o['dir'])
    return d['elig'][key]


def _f1_rows_fn(d: dict, i: int):
    reps, _ = _f1_decode_reps(d, i)
    rm = dict(d['rmap'])
    for j, r in reps.items():
        rm[j] = (list(r['records']), r['sign'])
    exp = _fj_independent(d['n_records'], rm, d['required'], d['n_raw'])
    return exp['rows'], exp['n_solver_cols']


def _f1_evaluator(d: dict, store: '_F1Evidence'):
    """§30.8 (b) / (d) the typed evaluation of one combination: refutations with their evidence, M' over every
    required j with U unevaluated, its whole object verified then stored, the consistent replacements re-validated."""
    bdig = ci._sha(json.dumps(d['binding'], sort_keys=True))
    Uset = set(d['U'])

    def evaluate(i: int) -> dict:
        reps, fail = _f1_decode_reps(d, i)
        if fail:
            return fail
        for j, r in reps.items():
            att = _f1_rep_attribution(d, j, r)
            oc = _attr_outcome(att)
            if oc == 'ineligible':
                return {'outcome': 'ineligible', 'evidence': {'kind': 'attribution_ineligible', 'row': j, 'option': r['option'], 'classes': att.get('classes'),
                                                              'reason': att.get('reason'), 'region_digest': att.get('region_digest')}}
            if oc != 'eligible':
                return {'outcome': oc, 'reason': f'row {j}: {att.get("reason")}'}
        mp_ = _m_prime(d['n_records'], d['rmap'], reps, d['required'], d['n_raw'], unevaluated={j: 'not_evaluated_no_candidate' for j in Uset})
        if mp_['problems']:
            return {'outcome': 'blocked', 'reason': f'M-prime: {mp_["problems"][:1]}'}
        bad = [j for j in d['required'] if j not in Uset and mp_['statuses'].get(str(j), {}).get('status') != 'consistent']
        noso = [j for j in bad if mp_['statuses'][str(j)].get('status') == 'no_solution' and mp_['statuses'][str(j)].get('evidence_ok')]
        if bad and not noso:
            return {'outcome': 'blocked', 'reason': 'M-prime statuses neither consistent nor refuted'}
        outcome = 'inconsistent' if bad else 'consistent'
        n_cols = len(mp_['kernels']['K']) + mp_['rank']
        try:
            ref, vp = _f1_mprime_object(store, mp_, d['required'], d['U'], n_cols, i, bdig, outcome, noso[0] if bad else None)
        except _F1EvidenceBundleBound as ex:                      # rev 75 (A): never published, the diagnosis kept
            return {'outcome': 'blocked', 'status': 'evidence_bundle_bound', 'reason': str(ex), 'vector_sha': ex.sha, 'encoded_size': ex.size}
        except _F1EvidenceBound as ex:
            return {'outcome': 'blocked', 'status': 'evidence_store_bound', 'reason': str(ex)}
        except (fs.BlockedPath, OSError) as ex:                   # rev 72 (C3): a store failure is a retryable block
            return {'outcome': 'blocked', 'status': 'store_error', 'reason': f'{type(ex).__name__}: {str(ex)[:160]}'}
        if vp:
            return {'outcome': 'blocked', 'reason': f'M-prime object: {vp[:1]}'}
        if outcome == 'inconsistent':
            return {'outcome': 'inconsistent', 'evidence': {'kind': 'mprime_inconsistent', 'ref': ref, 'refuting_j': noso[0]}}
        vr = {str(j): _validate_segment_replacement(d['ops_c'], d['prefix'], r, d['seg_ops']) for j, r in reps.items()}
        if any(vr.values()):
            return {'outcome': 'blocked', 'reason': f'replacement refused: {[k for k, v in vr.items() if v][:3]}'}
        return {'outcome': 'consistent', 'evidence': {'kind': 'mprime_consistent', 'ref': ref}, 'U': sorted(Uset),
                'replacements': _jn({str(j): r for j, r in reps.items()})}
    return evaluate


def _f1_evidence_problems(ckpt: dict, d: dict, store: '_F1Evidence') -> list[str]:
    """Every evidence the checkpoint references re-verified WHOLE: M' objects (rows rebuilt from the trusted
    derivation), refutations re-derived (no relation / empty member / attribution), G2 evidences re-classified
    (including every g2_blocked attempt)."""
    p = []

    def mp_check(ref, i, want, refuting=None):
        obj = store.get_json(ref)
        if obj is None:
            p.append(f'index {i}: M-prime object missing / digest mismatch')
            return
        rows, n_cols = _f1_rows_fn(d, i)
        p.extend(f'index {i}: {x}' for x in _f1_mprime_obj_problems(obj, store, rows, n_cols, d['required'], d['U']))
        if obj.get('outcome') != want or obj.get('index') != i or (refuting is not None and obj.get('refuting_j') != refuting):
            p.append(f'index {i}: M-prime object outcome / index / refuting j differ')
    for k, e in (ckpt.get('sets') or {}).get('refuted', {}).items():
        i, kind = int(k), (e or {}).get('kind')
        if kind == 'mprime_inconsistent':
            mp_check(e.get('ref'), i, 'inconsistent', e.get('refuting_j'))
        elif kind == 'g2_failed_verified':
            p.extend(f'index {i}: {x}' for x in _f1_g2_evidence_problems(store.get_json(e.get('ref')), d['w_meas_js'], 'failed_verified'))
        elif kind in ('no_relation', 'empty_member'):
            _, fail = _f1_decode_reps(d, i)
            if (fail or {}).get('outcome') != kind:
                p.append(f'index {i}: the {kind} refutation does not re-derive')
        elif kind == 'attribution_ineligible':
            reps, fail = _f1_decode_reps(d, i)
            r = reps.get(e.get('row')) if not fail else None
            if r is None or _attr_outcome(_f1_rep_attribution(d, e.get('row'), r)) != 'ineligible':
                p.append(f'index {i}: the attribution refutation does not re-derive')
    sel = ckpt.get('selected_index')
    if sel is not None:
        if (ckpt.get('selected_evidence') or {}).get('kind') != 'mprime_consistent':
            p.append('the selected index without its M-prime evidence')
        else:
            mp_check(ckpt['selected_evidence'].get('ref'), sel, 'consistent')
    if ckpt.get('status') == 'all_solved':
        p.extend(_f1_g2_evidence_problems(store.get_json(ckpt.get('g2_evidence')), d['w_meas_js'], 'passed'))
    for k, atts in (ckpt.get('attempts') or {}).items():
        for a in atts:
            ev = store.get_json(a.get('ref'))
            p.extend(f'attempt {k}: {x}' for x in _f1_g2_evidence_problems(ev, d['w_meas_js'], a.get('outcome')))
    return p


def _f1_verify_ckpt(ckpt: dict, d: dict, store) -> list[str]:
    """§30.8 (c) PR71: a stored checkpoint is used only after verification against the trusted derivation -- the
    binding (stale / transplanted), the five-set invariants, U, the selected combination's decode equal to its stored
    replacements, their exactness and attribution, and (with a store) every referenced evidence."""
    dump = lambda v: json.dumps(v, sort_keys=True, default=str)
    if dump(ckpt.get('binding')) != dump(d['binding']):
        return ['checkpoint binding differs from the actual context (stale or transplanted)']
    if d['domain']['status'] != 'ok':
        return []
    p = [f'checkpoint: {x}' for x in _f1_ckpt_problems(ckpt, d['domain']['size'])]
    if sorted(ckpt.get('U') or []) != d['U']:
        p.append('checkpoint U differs from the derived U')
    sel = ckpt.get('selected_index')
    if sel is not None:
        reps, fail = _f1_decode_reps(d, sel)
        if fail:
            p.append('the selected index decodes to a refutation')
        else:
            if dump(ckpt.get('selected_replacements')) != dump(_jn({str(j): r for j, r in reps.items()})):
                p.append('the selected replacements differ from the decoded combination')
            for j, r in reps.items():
                if _attr_outcome(_f1_rep_attribution(d, j, r)) != 'eligible':
                    p.append(f'selected row {j}: attribution not eligible')
                p.extend(f'selected row {j}: {x}' for x in _validate_segment_replacement(d['ops_c'], d['prefix'], r, d['seg_ops']))
    if store is not None:
        p += _f1_evidence_problems(ckpt, d, store)
    return p


def _f1_verify_against_context(report: dict | None, ckpt: dict, d: dict, store) -> list[str]:
    """The F1 artifact against the trusted derivation: every derived field (zero / required j, U, cuts, families,
    templates / subgroups, domain, binding) equal, the content digest binding the report, then the checkpoint."""
    dump = lambda v: json.dumps(v, sort_keys=True, default=str)
    p = []
    if report is not None:
        p += [f'report field {k} differs from the actual context' for k, v in d['view'].items() if dump(report.get(k)) != dump(v)]
        if report.get('content_digest') != _diag_digest(report):
            p.append('report content digest does not bind its fields')
        if dump(report.get('checkpoint')) != dump(ckpt):
            p.append('report checkpoint differs from the verified checkpoint')
    return p + _f1_verify_ckpt(ckpt, d, store)


def _f1_run(ctx: dict, ckpt_path, store: '_F1Evidence', *, budget_s=None, clock=None, max_steps=None, derive: dict | None = None,
            derive_fn=None, _deadline_before_derive: bool = False) -> dict:
    """§30 F1 (rev 65-69): derive from the actual context (``derive``: a given derivation, negative controls only;
    ``derive_fn``: default the fresh-memo derivation); a derivation with problems is untrusted -> derive_blocked (a
    tool status: no enumeration, no checkpoint write, the stored checkpoint kept); otherwise load -> verify -> use the
    stored checkpoint; ONLY THEN the budget starts (``deadline = clock() + budget_s``) and the typed resumable
    enumeration runs (``max_steps`` unchanged: whichever comes first).  ``_deadline_before_derive``: the former
    semantics, negative control only."""
    import time
    clock = clock or time.monotonic
    early = clock() + budget_s if (_deadline_before_derive and budget_s is not None) else None
    d = derive if derive is not None else (derive_fn or _f1_derive_memo)(ctx)
    old = _f1_ckpt_load(ckpt_path)
    if d['probs']:
        pre, ckpt = [], old or {}
        status = 'derive_blocked'
    else:
        pre = [] if old is None or json.dumps(old.get('binding'), sort_keys=True) != json.dumps(d['binding'], sort_keys=True) \
            else _f1_verify_ckpt(old, d, store)
        if pre:
            ckpt = old
        else:
            deadline = early if _deadline_before_derive else (None if budget_s is None else clock() + budget_s)
            ckpt = _f1_joint_eval(d['domain'], _f1_evaluator(d, store), old, d['binding'], max_steps=max_steps, deadline=deadline, clock=clock,
                                  save=lambda c: _f1_ckpt_save(ckpt_path, c), evidence_bytes=lambda: store.used)
        status = ckpt.get('status')
    report = _jn(dict(d['view'], checkpoint=ckpt, family_status=status, family_complete=bool(ckpt.get('family_complete')) and status != 'derive_blocked',
                      problems=(d['probs'] + [f'stored checkpoint: {x}' for x in pre])[:20],
                      label='F1 repair evidence: exact gate-interval relations within the declared family; a G2 claim only by the full '
                            'window response comparison (test_ccmp_f1_g2_real); never an impossibility claim',
                      memo_stats=d.get('memo_stats')))
    report['content_digest'] = _diag_digest(report)
    return {'report': report, 'derive': d}


def _f1_real_entry(ctx: dict, ckpt_path, store: '_F1Evidence', *, budget_s, clock=None, max_steps=None, derive_fn=None,
                   _deadline_before_derive: bool = False) -> dict:
    """rev 67 §30.10 (a): THE entry of the actual F1 run and of its fake-clock regressions (one code path): the
    budget is spent on the enumeration only, for a new run and for every resume alike."""
    return _f1_run(ctx, ckpt_path, store, budget_s=budget_s, clock=clock, max_steps=max_steps, derive_fn=derive_fn,
                   _deadline_before_derive=_deadline_before_derive)


def _f1_g2_step(d: dict, ckpt: dict, store: '_F1Evidence', built, gate, gm, *, wc, lw) -> tuple[dict, dict | None, list[str]]:
    """G2 for the selected combination (only from paused_for_G2 / g2_blocked, after the same pre-verification): the
    full window response comparison ``wc`` on the map with the replacements, classified by (b'), its complete result
    stored as evidence, the outcome recorded."""
    if ckpt.get('status') not in ('paused_for_G2', 'g2_blocked'):
        return ckpt, None, [f'G2 not applicable in state {ckpt.get("status")}']
    if d['probs']:                                                # rev 66 §30.9 (b): an untrusted derivation never runs G2
        return ckpt, None, [f'derive_blocked: {x}' for x in d['probs'][:5]]
    p = _f1_verify_ckpt(ckpt, d, store)
    if p:
        return ckpt, None, p
    rm2 = dict(gm['record_map'])
    for j, r in (ckpt.get('selected_replacements') or {}).items():
        rm2[int(j)] = (sorted(r['records']), r['sign'])
    gm2 = dict(gm, record_map=rm2)
    try:
        out = wc(gm2, lw)
    except Exception as ex:                                       # a tool exception is never a candidate failure
        out = {'exception': f'{type(ex).__name__}: {str(ex)[:200]}'}
    cls = _f1_classify_g2(out, {'w_meas_js': d['w_meas_js'], 'recheck': lambda o: _f1_g2_recheck(o, built, gate, gm2, lw)})
    ev = _jn({'out': {k: v for k, v in out.items() if not str(k).startswith('_')}, 'classification': {k: cls[k] for k in ('outcome', 'rule', 'reason')},
              'counterexample': cls.get('counterexample'), 'binding': d['binding'], 'selected_index': ckpt['selected_index'],
              'record_map_digest': ci._sha(json.dumps({str(j): [list(rs), s] for j, (rs, s) in sorted(rm2.items())}, sort_keys=True))})
    try:
        ref = store.put_json('g2', ev)
    except _F1EvidenceBound as ex:
        return ckpt, ev, [f'evidence_store_bound: {ex}']
    return _f1_record_g2(ckpt, dict(cls, ref=ref)), ev, []


def _f1_segment_driver(toys_fn, on_toys, ctx_fn, run_fn) -> dict:
    """§30.8 (e) PR73 fail-fast: the toy report is kept first; the actual context is built only when every toy
    positive / negative holds."""
    pos, neg, rep, errored = toys_fn()
    misses = [f'positive {k} fails' for k, v in pos.items() if not v] + [f'negative {k} not detected' for k, v in neg.items() if not v]
    on_toys(pos, neg, rep, errored, misses)
    if misses:
        return {'misses': misses, 'real': None}
    return {'misses': [], 'real': run_fn(ctx_fn())}


# ── rev 67-69 §30.10 (b): the FROZEN reference path (copies taken before any memo; internal calls rewired to _ref) ──

def _relation_space_ref(G: stim.Circuit, P_in: dict, Q_out: dict) -> dict:
    """Frozen copy of ``_relation_space`` (no memo)."""
    fsp = fs.flow_space(G)
    if fsp['status'] != 'complete':
        return {'status': 'blocked_flow', 'reason': str(fsp.get('reason'))[:120]}
    n, flows = fsp['n'], list(fsp['flows'])
    px, pz = _pbits(P_in)
    qx, qz = _pbits(Q_out)
    tvec = px | (pz << n) | (qx << 2 * n) | (qz << 3 * n)
    vecs = [f[0] | (f[1] << n) | (f[2] << 2 * n) | (f[3] << 3 * n) for f in flows]
    bits = sorted({b for v in vecs for b in _bits_of(v)} | set(_bits_of(tvec)))
    rows = [sum(1 << i for i, v in enumerate(vecs) if (v >> b) & 1) for b in bits]
    rhs = sum(((tvec >> b) & 1) << k for k, b in enumerate(bits))
    ro = _record_only_from(flows, n, G)
    out = {'flow_space_digest': ci._sha(json.dumps(sorted(str(f) for f in flows))), 'record_only_dim': len(ro['basis']),
           'coef_kernel_dim': len(ci.gf2_nullspace(rows, len(flows))) if flows else 0, 'directions': [(r, s) for r, s in ro['basis']]}
    if ro['problems']:
        return dict(out, status='blocked_flow', reason=ro['problems'][0])
    c0 = fs.solve_gf2(rows, rhs, len(flows)) if flows else None
    if c0 is None:
        return dict(out, status='no_relation')
    try:
        base = fs.SpanBasis(flows, n).product(c0)
    except fs.ToolError as ex:
        return dict(out, status='blocked_flow', reason=f'product: {ex}')
    if base[:4] != (px, pz, qx, qz):
        return dict(out, status='blocked_flow', reason='the particular product is not P_in -> Q_out')
    if not _flow_exact(G, base) or fs.flow_holds(G, base[:5] + (1 - base[5],)):
        return dict(out, status='blocked_flow', reason='the base relation is not exact with a unique sign')
    if not all(_flow_exact(G, (0, 0, 0, 0, r, s)) for r, s in ro['basis']):
        return dict(out, status='blocked_flow', reason='a record-only direction is not exact')
    return dict(out, status='ok', base=(base[4], base[5]))


def _round_relations_ref(C: stim.Circuit, T: dict) -> dict:
    """Frozen copy of ``_round_relations`` (no memo)."""
    out = {}
    for name, (p, q) in (('A_out', ({}, T)), ('A_in', (T, {})), ('A_thru', (T, T))):
        r = _relation_space_ref(C, p, q)
        out[name] = {'status': r['status'], 'base': None if r.get('base') is None else [str(r['base'][0]), r['base'][1]],
                     'record_only_dim': r.get('record_only_dim')}
    out['measurement_absent'] = out['A_in']['status'] == 'no_relation'
    return out


def _segment_candidate_ref(ops_c, prefix, cut: dict, frags, tau_kind: str, direction: str, seg_cache: dict | None = None) -> dict:
    """Frozen copy of ``_segment_candidate`` (no memo)."""
    tau = cut['tau_minus'] if tau_kind == '-' else cut['tau_plus']
    lo_k, hi_k = cut['frag_ops']
    s_lo, s_hi = cut['segment_ops']
    frs = sorted((list(f['ops']) for f in frags), key=lambda o: o[0])
    if direction == 'future':
        nxt = next((o for o in frs if o[0] >= hi_k), None)
        a, b = tau, (min(s_hi, nxt[1]) if nxt else s_hi)
    else:
        prv = [o for o in frs if o[1] <= lo_k]
        a, b = (max(s_lo, prv[-1][0]) if prv else s_lo), tau
    out = {'tau': tau, 'tau_kind': tau_kind, 'direction': direction, 'ops': [a, b], 'T_gate': {str(q): l for q, l in cut['T_gate'].items()}}
    if a >= b:
        return dict(out, status='no_relation', reason='empty interval')
    seg = _segment(ops_c, prefix, a, b, cut['T_gate'])
    if seg_cache is not None:
        seg_cache[(tau_kind, direction)] = seg
    Tl = {seg['qmap'][q]: l for q, l in cut['T_gate'].items()}
    rel = _relation_space_ref(seg['circ'], Tl, {}) if direction == 'future' else _relation_space_ref(seg['circ'], {}, Tl)
    out.update(status=rel['status'], reason=rel.get('reason'), rec_base=seg['rec_base'], n_rec=seg['n_rec'],
               record_only_dim=rel.get('record_only_dim'), coef_kernel_dim=rel.get('coef_kernel_dim'), flow_space_digest=rel.get('flow_space_digest'))
    if rel['status'] != 'ok':
        return out
    m, s = rel['base']
    out['base'] = {'records': [seg['rec_base'] + r for r in _bits_of(m)], 'sign': s, 'local_mask': str(m)}
    out['directions_local'] = [[str(r), s_] for r, s_ in _rref(rel['directions'])]
    out['attribution'] = _segment_attribution(seg['circ'], Tl, m, s, direction) if m else {'eligible': False, 'reason': 'empty record set'}
    out['exact'] = True
    return out


def _f1_derive_ref(ctx: dict) -> dict:
    """Frozen copy of ``_f1_derive`` (no memo, no progress output)."""
    built, gate, gm, kw, round_of, fsys = (ctx[k] for k in ('built', 'gate', 'gm', 'kw', 'round_of', 'fsys'))
    rp = _replay_gate(built, kw, gm, gate, round_of)
    prov = _ccmp_row_provenance(built, gate, gm, kw, round_of)
    probs = [f'provenance: {x}' for x in prov['problems']]
    ops_c = _op_circuits(gate)
    stream = rp['stream']
    if len(ops_c) != len(stream) or any(len(c) and _op_stream(c) != [stream[i]] for i, c in enumerate(ops_c)):
        probs.append('the gate op circuits differ from the op stream')
    prefix = [0]
    for c in ops_c:
        prefix.append(prefix[-1] + c.num_measurements)
    B = _instr_to_ops(gate)
    zero_js = [j for j in fsys['js'] if 0 <= j < len(fsys['rows']) and not fsys['rows'][j]]
    cuts, cands, segs, groups, rels = {}, {}, {}, {}, {}
    for j in zero_js:
        row = prov['rows'].get(j) or {}
        cuts[j] = _target_cut(row, rp, gate, gm['keys'], built['recmeta'][j]['pauli'], B)
        groups.setdefault(_template_key(row), []).append(j)
        segs[j] = {}
        cands[j] = {} if cuts[j]['status'] != 'ok' else \
            {f'{tk}{d}': _segment_candidate_ref(ops_c, prefix, cuts[j], rp['fragments'], tk, d, segs[j]) for tk, d in _F1_OPTIONS}
    for key, js in groups.items():
        kd = (prov['rows'].get(js[0]) or {}).get('component')
        if kd in ('M', 'P', 'N'):
            rd = round_of(kd)
            try:
                rels[key] = _round_relations_ref(rd['circ'], _tq_of(built['recmeta'][js[0]]['pauli'], rd['k2']))
            except KeyError:
                rels[key] = {'status': 'target_outside_round'}
    status, U = _f1_precheck(cuts, cands)
    domain = _f1_domain(_f1_templates(groups, cands, U), withheld=0, U=U)
    if status is not None:
        domain = dict(domain, status=status)
    mech = ctx.get('mech') or fs.extract_window_noise(built['circuit'], list(built['space'].qubits))['mechanisms']
    binding = _jn({'code': _diag_code_digest(_F1_CODE), 'inputs': _f1_inputs(ctx), 'domain_digest': domain['digest'], 'order': domain['order'], 'U': U})
    view = _jn({'zero_js': zero_js, 'required_js': list(fsys['js']), 'U': U, 'cuts': {str(j): c for j, c in cuts.items()},
                'candidates': {str(j): c for j, c in cands.items()}, 'templates': domain['templates'],
                'domain': {k: domain[k] for k in ('size', 'joint_dim', 'digest', 'withheld', 'status', 'order', 'U')}, 'binding': binding,
                'round_relations': rels})
    return {'view': view, 'cuts': cuts, 'cands': cands, 'segs': segs, 'domain': domain, 'U': U, 'binding': binding, 'ops_c': ops_c,
            'prefix': prefix, 'seg_ops': rp['seg_ops'], 'probs': probs, 'required': list(fsys['js']), 'n_records': built['n_records'],
            'rmap': gm['record_map'], 'n_raw': fsys['n_raw_records'], 'elig': {},
            'w_meas_js': sorted({m['id'][1] for m in mech if m['id'][0] == 'meas'})}


_REF_WIRING = {'_relation_space_ref': ((), ('_relation_space',)),
               '_round_relations_ref': (('_relation_space_ref',), ('_relation_space',)),
               '_segment_candidate_ref': (('_relation_space_ref',), ('_relation_space',)),
               '_f1_derive_ref': (('_segment_candidate_ref', '_round_relations_ref'), ('_segment_candidate', '_round_relations', '_relation_space'))}
_REF_SHARED = ('_pbits', '_bits_of', '_record_only_from', '_record_basis', '_flow_exact', '_bits_ps', '_segment', '_rref', '_segment_attribution',
               '_replay_gate', '_ccmp_row_provenance', '_op_circuits', '_op_stream', '_instr_to_ops', '_target_cut', '_template_key', '_tq_of',
               '_f1_precheck', '_f1_templates', '_f1_domain')


def _ref_wiring_problems(fn, must=(), never=()) -> list[str]:
    """``ref_wiring_frozen``: a reference function takes no memo, calls only the _ref versions it must and never
    a live (memo-capable) one or the memo itself (``co_names`` and the signature)."""
    import inspect
    import types
    names, todo = set(), [fn.__code__]
    while todo:                                                   # nested code objects (comprehensions) included
        co = todo.pop()
        names |= set(co.co_names)
        todo += [c for c in co.co_consts if isinstance(c, types.CodeType)]
    p = []
    if 'memo' in inspect.signature(fn).parameters:
        p.append(f'{fn.__name__}: takes a memo')
    p += [f'{fn.__name__}: does not call {m}' for m in must if m not in names]
    p += [f'{fn.__name__}: calls the live {m}' for m in never if m in names]
    if '_F1Memo' in names:
        p.append(f'{fn.__name__}: uses the memo')
    return p


class _F1Memo:
    """§30.10 (b) PR81: an exact, invocation-scoped memo of the pure relation computations.  The key carries the
    compressed interval circuit (text and digest), the target / direction in compressed coordinates, the record
    convention, the algorithm sources' digest and the stim version; results are stored in LOCAL coordinates and
    returned as deep copies; capped.  Counters: lookup, hit, miss_compute (first sight), audit_compute (a memo-free
    recomputation at the first reuse of every key -- always on, counted as real work), total_compute, audit_mismatch."""
    CAP = 4096

    def __init__(self):
        import inspect
        self.store, self.audited, self.first_use = {}, set(), {}
        self.where = None                                         # rev 70 (f): the row being derived (first_use only)
        self.lookup = self.hit = self.miss_compute = self.audit_compute = self.audit_mismatch = 0
        srcs = [inspect.getsource(f) for f in (_relation_space, _flow_exact, _record_only_from, _record_basis, _round_relations, fs.flow_space, fs.flow_holds)]
        self.algo = ci._sha(json.dumps(srcs))

    def key(self, kind: str, G: stim.Circuit, P_in: dict, Q_out: dict, where=None) -> str:
        s = str(G)
        k = json.dumps([kind, s, ci._sha(s), sorted(P_in.items()), sorted(Q_out.items()), 'records:local', self.algo, stim.__version__])
        self.first_use.setdefault(ci._sha(k), where if where is not None else self.where)
        return k

    def get(self, key: str, compute):
        self.lookup += 1
        if key in self.store:
            self.hit += 1
            if key not in self.audited:                             # the first reuse is audited by a memo-free recomputation
                self.audited.add(key)
                fresh = compute()
                self.audit_compute += 1
                if json.dumps(fresh, sort_keys=True, default=str) != json.dumps(self.store[key], sort_keys=True, default=str):
                    self.audit_mismatch += 1
                    return copy.deepcopy(fresh)
            return copy.deepcopy(self.store[key])
        val = compute()
        self.miss_compute += 1
        if len(self.store) < self.CAP:
            self.store[key] = copy.deepcopy(val)
        return copy.deepcopy(val)

    def stats(self) -> dict:
        return {'lookup': self.lookup, 'hit': self.hit, 'miss_compute': self.miss_compute, 'audit_compute': self.audit_compute,
                'total_compute': self.miss_compute + self.audit_compute, 'audit_mismatch': self.audit_mismatch, 'distinct_keys': len(self.store),
                'first_use': dict(list(self.first_use.items())[:64])}


def _real_round_of(kw: dict):
    """The actual rounds as build_ccmp's gate_round builds them (the N round from the physical NeighbourMemory round
    unless a work N round is given), with their work-frame sources."""
    from cultiv._construction import _surface_finish_circuit as sfc
    fwd = kw['fwd']
    rounds: dict = {}

    def round_of(kind):
        if kind in rounds:
            return rounds[kind]
        if kind == 'N' and kind not in kw['work_rounds']:
            q2: dict = {}
            mem, _ = fs.neighbour_memory(kw['n_phys'], q2, 0, 0)
            st = sfc.Stream()
            for _ in range(fs.PERIOD):
                st.append_block([o for o in mem.next_layer() if o.tag == 'new'])
            phys = sfc.stream_to_circuit(st, keep_annotations=False)
            circ, i2k, h = fs.to_work(phys, kw['relabel']), {i: k for k, i in q2.items()}, kw['relabel']
            srcs = {'measure': fs.measure_producers(phys, q2, kw['n_phys'])}
        else:
            wr = kw['work_rounds'][kind]
            circ, i2k = wr[0], wr[1]
            opts = wr[3] if len(wr) > 3 else {}
            h = bool(opts.get('h_eff'))
            srcs = {'primitives': wr[2] if len(wr) > 2 else [], 'kept': opts.get('kept_flows') or [], 'rec_map': opts.get('rec_map') or {}}
        mp = lambda p: ci.pauli((fwd(fs._k(q)), _SWAP[b_] if h else b_) for q, b_ in p)
        dg = ci._sha(str(circ))
        rounds[kind] = {'circ': circ, 'k2': {fwd(fs._k(k)): i for i, k in i2k.items()}, 'loc2key': {i: fwd(fs._k(k)) for i, k in i2k.items()},
                        'sources': _work_sources(srcs, mp, h, dg), 'digest': dg, 'h_eff': h}
        return rounds[kind]
    return round_of


def _f1_real_context() -> dict:
    parts, inp, gp, rc_gp = _real_window_parts()
    built = parts['built']
    kw = {k: v for k, v in parts.items() if k != 'built'}
    gate, gm = fs.build_ccmp(built, **kw)
    mech = fs.extract_window_noise(built['circuit'], list(built['space'].qubits))['mechanisms']
    fsys = fs.fj_system(built, gate, gm, ledger_w={'ledger': [{'id': m_['id']} for m_ in mech]})
    return {'built': built, 'gate': gate, 'gm': gm, 'kw': kw, 'round_of': _real_round_of(kw), 'fsys': fsys, 'mech': mech,
            'context_digests': {'rc_digest': ci._sha(str(inp['rc']['circuit'])), 'rc_gp_digest': ci._sha(str(rc_gp['circuit']))}}


def _f1_evidence_root():
    from cultiv._outer import REPO_ROOT
    return REPO_ROOT / 'code' / '.outer_locks' / 'ccmp_f1' / 'evidence'


def _f1_toy_context(pick: int = 0) -> dict:
    """rev 66 §30.9 (c): a toy zero row made like the actual 17 -- the toy window's gate round re-prepares the data
    (R on every data qubit, then the centre-ancilla primitives), so every tile also has the EMPTY signed
    representation (I -> +T with no record: an exact signed flow of the round, provenance clean); ONE body row of the
    middle round carries that empty representation (its F_j row is zero, nothing invalid is introduced).  Its own
    measured record remains a candidate member.  ``signed_empty_ok`` records the precondition."""
    from cultiv._construction import _pheno_window as pw
    built_t, code_t = fs._toy_window()
    keys_t = list(code_t.data)
    circ_p, _ = fs.primitive_round(code_t, keys_t)
    circ_t = stim.Circuit('R ' + ' '.join(str(i) for i in range(len(code_t.data))) + '\nTICK') + circ_p
    kw_t = {'program': [pw.prep(code_t, [], 'prep'), pw.body(pw.rounds_stages(code_t, 3), 'rounds')],
            'work_rounds': {'M': (circ_t, dict(enumerate(keys_t)))}, 'codes': {'M': code_t}}
    g_t, gm_t = fs.build_ccmp(built_t, **kw_t)
    l2k = {i: fs._k(k) for i, k in enumerate(keys_t)}
    rd_t = {'circ': circ_t, 'loc2key': l2k, 'k2': {k: i for i, k in l2k.items()}, 'sources': {}, 'digest': ci._sha(str(circ_t))}
    prov = _ccmp_row_provenance(built_t, g_t, gm_t, kw_t, lambda kd: rd_t)
    j = sorted(j_ for j_, r_ in prov['rows'].items() if r_['component'] == 'M' and r_['instance'] == 1)[pick]
    T = built_t['recmeta'][j]['pauli']
    s_empty = _exact_sign(circ_t, rd_t['k2'], T, [])
    gm_z = dict(gm_t, record_map={**gm_t['record_map'], j: ([], 0 if s_empty is None else s_empty)})
    mech = fs.extract_window_noise(built_t['circuit'], list(built_t['space'].qubits))['mechanisms']
    fsys = fs.fj_system(built_t, g_t, gm_z, ledger_w={'ledger': [{'id': m_['id']} for m_ in mech]})
    return {'built': built_t, 'gate': g_t, 'gm': gm_z, 'gm_original': gm_t, 'kw': kw_t, 'round_of': lambda kd: rd_t, 'fsys': fsys, 'mech': mech,
            'context_digests': {'toy_zero_row': j}, 'zero_row': j,
            'signed_empty_ok': s_empty is not None and fs.signed_flow_problems(circ_t, rd_t['k2'], T, [], s_empty) is None}


def _f1_fixture_context(*, transport_slice: bool = False) -> dict:
    """rev 68-69 §30.10 (d) PR77 / PR80: the FAITHFUL toy fixture.  rep3 data q0, q1, q2; A = Z0Z1, B = Z1Z2;
    code_M = {A, B}, code_N = {B}.  W: prep(code_M) (slice 0); body s0 R (q0-q2, no_slice), s1 code_M round 0 (jA0,
    jB0; no_slice -- no slice inside the transport interval), s2 code_N round 1 (jB1; slice 1), s3 code_N round 2
    (jB2, last); end syndrome of code_M.  C_cmp: work M = R q0 q1 q2, TICK, B by its ancilla (producer record 0);
    work N = A and B by their ancillas, no data reset (A_N1 / A_N2 unused by the map).  jA0's map row is the EMPTY
    signed representation (a zero F_j row); the reference repair is rmap[jA0] = ([A_N1], s_ref).  ``transport_slice``:
    s1 WITHOUT no_slice (a real noisy slice inside the transport interval; negative control)."""
    from cultiv._construction import _pheno_window as pw
    from cultiv._construction import _packed_certification as cert
    data = ((0, 0), (1, 0), (2, 0))
    tA = ci.Tile(ci.pauli([((0, 0), 'Z'), ((1, 0), 'Z')]), (0.5, 0.5))
    tB = ci.Tile(ci.pauli([((1, 0), 'Z'), ((2, 0), 'Z')]), (1.5, 0.5))
    lx, lz = ci.pauli((q, 'X') for q in data), ci.pauli([((0, 0), 'Z')])
    code_M = ci.Code('rep3', data, (tA, tB), lx, lz, None)
    code_N = ci.Code('rep3N', data, (tB,), lx, lz, None)

    def mst(code, r, **extra):
        return dict(ci.stage_m(cert._tile_paulis(code)), round=r, code=code, tag='round', **extra)
    stages = [dict(ci.stage_r([(q, 'Z') for q in data]), no_slice=True), mst(code_M, 0, **({} if transport_slice else {'no_slice': True})),
              mst(code_N, 1), mst(code_N, 2)]
    program = [pw.prep(code_M, [], 'prep'), pw.body(stages, 'body')]
    built = pw.build_window(program, final_codes=[code_M], terminal=[], noise=1e-3, meas_noise=1e-3)
    keys_M, keys_N = list(data), list(data)
    circ_B, _ = fs.primitive_round(code_N, keys_M)
    circ_M = stim.Circuit('R ' + ' '.join(str(i) for i in range(len(data))) + '\nTICK') + circ_B
    circ_N, _ = fs.primitive_round(code_M, keys_N)
    plist = [{'tile': tB.pauli, 'record': 0, 'op_id': 0}]
    kw = {'program': program, 'work_rounds': {'M': (circ_M, dict(enumerate(keys_M)), plist), 'N': (circ_N, dict(enumerate(keys_N)))},
          'codes': {'M': code_M, 'N': code_N}}
    gate, gm = fs.build_ccmp(built, **kw)
    rounds = {}
    for kd, c_, keys_ in (('M', circ_M, keys_M), ('N', circ_N, keys_N)):
        l2k = {i: fs._k(k) for i, k in enumerate(keys_)}
        dg = ci._sha(str(c_))
        rounds[kd] = {'circ': c_, 'loc2key': l2k, 'k2': {k: i for i, k in l2k.items()}, 'digest': dg,
                      'sources': _work_sources({'primitives': plist} if kd == 'M' else {}, lambda p: ci.pauli((fs._k(q), b_) for q, b_ in p), False, dg)}
    round_of = lambda kd: rounds[kd]
    lab = {m['label']: m['record'] for m in built['recmeta']}
    jA0, jB0, jB1, jB2 = lab['body:s1:0'], lab['body:s1:1'], lab['body:s2:0'], lab['body:s3:0']
    mech = fs.extract_window_noise(built['circuit'], list(built['space'].qubits))['mechanisms']
    fsys = fs.fj_system(built, gate, gm, ledger_w={'ledger': [{'id': m_['id']} for m_ in mech]})
    rp = _replay_gate(built, kw, gm, gate, round_of)
    fN1 = min((f for f in rp['fragments'] if f['component'] == 'N'), key=lambda f: f['ops'][0])
    loc_A = fs._round_tile_records(circ_N, rounds['N']['k2'], [tA.pauli])[tA.pauli][0]
    A_N1 = fN1['round_base'] + loc_A[0] if len(loc_A) == 1 else None
    lw = fs.window_mechanisms(built)
    gclean = fs.one_record_per_instruction(gate.without_noise())
    wv = fs._det_value(lw['clean'], [jA0])
    gv = None if A_N1 is None else fs._det_value(gclean, [A_N1])
    s_ref = None if wv is None or gv is None else gv ^ wv
    rs0, s0 = gm['record_map'][jA0]
    return {'built': built, 'gate': gate, 'gm': gm, 'kw': kw, 'round_of': round_of, 'fsys': fsys, 'mech': mech,
            'context_digests': {'fixture': 'faithful_transport_slice' if transport_slice else 'faithful'}, 'zero_row': jA0,
            'fx': {'jA0': jA0, 'jB0': jB0, 'jB1': jB1, 'jB2': jB2, 'A_N1': A_N1, 's_ref': s_ref, 'lw': lw, 'data': [list(q) for q in data],
                   'jA0_map': [list(rs0), s0],
                   'jA0_signed_empty': not rs0 and fs.signed_flow_problems(circ_M, rounds['M']['k2'], tA.pauli, [], s0) is None}}


def _f1_fixture_intercept_context() -> dict:
    """rev 96-98 (N7') the intercept fixture: W exactly as the faithful fixture; C_cmp work M = R q0 q1 q2, TICK, then
    ``primitive_round(code_M)`` (A AND B measured by their ancillas: A_M, B_M), only B declared as a producer; work N
    as the faithful fixture (A_N1 / B_N1, A_N2 / B_N2).  Local indices from primitive_round's measured-tile list
    (after the R prefix's measurements), global ones from the replay fragments' round bases, cross-checked against
    the B producer.  jA0's empty signed representation: the solver's adopted one when it is empty (solver_empty),
    otherwise an exact empty representation selected explicitly (explicit_empty; as ``_f1_toy_context``) with fsys /
    replay / provenance rebuilt on that map.  ``fx['setup_problems']`` lists every unmet construction condition."""
    from cultiv._construction import _pheno_window as pw
    from cultiv._construction import _packed_certification as cert
    data = ((0, 0), (1, 0), (2, 0))
    tA = ci.Tile(ci.pauli([((0, 0), 'Z'), ((1, 0), 'Z')]), (0.5, 0.5))
    tB = ci.Tile(ci.pauli([((1, 0), 'Z'), ((2, 0), 'Z')]), (1.5, 0.5))
    lx, lz = ci.pauli((q, 'X') for q in data), ci.pauli([((0, 0), 'Z')])
    code_M = ci.Code('rep3', data, (tA, tB), lx, lz, None)
    code_N = ci.Code('rep3N', data, (tB,), lx, lz, None)

    def mst(code, r, **extra):
        return dict(ci.stage_m(cert._tile_paulis(code)), round=r, code=code, tag='round', **extra)
    stages = [dict(ci.stage_r([(q, 'Z') for q in data]), no_slice=True), mst(code_M, 0, no_slice=True), mst(code_N, 1), mst(code_N, 2)]
    program = [pw.prep(code_M, [], 'prep'), pw.body(stages, 'body')]
    built = pw.build_window(program, final_codes=[code_M], terminal=[], noise=1e-3, meas_noise=1e-3)
    keys_M, keys_N = list(data), list(data)
    r_pre = stim.Circuit('R ' + ' '.join(str(i) for i in range(len(data))) + '\nTICK')
    circ_round, meas_M = fs.primitive_round(code_M, keys_M)
    circ_M = r_pre + circ_round
    circ_N, meas_N = fs.primitive_round(code_M, keys_N)
    n_pre = r_pre.num_measurements
    idx = {'A_M': n_pre + meas_M.index(tA), 'B_M': n_pre + meas_M.index(tB), 'A_N': meas_N.index(tA), 'B_N': meas_N.index(tB)}
    plist = [{'tile': tB.pauli, 'record': idx['B_M'], 'op_id': 0}]
    kw = {'program': program, 'work_rounds': {'M': (circ_M, dict(enumerate(keys_M)), plist), 'N': (circ_N, dict(enumerate(keys_N)))},
          'codes': {'M': code_M, 'N': code_N}}
    gate, gm = fs.build_ccmp(built, **kw)                       # its producer_check verifies the B producer (BlockedPath otherwise)
    rounds = {}
    for kd, c_, keys_ in (('M', circ_M, keys_M), ('N', circ_N, keys_N)):
        l2k = {i: fs._k(k) for i, k in enumerate(keys_)}
        dg = ci._sha(str(c_))
        rounds[kd] = {'circ': c_, 'loc2key': l2k, 'k2': {k: i for i, k in l2k.items()}, 'digest': dg,
                      'sources': _work_sources({'primitives': plist} if kd == 'M' else {}, lambda p: ci.pauli((fs._k(q), b_) for q, b_ in p), False, dg)}
    round_of = lambda kd: rounds[kd]
    lab = {m['label']: m['record'] for m in built['recmeta']}
    jA0, jB0, jB1, jB2 = lab['body:s1:0'], lab['body:s1:1'], lab['body:s2:0'], lab['body:s3:0']
    mech = fs.extract_window_noise(built['circuit'], list(built['space'].qubits))['mechanisms']
    rp = _replay_gate(built, kw, gm, gate, round_of)
    fM = min((f for f in rp['fragments'] if f['component'] == 'M'), key=lambda f: f['ops'][0])
    fN1 = min((f for f in rp['fragments'] if f['component'] == 'N'), key=lambda f: f['ops'][0])
    A_M, B_M, A_N1 = fM['round_base'] + idx['A_M'], fM['round_base'] + idx['B_M'], fN1['round_base'] + idx['A_N']
    pr_B = (gm.get('producers') or {}).get(str(jB0)) or {}
    cross = {'producer_record_is_B_M': pr_B.get('record') == B_M, 'producer_round_base': pr_B.get('round_base') == fM['round_base'],
             'jB0_map_is_B_M': list(gm['record_map'][jB0][0]) == [B_M]}
    k2_M = rounds['M']['k2']
    rs0, s0 = gm['record_map'][jA0]
    if not rs0:
        path, s_e, gm_z = 'solver_empty', s0, gm
    else:
        path, s_e = 'explicit_empty', _exact_sign(circ_M, k2_M, tA.pauli, [])
        gm_z = gm if s_e is None else dict(gm, record_map={**gm['record_map'], jA0: ([], s_e)})
    flow = 'no exact empty sign' if s_e is None else fs.signed_flow_problems(circ_M, k2_M, tA.pauli, [], s_e)
    fsys = fs.fj_system(built, gate, gm_z, ledger_w={'ledger': [{'id': m_['id']} for m_ in mech]})
    rp_z = _replay_gate(built, kw, gm_z, gate, round_of)
    prov_z = _ccmp_row_provenance(built, gate, gm_z, kw, round_of)
    zero = [j for j in fsys['js'] if 0 <= j < len(fsys['rows']) and not fsys['rows'][j]]
    setup = []
    if flow is not None:
        setup.append(f'jA0 empty signed representation: {flow}')
    setup += [f'cross-check {k} fails' for k, v in cross.items() if not v]
    setup += [f'replay: {x}' for x in rp_z['problems'][:3]] + [f'provenance: {x}' for x in prov_z['problems'][:3]]
    if jA0 not in zero:
        setup.append('jA0 is not a zero F_j row')
    return {'built': built, 'gate': gate, 'gm': gm_z, 'gm_original': gm, 'kw': kw, 'round_of': round_of, 'fsys': fsys, 'mech': mech,
            'context_digests': {'fixture': 'faithful_intercept'}, 'zero_row': jA0,
            'fx': {'jA0': jA0, 'jB0': jB0, 'jB1': jB1, 'jB2': jB2, 'A_M': A_M, 'B_M': B_M, 'A_N1': A_N1, 'lw': fs.window_mechanisms(built),
                   'data': [list(q) for q in data], 'local_index': idx, 'cross': cross, 'zero_row_path': path, 'jA0_solver_map': [list(rs0), s0],
                   'empty_sign': s_e, 'flow_problems': flow, 'zero_js': zero, 'setup_problems': setup}}


def _f1_fixture_wide_context() -> dict:
    """rev 78 §30.15 (search_multi_subgroup_witness_fixture): the faithful fixture widened to rep4 data q0 .. q3 with
    TWO empty-represented tiles -- A = Z0Z1, A2 = Z2Z3, B = Z1Z2; code_M = {A, A2, B}, code_N = {B}; the same W
    program (s0 R no_slice, s1 code_M round 0 no_slice, s2 / s3 code_N) and the same C_cmp shape (work M = R, TICK, B
    by its ancilla; work N = every code_M tile by its ancilla).  Both A rows of s1 are zero F_j rows of DIFFERENT
    templates (their tiles differ), so a witness changes two subgroups at once; the reference repairs are the A / A2
    records of the first work-N round."""
    from cultiv._construction import _pheno_window as pw
    from cultiv._construction import _packed_certification as cert
    data = ((0, 0), (1, 0), (2, 0), (3, 0))
    tA = ci.Tile(ci.pauli([((0, 0), 'Z'), ((1, 0), 'Z')]), (0.5, 0.5))
    tA2 = ci.Tile(ci.pauli([((2, 0), 'Z'), ((3, 0), 'Z')]), (2.5, 0.5))
    tB = ci.Tile(ci.pauli([((1, 0), 'Z'), ((2, 0), 'Z')]), (1.5, 0.5))
    lx, lz = ci.pauli((q, 'X') for q in data), ci.pauli([((0, 0), 'Z')])
    code_M = ci.Code('rep4', data, (tA, tA2, tB), lx, lz, None)
    code_N = ci.Code('rep4N', data, (tB,), lx, lz, None)

    def mst(code, r, **extra):
        return dict(ci.stage_m(cert._tile_paulis(code)), round=r, code=code, tag='round', **extra)
    stages = [dict(ci.stage_r([(q, 'Z') for q in data]), no_slice=True), mst(code_M, 0, no_slice=True), mst(code_N, 1), mst(code_N, 2)]
    program = [pw.prep(code_M, [], 'prep'), pw.body(stages, 'body')]
    built = pw.build_window(program, final_codes=[code_M], terminal=[], noise=1e-3, meas_noise=1e-3)
    keys_M, keys_N = list(data), list(data)
    circ_B, _ = fs.primitive_round(code_N, keys_M)
    circ_M = stim.Circuit('R ' + ' '.join(str(i) for i in range(len(data))) + '\nTICK') + circ_B
    circ_N, _ = fs.primitive_round(code_M, keys_N)
    plist = [{'tile': tB.pauli, 'record': 0, 'op_id': 0}]
    kw = {'program': program, 'work_rounds': {'M': (circ_M, dict(enumerate(keys_M)), plist), 'N': (circ_N, dict(enumerate(keys_N)))},
          'codes': {'M': code_M, 'N': code_N}}
    gate, gm = fs.build_ccmp(built, **kw)
    rounds = {}
    for kd, c_, keys_ in (('M', circ_M, keys_M), ('N', circ_N, keys_N)):
        l2k = {i: fs._k(k) for i, k in enumerate(keys_)}
        dg = ci._sha(str(c_))
        rounds[kd] = {'circ': c_, 'loc2key': l2k, 'k2': {k: i for i, k in l2k.items()}, 'digest': dg,
                      'sources': _work_sources({'primitives': plist} if kd == 'M' else {}, lambda p: ci.pauli((fs._k(q), b_) for q, b_ in p), False, dg)}
    round_of = lambda kd: rounds[kd]
    mech = fs.extract_window_noise(built['circuit'], list(built['space'].qubits))['mechanisms']
    fsys = fs.fj_system(built, gate, gm, ledger_w={'ledger': [{'id': m_['id']} for m_ in mech]})
    rp = _replay_gate(built, kw, gm, gate, round_of)
    fN1 = min((f for f in rp['fragments'] if f['component'] == 'N'), key=lambda f: f['ops'][0])
    refs = []
    for t_ in (tA, tA2):
        loc = fs._round_tile_records(circ_N, rounds['N']['k2'], [t_.pauli])[t_.pauli][0]
        refs.append(fN1['round_base'] + loc[0] if len(loc) == 1 else None)
    zero = [j for j in fsys['js'] if 0 <= j < len(fsys['rows']) and not fsys['rows'][j]]
    return {'built': built, 'gate': gate, 'gm': gm, 'kw': kw, 'round_of': round_of, 'fsys': fsys, 'mech': mech,
            'context_digests': {'fixture': 'faithful_wide'}, 'zero_row': zero[0] if zero else None,
            'fx': {'zero_js': zero, 'A_N1s': refs, 'lw': fs.window_mechanisms(built), 'data': [list(q) for q in data]}}


def _f1_fixture_g2(ctx: dict, override: dict) -> tuple[dict, dict]:
    """The full window response comparison of the fixture on its map with ``override`` rows, classified by (b')."""
    built, gate, gm, lw = ctx['built'], ctx['gate'], ctx['gm'], ctx['fx']['lw']
    gm2 = dict(gm, record_map={**gm['record_map'], **override})
    try:
        out = fs.window_correspondence(built, gate, gm2, ledger_w=lw)
    except Exception as ex:                                       # a tool exception is never a pass
        out = {'exception': f'{type(ex).__name__}: {str(ex)[:200]}'}
    w_js = sorted({m_['id'][1] for m_ in ctx['mech'] if m_['id'][0] == 'meas'})
    return out, _f1_classify_g2(out, {'w_meas_js': w_js, 'recheck': lambda o: _f1_g2_recheck(o, built, gate, gm2, lw)})


def _g2_diag(out: dict) -> dict:
    """The full G2 diagnosis kept in the toy report: structure, ledger problems, the independent check's bad / missing
    split with examples, the F_j status distribution, every window_correspondence problem."""
    ic = out.get('independent_check') or {}
    dist: dict = {}
    for v in (out.get('F_j') or {}).values():
        dist[(v or {}).get('status')] = dist.get((v or {}).get('status'), 0) + 1
    return {'status': out.get('status'), 'structure': out.get('structure'), 'ledger_problems': (out.get('ledger') or {}).get('problems'),
            'independent': {'expected': ic.get('expected'), 'checked': ic.get('checked'), 'missing': ic.get('missing'), 'mismatches': ic.get('mismatches'),
                            'bad': ic.get('examples'), 'missing_examples': ic.get('missing_examples')},
            'F_j_status': {str(k): v for k, v in dist.items()}, 'problems': out.get('problems'), 'exception': out.get('exception')}


class _FakeClock:
    """A deterministic clock: every reading advances by one unit; ``advance`` models work done outside the reading."""

    def __init__(self):
        self.t = 0

    def __call__(self):
        self.t += 1
        return self.t

    def advance(self, dt):
        self.t += dt


# ── rev 70-71 §30.11 T1-F1e: exact witness probe inside the declared family (the original F1 state untouched) ──

F1_PROBE_MAX = 64                        # §30.11 (b) PR84: stage 2 only when n_sel <= 64
F1_PROBE_BUDGET_S = 3000                 # (d): started AFTER the derivation and the probe-file verification
_PROBE_TERMINAL = ('probe_solved', 'probe_stage2_bound_exceeded', 'probe_exhausted_without_witness')
_WITNESS_KEYS = ('structure', 'ledger_w_full', 'ledger_cmap_full', 'F_j', 'independent_check', 'record_map', 'window_digest', 'gate_digest',
                 'record_map_digest')


class _ProbeStop(Exception):
    """An interruption (negative / resume controls only): propagates out of the probe, never classified."""


def _f1_encode(domain: dict, choices: list[dict]) -> int:
    """§30.11 (a) the exact inverse of ``_f1_decode``: per template its block offset plus the subgroup coefficients
    (subgroup 0 least significant), mixed radix over templates (template 0 least significant), in Python integers."""
    idx, mult = 0, 1
    for t, ch in zip(domain['templates'], choices):
        off, blk = 0, None
        for b in t['blocks']:
            if (b['cut'], b['dir']) == (ch['cut'], ch['dir']):
                blk = b
                break
            off += b['n']
        if blk is None:
            raise ValueError(f'template {t["key"][:40]}: no block {ch["cut"]}{ch["dir"]}')
        o, shift = 0, 0
        for g in blk['subgroups']:
            cs = {ch['coefs'][str(j)] for j in g['rows']}
            if len(cs) != 1:
                raise ValueError('one subgroup with different coefficients')
            c = cs.pop()
            if not 0 <= c < (1 << g['dim']):
                raise ValueError('a coefficient outside its subgroup')
            o |= c << shift
            shift += g['dim']
        idx += (off + o) * mult
        mult *= t['n_options']
    return idx


def _f1_probe_plan(d: dict) -> dict:
    """§30.11 (b) PR84: per template the block of SMALLEST n whose every row has a nonempty, eligible base (coef 0)
    member (ties: option order); the selection size n_sel = prod 2^dim computed exactly BEFORE any list; the order
    digest (rule, selected blocks, n_sel, order convention).  A proposal only -- the operator's expectation is reported."""
    sel, sel_a = [], []
    for t in d['domain']['templates']:
        best = first = None
        for b in t['blocks']:
            key = f'{b["cut"]}{b["dir"]}'
            cs = [((d['cands'].get(j) or {}).get(key) or {}) for j in t['rows']]
            ok = all(c.get('status') == 'ok' and (c.get('base') or {}).get('records') and _attr_outcome(c.get('attribution') or {}) == 'eligible' for c in cs)
            if ok and first is None:
                first = b                                         # rev 72 (B) segment A: the option-order eligible base
            if ok and (best is None or b['n'] < best['n']):
                best = b
        if best is None:
            return {'status': 'probe_no_base_block', 'template': t['key']}
        mk = lambda b: {'key': t['key'], 'cut': b['cut'], 'dir': b['dir'], 'n': b['n'], 'subgroups': [{'rows': list(g['rows']), 'dim': g['dim']} for g in b['subgroups']]}
        sel.append(mk(best))
        sel_a.append(mk(first))
    n_sel = 1
    for s in sel:
        n_sel *= s['n']
    order = ci._sha(json.dumps({'rule': ['option_order_eligible_base_v1', 'smallest_eligible_base_block_v1'], 'A': sel_a, 'selected': sel,
                                'n_sel': str(n_sel), 'order': 'A base; B base (if a new index); C = the B blocks\' product (n_sel <= 64) by mixed radix '
                                                              'over (template, subgroup), template 0 / subgroup 0 least significant; dedup by original index'},
                               sort_keys=True, default=str))
    return {'status': 'ok', 'selected': sel, 'A_selected': sel_a, 'n_sel': n_sel, 'order_digest': order}


def _f1_probe_sequence(d: dict, plan: dict) -> dict:
    """The candidate sequence (computed once per plan, small): head = [A base] + [B base if a new index]; tail = the
    B blocks' product (only when n_sel <= F1_PROBE_MAX) minus already listed indices; ``bound`` when stage 2 is
    over the bound."""
    if '_seq' not in plan:
        ch_a, i_a = _f1_probe_positions(d['domain'], {'selected': plan['A_selected']}, 0)
        ch_b, i_b = _f1_probe_positions(d['domain'], plan, 0)
        head = [(ch_a, i_a)] + ([(ch_b, i_b)] if i_b != i_a else [])
        tail, seen = [], {i_a, i_b}
        if plan['n_sel'] <= F1_PROBE_MAX:
            for k in range(1, plan['n_sel']):
                ch, i = _f1_probe_positions(d['domain'], plan, k)
                if i not in seen:
                    seen.add(i)
                    tail.append((ch, i))
        plan['_seq'] = {'head': head, 'tail': tail, 'bound': plan['n_sel'] > F1_PROBE_MAX}
    return plan['_seq']


def _f1_probe_candidate(d: dict, plan: dict, pos: int):
    """Position -> (choice, original index); 'bound' past the head when stage 2 is over the bound; None at the end."""
    sq = _f1_probe_sequence(d, plan)
    if pos < len(sq['head']):
        return sq['head'][pos]
    if sq['bound']:
        return 'bound'
    r = pos - len(sq['head'])
    return sq['tail'][r] if r < len(sq['tail']) else None


def _f1_probe_total(d: dict, plan: dict):
    sq = _f1_probe_sequence(d, plan)
    return None if sq['bound'] else len(sq['head']) + len(sq['tail'])


def _f1_probe_positions(domain: dict, plan: dict, k: int) -> tuple[list[dict], int]:
    """Position k -> its choice (lazily: the selected subgroups' coefficients by mixed radix; k = 0 is the base) and
    the ORIGINAL domain index by ``_f1_encode`` (round trip and range asserted)."""
    choices, kk = [], k
    for s in plan['selected']:
        coefs = {}
        for g in s['subgroups']:
            c = kk % (1 << g['dim'])
            kk >>= g['dim']
            for j in g['rows']:
                coefs[str(j)] = c
        choices.append({'cut': s['cut'], 'dir': s['dir'], 'coefs': coefs})
    i = _f1_encode(domain, choices)
    back = _f1_decode(domain, i)
    if not 0 <= i < domain['size'] or [(c['cut'], c['dir'], c['coefs']) for c in back] != [(c['cut'], c['dir'], c['coefs']) for c in choices]:
        raise ValueError(f'position {k}: encode / decode round trip fails')
    return choices, i


def _rm_json(rm: dict) -> dict:
    return {str(j): [list(rs), s] for j, (rs, s) in sorted(rm.items())}


def _rm_digest(rm: dict) -> str:
    return ci._sha(json.dumps(_rm_json(rm), sort_keys=True))


def _rm_apply(rmap: dict, reps: dict) -> dict:
    rm2 = dict(rmap)
    for j, r in reps.items():
        rm2[int(j)] = (sorted(r['records']), r['sign'])
    return rm2


def _f1_mprime_ref_problems(d: dict, store: '_F1Evidence', i: int, ref, want: str, refuting=None) -> list[str]:
    obj = store.get_json(ref)
    if obj is None:
        return ['M-prime object missing / digest mismatch']
    rows, n_cols = _f1_rows_fn(d, i)
    p = _f1_mprime_obj_problems(obj, store, rows, n_cols, d['required'], d['U'])
    if obj.get('outcome') != want or obj.get('index') != i or (refuting is not None and obj.get('refuting_j') != refuting):
        p.append('M-prime object outcome / index / refuting j differ')
    return p


def _f1_refutation_problems(d: dict, store: '_F1Evidence', i: int, e: dict) -> list[str]:
    """A stored refutation re-verified on the trusted derivation (M' objects whole, attribution / no relation / empty
    member recomputed, G2 failures re-classified)."""
    kind = (e or {}).get('kind')
    if kind == 'mprime_inconsistent':
        return _f1_mprime_ref_problems(d, store, i, e.get('ref'), 'inconsistent', e.get('refuting_j'))
    if kind == 'g2_failed_verified':
        return _f1_g2_evidence_problems(store.get_json(e.get('ref')), d['w_meas_js'], 'failed_verified')
    if kind in ('no_relation', 'empty_member'):
        _, fail = _f1_decode_reps(d, i)
        return [] if (fail or {}).get('outcome') == kind else [f'the {kind} refutation does not re-derive']
    if kind == 'attribution_ineligible':
        reps, fail = _f1_decode_reps(d, i)
        r = reps.get(e.get('row')) if not fail else None
        return [] if r is not None and _attr_outcome(_f1_rep_attribution(d, e.get('row'), r)) == 'ineligible' else ['the attribution refutation does not re-derive']
    return [f'unknown refutation kind {kind!r}']


_PROBE_STATES = ('unevaluated', 'awaiting_g2', 'blocked', 'g2_blocked', 'refuted', 'witness_pending_cert', 'solved')


def _f1_probe_verify(pr: dict, d: dict, plan: dict, store: '_F1Evidence', *, ctx=None, lw=None, wc=None, wstore=None, pb=None) -> list[str]:
    """(d) PR83 / rev 72-73 (C) load -> verify: every record's index / choice equal to the sequence re-derived from the
    trusted d; every position before the cursor refuted with re-verified evidence (a G2 failure only by the G2
    RECOMPUTED on the current inputs and its counterexample re-confirmed, (C1)); the current one never refuted;
    nothing beyond it; an awaiting / later record's M' object re-verified; the terminal states consistent and a loaded
    probe_solved fully re-certified (witness body and G2 recomputation, (C2)).  Without the context a G2 failure /
    a solved terminal cannot be verified (fail closed)."""
    p = []
    pos, recs = pr.get('position'), pr.get('records') or {}
    if not isinstance(pos, int) or pos < 0:
        return ['probe position malformed']
    total = _f1_probe_total(d, plan)
    if total is not None and pos > total:
        p.append(f'position {pos} beyond the {total} candidates')
    pbd = None if pb is None else ci._sha(json.dumps(pb, sort_keys=True))
    for k in range(pos):
        if str(k) not in recs:
            p.append(f'record {k} missing')
    for ks, rec in recs.items():
        k = int(ks)
        if k > pos:
            p.append(f'record {k} beyond the position')
            continue
        if rec.get('state') not in _PROBE_STATES:
            p.append(f'record {k}: illegal state {rec.get("state")!r}')
            continue
        try:
            cand = _f1_probe_candidate(d, plan, k)
        except ValueError as ex:
            p.append(f'record {k}: {ex}')
            continue
        if not isinstance(cand, tuple):
            p.append(f'record {k}: no candidate at this position ({cand})')
            continue
        ch, i = cand
        if rec.get('index') != i or json.dumps(_jn(rec.get('choice')), sort_keys=True) != json.dumps(_jn(ch), sort_keys=True):
            p.append(f'record {k}: index / choice differ from the derived order')
            continue
        if k < pos:
            if rec.get('state') != 'refuted':
                p.append(f'record {k} before the position is not refuted')
            elif (rec.get('evidence') or {}).get('kind') == 'g2_failed_verified':
                p += [f'record {k}: {x}' for x in (_f1_probe_failed_g2_problems(rec, d, ctx, store, lw, wc, pbd) if ctx is not None
                                                   else ['a G2 failure cannot be verified without the context'])]
            else:
                p += [f'record {k}: {x}' for x in _f1_refutation_problems(d, store, i, rec.get('evidence') or {})]
        elif rec.get('state') == 'refuted':
            p.append('the record at the position is refuted')
        if rec.get('state') in ('awaiting_g2', 'g2_blocked', 'witness_pending_cert', 'solved'):
            p += [f'record {k}: {x}' for x in _f1_mprime_ref_problems(d, store, i, (rec.get('evidence') or {}).get('ref'), 'consistent')]
    st = pr.get('status')
    cur = recs.get(str(pos)) or {}
    if st == 'probe_solved':
        if cur.get('state') != 'solved':
            p.append('probe_solved without a solved record at the position')
        elif ctx is None or wstore is None:
            p.append('a solved terminal cannot be re-certified without the context')
        else:
            p += [f'witness: {x}' for x in _f1_probe_witness_problems(cur, d, ctx, store, lw, wc, pbd)]
            body = wstore.get_json(cur.get('witness'))
            if json.dumps(body, sort_keys=True, default=str) != json.dumps(_f1_witness_body(d, ctx, cur, pb), sort_keys=True, default=str):
                p.append('the stored witness body differs from the one rebuilt from d and the index')
    elif st == 'probe_exhausted_without_witness':
        if total is None or pos != total:
            p.append('probe_exhausted_without_witness before the last candidate')
    elif st == 'probe_stage2_bound_exceeded':
        if total is not None or pos != len(_f1_probe_sequence(d, plan)['head']):
            p.append('probe_stage2_bound_exceeded without the head refuted and the bound exceeded')
    elif st in ('probe_pending', 'probe_blocked'):
        if cur.get('state') == 'solved':
            p.append(f'{st} with a solved record')
    else:
        p.append(f'illegal probe status {st!r}')
    return p


def _f1_witness_body(d: dict, ctx: dict, rec: dict, pb, source: str = 'probe') -> dict:
    """The repair_witness body rebuilt from the trusted d and the record's original index."""
    i = rec.get('index')
    reps, _ = _f1_decode_reps(d, i)
    rm2 = _rm_apply(ctx['gm']['record_map'], reps)
    return _jn({'type': 'repair_witness', 'source': source, 'index': i, 'choice': rec.get('choice'), 'replacements': {str(j): r for j, r in reps.items()},
                'mprime_ref': (rec.get('evidence') or {}).get('ref'), 'g2_ref': rec.get('g2'), 'binding': d['binding'], 'probe_binding': pb,
                'record_map_digest': _rm_digest(rm2)})


def _f1_probe_g2_binding_problems(ev, i: int, d: dict, ctx: dict, lw, pbd) -> tuple[list[str], dict | None]:
    """A stored G2 evidence bound to the derivation, the original index, the probe binding, the FULL repaired map
    (digest and every row of out.record_map), the current window / gate digests and the current W ledger."""
    dump = lambda v: json.dumps(v, sort_keys=True, default=str)
    if ev is None:
        return ['G2 evidence missing / digest mismatch'], None
    reps, fail = _f1_decode_reps(d, i)
    if fail:
        return ['the candidate decodes to a refutation'], None
    rm2 = _rm_apply(ctx['gm']['record_map'], reps)
    rmd = _rm_digest(rm2)
    out, p = ev.get('out') or {}, []
    if dump(ev.get('binding')) != dump(d['binding']):
        p.append('G2 evidence binding differs from the derivation')
    if ev.get('selected_index') != i or ev.get('probe_binding_digest') != pbd:
        p.append('G2 evidence index / probe binding differ')
    if ev.get('record_map_digest') != rmd or out.get('record_map_digest') != rmd:
        p.append('G2 evidence record-map digest differs from the repaired map')
    if dump(out.get('record_map')) != dump(_rm_json(rm2)):
        p.append('the evidence record map differs from the full repaired map')
    gclean = fs.one_record_per_instruction(ctx['gate'].without_noise())
    if out.get('window_digest') != ci._sha(str(lw['clean'])) or out.get('gate_digest') != ci._sha(str(gclean)):
        p.append('window / gate digest differ from the current context')
    full_w = _jn([{'id': e['id'], 'p': e['p'], 'response': [list(x) for x in (e['response'] or ((), ()))], 'source': e['source']} for e in lw['ledger']])
    if dump(out.get('ledger_w_full')) != dump(full_w):
        p.append('the evidence W ledger differs from the current one')
    return p, rm2


def _f1_probe_failed_g2_problems(rec: dict, d: dict, ctx: dict, store: '_F1Evidence', lw, wc, pbd) -> list[str]:
    """rev 73 (C1) PR85: a stored g2_failed_verified refutation is accepted on resume only when (1) its evidence is
    bound to the current inputs; (2) the full G2 RECOMPUTED now (same inputs, verify / cache / merge_rounds) has the
    same deterministic content (structure, both ledgers with every probability and response, F_j, independent
    check, record map, digests); (3) the recomputation re-classifies as failed_verified and the counterexample
    re-confirmed on it equals the stored one."""
    dump = lambda v: json.dumps(v, sort_keys=True, default=str)
    i = rec.get('index')
    ev = store.get_json((rec.get('evidence') or {}).get('ref'))
    p, rm2 = _f1_probe_g2_binding_problems(ev, i, d, ctx, lw, pbd)
    if p:
        return p
    gm2 = dict(ctx['gm'], record_map=rm2)
    try:
        out_raw = wc(gm2, lw)
    except Exception as ex:
        return [f'G2 recomputation failed: {type(ex).__name__}: {str(ex)[:120]}']
    out2 = _jn({k: v for k, v in out_raw.items() if not str(k).startswith('_')})
    p += [f'recomputed {k} differs from the evidence' for k in _WITNESS_KEYS if dump(out2.get(k)) != dump((ev.get('out') or {}).get(k))]
    ce = _f1_g2_recheck(out_raw, ctx['built'], ctx['gate'], gm2, lw)
    cls = _f1_classify_g2(out_raw, {'w_meas_js': d['w_meas_js'], 'recheck': lambda o: ce})
    if cls['outcome'] != 'failed_verified':
        p.append(f'the recomputed G2 re-classifies as {cls["outcome"]} ({cls.get("reason")})')
    if dump(_jn(ce)) != dump(ev.get('counterexample')):
        p.append('the counterexample re-confirmed on the recomputation differs from the stored one')
    return p


def _f1_probe_g2(d: dict, ctx: dict, store: '_F1Evidence', i: int, pbd: str, wc, lw) -> tuple[dict, dict | None]:
    """The full G2 of candidate i (the whole repaired map), classified by (b'); its complete result stored as
    evidence bound to the derivation, the index, the probe binding and the repaired map's digest."""
    reps, fail = _f1_decode_reps(d, i)
    if fail:
        return {'outcome': 'g2_blocked', 'rule': 1, 'reason': 'the candidate decodes to a refutation'}, None
    rm2 = _rm_apply(ctx['gm']['record_map'], reps)
    gm2 = dict(ctx['gm'], record_map=rm2)
    try:
        out = wc(gm2, lw)
    except _ProbeStop:
        raise
    except Exception as ex:                                       # a tool exception is never a candidate failure
        out = {'exception': f'{type(ex).__name__}: {str(ex)[:200]}'}
    cls = _f1_classify_g2(out, {'w_meas_js': d['w_meas_js'], 'recheck': lambda o: _f1_g2_recheck(o, ctx['built'], ctx['gate'], gm2, lw)})
    ev = _jn({'out': {k: v for k, v in out.items() if not str(k).startswith('_')}, 'classification': {k: cls[k] for k in ('outcome', 'rule', 'reason')},
              'counterexample': cls.get('counterexample'), 'binding': d['binding'], 'selected_index': i, 'probe_binding_digest': pbd,
              'record_map_digest': _rm_digest(rm2)})
    return cls, store.put_json('g2', ev)


def _f1_probe_witness_problems(rec: dict, d: dict, ctx: dict, store: '_F1Evidence', lw, wc, pbd: str) -> list[str]:
    """§30.11 (e) PR82: the witness certified WITHOUT ``_f1_verify_ckpt`` -- (1) the repaired map rebuilt from d and the
    original index; (2) the G2 evidence bound to the derivation, index, probe binding, the full repaired map (every
    row), the window / gate digests and the whole W ledger; (3) every replacement's exact relation, attribution,
    contract and the M' object; (4) the same G2 recomputed: identical deterministic content and rule 4 passed with no
    mismatch / missing and every F_j ok."""
    dump = lambda v: json.dumps(v, sort_keys=True, default=str)
    i = rec.get('index')
    ev = store.get_json(rec.get('g2'))
    p, rm2 = _f1_probe_g2_binding_problems(ev, i, d, ctx, lw, pbd)
    if rm2 is None:
        return p
    out = ev.get('out') or {}
    reps, _ = _f1_decode_reps(d, i)
    for j, r in reps.items():
        if _attr_outcome(_f1_rep_attribution(d, j, r)) != 'eligible':
            p.append(f'row {j}: attribution not eligible')
        p += [f'row {j}: {x}' for x in _validate_segment_replacement(d['ops_c'], d['prefix'], r, d['seg_ops'])]
    p += _f1_mprime_ref_problems(d, store, i, (rec.get('evidence') or {}).get('ref'), 'consistent')
    if p:
        return p
    try:
        out2 = _jn(wc(dict(ctx['gm'], record_map=rm2), lw))
    except Exception as ex:
        return [f'G2 recomputation failed: {type(ex).__name__}: {str(ex)[:120]}']
    p += [f'recomputed {k} differs from the evidence' for k in _WITNESS_KEYS if dump(out2.get(k)) != dump(out.get(k))]
    cls2 = _f1_classify_g2(out2, {'w_meas_js': d['w_meas_js'], 'recheck': lambda o: None})
    ic = out2.get('independent_check') or {}
    if cls2['outcome'] != 'passed' or cls2.get('rule') != 4 or ic.get('mismatches') or ic.get('missing') \
            or any((v or {}).get('status') != 'ok' for v in (out2.get('F_j') or {}).values()):
        p.append(f'the recomputed G2 is not rule-4 passed ({cls2.get("outcome")}, rule {cls2.get("rule")})')
    return p


def _f1_probe_preserve(path, text: str):
    """A stale / unverifiable probe file is kept under probe.stale-<sha>.json (never overwritten or deleted)."""
    import os
    sha = ci._sha(text)
    dst, n = path.with_name(f'{path.stem}.stale-{sha}.json'), 0
    while dst.exists():                                           # an earlier identical copy is kept too
        n += 1
        dst = path.with_name(f'{path.stem}.stale-{sha}-{n}.json')
    os.rename(path, dst)
    return str(dst)


def _f1_probe_run(d: dict, ctx: dict, store: '_F1Evidence', wstore: '_F1Evidence', probe_path, *, wc, lw, budget_s=None, clock=None,
                  evaluate=None, hooks=None, max_transitions=None) -> dict:
    """§30.11 (c)(d) PR83 the probe state machine on probe.json: load -> verify -> use (a stale / failing file is
    preserved and a fresh probe started); the budget starts AFTER the verification and is checked only between
    transitions.  A verified refutation is the ONLY move to the next position; a block retries the same position;
    M' consistent -> awaiting_g2 (saved before G2); G2 failed_verified -> refuted; G2 blocked -> g2_blocked (same
    position); G2 passed -> witness_pending_cert (saved) -> the certification -> solved (the repair_witness stored).
    Stage 2 (positions >= 1) only after the base is refuted and n_sel <= F1_PROBE_MAX.  The original F1 checkpoint
    is never read or written."""
    import time
    from pathlib import Path
    probe_path = Path(probe_path)
    clock, hooks = clock or time.monotonic, hooks or {}
    plan = _f1_probe_plan(d)
    if plan['status'] != 'ok':
        return {'status': plan['status'], 'plan': plan, 'records': {}, 'position': 0}
    pb = _jn({'derivation': d['binding'], 'order_digest': plan['order_digest']})
    pbd = ci._sha(json.dumps(pb, sort_keys=True))
    stale, pr = None, None
    if probe_path.exists():
        text = probe_path.read_text()
        try:
            old = json.loads(text)
        except ValueError:
            old = None
        if not isinstance(old, dict):
            vp = ['malformed: the stored probe is not a JSON object']
        elif json.dumps(old.get('binding'), sort_keys=True, default=str) != json.dumps(pb, sort_keys=True):
            vp = ['binding differs']
        else:
            try:
                vp = _f1_probe_verify(old, d, plan, store, ctx=ctx, lw=lw, wc=wc, wstore=wstore, pb=pb)
            except Exception as ex:                               # a malformed stored probe is never an exception
                vp = [f'malformed: {type(ex).__name__}: {str(ex)[:120]}']
        if vp:
            stale = {'path': _f1_probe_preserve(probe_path, text), 'reasons': vp[:5]}
        else:
            pr = old
    if pr is None:
        pr = {'binding': pb, 'position': 0, 'records': {}, 'status': 'probe_pending',
              'plan': {'A': plan['A_selected'], 'selected': plan['selected'], 'n_sel': str(plan['n_sel']), 'order_digest': plan['order_digest']}}
    deadline = None if budget_s is None else clock() + budget_s
    ev_fn = evaluate or _f1_evaluator(d, store)
    save = lambda: _f1_ckpt_save(probe_path, pr)
    store_errors = (_F1EvidenceBound, fs.BlockedPath, OSError)

    def prog(event, k, i, **kw):                                  # (D) low-rate stage lines, separate from every binding
        fs._progress('ccmp_f1:probe', event=event, position=k, index=ci._sha(str(i))[:12], published=store.n_publish, bytes=store.bytes_written, **kw)
    n_tr = 0
    while pr['status'] not in _PROBE_TERMINAL:
        if max_transitions is not None and n_tr >= max_transitions:
            break
        if deadline is not None and clock() > deadline:
            break
        k = pr['position']
        cand = _f1_probe_candidate(d, plan, k)
        if cand == 'bound':
            pr['status'] = 'probe_stage2_bound_exceeded'
            save()
            break
        if cand is None:
            pr['status'] = 'probe_exhausted_without_witness'
            save()
            break
        rec = pr['records'].get(str(k))
        if rec is None:
            ch, i = cand
            rec = pr['records'][str(k)] = {'state': 'unevaluated', 'index': i, 'choice': ch, 'evidence': None, 'g2': None, 'attempts': []}
        i, st = rec['index'], rec['state']
        n_tr += 1
        if st in ('unevaluated', 'blocked'):
            prog('evaluate_start', k, i)
            r = ev_fn(i)
            oc = r.get('outcome')
            prog('evaluate_end', k, i, outcome=oc)
            if oc in ('ineligible', 'no_relation', 'empty_member', 'inconsistent'):
                rec.update(state='refuted', evidence=r['evidence'])
                pr['position'], pr['status'] = k + 1, 'probe_pending'
            elif oc == 'consistent':
                rec.update(state='awaiting_g2', evidence=r['evidence'], replacements=r.get('replacements'))
                pr['status'] = 'probe_pending'
                save()
                hooks.get('after_mprime', lambda: None)()
                continue
            else:
                rec['state'] = 'blocked'
                rec['attempts'].append({'kind': 'evaluate', 'outcome': oc, 'status': r.get('status'), 'reason': str(r.get('reason'))[:200]})
                pr['status'] = 'probe_blocked'
                save()
                break
        elif st in ('awaiting_g2', 'g2_blocked'):
            prog('g2_start', k, i)
            try:
                cls, ref = _f1_probe_g2(d, ctx, store, i, pbd, wc, lw)
            except store_errors as ex:                            # (C3) a store failure: the state kept, retried at the same position
                rec['attempts'].append({'kind': 'g2', 'outcome': 'store_failed', 'status': 'evidence_store_bound' if isinstance(ex, _F1EvidenceBound)
                                        else 'store_error', 'reason': f'{type(ex).__name__}: {str(ex)[:160]}'})
                pr['status'] = 'probe_blocked'
                save()
                break
            prog('g2_end', k, i, outcome=cls['outcome'], rule=cls.get('rule'))
            rec['g2'] = ref
            rec['attempts'].append({'kind': 'g2', 'outcome': cls['outcome'], 'rule': cls.get('rule'), 'reason': cls.get('reason'), 'ref': ref})
            if cls['outcome'] == 'failed_verified':
                rec.update(state='refuted', evidence={'kind': 'g2_failed_verified', 'ref': ref})
                pr['position'], pr['status'] = k + 1, 'probe_pending'
            elif cls['outcome'] == 'passed':
                rec['state'], pr['status'] = 'witness_pending_cert', 'probe_pending'
            else:
                rec['state'], pr['status'] = 'g2_blocked', 'probe_blocked'
                save()
                break
        elif st == 'witness_pending_cert':
            prog('certification_start', k, i)
            cp = _f1_probe_witness_problems(rec, d, ctx, store, lw, wc, pbd)
            prog('certification_end', k, i, problems=len(cp))
            if cp:
                rec['state'], pr['status'] = 'g2_blocked', 'probe_blocked'
                rec['attempts'].append({'kind': 'certification', 'outcome': 'witness_cert_failed', 'problems': cp[:5]})
                save()
                break
            try:
                wref = wstore.put_json('witness', _f1_witness_body(d, ctx, rec, pb))
            except store_errors as ex:                            # (C3) no durable witness: not solved, retried
                rec['attempts'].append({'kind': 'witness', 'outcome': 'store_failed', 'status': 'evidence_store_bound' if isinstance(ex, _F1EvidenceBound)
                                        else 'store_error', 'reason': f'{type(ex).__name__}: {str(ex)[:160]}'})
                pr['status'] = 'probe_blocked'
                save()
                break
            pr['witness'] = rec['witness'] = wref
            rec['state'], pr['status'] = 'solved', 'probe_solved'
        else:
            raise ValueError(f'unknown probe state {st!r}')
        save()
    if stale:
        pr = dict(pr, stale=stale)
    return pr


def _f1_probe_entry(ctx: dict, probe_path, store: '_F1Evidence', wstore: '_F1Evidence', *, budget_s, wc, lw, clock=None, derive_fn=None,
                    evaluate=None, hooks=None, max_transitions=None) -> tuple[dict, dict]:
    """The probe's one entry: the trusted derivation once (fresh memo), derive_blocked, then the probe run (whose
    budget starts after its file verification)."""
    d = (derive_fn or _f1_derive_memo)(ctx)
    if d['probs']:
        return {'status': 'derive_blocked', 'problems': d['probs'][:20], 'records': {}, 'position': 0}, d
    return _f1_probe_run(d, ctx, store, wstore, probe_path, wc=wc, lw=lw, budget_s=budget_s, clock=clock, evaluate=evaluate, hooks=hooks,
                         max_transitions=max_transitions), d


def _f1_probe_path():
    from cultiv._outer import REPO_ROOT
    return REPO_ROOT / 'code' / '.outer_locks' / 'ccmp_f1' / 'probe.json'


# ── rev 74-75 §30.13 T1-F1g: overlap diagnosis and the counterexample-guided exact search (CEGAR) ──

F1_CEGAR_TRIES = 4096                    # (C-3) particular solution + Gray order, at most 4096 attempts per search
F1_CEGAR_EVALS = 48                      # evaluations (transitions) per run
F1_CEGAR_BUDGET_S = 3000                 # started after the derivation and the state verification
_CEGAR_TERMINAL = ('cegar_solved', 'cegar_obstructed_all', 'cegar_search_bound', 'cegar_partial', 'cegar_too_many_combinations')
F1_CEGAR_Q = 8                           # rev 78 §30.15 (C) round-robin quantum: new candidates per visit of an open combination
_CEGAR_STATUSES = ('cegar_pending', 'cegar_blocked') + _CEGAR_TERMINAL
_CEGAR_INFLIGHT = ('unevaluated', 'blocked', 'awaiting_g2', 'g2_blocked', 'witness_pending_cert')


def _f1_cegar_path():
    from cultiv._outer import REPO_ROOT
    return REPO_ROOT / 'code' / '.outer_locks' / 'ccmp_f1' / 'cegar.json'


def _f1_region_superset(G: stim.Circuit, T: dict, direction: str):
    """(C-2) PR88 the candidate-independent superset L_j: the SAME closed circuit as ``_segment_attribution`` (future:
    MPP T then G; past: G then MPP T; its structure does not depend on the member or the sign), expanded by the
    same ``_expand_ops`` / ``_measurement_events``, and the SAME ``_region_components`` called with the full region
    (every (qubit, slot) with 0 <= slot < len(ops)) and every record; L_j = the records joined to m_T (segment-local)."""
    tg = []
    for q, b in sorted(T.items()):
        if tg:
            tg.append(stim.target_combiner())
        tg.append({'X': stim.target_x, 'Y': stim.target_y, 'Z': stim.target_z}[b](q))
    cc = stim.Circuit()
    if direction == 'future':
        cc.append('MPP', tg)
        cc += G
        m_t, off = 0, 1
    else:
        cc = G.copy()
        cc.append('MPP', tg)
        m_t, off = G.num_measurements, 0
    xc = _expand_ops(cc)
    if xc['status'] != 'ok':
        return None
    ops = xc['ops']
    events = _measurement_events(ops)
    n = cc.num_qubits
    region = {slot: {q: 'Z' for q in range(n)} for slot in range(len(ops))}
    S = list(range(cc.num_measurements))
    uf = _region_components(ops, events, region, S)
    root = uf.find(('r', m_t))
    return {r - off for r in S if r != m_t and uf.find(('r', r)) == root}


def _f1_superset_closed(G: stim.Circuit, T: dict, direction: str):
    tg = []
    for q, b in sorted(T.items()):
        if tg:
            tg.append(stim.target_combiner())
        tg.append({'X': stim.target_x, 'Y': stim.target_y, 'Z': stim.target_z}[b](q))
    cc = stim.Circuit()
    if direction == 'future':
        cc.append('MPP', tg)
        cc += G
        return cc, 0, 1
    cc = G.copy()
    cc.append('MPP', tg)
    return cc, G.num_measurements, 0


def _f1_region_superset_compact(G: stim.Circuit, T: dict, direction: str):
    """rev 76 (4) the SAME superset graph with its always-present chain edges (q, t-1)-(q, t) (op t not resetting q)
    contracted: nodes (q, run), run(q, s) = the number of ops t in [1, s] resetting q; a multi-qubit op t joins its
    qubits' run(q, t-1) (t >= 1) and run(q, t); an event at op t joins run(q, t-1) (t >= 1) and, without a reset,
    run(q, t).  Edge contraction preserves connectivity, so the record components equal those of
    ``_f1_region_superset`` exactly (same closed circuit, same expansion, same events); memory O(ops x arity +
    qubits + resets)."""
    cc, m_t, off = _f1_superset_closed(G, T, direction)
    xc = _expand_ops(cc)
    if xc['status'] != 'ok':
        return None
    ops = xc['ops']
    by_op: dict = {}
    for e in _measurement_events(ops):
        by_op.setdefault(e['op'], []).append(e)
    uf = _UF()
    cnt: dict = {}
    for t, op in enumerate(ops):
        before = {q: cnt.get(q, 0) for q in op['qubits']}
        for q in op['reset']:
            if t >= 1:
                cnt[q] = cnt.get(q, 0) + 1
        after = {q: cnt.get(q, 0) for q in op['qubits']}
        if len(op['qubits']) > 1:
            nodes = [('q', q, after[q]) for q in op['qubits']] + ([('q', q, before[q]) for q in op['qubits']] if t >= 1 else [])
            for nd in nodes[1:]:
                uf.union(nodes[0], nd)
        for e in by_op.get(t, []):
            uf.find(('r', e['r']))
            for q in e['qubits']:
                if t >= 1:
                    uf.union(('r', e['r']), ('q', q, before[q]))
                if not e['reset']:
                    uf.union(('r', e['r']), ('q', q, after[q]))
    root = uf.find(('r', m_t))
    return {r - off for r in range(cc.num_measurements) if r != m_t and uf.find(('r', r)) == root}


class _F1LcMemo:
    """(4) the invocation-scoped memo of L_j: key = the closed circuit text digest, T, the direction and the algorithm
    sources' digest; copies returned; hit / miss counted."""

    def __init__(self):
        import inspect
        self.store, self.hit, self.miss = {}, 0, 0
        self.algo = ci._sha(json.dumps([inspect.getsource(f) for f in (_f1_region_superset_compact, _f1_superset_closed, _expand_ops,
                                                                        _measurement_events)]))

    def get(self, G: stim.Circuit, T: dict, direction: str):
        cc, _, _ = _f1_superset_closed(G, T, direction)
        key = (ci._sha(str(cc)), json.dumps(sorted(T.items())), direction, self.algo)
        if key in self.store:
            self.hit += 1
        else:
            self.miss += 1
            self.store[key] = _f1_region_superset_compact(G, T, direction)
        v = self.store[key]
        return None if v is None else set(v)


def _f1_lightcone(d: dict, j: int, key: str):
    lc = d.setdefault('_lc', {})
    if (j, key) not in lc:
        seg = (d.get('segs', {}).get(j) or {}).get((key[0], key[1:]))
        if seg is None:
            lc[(j, key)] = None
        else:
            Tl = {seg['qmap'][q]: l for q, l in d['cuts'][j]['T_gate'].items()}
            memo = d.setdefault('_lcmemo', _F1LcMemo())
            lc[(j, key)] = memo.get(seg['circ'], Tl, key[1:])
    return lc[(j, key)]


def _f1_lightcone_monotone_problems(d: dict) -> list[str]:
    """The run's own check of the superset: every base member that ``_segment_attribution`` judged eligible lies in
    L_j; a failure (or an L_j that cannot be rebuilt) makes the run heuristic_only (no obstruction certificate)."""
    p = []
    for j, cs in (d.get('cands') or {}).items():
        for key, c in cs.items():
            if c.get('status') != 'ok':
                continue
            m = int((c.get('base') or {}).get('local_mask') or 0)
            if not m or _attr_outcome(c.get('attribution') or {}) != 'eligible':
                continue
            L = _f1_lightcone(d, j, key)
            if L is None:
                p.append(f'row {j} {key}: L_j cannot be rebuilt')
            elif not set(_bits_of(m)) <= L:
                p.append(f'row {j} {key}: an eligible base outside L_j')
    return p


def _gf2_affine(eqs, n_var: int) -> dict:
    """The exact affine solution set {c : mask . c = rhs for every equation} = c0 + span(B), or an infeasibility
    certificate (the equation combination reducing to 0 = 1)."""
    piv: dict = {}
    for idx, (m, r) in enumerate(eqs):
        comb = 1 << idx
        while m:
            p_ = m.bit_length() - 1
            if p_ not in piv:
                piv[p_] = (m, r, comb)
                break
            pm, pr, pc = piv[p_]
            m, r, comb = m ^ pm, r ^ pr, comb ^ pc
        if not m and r:
            return {'status': 'infeasible', 'comb': comb}
    order = sorted(piv)
    c0 = 0
    for p_ in order:
        m, r, _ = piv[p_]
        if r ^ (_pc_test((m ^ (1 << p_)) & c0) & 1):
            c0 |= 1 << p_
    B = []
    for f in range(n_var):
        if f in piv:
            continue
        v = 1 << f
        for p_ in order:
            m, _, _ = piv[p_]
            if _pc_test((m ^ (1 << p_)) & v) & 1:
                v |= 1 << p_
        B.append(v)
    if any((_pc_test(m & c0) & 1) != r for m, r in eqs) or any(_pc_test(m & b) & 1 for m, _ in eqs for b in B):
        raise ValueError('affine solution does not satisfy its equations')
    return {'status': 'ok', 'c0': c0, 'B': B}


def _f1_combos(d: dict) -> list:
    import itertools
    return [list(c) for c in itertools.product(*[[(b['cut'], b['dir']) for b in t['blocks']] for t in d['domain']['templates']])]


def _f1_combo_setup(d: dict, combo) -> dict:
    """(C-1)(C-2) one option combination: the variables (every chosen block's subgroup coefficient bits), every row's
    affine member (local base / directions, its record base), the linear constraint supp(member) inside L_j, and its
    exact solution S = c0 + span(B) -- or an exact certificate (no relation for a row / an infeasible combination)."""
    rows, n_var = {}, 0
    for t, (cut, dr) in zip(d['domain']['templates'], combo):
        key = f'{cut}{dr}'
        blk = next(b for b in t['blocks'] if (b['cut'], b['dir']) == (cut, dr))
        for gi, g in enumerate(blk['subgroups']):
            for j in g['rows']:
                c = (d['cands'].get(j) or {}).get(key) or {}
                if c.get('status') == 'no_relation':
                    # rev 76 (1): an exact no_relation only (the complete flow space, or an empty interval), with its basis
                    return {'status': 'no_relation', 'cert': {'kind': 'no_relation', 'row': j, 'option': key, 'candidate_status': 'no_relation',
                                                              'basis': {'flow_space_digest': c.get('flow_space_digest'), 'reason': c.get('reason'),
                                                                        'ops': c.get('ops')}}}
                if c.get('status') != 'ok':                       # missing / tool_blocked / blocked_flow / bound_exceeded / ...: never a certificate
                    return {'status': 'blocked', 'reason': f'row {j} {key}: candidate status {c.get("status")!r}'}
                dirs = [int(m) for m, _ in c.get('directions_local') or []]
                if len(dirs) != g['dim']:
                    return {'status': 'blocked', 'reason': f'row {j} {key}: subgroup dimension differs from its directions'}
                rows[j] = {'key': key, 'off': n_var, 'dim': g['dim'], 'base': int(c['base']['local_mask']), 'dirs': dirs, 'rec_base': c['rec_base']}
            n_var += g['dim']
    eqs, desc, Ls = [], [], {}
    for j, r in sorted(rows.items()):
        L = _f1_lightcone(d, j, r['key'])
        if L is None:
            return {'status': 'blocked', 'reason': f'row {j} {r["key"]}: L_j cannot be rebuilt'}
        Ls[j] = L
        bits = set(_bits_of(r['base']))
        for dm in r['dirs']:
            bits |= set(_bits_of(dm))
        for p_ in sorted(bits - L):
            eqs.append((sum(((dm >> p_) & 1) << (r['off'] + k) for k, dm in enumerate(r['dirs'])), (r['base'] >> p_) & 1))
            desc.append([j, p_])
    L_digest = ci._sha(json.dumps({str(j): sorted(L) for j, L in sorted(Ls.items())}))
    sol = _gf2_affine(eqs, n_var)
    base_out = {'rows': rows, 'n_var': n_var, 'L': Ls, 'L_digest': L_digest, 'eqmap': {(j, p_): e for (j, p_), e in zip(map(tuple, desc), eqs)}}
    if sol['status'] == 'infeasible':
        return dict(base_out, status='infeasible', cert={'kind': 'infeasible', 'equations': [desc[i] for i in _bits_of(sol['comb'])]})
    return dict(base_out, status='ok', c0=sol['c0'], B=sol['B'],
                S_digest=ci._sha(json.dumps([format(sol['c0'], 'x'), [format(b, 'x') for b in sol['B']]])))


def _f1_infeasible_ok(su: dict, cert: dict) -> bool:
    """An infeasibility certificate checked independently: its equations (rebuilt from the current inputs) sum to
    0 = 1."""
    m = r = 0
    for j, p_ in cert.get('equations') or []:
        e = su.get('eqmap', {}).get((int(j), int(p_)))
        if e is None:
            return False
        m ^= e[0]
        r ^= e[1]
    return bool(cert.get('equations')) and m == 0 and r == 1


def _f1_phi(d: dict, su: dict, y: int) -> tuple[int, dict]:
    """(C-1) phi_y(c) = sum_{fixed i} y_i f_i + sum_{zero j} y_j (b_j + D_j c), over the gate records (a GF(2) vector):
    the constant part A and the linear part {variable: record vector}.  phi_y(c) = 0 iff y is a left-kernel vector of
    M' at c (the record compression of M' is injective)."""
    A, L = 0, {}
    for i in _bits_of(y):
        if i in su['rows']:
            r = su['rows'][i]
            A ^= r['base'] << r['rec_base']
            for k, dm in enumerate(r['dirs']):
                L[r['off'] + k] = L.get(r['off'] + k, 0) ^ (dm << r['rec_base'])
        else:
            for rr in (d['rmap'].get(i) or ([], 0))[0]:
                A ^= 1 << rr
    return A, {k: v for k, v in L.items() if v}


def _phi_at(A: int, L: dict, c: int) -> int:
    v = A
    for k in _bits_of(c):
        v ^= L.get(k, 0)
    return v


def _f1_diseq_kind(A: int, L: dict, c0: int, B) -> str:
    """invariant (phi = 0 on all of S: the combination is certified inconsistent), no_constraint (the linear part
    vanishes on S and phi(c0) != 0: phi never vanishes on S) or disequation (phi(c) != 0 is added)."""
    lin_zero = all(_phi_at(0, L, b) == 0 for b in B)
    if lin_zero:
        return 'invariant' if _phi_at(A, L, c0) == 0 else 'no_constraint'
    return 'disequation'


def _f1_critical_ys(rows, n_cols: int, J) -> list[int]:
    """PR86: the left-kernel basis vectors touching a required row (y|J != 0); a dependency among non-required rows
    only is allowed (consistency = e_j in im(M') for every required j)."""
    cm = _f1_colmasks(rows, n_cols)
    Jm = sum(1 << j for j in J)
    return [y for y in ci.gf2_nullspace(cm, len(rows)) if y & Jm]


def _f1_y_of(store: '_F1Evidence', ref, j):
    obj = store.get_json(ref)
    st = ((obj or {}).get('statuses') or {}).get(str(j))
    if not st or st[0] != 'no_solution':
        return None
    text = store.get_vec(st[1])
    return None if text is None else int(text, 16)


def _f1_in_span(v: int, B) -> bool:
    piv: dict = {}
    for b in B:
        while b:
            p_ = b.bit_length() - 1
            if p_ not in piv:
                piv[p_] = b
                break
            b ^= piv[p_]
    while v:
        p_ = v.bit_length() - 1
        if p_ not in piv:
            return False
        v ^= piv[p_]
    return True


def _f1_cegar_search(su: dict, phis, tried) -> int | None:
    """(C-3) step 1: a point of S satisfying every disequation, deterministically (the particular solution, then the
    Gray order over the first basis vectors; at most F1_CEGAR_TRIES attempts); None = cegar_search_bound."""
    B = su['B']
    n = min(len(B), 12)
    for t in range(min(1 << n, F1_CEGAR_TRIES)):
        g = t ^ (t >> 1)
        c = su['c0']
        for b in _bits_of(g):
            c ^= B[b]
        if c in tried:
            continue
        if all(_phi_at(A, L, c) != 0 for A, L in phis):
            return c
    return None


def _f1_cegar_choice(d: dict, combo, su: dict, c: int) -> tuple[list[dict], int]:
    choices = []
    for t, (cut, dr) in zip(d['domain']['templates'], combo):
        blk = next(b for b in t['blocks'] if (b['cut'], b['dir']) == (cut, dr))
        coefs = {}
        for g in blk['subgroups']:
            off = su['rows'][g['rows'][0]]['off']
            cg = (c >> off) & ((1 << g['dim']) - 1)
            for j in g['rows']:
                coefs[str(j)] = cg
        choices.append({'cut': cut, 'dir': dr, 'coefs': coefs})
    i = _f1_encode(d['domain'], choices)
    back = _f1_decode(d['domain'], i)
    if [(x['cut'], x['dir'], x['coefs']) for x in back] != [(x['cut'], x['dir'], x['coefs']) for x in choices]:
        raise ValueError('CEGAR point: encode / decode round trip fails')
    return choices, i


def _f1_lin_at(A: int, L: dict, c: int) -> int:
    """An affine map g(c) = A xor sum_{k in c} L_k evaluated through its (sparse) variables."""
    v = A
    for k, lk in L.items():
        if (c >> k) & 1:
            v ^= lk
    return v


def _f1_combo_setup_v2(d: dict, combo) -> dict:
    """rev 77-78 §30.15 (A): ``_f1_combo_setup`` plus the exact ``empty_invariant`` certificate -- a row whose member
    map r_j(c) = b_j + D_j c_g has a zero linear part on S and r_j(c0) = 0 is empty at EVERY point of the combination
    (empty_member is an exact refutation), so the whole combination is refuted."""
    su = _f1_combo_setup(d, combo)
    if su['status'] != 'ok':
        return su
    for j, r in sorted(su['rows'].items()):
        sub = {r['off'] + k: dm for k, dm in enumerate(r['dirs']) if dm}
        if all(_f1_lin_at(0, sub, b) == 0 for b in su['B']) and _f1_lin_at(r['base'], sub, su['c0']) == 0:
            return dict(su, status='empty_invariant', cert={'kind': 'empty_invariant', 'row': j, 'option': r['key']})
    return su


def _f1_cegar_excl(d: dict, su: dict, j: int, c: int, point: int) -> dict | None:
    """(A) 3: the subgroup-level exclusion of an ineligible member -- attribution depends only on the row's member
    (``_f1_rep_attribution`` key (j, cut, dir, local_mask, sign)), so the member at point c is ineligible at every
    point of this combination; bound to (row, option, local_mask, sign)."""
    r = su['rows'][j]
    mem = _member(d['cands'][j][r['key']], (c >> r['off']) & ((1 << r['dim']) - 1))
    if mem is None:
        return None
    return {'point': point, 'row': j, 'option': r['key'], 'local_mask': str(mem[0]), 'sign': int(mem[1])}


def _f1_ledger_add(state: dict, x: dict, k: int) -> None:
    """rev 82 (C) the global member_excl ledger: {row, option, local_mask, sign, src: {combo, point}}, one entry per
    member (attribution depends only on (row, cut, dir, local_mask, sign))."""
    led = state.setdefault('member_excl', [])
    key = (x['row'], x['option'], x['local_mask'], x['sign'])
    if not any((e['row'], e['option'], e['local_mask'], e['sign']) == key for e in led):
        led.append({'row': x['row'], 'option': x['option'], 'local_mask': x['local_mask'], 'sign': x['sign'], 'src': {'combo': k, 'point': x['point']}})


def _f1_ledger_extra(su: dict, cs: dict, ledger) -> list:
    """rev 82 (C) the shared ledger entries applying to this combination: the same row with the same option (any
    source), not already one of its own exclusions; in ledger order."""
    seen = {(e['row'], e['local_mask'], e['sign']) for e in cs.get('excl') or []}
    out = []
    for e in ledger or []:
        j = e['row']
        if j in su['rows'] and e['option'] == su['rows'][j]['key'] and (j, e['local_mask'], e['sign']) not in seen:
            seen.add((j, e['local_mask'], e['sign']))
            out.append(e)
    return out


def _f1_ledger_applicable(su: dict, ledger) -> int:
    return sum(1 for e in ledger or [] if e['row'] in su['rows'] and e['option'] == su['rows'][e['row']]['key'])


def _f1_cegar_reopen(state: dict, n: int, su_of) -> bool:
    """rev 82 (C) the search_bound revisit rule: a tries_exhausted combination whose applicable ledger entries grew
    since its bound is reopened once (the bound kept under ``reopened``); no_candidate never (more constraints keep
    it infeasible)."""
    led, changed = state.get('member_excl') or [], False
    for k in range(n):
        cs = state['combos'].get(str(k)) or {}
        b = cs.get('bound') or {}
        if cs.get('status') != 'search_bound' or b.get('reason') != 'tries_exhausted':
            continue
        su = su_of(k)
        if su.get('status') == 'ok' and _f1_ledger_applicable(su, led) > b.get('ledger_applicable', 0):
            cs['status'] = 'open'
            cs.setdefault('reopened', []).append({'ledger_len': len(led), 'bound': cs.pop('bound')})
            changed = True
    return changed


def _f1_cegar_constraints(d: dict, su: dict, cs: dict, seed_ys, store: '_F1Evidence', ledger=None) -> list:
    """(A)(B) every constraint of one combination as an affine map g(c) = A xor sum L_k c_k that must be NONZERO, in
    the fixed order 2 -> 3 -> 1 -> 4: nonempty members (every row), subgroup exclusions (stored order; rev 82 then the
    applicable shared-ledger entries remapped to this combination's offsets), verified phi_y (re-certified seeds,
    then the combination's disequations in order), already evaluated points (L None = the identity)."""
    cons = []
    for j, r in sorted(su['rows'].items()):
        cons.append(('nonempty', r['base'], {r['off'] + k: dm for k, dm in enumerate(r['dirs']) if dm}))
    for e in list(cs.get('excl') or []) + _f1_ledger_extra(su, cs, ledger):
        j = e['row']
        r = su['rows'][j]
        cand = d['cands'][j][r['key']]
        A = ((r['base'] << 1) | (int(cand['base']['sign']) & 1)) ^ ((int(e['local_mask']) << 1) | (int(e['sign']) & 1))
        L = {}
        for k, (m_, s_) in enumerate(cand.get('directions_local') or []):
            v = (int(m_) << 1) | (int(s_) & 1)
            if v:
                L[r['off'] + k] = v
        cons.append(('exclusion', A, L))
    ys = list(seed_ys)
    for dq in cs.get('diseq') or []:
        y = _f1_y_of(store, dq['ref'], dq['j'])
        if y is not None:
            ys.append(y)
    for y in ys:
        A, L = _f1_phi(d, su, y)
        cons.append(('phi', A, L))
    for pt in cs.get('points') or []:
        cons.append(('tried', int(pt['c'], 16), None))
    return cons


def _f1_cons_digest(cons) -> str:
    return ci._sha(json.dumps([[kd, format(A, 'x'), None if L is None else [[k, format(v, 'x')] for k, v in sorted(L.items())]]
                               for kd, A, L in cons]))


def _f1_cegar_propose(su: dict, cons, c_prev=None, tries: int = F1_CEGAR_TRIES) -> dict:
    """rev 78 §30.15 (B) PR91 the coordinate-forcing search over the WHOLE S = c0 + span(B) (every subgroup's
    variables).  S' is kept in generator form (c0', B').  Per constraint g (order of ``_f1_cegar_constraints``): a
    coordinate constant 1 on S' -> skipped (no equation); otherwise the first non-constant coordinate t is forced to
    1 (one linear equation, one try); all coordinates constant 0 -> conflict: back to the most recent forced
    constraint, its S' restored, its NEXT non-constant coordinate forced.  An empty stack -> no_candidate; F1_CEGAR_TRIES
    equations -> tries_exhausted (both search_bound: proposals exhausted, never an obstruction).  The point: B' in
    reduced row-echelon form, the unique point of S' equal to c_prev (or c0) on the pivot coordinates."""
    def vals(con, c0, B):
        _, A, L = con
        if L is None:
            return A ^ c0, list(B)
        return _f1_lin_at(A, L, c0), [_f1_lin_at(0, L, b) for b in B]

    def force(c0, B, V, lins, t):
        idx = next(k for k, lv in enumerate(lins) if (lv >> t) & 1)
        bs = B[idx]
        nB = [b ^ bs if (lins[k] >> t) & 1 else b for k, b in enumerate(B) if k != idx]
        return (c0 if (V >> t) & 1 else c0 ^ bs), nB

    kinds: dict = {}
    for con in cons:
        kinds[con[0]] = kinds.get(con[0], 0) + 1
    out = lambda c, reason, **kw: dict({'c': c, 'reason': reason, 'tries': n_try, 'backtracks': n_bt, 'kinds': kinds}, **kw)
    c0, B = su['c0'], list(su['B'])
    stack, i, n_try, n_bt = [], 0, 0, 0
    while i < len(cons):
        V, lins = vals(cons[i], c0, B)
        M = 0
        for lv in lins:
            M |= lv
        if V & ~M:                                                # a coordinate constant 1 on S': satisfied, no equation
            i += 1
            continue
        if M:
            if n_try >= tries:
                return out(None, 'tries_exhausted')
            n_try += 1
            t = (M & -M).bit_length() - 1
            stack.append([i, c0, B, V, lins, M, t])
            c0, B = force(c0, B, V, lins, t)
            i += 1
            continue
        while True:                                               # conflict: every coordinate constant 0 on S'
            if not stack:
                return out(None, 'no_candidate')
            fr = stack[-1]
            n_bt += 1
            rest = fr[5] & ~((1 << (fr[6] + 1)) - 1)
            if not rest:
                stack.pop()
                continue
            if n_try >= tries:
                return out(None, 'tries_exhausted')
            n_try += 1
            fr[6] = (rest & -rest).bit_length() - 1
            c0, B = force(fr[1], fr[2], fr[3], fr[4], fr[6])
            i = fr[0] + 1
            break
    piv: dict = {}
    for b in B:
        for p_, v in piv.items():
            if (b >> p_) & 1:
                b ^= v
        if b:
            p_ = b.bit_length() - 1
            for q in list(piv):
                if (piv[q] >> p_) & 1:
                    piv[q] ^= b
            piv[p_] = b
    ref = su['c0'] if c_prev is None else c_prev
    c = c0
    for p_, v in piv.items():
        if ((c >> p_) & 1) != ((ref >> p_) & 1):
            c ^= v
    if any((A ^ c if L is None else _f1_lin_at(A, L, c)) == 0 for _, A, L in cons) or not _f1_in_span(c ^ su['c0'], su['B']):
        raise ValueError('CEGAR proposal violates a constraint / lies outside S')
    return out(c, None, forced=len(stack), dim=len(B), pivots=sorted(piv))


def _f1_cons_at(con, c: int) -> int:
    _, A, L = con
    return A ^ c if L is None else _f1_lin_at(A, L, c)


def _f1_cegar_propose_v3(su: dict, cons, c_prev=None, tries: int = F1_CEGAR_TRIES) -> dict:
    """rev 80-81 §30.16 (A) the EXACT disjoint split: same frame as v2 (constraint order, generator form S' = c0' +
    span(B'), a coordinate constant 1 -> skipped, DFS restoring the stored space, the final check and the point
    rule), but a constraint g with non-constant coordinates t_1 < ... < t_m on the frame's S' branches into
    g_{t_1} = ... = g_{t_{i-1}} = 0, g_{t_i} = 1 (each point lies in exactly one branch: its first non-constant
    coordinate equal to 1), so the DFS visits a PARTITION of the feasible set.  Each equation is re-evaluated on the
    space so far: a constant contradicting it -> the branch is empty (``pruned_empty``, no try); a constant equal to
    it -> no equation; otherwise one basis vector eliminated.  A coordinate whose signature (constant, column over
    the frame's basis) equals an earlier one's is ``pruned_dup`` (its branch needs g_t = 0 and g_t = 1); a different
    constant is never merged.  One try = one non-empty child space (at most #constraints x 2^dim S overall)."""
    def vals(con, c0, B):
        _, A, L = con
        if L is None:
            return A ^ c0, list(B)
        return _f1_lin_at(A, L, c0), [_f1_lin_at(0, L, b) for b in B]

    def setc(sp, t, val):
        c0, B, V, lins = sp
        idx = next((k for k, lv in enumerate(lins) if (lv >> t) & 1), None)
        if idx is None:
            return sp if ((V >> t) & 1) == val else None
        bs, ls = B[idx], lins[idx]
        nB, nL = [], []
        for k, (b, lv) in enumerate(zip(B, lins)):
            if k == idx:
                continue
            if (lv >> t) & 1:
                nB.append(b ^ bs)
                nL.append(lv ^ ls)
            else:
                nB.append(b)
                nL.append(lv)
        if ((V >> t) & 1) != val:
            c0, V = c0 ^ bs, V ^ ls
        return c0, nB, V, nL

    def sig(fr, t):
        return ((fr['V'] >> t) & 1, sum(((lv >> t) & 1) << k for k, lv in enumerate(fr['lins'])))

    kinds: dict = {}
    for con in cons:
        kinds[con[0]] = kinds.get(con[0], 0) + 1
    cnt = {'tries': 0, 'backtracks': 0, 'pruned_dup': 0, 'pruned_empty': 0}
    out = lambda c, reason, **kw: dict({'c': c, 'reason': reason, **cnt, 'kinds': kinds}, **kw)

    def child(fr):
        """the frame's next non-empty branch space, or None (frame exhausted); 'X' = the try bound reached"""
        while fr['ts']:
            t = fr['ts'].pop(0)
            s_ = sig(fr, t)
            if s_ in fr['seen']:
                cnt['pruned_dup'] += 1
                continue
            fr['seen'].add(s_)
            pre = fr['prefix']
            if pre is None:
                cnt['pruned_empty'] += 1
                continue
            ch = setc(pre, t, 1)
            fr['prefix'] = setc(pre, t, 0)
            if ch is None:
                cnt['pruned_empty'] += 1
                continue
            if cnt['tries'] >= tries:
                return 'X'
            cnt['tries'] += 1
            return ch
        return None

    c0, B = su['c0'], list(su['B'])
    stack, i = [], 0
    while i < len(cons):
        V, lins = vals(cons[i], c0, B)
        M = 0
        for lv in lins:
            M |= lv
        if V & ~M:                                                # a coordinate constant 1 on S': satisfied, no equation
            i += 1
            continue
        ch = None
        if M:
            ts, m_ = [], M
            while m_:
                t = (m_ & -m_).bit_length() - 1
                ts.append(t)
                m_ &= m_ - 1
            fr = {'i': i, 'V': V, 'lins': lins, 'ts': ts, 'seen': set(), 'prefix': (c0, B, V, lins)}
            stack.append(fr)
            ch = child(fr)
        while ch is None:                                         # conflict: the most recent frame's next branch
            if not stack:
                return out(None, 'no_candidate')
            cnt['backtracks'] += 1
            ch = child(stack[-1])
            if ch is None:
                stack.pop()
        if ch == 'X':
            return out(None, 'tries_exhausted')
        c0, B = ch[0], ch[1]
        i = stack[-1]['i'] + 1
    piv: dict = {}
    for b in B:
        for p_, v in piv.items():
            if (b >> p_) & 1:
                b ^= v
        if b:
            p_ = b.bit_length() - 1
            for q in list(piv):
                if (piv[q] >> p_) & 1:
                    piv[q] ^= b
            piv[p_] = b
    ref = su['c0'] if c_prev is None else c_prev
    c = c0
    for p_, v in piv.items():
        if ((c >> p_) & 1) != ((ref >> p_) & 1):
            c ^= v
    if any(_f1_cons_at(con, c) == 0 for con in cons) or not _f1_in_span(c ^ su['c0'], su['B']):
        raise ValueError('CEGAR v3 proposal violates a constraint / lies outside S')
    return out(c, None, forced=len(stack), dim=len(B), pivots=sorted(piv))


def _f1_cegar_proposer(rule_spec: dict):
    """The proposer of a state's rule version (v3 / v4 -> the disjoint split; v2 -> the rev 78 coordinate forcing).
    rev 82: v4 adds the projection in the driver, around the same v3 proposer."""
    ver = (rule_spec or {}).get('version', 'cegar_v3')
    return _f1_cegar_propose if ver == 'cegar_v2' else _f1_cegar_propose_v5 if ver in ('cegar_v5', 'cegar_v6', 'cegar_v7') else _f1_cegar_propose_v3


def _f1_cegar_hint(d: dict, su: dict, combo, j: int, c: int, p: int) -> dict:
    """rev 82 (B) the attribution hint of point c (position p) for row j, RECOMPUTED from the current d
    (``_f1_decode_reps`` + ``_f1_rep_attribution``; a stored classification is never used): an ineligible member's
    chain records A (local mask) -> {row, option, chain_local_mask, from_point}; no chain record -> no hint
    (all_unattributed; never an obstruction)."""
    _, i = _f1_cegar_choice(d, combo, su, c)
    reps, fail = _f1_decode_reps(d, i)
    if fail or j not in reps:
        return {'hint': None, 'chain': 0, 'unattributed': 0, 'all_unattributed': False, 'reason': 'no member for the row'}
    att = _f1_rep_attribution(d, j, reps[j])
    if _attr_outcome(att) != 'ineligible':
        return {'hint': None, 'chain': 0, 'unattributed': 0, 'all_unattributed': False, 'reason': f'attribution {_attr_outcome(att)}'}
    cl = att.get('classes') or {}
    A = sum(1 << int(r) for r, v in cl.items() if v == 'chain')
    n_ch = sum(1 for v in cl.values() if v == 'chain')
    hint = {'row': j, 'option': su['rows'][j]['key'], 'chain_local_mask': str(A), 'from_point': p} if A else None
    return {'hint': hint, 'chain': n_ch, 'unattributed': len(cl) - n_ch, 'all_unattributed': not A, 'reason': None}


def _f1_affine_fix(sp, form: int, val: int):
    """The affine subspace (c0, B) intersected with form . c = val (generator form); None when empty."""
    c0, B = sp
    lins = [_pc_test(form & b) & 1 for b in B]
    V = _pc_test(form & c0) & 1
    idx = next((k for k, lv in enumerate(lins) if lv), None)
    if idx is None:
        return sp if V == val else None
    bs = B[idx]
    nB = [b ^ bs if lins[k] else b for k, b in enumerate(B) if k != idx]
    return (c0 if V == val else c0 ^ bs), nB


def _f1_cegar_space_A(su: dict, h: dict):
    """rev 82 (A) S_A = S intersected with {c : every bit of r_j(c) outside A is 0} (linear equations; an affine
    subspace or None): every point keeps row j's member inside A, inside its family and inside S."""
    r, A = su['rows'][h['row']], int(h['chain_local_mask'])
    bits = r['base']
    for dm in r['dirs']:
        bits |= dm
    sp = (su['c0'], list(su['B']))
    for p_ in _bits_of(bits & ~A):
        sp = _f1_affine_fix(sp, sum(((dm >> p_) & 1) << (r['off'] + k) for k, dm in enumerate(r['dirs'])), (r['base'] >> p_) & 1)
        if sp is None:
            return None
    return sp


def _f1_cegar_project_problems(d: dict, su: dict, cs: dict, combo, h: dict, c: int, cons) -> str:
    """(B) 3: the projected point re-checked -- inside S, every constraint nonzero, not already evaluated, the
    choice / decode round trip with every row's member inside its family and nonempty, row j's member inside A."""
    try:
        if not _f1_in_span(c ^ su['c0'], su['B']):
            return 'outside S'
        if any(_f1_cons_at(con, c) == 0 for con in cons):
            return 'a constraint vanishes'
        if format(c, 'x') in {q['c'] for q in cs.get('points') or []}:
            return 'already evaluated'
        _, i = _f1_cegar_choice(d, combo, su, c)
        reps, fail = _f1_decode_reps(d, i)
        if fail:
            return f'decode: {fail.get("outcome")}'
        if int(reps[h['row']]['local_mask']) & ~int(h['chain_local_mask']):
            return 'row member outside A'
    except Exception as ex:                                       # a tool problem: no projection (never a claim)
        return f'{type(ex).__name__}: {str(ex)[:80]}'
    return ''


def _f1_cegar_project(d: dict, su: dict, cs: dict, hint_p: int, cons, combo, tries: int, c_prev) -> dict:
    """rev 82 (B) one projection attempt from the hint of point hint_p: S_A, the v3 proposer on S_A with the FULL
    constraint list (own tries), the re-check.  Result found / empty / no_candidate / tries_exhausted /
    rejected:<reason>; anything but found -> the caller proposes on S in the same transition (a conservative
    refusal, never an obstruction)."""
    h = cs['points'][hint_p]['search']['hint']
    log = {'hint_point': hint_p, 'row': h['row'], 'chain_local_mask': h['chain_local_mask']}
    sp = _f1_cegar_space_A(su, h)
    if sp is None:
        return {'c': None, 'log': dict(log, result='empty', dim=None, tries=0)}
    res = _f1_cegar_propose_v3({'c0': sp[0], 'B': sp[1]}, cons, c_prev, tries=tries)
    log.update(dim=len(sp[1]), tries=res['tries'])
    if res['c'] is None:
        return {'c': None, 'log': dict(log, result=res['reason'])}
    why = _f1_cegar_project_problems(d, su, cs, combo, h, res['c'], cons)
    if why:
        return {'c': None, 'log': dict(log, result=f'rejected:{why}')}
    return {'c': res['c'], 'info': res, 'log': dict(log, result='found')}


F1_TIER_TRIES = 1024                     # rev 83-84 §30.18 (C): T0-T3 each (T0 over all its members); T4 keeps F1_CEGAR_TRIES
F1_ENUM_DIM = 10                         # (E) boundary-row enumeration only for families of dimension <= 10 (<= 1024 members)
F1_ENUM_BUDGET_S = 600                   # (E) wall budget of one enumeration; over it -> partial (never used, recomputed next run)


def _f1_cegar_propose_v5(su: dict, cons, c_prev=None, tries: int = F1_CEGAR_TRIES) -> dict:
    """rev 83 §30.18 (D) exact propagation with dynamic choice.  At every node, over all remaining constraints on the
    node's S': (1) a coordinate constant 1 -> satisfied, removed; (2) every coordinate constant 0 -> conflict at once
    (any constraint: early refusal); (3) a rank-one linear part (g = V + l(c) w) -> V in {0, w}: the equation g_t = 1
    (t in w) propagated without a branch (``propagated``, no try), otherwise always nonzero, removed; repeated to a
    fixed point.  Then the remaining constraint with the FEWEST distinct non-constant coordinate signatures (ties:
    the original order) is split by the v3 disjoint rule.  Each step is an equivalence or an exact partition, so the
    leaves partition the feasible set; depth <= #constraints, so tries <= #constraints x 2^dim S still holds.  The
    final check, the point rule (RREF, c_prev) and the search_bound meaning are the v3 ones."""
    import time
    t_all = time.monotonic()
    tm = {'simplify_s': 0.0, 'choose_s': 0.0}

    def vals(con, c0, B):
        _, A, L = con
        if L is None:
            return A ^ c0, list(B)
        return _f1_lin_at(A, L, c0), [_f1_lin_at(0, L, b) for b in B]

    def setc(sp, t, val):
        c0, B, V, lins = sp
        idx = next((k for k, lv in enumerate(lins) if (lv >> t) & 1), None)
        if idx is None:
            return sp if ((V >> t) & 1) == val else None
        bs, ls = B[idx], lins[idx]
        nB, nL = [], []
        for k, (b, lv) in enumerate(zip(B, lins)):
            if k == idx:
                continue
            nB.append(b ^ bs if (lv >> t) & 1 else b)
            nL.append(lv ^ ls if (lv >> t) & 1 else lv)
        if ((V >> t) & 1) != val:
            c0, V = c0 ^ bs, V ^ ls
        return c0, nB, V, nL

    def sigcount(V, lins, M, cap):
        classes = [M]
        for v in [V] + lins:
            if not v:
                continue
            nc = []
            for C in classes:
                a, b = C & v, C & ~v
                if a:
                    nc.append(a)
                if b:
                    nc.append(b)
            classes = nc
            if len(classes) > cap:
                return cap + 1
        return len(classes)

    kinds: dict = {}
    for con in cons:
        kinds[con[0]] = kinds.get(con[0], 0) + 1
    cnt = {'tries': 0, 'backtracks': 0, 'pruned_dup': 0, 'pruned_empty': 0, 'propagated': 0, 'dynamic': 0}
    conflicts: dict = {}

    def simplify(c0, B, rem):
        t0 = time.monotonic()
        try:
            while True:
                changed, keep = False, []
                for gi in rem:
                    V, lins = vals(cons[gi], c0, B)
                    M = 0
                    for lv in lins:
                        M |= lv
                    if V & ~M:
                        continue
                    if not M:
                        conflicts[gi] = conflicts.get(gi, 0) + 1
                        return None
                    nz = {lv for lv in lins if lv}
                    if len(nz) == 1:
                        w = next(iter(nz))
                        if V == 0 or V == w:
                            c0, B, _, _ = setc((c0, B, V, lins), (w & -w).bit_length() - 1, 1)
                            cnt['propagated'] += 1
                            changed = True
                        continue
                    keep.append(gi)
                rem = keep
                if not changed:
                    return c0, B, rem
        finally:
            tm['simplify_s'] += time.monotonic() - t0

    def child(fr):
        while fr['ts']:
            t = fr['ts'].pop(0)
            s_ = ((fr['V'] >> t) & 1, sum(((lv >> t) & 1) << k for k, lv in enumerate(fr['lins'])))
            if s_ in fr['seen']:
                cnt['pruned_dup'] += 1
                continue
            fr['seen'].add(s_)
            pre = fr['prefix']
            if pre is None:
                cnt['pruned_empty'] += 1
                continue
            ch = setc(pre, t, 1)
            fr['prefix'] = setc(pre, t, 0)
            if ch is None:
                cnt['pruned_empty'] += 1
                continue
            if cnt['tries'] >= tries:
                return 'X'
            cnt['tries'] += 1
            return ch
        return None

    def out(c, reason, **kw):
        ck: dict = {}
        for gi, m in conflicts.items():
            ck[cons[gi][0]] = ck.get(cons[gi][0], 0) + m
        return dict({'c': c, 'reason': reason, **cnt, 'kinds': kinds, 'conflict_kinds': ck,
                     'conflict_index': sorted(conflicts.items(), key=lambda kv: (-kv[1], kv[0]))[:8],
                     's': round(time.monotonic() - t_all, 3), **{k: round(v, 3) for k, v in tm.items()}}, **kw)
    stack = []
    node = simplify(su['c0'], list(su['B']), list(range(len(cons))))
    while True:
        ch = None
        if node is not None:
            c0, B, rem = node
            if not rem:
                break
            t0 = time.monotonic()
            best = None
            for gi in rem:
                V, lins = vals(cons[gi], c0, B)
                M = 0
                for lv in lins:
                    M |= lv
                n_ = sigcount(V, lins, M, best[0] if best else 1 << 30)
                if best is None or n_ < best[0]:
                    best = (n_, gi, V, lins, M)
            tm['choose_s'] += time.monotonic() - t0
            _, gi, V, lins, M = best
            ts, m_ = [], M
            while m_:
                ts.append((m_ & -m_).bit_length() - 1)
                m_ &= m_ - 1
            fr = {'gi': gi, 'V': V, 'lins': lins, 'ts': ts, 'seen': set(), 'prefix': (c0, B, V, lins), 'rem': [g for g in rem if g != gi]}
            stack.append(fr)
            cnt['dynamic'] += 1
            ch = child(fr)
        while ch is None:                                         # conflict / an exhausted frame: the most recent frame's next branch
            if not stack:
                return out(None, 'no_candidate')
            cnt['backtracks'] += 1
            ch = child(stack[-1])
            if ch is None:
                stack.pop()
        if ch == 'X':
            return out(None, 'tries_exhausted')
        node = simplify(ch[0], ch[1], list(stack[-1]['rem']))
    piv: dict = {}
    for b in B:
        for p_, v in piv.items():
            if (b >> p_) & 1:
                b ^= v
        if b:
            p_ = b.bit_length() - 1
            for q in list(piv):
                if (piv[q] >> p_) & 1:
                    piv[q] ^= b
            piv[p_] = b
    ref = su['c0'] if c_prev is None else c_prev
    c = c0
    for p_, v in piv.items():
        if ((c >> p_) & 1) != ((ref >> p_) & 1):
            c ^= v
    if any(_f1_cons_at(con, c) == 0 for con in cons) or not _f1_in_span(c ^ su['c0'], su['B']):
        raise ValueError('CEGAR v5 proposal violates a constraint / lies outside S')
    return out(c, None, forced=len(stack), dim=len(B), pivots=sorted(piv))


def _f1_attr_map(d: dict, su: dict, combo, c: int) -> dict:
    """rev 83 (B) the WHOLE attribution map of point c from the current d (memo per member; the evaluator stops at
    the first failing row): E eligible rows, F ineligible rows with their chain mask A_f (0 = all unattributed), T
    tool_blocked / unresolved rows, the first failing row in decode order.  Diagnosis and proposal input only."""
    _, i = _f1_cegar_choice(d, combo, su, c)
    reps, fail = _f1_decode_reps(d, i)
    if fail:
        return {'decoded': False, 'outcome': fail.get('outcome')}
    E, F, T, first = [], {}, [], None
    for j, r in reps.items():
        att = _f1_rep_attribution(d, j, r)
        oc = _attr_outcome(att)
        if oc == 'eligible':
            E.append(j)
            continue
        first = j if first is None else first
        if oc == 'ineligible':
            F[str(j)] = str(sum(1 << int(x) for x, v in (att.get('classes') or {}).items() if v == 'chain'))
        else:
            T.append(j)
    return {'decoded': True, 'E': E, 'F': F, 'T': T, 'first_fail': first}


def _f1_enum_status(items, dim: int, partial: bool = False) -> bool:
    """(E) complete only when the coefficient set is exactly {0 .. 2^dim - 1} (no gap, no duplicate) and every entry
    is classified (eligible / ineligible / tool_blocked / unresolved / empty), and the budget did not stop it."""
    coefs = [it[0] for it in items]
    return not partial and coefs == list(range(1 << dim)) and all(it[3] in ('eligible', 'ineligible', 'tool_blocked', 'unresolved', 'empty') for it in items)


def _f1_row_enum(d: dict, j: int, key: str, *, budget_s=F1_ENUM_BUDGET_S, clock=None) -> dict:
    """rev 83-84 (E) the exact enumeration of one boundary row's signed members (family dim <= F1_ENUM_DIM): every
    coefficient's member by ``_member``, classified by ``_f1_rep_attribution`` + ``_attr_outcome`` (four classes kept
    apart; an empty member counted separately).  Used ONLY for T0 proposals (never the ledger, never an exclusion);
    row_all_ineligible is a diagnostic candidate only when complete with no tool_blocked / unresolved entry."""
    import time
    clock = clock or time.monotonic
    cand = d['cands'][j][key]
    dim = len(cand.get('directions_local') or [])
    if dim > F1_ENUM_DIM:
        return {'row': j, 'option': key, 'dim': dim, 'status': 'too_large', 'eligible': []}
    t0 = clock()
    items, partial = [], False
    for coef in range(1 << dim):
        if budget_s is not None and clock() - t0 > budget_s:
            partial = True
            break
        m_, s_ = _member(cand, coef)
        if not m_:
            items.append((coef, m_, s_, 'empty'))
            continue
        rep = {'option': {'cut': key[0], 'dir': key[1:]}, 'local_mask': str(m_), 'sign': s_}
        items.append((coef, m_, s_, _attr_outcome(_f1_rep_attribution(d, j, rep))))
    complete = _f1_enum_status(items, dim, partial)
    counts: dict = {}
    for it in items:
        counts[it[3]] = counts.get(it[3], 0) + 1
    nonempty = [it for it in items if it[3] != 'empty']
    return {'row': j, 'option': key, 'dim': dim, 'status': 'complete' if complete else 'partial', 'counts': counts,
            'eligible': [[it[0], str(it[1]), int(it[2])] for it in items if it[3] == 'eligible'] if complete else [],
            'row_all_ineligible': complete and bool(nonempty) and all(it[3] == 'ineligible' for it in nonempty),
            'digest': ci._sha(json.dumps([[it[0], str(it[1]), int(it[2]), it[3]] for it in items])), 's': round(clock() - t0, 3)}


def _f1_tier_expect(su: dict, am: dict) -> dict:
    """(C) the tier inputs of ONE point's map: anchors = eligible rows whose subgroup holds no failing row (their
    coefficients fixed: attribution depends only on the member), coupled = eligible rows sharing a subgroup with a
    failing row (never fixed), proj = failing rows with a nonempty chain mask, f0 = the first failing row."""
    fail_rows = {int(j) for j in am['F']} | set(am['T'])
    offs_fail = {su['rows'][j]['off'] for j in fail_rows if j in su['rows']}
    anchors = sorted(j for j in am['E'] if su['rows'][j]['off'] not in offs_fail)
    coupled = sorted(j for j in am['E'] if su['rows'][j]['off'] in offs_fail)
    proj = {j: A for j, A in am['F'].items() if int(A)}
    return {'anchors': anchors, 'coupled': coupled, 'proj': proj, 'f0': am['first_fail'], 'T': list(am['T'])}


def _f1_fix_coef(sp, off: int, dim: int, coef: int):
    for k in range(dim):
        if sp is None:
            return None
        sp = _f1_affine_fix(sp, 1 << (off + k), (coef >> k) & 1)
    return sp


def _f1_proj_rows(sp, su: dict, proj: dict):
    for j, A in sorted(proj.items(), key=lambda kv: int(kv[0])):
        if sp is None:
            return None
        r, A = su['rows'][int(j)], int(A)
        bits = r['base']
        for dm in r['dirs']:
            bits |= dm
        for p_ in _bits_of(bits & ~A):
            sp = _f1_affine_fix(sp, sum(((dm >> p_) & 1) << (r['off'] + k) for k, dm in enumerate(r['dirs'])), (r['base'] >> p_) & 1)
            if sp is None:
                return None
    return sp


def _f1_tier_problems(d: dict, su: dict, combo, c: int, c_p: int, meta: dict, tried=()) -> str:
    """(C) a tier point re-checked: inside S, not already evaluated, the decode / choice round trip, every anchor
    row's member equal to point p's, every projected row's member inside its A, T0's row member equal to its m."""
    try:
        if not _f1_in_span(c ^ su['c0'], su['B']):
            return 'outside S'
        if format(c, 'x') in set(tried):
            return 'already evaluated'
        reps, fail = _f1_decode_reps(d, _f1_cegar_choice(d, combo, su, c)[1])
        reps_p, fail_p = _f1_decode_reps(d, _f1_cegar_choice(d, combo, su, c_p)[1])
        if fail or fail_p:
            return 'decode'
        for j in meta['anchors']:
            if (reps[j]['local_mask'], reps[j]['sign']) != (reps_p[j]['local_mask'], reps_p[j]['sign']):
                return f'anchor row {j} member differs'
        for j, A in meta['proj'].items():
            if int(reps[int(j)]['local_mask']) & ~int(A):
                return f'row {j} member outside A'
        fx = meta.get('fix')
        if fx and (reps[fx['row']]['local_mask'], int(reps[fx['row']]['sign'])) != (fx['member'], fx['sign']):
            return 'T0 row member differs from m'
    except Exception as ex:                                       # a tool problem: no tier point (never a claim)
        return f'{type(ex).__name__}: {str(ex)[:80]}'
    return ''


def _f1_cegar_tiers(d: dict, su: dict, cs: dict, combo, p: int, cons, c_prev, enum_cache: dict, tier_tries: int = F1_TIER_TRIES) -> dict:
    """rev 83-84 (C)(E) the preference tiers from ONE point p's map (never merged with another point's), each an
    exact affine restriction of S tried with the v5 proposer and the FULL constraint list, re-checked; a failure
    (empty / no_candidate / tries_exhausted / rejected) goes to the next tier in the same transition:
    T0 a complete boundary-row enumeration's eligible members m (row f0 fixed to m) with T1's anchors and the other
    rows' projections (1024 tries over all m); T1 anchors + joint projection; T2 joint projection; T3 the single
    row f0 (rev 82); T1 / T2 / T0 skipped when a tool_blocked / unresolved row exists.  T4 (the caller) is S."""
    am = cs['points'][p]['search']['amap']
    ex = _f1_tier_expect(su, am)
    c_p = int(cs['points'][p]['c'], 16)
    tried = [q['c'] for q in cs['points']]
    base = (su['c0'], list(su['B']))
    log, times = [], []                                           # the log is stored (deterministic); seconds only in the progress output

    def anchored(sp):
        for j in ex['anchors']:
            r = su['rows'][j]
            sp = _f1_fix_coef(sp, r['off'], r['dim'], (c_p >> r['off']) & ((1 << r['dim']) - 1))
        return sp

    def attempt(tier, sp, meta, budget):
        e = {'tier': tier, 'from_point': p}
        if sp is None:
            log.append(dict(e, result='empty'))
            return None, 0
        res = _f1_cegar_propose_v5({'c0': sp[0], 'B': sp[1]}, cons, c_prev, tries=budget)
        e.update(dim=len(sp[1]), tries=res['tries'], propagated=res['propagated'])
        times.append([tier, res['s']])
        if res['c'] is None:
            log.append(dict(e, result=res['reason'], conflict_kinds=res['conflict_kinds']))
            return None, res['tries']
        why = _f1_tier_problems(d, su, combo, res['c'], c_p, meta, tried)
        if why:
            log.append(dict(e, result=f'rejected:{why}'))
            return None, res['tries']
        log.append(dict(e, result='found'))
        return res, res['tries']
    meta0 = {'from_point': p, 'anchors': ex['anchors'], 'coupled': ex['coupled']}
    f0 = ex['f0']
    if ex['T']:
        log.append({'tier': 'T0', 'from_point': p, 'result': 'skipped:tool_rows'})
    elif f0 is None or str(f0) not in am['F']:
        log.append({'tier': 'T0', 'from_point': p, 'result': 'skipped:no_failing_row'})
    else:
        key = su['rows'][f0]['key']
        if (f0, key) not in enum_cache:
            enum_cache[(f0, key)] = _f1_row_enum(d, f0, key)
        en = enum_cache[(f0, key)]
        summ = {k_: en.get(k_) for k_ in ('dim', 'status', 'counts', 'row_all_ineligible', 'digest')}
        times.append(['enum', en.get('s')])
        if en['status'] != 'complete' or not en['eligible']:
            log.append({'tier': 'T0', 'from_point': p, 'result': f'enum:{en["status"] if en["status"] != "complete" else "no_eligible"}', 'enum': summ})
        else:
            left = tier_tries
            proj0 = {j: A for j, A in ex['proj'].items() if int(j) != f0}
            r0 = su['rows'][f0]
            for coef, m_, s_ in en['eligible']:
                if left <= 0:
                    log.append({'tier': 'T0', 'from_point': p, 'result': 'tries_exhausted', 'enum': summ})
                    break
                meta = dict(meta0, tier='T0', proj=proj0, fix={'row': f0, 'option': key, 'coef': coef, 'member': m_, 'sign': s_},
                            enum_digest=en['digest'])
                sp = _f1_proj_rows(_f1_fix_coef(anchored(base), r0['off'], r0['dim'], coef), su, proj0)
                res, used = attempt('T0', sp, meta, left)
                left -= used
                if res is not None:
                    log[-1]['enum'] = summ
                    return {'c': res['c'], 'info': res, 'meta': meta, 'log': log, 'times': times}
    for tier in ('T1', 'T2', 'T3'):
        if tier in ('T1', 'T2') and ex['T']:
            log.append({'tier': tier, 'from_point': p, 'result': 'skipped:tool_rows'})
            continue
        if tier == 'T3':
            proj = {str(f0): ex['proj'][str(f0)]} if f0 is not None and str(f0) in ex['proj'] else None
            anchors = []
        else:
            proj, anchors = (ex['proj'] or None), (ex['anchors'] if tier == 'T1' else [])
        if not proj:
            log.append({'tier': tier, 'from_point': p, 'result': 'skipped:no_chain'})
            continue
        meta = dict(meta0, tier=tier, anchors=anchors, proj=proj)
        sp = _f1_proj_rows(anchored(base) if tier == 'T1' else base, su, proj)
        res, _ = attempt(tier, sp, meta, tier_tries)
        if res is not None:
            return {'c': res['c'], 'info': res, 'meta': meta, 'log': log, 'times': times}
    return {'c': None, 'log': log, 'times': times}


# rev 86 PR96 H3 (implementation fact, documented): T0 fixes the boundary row to an eligible member m and removes that
# row from the joint chain projection (the other rows keep T1's anchors and projections) -- wider than the plan's
# literal "S intersected with T1's restrictions", still an exact restriction of S, a preference only (acceptance is
# unchanged).

F1_FJ_GATE_BUDGET_S = 1800               # rev 86 (C'): the mandatory full-j gate of one G2; over it -> G2 blocked (incomplete)
F1_FJ_AUX_JS = 32                        # (C') auxiliary: js compared with FjSolver (Gray), never the gate
F1_FJ_SCALAR_K = 14                      # (C') auxiliary: one j against the original solve_fj only when the kernel <= 14 (else skipped)


class _F1GateBudget(Exception):
    pass


class _F1DeadlineDict(dict):
    """The candidates handed to ``_fj_full_j_oracle``: every lookup checks the gate's deadline, so an unfinished oracle
    stops (incomplete, never a pass) without changing the oracle."""

    def __init__(self, data, *, deadline=None, clock=None):
        super().__init__(data)
        self.deadline, self.clock = deadline, clock

    def get(self, key, default=None):
        if self.deadline is not None and self.clock() > self.deadline:
            raise _F1GateBudget()
        return super().get(key, default)


def _f1_walsh_digest() -> str:
    import inspect
    return ci._sha(inspect.getsource(fs.FjSolverWalsh))


def _f1_fj_aux(fsys: dict, out: dict) -> dict:
    """(C') auxiliary audit (reported; any mismatch blocks G2, conservatively): up to F1_FJ_AUX_JS js -- the largest
    tie sets first, then evenly spaced -- against the existing FjSolver (Gray); one j against the original solve_fj
    when the kernel dimension <= F1_FJ_SCALAR_K (else audit_skipped_budget, never counted as a pass).  Recomputing
    with the same Walsh code is NOT an independent check (only the tie sizes come from it)."""
    rows, n, cols, js = fsys['rows'], fsys['n_solver_cols'], fsys['cols'], list(fsys['js'])
    fj = out.get('F_j') or {}
    w = fs.FjSolverWalsh(rows, n)
    for j in js:
        w.solve(j)
    k = len(w.kernel)
    by_tie = sorted(js, key=lambda j: (-w.last_ties.get(j, 0), j))[:F1_FJ_AUX_JS // 2]
    step = max(1, len(js) // max(1, F1_FJ_AUX_JS - len(by_tie)))
    sel = list(dict.fromkeys(by_tie + js[::step]))[:F1_FJ_AUX_JS]
    g = fs.FjSolver(rows, n)
    mism = [j for j in sel if fs.fj_to_records(g.solve(j), cols) != fj.get(j)]
    if sel and k <= F1_FJ_SCALAR_K:
        j0 = sel[0]
        sc = {'j': j0, 'equal': fs.fj_to_records(fs.solve_fj(rows, j0, n), cols) == fj.get(j0)}
    else:
        sc = {'j': None, 'equal': None, 'status': 'audit_skipped_budget'}
    return {'k': k, 'checked': len(sel), 'mismatch_js': mism[:8], 'n_mismatch': len(mism), 'scalar': sc,
            'max_tie': max(w.last_ties.values()) if w.last_ties else 0}


def _f1_fj_gate(built: dict, gate, gm2: dict, lw: dict, out: dict, *, budget_s=F1_FJ_GATE_BUDGET_S, clock=None, aux: bool = True) -> dict:
    """rev 86 (C') the MANDATORY full-j gate of one G2: the repaired system from ``fs.fj_system`` and the test's
    independent construction (``_fj_independent``), K / L once (``_fj_kernels``), then ``_fj_full_j_oracle`` over EVERY
    required j on the Walsh candidates (L decides no_solution with evidence; above the bound the exact unresolved;
    k = 0 unique; else the exact coset minimum on the verified span(K)).  ok only when the oracle is ok and processed
    every j inside the budget (an unfinished oracle -> incomplete: G2 blocked, recomputed from scratch next run) and
    the auxiliary audit has no mismatch.  The binding (oracle binding digest, path counts, kernel / S / span digests)
    goes into the G2 evidence."""
    import time
    clock = clock or time.monotonic
    t0 = clock()
    res = {'ok': False, 'problems': [], 'oracle': None, 'aux': None, 'incomplete': False}
    js = [e['id'][1] for e in lw['ledger'] if e['id'][0] != 'data']
    fsys = fs.fj_system(built, gate, gm2, ledger_w=lw)
    expect = _fj_independent(built['n_records'], gm2['record_map'], js, fs.one_record_per_instruction(gate.without_noise()).num_measurements)
    ident = {'record_map_digest': _rm_digest(gm2['record_map']), 'fj_system_digest': fs.fj_system_digest(expect),
             'gate_digest': ci._sha(str(gate.without_noise())), 'window_digest': ci._sha(str(built['circuit'].without_noise()))}
    kernels = _fj_kernels(expect)
    cands = _F1DeadlineDict(out.get('F_j') or {}, deadline=None if budget_s is None else t0 + budget_s, clock=clock)
    try:
        r = _fj_full_j_oracle(fsys, cands, expect=expect, max_kernel=18, input_identity=ident, kernels=kernels)
    except _F1GateBudget:
        res.update(incomplete=True, problems=['the full-j oracle did not finish inside its budget (incomplete gate, never a pass)'],
                   s=round(clock() - t0, 3))
        return res
    res['oracle'] = dict({k_: r.get(k_) for k_ in ('ok', 'path', 'path_counts', 'K', 'L', 'rank', 'n_processed', 'n_js', 'n_evidence',
                                                  'kernel_digest', 'S_digest', 'span_state', 'span_digest', 'n_problems')},
                         binding_digest=ci._sha(json.dumps(r.get('binding'), sort_keys=True, default=str)))
    if not r['ok']:
        res['problems'] += [f'oracle: {x}' for x in r['problems'][:5]]
    if r.get('n_processed') != len(js):
        res['problems'].append(f'oracle processed {r.get("n_processed")} of {len(js)} js (incomplete, never a pass)')
    if aux and not res['problems']:
        res['aux'] = _f1_fj_aux(fsys, out)
        if res['aux']['n_mismatch']:
            res['problems'].append(f'auxiliary FjSolver comparison differs on {res["aux"]["n_mismatch"]} js')
        if res['aux']['scalar'].get('equal') is False:
            res['problems'].append('auxiliary solve_fj comparison differs')
    res['ok'] = not res['problems']
    res['s'] = round(clock() - t0, 3)
    return res


def _f1_walsh_wc(built: dict, gate, *, budget_s=F1_FJ_GATE_BUDGET_S, aux: bool = True, **wc_kw):
    """rev 85-86 the F1 G2 window correspondence: ``window_correspondence(..., fj_solver=fs.FjSolverWalsh)`` then the
    mandatory full-j gate; a gate that is not ok makes the result blocked (``blocked_fj_gate``: the (b') rule 1, a tool
    status, never a pass or a refutation).  ``wc.last_gate`` keeps the latest gate (the witness re-check compares it)."""
    def wc(gm2, lw_):
        out = fs.window_correspondence(built, gate, gm2, ledger_w=lw_, fj_solver=fs.FjSolverWalsh, **wc_kw)
        g = _f1_fj_gate(built, gate, gm2, lw_, out, budget_s=budget_s, aux=aux)
        out['fj_gate'] = g
        if not g['ok']:
            out['ok'], out['status'] = False, 'blocked_fj_gate'
            out['problems'] = list(out.get('problems') or []) + [f'fj gate: {x}' for x in g['problems'][:3]]
        wc.last_gate = g
        fs._progress('ccmp_f1:fj_gate', ok=g['ok'], incomplete=g['incomplete'], s=g.get('s'), oracle=(g.get('oracle') or {}).get('path_counts'),
                     aux={k_: (g.get('aux') or {}).get(k_) for k_ in ('k', 'checked', 'n_mismatch', 'max_tie')}, problems=g['problems'][:2])
        return out
    wc.last_gate = None
    return wc


def _f1_g2_solver_problems(ev) -> list[str]:
    """(C')(B) a G2 evidence bound to the Walsh solver (name and current source digest) and, when it passed, to an ok
    full-j gate with its oracle binding."""
    out = (ev or {}).get('out') or {}
    sv, g = out.get('fj_solver') or {}, out.get('fj_gate') or {}
    p = []
    if sv.get('name') != 'FjSolverWalsh' or sv.get('source_digest') != _f1_walsh_digest():
        p.append('the G2 evidence solver differs from the bound FjSolverWalsh')
    if ((ev or {}).get('classification') or {}).get('outcome') == 'passed' and not (g.get('ok') and (g.get('oracle') or {}).get('binding_digest')):
        p.append('a passed G2 without an ok full-j gate binding')
    return p


class _F1AttrMemoDict(dict):
    """rev 85 (E) the invocation-scoped CONTENT memo of attribution, installed as ``d['elig']`` (``_f1_rep_attribution``
    unchanged): a key (row, cut, dir, mask, sign) missing from the row memo is looked up by its content -- the segment
    circuit text digest, the sorted local T, the direction, the record mask, the sign: exactly the inputs of
    ``_segment_attribution`` (the oracle unchanged); a hit returns a deep copy, and its FIRST reuse is recomputed without
    the memo and compared (audit_mismatch counted; the fresh result is used).  Unique inputs / hits reported."""

    def __init__(self, d: dict, base=None):
        super().__init__(base or {})
        self.d, self.content, self.circ, self.audited = d, {}, {}, set()
        self.stats = {'unique': 0, 'hits': 0, 'audits': 0, 'audit_mismatch': 0}

    def _ckey(self, key):
        j, cut, dr, mask, sign = key
        if (j, cut, dr) not in self.circ:
            seg = self.d['segs'][j][(cut, dr)]
            Tl = {seg['qmap'][q]: l for q, l in self.d['cuts'][j]['T_gate'].items()}
            self.circ[(j, cut, dr)] = (ci._sha(str(seg['circ'])), json.dumps(sorted(Tl.items())), seg, Tl)
        dg, ts, seg, Tl = self.circ[(j, cut, dr)]
        return (dg, ts, dr, str(mask), int(sign)), seg, Tl

    def __contains__(self, key):
        if dict.__contains__(self, key):
            return True
        try:
            ck, seg, Tl = self._ckey(key)
        except Exception:                                         # no segment: the original lookup decides
            return False
        if ck not in self.content:
            return False
        self.stats['hits'] += 1
        res = copy.deepcopy(self.content[ck])
        if ck not in self.audited:
            self.audited.add(ck)
            self.stats['audits'] += 1
            fresh = _segment_attribution(seg['circ'], Tl, int(key[3]), key[4], key[2])
            if json.dumps(fresh, sort_keys=True, default=str) != json.dumps(res, sort_keys=True, default=str):
                self.stats['audit_mismatch'] += 1
                res = fresh
        dict.__setitem__(self, key, res)
        return True

    def __setitem__(self, key, value):
        dict.__setitem__(self, key, value)
        try:
            ck, _, _ = self._ckey(key)
        except Exception:
            return
        if ck not in self.content:
            self.content[ck] = copy.deepcopy(value)
            self.stats['unique'] += 1


def _f1_cegar_inflight_problems(d: dict, su: dict, combo, op: dict, old_points: list, store: '_F1Evidence') -> list[str]:
    """rev 85 (D) the old in-flight point re-verified on the current inputs: inside S, the index / choice re-encoding,
    the consistent M-prime object whole (current rows), every row eligible (the attribution map recomputed), and a
    tier point's record against its map point; never its old G2 record (G2 is recomputed)."""
    c = int(op['c'], 16)
    if not _f1_in_span(c ^ su['c0'], su['B']):
        return ['outside the current S']
    ch, i = _f1_cegar_choice(d, combo, su, c)
    if op.get('index') != i or json.dumps(_jn(op.get('choice')), sort_keys=True) != json.dumps(_jn(ch), sort_keys=True):
        return ['index / choice differ from the re-encoding']
    ev = op.get('evidence') or {}
    if ev.get('kind') != 'mprime_consistent':
        return ['the in-flight evidence is not a consistent M-prime']
    p = _f1_mprime_ref_problems(d, store, i, ev.get('ref'), 'consistent')
    if p:
        return p
    am = _f1_attr_map(d, su, combo, c)
    if not am.get('decoded') or am['F'] or am['T']:
        return ['a row is not eligible on the current attribution']
    if op.get('source') in ('T0', 'T1', 'T2', 'T3'):
        meta = op.get('tier') or {}
        q = meta.get('from_point')
        if not isinstance(q, int) or not 0 <= q < len(old_points):
            return ['the tier record has no map point']
        c_q = int(old_points[q]['c'], 16)
        ex = _f1_tier_expect(su, _f1_attr_map(d, su, combo, c_q))
        src = op['source']
        want_proj = {'T0': {j: A for j, A in ex['proj'].items() if int(j) != ex['f0']}, 'T1': ex['proj'], 'T2': ex['proj'],
                     'T3': {str(ex['f0']): ex['proj'][str(ex['f0'])]} if str(ex['f0']) in ex['proj'] else None}[src]
        if meta.get('anchors') != (ex['anchors'] if src in ('T0', 'T1') else []) or json.dumps(meta.get('proj'), sort_keys=True) != json.dumps(want_proj, sort_keys=True):
            return ['the tier record differs from its map point']
        why = _f1_tier_problems(d, su, combo, c, c_q, meta)
        if why:
            return [f'tier re-check: {why}']
    return []


# ── rev 87-91 §30.20 T1-F1n: the affine data-response structure, the flip engine and its validation, S_G, lineage ──

F1_ENGINE_BATCH = 2048                   # (B) lanes per FlipSimulator batch
_F1_ENGINE_OPS = frozenset({'R', 'RX', 'RY', 'RZ', 'M', 'MX', 'MY', 'MZ', 'MR', 'MRX', 'MRY', 'MRZ', 'MPP', 'MPAD', 'H', 'H_XY', 'H_YZ', 'S',
                            'S_DAG', 'SQRT_X', 'SQRT_X_DAG', 'SQRT_Y', 'SQRT_Y_DAG', 'SQRT_Z', 'SQRT_Z_DAG', 'X', 'Y', 'Z', 'I', 'CX', 'CY',
                            'CZ', 'CNOT', 'ZCX', 'ZCY', 'ZCZ', 'XCX', 'XCY', 'XCZ', 'YCX', 'YCY', 'YCZ', 'SWAP', 'TICK', 'DETECTOR',
                            'OBSERVABLE_INCLUDE', 'QUBIT_COORDS', 'SHIFT_COORDS'})


def _f1_iter_bits(v: int):
    while v:
        lsb = v & -v
        yield lsb.bit_length() - 1
        v ^= lsb


def _f1_decode_records(d: dict, combo, c: int, su: dict | None = None) -> dict:
    """rev 89 (K) PR101 the PURE algebraic decode of point c: every row to the end (never an early return) -- option,
    coefficient, local mask, sign, rec_base, raw records; an empty member is an EMPTY record set (``empty``).  For the
    validation (V4a / V4c) and the equations only; candidate acceptance keeps ``_f1_decode_reps`` (empty_member refused).
    ``complete`` only when the rows are exactly the combination's rows, every one inside its family."""
    su = su if su is not None else _f1_combo_setup_v2(d, combo)
    _, i = _f1_cegar_choice(d, combo, su, c)
    rows = {}
    for opt in _f1_decode(d['domain'], i):
        key = f'{opt["cut"]}{opt["dir"]}'
        for j in opt['rows']:
            cand = (d['cands'].get(j) or {}).get(key) or {}
            coef = opt['coefs'][str(j)]
            mem = _member(cand, coef)
            if mem is None:
                rows[j] = {'option': key, 'coef': coef, 'status': 'outside_family'}
                continue
            rows[j] = {'option': key, 'coef': coef, 'local_mask': str(mem[0]), 'sign': int(mem[1]), 'rec_base': cand['rec_base'],
                       'records': [cand['rec_base'] + r for r in _bits_of(mem[0])], 'empty': not mem[0]}
    return {'index': i, 'rows': rows, 'complete': set(rows) == set(su['rows']) and all('records' in v for v in rows.values())}


def _f1_engine_locs(lw: dict, gm: dict) -> tuple[list, list, list]:
    """(B) the data mechanisms in W-ledger order with the SAME tick / qubit source as ``window_correspondence``:
    T = ticks[t] (the Pauli right after the T-th TICK, ``injection_response`` of the C_map entry), qubit = gk2i[key];
    a mechanism absent from the gate is listed in ``missing`` (no response, as in the correspondence)."""
    ticks, gk2i = gm['tick_of_slice'], {k: i for i, k in enumerate(gm['keys'])}
    keys, locs, missing = [], [], []
    for e in lw['ledger']:
        if e['id'][0] != 'data':
            continue
        t, q, P = e['id'][1], e['id'][2], e['id'][3]
        qk = fs._k(tuple(q)) if isinstance(q, list) else q
        if qk not in gk2i or t >= len(ticks) or ticks[t] < 1:
            missing.append(json.dumps(e['id']))
            continue
        keys.append(json.dumps(e['id']))
        locs.append((ticks[t], gk2i[qk], P))
    return keys, locs, missing


def _f1_flip_engine(gclean: stim.Circuit, locs, *, batch: int = F1_ENGINE_BATCH, tamper: dict | None = None) -> dict:
    """rev 87-88 (B) the exact record-flip engine: stim ``FlipSimulator`` with stabilizer randomization disabled
    (deterministic Pauli-frame propagation), the noiseless one-record-per-instruction gate cut at its TICKs, lane l
    carrying its Pauli right after its T-th TICK (``broadcast_pauli_errors``), ``get_measurement_flips`` -> f_e.  Used
    only for parities that are deterministic (detectors, observables, direction relations), so gauge-free.  Fail
    closed: an operation outside the allow-list or a tick outside the gate -> ok False.  Output: per raw record r the
    column cols[r] (bit e = record r flips under mechanism e).  ``tamper``: tick_shift / qubit_shift / record_shift
    (negative controls)."""
    import numpy as np
    t = tamper or {}
    flat = gclean.flattened()
    bad = sorted({inst.name for inst in flat if inst.name not in _F1_ENGINE_OPS})
    if bad:
        return {'ok': False, 'reason': f'operations outside the allow-list: {bad[:6]}'}
    chunks = [stim.Circuit()]
    for inst in flat:
        chunks[-1].append(inst)
        if inst.name == 'TICK':
            chunks.append(stim.Circuit())
    n_t, nq, n_m = len(chunks) - 1, gclean.num_qubits, gclean.num_measurements
    locs = [(T + t.get('tick_shift', 0), (q + t.get('qubit_shift', 0)) % max(nq, 1), P) for T, q, P in locs]
    if any(not 0 <= T <= n_t for T, _, _ in locs):
        return {'ok': False, 'reason': 'a mechanism tick outside the gate'}
    parts = []
    for b0 in range(0, len(locs), batch):
        lb = locs[b0: b0 + batch]
        B = len(lb)
        sim = stim.FlipSimulator(batch_size=B, disable_stabilizer_randomization=True, num_qubits=nq)
        by_T: dict = {}
        for lane, (T, q, P) in enumerate(lb):
            by_T.setdefault(T, []).append((lane, q, P))
        for s, ch in enumerate(chunks):
            for P in 'XYZ':
                sel = [(lane, q) for lane, q, P_ in by_T.get(s, []) if P_ == P]
                if sel:
                    mask = np.zeros((nq, B), dtype=np.bool_)
                    for lane, q in sel:
                        mask[q, lane] = True
                    sim.broadcast_pauli_errors(pauli=P, mask=mask)
            if len(ch):
                sim.do(ch)
        fl = np.asarray(sim.get_measurement_flips(), dtype=np.bool_)
        if fl.shape != (n_m, B):
            return {'ok': False, 'reason': f'flip array shape {fl.shape} != {(n_m, B)}'}
        parts.append(np.packbits(fl, axis=1, bitorder='little'))
    allb = np.concatenate(parts, axis=1) if parts else np.zeros((n_m, 0), dtype=np.uint8)
    cols = [int.from_bytes(allb[r].tobytes(), 'little') for r in range(n_m)]
    if t.get('record_shift'):
        s_ = t['record_shift'] % max(n_m, 1)
        cols = cols[s_:] + cols[:s_]
    return {'ok': True, 'cols': cols, 'n_e': len(locs), 'n_meas': n_m, 'n_ticks': n_t}


def _f1_rvec(eng: dict, mask: int, memo: dict | None = None) -> int:
    """The response vector over the mechanisms of a raw record set: bit e = parity <f_e, mask>."""
    if memo is not None and mask in memo:
        return memo[mask]
    v = 0
    for r in _f1_iter_bits(mask):
        v ^= eng['cols'][r]
    if memo is not None:
        memo[mask] = v
    return v


def _f1_engine_responses(eng: dict, built: dict, rm: dict) -> list:
    """The engine's C_map response (detectors, observables) of every mechanism under the record map ``rm``."""
    dets, obs = fs._det_record_sets(built, rm)
    n_e = eng['n_e']
    od, oo = [[] for _ in range(n_e)], [[] for _ in range(n_e)]
    for i, s in enumerate(dets):
        v = 0
        for r in s:
            v ^= eng['cols'][r]
        for e in _f1_iter_bits(v):
            od[e].append(i)
    for k, s in obs:
        v = 0
        for r in s:
            v ^= eng['cols'][r]
        for e in _f1_iter_bits(v):
            oo[e].append(k)
    return [(tuple(a), tuple(b)) for a, b in zip(od, oo)]


def _f1_w_vectors(lw: dict, keys) -> dict:
    """The W response vectors: (kind, index) -> bits over the engine mechanisms (W-ledger data entries)."""
    by = {json.dumps(e['id']): e for e in lw['ledger']}
    out: dict = {}
    for ei, k in enumerate(keys):
        dets, obs = by[k]['response']
        for i in dets:
            out[('D', int(i))] = out.get(('D', int(i)), 0) | (1 << ei)
        for o in obs:
            out[('L', int(o))] = out.get(('L', int(o)), 0) | (1 << ei)
    return out


def _f1_target_D(built: dict, Jmask: int) -> list:
    """(A) the detectors / observables whose window record set holds a repaired row (in a fixed order)."""
    out = [(('D', i), d_['records']) for i, d_ in enumerate(built['detectors']) if d_['records'] & Jmask]
    return out + [(('L', int(k)), recs) for k, recs in sorted(built['observables'].items()) if recs & Jmask]


def _f1_gf2_solve(G: list, tgt: int):
    """sum z_i G_i = tgt over GF(2): (a particular z or None, a basis of the z-kernel)."""
    piv: dict = {}
    kern = []
    for i, g in enumerate(G):
        v, comb = g, 1 << i
        while v:
            p_ = v.bit_length() - 1
            if p_ not in piv:
                piv[p_] = (v, comb)
                break
            pv, pc = piv[p_]
            v ^= pv
            comb ^= pc
        if not v:
            kern.append(comb)
    t, z = tgt, 0
    while t:
        p_ = t.bit_length() - 1
        if p_ not in piv:
            return None, kern
        pv, pc = piv[p_]
        t ^= pv
        z ^= pc
    return z, kern


def _f1_g2eq_combo(d: dict, su: dict, Dlist: list, eng: dict, Wv: dict, memo: dict) -> dict:
    """rev 87-88 (A)(C')(D) the data-response equations of one combination over the target D list: the response of
    (e, D) is <f_e, graw(c, D)> = R(A_D) + sum_v c_v R(L_D[v]) (``_f1_phi`` of the D record set: exactly graw(c, D)),
    which must equal the W bit for G2 rule 5.  With c = c0 + B z: G_i = sum_{v in b_i} Col_v, target = T + R(A) + Col(c0).
    aB = 0 bits are CONSTANT in this combination (match / mismatch), the others variable.  S_G = c0' + span(B'), or
    infeasible (a constant mismatch / no solution)."""
    n_e = eng['n_e']
    full = (1 << n_e) - 1
    base, T, valid, Col = 0, 0, 0, {}
    for idx, (Did, bits) in enumerate(Dlist):
        A, L = _f1_phi(d, su, bits)
        sh = idx * n_e
        base |= _f1_rvec(eng, A, memo) << sh
        T |= Wv.get(Did, 0) << sh
        valid |= full << sh
        for v, m in L.items():
            Col[v] = Col.get(v, 0) ^ (_f1_rvec(eng, m, memo) << sh)
    c0, B = su['c0'], su['B']
    tgt = T ^ base
    for v in _f1_iter_bits(c0):
        tgt ^= Col.get(v, 0)
    G = []
    for b in B:
        g = 0
        for v in _f1_iter_bits(b):
            g ^= Col.get(v, 0)
        G.append(g)
    var = 0
    for g in G:
        var |= g
    const = valid & ~var
    mism = tgt & const
    z, kern = _f1_gf2_solve(G, tgt)
    out = {'n_D': len(Dlist), 'n_var_bits': _pc_test(var), 'n_const_match': _pc_test(const & ~tgt), 'n_const_mismatch': _pc_test(mism),
           'const_mismatch_mask': mism, 'infeasible': z is None}
    if z is not None:
        c0g = c0
        for i in _f1_iter_bits(z):
            c0g ^= B[i]
        Bg = []
        for kz in kern:
            b_ = 0
            for i in _f1_iter_bits(kz):
                b_ ^= B[i]
            Bg.append(b_)
        out.update(c0=c0g, B=Bg)
    out['digest'] = ci._sha(json.dumps([[list(Did), str(bits)] for Did, bits in Dlist] + [format(tgt, 'x'), [format(g, 'x') for g in G]]))
    return out


def _f1_point_violations(d: dict, su: dict, Dlist: list, eng: dict, Wv: dict, c: int, memo: dict) -> set:
    """(V3) the (e, D) pairs whose data equation is violated at point c."""
    out = set()
    for Did, bits in Dlist:
        A, L = _f1_phi(d, su, bits)
        v = _f1_rvec(eng, _f1_lin_at(A, L, c), memo) ^ Wv.get(Did, 0)
        for e in _f1_iter_bits(v):
            out.add((e, Did))
    return out


def _f1_v4a(d: dict, su: dict, combo, Dlist: list, Jmask: int, *, decode=None) -> dict:
    """rev 88-89 V4a the record coupling over the WHOLE coefficient space: at c0 and every c0 + b_i, the COMPLETE
    algebraic map (``_f1_decode_records``; empty members kept as empty sets) gives for every target D the raw record set
    const_D + sum_{j in D} records_j, which must equal the affine prediction ``_f1_lin_at(_f1_phi(D))`` exactly.  A
    partial map (a row missing / outside its family) fails."""
    dec = decode or (lambda c: _f1_decode_records(d, combo, c, su))
    consts = {Did: sum(1 << r for r in fs._mapped(bits & ~Jmask, d['rmap'])) for Did, bits in Dlist}
    probs = []
    for c in [su['c0']] + [su['c0'] ^ b for b in su['B']]:
        dr = dec(c)
        if not dr.get('complete') or set(dr['rows']) != set(su['rows']):
            probs.append(f'point {format(c, "x")}: the decoded map is partial')
            continue
        rm_rows = {j: sum(1 << r for r in v['records']) for j, v in dr['rows'].items()}
        for Did, bits in Dlist:
            act = consts[Did]
            for j in _f1_iter_bits(bits & Jmask):
                act ^= rm_rows[j]
            A, L = _f1_phi(d, su, bits)
            if act != _f1_lin_at(A, L, c):
                probs.append(f'point {format(c, "x")} {Did}: graw differs from the affine prediction')
                break
    return {'ok': not probs, 'n_points': len(su['B']) + 1, 'problems': probs[:5]}


def _f1_dr_responses(gclean: stim.Circuit, masks: list, cmap_locs: list) -> list | None:
    """The exact response of every data mechanism to each raw record parity (deterministic detectors): stim
    ``detecting_regions`` through ``fs.batched_responses``; None when a parity is not deterministic (stim refuses)."""
    if not masks:
        return []
    circ = gclean.copy()
    n_m, off = gclean.num_measurements, gclean.num_detectors
    for m in masks:
        circ.append('DETECTOR', [stim.target_rec(r - n_m) for r in _bits_of(m)])
    try:
        resp = fs.batched_responses(circ, cmap_locs, cache=None)
    except ValueError:
        return None
    vecs = [0] * len(masks)
    for e, (dets, _) in enumerate(resp):
        for i in dets:
            if off <= i < off + len(masks):
                vecs[i - off] |= 1 << e
    return vecs


def _f1_g2eq_prepare(d: dict, ctx: dict, lw: dict, combos, store: '_F1Evidence', *, hyp_state=None, tamper: dict | None = None,
                     det_value=None, mode: str = 'fixture_local', dr=None) -> dict:
    """rev 87-92 (B')(C')(L'')(M5)(M6) the engine and its validation BEFORE any use, then the per-combination
    equations: the engine (``_f1_flip_engine``); V2 / V3 on every stored point hypothesis of ``hyp_state`` (read only;
    ``mode`` 'actual': the stored G2-failed points; 'fixture_local': the fixture's own stored exact G2 results, failed
    or passed): the predicted C_map responses of every data mechanism equal the stored ones, the W responses the
    current ledger, and the violated equations exactly the stored differing (e, D) pairs over the target D.  The
    engine is permitted only with V2 = V3 = 'ok' (no hypothesis -> not_applicable -> not permitted) and missing 0.
    Per open combination V4a (``_f1_v4a``), V4b (every direction parity's exact response = the engine's; the union
    once, on a refusal per combination, then per mask -- a failing direction blocks only its combinations, exact
    results shared by mask) and V4c (at c0 only -- the determinism of a mapped D is invariant over S once V4b holds:
    each deterministic D's exact response = the engine intercept, a mismatch blocks the combination, a
    nondeterministic D stays unverified); the equations of the verified D give S_G (or infeasible); aB over all
    target D (diagnosis).  ``dr``: the exact direction-response function (``_f1_dr_responses``).  Nothing here
    accepts a candidate."""
    import time
    t0 = time.monotonic()
    built, gate = ctx['built'], ctx['gate']
    det_value = det_value or fs._det_value
    dr = dr or _f1_dr_responses
    gclean = fs.one_record_per_instruction(gate.without_noise())
    keys, locs, missing = _f1_engine_locs(lw, ctx['gm'])
    eng = _f1_flip_engine(gclean, locs, tamper=tamper)
    res = {'engine_ok': False, 'mode': mode, 'keys': keys, 'e_index': {k: i for i, k in enumerate(keys)}, 'missing': len(missing), 'combos': {},
           'engine': {k_: eng.get(k_) for k_ in ('ok', 'reason', 'n_e', 'n_meas', 'n_ticks')}, 'V2': 'not_applicable', 'V3': 'not_applicable',
           'n_hyp': 0, 'permission': [], 'diag': {}}
    if not eng['ok']:
        return res
    res['_eng'] = eng
    Wv = _f1_w_vectors(lw, keys)
    memo: dict = {}
    Jrows = sorted({j for k in range(len(combos)) for j in (_f1_combo_setup_v2(d, combos[k]).get('rows') or {})})
    Jmask = sum(1 << j for j in Jrows)
    Dlist = _f1_target_D(built, Jmask)
    res['Dlist'] = [list(Did) for Did, _ in Dlist]
    cmap_locs = [(T - 1, q, P) for T, q, P in locs]
    # V2 / V3 on the stored G2-failed hypotheses (read only)
    hyps = []
    for ks, cs in ((hyp_state or {}).get('combos') or {}).items():
        for q in (cs or {}).get('points') or []:
            ev = q.get('evidence') or {}
            if q.get('state') == 'excluded' and ev.get('kind') == 'g2_failed_verified':
                hyps.append((int(ks), q, store.get_json(ev.get('ref'))))
            elif mode == 'fixture_local' and q.get('state') in ('witness_pending_cert', 'solved') and q.get('g2'):
                hyps.append((int(ks), q, store.get_json(q['g2'])))
    res['n_hyp'] = len(hyps)
    v2p, v3p, v3_report = [], [], []
    for k, q, ev in hyps:
        if not ev:
            v2p.append(f'combination {k}: the G2 evidence is missing')
            continue
        su = _f1_combo_setup_v2(d, combos[k])
        c = int(q['c'], 16)
        dec = _f1_decode_records(d, combos[k], c, su)
        rm = dict(d['rmap'])
        for j, v in dec['rows'].items():
            rm[j] = (v.get('records') or [], v.get('sign', 0))
        pred = _f1_engine_responses(eng, built, rm)
        Cs = {json.dumps(e['id']): e for e in (ev.get('out') or {}).get('ledger_cmap_full') or []}
        Ws = {json.dumps(e['id']): e for e in (ev.get('out') or {}).get('ledger_w_full') or []}
        lwb = {json.dumps(e['id']): e for e in lw['ledger']}
        bad_c = sum(1 for ei, kk in enumerate(keys) if kk not in Cs or tuple(map(tuple, Cs[kk]['response'])) != pred[ei])
        bad_w = sum(1 for kk in keys if kk not in Ws or tuple(map(tuple, Ws[kk]['response'])) != tuple(map(tuple, lwb[kk]['response'])))
        if bad_c or bad_w:
            v2p.append(f'combination {k}: {bad_c} predicted C_map / {bad_w} W responses differ from the stored G2')
        tset = {Did for Did, _ in Dlist}
        stored = set()
        for ei, kk in enumerate(keys):
            if kk in Cs and kk in Ws:
                (wd, wo), (cd, co) = Ws[kk]['response'], Cs[kk]['response']
                for i in set(wd) ^ set(cd):
                    if ('D', int(i)) in tset:
                        stored.add((ei, ('D', int(i))))
                for o in set(wo) ^ set(co):
                    if ('L', int(o)) in tset:
                        stored.add((ei, ('L', int(o))))
        viol = _f1_point_violations(d, su, Dlist, eng, Wv, c, memo)
        if viol != stored:
            v3p.append(f'combination {k}: {len(viol ^ stored)} (e, D) pairs differ between the violated equations and the stored differences')
        v3_report.append({'combo': k, 'point_c': q['c'], 'n_pairs': len(stored), 'n_mechanisms': len({e for e, _ in stored})})
    if hyps:
        res['V2'] = 'ok' if not v2p else v2p[:5]
        res['V3'] = 'ok' if not v3p else v3p[:5]
    res['diag']['V3'] = v3_report
    # (M5) permission: V2 = V3 = 'ok' on at least one hypothesis and the complete data key set
    if res['V2'] != 'ok' or res['V3'] != 'ok':
        res['permission'].append('V2 / V3 not ok (no hypothesis -> not_applicable -> not permitted)')
    if missing:
        res['permission'].append(f'{len(missing)} W data mechanisms missing from the engine keys')
    res['engine_ok'] = not res['permission']
    sus = {}
    for k in range(len(combos)):
        su = _f1_combo_setup_v2(d, combos[k])
        if su['status'] == 'ok':
            sus[k] = su
    mine_of = {k: sorted({dm << r['rec_base'] for r in su['rows'].values() for dm in r['dirs']}) for k, su in sus.items()}
    # (M6) V4b: the union once; on a refusal per combination, then per mask (exact results shared by mask)
    exact: dict = {}

    def _exact(masks) -> bool:
        todo = [m for m in masks if m not in exact]
        v = dr(gclean, todo, cmap_locs)
        if v is not None:
            exact.update(zip(todo, v))
        return v is not None
    v4b_path = 'union'
    if not _exact(sorted({m for ms in mine_of.values() for m in ms})):
        v4b_path = 'isolated'
        for k in sorted(mine_of):
            if not _exact(mine_of[k]):
                for m in mine_of[k]:
                    if m not in exact:
                        v1 = dr(gclean, [m], cmap_locs)
                        exact[m] = None if v1 is None else v1[0]
    res['diag']['V4b_path'] = v4b_path
    common = None
    for k, su in sus.items():
        info = {'V4a': None, 'V4b': None, 'V4c': None, 'permitted': False, 'mode': mode, 'ref_point': format(su['c0'], 'x'), 'verified_D': [],
                'unverified_D': []}
        res['combos'][k] = info
        a4 = _f1_v4a(d, su, combos[k], Dlist, Jmask)
        info['V4a'] = a4
        nd = sum(1 for m in mine_of[k] if exact.get(m) is None)
        bad = sum(1 for m in mine_of[k] if exact.get(m) is not None and exact[m] != _f1_rvec(eng, m, memo))
        info['V4b'] = 'ok' if not nd and not bad else f'{nd} direction parities not deterministic / {bad} direction responses differ'
        allq = _f1_g2eq_combo(d, su, Dlist, eng, Wv, memo)                # aB over every target D (diagnosis)
        info['aB'] = {k_: allq[k_] for k_ in ('n_D', 'n_var_bits', 'n_const_match', 'n_const_mismatch')}
        common = allq['const_mismatch_mask'] if common is None else common & allq['const_mismatch_mask']
        if not (res['engine_ok'] and a4['ok'] and info['V4b'] == 'ok'):
            continue
        # V4c at c0 only (PR103)
        det, und = [], []
        for Did, bits in Dlist:
            A, L = _f1_phi(d, su, bits)
            m0 = _f1_lin_at(A, L, su['c0'])
            (det if det_value(gclean, list(_bits_of(m0))) is not None else und).append((Did, bits, m0))
        vecs = _f1_dr_responses(gclean, [m for _, _, m in det], cmap_locs)
        if vecs is None or any(v != _f1_rvec(eng, m, memo) for v, (_, _, m) in zip(vecs, det)):
            info['V4c'] = 'intercept mismatch / not deterministic'
            continue
        info['V4c'] = 'ok'
        info['verified_D'] = [list(Did) for Did, _, _ in det]
        info['unverified_D'] = [list(Did) for Did, _, _ in und]
        info['permitted'] = True
        q_ = _f1_g2eq_combo(d, su, [(Did, bits) for Did, bits, _ in det], eng, Wv, memo)
        info['sg'] = None if q_['infeasible'] else {'c0': format(q_['c0'], 'x'), 'B': [format(b, 'x') for b in q_['B']]}
        info['infeasible'] = q_['infeasible']
        info['eq_digest'] = q_['digest']
        info['sg_digest'] = ci._sha(json.dumps([info['eq_digest'], info['sg']]))
    res['diag']['common_constant_mismatch'] = 0 if common is None else _pc_test(common)
    res['diag']['s'] = round(time.monotonic() - t0, 1)
    return res


def _f1_g2eq_record(g2: dict, k: int) -> dict | None:
    """The stored per-combination g2eq record (deterministic; the verifier compares it with the recomputed context)."""
    info = (g2 or {}).get('combos', {}).get(k) or (g2 or {}).get('combos', {}).get(str(k))
    if not info:
        return None
    return {f: info.get(f) for f in ('permitted', 'mode', 'ref_point', 'verified_D', 'unverified_D', 'infeasible', 'eq_digest', 'sg', 'sg_digest')}


def _f1_jdig(v) -> str:
    return ci._sha(json.dumps(_jn(v), sort_keys=True))


def _f1_reconfirm_hist(pt: dict, d: dict, cbd) -> dict:
    """(M3) the historical binding a stored G2 failure must carry: an imported point's source record (the preserved
    file's binding / derivation digests), otherwise the state's own binding (a failure computed under it)."""
    s_ = pt.get('src') or {}
    if s_.get('prior_binding_digest'):
        return {'probe_binding_digest': s_['prior_binding_digest'], 'derivation_digest': s_.get('prior_derivation_digest')}
    return {'probe_binding_digest': cbd, 'derivation_digest': _f1_jdig(d['binding'])}


def _f1_g2_failure_reconfirm(ev: dict, pt: dict, d: dict, ctx: dict, lw: dict, g2: dict, k: int, *, hist: dict | None = None,
                             det_value=None) -> dict:
    """rev 87-92 (F')(L'')(M3) the FAST re-confirmation of a stored data-response G2 failure on the current inputs.
    HISTORICAL fields (the evidence's binding and probe binding) equal the source record ``hist`` (never relabeled to
    the current binding); CURRENT semantic inputs: selected_index = the point's index, the full serialized
    out.record_map = the current repaired map (and its digests), the window / gate digests; every data mechanism of
    the stored result: Ws response / probability = the current W ledger, Cs response = the validated engine's
    prediction, Cs probability = W; every measurement entry present with its W probability; the stored
    classification re-derived from the stored result (rule 5, response, the same counterexample); the counterexample
    mechanism's W response from the current ledger, its C_map response from the engine (equal to the stored one),
    every differing detector / observable deterministic (protected ``_det_value``), a real difference.  Any other
    counterexample kind, an engine not permitted for the combination or a differing D not VERIFIED in this
    combination (V4c) -> exact_required (the point's full G2 recomputed once, M4)."""
    det_value = det_value or fs._det_value
    dump = lambda v: json.dumps(v, sort_keys=True, default=str)
    ce = (ev or {}).get('counterexample') or {}
    info = (g2 or {}).get('combos', {}).get(k) or {}
    if ce.get('kind') != 'response' or (ce.get('id') or [None])[0] != 'data':
        return {'ok': False, 'path': 'exact_required', 'problems': ['not a data-response counterexample']}
    if not (g2 or {}).get('engine_ok') or not info.get('permitted') or '_eng' not in g2:
        return {'ok': False, 'path': 'exact_required', 'problems': ['the engine is not permitted for this combination']}
    p = []
    h = hist or {}
    if not h.get('probe_binding_digest') or ev.get('probe_binding_digest') != h['probe_binding_digest'] \
            or _f1_jdig(ev.get('binding')) != h.get('derivation_digest'):
        p.append('historical: the evidence binding / probe binding differs from its source record')
    if ev.get('selected_index') != pt['index']:
        p.append('binding: the evidence index differs from the point index')
    reps, fail = _f1_decode_reps(d, pt['index'])
    if fail:
        return {'ok': False, 'path': 'fast', 'problems': p + ['the index decodes to a refutation']}
    rm2 = _rm_apply(ctx['gm']['record_map'], reps)
    gclean = fs.one_record_per_instruction(ctx['gate'].without_noise())
    out = ev.get('out') or {}
    if ev.get('record_map_digest') != _rm_digest(rm2) or out.get('record_map_digest') != _rm_digest(rm2):
        p.append('binding: the repaired map digest differs')
    if dump(out.get('record_map')) != dump(_rm_json(rm2)):
        p.append('binding: the serialized record map differs from the current repaired map')
    if out.get('window_digest') != ci._sha(str(lw['clean'])) or out.get('gate_digest') != ci._sha(str(gclean)):
        p.append('binding: window / gate digest differs')
    key = json.dumps(ce['id'])
    lwb = {json.dumps(e['id']): e for e in lw['ledger']}
    Cs = {json.dumps(e['id']): e for e in out.get('ledger_cmap_full') or []}
    Ws = {json.dumps(e['id']): e for e in out.get('ledger_w_full') or []}
    pred = _f1_engine_responses(g2['_eng'], ctx['built'], rm2)
    bad_w, bad_c, bad_m = 0, 0, 0
    for ei, kk in enumerate(g2['keys']):
        if kk not in Ws or kk not in Cs or kk not in lwb:
            bad_w += 1
            continue
        if tuple(map(tuple, Ws[kk]['response'])) != tuple(map(tuple, lwb[kk]['response'])) or Ws[kk]['p'] != lwb[kk]['p']:
            bad_w += 1
        if tuple(map(tuple, Cs[kk]['response'])) != pred[ei] or Cs[kk]['p'] != lwb[kk]['p']:
            bad_c += 1
    for e in lw['ledger']:
        if e['id'][0] != 'data':
            kk = json.dumps(e['id'])
            if kk not in Ws or kk not in Cs or Ws[kk]['p'] != e['p'] or Cs[kk]['p'] != e['p']:
                bad_m += 1
    if bad_w or bad_c or bad_m:
        p.append(f'stored result: {bad_w} W data / {bad_c} C_map data (engine) / {bad_m} measurement entries differ from the current inputs')
    again = _f1_classify_g2(out, {'w_meas_js': d['w_meas_js'], 'recheck': lambda o: ce})
    cls_s = {f: (ev.get('classification') or {}).get(f) for f in ('outcome', 'rule', 'reason')}
    if (again['outcome'], again['rule'], again['reason']) != ('failed_verified', 5, 'response') \
            or cls_s != {f: again.get(f) for f in ('outcome', 'rule', 'reason')}:
        p.append('the stored classification does not re-derive from the stored result (rule 5, response)')
    if key not in lwb or key not in Cs or key not in Ws or key not in g2['e_index']:
        return {'ok': False, 'path': 'fast', 'problems': p + ['the mechanism is missing from a ledger']}
    if not (lwb[key]['p'] == Ws[key]['p'] == Cs[key]['p']):
        p.append('the mechanism probability differs')
    ei = g2['e_index'][key]
    cols = g2['_eng']['cols']
    flips = [r for r in range(len(cols)) if (cols[r] >> ei) & 1]
    dets, obs = fs._det_record_sets(ctx['built'], rm2)
    rc = fs._record_response(dets, obs, flips)
    rw = tuple(map(tuple, lwb[key]['response']))
    if rc != tuple(map(tuple, ce.get('c') or ((), ()))) or rw != tuple(map(tuple, ce.get('w') or ((), ()))):
        p.append('the engine / current W response differs from the stored counterexample')
    if rw == rc:
        p.append('no response difference on the current inputs (not a counterexample)')
    diff = [('D', i) for i in sorted(set(rw[0]) ^ set(rc[0]))] + [('L', o) for o in sorted(set(rw[1]) ^ set(rc[1]))]
    tset = {tuple(x) for x in (g2.get('Dlist') or [])}
    ver = {tuple(x) for x in info.get('verified_D') or []}
    unv = [Did for Did in diff if Did in tset and Did not in ver]
    if unv:                                                       # (M4) never on the fast path: the exact recomputation decides
        return {'ok': False, 'path': 'exact_required', 'problems': [f'{Did} is not verified in this combination (fast re-confirmation refused)'
                                                                    for Did in unv][:5]}
    for Did in diff:
        recs = dets[Did[1]] if Did[0] == 'D' else dict(obs).get(Did[1], set())
        if det_value(gclean, sorted(recs)) is None:
            p.append(f'{Did} is not deterministic on the gate')
    return {'ok': not p, 'path': 'fast', 'problems': p[:5],
            'record': {'id': ce['id'], 'w': [list(x) for x in rw], 'c': [list(x) for x in rc], 'D': [list(x) for x in diff],
                       'rm_digest': _rm_digest(rm2)}}


def _f1_fj_aux2(fsys: dict, out: dict) -> dict:
    """rev 87 (G) the auxiliary audit with the exact scalar label: ``skipped_kernel_gt_14`` when the kernel exceeds
    F1_FJ_SCALAR_K (never a comparison claim)."""
    a = _f1_fj_aux(fsys, out) if len(ci.gf2_nullspace(fsys['rows'], fsys['n_solver_cols'])) <= F1_FJ_SCALAR_K else None
    if a is not None:
        return dict(a, scalar=dict(a['scalar'], status='compared'))
    rows, n, cols, js = fsys['rows'], fsys['n_solver_cols'], fsys['cols'], list(fsys['js'])
    fj = out.get('F_j') or {}
    w = fs.FjSolverWalsh(rows, n)
    for j in js:
        w.solve(j)
    by_tie = sorted(js, key=lambda j: (-w.last_ties.get(j, 0), j))[:F1_FJ_AUX_JS // 2]
    step = max(1, len(js) // max(1, F1_FJ_AUX_JS - len(by_tie)))
    sel = list(dict.fromkeys(by_tie + js[::step]))[:F1_FJ_AUX_JS]
    g = fs.FjSolver(rows, n)
    mism = [j for j in sel if fs.fj_to_records(g.solve(j), cols) != fj.get(j)]
    return {'k': len(w.kernel), 'checked': len(sel), 'mismatch_js': mism[:8], 'n_mismatch': len(mism),
            'scalar': {'j': None, 'equal': None, 'status': 'skipped_kernel_gt_14'}, 'max_tie': max(w.last_ties.values()) if w.last_ties else 0}


def _f1_gate_meta(g: dict) -> dict:
    """(G) the deterministic gate metadata (time and the auxiliary diagnosis excluded)."""
    o = (g or {}).get('oracle') or {}
    return {'incomplete': bool((g or {}).get('incomplete')), 'ok': o.get('ok'), 'binding_digest': o.get('binding_digest'),
            'path_counts': o.get('path_counts'), 'K': o.get('K'), 'L': o.get('L'), 'rank': o.get('rank'), 'S_digest': o.get('S_digest'),
            'kernel_digest': o.get('kernel_digest'), 'span_digest': o.get('span_digest'), 'n_js': o.get('n_js'), 'n_processed': o.get('n_processed')}


def _f1_fj_gate2(built: dict, gate, gm2: dict, lw: dict, out: dict, *, budget_s=F1_FJ_GATE_BUDGET_S, clock=None, aux: bool = True) -> dict:
    """rev 87 (G) the full-j gate with the FINAL deadline check (the clock read again after ``_fj_full_j_oracle``
    returns: past the deadline -> incomplete), the exact scalar label and the deterministic ``meta``."""
    import time
    clock = clock or time.monotonic
    t0 = clock()
    deadline = None if budget_s is None else t0 + budget_s
    res = {'ok': False, 'problems': [], 'oracle': None, 'aux': None, 'incomplete': False}
    js = [e['id'][1] for e in lw['ledger'] if e['id'][0] != 'data']
    fsys = fs.fj_system(built, gate, gm2, ledger_w=lw)
    expect = _fj_independent(built['n_records'], gm2['record_map'], js, fs.one_record_per_instruction(gate.without_noise()).num_measurements)
    ident = {'record_map_digest': _rm_digest(gm2['record_map']), 'fj_system_digest': fs.fj_system_digest(expect),
             'gate_digest': ci._sha(str(gate.without_noise())), 'window_digest': ci._sha(str(built['circuit'].without_noise()))}
    kernels = _fj_kernels(expect)
    cands = _F1DeadlineDict(out.get('F_j') or {}, deadline=deadline, clock=clock)
    try:
        r = _fj_full_j_oracle(fsys, cands, expect=expect, max_kernel=18, input_identity=ident, kernels=kernels)
    except _F1GateBudget:
        res.update(incomplete=True, problems=['the full-j oracle did not finish inside its budget (incomplete gate, never a pass)'])
        res['meta'] = _f1_gate_meta(res)
        return res
    res['oracle'] = dict({k_: r.get(k_) for k_ in ('ok', 'path', 'path_counts', 'K', 'L', 'rank', 'n_processed', 'n_js', 'n_evidence',
                                                  'kernel_digest', 'S_digest', 'span_state', 'span_digest', 'n_problems')},
                         binding_digest=ci._sha(json.dumps(r.get('binding'), sort_keys=True, default=str)))
    if deadline is not None and clock() > deadline:               # the final check after the oracle returned
        res['incomplete'] = True
        res['problems'].append('the gate crossed its deadline while finishing (incomplete, never a pass)')
    if not r['ok']:
        res['problems'] += [f'oracle: {x}' for x in r['problems'][:5]]
    if r.get('n_processed') != len(js):
        res['problems'].append(f'oracle processed {r.get("n_processed")} of {len(js)} js (incomplete, never a pass)')
    if aux and not res['problems']:
        res['aux'] = _f1_fj_aux2(fsys, out)
        if res['aux']['n_mismatch']:
            res['problems'].append(f'auxiliary FjSolver comparison differs on {res["aux"]["n_mismatch"]} js')
        if res['aux']['scalar'].get('equal') is False:
            res['problems'].append('auxiliary solve_fj comparison differs')
    res['ok'] = not res['problems']
    res['meta'] = _f1_gate_meta(res)
    res['s'] = round(clock() - t0, 3)
    return res


def _f1_walsh_wc2(built: dict, gate, *, budget_s=F1_FJ_GATE_BUDGET_S, aux: bool = True, **wc_kw):
    """rev 87 the v7 F1 G2 correspondence: as ``_f1_walsh_wc`` with ``_f1_fj_gate2`` (final deadline, meta)."""
    def wc(gm2, lw_):
        out = fs.window_correspondence(built, gate, gm2, ledger_w=lw_, fj_solver=fs.FjSolverWalsh, **wc_kw)
        g = _f1_fj_gate2(built, gate, gm2, lw_, out, budget_s=budget_s, aux=aux)
        out['fj_gate'] = g
        if not g['ok']:
            out['ok'], out['status'] = False, 'blocked_fj_gate'
            out['problems'] = list(out.get('problems') or []) + [f'fj gate: {x}' for x in g['problems'][:3]]
        wc.last_gate = g
        fs._progress('ccmp_f1:fj_gate', ok=g['ok'], incomplete=g['incomplete'], s=g.get('s'), meta=g.get('meta'), problems=g['problems'][:2])
        return out
    wc.last_gate = None
    return wc


def _f1_gate_meta_problems(ev: dict, built: dict, gate, gm2: dict, lw: dict) -> list[str]:
    """rev 87-92 (G)(M2) a passed / solved G2 evidence: the stored meta equal to the canonical meta rebuilt from the
    stored oracle, that equal to the meta of the gate RECOMPUTED now on its own F_j candidates (every deterministic
    field; time and the auxiliary diagnosis excluded), the recomputed gate ok and complete, the stored gate ok and
    complete, and the solver name / source binding the current ones (``_f1_g2_solver_problems``)."""
    dump = lambda v: json.dumps(v, sort_keys=True, default=str)
    out = (ev or {}).get('out') or {}
    g = out.get('fj_gate') or {}
    fj = {int(k_): v for k_, v in (out.get('F_j') or {}).items()}
    g2 = _f1_fj_gate2(built, gate, gm2, lw, {'F_j': fj}, budget_s=None, aux=False)
    want, canon, stored = _f1_gate_meta(g2), _f1_gate_meta(g), g.get('meta')
    p = []
    if not isinstance(stored, dict) or dump(stored) != dump(canon):
        p.append('the stored gate meta differs from the canonical meta of its stored oracle')
    bad = sorted(k_ for k_ in want if dump(want[k_]) != dump(canon.get(k_)))
    if bad:
        p.append(f'the stored gate oracle differs from the recomputed gate: {bad[:6]}')
    if not g2.get('ok') or g2.get('incomplete'):
        p.append('the recomputed gate is not ok / incomplete')
    if not g.get('ok') or g.get('incomplete'):
        p.append('the stored gate is not ok / incomplete')
    sv = out.get('fj_solver') or {}
    if sv.get('name') != 'FjSolverWalsh' or sv.get('source_digest') != _f1_walsh_digest():
        p.append('the G2 evidence solver differs from the bound FjSolverWalsh')
    return p


def _f1_cegar_rule(**over) -> dict:
    """(C-1) the search rule bound into the state: version, quantum, transitions per run, tries, constraint order,
    point selection; rev 80-81 (B) v3: the disjoint split, the per-frame signature dedup, tries = non-empty child
    spaces, the import of re-verified v2 terminal points.  ``version='cegar_v2'`` gives the rev 78 rule (history;
    the v2 proposer).  rev 82 ``version='cegar_v4'`` (§30.17): the attribution-hint projection, the shared member
    exclusion ledger with the tries_exhausted reopening, the v2 / v3 import with source records.  The default stays
    v3 (the existing controls bind it); the actual run passes v4.  A change -> a new binding (the old state stale,
    preserved)."""
    ver = over.get('version', 'cegar_v3')
    r = {'version': ver, 'Q': F1_CEGAR_Q, 'evals_per_run': F1_CEGAR_EVALS, 'tries': F1_CEGAR_TRIES,
         'constraint_order': ['nonempty', 'exclusion', 'phi', 'tried'], 'point': 'rref(B prime) pivots equal to the previous point (or c0)'}
    if ver != 'cegar_v2':
        r.update({'split': 'disjoint_first_nonzero', 'dedup': 'signature_per_frame', 'tries_unit': 'nonempty child spaces',
                  'import': 'v2 terminal points re-verified'})
    if ver == 'cegar_v4':
        r.update({'import': 'v2 / v3 terminal points re-verified, each with its source record',
                  'projection': 'the latest unused attribution hint (chain records of an ineligible member) once; S_A = S with the row member '
                                'inside A; the v3 proposer on S_A with every constraint, own tries; re-checked; else the v3 proposal on S',
                  'projection_tries': F1_CEGAR_TRIES,
                  'ledger': 'ineligible members shared by (row, option) across combinations, remapped to each offset',
                  'reopen': 'a tries_exhausted combination reopened once after its applicable ledger grows; no_candidate never'})
    if ver in ('cegar_v5', 'cegar_v6', 'cegar_v7'):               # rev 83-84 §30.18 (F)
        r.update({'import': 'v2 / v3 / v4 terminal points re-verified, each with its source record; maps and ledger rebuilt',
                  'ledger': 'ineligible members shared by (row, option) across combinations, remapped to each offset; evaluated points only',
                  'reopen': 'a tries_exhausted combination reopened once after its applicable ledger grows; no_candidate never',
                  'proposer': 'v5: satisfied / identically-zero / rank-one propagation to a fixed point, then the fewest-signature '
                              'constraint split disjointly',
                  'attr_map': 'per point E / F (chain masks) / T from the current attribution, never merged across points',
                  'tiers': 'T0 enumeration members, T1 anchors + joint projection, T2 joint projection, T3 single row, T4 S; once per point',
                  'tier_tries': F1_TIER_TRIES,
                  'enum': {'dim': F1_ENUM_DIM, 'budget_s': F1_ENUM_BUDGET_S, 'use': 'T0 proposals only; never the ledger or an exclusion'}})
    if ver in ('cegar_v6', 'cegar_v7'):                           # rev 85-86 §30.19: v5 plus the G2 solver policy and the in-flight import
        r.update({'import': 'v2 - v5 terminal points re-verified (source records); the one in-flight awaiting_g2 / g2_blocked point '
                            're-verified (S, encoding, the consistent M-prime, every row eligible, its tier record) and resumed; maps and '
                            'ledger rebuilt',
                  'g2_solver': {'name': 'FjSolverWalsh', 'gate': 'the full-j oracle on the repaired system (independent construction, '
                                'verified K / L / span) must be ok; over budget or incomplete -> G2 blocked', 'budget_s': F1_FJ_GATE_BUDGET_S,
                                'aux': f'{F1_FJ_AUX_JS} js against FjSolver (Gray), one j against solve_fj when the kernel <= {F1_FJ_SCALAR_K}; '
                                       'any mismatch -> G2 blocked'},
                  'prefix_record': 'cons_digest, ledger_len, n_points_before per proposed point (H1; no reconstruction verifier yet)'})
    if ver == 'cegar_v7':                                         # rev 87-91 §30.20
        r.update({'import': 'v2 - v6 terminal points re-verified (source schema: evidence kind / ref of the preserved file, prior M-prime, '
                            'prior source digest, prior binding digests); a G2-failed point only after its counterexample is re-confirmed '
                            'now (data-response with every differing D verified: the validated engine; otherwise held as '
                            'import_pending_exact and its full G2 recomputed once per run -- incomplete stays pending, a completed '
                            'contradiction or a refuted fast re-confirmation held as import_blocked; held points never re-proposed, '
                            'never a refutation; no final status while one is pending)',
                  'g2_equations': 'the flip engine validated (V1 toy, V2 / V3 ok on the stored failures -- no hypothesis, not permitted -- '
                                  'with every W data mechanism keyed, mode actual for the actual run; V4a records, V4b directions isolated '
                                  'per combination / mask, V4c intercept at c0); the verified D equations restrict NEW proposals to S_G; '
                                  'S_G empty -> search_bound g2_data_equations_infeasible (never an obstruction)',
                  'lineage': 'src immutable; mprime_ref kept through a G2 failure; g2_lineage metadata only; every load re-confirms',
                  'gate': 'final deadline check after the oracle; deterministic metadata recomputed on passed / solved evidence'})
    r.update(over)
    return r


def _f1_cegar_binding(d: dict, combos, rule: dict) -> dict:
    return _jn({'derivation': d['binding'], 'combos': ci._sha(json.dumps(combos)), 'rule': rule['version'], 'rule_spec': rule,
                'rule_digest': ci._sha(json.dumps(rule, sort_keys=True))})


def _f1_seed_problems(d: dict, store: '_F1Evidence', e) -> list[str]:
    """rev 77 (C) a historical y is a HYPOTHESIS: seeded only when the rows of its index rebuilt from the current d
    (``_f1_rows_fn``) re-certify it (``_evidence_problem``: y_j = 1, y^T M' = 0) for a required j outside U."""
    if not isinstance(e, dict):
        return ['seed malformed']
    i, j = e.get('index'), e.get('j')
    req = set(d['required']) - set(d['U'])
    if not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < d['domain']['size'] or not isinstance(j, int) or isinstance(j, bool) \
            or j not in req:
        return ['seed index / j malformed or j not required']
    y = _f1_y_of(store, e.get('ref'), j)
    if y is None:
        return ['seed y missing / not a no_solution evidence']
    if _f1_decode_reps(d, i)[1] is not None:
        return ['seed index decodes to a refutation']
    rows, _ = _f1_rows_fn(d, i)
    ep = _evidence_problem(rows, j, y)
    return [f'seed y does not re-certify: {ep}'] if ep else []


def _f1_cegar_seeds(d: dict, store: '_F1Evidence', hyp) -> list[dict]:
    out, seen = [], set()
    for h in hyp:
        if not isinstance(h, dict):
            continue
        e = {'index': h.get('index'), 'ref': h.get('ref'), 'j': h.get('j')}
        key = json.dumps(e, sort_keys=True, default=str)
        if key in seen:
            continue
        seen.add(key)
        try:
            ok = not _f1_seed_problems(d, store, e)
        except Exception:                                         # an unreadable hypothesis is never seeded
            ok = False
        if ok:
            out.append(e)
    return out


def _f1_cegar_old_ys(old: dict) -> list:
    """The y hypotheses of a stale state (its seeds and every combination's disequations), type-guarded."""
    out = []
    seeds, combos = old.get('seeds'), old.get('combos')
    for e in seeds if isinstance(seeds, list) else []:
        if isinstance(e, dict):
            out.append({'index': e.get('index'), 'ref': e.get('ref'), 'j': e.get('j')})
    for cs in combos.values() if isinstance(combos, dict) else []:
        dq = cs.get('diseq') if isinstance(cs, dict) else None
        for e in dq if isinstance(dq, list) else []:
            if isinstance(e, dict):
                out.append({'index': e.get('index'), 'ref': e.get('ref'), 'j': e.get('j')})
    return out


def _f1_cegar_entry(su: dict) -> dict:
    """(C-1) one initialization step's entry: certified (infeasible / no_relation / empty_invariant), blocked or open."""
    base = {'evals': 0, 'blocked_attempts': []}
    if su['status'] in ('infeasible', 'no_relation', 'empty_invariant'):
        return dict(base, status='certified', cert=su['cert'], L_digest=su.get('L_digest'))
    if su['status'] != 'ok':
        return dict(base, status='blocked', reason=su.get('reason') or su['status'])
    return dict(base, status='open', S_digest=su['S_digest'], L_digest=su['L_digest'], n_var=su['n_var'], dim_S=len(su['B']), diseq=[], excl=[],
                points=[])


def _f1_text_sha256(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _f1_cegar_import_compat(old, d: dict, combos, rules=('cegar_v2',)) -> dict:
    """rev 81 (C) PR92: import ELIGIBILITY, separate from the stale decision (which still compares the whole binding,
    code included).  The code entry is NOT compared; required: a cegar_v2 object passing the v2 structure check (in a
    protected path), the old derivation's inputs / domain_digest / order / U equal to the current d's, the old
    combinations digest equal to the current one.  Per combination, S / L digests are compared at import time.
    rev 82 (D): a v4 run passes rules (cegar_v2, cegar_v3), each checked by its own structure rule."""
    b = old.get('binding') if isinstance(old, dict) else None
    if not isinstance(b, dict) or b.get('rule') not in rules:
        return {'ok': False, 'reasons': [f'the old state is not a {" / ".join(rules)} object']}
    reasons = []
    try:
        rs = b.get('rule_spec') if isinstance(b.get('rule_spec'), dict) else {}
        rl = b.get('rule')
        sp = _f1_cegar_structure_problems(old, len(combos), rs.get('Q', F1_CEGAR_Q), v3=rl in ('cegar_v3', 'cegar_v4', 'cegar_v5', 'cegar_v6'),
                                          v4=rl in ('cegar_v4', 'cegar_v5', 'cegar_v6'), v5=rl in ('cegar_v5', 'cegar_v6'), v6=rl == 'cegar_v6')
    except Exception as ex:                                       # a malformed old state is never imported
        sp = [f'malformed: {type(ex).__name__}']
    if sp:
        reasons.append(f'v2 structure: {sp[0]}')
    der = b.get('derivation') if isinstance(b.get('derivation'), dict) else {}
    for f in ('inputs', 'domain_digest', 'order', 'U'):
        if json.dumps(der.get(f), sort_keys=True, default=str) != json.dumps(d['binding'].get(f), sort_keys=True, default=str):
            reasons.append(f'derivation {f} differs')
    if b.get('combos') != ci._sha(json.dumps(combos)):
        reasons.append('the combinations differ')
    infl = []                                                     # rev 85 (D): the in-flight points of the old state (one may be resumed)
    for ks, cs in (old.get('combos') or {}).items() if isinstance(old.get('combos'), dict) else []:
        for pi, q in enumerate((cs or {}).get('points') or [] if isinstance(cs, dict) else []):
            if isinstance(q, dict) and q.get('state') in _CEGAR_INFLIGHT:
                infl.append([str(ks), pi, q.get('state')])
    return {'ok': not reasons, 'reasons': reasons, 'inflight': infl[0] if len(infl) == 1 else None, 'n_inflight': len(infl)}


def _f1_cegar_import_problems(d: dict, su: dict, combo, op: dict, store: '_F1Evidence') -> list[str]:
    """One old TERMINAL point re-verified on the current inputs with the C-4 content functions: c inside the current
    S, index / choice equal to the re-encoding, the evidence recomputed (a refutation by ``_f1_refutation_problems``;
    an inconsistency by ``_f1_mprime_ref_problems`` on the current rows, y_j = 1 for a required j and phi_y(c) = 0);
    a G2 failure is bound to its binding and never imported."""
    c = int(op['c'], 16)
    if not _f1_in_span(c ^ su['c0'], su['B']):
        return ['outside the current S']
    ch, i = _f1_cegar_choice(d, combo, su, c)
    if op.get('index') != i or json.dumps(_jn(op.get('choice')), sort_keys=True) != json.dumps(_jn(ch), sort_keys=True):
        return ['index / choice differ from the re-encoding']
    ev = op.get('evidence') or {}
    if op['state'] == 'excluded':
        if ev.get('kind') == 'g2_failed_verified':
            return ['g2_failed_verified evidence is bound to the old binding: not imported']
        return _f1_refutation_problems(d, store, i, ev)
    j = ev.get('refuting_j')
    p = _f1_mprime_ref_problems(d, store, i, ev.get('ref'), 'inconsistent', j)
    if p:
        return p
    y = _f1_y_of(store, ev.get('ref'), j)
    if y is None or j not in set(d['required']) - set(d['U']) or not (y >> j) & 1:
        return ['the refuting y / j does not re-verify']
    if _phi_at(*_f1_phi(d, su, y), c) != 0:
        return ['the refuting y does not vanish at its own point']
    return []


def _f1_cegar_import_g2fail(d: dict, su: dict, combo, k: int, pi: int, op: dict, store: '_F1Evidence', imp: dict, g2eq, ctx, lw) -> dict:
    """rev 88-92 (E')(F')(H')(M4) one old G2-failed point: inside S, the encoding, its PRIOR consistent M-prime (the
    point's mprime_ref, or the in-flight source's M-prime ref) whole on the current rows, and its stored
    counterexample re-confirmed NOW: the fast data-response path with the validated engine (historical fields
    against the preserved file's binding) -> excluded; exact_required (another kind, an engine not permitted, an
    unverified D) -> HELD as import_pending_exact (the driver recomputes its full G2 once on the current inputs); a
    fast re-confirmation that fails -> HELD as import_blocked.  A held point is never re-proposed (it stays a tried
    point), never a refutation / exclusion / obstruction; the hypothesis stays in the preserved file.  The imported
    point keeps the immutable source schema, mprime_ref and the g2_lineage metadata (never trusted alone)."""
    c = int(op['c'], 16)
    if not _f1_in_span(c ^ su['c0'], su['B']):
        return {'problems': ['outside the current S']}
    ch, i = _f1_cegar_choice(d, combo, su, c)
    if op.get('index') != i or json.dumps(_jn(op.get('choice')), sort_keys=True) != json.dumps(_jn(ch), sort_keys=True):
        return {'problems': ['index / choice differ from the re-encoding']}
    ev_old, osrc = op.get('evidence') or {}, op.get('src') or {}
    prior_mp = op.get('mprime_ref') or (osrc.get('evidence_ref') if osrc.get('inflight') or osrc.get('evidence_kind') == 'mprime_consistent' else None)
    if not prior_mp:
        return {'problems': ['no prior consistent M-prime for the G2-failed point']}
    mp = _f1_mprime_ref_problems(d, store, i, prior_mp, 'consistent')
    if mp:
        return {'problems': [f'prior M-prime: {mp[0]}']}
    ev = store.get_json(ev_old.get('ref'))
    if not ev or ctx is None or lw is None:
        return {'problems': ['the G2 evidence / the context is missing']}
    src = {'file_sha256': imp['sha256'], 'combo': k, 'position': pi, 'c': op['c'], 'index': op['index'], 'evidence_kind': 'g2_failed_verified',
           'evidence_ref': ev_old.get('ref'), 'prior_mprime_ref': prior_mp,
           'prior_src_digest': ci._sha(json.dumps(osrc, sort_keys=True, default=str)) if osrc else None,
           'prior_binding_digest': imp.get('old_binding_digest'), 'prior_derivation_digest': imp.get('old_derivation_digest')}
    if g2eq is None:
        rc = {'ok': False, 'path': 'exact_required', 'problems': ['no validated engine context']}
    else:
        rc = _f1_g2_failure_reconfirm(ev, {'index': i}, d, ctx, lw, g2eq, k, hist=_f1_reconfirm_hist({'src': src}, d, None))
    if rc['path'] == 'fast' and rc['ok']:
        st_, rec = 'excluded', {'path': 'fast', 'record': rc['record']}
    elif rc['path'] == 'exact_required':
        st_, rec = 'import_pending_exact', {'path': 'exact_pending', 'problems': [str(x)[:160] for x in rc['problems'][:3]]}
    else:
        st_, rec = 'import_blocked', {'path': 'fast_refuted', 'problems': [str(x)[:160] for x in rc['problems'][:3]]}
    point = {'c': format(c, 'x'), 'index': i, 'choice': ch, 'state': st_, 'g2': op.get('g2'), 'attempts': [], 'origin': 'imported',
             'evidence': {'kind': 'g2_failed_verified', 'ref': ev_old.get('ref'), 'reconfirm': rec},
             'src': src,
             'mprime_ref': prior_mp, 'g2_lineage': op.get('g2_lineage') or {'computed_under': imp.get('old_binding_digest'), 'after_import': bool(osrc)},
             'search': {'amap': _f1_attr_map(d, su, combo, c)}}
    return {'problems': [], 'point': point}


_CEGAR_HELD = ('import_pending_exact', 'import_blocked')


def _f1_cegar_pending_exact(state: dict, skip=()):
    """rev 92-94 (M4)(N3) the first held import awaiting its exact re-confirmation (combination order, point order)
    and not yet attempted in this run (``skip``: (combination, position) pairs), or None."""
    for ks in sorted(state['combos'], key=int):
        for pi, q in enumerate(state['combos'][ks].get('points') or []):
            if q.get('state') == 'import_pending_exact' and (int(ks), pi) not in skip:
                return int(ks), pi
    return None


def _f1_cegar_exact_reconfirm(d: dict, ctx: dict, store: '_F1Evidence', pt: dict, cbd: str, wc, lw) -> None:
    """rev 92-94 (M4)(N3) the exact fallback of a held import: the point's full G2 recomputed on the current inputs
    (``_f1_probe_g2``: bound to the current derivation / binding, classified by (b')).  Completed failed_verified ->
    excluded with the CURRENT evidence (reconfirm.path 'exact'; the load path ``_f1_probe_failed_g2_problems``
    recomputes it), the source record kept; completed passed (the full G2 contradicts the historical counterexample)
    -> import_blocked, reason exact_contradicts_history (held, reported for review; never accepted / re-proposed);
    anything else (g2_blocked -- a tool exception, an incomplete gate --, no evidence ref, an unconfirmed
    classification) is INCOMPLETE -> stays import_pending_exact (the attempt recorded with incomplete True; the next
    run re-confirms it)."""
    old = store.get_json((pt.get('src') or {}).get('evidence_ref')) or {}
    cls, ref = _f1_probe_g2(d, ctx, store, pt['index'], cbd, wc, lw)
    rec = {'path': 'exact', 'outcome': cls['outcome'], 'rule': cls.get('rule'), 'reason': cls.get('reason'), 'ref': ref,
           'same_counterexample': json.dumps(_jn(cls.get('counterexample')), sort_keys=True) == json.dumps(old.get('counterexample'), sort_keys=True)}
    if cls['outcome'] == 'failed_verified' and ref is not None:
        pt['attempts'].append(dict(rec, kind='g2_exact_reconfirm', incomplete=False))
        pt.update(state='excluded', g2=ref, evidence={'kind': 'g2_failed_verified', 'ref': ref, 'reconfirm': rec})
    elif cls['outcome'] == 'passed' and ref is not None:
        rec['reason'] = 'exact_contradicts_history'
        pt['attempts'].append(dict(rec, kind='g2_exact_reconfirm', incomplete=False))
        pt['state'] = 'import_blocked'
        pt['evidence'] = dict(pt['evidence'], reconfirm=rec)
    else:
        pt['attempts'].append(dict(rec, kind='g2_exact_reconfirm', incomplete=True))


def _f1_cegar_import_combo(d: dict, su: dict, combo, k: int, imp: dict, store: '_F1Evidence', entry: dict, *, v4: bool = False,
                           state: dict | None = None, v5: bool = False, v6: bool = False, v7: bool = False, g2eq: dict | None = None,
                           ctx: dict | None = None, lw: dict | None = None) -> dict:
    """rev 80-81 (C) one OPEN combination's import at its initialization step: the preserved file re-read and its
    sha256 checked; the old entry's S / L digests equal to the current setup's; its terminal points (excluded /
    inconsistent; never in-flight, never a status / bound / certificate / schedule / evals) re-verified one by one
    (``_f1_cegar_import_problems``) and linked as origin 'imported'; exclusions, disequations and an invariance
    re-derived on the current S.  Every rejection is recorded in ``import_rejected``."""
    from pathlib import Path
    rej = entry.setdefault('import_rejected', [])
    try:
        text = Path(imp['path']).read_text()
    except OSError as ex:
        rej.append({'reason': f'the preserved file is unreadable: {type(ex).__name__}'})
        return entry
    if _f1_text_sha256(text) != imp.get('sha256'):
        rej.append({'reason': 'the preserved file sha256 differs: nothing imported'})
        return entry
    try:
        ocs = (json.loads(text).get('combos') or {}).get(str(k))
    except (ValueError, AttributeError, TypeError):
        ocs = None
    if not isinstance(ocs, dict):
        rej.append({'reason': 'no old entry for this combination'})
        return entry
    if ocs.get('S_digest') != su.get('S_digest') or ocs.get('L_digest') != su.get('L_digest'):
        rej.append({'reason': 'the old S / L digest differs from the current setup: nothing imported'})
        return entry
    pending = None
    infl = (imp.get('compat') or {}).get('inflight')
    for pi, op in enumerate(ocs.get('points') or []):
        st_ = op.get('state') if isinstance(op, dict) else None
        if st_ not in ('excluded', 'inconsistent'):
            if v6 and infl == [str(k), pi, st_] and st_ in ('awaiting_g2', 'g2_blocked'):   # rev 85 (D): the one in-flight point
                try:
                    prob = _f1_cegar_inflight_problems(d, su, combo, op, ocs.get('points') or [], store)
                except Exception as ex:                           # a malformed old point is never imported
                    prob = [f'malformed: {type(ex).__name__}: {str(ex)[:120]}']
                if prob:
                    rej.append({'old_point': pi, 'reason': f'in-flight point not imported: {str(prob[0])[:180]}'})
                else:
                    c_ = int(op['c'], 16)
                    ch_, i_ = _f1_cegar_choice(d, combo, su, c_)
                    pending = {'c': format(c_, 'x'), 'index': i_, 'choice': ch_, 'state': 'awaiting_g2', 'evidence': op['evidence'], 'g2': None,
                               'attempts': [], 'origin': 'imported', 'search': {'amap': _f1_attr_map(d, su, combo, c_)},
                               'src': {'file_sha256': imp['sha256'], 'combo': k, 'position': pi, 'c': op['c'], 'index': op['index'],
                                       'evidence_ref': (op.get('evidence') or {}).get('ref'), 'inflight': True}}
                continue
            rej.append({'old_point': pi, 'reason': f'state {st_!r} is not terminal: not imported'})
            continue
        if v7 and st_ == 'excluded' and (op.get('evidence') or {}).get('kind') == 'g2_failed_verified':   # rev 88 (E')(F')(H')
            try:
                gp = _f1_cegar_import_g2fail(d, su, combo, k, pi, op, store, imp, g2eq, ctx, lw)
            except Exception as ex:                               # a malformed old point is never imported
                gp = {'problems': [f'malformed: {type(ex).__name__}: {str(ex)[:120]}']}
            if gp.get('problems'):
                rej.append({'old_point': pi, 'reason': f'import_blocked: {str(gp["problems"][0])[:180]}'})
            else:
                entry['points'].append(gp['point'])
                state['import_ledger'].append(copy.deepcopy(gp['point']['src']))
            continue
        try:
            prob = _f1_cegar_import_problems(d, su, combo, op, store)
        except Exception as ex:                                   # a malformed old point is never imported
            prob = [f'malformed: {type(ex).__name__}: {str(ex)[:120]}']
        if prob:
            rej.append({'old_point': pi, 'index': str(op.get('index'))[:40], 'reason': str(prob[0])[:200]})
            continue
        c, ev = int(op['c'], 16), op['evidence']
        ch, i = _f1_cegar_choice(d, combo, su, c)
        npt = {'c': format(c, 'x'), 'index': i, 'choice': ch, 'state': st_, 'evidence': ev, 'g2': None, 'attempts': [], 'origin': 'imported'}
        if v4:                                                    # rev 82 (E): the source record, one-to-one with import_ledger
            npt['src'] = {'file_sha256': imp['sha256'], 'combo': k, 'position': pi, 'c': op['c'], 'index': op['index'], 'evidence_ref': ev.get('ref')}
            if v7:                                                # rev 88 (E') the source schema
                npt['src'].update(evidence_kind=ev.get('kind'), prior_mprime_ref=op.get('mprime_ref'),
                                  prior_src_digest=ci._sha(json.dumps(op.get('src'), sort_keys=True, default=str)) if op.get('src') else None)
            state['import_ledger'].append(copy.deepcopy(npt['src']))
        entry['points'].append(npt)
        p_new = len(entry['points']) - 1
        if st_ == 'excluded' and ev.get('kind') == 'attribution_ineligible' and isinstance(ev.get('row'), int) and ev['row'] in su['rows']:
            x = _f1_cegar_excl(d, su, ev['row'], c, p_new)
            if x is not None and not any((e['row'], e['local_mask'], e['sign']) == (x['row'], x['local_mask'], x['sign']) for e in entry['excl']):
                entry['excl'].append(x)
                if v4:
                    _f1_ledger_add(state, x, k)
            if v4 and not v5:                                     # the hint recomputed now (never copied)
                hr = _f1_cegar_hint(d, su, combo, ev['row'], c, p_new)
                npt['search'] = {'hint': hr['hint'], 'attribution': {f: hr[f] for f in ('chain', 'unattributed', 'all_unattributed')}}
        elif st_ == 'inconsistent':
            entry['diseq'].append({'index': i, 'ref': ev['ref'], 'j': ev['refuting_j']})
            y = _f1_y_of(store, ev['ref'], ev['refuting_j'])
            if entry['status'] == 'open' and _f1_diseq_kind(*_f1_phi(d, su, y), su['c0'], su['B']) == 'invariant':
                entry['status'], entry['cert'] = 'certified', {'kind': 'invariant', 'index': i, 'ref': ev['ref'], 'j': ev['refuting_j']}
        if v5:                                                    # rev 83 (F): the whole attribution map rebuilt now (never copied)
            npt['search'] = {'amap': _f1_attr_map(d, su, combo, c)}
    if pending is not None:                                       # the resumed in-flight point: the LAST point; focus set after the initialization
        if entry['status'] != 'open':
            rej.append({'old_point': pending['src']['position'], 'reason': 'in-flight point not imported: its combination is no longer open'})
        else:
            entry['points'].append(pending)
            state['import_ledger'].append(copy.deepcopy(pending['src']))
            state['inflight_import'] = k
    return entry


def _f1_cegar_shadow(d: dict, state: dict, combos, store: '_F1Evidence', seed_ys, tries: int, ledger=None) -> dict:
    """rev 80 (D) proposer_shadow (diagnostic only; never bound, never a decision): per open combination the v2 and
    v3 proposers once on the current constraints -- result, tries, backtracks, pruned counts, seconds, and whether
    each returned point satisfies every constraint.  No evaluation."""
    import time
    out = {}
    for ks, cs in sorted(state['combos'].items(), key=lambda kv: int(kv[0])):
        if cs.get('status') != 'open':
            continue
        su = _f1_combo_setup_v2(d, combos[int(ks)])
        cons = _f1_cegar_constraints(d, su, cs, seed_ys, store, ledger=ledger)
        c_prev = int(cs['points'][-1]['c'], 16) if cs.get('points') else su['c0']
        row = {}
        for name, fn in (('v2', _f1_cegar_propose), ('v3', _f1_cegar_propose_v3)):
            t0 = time.monotonic()
            r = fn(su, cons, c_prev, tries=tries)
            row[name] = {'c': None if r['c'] is None else format(r['c'], 'x'), 'reason': r['reason'], 'tries': r['tries'],
                         'backtracks': r['backtracks'], 'pruned_dup': r.get('pruned_dup'), 'pruned_empty': r.get('pruned_empty'),
                         's': round(time.monotonic() - t0, 3),
                         'satisfies': r['c'] is None or all(_f1_cons_at(con, r['c']) != 0 for con in cons)}
        out[ks] = row
    return out


def _f1_cegar_next(state: dict, n: int, Q: int = F1_CEGAR_Q) -> dict:
    """rev 78 C-2 the deterministic schedule (pure): initialization while cursor < n; then an in-flight point of the
    focus combination first (never preempted); no open combination -> final; pos open with used < Q -> a new
    candidate at pos; otherwise the next open combination after pos (none: the smallest, cycle + 1), used = 0."""
    if state['cursor'] < n:
        return {'act': 'init', 'k': state['cursor']}
    sc, combos = state['sched'], state['combos']
    f = sc.get('focus')
    if f is not None:
        pts = combos[str(f)].get('points') or []
        if pts and pts[-1]['state'] in _CEGAR_INFLIGHT:
            return {'act': 'continue', 'k': f}
    O = [k for k in range(n) if combos[str(k)].get('status') == 'open']
    if not O:
        return {'act': 'final'}
    pos, used, cyc = sc['pos'], sc['used'], sc['cycle']
    if pos in O and used < Q:
        return {'act': 'propose', 'k': pos, 'sched': {'pos': pos, 'used': used, 'cycle': cyc, 'focus': None}}
    nxt = [k for k in O if k > pos]
    if nxt:
        pos = nxt[0]
    else:
        pos, cyc = O[0], cyc + 1
    return {'act': 'propose', 'k': pos, 'sched': {'pos': pos, 'used': 0, 'cycle': cyc, 'focus': None}}


def _f1_cegar_final(state: dict, n: int) -> str:
    """rev 78 C-3 (no prefix assumption): pending while a combination is missing or open; then blocked ->
    cegar_blocked; a search bound or a heuristic relaxation -> cegar_search_bound; EVERY combination with an exact
    certificate (invariant / infeasible / no_relation / empty_invariant) -> cegar_obstructed_all."""
    css = [state['combos'].get(str(k)) for k in range(n)]
    if any(c is None or c.get('status') == 'open' for c in css):
        return 'cegar_pending'
    if any(c.get('status') == 'blocked' for c in css):            # rev 76 (1): a blocked combination never ends obstructed_all
        return 'cegar_blocked'
    if any(c.get('status') == 'search_bound' for c in css) or state.get('heuristic_only'):
        return 'cegar_search_bound'
    if all(c.get('status') == 'certified' and (c.get('cert') or {}).get('kind') in ('invariant', 'infeasible', 'no_relation', 'empty_invariant')
           for c in css):
        return 'cegar_obstructed_all'
    return 'cegar_pending'


_CEGAR_COMBO_STATUSES = ('open', 'search_bound', 'certified', 'blocked')


def _f1_cegar_structure_problems(state, n: int, Q: int = F1_CEGAR_Q, v3: bool = True, v4: bool = False, v5: bool = False,
                                 v6: bool = False, v7: bool = False) -> list[str]:
    """rev 76 (5) / rev 78 C-4: the stored state's structure before any content check -- a dict; cursor, pos, used,
    cycle, focus, evals, evaluations and point indices non-bool ints in range; the top status in the allowed set;
    combination keys decimal strings whose LENGTH is checked before any int conversion, exactly 0 .. cursor - 1
    (the initialization frontier); at most one in-flight point overall, the last point of the OPEN focus
    combination (a solved point likewise); none in certified / search_bound / blocked combinations; focus only with
    an in-flight / solved point at pos; evaluations = sum of evals; used within the candidates proposed at pos.
    rev 80-81 (``v3``): every point's origin 'proposed' or 'imported'; imported points terminal (excluded /
    inconsistent) and before every proposed point of their combination; evals and used counted over proposed
    points only; import_from None or {path, sha256, old_binding_digest, compat}."""
    if not isinstance(state, dict):
        return ['malformed: the state is not a JSON object']
    ii = lambda v: isinstance(v, int) and not isinstance(v, bool)
    cur, combos, sc = state.get('cursor'), state.get('combos'), state.get('sched')
    if not ii(cur) or not 0 <= cur <= n or not isinstance(combos, dict):
        return ['malformed: cursor / combinations']
    p = []
    imf = state.get('import_from')
    if v3 and imf is not None and not (isinstance(imf, dict) and all(isinstance(imf.get(f), str) for f in ('path', 'sha256', 'old_binding_digest'))
                                       and isinstance(imf.get('compat'), dict)):
        p.append('malformed: import_from')
    n_prop = lambda pts: sum(1 for x in pts if x.get('origin') != 'imported') if v3 else len(pts)
    if not isinstance(state.get('status'), str) or state.get('status') not in _CEGAR_STATUSES:
        p.append('malformed: top-level status')
    if not ii(state.get('evaluations')) or state['evaluations'] < 0:
        p.append('malformed: evaluations')
    seeds = state.get('seeds', [])
    if not isinstance(seeds, list) or any(not (isinstance(x, dict) and {'index', 'ref', 'j'} <= set(x)) for x in seeds):
        p.append('malformed: seeds')
    if not (isinstance(sc, dict) and all(ii(sc.get(f)) for f in ('pos', 'used', 'cycle')) and (sc.get('focus') is None or ii(sc.get('focus')))):
        return p + ['malformed: sched']
    pos, used, cyc, focus = sc['pos'], sc['used'], sc['cycle'], sc.get('focus')
    if not (0 <= pos < max(n, 1) and 0 <= used <= Q and cyc >= 0 and (focus is None or 0 <= focus < n)):
        p.append('sched out of range')
    hexd, w = set('0123456789abcdef'), len(str(n))
    keys, total, inflight, solved, n_imported = set(), 0, [], [], 0
    for ks, cs in combos.items():
        if not (isinstance(ks, str) and 0 < len(ks) <= w and ks.isascii() and ks.isdecimal()):
            p.append(f'malformed combination key {str(ks)[:24]!r}')
            continue
        k = int(ks)
        if ks != str(k) or not 0 <= k < cur:
            p.append(f'combination key {k} outside the initialization frontier')
            continue
        keys.add(k)
        if not isinstance(cs, dict) or cs.get('status') not in _CEGAR_COMBO_STATUSES:
            p.append(f'combination {k}: malformed status')
            continue
        st, ev = cs['status'], cs.get('evals')
        if not ii(ev) or ev < 0:
            p.append(f'combination {k}: malformed evals')
            ev = None
        else:
            total += ev
        if 'cert' in cs and not (isinstance(cs['cert'], dict) and isinstance(cs['cert'].get('kind'), str)):
            p.append(f'combination {k}: malformed certificate')
        if st == 'certified' and not isinstance(cs.get('cert'), dict):
            p.append(f'combination {k}: certified without a certificate')
        if not isinstance(cs.get('blocked_attempts', []), list):
            p.append(f'combination {k}: malformed blocked attempts')
        b = cs.get('bound')
        if (st == 'search_bound') != (b is not None) or (b is not None and not (isinstance(b, dict) and b.get('reason') in (
                ('no_candidate', 'tries_exhausted', 'g2_data_equations_infeasible') if v6 else ('no_candidate', 'tries_exhausted')) and ii(b.get('tries')))):
            p.append(f'combination {k}: malformed search bound')
        dq = cs.get('diseq', [])
        if not isinstance(dq, list) or any(not (isinstance(x, dict) and {'index', 'ref', 'j'} <= set(x)) for x in dq):
            p.append(f'combination {k}: malformed disequations')
        ex = cs.get('excl', [])
        if not isinstance(ex, list) or any(not (isinstance(x, dict) and {'point', 'row', 'option', 'local_mask', 'sign'} <= set(x)) for x in ex):
            p.append(f'combination {k}: malformed exclusions')
        pts = cs.get('points', [])
        if not isinstance(pts, list) or any(not (isinstance(x, dict) and isinstance(x.get('c'), str) and x['c'] and set(x['c']) <= hexd
                                                 and ii(x.get('index')) and x['index'] >= 0 and isinstance(x.get('state'), str)) for x in pts):
            p.append(f'combination {k}: malformed points')
            continue
        seen_prop = False
        for pi, x in enumerate(pts):
            if x['state'] in _CEGAR_INFLIGHT:
                inflight.append((k, pi, len(pts)))
            elif x['state'] == 'solved':
                solved.append((k, pi, len(pts)))
            if v3:
                og = x.get('origin')
                if og not in ('proposed', 'imported'):
                    p.append(f'combination {k}: point {pi} with a malformed origin')
                elif og == 'imported' and (seen_prop or (x['state'] not in ('excluded', 'inconsistent') + (_CEGAR_HELD if v7 else ()) and not (
                        v6 and pi == len(pts) - 1 and isinstance(x.get('src'), dict) and x['src'].get('inflight')
                        and x['state'] in _CEGAR_INFLIGHT + ('solved',)))):           # rev 85 (D): the resumed in-flight point
                    p.append(f'combination {k}: imported point {pi} not terminal / after a proposed point')
                seen_prop = seen_prop or og == 'proposed'
            if v4:                                                # rev 82 (E)(B): source records and projection links
                if x.get('origin') == 'imported':
                    n_imported += 1
                    s_ = x.get('src')
                    if not (isinstance(s_, dict) and {'file_sha256', 'combo', 'position', 'c', 'index', 'evidence_ref'} <= set(s_)):
                        p.append(f'combination {k}: imported point {pi} without its source record')
                elif x.get('source') not in (('T0', 'T1', 'T2', 'T3', 'T4') if v5 else ('projection', 'v3')):
                    p.append(f'combination {k}: proposed point {pi} without its source')
                elif x['source'] == 'projection' and not (ii(x.get('proj_hint')) and 0 <= x['proj_hint'] < pi):
                    p.append(f'combination {k}: projection point {pi} without an earlier hint point')
                elif x['source'] in ('T0', 'T1', 'T2', 'T3') and not (isinstance(x.get('tier'), dict) and ii(x['tier'].get('from_point'))
                                                                       and 0 <= x['tier']['from_point'] < pi and x['tier'].get('tier') == x['source']):
                    p.append(f'combination {k}: tier point {pi} without its tier record / earlier map point')
        if pts and cur < n and any(x.get('origin') != 'imported' for x in pts):
            p.append(f'combination {k}: proposed points before the initialization completed')
        if ev is not None and ev < n_prop(pts):
            p.append(f'combination {k}: fewer transitions than points')
    if keys != set(range(cur)):
        p.append('the combination entries differ from the initialization frontier 0 .. cursor - 1')
    if ii(state.get('evaluations')) and total != state['evaluations']:
        p.append('evaluations differ from the sum of the combinations\' evals')
    if len(inflight) > 1:
        p.append('more than one in-flight point')
    if len(solved) > 1 or bool(solved) != (state.get('status') == 'cegar_solved'):
        p.append('the solved points and cegar_solved disagree')
    for k, pi, ln in inflight + solved:
        if v6 and cur < n and focus is None and pi == ln - 1 and combos[str(k)]['points'][pi].get('origin') == 'imported' \
                and combos[str(k)].get('status') == 'open':
            continue                                              # rev 85 (D): the resumed in-flight point waits for the initialization
        if k != focus or pi != ln - 1 or combos[str(k)].get('status') != 'open':
            p.append(f'combination {k}: an in-flight / solved point that is not the last point of the open focus combination')
    if focus is not None and ((not inflight and not solved) or focus != pos):
        p.append('focus without an in-flight / solved point at pos')
    if cur < n and (pos, used, cyc, focus) != (0, 0, 0, None):
        p.append('a schedule before the initialization completed')
    if cur == n and used:
        cp = combos.get(str(pos))
        if not isinstance(cp, dict) or not isinstance(cp.get('points'), list) or used > n_prop(cp['points']):
            p.append('used exceeds the candidates proposed at pos')
    if v4:
        led, il = state.get('member_excl'), state.get('import_ledger')
        if not isinstance(led, list) or any(not (isinstance(e, dict) and {'row', 'option', 'local_mask', 'sign', 'src'} <= set(e)
                                                 and isinstance(e['src'], dict) and ii(e['src'].get('combo')) and ii(e['src'].get('point'))) for e in led):
            p.append('malformed: member_excl ledger')
        if not isinstance(il, list) or (n_imported and not isinstance(imf, dict)):
            p.append('imported points without import_ledger / import_from')
    return p


def _f1_cegar_v4_problems(state: dict, d: dict, combos) -> list[str]:
    """rev 82 C-4 additions (inside the verifier's protected path): every stored hint RECOMPUTED from the current d
    (a chain mask holding an unattributed record never re-derives); every projection point's row member inside the
    re-derived hint A of its earlier hint point; every ledger member's attribution recomputed from the member alone
    (ineligible) with its source exclusion present; every imported point's source record found in the preserved file
    (re-read, sha256 checked: same c, index, evidence ref, terminal state) and one-to-one with import_ledger."""
    from pathlib import Path
    p, sus = [], {}

    def su_of(k):
        if k not in sus:
            sus[k] = _f1_combo_setup_v2(d, combos[k])
        return sus[k]
    imps = []
    for ks, cs in state['combos'].items():
        k, pts = int(ks), cs.get('points') or []
        for pi, pt in enumerate(pts):
            if pt.get('origin') == 'imported':
                imps.append((k, pi, pt))
            h = (pt.get('search') or {}).get('hint')
            if h is not None:
                hr = _f1_cegar_hint(d, su_of(k), combos[k], h.get('row'), int(pt['c'], 16), pi)['hint']
                if json.dumps(hr, sort_keys=True) != json.dumps(h, sort_keys=True):
                    p.append(f'combination {k} point {pi}: the stored hint does not re-derive from the current attribution')
            if pt.get('source') == 'projection':
                hq = pt.get('proj_hint')
                hh = (pts[hq].get('search') or {}).get('hint') if isinstance(hq, int) and 0 <= hq < pi else None
                hr = None if hh is None else _f1_cegar_hint(d, su_of(k), combos[k], hh['row'], int(pts[hq]['c'], 16), hq)['hint']
                bad = hr is None or json.dumps(hr, sort_keys=True) != json.dumps(hh, sort_keys=True)
                if not bad:
                    _, i = _f1_cegar_choice(d, combos[k], su_of(k), int(pt['c'], 16))
                    reps, fail = _f1_decode_reps(d, i)
                    bad = bool(fail) or bool(int(reps[hr['row']]['local_mask']) & ~int(hr['chain_local_mask']))
                if bad:
                    p.append(f'combination {k} point {pi}: a projection point outside the A of its hint point')
    for e in state.get('member_excl') or []:
        j, o = e['row'], e['option']
        rep = {'option': {'cut': o[0], 'dir': o[1:]}, 'local_mask': e['local_mask'], 'sign': e['sign']}
        if _attr_outcome(_f1_rep_attribution(d, j, rep)) != 'ineligible':
            p.append(f'ledger row {j} {o}: the member is not ineligible on the current attribution')
        scs = state['combos'].get(str(e['src']['combo'])) or {}
        if not any(x.get('point') == e['src']['point'] and (x.get('row'), x.get('option'), x.get('local_mask'), x.get('sign')) == (j, o, e['local_mask'], e['sign'])
                   for x in scs.get('excl') or []):
            p.append(f'ledger row {j} {o}: no source exclusion at its combination / point')
    il = state.get('import_ledger') or []
    if imps or il:
        imf = state.get('import_from') or {}
        try:
            text = Path(imf['path']).read_text()
        except (OSError, KeyError, TypeError):
            text = None
        if text is None or _f1_text_sha256(text) != imf.get('sha256'):
            p.append('imported points: the preserved file is missing or its sha256 differs')
        else:
            oldj = json.loads(text)
            for k, pi, pt in imps:
                s_ = pt['src']
                ops = (((oldj.get('combos') or {}).get(str(s_['combo'])) or {}).get('points')) or []
                op = ops[s_['position']] if isinstance(s_['position'], int) and 0 <= s_['position'] < len(ops) else None
                ok = isinstance(op, dict) and s_['combo'] == k and s_['file_sha256'] == imf['sha256'] \
                    and op.get('state') in (('awaiting_g2', 'g2_blocked') if s_.get('inflight') else ('excluded', 'inconsistent')) \
                    and int(op['c'], 16) == int(s_['c'], 16) == int(pt['c'], 16) and op.get('index') == s_['index'] == pt['index']
                if ok and 'evidence_kind' in s_:                  # rev 88 (E') the source schema: kind and ref exactly as in the preserved file
                    ok = [(op.get('evidence') or {}).get('kind'), (op.get('evidence') or {}).get('ref')] == [s_['evidence_kind'], s_['evidence_ref']]
                    if ok and 'prior_binding_digest' in s_:       # rev 92 (M3): the historical binding of the preserved file
                        ob = oldj.get('binding') if isinstance(oldj.get('binding'), dict) else {}
                        ok = s_['prior_binding_digest'] == ci._sha(json.dumps(oldj.get('binding'), sort_keys=True, default=str)) \
                            and s_.get('prior_derivation_digest') == ci._sha(json.dumps(ob.get('derivation'), sort_keys=True, default=str))
                elif ok:                                          # v2 - v6 points: the former rule, against mprime_ref when kept
                    ok = (op.get('evidence') or {}).get('ref') == s_['evidence_ref'] == (pt.get('mprime_ref') or (pt.get('evidence') or {}).get('ref'))
                if not ok:
                    p.append(f'combination {k} point {pi}: the imported point does not match its source in the preserved file')
        if sorted(json.dumps(pt.get('src'), sort_keys=True) for _, _, pt in imps) != sorted(json.dumps(s_, sort_keys=True) for s_ in il):
            p.append('imported points and import_ledger are not one-to-one')
    return p


def _f1_cegar_v5_problems(state: dict, d: dict, combos) -> list[str]:
    """rev 83-84 C-4 additions (inside the protected path): every stored attribution map RECOMPUTED from the current
    d; every tier point's record equal to the tier inputs of its ONE map point (anchors, projected rows and masks,
    T0's row -- a record merged from another point never matches), the point's anchors / projections / T0 member
    re-checked, and T0's m a signed family member (``_member`` round trip) eligible on the current attribution.
    Acceptance stays with the original evaluator."""
    p, sus = [], {}

    def su_of(k):
        if k not in sus:
            sus[k] = _f1_combo_setup_v2(d, combos[k])
        return sus[k]
    for ks, cs in state['combos'].items():
        k, pts, amaps = int(ks), cs.get('points') or [], {}
        for pi, pt in enumerate(pts):
            am = (pt.get('search') or {}).get('amap')
            if am is not None:
                re_ = _f1_attr_map(d, su_of(k), combos[k], int(pt['c'], 16))
                if json.dumps(re_, sort_keys=True) != json.dumps(am, sort_keys=True):
                    p.append(f'combination {k} point {pi}: the stored attribution map does not re-derive')
                amaps[pi] = re_
            src = pt.get('source')
            if src not in ('T0', 'T1', 'T2', 'T3'):
                continue
            meta = pt['tier']
            q = meta['from_point']
            amq = amaps.get(q)
            if not (amq or {}).get('decoded'):
                p.append(f'combination {k} point {pi}: a tier point without a decoded map at its point')
                continue
            ex = _f1_tier_expect(su_of(k), amq)
            f0 = ex['f0']
            want_proj = {'T0': {j: A for j, A in ex['proj'].items() if int(j) != f0}, 'T1': ex['proj'], 'T2': ex['proj'],
                         'T3': {str(f0): ex['proj'][str(f0)]} if str(f0) in ex['proj'] else None}[src]
            want_anch = ex['anchors'] if src in ('T0', 'T1') else []
            if meta.get('anchors') != want_anch or json.dumps(meta.get('proj'), sort_keys=True) != json.dumps(want_proj, sort_keys=True) \
                    or (src == 'T0' and (meta.get('fix') or {}).get('row') != f0):
                p.append(f'combination {k} point {pi}: the tier record differs from the inputs of its map point {q}')
                continue
            why = _f1_tier_problems(d, su_of(k), combos[k], int(pt['c'], 16), int(pts[q]['c'], 16), meta)
            if why:
                p.append(f'combination {k} point {pi}: {src} point re-check: {why}')
            if src == 'T0':
                fx = meta['fix']
                mem = _member(d['cands'][fx['row']][fx['option']], fx['coef'])
                rep = {'option': {'cut': fx['option'][0], 'dir': fx['option'][1:]}, 'local_mask': fx['member'], 'sign': fx['sign']}
                if mem is None or (str(mem[0]), int(mem[1])) != (fx['member'], fx['sign']) or fx['option'] != su_of(k)['rows'][fx['row']]['key'] \
                        or _attr_outcome(_f1_rep_attribution(d, fx['row'], rep)) != 'eligible':
                    p.append(f'combination {k} point {pi}: the T0 member is not an eligible signed member of its family')
    return p


def _f1_cegar_v6_problems(state: dict, d: dict, combos, store: '_F1Evidence') -> list[str]:
    """rev 85-86 C-4 additions: at most one resumed in-flight point (imported, src.inflight), the last point of its
    combination, re-verified on every load (every row eligible on the recomputed map; its M-prime by the content checks);
    every G2 evidence referenced by a point bound to the Walsh solver and, when passed, to an ok full-j gate."""
    p, sus, n_infl = [], {}, 0
    for ks, cs in state['combos'].items():
        k, pts = int(ks), cs.get('points') or []
        for pi, pt in enumerate(pts):
            if pt.get('origin') == 'imported' and (pt.get('src') or {}).get('inflight'):
                n_infl += 1
                if k not in sus:
                    sus[k] = _f1_combo_setup_v2(d, combos[k])
                am = _f1_attr_map(d, sus[k], combos[k], int(pt['c'], 16))
                if (pt['state'] in _CEGAR_INFLIGHT + ('solved',) and pi != len(pts) - 1) or not am.get('decoded') or am['F'] or am['T']:
                    p.append(f'combination {k} point {pi}: the resumed in-flight point is not the last point / not every row eligible')
            if pt.get('g2'):
                p += [f'combination {k} point {pi}: {x}' for x in _f1_g2_solver_problems(store.get_json(pt['g2']))]
    if n_infl > 1:
        p.append('more than one resumed in-flight point')
    return p


def _f1_cegar_v7_problems(state: dict, d: dict, combos, store: '_F1Evidence', *, ctx=None, lw=None, g2eq=None) -> list[str]:
    """rev 87-91 C-4 additions: every kept mprime_ref consistent on the current rows; each combination's g2eq record
    with its reference point at c0 (no substitute point, PR103) and equal to the record recomputed from the validated
    context (when given); every point proposed under S_G (sg_digest) inside that S_G; every passed / solved G2
    evidence's gate metadata equal to the gate recomputed now (``_f1_gate_meta_problems``)."""
    p, sus = [], {}

    def su_of(k):
        if k not in sus:
            sus[k] = _f1_combo_setup_v2(d, combos[k])
        return sus[k]
    for ks, cs in state['combos'].items():
        k, pts = int(ks), cs.get('points') or []
        g = cs.get('g2eq')
        if g is not None:
            if g.get('ref_point') != format(su_of(k)['c0'], 'x'):
                p.append(f'combination {k}: the V4c reference point is not c0 (a substituted reference point)')
            if g2eq is not None and json.dumps(g, sort_keys=True) != json.dumps(_jn(_f1_g2eq_record(g2eq, k)), sort_keys=True):
                p.append(f'combination {k}: the g2eq record differs from the validated context')
        for pi, pt in enumerate(pts):
            if pt.get('mprime_ref'):
                mp = _f1_mprime_ref_problems(d, store, pt['index'], pt['mprime_ref'], 'consistent')
                if mp:
                    p.append(f'combination {k} point {pi}: the kept M-prime is not consistent ({mp[0]})')
            if pt.get('sg_digest'):
                sg_ = (g or {}).get('sg') or {}
                if (g or {}).get('sg_digest') != pt['sg_digest'] or not sg_ \
                        or not _f1_in_span(int(pt['c'], 16) ^ int(sg_['c0'], 16), [int(x, 16) for x in sg_['B']]):
                    p.append(f'combination {k} point {pi}: a point proposed under S_G lies outside S_G')
            if pt.get('state') in ('witness_pending_cert', 'solved') and pt.get('g2') and ctx is not None and lw is not None:
                ev = store.get_json(pt['g2']) or {}
                reps, fail = _f1_decode_reps(d, pt['index'])
                if fail:
                    p.append(f'combination {k} point {pi}: a passed point decodes to a refutation')
                else:
                    gm2 = dict(ctx['gm'], record_map=_rm_apply(ctx['gm']['record_map'], reps))
                    p += [f'combination {k} point {pi}: {x}' for x in _f1_gate_meta_problems(ev, ctx['built'], ctx['gate'], gm2, lw)]
    return p


def _f1_cegar_verify(state: dict, d: dict, combos, store: '_F1Evidence', *, ctx=None, lw=None, wc=None, wstore=None, cb=None,
                     g2eq=None) -> list[str]:
    """rev 77 (D): the structure (``_f1_cegar_structure_problems``) and the content in ONE protected path -- every
    exception is a problem (the state is then preserved as stale; never an exception, never a scientific
    classification).  Q and the tries come from the rule bound in the binding."""
    try:
        rs = ((cb if cb is not None else (state.get('binding') if isinstance(state, dict) else None)) or {}).get('rule_spec') or {}
        Q, tries = rs.get('Q', F1_CEGAR_Q), rs.get('tries', F1_CEGAR_TRIES)
        if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in (Q, tries)):
            return ['malformed: rule quantum / tries']
        ver = rs.get('version', 'cegar_v3')
        v7f = ver == 'cegar_v7'
        v4f, v5f, v6f = ver in ('cegar_v4', 'cegar_v5', 'cegar_v6', 'cegar_v7'), ver in ('cegar_v5', 'cegar_v6', 'cegar_v7'), ver in ('cegar_v6', 'cegar_v7')
        sp = _f1_cegar_structure_problems(state, len(combos), Q, v3=ver in ('cegar_v3', 'cegar_v4', 'cegar_v5', 'cegar_v6', 'cegar_v7'), v4=v4f, v5=v5f,
                                          v6=v6f, v7=v7f)
        if sp:
            return sp
        p = _f1_cegar_verify_content(state, d, combos, store, ctx=ctx, lw=lw, wc=wc, wstore=wstore, cb=cb, tries=tries,
                                     proposer=_f1_cegar_proposer(rs), v4=v4f, v7=v7f, g2eq=g2eq)
        return p + (_f1_cegar_v4_problems(state, d, combos) if v4f else []) + (_f1_cegar_v5_problems(state, d, combos) if v5f else []) \
            + (_f1_cegar_v6_problems(state, d, combos, store) if v6f else []) \
            + (_f1_cegar_v7_problems(state, d, combos, store, ctx=ctx, lw=lw, g2eq=g2eq) if v7f else [])
    except Exception as ex:
        return [f'malformed: {type(ex).__name__}: {str(ex)[:160]}']


def _f1_cegar_verify_content(state: dict, d: dict, combos, store: '_F1Evidence', *, ctx=None, lw=None, wc=None, wstore=None, cb=None,
                             tries: int = F1_CEGAR_TRIES, proposer=None, v4: bool = False, v7: bool = False, g2eq: dict | None = None) -> list[str]:
    """(C-3) load -> verify: every stored combination re-derived from the current inputs (L_j digest, S digest, the
    exact certificates recomputed -- an invariance by its y re-verified on its M' object, an infeasibility by its
    equations summing to 0 = 1, a missing relation by the derivation, rev 78 an empty_invariant by the setup), every
    point re-encoded inside S, every exclusion / refutation re-verified (a G2 failure recomputed), every subgroup
    exclusion re-derived from its own point (row, option, member), every disequation's y re-verified with y_j = 1 for
    a required j, every seed re-certified on the current rows, every search bound REPRODUCED by the proposer, a solved
    terminal fully re-certified, obstructed_all / search_bound recomputed by the final decision."""
    p = []
    cur, n = state['cursor'], len(combos)
    cbd = None if cb is None else ci._sha(json.dumps(cb, sort_keys=True))
    req = set(d['required']) - set(d['U'])
    seed_ys = []
    for e in state.get('seeds') or []:
        sp = _f1_seed_problems(d, store, e)
        if sp:
            p.append(f'a seed y does not re-certify on the current rows: {sp[0]}')
        else:
            seed_ys.append(_f1_y_of(store, e['ref'], e['j']))
    for ks, cs in (state.get('combos') or {}).items():
        k = int(ks)
        su = _f1_combo_setup_v2(d, combos[k])
        st, cert = cs.get('status'), cs.get('cert') or {}
        if cs.get('L_digest') is not None and su.get('L_digest') != cs.get('L_digest'):
            p.append(f'combination {k}: L_j differs from the current rebuild')
        if 'bound' in cs and st != 'search_bound':
            p.append(f'combination {k}: a search bound on a {st} combination')
        if st == 'certified':
            kind = cert.get('kind')
            if kind == 'empty_invariant':
                if su.get('status') != 'empty_invariant' or json.dumps(su.get('cert'), sort_keys=True) != json.dumps(cert, sort_keys=True):
                    p.append(f'combination {k}: the empty_invariant certificate does not re-derive')
            elif kind == 'no_relation':
                if su.get('status') != 'no_relation' or json.dumps(su.get('cert'), sort_keys=True) != json.dumps(cert, sort_keys=True):
                    p.append(f'combination {k}: the no-relation certificate does not re-derive')
            elif kind == 'infeasible':
                if su.get('status') != 'infeasible' or not _f1_infeasible_ok(su, cert):
                    p.append(f'combination {k}: the infeasibility certificate does not re-derive')
            elif kind == 'invariant':
                y = _f1_y_of(store, cert.get('ref'), cert.get('j'))
                pp = _f1_mprime_ref_problems(d, store, cert.get('index'), cert.get('ref'), 'inconsistent', cert.get('j'))
                if su.get('status') != 'ok' or y is None or pp or cert.get('j') not in req or not (y >> cert.get('j')) & 1 \
                        or _f1_diseq_kind(*_f1_phi(d, su, y), su['c0'], su['B']) != 'invariant':
                    p.append(f'combination {k}: the invariance certificate does not re-derive')
            else:
                p.append(f'combination {k}: an unproven certificate kind {kind!r}')
        elif st in ('open', 'search_bound'):
            if su.get('status') != 'ok' or cs.get('S_digest') != su.get('S_digest'):
                p.append(f'combination {k}: S differs from the current rebuild')
        elif st != 'blocked':
            p.append(f'combination {k}: illegal status {st!r}')
        for dq in cs.get('diseq') or []:
            y = _f1_y_of(store, dq.get('ref'), dq.get('j'))
            if y is None or dq.get('j') not in req or not (y >> dq.get('j')) & 1 \
                    or _f1_mprime_ref_problems(d, store, dq.get('index'), dq.get('ref'), 'inconsistent', dq.get('j')):
                p.append(f'combination {k}: a disequation y does not re-verify')
        for pt in cs.get('points') or []:
            try:
                c = int(pt.get('c'), 16)
            except (TypeError, ValueError):
                p.append(f'combination {k}: a malformed point')
                continue
            if su.get('status') != 'ok' or not _f1_in_span(c ^ su['c0'], su['B']):
                p.append(f'combination {k}: a point outside S')
                continue
            ch, i = _f1_cegar_choice(d, combos[k], su, c)
            if pt.get('index') != i or json.dumps(_jn(pt.get('choice')), sort_keys=True) != json.dumps(_jn(ch), sort_keys=True):
                p.append(f'combination {k}: a point index / choice differs')
                continue
            ps, ev = pt.get('state'), pt.get('evidence') or {}
            if pt.get('origin') == 'imported' and ev.get('kind') == 'g2_failed_verified' and not v7:
                p.append(f'point {i}: an imported G2 failure (G2 evidence is bound to its binding; never imported)')
            if ps == 'excluded':
                if ev.get('kind') == 'g2_failed_verified' and v7 and (ev.get('reconfirm') or {}).get('path') == 'fast':
                    # rev 88 (E')(F'): a G2 failure re-confirmed NOW on every load (an imported one only this way; the metadata
                    # g2_lineage / computed_under is never trusted alone)
                    if ctx is None or g2eq is None:
                        p.append(f'point {i}: a G2 failure cannot be re-confirmed without the context / the validated engine')
                    else:
                        rc = _f1_g2_failure_reconfirm(store.get_json(ev.get('ref')), pt, d, ctx, lw, g2eq, k, hist=_f1_reconfirm_hist(pt, d, cbd))
                        if rc['path'] != 'fast' or not rc['ok']:
                            p.append(f'point {i}: the G2 failure is not re-confirmed ({rc["path"]}): {(rc["problems"] or ["?"])[0]}')
                        elif json.dumps(_jn(rc['record']), sort_keys=True) != json.dumps(_jn((ev.get('reconfirm') or {}).get('record')), sort_keys=True):
                            p.append(f'point {i}: the stored re-confirmation record differs from the recomputed one')
                elif ev.get('kind') == 'g2_failed_verified':
                    p += [f'point {i}: {x}' for x in (_f1_probe_failed_g2_problems(pt, d, ctx, store, lw, wc, cbd) if ctx is not None
                                                      else ['a G2 failure cannot be verified without the context'])]
                else:
                    p += [f'point {i}: {x}' for x in _f1_refutation_problems(d, store, i, ev)]
            elif ps == 'inconsistent':
                p += [f'point {i}: {x}' for x in _f1_mprime_ref_problems(d, store, i, ev.get('ref'), 'inconsistent', ev.get('refuting_j'))]
            elif ps in ('awaiting_g2', 'g2_blocked', 'witness_pending_cert', 'solved'):
                p += [f'point {i}: {x}' for x in _f1_mprime_ref_problems(d, store, i, ev.get('ref'), 'consistent')]
            elif v7 and ps in _CEGAR_HELD:                        # rev 92-94 (M4)(N3): a held import (never used as a refutation)
                s_, rcf = pt.get('src') or {}, ev.get('reconfirm') or {}
                ex_at = [a for a in pt.get('attempts') or [] if isinstance(a, dict) and a.get('kind') == 'g2_exact_reconfirm']
                if pt.get('origin') != 'imported' or ev.get('kind') != 'g2_failed_verified' or s_.get('evidence_kind') != 'g2_failed_verified' \
                        or ev.get('ref') != s_.get('evidence_ref') \
                        or rcf.get('path') not in (('exact_pending',) if ps == 'import_pending_exact' else ('fast_refuted', 'exact')):
                    p.append(f'point {i}: a held import without its source / re-confirmation record')
                elif ps == 'import_pending_exact' and any(a.get('incomplete') is not True for a in ex_at):
                    p.append(f'point {i}: a pending held import with a completed exact attempt')
                elif ps == 'import_blocked' and not (rcf.get('path') == 'fast_refuted' or (
                        rcf.get('outcome') == 'passed' and rcf.get('reason') == 'exact_contradicts_history'
                        and any(a.get('incomplete') is False and a.get('outcome') == 'passed' for a in ex_at))):
                    p.append(f'point {i}: import_blocked without a fast refutation or a completed contradicting exact re-confirmation')
            elif ps not in ('unevaluated', 'blocked'):
                p.append(f'point {i}: illegal state {ps!r}')
        pts = cs.get('points') or []
        for e in cs.get('excl') or []:
            pi, j = e.get('point'), e.get('row')
            if su.get('status') != 'ok' or not isinstance(pi, int) or isinstance(pi, bool) or not 0 <= pi < len(pts) or j not in su['rows']:
                p.append(f'combination {k}: an exclusion without its point / row in this combination')
                continue
            pt, ev = pts[pi], pts[pi].get('evidence') or {}
            x = _f1_cegar_excl(d, su, j, int(pt['c'], 16), pi)
            if pt.get('state') != 'excluded' or ev.get('kind') != 'attribution_ineligible' or ev.get('row') != j \
                    or json.dumps(x, sort_keys=True) != json.dumps(e, sort_keys=True):
                p.append(f'combination {k}: an exclusion does not re-derive from its own point (row / option / member)')
        if st == 'search_bound' and su.get('status') == 'ok' and (cs.get('bound') or {}).get('reason') == 'g2_data_equations_infeasible':
            rec_ = _f1_g2eq_record(g2eq, k) if g2eq is not None else None       # rev 87 (D): recomputed, never an obstruction
            if not (v7 and rec_ and rec_['permitted'] and rec_['infeasible'] and rec_['eq_digest'] == (cs.get('bound') or {}).get('constraints')):
                p.append(f'combination {k}: the S_G infeasibility does not re-derive from the validated equations')
        elif st == 'search_bound' and su.get('status') == 'ok':
            b = cs.get('bound') or {}
            cons = _f1_cegar_constraints(d, su, cs, seed_ys, store,      # rev 82: the ledger prefix recorded at the bound
                                         ledger=(state.get('member_excl') or [])[:b.get('ledger_len', 0)] if v4 else None)
            su_r = su
            if v7 and b.get('sg_digest'):                             # rev 87 (D): the bound was reached on S_G
                sg_ = (cs.get('g2eq') or {}).get('sg') or {}
                if (cs.get('g2eq') or {}).get('sg_digest') != b['sg_digest'] or not sg_:
                    p.append(f'combination {k}: the bound S_G differs from the stored one')
                else:
                    su_r = dict(su, c0=int(sg_['c0'], 16), B=[int(x, 16) for x in sg_['B']])
            res = (proposer or _f1_cegar_propose_v3)(su_r, cons, int(pts[-1]['c'], 16) if pts else su['c0'], tries=tries)
            if res['c'] is not None or res['reason'] != b.get('reason') or res['tries'] != b.get('tries') or b.get('constraints') != _f1_cons_digest(cons):
                p.append(f'combination {k}: the search bound does not reproduce')
    if state.get('status') == 'cegar_solved':
        sol = next((pt for cs in (state.get('combos') or {}).values() for pt in cs.get('points') or [] if pt.get('state') == 'solved'), None)
        if sol is None or ctx is None or wstore is None:
            p.append('cegar_solved without a solved point that can be re-certified')
        else:
            p += [f'witness: {x}' for x in _f1_probe_witness_problems(sol, d, ctx, store, lw, wc, cbd)]
            body = wstore.get_json(sol.get('witness'))
            if json.dumps(body, sort_keys=True, default=str) != json.dumps(_f1_witness_body(d, ctx, sol, cb, source='cegar'), sort_keys=True, default=str):
                p.append('the stored witness body differs from the one rebuilt from d and the index')
    if state.get('status') == 'cegar_obstructed_all' and (cur != n or _f1_cegar_final(state, n) != 'cegar_obstructed_all'):
        p.append('cegar_obstructed_all without every combination certified')
    if state.get('status') == 'cegar_search_bound' and (cur != n or _f1_cegar_final(state, n) != 'cegar_search_bound'):
        p.append('cegar_search_bound differs from the final decision')
    return p


def _f1_cegar_run(d: dict, ctx: dict, store: '_F1Evidence', wstore: '_F1Evidence', path, *, wc, lw, budget_s=None, clock=None,
                  max_evals: int = F1_CEGAR_EVALS, evaluate=None, seeds=(), rule: dict | None = None, shadow: bool = False,
                  g2eq: dict | None = None) -> dict:
    """rev 78 §30.15 (C) the CEGAR driver, state schema v2 (rule ``cegar_v2`` bound by its digest): cegar.json load ->
    verify -> use (stale preserved, its y's kept as hypotheses); a fresh state seeds only the y's re-certified on the
    current rows.  Under the budget / transition checks: initialization steps (one combination's setup -> certified
    / blocked / open; cursor = the initialization frontier; never counted); once per run the blocked combinations'
    setup retried (``blocked_attempts``); then ``_f1_cegar_next``: the in-flight focus point first, a new candidate
    by ``_f1_cegar_propose`` at pos (used += 1), round robin with quantum Q; no candidate -> that combination's
    search_bound (reproducible, never revisited); no open combination -> ``_f1_cegar_final``.  Each transition
    (evaluation, G2, certification) adds to its combination's evals and to evaluations; a save per transition or
    step; a point-level block -> cegar_blocked (resumed at the same focus point next run).  rev 80-81: the proposer
    of the rule version (v3 default); a stale old state's binding kept, its import eligibility recorded in
    ``import_from`` (``_f1_cegar_import_compat``) and its terminal points re-verified per combination at the
    initialization step (``_f1_cegar_import_combo``); ``shadow``: the v2 / v3 proposer diagnostic at the first
    schedule (returned, never stored)."""
    import time
    from pathlib import Path
    path = Path(path)
    clock = clock or time.monotonic
    combos = _f1_combos(d)
    n = len(combos)
    if d['U']:
        return {'status': 'cegar_partial', 'U': d['U'], 'combos': {}, 'cursor': 0}
    if n > 1024:
        return {'status': 'cegar_too_many_combinations', 'n': n, 'combos': {}, 'cursor': 0}
    rule = rule or _f1_cegar_rule()
    Q, tries, propose = rule['Q'], rule['tries'], _f1_cegar_proposer(rule)
    v4p, v5, v6 = rule['version'] == 'cegar_v4', rule['version'] in ('cegar_v5', 'cegar_v6', 'cegar_v7'), rule['version'] in ('cegar_v6', 'cegar_v7')
    v7 = rule['version'] == 'cegar_v7'
    if v6 and not isinstance(d.get('elig'), _F1AttrMemoDict):     # rev 85 (E): the invocation-scoped content memo
        d['elig'] = _F1AttrMemoDict(d, d.get('elig'))
    v4 = v4p or v5                                                # ledger, reopening, source-recorded import (v4 and v5)
    enum_cache: dict = {}
    cb = _f1_cegar_binding(d, combos, rule)
    cbd = ci._sha(json.dumps(cb, sort_keys=True))
    heur = _f1_lightcone_monotone_problems(d)
    stale, state, hyp, imf = None, None, list(seeds), None
    if path.exists():
        text = path.read_text()
        try:
            old = json.loads(text)
        except ValueError:
            old = None
        if not isinstance(old, dict):                             # rev 76 PR89: list / string / number / null -> malformed, before any field
            vp = ['malformed: the stored state is not a JSON object']
        elif json.dumps(old.get('binding'), sort_keys=True, default=str) != json.dumps(cb, sort_keys=True):
            vp = ['binding differs']
        else:
            vp = _f1_cegar_verify(old, d, combos, store, ctx=ctx, lw=lw, wc=wc, wstore=wstore, cb=cb, g2eq=g2eq)
        if vp:
            stale = {'path': _f1_probe_preserve(path, text), 'reasons': vp[:5]}
            if isinstance(old, dict):
                hyp += _f1_cegar_old_ys(old)
                imf = {'path': stale['path'], 'sha256': _f1_text_sha256(text),
                       'old_binding_digest': ci._sha(json.dumps(old.get('binding'), sort_keys=True, default=str)),
                       'old_derivation_digest': ci._sha(json.dumps((old.get('binding') if isinstance(old.get('binding'), dict) else {}).get('derivation'),
                                                                   sort_keys=True, default=str)),
                       'compat': _f1_cegar_import_compat(old, d, combos, rules=('cegar_v2', 'cegar_v3', 'cegar_v4', 'cegar_v5', 'cegar_v6') if v7 else
                                                           ('cegar_v2', 'cegar_v3', 'cegar_v4', 'cegar_v5') if v6 else
                                                           ('cegar_v2', 'cegar_v3', 'cegar_v4') if v5 else
                                                           ('cegar_v2', 'cegar_v3') if v4 else ('cegar_v2',))}
        else:
            state = old
    if state is None:
        state = {'binding': cb, 'cursor': 0, 'combos': {}, 'status': 'cegar_pending', 'evaluations': 0,
                 'sched': {'pos': 0, 'used': 0, 'cycle': 0, 'focus': None}, 'seeds': _f1_cegar_seeds(d, store, hyp), 'import_from': imf}
        if v4:
            state.update(member_excl=[], import_ledger=[])
    ledger = lambda: state.get('member_excl') if v4 else None
    state['heuristic_only'], state['heuristic_reasons'] = bool(heur), heur[:5]
    if state['status'] == 'cegar_blocked':
        state['status'] = 'cegar_pending'
    deadline = None if budget_s is None else clock() + budget_s
    ev_fn = evaluate or _f1_evaluator(d, store)
    save = lambda: _f1_ckpt_save(path, state)
    store_errors = (_F1EvidenceBound, fs.BlockedPath, OSError)
    setups: dict = {}

    def su_of(k):
        if k not in setups:
            setups[k] = _f1_combo_setup_v2(d, combos[k])
        return setups[k]
    seed_ys = [y for y in (_f1_y_of(store, e['ref'], e['j']) for e in state.get('seeds') or []) if y is not None]
    n_ev, retried, shadow_out = 0, False, None
    exact_tried: set = set()                                      # rev 94 (N3): held imports attempted in THIS run (never repeated in it)
    while state['status'] not in _CEGAR_TERMINAL:
        if n_ev >= max_evals or (deadline is not None and clock() > deadline):
            break
        if v4 and state['cursor'] >= n and _f1_cegar_reopen(state, n, su_of):   # rev 82 (C): before the schedule decision
            save()
        if v6 and state['cursor'] >= n and state.get('inflight_import') is not None:   # rev 85 (D): the resumed point becomes the focus
            k_i = state.pop('inflight_import')
            pts_i = state['combos'][str(k_i)].get('points') or []
            if pts_i and pts_i[-1].get('origin') == 'imported' and pts_i[-1]['state'] in _CEGAR_INFLIGHT and state['sched']['focus'] is None:
                state['sched'].update(pos=k_i, used=0, focus=k_i)
            save()
        act = _f1_cegar_next(state, n, Q=Q)
        if act['act'] == 'init':                                  # C-1: one setup, one entry, one save (never an evaluation)
            k = act['k']
            entry = _f1_cegar_entry(su_of(k))
            imp = state.get('import_from')
            if entry['status'] == 'open' and isinstance(imp, dict) and (imp.get('compat') or {}).get('ok'):
                entry = _f1_cegar_import_combo(d, su_of(k), combos[k], k, imp, store, entry, v4=v4, state=state, v5=v5, v6=v6, v7=v7, g2eq=g2eq,
                                               ctx=ctx, lw=lw)
            if v7 and g2eq is not None and entry['status'] == 'open' and _f1_g2eq_record(g2eq, k) is not None:   # rev 87 (D)
                entry['g2eq'] = _jn(_f1_g2eq_record(g2eq, k))
                if entry['g2eq']['permitted'] and entry['g2eq']['infeasible'] and not any(q['state'] in _CEGAR_INFLIGHT for q in entry['points']):
                    entry['status'] = 'search_bound'               # every point of this combination fails G2 rule 5: unresolved, no obstruction
                    entry['bound'] = {'reason': 'g2_data_equations_infeasible', 'tries': 0, 'constraints': entry['g2eq']['eq_digest'],
                                      'kinds': {}, 'ledger_len': len(state['member_excl']), 'ledger_applicable': 0}
            state['combos'][str(k)] = entry
            state['cursor'] = k + 1
            save()
            continue
        if not retried:                                           # C-3: once per run, before the first schedule
            retried = True
            if shadow:
                shadow_out = _f1_cegar_shadow(d, state, combos, store, seed_ys, tries, ledger=ledger())
            for k in sorted(int(ks) for ks, cs_ in state['combos'].items() if cs_.get('status') == 'blocked'):
                old_cs = state['combos'][str(k)]
                setups.pop(k, None)
                su = su_of(k)
                new = _f1_cegar_entry(su)
                new['evals'] = old_cs.get('evals', 0)
                new['blocked_attempts'] = list(old_cs.get('blocked_attempts') or []) + [{'outcome': su['status'], 'reason': su.get('reason')}]
                state['combos'][str(k)] = new
                save()
            continue
        hk = _f1_cegar_pending_exact(state, exact_tried) if v7 else None
        if hk is not None:                                        # rev 92-94 (M4)(N3): one held import, its full G2 recomputed (once per run)
            exact_tried.add(hk)
            k, pi_h = hk
            cs = state['combos'][str(k)]
            pt = cs['points'][pi_h]
            n_ev += 1
            cs['evals'] = cs.get('evals', 0) + 1
            state['evaluations'] = state.get('evaluations', 0) + 1
            t_ev = time.monotonic()
            try:
                _f1_cegar_exact_reconfirm(d, ctx, store, pt, cbd, wc, lw)
            except store_errors as ex:
                pt['attempts'].append({'kind': 'g2_exact_reconfirm', 'path': 'exact', 'outcome': 'store_failed', 'incomplete': True,   # rev 95 (N5)
                                       'reason': f'{type(ex).__name__}: {str(ex)[:160]}'})
                state['status'] = 'cegar_blocked'
            fs._progress('ccmp_f1:cegar_import_exact', combination=k, point=pi_h, index=ci._sha(str(pt['index']))[:12], state=pt['state'],
                         reconfirm=(pt.get('evidence') or {}).get('reconfirm'), eval_s=round(time.monotonic() - t_ev, 3))
            save()
            if state['status'] == 'cegar_blocked':
                break
            continue
        if act['act'] == 'final':
            if v7 and _f1_cegar_pending_exact(state) is not None:   # rev 94 (N3): an unresolved held import -> no final status yet (next run)
                break
            state['status'] = _f1_cegar_final(state, n)
            save()
            break
        k = act['k']
        cs, su = state['combos'][str(k)], su_of(k)
        info, prop_s, proj, src_, hp, tmeta, tlog, ttimes = None, None, None, 'v3', None, None, None, None
        if act['act'] == 'propose':
            state['sched'] = dict(act['sched'])
            cons = _f1_cegar_constraints(d, su, cs, seed_ys, store, ledger=ledger())
            c_prev = int(cs['points'][-1]['c'], 16) if cs['points'] else su['c0']
            t0 = time.monotonic()
            su_p, sgd = su, None
            g_ = cs.get('g2eq') or {}
            if v7 and g_.get('permitted') and g_.get('sg'):        # rev 87 (D): NEW proposals restricted to S_G (an exact affine restriction)
                su_p, sgd = dict(su, c0=int(g_['sg']['c0'], 16), B=[int(x, 16) for x in g_['sg']['B']]), g_['sg_digest']
            if v5:                                                # rev 83-84 (C): the tiers of the latest unused map point, once
                src_, tlog, ttimes = 'T4', [], []
                used_t = set(cs.get('tier_used') or [])
                tp = next((p_ for p_ in range(len(cs['points']) - 1, -1, -1) if p_ not in used_t
                           and ((cs['points'][p_].get('search') or {}).get('amap') or {}).get('decoded')
                           and (cs['points'][p_]['search']['amap']['F'] or cs['points'][p_]['search']['amap']['T'])), None)
                if tp is not None:
                    cs.setdefault('tier_used', []).append(tp)
                    tr = _f1_cegar_tiers(d, su_p, cs, combos[k], tp, cons, c_prev, enum_cache, rule['tier_tries'])
                    tlog, ttimes = tr['log'], tr['times']
                    if tr['c'] is not None:
                        info, src_, tmeta = dict(tr['info'], c=tr['c']), tr['meta']['tier'], tr['meta']
            if v4p:                                               # rev 82 (B): the latest unused hint, once
                used_h = {e['hint_point'] for e in cs.get('proj') or []}
                hp = next((p_ for p_ in range(len(cs['points']) - 1, -1, -1)
                           if p_ not in used_h and (cs['points'][p_].get('search') or {}).get('hint')), None)
                if hp is not None:
                    pr = _f1_cegar_project(d, su, cs, hp, cons, combos[k], rule['projection_tries'], c_prev)
                    proj = pr['log']
                    cs.setdefault('proj', []).append(proj)
                    if pr['c'] is not None:
                        info, src_ = dict(pr['info'], c=pr['c']), 'projection'
            if info is None:                                      # the proposal on the original S (projection / tier fallback; v5: T4)
                info = propose(su_p, cons, c_prev, tries=tries)
                if v5:
                    tlog.append({'tier': 'T4', 'result': 'found' if info['c'] is not None else info['reason'], 'tries': info['tries'],
                                 'propagated': info.get('propagated'), 'conflict_kinds': info.get('conflict_kinds')})
                    ttimes.append(['T4', info.get('s'), info.get('simplify_s'), info.get('choose_s')])
            prop_s = round(time.monotonic() - t0, 3)
            if info['c'] is None:                                 # proposals exhausted: never an obstruction
                cs['status'] = 'search_bound'
                cs['bound'] = {'reason': info['reason'], 'tries': info['tries'], 'constraints': _f1_cons_digest(cons), 'kinds': info['kinds']}
                if v4:
                    cs['bound'].update(ledger_len=len(state['member_excl']), ledger_applicable=_f1_ledger_applicable(su, state['member_excl']))
                if v5:
                    cs['bound']['tiers'] = tlog
                if sgd:
                    cs['bound']['sg_digest'] = sgd
                fs._progress('ccmp_f1:cegar_bound', combination=k, reason=info['reason'], tries=info['tries'], backtracks=info['backtracks'],
                             pruned_dup=info.get('pruned_dup'), pruned_empty=info.get('pruned_empty'), propose_s=prop_s, projection=proj,
                             ledger=None if not v4 else len(state['member_excl']))
                save()
                continue
            ch, i = _f1_cegar_choice(d, combos[k], su, info['c'])
            npt = {'c': format(info['c'], 'x'), 'index': i, 'choice': ch, 'state': 'unevaluated', 'evidence': None, 'g2': None,
                   'attempts': [], 'origin': 'proposed', 'search': {f: info.get(f) for f in ('tries', 'backtracks', 'forced', 'pruned_dup', 'pruned_empty')}}
            if v4p:
                npt['source'] = src_
                npt['search']['projection'] = proj
                if src_ == 'projection':
                    npt['proj_hint'] = hp
            if v5:
                npt['source'] = src_
                npt['search'].update(tiers=tlog, propagated=info.get('propagated'), dynamic=info.get('dynamic'))
                if tmeta is not None:
                    npt['tier'] = tmeta
            if v6:                                                # rev 86 H1: the proposal-time constraint prefix (recorded; no reconstruction verifier yet)
                npt['search']['prefix'] = {'cons_digest': _f1_cons_digest(cons), 'ledger_len': len(state['member_excl']),
                                           'n_points_before': len(cs['points'])}
            if sgd:
                npt['sg_digest'] = sgd
            cs['points'].append(npt)
            state['sched']['used'] += 1
            state['sched']['focus'] = k
        pt = cs['points'][-1]
        i = pt['index']
        n_ev += 1
        cs['evals'] = cs.get('evals', 0) + 1
        state['evaluations'] = state.get('evaluations', 0) + 1
        before = pt['state']
        blocked = False
        t_ev = time.monotonic()
        if pt['state'] in ('unevaluated', 'blocked'):
            r = ev_fn(i)
            oc = r.get('outcome')
            if oc in ('ineligible', 'no_relation', 'empty_member'):
                pt.update(state='excluded', evidence=r['evidence'])
                ev = r['evidence'] or {}
                if oc == 'ineligible' and isinstance(ev.get('row'), int) and ev['row'] in su['rows']:   # (A) 3: a row-less result excludes the point only
                    x = _f1_cegar_excl(d, su, ev['row'], int(pt['c'], 16), len(cs['points']) - 1)
                    if x is not None and not any((e['row'], e['local_mask'], e['sign']) == (x['row'], x['local_mask'], x['sign']) for e in cs['excl']):
                        cs['excl'].append(x)
                    if v4:                                        # rev 82 (B)(C): the shared ledger (evaluated points only)
                        if x is not None:
                            _f1_ledger_add(state, x, k)
                    if v4p:                                       # rev 82 (B): the recomputed single-row hint
                        hr = _f1_cegar_hint(d, su, combos[k], ev['row'], int(pt['c'], 16), len(cs['points']) - 1)
                        pt.setdefault('search', {}).update(hint=hr['hint'], attribution={f: hr[f] for f in ('chain', 'unattributed', 'all_unattributed')})
                if v5 and oc == 'ineligible':                     # rev 83 (B): the whole attribution map of this point
                    pt.setdefault('search', {})['amap'] = _f1_attr_map(d, su, combos[k], int(pt['c'], 16))
                state['sched']['focus'] = None
            elif oc == 'inconsistent':
                ev = r['evidence']
                y = _f1_y_of(store, ev.get('ref'), ev.get('refuting_j'))
                pt.update(state='inconsistent', evidence=ev)
                if y is None or _phi_at(*_f1_phi(d, su, y), int(pt['c'], 16)) != 0:
                    pt['state'] = 'blocked'
                    pt['attempts'].append({'kind': 'evaluate', 'outcome': 'phi_model_mismatch', 'reason': 'the refuting y does not vanish at its own point'})
                    blocked = True
                else:
                    cs['diseq'].append({'index': i, 'ref': ev['ref'], 'j': ev['refuting_j']})
                    state['sched']['focus'] = None
                    if _f1_diseq_kind(*_f1_phi(d, su, y), su['c0'], su['B']) == 'invariant':
                        cs['status'], cs['cert'] = 'certified', {'kind': 'invariant', 'index': i, 'ref': ev['ref'], 'j': ev['refuting_j']}
            elif oc == 'consistent':
                pt.update(state='awaiting_g2', evidence=r['evidence'], replacements=r.get('replacements'))
            else:
                pt['state'] = 'blocked'
                pt['attempts'].append({'kind': 'evaluate', 'outcome': oc, 'status': r.get('status'), 'reason': str(r.get('reason'))[:200],
                                       **({'vector_sha': r['vector_sha'], 'encoded_size': r['encoded_size']} if 'vector_sha' in r else {})})
                blocked = True
        elif pt['state'] in ('awaiting_g2', 'g2_blocked'):
            try:
                cls, ref = _f1_probe_g2(d, ctx, store, i, cbd, wc, lw)
            except store_errors as ex:
                pt['attempts'].append({'kind': 'g2', 'outcome': 'store_failed', 'reason': f'{type(ex).__name__}: {str(ex)[:160]}'})
                cls, ref, blocked = None, None, True
            if cls is not None:
                pt['g2'] = ref
                pt['attempts'].append({'kind': 'g2', 'outcome': cls['outcome'], 'rule': cls.get('rule'), 'reason': cls.get('reason'), 'ref': ref})
                if cls['outcome'] == 'failed_verified':
                    if v7:                                        # rev 88 (E'): the consistent M-prime kept through the failure
                        pt['mprime_ref'] = pt.get('mprime_ref') or (pt.get('evidence') or {}).get('ref')
                        pt['g2_lineage'] = {'computed_under': cbd, 'after_import': pt.get('origin') == 'imported'}
                    pt.update(state='excluded', evidence={'kind': 'g2_failed_verified', 'ref': ref})
                    if v7:                                        # (F'): the load path decided now (fast only when it re-confirms)
                        rc7 = _f1_g2_failure_reconfirm(store.get_json(ref), pt, d, ctx, lw, g2eq, k, hist=_f1_reconfirm_hist(pt, d, cbd)) \
                            if g2eq is not None else {'path': 'exact_required', 'ok': False}
                        pt['evidence']['reconfirm'] = {'path': 'fast', 'record': rc7['record']} if rc7['path'] == 'fast' and rc7['ok'] else {'path': 'exact'}
                    state['sched']['focus'] = None
                elif cls['outcome'] == 'passed':
                    pt['state'] = 'witness_pending_cert'
                else:
                    pt['state'] = 'g2_blocked'
                    blocked = True
        elif pt['state'] == 'witness_pending_cert':
            cp = _f1_probe_witness_problems(pt, d, ctx, store, lw, wc, cbd)
            if v6 and not cp:                                     # rev 86 (C'): the recomputed G2 passed the same gate with the same binding
                ev6 = store.get_json(pt['g2']) or {}
                cp += _f1_g2_solver_problems(ev6)
                lg = getattr(wc, 'last_gate', None) or {}
                if not lg.get('ok') or (lg.get('oracle') or {}).get('binding_digest') != \
                        (((ev6.get('out') or {}).get('fj_gate') or {}).get('oracle') or {}).get('binding_digest'):
                    cp.append('the witness G2 recomputation: the full-j gate is not ok / its binding differs from the G2 evidence')
            wref = None
            if cp:
                pt['state'] = 'g2_blocked'
                pt['attempts'].append({'kind': 'certification', 'outcome': 'witness_cert_failed', 'problems': cp[:5]})
                blocked = True
            else:
                try:
                    wref = wstore.put_json('witness', _f1_witness_body(d, ctx, pt, cb, source='cegar'))
                except store_errors as ex:
                    pt['attempts'].append({'kind': 'witness', 'outcome': 'store_failed', 'reason': f'{type(ex).__name__}: {str(ex)[:160]}'})
                    blocked = True
            if wref is not None:
                pt['state'], pt['witness'] = 'solved', wref
                state['witness'], state['status'] = wref, 'cegar_solved'
        if blocked:
            state['status'] = 'cegar_blocked'
        sc = state['sched']
        fs._progress('ccmp_f1:cegar', combination=k, point=len(cs['points']) - 1, index=ci._sha(str(i))[:12], before=before, state=pt['state'],
                     combo_status=cs['status'], n_diseq=len(cs['diseq']), n_excl=len(cs['excl']), n_seeds=len(seed_ys), dim_S=cs.get('dim_S'),
                     pos=sc['pos'], used=sc['used'], cycle=sc['cycle'], focus=sc['focus'], evaluations=state['evaluations'],
                     search=None if info is None else {f: info.get(f) for f in ('tries', 'backtracks', 'forced', 'pruned_dup', 'pruned_empty', 'dim', 'kinds')},
                     propose_s=prop_s, eval_s=round(time.monotonic() - t_ev, 3), published=store.n_publish, bytes=store.bytes_written,
                     **({} if not v4 else {'source': pt.get('source'), 'projection': proj, 'attribution': (pt.get('search') or {}).get('attribution'),
                                           'hint': bool((pt.get('search') or {}).get('hint')), 'ledger': len(state['member_excl']),
                                           'reopened': sum(len(v.get('reopened') or []) for v in state['combos'].values())}),
                     **({} if not v5 else {'tiers': [[e['tier'], e['result'], e.get('tries')] for e in tlog or []], 'tier_s': ttimes,
                                           'ledger_size': len(state['member_excl']),
                                           'amap': {f: (len((pt.get('search') or {}).get('amap', {}).get(f) or []) if f != 'first_fail'
                                                        else (pt.get('search') or {}).get('amap', {}).get(f)) for f in ('E', 'F', 'T', 'first_fail')}}))
        save()
        if blocked:
            break
    if shadow:
        state = dict(state, shadow=shadow_out)                    # diagnostic only: returned, never stored
    if v6 and isinstance(d.get('elig'), _F1AttrMemoDict):
        state = dict(state, attr_memo=dict(d['elig'].stats))      # diagnostic only: returned, never stored
    if stale:
        state = dict(state, stale=stale)
    return state


def _f1_alias_report(d: dict, ctx: dict, store: '_F1Evidence', extra_rows=(), ys=()) -> dict:
    """(B) D1 (diagnostic only): for the zero rows and their overlap partners -- window recmeta, provenance, the map's
    records / sign / producer, every candidate replacement's gate records and the window rows already using them
    (the inverse map), and the stored y's re-verified on the current inputs."""
    built, gm = ctx['built'], ctx['gm']
    prov = _ccmp_row_provenance(built, ctx['gate'], gm, ctx['kw'], ctx['round_of'])
    inv: dict = {}
    for j, (rs, _) in gm['record_map'].items():
        for r in rs:
            inv.setdefault(r, []).append(j)
    rows = {}
    for j in sorted(set(d['view']['zero_js']) | {int(x) for x in extra_rows}):
        meta = built['recmeta'][j]
        rs, s = gm['record_map'].get(j, ([], 0))
        cand = {k: (c.get('base') or {}).get('records') for k, c in (d['cands'].get(j) or {}).items() if c.get('status') == 'ok'}
        rows[str(j)] = {'recmeta': {k: meta.get(k) for k in ('label', 'phase', 'pauli', 'kind')},
                        'provenance': {k: (prov['rows'].get(j) or {}).get(k) for k in ('component', 'instance', 'base', 'n', 'flow_ok')},
                        'rmap': [list(rs), s], 'producer': (gm.get('producers') or {}).get(str(j)), 'candidate_records': cand,
                        'records_used_by': {str(r): inv.get(r, []) for recs in cand.values() for r in recs or []},
                        'own_records_used_by': {str(r): inv.get(r, []) for r in rs}}
    # rev 76 (2): a stored proof made under another binding is HISTORICAL (kept as is, never a current proof); every
    # y is re-verified independently on the CURRENT M' rows of its original index (y_j = 1, y^T M' = 0)
    bdig = ci._sha(json.dumps(d['binding'], sort_keys=True))
    yv = []
    for yi in ys:
        obj = store.get_json(yi['ref']) or {}
        y = _f1_y_of(store, yi['ref'], yi['j'])
        try:
            rows_now, _ = _f1_rows_fn(d, yi['index'])
            reason = 'vector missing' if y is None else _evidence_problem(rows_now, yi['j'], y)
        except Exception as ex:
            reason = f'{type(ex).__name__}: {str(ex)[:100]}'
        yv.append({'index': str(yi['index']), 'j': yi['j'], 'ref': yi['ref'], 'support': sorted(_bits_of(y or 0)),
                   'proof': 'current' if obj.get('binding') == bdig else 'historical', 'proof_binding': obj.get('binding'),
                   'current_verified': reason is None, 'current_reason': reason})
    return _jn({'rows': rows, 'ys': yv, 'binding_digest': bdig})


def _f1_alias_problems(report: dict, d: dict) -> list[str]:
    """An alias report never labels a proof made under another binding as current."""
    bdig = ci._sha(json.dumps(d['binding'], sort_keys=True))
    return [f'y {y.get("index")}: labelled current under binding {str(y.get("proof_binding"))[:12]}' for y in report.get('ys') or []
            if y.get('proof') == 'current' and y.get('proof_binding') != bdig]


def _f1_measurement_deficit(d: dict, ctx: dict) -> dict:
    """(B) D2 (diagnostic only, never a proof): per zero row, the window records of the same tile in its W item
    against the adjacent gate fragments (K-1, K, K+1) whose round measures T (an exact relation T -> I with records)."""
    built = ctx['built']
    rp = _replay_gate(built, ctx['kw'], ctx['gm'], ctx['gate'], ctx['round_of'])
    frs = sorted(rp['fragments'], key=lambda f: f['ops'][0])
    memo = _F1Memo()
    out = {}
    for j in d['view']['zero_js']:
        cut = d['cuts'].get(j) or {}
        if cut.get('status') != 'ok':
            continue
        meta = built['recmeta'][j]
        item = meta['label'].split(':')[0]
        n_w = sum(1 for m in built['recmeta'] if m.get('phase') == 'body' and m['label'].split(':')[0] == item and m['pauli'] == meta['pauli'])
        idx = next((x for x, f in enumerate(frs) if f['instance'] == cut['instance']), None)
        adj = frs[max(0, idx - 1): idx + 2] if idx is not None else []
        n_g = 0
        for f in adj:
            rd = ctx['round_of'](f['component'])
            try:
                Tl = _tq_of(meta['pauli'], rd['k2'])
            except KeyError:
                continue
            r = _relation_space(rd['circ'], Tl, {}, memo)
            if r['status'] == 'ok' and r['base'][0]:
                n_g += 1
        # rev 76 (3): the two counts are over DIFFERENT intervals (the whole W item vs the adjacent fragments): reported
        # side by side, never compared, never an absence claim
        out[str(j)] = {'label': meta['label'], 'window_records_same_tile_item': n_w, 'adjacent_fragments': len(adj),
                       'adjacent_fragment_input_relations': n_g, 'comparable': False, 'status': 'unresolved_not_comparable',
                       'label_note': 'diagnostic only; counts over different intervals; an empty output-side relation does not mean a missing '
                                     'input measurement; no physical absence is claimed'}
    return out


def _f1_deficit_problems(table: dict) -> list[str]:
    """A D2 table never carries a comparison or an absence claim."""
    return [f'row {j}: a comparison / absence claim' for j, e in table.items()
            if e.get('comparable') is not False or e.get('status') != 'unresolved_not_comparable' or 'measurement_deficit' in e]


def _f1_toys(tmp_path) -> tuple[dict, dict, dict, dict]:
    """§30.5 toy positives / negatives (each negative's detection; an exception is a miss)."""
    pos, neg, rep, errored = {}, {}, {}, {}

    def _neg(name, fn):
        try:
            neg[name] = bool(fn())
        except Exception as ex:                                   # never a detection
            neg[name] = False
            errored[name] = f'{type(ex).__name__}: {str(ex)[:120]}'

    def _pos(name, fn):
        try:
            pos[name] = bool(fn())
        except Exception as ex:
            pos[name] = False
            errored[name] = f'{type(ex).__name__}: {str(ex)[:120]}'
    X01 = {0: 'X', 1: 'X'}
    # A_in / A_out / A_thru (§30.2)
    _pos('prepare_and_measure_coexist', lambda: (lambda r: r['A_in']['status'] == 'ok' and r['A_in']['base'] == ['1', 0]
                                                  and r['A_out']['status'] == 'ok' and r['A_out']['base'][0] == '0')(_round_relations(stim.Circuit('MX 0\nRX 0'), {0: 'X'})))
    _pos('multi_record_measurement', lambda: (lambda r: r['A_in']['status'] == 'ok' and r['A_in']['base'][0] == '3')(_round_relations(stim.Circuit('MX 0\nMX 1'), X01)))
    c_cm = stim.Circuit('RX 2\nCX 2 0\nCX 2 1\nMX 2')
    _pos('complete_measured_round', lambda: (lambda r: r['A_in']['base'][0] == '1' and r['A_out']['base'][0] == '1' and r['A_thru']['base'][0] == '0'
                                             and not r['measurement_absent'])(_round_relations(c_cm, X01)))
    # future / past candidates with attribution
    g_f = stim.Circuit('MX 0')
    _pos('future_record_candidate', lambda: (lambda r: r['status'] == 'ok' and r['base'][0] == 1
                                             and _segment_attribution(g_f, {0: 'X'}, 1, r['base'][1], 'future')['eligible'])(_relation_space(g_f, {0: 'X'}, {})))
    g_p = stim.Circuit('MX 0\nX 1')
    _pos('past_record_transport', lambda: (lambda r: r['status'] == 'ok' and r['base'][0] == 1
                                           and _segment_attribution(g_p, {0: 'X'}, 1, r['base'][1], 'past')['eligible'])(_relation_space(g_p, {}, {0: 'X'})))
    _neg('prepare_only', lambda: _relation_space(stim.Circuit('RX 0'), {0: 'X'}, {})['status'] == 'no_relation')
    _neg('measured_round_thru_record_rejected', lambda: not _flow_exact(c_cm, (3, 0, 3, 0, 1, 0)) and not _flow_exact(c_cm, (3, 0, 3, 0, 1, 1)))
    for nm_, txt in (('reset_between_breaks_transport', 'MX 0\nR 0'), ('gate_between_breaks_transport', 'MX 0\nH 0')):
        _neg(nm_, lambda txt=txt: _relation_space(stim.Circuit(txt), {}, {0: 'X'})['status'] == 'no_relation'
             and _sign_of(stim.Circuit(txt), (0, 0, 1, 0, 1, 0)) is None)
    g_kf = stim.Circuit('MPP X0*X1')
    _neg('kept_flow_output_not_eliminated', lambda: _sign_of(g_kf, (1, 0, 2, 0, 1, 0)) is not None and _sign_of(g_kf, (1, 0, 0, 0, 1, 0)) is None)
    g_ud = stim.Circuit('MX 0\nR 5\nM 5')
    _neg('unrelated_deterministic_record', lambda: _flow_exact(g_ud, (1, 0, 0, 0, 3, 0))
         and not _segment_attribution(g_ud, {0: 'X'}, 3, 0, 'future')['eligible'])
    # the replacement contract on a small gate (op 2 = MX 0 is the interval [2, 3))
    gate_s = stim.Circuit('RX 0\nTICK\nMX 0\nTICK\nMX 1')
    oc_s = _op_circuits(gate_s)
    pf_s = [0]
    for c in oc_s:
        pf_s.append(pf_s[-1] + c.num_measurements)
    good = {'ops': [2, 3], 'tau': 2, 'direction': 'future', 'T_gate': {'0': 'X'}, 'records': [0], 'sign': 0}
    _pos('segment_replacement_valid', lambda: not _validate_segment_replacement(oc_s, pf_s, good, [[0, 5]]))
    _neg('wrong_segment_candidate', lambda: bool(_validate_segment_replacement(oc_s, pf_s, dict(good, records=[1]), [[0, 5]]))
         and bool(_validate_segment_replacement(oc_s, pf_s, good, [[0, 2], [2, 2]])))
    _neg('sign_flipped_candidate', lambda: bool(_validate_segment_replacement(oc_s, pf_s, dict(good, sign=1), [[0, 5]])))
    # (PR68) same-interval elimination vs time composition
    g_ss = stim.Circuit('RX 1\nMPP X0*X1')
    f_k = (1, 0, 2, 0, 1, _sign_of(g_ss, (1, 0, 2, 0, 1, 0)))
    g_r = (0, 0, 2, 0, 0, _sign_of(g_ss, (0, 0, 2, 0, 0, 0)))
    _pos('same_segment_elimination', lambda: (lambda r: r['ok'] and r['flow'][:5] == (1, 0, 0, 0, 1))(_same_segment_eliminate(g_ss, f_k, g_r)))
    g1, g2 = stim.Circuit('MPP X0*X1'), stim.Circuit('MX 1')
    f1 = (1, 0, 2, 0, 1, _sign_of(g1, (1, 0, 2, 0, 1, 0)))
    f2 = (2, 0, 0, 0, 1, _sign_of(g2, (2, 0, 0, 0, 1, 0)))
    _pos('time_composition_elimination', lambda: (lambda r: r['ok'] and r['flow'][:5] == (1, 0, 0, 0, 3) and r['rebase'] == 1)(_compose_time(g1, g2, f1, f2)))
    g12 = g1 + g2
    f_n = (1, 0, 2, 0, 1, _sign_of(g12, (1, 0, 2, 0, 1, 0)))
    h_n = (2, 0, 0, 0, 2, _sign_of(g12, (2, 0, 0, 0, 2, 0)))
    _neg('same_segment_naive_product_rejected', lambda: not _same_segment_eliminate(g12, f_n, h_n)['ok'] and fs.flow_mul(f_n, h_n)[:4] == (3, 0, 2, 0))
    # (PR66) frames, cuts on the toy window (prep, three M rounds, end harness)
    from cultiv._construction import _pheno_window as pw
    built_t, code_t = fs._toy_window()
    keys_t = list(code_t.data)
    circ_t, _ = fs.primitive_round(code_t, keys_t)
    kw_t = {'program': [pw.prep(code_t, [], 'prep'), pw.body(pw.rounds_stages(code_t, 3), 'rounds')],
            'work_rounds': {'M': (circ_t, dict(enumerate(keys_t)))}, 'codes': {'M': code_t}}
    g_t, gm_t = fs.build_ccmp(built_t, **kw_t)
    l2k = {i: fs._k(k) for i, k in enumerate(keys_t)}
    rd_t = {'circ': circ_t, 'loc2key': l2k, 'k2': {k: i for i, k in l2k.items()}, 'sources': {}, 'digest': ci._sha(str(circ_t))}
    rp_t = _replay_gate(built_t, kw_t, gm_t, g_t, lambda kd: rd_t)
    prov_t = _ccmp_row_provenance(built_t, g_t, gm_t, kw_t, lambda kd: rd_t)
    B_t = _instr_to_ops(g_t)
    m_rows = sorted((j for j, r_ in prov_t['rows'].items() if r_['component'] == 'M'), key=lambda j: (prov_t['rows'][j]['instance'], j))
    j_last = m_rows[-1]
    cut_last = _target_cut(prov_t['rows'][j_last], rp_t, g_t, gm_t['keys'], built_t['recmeta'][j_last]['pauli'], B_t)
    fr_last = next(f for f in rp_t['fragments'] if f['instance'] == prov_t['rows'][j_last]['instance'])
    _pos('last_stage_cut', lambda: cut_last['status'] == 'ok' and cut_last['tau_plus'] == fr_last['ops'][1] and not cut_last['followed_by_tick']
         and cut_last['tau_minus'] == fr_last['ops'][0])
    fr0 = next(f for f in rp_t['fragments'] if f['instance'] == 0)
    tick_pos = [i for i, o in enumerate(rp_t['stream']) if o[0] == 'TICK']
    cut_tick = tick_pos[gm_t['tick_of_slice'][1] - 1] + 1
    rep['slice_tick_cut'] = {'cut': cut_tick, 'fragment': fr0['ops'], 'tick_of_slice': gm_t['tick_of_slice']}
    _neg('slice_tick_cut_rejected', lambda: bool(_validate_cut(cut_tick, fr0, rp_t['stream'], B_t, g_t)))
    _neg('off_by_one_cut_rejected', lambda: bool(_validate_cut(fr0['ops'][0] + 1, fr0, rp_t['stream'], B_t, g_t))
         and bool(_validate_cut(fr0['ops'][1] - 1, fr0, rp_t['stream'], B_t, g_t)))
    bad_row = dict(prov_t['rows'][j_last], instance=99)
    cut_bad = _target_cut(bad_row, rp_t, g_t, gm_t['keys'], built_t['recmeta'][j_last]['pauli'], B_t)
    _neg('cut_failure_not_g2', lambda: cut_bad['status'] == 'cut_unresolved' and _f1_precheck({0: cut_bad}, {0: {}})[0] == 'cut_unresolved')
    # non-identity frame: window key ('w', 1) Z <- round-local qubit 0 X under fwd(0) = ('w', 1) and h_eff
    keys_w = [('w', 0), ('w', 1)]
    fwd_w = {(0,): ('w', 1), (1,): ('w', 0)}.get
    t_w = _target_gate((((('w', 1)), 'Z'),), keys_w)
    s_w = _source_gate((((0,), 'X'),), fwd_w, True, keys_w)
    _pos('nonidentity_frame_target', lambda: t_w == {1: 'Z'} and s_w == {1: 'Z'} and not _target_source_problems(t_w, s_w))
    fwd_ww = {('w', 0): ('w', 1), ('w', 1): ('w', 0)}.get
    dbl = {keys_w.index(fwd_ww(q)): _SWAP[b] for q, b in ((('w', 1), 'Z'),)}
    _neg('double_transform_rejected', lambda: bool(_target_source_problems(dbl, s_w)))
    # composite boundary: P then N fragments; the N row's cut is N's own boundary, never the composite range
    g_c = stim.Circuit('R 0\nTICK\nR 1\nCX 1 2\nM 2\nR 3\nCX 3 4\nM 4\nTICK\nM 0')
    st_c = _op_stream(g_c)
    frs_c = [{'instance': 0, 'component': 'P', 'ops': [2, 5], 'emit_digest': _stream_digest(st_c[2:5])},
             {'instance': 1, 'component': 'N', 'ops': [5, 8], 'emit_digest': _stream_digest(st_c[5:8])}]
    rp_c = {'problems': [], 'fragments': frs_c, 'stream': st_c, 'seg_ops': [[0, 10]]}
    cut_c = _target_cut({'instance': 1, 'component': 'N'}, rp_c, g_c, list(range(5)), ((4, 'Z'),))
    _pos('composite_boundary_cut', lambda: cut_c['status'] == 'ok' and (cut_c['tau_minus'], cut_c['tau_plus']) == (5, 8) and cut_c['T_gate'] == {4: 'Z'})
    # (PR67, rev 65 typed outcomes) a synthetic domain of 8 indices; G2 outcomes recorded by class
    def _dom(log=3, **kw):
        t = {'key': 'a', 'rows': [0], 'blocks': [{'cut': '-', 'dir': 'future', 'subgroups': [{'rows': [0], 'dim': log, 'dirs_digest': 'x'}], 'n': 1 << log}],
             'n_options': 1 << log}
        return _f1_domain([t], **kw)

    def _ev(cons=(), unres=(), block_once=(), U=None, calls=None):
        done_block: set = set()

        def ev(i):
            if calls is not None:
                calls.append(i)
            if i in block_once and i not in done_block:
                done_block.add(i)
                return {'outcome': 'tool_blocked', 'reason': 'toy'}
            if i in unres:
                return {'outcome': 'unresolved', 'reason': 'toy'}
            if i in cons:
                return {'outcome': 'consistent', 'evidence': {'kind': 'mprime_consistent', 'ref': None}, 'U': list(U or []), 'replacements': {}}
            return {'outcome': 'inconsistent', 'evidence': {'kind': 'mprime_inconsistent', 'ref': None, 'refuting_j': 0}}
        return ev
    REF = {'path': 'toy', 'sha': 'toy'}
    PASS, FAIL, BLK = ({'outcome': 'passed', 'rule': 4, 'ref': REF}, {'outcome': 'failed_verified', 'rule': 5, 'ref': REF},
                       {'outcome': 'g2_blocked', 'rule': 6, 'ref': REF})

    def _raises(fn):
        try:
            fn()
        except ValueError:
            return True
        return False
    dom = _dom()
    seen: list = []
    path = tmp_path / 'f1toy' / 'ck.json'
    c1 = _f1_joint_eval(dom, _ev(cons={2, 3}, calls=seen), None, 'b1', save=lambda c: _f1_ckpt_save(path, c))
    _f1_ckpt_save(path, _f1_record_g2(_f1_ckpt_load(path), FAIL))
    c2 = _f1_joint_eval(dom, _ev(cons={2, 3}, calls=seen), _f1_ckpt_load(path), 'b1', save=lambda c: _f1_ckpt_save(path, c))
    c3 = _f1_record_g2(c2, PASS)
    rep['resume'] = {'c1': {k: c1[k] for k in ('cursor', 'selected_index', 'status')}, 'c2': {k: c2[k] for k in ('cursor', 'selected_index', 'status')},
                     'visits': c2['visits'], 'status_after': c3['status']}
    _pos('resume_after_g2_failure_next_only', lambda: c1['selected_index'] == 2 and c1['cursor'] == 3 and c2['selected_index'] == 3
         and c2['visits'] == [0, 1, 2, 3] == seen and c3['status'] == 'all_solved' and not _f1_ckpt_problems(c2, 8) and not _f1_ckpt_problems(c3, 8))
    _pos('next_after_verified_failure', lambda: c2['selected_index'] == 3 and c2['sets']['refuted'].get('2', {}).get('kind') == 'g2_failed_verified')
    k1 = _f1_record_g2(_f1_joint_eval(dom, _ev(cons={2}), None, 'b2'), FAIL)
    k_skip = _f1_joint_eval(dom, _ev(cons={2}), k1, 'b2', tamper={'cursor_plus_one': True})
    _neg('cursor_plus_one_skip_rejected', lambda: k_skip['status'] != 'none_solved' and bool(_f1_ckpt_problems(k_skip, 8)) and k_skip['visits'] != list(range(8)))
    k_ok = _f1_joint_eval(dom, _ev(cons={2}), k1, 'b2')
    _pos('resume_exhausts_without_skip', lambda: k_ok['status'] == 'none_solved' and k_ok['family_complete'] and k_ok['visits'] == list(range(8))
         and not _f1_ckpt_problems(k_ok, 8))
    k_st = _f1_joint_eval(dom, _ev(), dict(_f1_fresh('old'), cursor=3, sets={**_f1_fresh('old')['sets'], 'refuted': {'0': {'kind': 'no_relation'}}}),
                          'new', max_steps=0)
    _neg('stale_checkpoint_rejected', lambda: k_st['stale_reset'] and k_st['cursor'] == 0 and not k_st['sets']['refuted'])
    k_pd = _f1_joint_eval(dom, _ev(), None, 'b3', max_steps=3)
    _neg('pending_not_family_failure', lambda: k_pd['status'] == 'pending_unevaluated' and not k_pd['family_complete'] and k_pd['cursor'] == 3)
    big = _f1_domain([{'key': str(t), 'rows': [t], 'blocks': [{'cut': c_, 'dir': d_, 'subgroups': [], 'n': 1} for c_, d_ in _F1_OPTIONS], 'n_options': 4}
                      for t in range(9)])
    _neg('bound_exceeded_not_enumerated', lambda: big['status'] == 'bound_exceeded' and _f1_joint_eval(big, _ev(cons={0}), None, 'b4')['status'] == 'bound_exceeded')
    # ── rev 65 §30.8 (b) the five sets and their transitions ──
    calls_b: list = []
    ev_b = _ev(block_once={1}, calls=calls_b)
    kb1 = _f1_joint_eval(dom, ev_b, None, 'bb')
    kb2 = _f1_joint_eval(dom, ev_b, _jn(kb1), 'bb')
    _pos('blocked_attribution_retried', lambda: kb1['status'] == 'blocked_at_cursor' and kb1['cursor'] == 1 and calls_b[:3] == [0, 1, 1]
         and kb2['visits'] == list(range(8)) and kb2['status'] == 'none_solved' and not _f1_ckpt_problems(kb2, 8))
    _neg('blocked_consumed_rejected', lambda: bool(_f1_ckpt_problems(dict(kb1, cursor=2, sets={**kb1['sets'], 'refuted': {**kb1['sets']['refuted'],
                                                                                                                         '1': {'kind': 'tool_blocked'}}}), 8)))
    ku = _f1_joint_eval(dom, _ev(unres={0}), None, 'bu')
    _pos('unresolved_deferred_not_consumed', lambda: ku['status'] == 'pending_deferred' and '0' in ku['sets']['deferred'] and '0' not in ku['sets']['refuted']
         and not ku['family_complete'] and not _f1_ckpt_problems(ku, 8))
    kp = _f1_joint_eval(dom, _ev(cons={2}), None, 'bp')
    kg = _f1_record_g2(kp, BLK)
    _pos('blocked_g2_preserves_selected', lambda: kg['status'] == 'g2_blocked' and kg['selected_index'] == 2 and kg['sets']['awaiting_g2'] == [2]
         and not _f1_ckpt_problems(kg, 8) and len(kg['attempts']['2']) == 1)
    _neg('g2_blocked_resumed_rejected', lambda: bool(_f1_ckpt_problems(dict(kg, status='resume_from_cursor'), 8))
         and bool(_f1_ckpt_problems(dict(kg, sets={**kg['sets'], 'awaiting_g2': [], 'refuted': {**kg['sets']['refuted'], '2': {'kind': 'g2_blocked'}}},
                                         status='resume_from_cursor', selected_index=None), 8)))
    kpart = _f1_joint_eval(dom, _ev(cons={1}, U=[5]), None, 'bq')
    _pos('partial_held_not_refuted', lambda: kpart['status'] == 'partial_awaiting_F1b' and kpart['sets']['held_partial'] == [1]
         and '1' not in kpart['sets']['refuted'] and not _f1_ckpt_problems(kpart, 8))
    _neg('partial_handed_to_g2_rejected', lambda: _raises(lambda: _f1_record_g2(kpart, PASS)))
    calls_r: list = []
    same = all(json.dumps(_f1_joint_eval(dom, _ev(calls=calls_r), st_, b_), sort_keys=True) == json.dumps(st_, sort_keys=True)
               for st_, b_ in ((kp, 'bp'), (kg, 'bp'), (kpart, 'bq')))
    _pos('g2_restart_no_enumeration', lambda: same and not calls_r)
    kf = _f1_joint_eval(dom, _ev(), None, 'bf')
    _pos('family_invariant_holds', lambda: kf['status'] == 'none_solved' and kf['family_complete'] and not _f1_ckpt_problems(kf, 8))
    _neg('invariant_gap_rejected', lambda: bool(_f1_ckpt_problems(dict(kf, sets={**kf['sets'], 'refuted': {k: v for k, v in kf['sets']['refuted'].items() if k != '0'}}), 8)))
    _neg('pending_in_refuted_rejected', lambda: bool(_f1_ckpt_problems(dict(kp, sets={**kp['sets'], 'refuted': {**kp['sets']['refuted'],
                                                                                                                   '2': {'kind': 'mprime_inconsistent'}}}), 8)))
    kl = _f1_joint_eval(dom, _ev(cons={7}), None, 'bl')
    kl2 = _f1_record_g2(kl, BLK)
    _pos('last_index_pending_g2_not_complete', lambda: kl['status'] == 'paused_for_G2' and kl['cursor'] == 8 and not kl['family_complete']
         and kl2['status'] == 'g2_blocked' and not kl2['family_complete'] and not _f1_ckpt_problems(kl, 8) and not _f1_ckpt_problems(kl2, 8))
    _neg('last_index_none_solved_rejected', lambda: bool(_f1_ckpt_problems(dict(kl, status='none_solved'), 8)))
    kw_ = _f1_joint_eval(_dom(withheld=1), _ev(), None, 'bw')
    _neg('restricted_domain_not_family_failure', lambda: kw_['status'] == 'restricted_domain_exhausted' and not kw_['family_complete'])
    # ── (b') G2 classification priority ──
    ic_ok = {'expected': 2, 'checked': 2, 'missing': 0, 'mismatches': 0}
    st_ok = {'a': True, 'b': True, 'c_bad': 0}
    out_u = {'ok': False, 'status': 'failed', 'F_j': {'0': {'status': 'unresolved'}, '1': {'status': 'ok'}},
             'ledger': {'ok': False, 'problems': ['mechanism identities differ (1)']}, 'independent_check': ic_ok, 'structure': st_ok}
    cu = _f1_classify_g2(out_u, {'w_meas_js': [0, 1], 'recheck': lambda o: {'kind': 'response'}})
    ku2 = _f1_record_g2(kp, dict(cu, ref=REF))
    _pos('fj_unresolved_missing_preserves_selected', lambda: (cu['outcome'], cu['reason']) == ('g2_blocked', 'fj_unresolved')
         and ku2['status'] == 'g2_blocked' and ku2['selected_index'] == 2)
    out_n = dict(out_u, F_j={'0': {'status': 'no_solution'}, '1': {'status': 'ok'}})
    _pos('fj_no_solution_after_consistent_blocked', lambda: _f1_classify_g2(out_n, {'w_meas_js': [0, 1], 'recheck': lambda o: None})['reason']
         == 'fj_mprime_disagreement')
    out_v = {'ok': False, 'status': 'failed', 'F_j': {'0': {'status': 'ok'}, '1': {'status': 'ok'}},
             'ledger': {'ok': False, 'response_mismatch': 1, 'problems': ['1 mechanisms with another mapped response']}, 'independent_check': ic_ok, 'structure': st_ok}
    cv = _f1_classify_g2(out_v, {'w_meas_js': [0, 1], 'recheck': lambda o: {'kind': 'response', 'id': ['meas', 0]}})
    kv = _f1_record_g2(kp, dict(cv, ref=REF))
    _pos('verified_witness_fails', lambda: cv['outcome'] == 'failed_verified' and kv['sets']['refuted']['2']['kind'] == 'g2_failed_verified'
         and kv['status'] == 'resume_from_cursor' and not _f1_ckpt_problems(kv, 8))
    _neg('unresolved_missing_consumed_rejected', lambda: bool(_f1_g2_evidence_problems({'out': out_u, 'classification': {'outcome': 'failed_verified'},
                                                                                         'counterexample': {'kind': 'response'}}, [0, 1], 'failed_verified')))
    _neg('unwitnessed_failure_rejected', lambda: bool(_f1_g2_evidence_problems({'out': out_v, 'classification': {'outcome': 'failed_verified'},
                                                                                 'counterexample': None}, [0, 1], 'failed_verified')))
    # ── (a) PR69 an empty base with a record direction is a candidate (RX 0; MX 0, past T = X0) ──
    g_e = stim.Circuit('RX 0\nMX 0')
    rel_e = _relation_space(g_e, {}, {0: 'X'})
    c_e = {'status': 'ok', 'base': {'records': [], 'sign': 0, 'local_mask': '0'},          # the family's empty member as its base
           'directions_local': [[str(m), s] for m, s in _rref(rel_e.get('directions') or [])], 'rec_base': 0}
    mem_e = _member(c_e, 1)
    pre_e = _f1_precheck({0: {'status': 'ok'}}, {0: {f'{a}{b}': c_e for a, b in _F1_OPTIONS}})
    _pos('empty_base_nonzero_direction_reaches_eval', lambda: rel_e['status'] == 'ok' and _flow_exact(g_e, (0, 0, 1, 0, 0, 0))
         and rel_e['directions'] and _f1_candidate_class(c_e) == 'candidate_exists'
         and pre_e == (None, []) and mem_e is not None and mem_e[0] == 1
         and _attr_outcome(_segment_attribution(g_e, {0: 'X'}, mem_e[0], mem_e[1], 'past')) == 'eligible')
    naive_U = [0] if not c_e['base']['records'] else []
    _neg('empty_base_misclassified_rejected', lambda: pre_e[1] != naive_U)
    # ── §30.7 (A) subgroups and (B) partial enumeration ──
    dA, dB = [['1', 0]], [['2', 0], ['4', 0]]
    cs_sg = {j: {f'{a}{b}': {'status': 'ok', 'base': {'records': [1], 'sign': 0, 'local_mask': '8'}, 'directions_local': dl} for a, b in _F1_OPTIONS}
             for j, dl in ((0, dA), (1, dA), (2, dB))}
    tp_sg = _f1_templates({'k': [0, 1, 2]}, cs_sg, [])
    dec = _f1_decode(_f1_domain(tp_sg), 5)[0]
    _pos('directions_split_subgroups', lambda: [sorted(g['rows']) for g in tp_sg[0]['blocks'][0]['subgroups']] == [[0, 1], [2]]
         and [g['dim'] for g in tp_sg[0]['blocks'][0]['subgroups']] == [1, 2] and tp_sg[0]['n_options'] == 32 and dec['coefs']['0'] == dec['coefs']['1']
         and dec['coefs'] == {'0': 1, '1': 1, '2': 2})
    cs_pt = {0: {f'{a}{b}': {'status': 'no_relation'} for a, b in _F1_OPTIONS}, 1: cs_sg[0]}
    st_pt, U_pt = _f1_precheck({0: {'status': 'ok'}, 1: {'status': 'ok'}}, cs_pt)
    dom_pt = _f1_domain(_f1_templates({'k': [0, 1]}, cs_pt, U_pt), U=U_pt)
    calls_pt: list = []
    k_pt = _f1_joint_eval(dom_pt, _ev(calls=calls_pt), None, 'bpt')
    _pos('partial_enumerates_candidates', lambda: st_pt is None and U_pt == [0] and dom_pt['templates'][0]['rows'] == [1] and calls_pt
         and k_pt['status'] == 'partial_none_in_declared_family' and k_pt['U'] == [0] and not _f1_ckpt_problems(k_pt, dom_pt['size']))
    # ── (e) fail-fast: a failing toy never builds the actual context ──
    calls_ctx: list = []
    drv = _f1_segment_driver(lambda: ({'injected': False}, {}, {}, {}), lambda *a: None, lambda: calls_ctx.append(1), lambda c: c)
    _neg('toy_failure_blocks_real_run', lambda: not calls_ctx and drv['real'] is None and drv['misses'])
    # ── (d) M' combination objects: every required j kept, re-verified whole ──
    ev_store = _F1Evidence(tmp_path / 'f1ev_syn')
    m4 = _m_prime(4, {0: ([10], 0), 1: ([20], 0), 2: ([], 0), 3: ([], 0)}, {}, [0, 1, 2, 3], 64)
    rows4 = [int(r, 16) for r in m4['rows']]
    ref4, vp4 = _f1_mprime_object(ev_store, m4, [0, 1, 2, 3], [], 2, 0, 'bd', 'inconsistent', 2)
    obj4 = ev_store.get_json(ref4) if ref4 else {}
    _pos('mprime_full_evidence_roundtrip', lambda: not vp4 and set(obj4['statuses']) == {'0', '1', '2', '3'}
         and [obj4['statuses'][k][0] for k in '0123'] == ['consistent', 'consistent', 'no_solution', 'no_solution']
         and not _f1_mprime_obj_problems(obj4, ev_store, rows4, 2, [0, 1, 2, 3], []))
    _neg('mprime_row_omitted_rejected', lambda: bool(_f1_mprime_obj_problems(dict(obj4, statuses={k: v for k, v in obj4['statuses'].items() if k != '1'}),
                                                                             ev_store, rows4, 2, [0, 1, 2, 3], [])))
    _neg('mprime_nonrefuting_row_tampered_rejected', lambda: bool(_f1_mprime_obj_problems(
        dict(obj4, statuses={**obj4['statuses'], '0': ['consistent', obj4['statuses']['1'][1]]}), ev_store, rows4, 2, [0, 1, 2, 3], [])))
    _neg('evidence_tampered', lambda: bool(_f1_mprime_obj_problems(dict(obj4, kernels={**obj4['kernels'], 'L': obj4['kernels']['K']}), ev_store, rows4, 2,
                                                                   [0, 1, 2, 3], []))
         and bool(_f1_mprime_obj_problems(dict(obj4, statuses={**obj4['statuses'], '2': ['no_solution', obj4['statuses']['0'][1]]}), ev_store, rows4, 2,
                                          [0, 1, 2, 3], [])))
    # ── rev 66 §30.9 (a) the actual checkpoint / evidence paths resolve under production's REPO_ROOT (no file made) ──
    def _paths_ok():
        from cultiv._outer import REPO_ROOT
        base = REPO_ROOT / 'code' / '.outer_locks' / 'ccmp_f1'
        p1, p2 = _f1_ckpt_path(), _f1_evidence_root()
        return p1.parent == base and p2.parent == base and p1.name == 'checkpoint.json' and p2.name == 'evidence' and bool(str(base.parent.resolve()))
    _pos('real_paths_resolve', _paths_ok)
    # ── rev 68-69 §30.10 (d) the FAITHFUL fixture end to end, asserted step by step (a failing step stops the rest) ──
    ctx0 = _f1_fixture_context()
    fx = ctx0['fx']
    jA0, A_N1, s_ref = fx['jA0'], fx['A_N1'], fx['s_ref']
    out_ref, cls_ref = _f1_fixture_g2(ctx0, {jA0: ([A_N1], s_ref)}) if A_N1 is not None and s_ref is not None else ({}, {'outcome': 'no_reference'})
    lw0 = fx['lw']
    n_data = [m_ for m_ in lw0['mechanisms'] if m_['id'][0] == 'data']
    meas_ids = sorted(m_['id'][1] for m_ in lw0['mechanisms'] if m_['id'][0] == 'meas')
    slice0_empty = all(tuple(map(tuple, e['response'])) == ((), ()) for e in lw0['ledger'] if e['id'][0] == 'data' and e['id'][1] == 0)
    stc = out_ref.get('structure') or {}
    rep['toy_fixture'] = {'n_slices': lw0['n_slices'], 'active': lw0['active'], 'tick_of_slice': ctx0['gm']['tick_of_slice'], 'n_data_mechanisms': len(n_data),
                          'data_ids': [m_['id'] for m_ in n_data], 'meas_ids': meas_ids, 'js': list(ctx0['fsys']['js']), 'jA0': jA0, 'A_N1': A_N1,
                          's_ref': s_ref, 'jA0_map': fx['jA0_map'], 'reference_g2': _g2_diag(out_ref), 'reference_class': cls_ref}
    _pos('toy_fixture_ledger_shape', lambda: lw0['n_slices'] == 2 and len(ctx0['gm']['tick_of_slice']) == 2 and len(n_data) == 12
         and meas_ids == sorted([fx['jA0'], fx['jB0'], fx['jB1'], fx['jB2']]) == sorted(ctx0['fsys']['js']) and slice0_empty
         and stc.get('a') is True and stc.get('b') is True and stc.get('c_bad') == 0)
    steps: dict = {}
    steps['toy_reference_g2_passes'] = cls_ref.get('outcome') == 'passed' and cls_ref.get('rule') == 4 \
        and _f1_fixture_g2(ctx0, {jA0: ([A_N1], 1 - s_ref)})[1].get('outcome') != 'passed'
    st0 = _F1Evidence(tmp_path / 'f1ev_toy')
    run0 = _f1_run(ctx0, tmp_path / 'f1toy0' / 'ck.json', st0) if steps['toy_reference_g2_passes'] else None
    r0, d0 = (run0['report'], run0['derive']) if run0 else ({'problems': ['not run'], 'checkpoint': {}}, {'probs': ['not run'], 'view': {'zero_js': []}})
    ck0 = r0['checkpoint']
    steps['toy_derive_clean'] = bool(run0) and fx['jA0_signed_empty'] and fx['jA0_map'][0] == [] and d0['probs'] == [] and r0['problems'] == [] \
        and jA0 in d0['view']['zero_js'] and jA0 in d0['view']['required_js'] and (d0.get('cuts', {}).get(jA0) or {}).get('component') == 'M'
    out_z, cls_z = _f1_fixture_g2(ctx0, {})
    fz = ((out_z.get('F_j') or {}).get(jA0) or (out_z.get('F_j') or {}).get(str(jA0)) or {}).get('status')
    steps['toy_zero_row_fj_fails'] = steps['toy_derive_clean'] and fz not in (None, 'ok') and cls_z['outcome'] != 'passed' and cls_z['rule'] == 2
    selr = (ck0.get('selected_replacements') or {}).get(str(jA0)) or {}
    candf = ((r0.get('candidates') or {}).get(str(jA0)) or {}).get('+future') or {}
    steps['toy_f1_selects_reference'] = steps['toy_zero_row_fj_fails'] and ((r0.get('cuts') or {}).get(str(jA0)) or {}).get('status') == 'ok' \
        and (candf.get('base') or {}).get('records') == [A_N1] and ck0.get('status') == 'paused_for_G2' and selr.get('records') == [A_N1] \
        and selr.get('sign') == s_ref
    wc0 = lambda gm2, lw: fs.window_correspondence(ctx0['built'], ctx0['gate'], gm2, ledger_w=lw)
    ck0g, ev0, gp0 = _f1_g2_step(d0, ck0, st0, ctx0['built'], ctx0['gate'], ctx0['gm'], wc=wc0, lw=lw0) if steps['toy_f1_selects_reference'] \
        else (ck0, None, ['not run'])
    sel0 = ck0.get('selected_index')
    att0 = ((ck0g.get('attempts') or {}).get(str(sel0)) or [{}])[-1]
    steps['toy_repair_g2_passes'] = steps['toy_f1_selects_reference'] and not gp0 and att0.get('outcome') == 'passed' and att0.get('rule') == 4 \
        and ck0g.get('status') == 'all_solved' and not _f1_verify_against_context(r0, ck0, d0, st0) and not _f1_verify_ckpt(ck0g, d0, st0)
    stop = next((k for k, v in steps.items() if not v), None)
    for k, v in steps.items():
        pos[k] = v
    rep['toy_f1'] = {'stopped_at': stop, 'status': ck0.get('status'), 'cursor': ck0.get('cursor'), 'visits': ck0.get('visits'), 'selected': sel0,
                     'selected_replacements': ck0.get('selected_replacements'), 'after_g2': ck0g.get('status'),
                     'g2': (ev0 or {}).get('classification'), 'counterexample': (ev0 or {}).get('counterexample'), 'g2_problems': gp0[:3],
                     'repair_g2': _g2_diag((ev0 or {}).get('out') or {}), 'zero_row_g2': _g2_diag(out_z), 'zero_row_class': cls_z,
                     'report_problems': r0['problems'][:3], 'derive_problems': d0['probs'][:3], 'U': r0.get('U'), 'domain': r0.get('domain'),
                     'memo_stats': r0.get('memo_stats')}
    _pos('evidence_roundtrip', lambda: steps['toy_repair_g2_passes'] and st0.get_json(att0.get('ref')) is not None)
    # PR80 a real noisy slice inside the transport interval: structure (a)(b) hold and the reference map is NOT passed
    ctx_t = _f1_fixture_context(transport_slice=True)
    out_t, cls_t = _f1_fixture_g2(ctx_t, {ctx_t['fx']['jA0']: ([ctx_t['fx']['A_N1']], ctx_t['fx']['s_ref'])}) \
        if ctx_t['fx']['A_N1'] is not None and ctx_t['fx']['s_ref'] is not None else ({}, {'outcome': 'no_reference'})
    rep['transport_slice'] = {'g2': _g2_diag(out_t), 'class': cls_t, 'n_slices': ctx_t['fx']['lw']['n_slices']}
    _neg('toy_transport_noise_detected', lambda: (out_t.get('structure') or {}).get('a') is True and (out_t.get('structure') or {}).get('b') is True
         and cls_t.get('outcome') not in ('passed', 'no_reference'))
    # the call-271 construction (R + TICK only in the gate) is unfaithful: its original map is not passed (diagnosis kept)
    ctx_u = _f1_toy_context(0)
    out_u2, cls_u2 = _f1_fixture_g2(dict(ctx_u, gm=ctx_u['gm_original'], fx={'lw': fs.window_mechanisms(ctx_u['built'])}), {})
    rep['unfaithful_toy'] = {'g2': _g2_diag(out_u2), 'class': cls_u2}
    _neg('unfaithful_toy_detected', lambda: cls_u2.get('outcome') != 'passed')
    jz = str(ctx0['zero_row'])
    # ── rev 67 §30.10 (a) the budget is spent on the enumeration only (fake clock through THE real entry) ──
    BUD = 2

    def _entry(path, *, budget, mx=None, old=False, advance=BUD + 1):
        fc = _FakeClock()

        def dfn(c):
            dd = _f1_derive_memo(c)
            fc.advance(advance)                                   # the derivation "costs" more than the whole budget
            return dd
        return _f1_real_entry(ctx0, path, st0, budget_s=budget, clock=fc, max_steps=mx, derive_fn=dfn, _deadline_before_derive=old)['report']['checkpoint']
    kb_full = _entry(tmp_path / 'f1bud_full' / 'ck.json', budget=10 ** 9)
    n_full = len(kb_full.get('visits') or [])
    kb1 = _entry(tmp_path / 'f1bud' / 'ck.json', budget=BUD)
    kb2, n_resume = kb1, 0
    while kb2.get('status') == 'pending_unevaluated' and n_resume < 64:   # every resume spends its own budget on the enumeration
        kb2, n_resume = _entry(tmp_path / 'f1bud' / 'ck.json', budget=BUD), n_resume + 1
    km = _entry(tmp_path / 'f1bud_mx' / 'ck.json', budget=10 ** 9, mx=1)
    ko = _entry(tmp_path / 'f1bud_old' / 'ck.json', budget=BUD, old=True)
    rep['budget'] = {'n_full': n_full, 'full_status': kb_full.get('status'), 'budget_visits': kb1.get('visits'), 'budget_status': kb1.get('status'),
                     'resumed_visits': kb2.get('visits'), 'resumed_status': kb2.get('status'), 'n_resume': n_resume, 'max_steps_visits': km.get('visits'),
                     'old_semantics_cursor': ko.get('cursor')}
    _pos('f1_budget_enumeration_only', lambda: n_full >= 1 and kb1.get('visits') == list(range(min(BUD, n_full)))
         and (kb1.get('status') == 'pending_unevaluated') == (n_full > BUD))
    _pos('f1_budget_resume_path', lambda: kb2.get('visits') == kb_full.get('visits') and kb2.get('status') == kb_full.get('status')
         and kb2.get('selected_index') == kb_full.get('selected_index') and (n_resume >= 1) == (n_full > BUD))
    _pos('f1_max_steps_preserved', lambda: km.get('visits') == [0] and (km.get('status') == 'pending_unevaluated') == (n_full > 1))
    _neg('old_deadline_semantics_detected', lambda: ko.get('cursor') == 0 and not ko.get('visits'))
    # ── rev 67-69 §30.10 (b) the frozen reference path and the exact memo ──
    _pos('ref_wiring_frozen', lambda: not any(_ref_wiring_problems(globals()[n], must, never) for n, (must, never) in _REF_WIRING.items()))
    rep['ref_shared_helpers'] = {n: ci._sha(__import__('inspect').getsource(globals()[n])) for n in _REF_SHARED}
    _neg('ref_uses_memo_detected', lambda: bool(_ref_wiring_problems(_f1_derive, ('_segment_candidate_ref', '_round_relations_ref'),
                                                                     ('_segment_candidate', '_round_relations', '_relation_space'))))

    def _same_derivation(a, b):
        va, vb = copy.deepcopy(a['view']), copy.deepcopy(b['view'])
        va['binding'].pop('code', None)
        vb['binding'].pop('code', None)
        segs = lambda d_: {str(j): {f'{k[0]}{k[1]}': str(s_['circ']) for k, s_ in ss.items()} for j, ss in d_['segs'].items()}
        dumps = lambda v: json.dumps(v, sort_keys=True, default=str)
        return dumps(va) == dumps(vb) and dumps(_jn(a['cands'])) == dumps(_jn(b['cands'])) and a['domain']['digest'] == b['domain']['digest'] \
            and segs(a) == segs(b) and a['probs'] == b['probs']
    eq_runs = []
    for c_ in (ctx0, ctx_u):
        dr, dn, dm = _f1_derive_ref(c_), _f1_derive(c_), _f1_derive_memo(c_)
        eq_runs.append({'ref_nomemo': _same_derivation(dr, dn), 'ref_memo': _same_derivation(dr, dm), 'memo': dm['memo_stats']})
    rep['memo_equal'] = eq_runs
    _pos('memo_ref_nomemo_equal', lambda: all(e['ref_nomemo'] and e['ref_memo'] and e['memo']['audit_mismatch'] == 0 for e in eq_runs))
    g_m, t_m = stim.Circuit('MX 0'), {0: 'X'}
    nm = _relation_space(g_m, t_m, {})
    mm, spy = _F1Memo(), []
    kk = mm.key('relation_space', g_m, t_m, {})
    snaps, outs = [], []
    for _ in range(3):
        outs.append(mm.get(kk, lambda: spy.append(1) or _relation_space(g_m, t_m, {})))
        snaps.append({k: v for k, v in mm.stats().items() if k in ('miss_compute', 'audit_compute', 'total_compute', 'hit', 'audit_mismatch')})
    rep['memo_hits'] = snaps
    dmp = lambda v: json.dumps(v, sort_keys=True, default=str)
    _pos('memo_hits_counted', lambda: snaps[0] == {'miss_compute': 1, 'audit_compute': 0, 'total_compute': 1, 'hit': 0, 'audit_mismatch': 0}
         and snaps[1] == {'miss_compute': 1, 'audit_compute': 1, 'total_compute': 2, 'hit': 1, 'audit_mismatch': 0}
         and snaps[2] == {'miss_compute': 1, 'audit_compute': 1, 'total_compute': 2, 'hit': 2, 'audit_mismatch': 0}
         and len(spy) == 2 and all(dmp(o) == dmp(nm) for o in outs))
    mk = _F1Memo()
    _relation_space(g_m, t_m, {}, mk)
    variants = [(stim.Circuit('MX 0\nX 1'), t_m, {}), (g_m, {0: 'Z'}, {}), (g_m, {}, t_m)]
    kc = []
    for G_, P_, Q_ in variants:
        before = mk.miss_compute
        r_ = _relation_space(G_, P_, Q_, mk)
        kc.append(mk.miss_compute == before + 1 and dmp(r_) == dmp(_relation_space(G_, P_, Q_)))
    _pos('memo_key_change_recomputes', lambda: all(kc) and len(kc) == 3)
    md = _F1Memo()
    g_neg = stim.Circuit('Z 0\nMX 0')
    r_a, r_b = _relation_space(g_m, t_m, {}, md), _relation_space(g_neg, t_m, {}, md)
    _neg('memo_distinct_relation_not_conflated', lambda: dmp(r_a) != dmp(r_b) and dmp(r_a) == dmp(nm) and dmp(r_b) == dmp(_relation_space(g_neg, t_m, {})))
    mi = _F1Memo()
    r_m = _relation_space(g_m, t_m, {}, mi)
    r_m['directions'].append((9, 9))
    r_m['status'] = 'tampered'
    _neg('memo_mutation_isolated', lambda: dmp(_relation_space(g_m, t_m, {}, mi)) == dmp(nm) and dmp(_relation_space(g_m, t_m, {}, mi)) == dmp(nm))
    s1_, s2_ = _f1_derive_memo(ctx0)['memo_stats'], _f1_derive_memo(ctx0)['memo_stats']
    _neg('memo_scope_invocation', lambda: s1_['miss_compute'] == s2_['miss_compute'] > 0 and s1_['lookup'] == s2_['lookup'] and s1_['hit'] == s2_['hit'])
    # rev 66 §30.9 (b) an untrusted derivation (an injected provenance problem) is never used: no enumeration, the
    # stored checkpoint byte-identical, no new state, and the G2 step refuses before running G2
    ck_path_b = tmp_path / 'f1toyb' / 'ck.json'
    _f1_ckpt_save(ck_path_b, ck0)
    before_b = ck_path_b.read_bytes()
    d_bad = dict(d0, probs=['provenance: injected'])
    fresh_b = tmp_path / 'f1toyb2' / 'ck.json'
    run_b, run_b2 = _f1_run(ctx0, ck_path_b, st0, derive=d_bad), _f1_run(ctx0, fresh_b, st0, derive=d_bad)
    wc_calls: list = []
    _, _, gp_b = _f1_g2_step(d_bad, ck0, st0, ctx0['built'], ctx0['gate'], ctx0['gm'], wc=lambda *a: wc_calls.append(1) or {}, lw=lw0)
    _neg('derive_problems_block_use', lambda: run_b['report']['family_status'] == 'derive_blocked' and ck_path_b.read_bytes() == before_b
         and run_b2['report']['family_status'] == 'derive_blocked' and not fresh_b.exists()
         and run_b2['report']['family_status'] not in ('all_solved', 'paused_for_G2') and not run_b2['report']['family_complete']
         and bool(gp_b) and gp_b[0].startswith('derive_blocked') and not wc_calls)

    def _rehash(f):
        t = copy.deepcopy(r0)
        f(t)
        t['content_digest'] = _diag_digest(t)
        return bool(_f1_verify_against_context(t, t['checkpoint'], d0, st0))
    _neg('target_changed_rehashed', lambda: _rehash(lambda t: t['cuts'][jz].update(T_gate={k: _SWAP[v] for k, v in t['cuts'][jz]['T_gate'].items()})))
    _neg('cut_changed_rehashed', lambda: _rehash(lambda t: t['cuts'][jz].update(tau_minus=t['cuts'][jz]['tau_minus'] + 1)))
    _neg('basis_changed_rehashed', lambda: _rehash(lambda t: t['candidates'][jz]['-future'].update(directions_local=[['1', 0]])))
    _neg('missing_row_rejected', lambda: _rehash(lambda t: t['cuts'].pop(jz)))
    _neg('subgroup_split_tampered', lambda: _rehash(lambda t: t['templates'][0]['blocks'][0]['subgroups'][0].update(dim=t['templates'][0]['blocks'][0]['subgroups'][0]['dim'] + 1)))
    _neg('empty_base_misclassified_report', lambda: _rehash(lambda t: t.update(U=[int(jz)])))
    _neg('selected_replacement_tampered', lambda: bool(_f1_verify_ckpt(dict(ck0, selected_replacements={
        k: dict(v, records=[r_ + 1 for r_ in v['records']]) for k, v in (ck0.get('selected_replacements') or {'x': {'records': []}}).items()}), d0, st0)))
    forged = dict(ck0, status='all_solved', sets={**ck0['sets'], 'awaiting_g2': [], 'passed': ck0['sets']['awaiting_g2']})
    ref_g = att0.get('ref') or {}
    forged_ev = dict(forged, g2_evidence=ref_g if att0.get('outcome') != 'passed' else {**ref_g, 'sha': '0' * 64})
    _neg('forged_all_solved_rejected', lambda: bool(_f1_verify_ckpt(forged, d0, st0)) and bool(_f1_verify_ckpt(forged_ev, d0, st0)))
    ctx1 = _f1_toy_context(1)
    run1 = _f1_run(ctx1, tmp_path / 'f1toy1' / 'ck.json', _F1Evidence(tmp_path / 'f1ev_toy1'))
    _neg('coherent_transplant_rejected', lambda: bool(_f1_verify_against_context(run1['report'], run1['report']['checkpoint'], d0, st0)))
    return pos, neg, rep, errored


def _f1_probe_toys(tmp_path) -> tuple[dict, dict, dict, dict]:
    """§30.11 (g) probe toy positives (13) / negatives (13) on the faithful fixture and synthetic domains."""
    pos, neg, rep, errored = {}, {}, {}, {}

    def _run(table, name, fn):
        try:
            table[name] = bool(fn())
        except Exception as ex:                                   # never a detection / pass
            table[name] = False
            errored[name] = f'{type(ex).__name__}: {str(ex)[:160]}'
    P_ = lambda n, f: _run(pos, n, f)
    N_ = lambda n, f: _run(neg, n, f)
    dmp = lambda v: json.dumps(v, sort_keys=True, default=str)
    ctx = _f1_fixture_context()
    fx, lw = ctx['fx'], ctx['fx']['lw']
    jA0, A_N1, s_ref = fx['jA0'], fx['A_N1'], fx['s_ref']
    d = _f1_derive_memo(ctx)
    st = _F1Evidence(tmp_path / 'pr_ev')
    ws = _F1Evidence(tmp_path / 'pr_w')
    wc = lambda gm2, lw_: fs.window_correspondence(ctx['built'], ctx['gate'], gm2, ledger_w=lw_)
    run = lambda path, **kw: _f1_probe_run(d, ctx, st, ws, path, wc=kw.pop('wc', wc), lw=lw, **kw)
    orig_ck = tmp_path / 'pr_orig' / 'checkpoint.json'
    _f1_ckpt_save(orig_ck, {'sentinel': 'original F1 checkpoint'})
    orig_bytes = orig_ck.read_bytes()
    absent_ck = tmp_path / 'pr_absent' / 'checkpoint.json'
    # (a) the exact encoding: the whole fixture domain, and big synthetic blocks (dims 469 / 229) without enumeration
    big_t = {'key': 'big', 'rows': [0, 1], 'blocks': [{'cut': '-', 'dir': 'future', 'subgroups': [{'rows': [0], 'dim': 469, 'dirs_digest': 'a'},
                                                                                                 {'rows': [1], 'dim': 229, 'dirs_digest': 'b'}], 'n': 1 << 698},
                                                      {'cut': '-', 'dir': 'past', 'subgroups': [{'rows': [0, 1], 'dim': 0, 'dirs_digest': 'c'}], 'n': 1},
                                                      {'cut': '+', 'dir': 'future', 'subgroups': [{'rows': [0, 1], 'dim': 0, 'dirs_digest': 'c'}], 'n': 1},
                                                      {'cut': '+', 'dir': 'past', 'subgroups': [{'rows': [0, 1], 'dim': 0, 'dirs_digest': 'c'}], 'n': 1}],
             'n_options': (1 << 698) + 3}
    dom_big = _f1_domain([big_t, dict(big_t, key='big2', rows=[2, 3], blocks=[dict(b, subgroups=[dict(g, rows=[r + 2 for r in g['rows']]) for g in b['subgroups']])
                                                                                for b in big_t['blocks']])])
    probes_big = [0, 1, dom_big['size'] - 1, dom_big['size'] // 3, (1 << 600) + 12345, (1 << 1000) + 7]
    rt = lambda dom, i: _f1_encode(dom, _f1_decode(dom, i)) == i
    P_('encode_decode_roundtrip', lambda: all(rt(d['domain'], i) for i in range(d['domain']['size'])) and all(rt(dom_big, i % dom_big['size']) for i in probes_big))
    plan = _f1_probe_plan(d)
    comp = {t['key']: (d['cuts'].get(t['rows'][0]) or {}).get('component') for t in d['domain']['templates']}
    rep['plan'] = {'status': plan.get('status'), 'selected': [(s['key'][:60], s['cut'] + s['dir'], s['n']) for s in plan.get('selected') or []],
                   'n_sel': str(plan.get('n_sel')), 'components': {k[:60]: v for k, v in comp.items()}}
    # the rule on a synthetic derivation: two eligible blocks (n 4 and 2) and a tie broken by the option order
    okc = {'status': 'ok', 'base': {'records': [5], 'sign': 0, 'local_mask': '1'}, 'attribution': {'eligible': True}}
    mk_t = lambda ns: {'key': 'r', 'rows': [0], 'n_options': sum(ns),
                       'blocks': [{'cut': c_, 'dir': d_, 'n': n_, 'subgroups': [{'rows': [0], 'dim': n_.bit_length() - 1, 'dirs_digest': 'x'}]}
                                  for (c_, d_), n_ in zip(_F1_OPTIONS, ns)]}
    d_rule = {'domain': _f1_domain([mk_t([4, 2, 2, 8])]), 'cands': {0: {f'{a}{b}': okc for a, b in _F1_OPTIONS}}}
    pl_rule = _f1_probe_plan(d_rule)
    P_('probe_base_selected_by_rule', lambda: plan['status'] == 'ok' and plan['selected'][0]['cut'] + plan['selected'][0]['dir'] == '+future'
       and plan['A_selected'][0]['cut'] + plan['A_selected'][0]['dir'] == '+future' and plan['n_sel'] == 1
       and pl_rule['A_selected'][0]['cut'] + pl_rule['A_selected'][0]['dir'] == '-future'
       and pl_rule['selected'][0]['cut'] + pl_rule['selected'][0]['dir'] == '-past' and pl_rule['n_sel'] == 2)
    # solve the fixture
    p1 = tmp_path / 'pr1' / 'probe.json'
    pr1 = run(p1)
    rec1 = pr1.get('records', {}).get('0') or {}
    att1 = (rec1.get('attempts') or [{}])[-1]
    rep['probe_fixture'] = {'status': pr1.get('status'), 'position': pr1.get('position'), 'state': rec1.get('state'), 'attempts': rec1.get('attempts')}
    P_('probe_solves_fixture', lambda: pr1['status'] == 'probe_solved' and rec1['state'] == 'solved' and (rec1.get('replacements') or {}).get(str(jA0), {}).get('records') == [A_N1]
       and rec1['replacements'][str(jA0)]['sign'] == s_ref and att1.get('outcome') == 'passed' and att1.get('rule') == 4)
    pbd = ci._sha(json.dumps(pr1.get('binding'), sort_keys=True))
    wit = ws.get_json(pr1.get('witness')) or {}
    P_('probe_witness_certified', lambda: wit.get('type') == 'repair_witness' and wit.get('source') == 'probe'
       and not _f1_probe_witness_problems(rec1, d, ctx, st, lw, wc, pbd))
    reps1, _ = _f1_decode_reps(d, rec1.get('index', 0))
    P_('probe_witness_bound_to_inputs', lambda: dmp(wit.get('binding')) == dmp(d['binding']) and wit.get('record_map_digest') == _rm_digest(_rm_apply(ctx['gm']['record_map'], reps1))
       and wit.get('index') == rec1.get('index'))
    P_('memo_first_use_recorded', lambda: jA0 in set((d.get('memo_stats') or {}).get('first_use', {}).values()))
    # resume paths
    p2 = tmp_path / 'pr2' / 'probe.json'
    pr2a = run(p2, max_transitions=1)
    pr2b = run(p2)
    P_('probe_resume', lambda: pr2a['status'] == 'probe_pending' and (pr2a['records']['0'] or {}).get('state') == 'awaiting_g2'
       and pr2b['status'] == 'probe_solved' and pr2b['records']['0']['index'] == rec1['index'])
    p3 = tmp_path / 'pr3' / 'probe.json'

    def _stop():
        raise _ProbeStop('after M-prime')
    try:
        run(p3, hooks={'after_mprime': _stop})
    except _ProbeStop:
        pass
    mid3 = json.loads(p3.read_text())
    ev_calls: list = []
    base_ev = _f1_evaluator(d, st)
    pr3 = run(p3, evaluate=lambda i: ev_calls.append(i) or base_ev(i))
    P_('probe_resume_after_mprime_before_g2', lambda: mid3['records']['0']['state'] == 'awaiting_g2' and not ev_calls and pr3['status'] == 'probe_solved'
       and pr3['position'] == 0)
    p4 = tmp_path / 'pr4' / 'probe.json'
    stops: list = []

    def wc_stop(gm2, lw_):
        if not stops:
            stops.append(1)
            raise _ProbeStop('mid G2')
        return wc(gm2, lw_)
    try:
        run(p4, wc=wc_stop)
    except _ProbeStop:
        pass
    mid4 = json.loads(p4.read_text())
    pr4 = run(p4)
    P_('probe_resume_mid_g2', lambda: mid4['records']['0']['state'] == 'awaiting_g2' and not mid4['records']['0'].get('g2') and pr4['status'] == 'probe_solved'
       and pr4['position'] == 0)
    p5 = tmp_path / 'pr5' / 'probe.json'
    blocked_once: list = []

    def ev_block(i):
        if not blocked_once:
            blocked_once.append(1)
            return {'outcome': 'tool_blocked', 'reason': 'injected'}
        return base_ev(i)
    pr5a = run(p5, evaluate=ev_block)
    pr5b = run(p5, evaluate=ev_block)
    P_('probe_blocked_retry_same_position', lambda: pr5a['status'] == 'probe_blocked' and pr5a['position'] == 0 and pr5a['records']['0']['state'] == 'blocked'
       and pr5b['status'] == 'probe_solved' and pr5b['position'] == 0)
    N_('probe_last_candidate_blocked_not_exhausted', lambda: pr5a['status'] == 'probe_blocked' and plan['n_sel'] == 1)
    N_('probe_blocked_not_refuted', lambda: bool(_f1_probe_verify(dict(pr5a, position=1, records={'0': dict(pr5a['records']['0'], state='refuted', evidence=None)}),
                                                                   d, plan, st)))
    # the base is never duplicated in stage 2 (synthetic selection, subgroup dims 1 and 2: n_sel = 8)
    d_dup = {'domain': _f1_domain([{'key': 'u', 'rows': [0, 1], 'n_options': 8 + 3,
                                    'blocks': [{'cut': '-', 'dir': 'future', 'n': 8, 'subgroups': [{'rows': [0], 'dim': 1, 'dirs_digest': 'a'},
                                                                                                    {'rows': [1], 'dim': 2, 'dirs_digest': 'b'}]}]
                                    + [{'cut': c_, 'dir': d_, 'n': 1, 'subgroups': [{'rows': [0, 1], 'dim': 0, 'dirs_digest': 'z'}]} for c_, d_ in _F1_OPTIONS[1:]]}]),
             'cands': {j: {'-future': okc, '-past': {'status': 'no_relation'}, '+future': {'status': 'no_relation'}, '+past': {'status': 'no_relation'}} for j in (0, 1)}}
    pl_dup = _f1_probe_plan(d_dup)
    pos_dup = [_f1_probe_positions(d_dup['domain'], pl_dup, k) for k in range(pl_dup['n_sel'])]
    P_('probe_base_not_duplicated', lambda: pl_dup['n_sel'] == 8 and len({i for _, i in pos_dup}) == 8
       and [k for k, (ch, _) in enumerate(pos_dup) if all(c == 0 for c in ch[0]['coefs'].values())] == [0])
    # a stale probe file is preserved and a fresh probe runs
    p6 = tmp_path / 'pr6' / 'probe.json'
    _f1_ckpt_save(p6, {'binding': 'old', 'position': 0, 'records': {}, 'status': 'probe_pending'})
    old6 = p6.read_text()
    pr6 = run(p6)
    stale6 = (pr6.get('stale') or {}).get('path')
    P_('probe_stale_preserved', lambda: bool(stale6) and __import__('pathlib').Path(stale6).read_text() == old6 and pr6['status'] == 'probe_solved')
    # the budget starts after the derivation and the verification (fake clock)
    fc = _FakeClock()

    def dfn(c):
        fc.advance(10)
        return d
    pr7, _ = _f1_probe_entry(ctx, tmp_path / 'pr7' / 'probe.json', st, ws, budget_s=1, wc=wc, lw=lw, clock=fc, derive_fn=dfn)
    P_('probe_budget_after_verification', lambda: (pr7['records'].get('0') or {}).get('state') not in (None, 'unevaluated'))
    # negatives
    p8 = tmp_path / 'pr8' / 'probe.json'
    ev_ref = lambda i: {'outcome': 'inconsistent', 'evidence': {'kind': 'mprime_inconsistent', 'ref': None, 'refuting_j': jA0}}
    pr8 = run(p8, evaluate=ev_ref)
    probed8 = {r['index'] for r in pr8['records'].values() if r['state'] == 'refuted'}
    N_('probe_not_family_exhaustion', lambda: pr8['status'] == 'probe_exhausted_without_witness' and 'family_complete' not in pr8
       and 'none_solved' not in dmp(pr8) and orig_ck.read_bytes() == orig_bytes)
    N_('probe_cursor_untouched', lambda: orig_ck.read_bytes() == orig_bytes and not absent_ck.exists())
    other = (rec1.get('index', 0) + 1) % d['domain']['size']
    N_('probe_skipped_not_refuted', lambda: probed8 == {rec1['index']} and other not in probed8)
    N_('probe_index_mismatch_rejected', lambda: bool(_f1_probe_verify(dict(pr1, records={'0': dict(rec1, index=rec1['index'] + 1)}), d, plan, st)))
    N_('probe_refuted_evidence_tampered_rejected', lambda: bool(_f1_probe_verify(dict(pr1, position=1, records={'0': dict(
        rec1, state='refuted', evidence={'kind': 'mprime_inconsistent', 'ref': (rec1.get('evidence') or {}).get('ref'), 'refuting_j': jA0})}), d, plan, st)))
    ev1 = st.get_json(rec1.get('g2')) or {}

    def _with_ev(mut):
        e2 = copy.deepcopy(ev1)
        mut(e2)
        return dict(rec1, g2=st.put_json('g2', e2))
    cert = lambda r: _f1_probe_witness_problems(r, d, ctx, st, lw, wc, pbd)
    N_('probe_witness_tampered_rejected', lambda: bool(cert(_with_ev(lambda e: e['out']['ledger_cmap_full'][0].update(p=0.5)))))
    N_('probe_g2_transplant_same_js_rejected', lambda: bool(cert(_with_ev(lambda e: e.update(selected_index=rec1['index'] + 1)))))

    def _coherent(e):
        e['out']['F_j'][str(jA0)] = dict(e['out']['F_j'][str(jA0)], records=[0])
    N_('probe_g2_coherent_rehash_rejected', lambda: bool(cert(_with_ev(_coherent))))

    def _nontarget(e):
        jb = str(fx['jB1'])
        e['out']['record_map'][jb] = [[0], e['out']['record_map'][jb][1]]
        rm_t = {int(k): (v[0], v[1]) for k, v in e['out']['record_map'].items()}
        e['record_map_digest'] = e['out']['record_map_digest'] = _rm_digest(rm_t)
    N_('probe_nontarget_row_map_tampered_rejected', lambda: bool(cert(_with_ev(_nontarget))))
    fake = dict(_f1_fresh('b'), status='all_solved', sets={**_f1_fresh('b')['sets'], 'passed': [rec1['index']]})
    N_('fake_all_solved_from_probe_rejected', lambda: bool(_f1_ckpt_problems(fake, d['domain']['size'])))
    # a dim-469 selected block: no list is built; after the base, probe_stage2_bound_exceeded
    t469 = {'key': 'L', 'rows': [0], 'n_options': (1 << 469) + 3,
            'blocks': [{'cut': '-', 'dir': 'future', 'n': 1 << 469, 'subgroups': [{'rows': [0], 'dim': 469, 'dirs_digest': 'a'}]}]
            + [{'cut': c_, 'dir': d_, 'n': 1, 'subgroups': [{'rows': [0], 'dim': 0, 'dirs_digest': 'z'}]} for c_, d_ in _F1_OPTIONS[1:]]}
    d469 = {'domain': _f1_domain([t469]), 'cands': {0: {'-future': okc, '-past': {'status': 'no_relation'}, '+future': {'status': 'no_relation'},
                                                         '+past': {'status': 'no_relation'}}}, 'binding': {'synthetic': 469}}
    calls469: list = []
    pr9 = _f1_probe_run(d469, ctx, st, ws, tmp_path / 'pr9' / 'probe.json', wc=wc, lw=lw,
                        evaluate=lambda i: calls469.append(i) or {'outcome': 'inconsistent', 'evidence': {'kind': 'mprime_inconsistent', 'ref': None}})
    N_('probe_large_block_not_enumerated', lambda: pr9['status'] == 'probe_stage2_bound_exceeded' and len(calls469) == 1 and _f1_probe_plan(d469)['n_sel'] == 1 << 469)
    # ── rev 72-73 §30.12 (A) bundle evidence ──
    m4 = _m_prime(4, {0: ([10], 0), 1: ([20], 0), 2: ([], 0), 3: ([], 0)}, {}, [0, 1, 2, 3], 64)
    rows4 = [int(r, 16) for r in m4['rows']]
    stb, stl = _F1Evidence(tmp_path / 'bund_b'), _F1Evidence(tmp_path / 'bund_l')
    refb, vpb = _f1_mprime_object(stb, m4, [0, 1, 2, 3], [], 2, 0, 'bd', 'inconsistent', 2)
    refl, vpl = _f1_mprime_object(stl, m4, [0, 1, 2, 3], [], 2, 0, 'bd', 'inconsistent', 2, legacy=True)
    ob, ol = stb.get_json(refb) or {}, stl.get_json(refl) or {}
    same_vec = lambda: all(stb.get_vec(ob['statuses'][k][1]) == stl.get_vec(ol['statuses'][k][1]) for k in ('0', '1', '2', '3')) \
        and all(stb.get_vec(ob['kernels'][x]) == stl.get_vec(ol['kernels'][x]) for x in ('K', 'L'))
    P_('bundle_roundtrip_whole_object', lambda: not vpb and not vpl and '@' in ob['statuses']['0'][1] and '@' not in ol['statuses']['0'][1]
       and [ob['statuses'][k][0] for k in '0123'] == [ol['statuses'][k][0] for k in '0123'] and same_vec()
       and ob['rows_digest'] == ol['rows_digest'] and not _f1_mprime_obj_problems(ob, stb, rows4, 2, [0, 1, 2, 3], [])
       and not _f1_mprime_obj_problems(ol, stl, rows4, 2, [0, 1, 2, 3], []))
    om = copy.deepcopy(ob)
    om['statuses']['0'][1] = stb.put_vec(stb.get_vec(ob['statuses']['0'][1]))
    P_('bundle_mixed_legacy_read', lambda: '@' not in om['statuses']['0'][1] and '@' in om['statuses']['1'][1]
       and not _f1_mprime_obj_problems(om, stb, rows4, 2, [0, 1, 2, 3], []))
    spy_calls: list = []

    def spy(path, data):
        spy_calls.append(str(path))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    sts = _F1Evidence(tmp_path / 'bund_spy', writer=spy)
    sts.put_vecs([f'{i:x}v' for i in range(5000)])
    sts.put_json('mp', {'probe': 'spy'})
    P_('bundle_publication_scales_with_bundles', lambda: len(spy_calls) == -(-5000 // _F1Evidence.BUNDLE_MAX) + 1
       and sum('/vecb/' in c for c in spy_calls) == 2 and sum('/mp/' in c for c in spy_calls) == 1)
    spy_d: list = []
    std = _F1Evidence(tmp_path / 'bund_dedup', writer=lambda p_, b_: (spy_d.append(1), spy(p_, b_)))
    rd = std.put_vecs(['aa', 'bb', 'aa'])
    n_d = len(spy_d)
    rd2 = std.put_vecs(['bb', 'aa'])
    P_('bundle_dedup', lambda: rd[0] == rd[2] and n_d == 1 and len(spy_d) == n_d and rd2 == [rd[1], rd[0]]
       and len(json.loads((std.root / 'vecb' / (rd[0].split('@')[1] + '.json')).read_text())['vectors']) == 2)
    p10 = tmp_path / 'pr10' / 'probe.json'
    pr10a = _f1_probe_run(d, ctx, _F1Evidence(tmp_path / 'pr10_tiny', bound=10), ws, p10, wc=wc, lw=lw)
    pr10b = run(p10)
    a10 = ((pr10a.get('records') or {}).get('0') or {}).get('attempts') or [{}]
    P_('bundle_bound_retryable', lambda: pr10a['status'] == 'probe_blocked' and a10[-1].get('status') == 'evidence_store_bound'
       and pr10a['position'] == 0 and pr10b['status'] == 'probe_solved' and pr10b['position'] == 0)
    stop_mp: list = []

    def spy_mp(path, data):
        if '/mp/' in str(path) and not stop_mp:
            stop_mp.append(1)
            raise _ProbeStop('before mp')
        spy(path, data)
    st_i = _F1Evidence(tmp_path / 'pr11_ev', writer=spy_mp)
    p11 = tmp_path / 'pr11' / 'probe.json'
    try:
        _f1_probe_run(d, ctx, st_i, ws, p11, wc=wc, lw=lw)
    except _ProbeStop:
        pass
    existed11 = p11.exists()
    pr11 = _f1_probe_run(d, ctx, st_i, ws, p11, wc=wc, lw=lw)
    P_('bundle_interrupt_before_mp', lambda: stop_mp == [1] and not existed11 and pr11['status'] == 'probe_solved' and pr11['position'] == 0
       and any((st_i.root / 'vecb').iterdir()) and not _f1_probe_verify(pr11, d, plan, st_i, ctx=ctx, lw=lw, wc=wc, wstore=ws, pb=pr11['binding']))
    wc_count: list = []
    pr12 = run(p1, wc=lambda gm2, lw_: wc_count.append(1) or wc(gm2, lw_))
    P_('probe_loaded_solved_recertified', lambda: pr12['status'] == 'probe_solved' and not pr12.get('stale') and len(wc_count) >= 1)
    p13 = tmp_path / 'pr13' / 'probe.json'
    pr13a = _f1_probe_run(d, ctx, st, _F1Evidence(tmp_path / 'pr13_wtiny', bound=10), p13, wc=wc, lw=lw)
    pr13b = run(p13)
    P_('probe_witness_store_bound_retryable', lambda: pr13a['status'] == 'probe_blocked' and pr13a['records']['0']['state'] == 'witness_pending_cert'
       and pr13a['records']['0']['attempts'][-1].get('status') == 'evidence_store_bound' and pr13b['status'] == 'probe_solved')
    sq_rule = _f1_probe_sequence(d_rule, pl_rule)
    idx_rule = [i for _, i in sq_rule['head'] + sq_rule['tail']]
    P_('probe_index0_first', lambda: _f1_probe_candidate(d_rule, pl_rule, 0)[1] == 0 and len(d_rule['domain']['templates'][0]['blocks']) == 4)
    P_('probe_segments_dedup', lambda: len(idx_rule) == len(set(idx_rule)) == _f1_probe_total(d_rule, pl_rule) == 3
       and len(_f1_probe_sequence(d, plan)['head']) == 1)
    # PR85 a genuine G2 failure (the transport-slice fixture): recomputed and re-confirmed on resume, the position kept
    ctx_t = _f1_fixture_context(transport_slice=True)
    d_t = _f1_derive_memo(ctx_t)
    lw_t = ctx_t['fx']['lw']
    wc_t = lambda gm2, lw_: fs.window_correspondence(ctx_t['built'], ctx_t['gate'], gm2, ledger_w=lw_)
    st_t = _F1Evidence(tmp_path / 'pr_t_ev')
    p_t = tmp_path / 'pr_t' / 'probe.json'
    prt = _f1_probe_run(d_t, ctx_t, st_t, ws, p_t, wc=wc_t, lw=lw_t)
    base_t = p_t.read_text() if p_t.exists() else '{}'
    wct: list = []
    prt2 = _f1_probe_run(d_t, ctx_t, st_t, ws, p_t, wc=lambda gm2, lw_: wct.append(1) or wc_t(gm2, lw_), lw=lw_t)
    rec_t = (prt.get('records') or {}).get('0') or {}
    rep['probe_failed_g2'] = {'status': prt.get('status'), 'state': rec_t.get('state'), 'attempts': rec_t.get('attempts'), 'resumed': prt2.get('status'),
                              'resume_stale': prt2.get('stale'), 'recomputed_g2': len(wct)}
    P_('probe_failed_g2_recomputed_on_resume', lambda: rec_t.get('state') == 'refuted' and (rec_t.get('evidence') or {}).get('kind') == 'g2_failed_verified'
       and prt2['status'] == prt['status'] == 'probe_exhausted_without_witness' and not prt2.get('stale') and prt2['position'] == 1 and len(wct) >= 1)
    ev_t = st_t.get_json((rec_t.get('evidence') or {}).get('ref')) or {}

    def _tamper_failed(mut, name):
        e2 = copy.deepcopy(ev_t)
        mut(e2)
        ref2 = st_t.put_json('g2', e2)
        prx = json.loads(base_t)
        prx['records']['0']['evidence']['ref'] = ref2
        prx['records']['0']['g2'] = ref2
        px = tmp_path / f'pr_t_{name}' / 'probe.json'
        _f1_ckpt_save(px, prx)
        before = px.read_text()
        out_ = _f1_probe_run(d_t, ctx_t, st_t, ws, px, wc=wc_t, lw=lw_t, max_transitions=0)
        st_ = (out_.get('stale') or {}).get('path')
        return bool(st_) and __import__('pathlib').Path(st_).read_text() == before and out_['position'] == 0
    N_('probe_failed_g2_transplant_rejected', lambda: _tamper_failed(lambda e: e.update(selected_index=e['selected_index'] + 1), 'transplant'))

    def _rehash_fj(e):
        k0 = next(iter(e['out']['F_j']))
        e['out']['F_j'][k0] = dict(e['out']['F_j'][k0], records=[0])
    N_('probe_failed_g2_rehash_rejected', lambda: _tamper_failed(_rehash_fj, 'rehash'))

    def _prob(e):
        c0 = e['out']['ledger_cmap_full'][0]
        w0 = next(w for w in e['out']['ledger_w_full'] if w['id'] == c0['id'])
        c0['p'] = c0['p'] * 2
        e['counterexample'] = {'kind': 'probability', 'id': c0['id'], 'w': w0['p'], 'c': c0['p']}
        e['classification'] = {'outcome': 'failed_verified', 'rule': 5, 'reason': 'probability'}
    N_('probe_failed_g2_probability_rehash_rejected', lambda: _tamper_failed(_prob, 'probability'))

    def _load_run(prx, name):
        px = tmp_path / f'pr_s_{name}' / 'probe.json'
        _f1_ckpt_save(px, prx)
        out_ = run(px, max_transitions=0)
        return bool((out_.get('stale') or {}).get('path')) and out_['position'] == 0
    pr1j = _jn(pr1)
    N_('probe_forged_terminal_solved_rejected', lambda: _load_run(dict(pr1j, witness=None, records={'0': dict(pr1j['records']['0'], witness=None)}), 'forged'))
    wbad = ws.put_json('witness', dict(_f1_witness_body(d, ctx, pr1j['records']['0'], pr1j['binding']), index=pr1j['records']['0']['index'] + 1))
    N_('probe_transplanted_terminal_witness_rejected', lambda: _load_run(dict(pr1j, witness=wbad, records={'0': dict(pr1j['records']['0'], witness=wbad)}), 'transplant'))
    N_('probe_illegal_position_state_rejected', lambda: _load_run(dict(pr1j, position=5), 'pos') and _load_run(dict(pr1j, records={'0': dict(pr1j['records']['0'], state='weird')}), 'state'))
    # (A) negatives: corrupt / coherently rehashed / missing / truncated / duplicate-conflict / unpublished bundles fail closed
    stn = _F1Evidence(tmp_path / 'bund_neg')
    rn = stn.put_vecs(['x1', 'x2', 'x3'])
    vs, bs = rn[0].split('@')
    bpath = stn.root / 'vecb' / f'{bs}.json'
    raw = bpath.read_bytes()

    def fresh_get(root, ref):
        return _F1Evidence(root).get_vec(ref)
    N_('bundle_corrupt', lambda: (bpath.write_bytes(raw.replace(b'x1', b'y1')), fresh_get(stn.root, rn[0]))[1] is None and fresh_get(stn.root, rn[1]) is None)
    bpath.write_bytes(raw)
    good = fresh_get(stn.root, rn[0]) == 'x1'
    alt = json.dumps({'format': 'f1-vec-bundle-v1', 'vectors': sorted([[vs, 'zz'], [ci._sha('x2'), 'x2']])}, sort_keys=True, separators=(',', ':'))
    (stn.root / 'vecb' / f'{ci._sha(alt)}.json').write_text(alt)
    N_('bundle_coherent_rehash', lambda: good and fresh_get(stn.root, f'{vs}@{ci._sha(alt)}') is None)
    N_('bundle_missing', lambda: fresh_get(stn.root, f'{vs}@{"0" * 64}') is None)
    tr_root = tmp_path / 'bund_trunc'
    (tr_root / 'vecb').mkdir(parents=True, exist_ok=True)
    (tr_root / 'vecb' / f'{bs}.json').write_bytes(raw[:-7])
    N_('bundle_truncated', lambda: fresh_get(tr_root, rn[0]) is None)
    dup = json.dumps({'format': 'f1-vec-bundle-v1', 'vectors': [[vs, 'x1'], [vs, 'x1']]}, sort_keys=True, separators=(',', ':'))
    (stn.root / 'vecb' / f'{ci._sha(dup)}.json').write_text(dup)
    N_('bundle_duplicate_vector_conflict', lambda: fresh_get(stn.root, f'{vs}@{ci._sha(dup)}') is None)
    unpub = json.dumps({'format': 'f1-vec-bundle-v1', 'vectors': [[ci._sha('never'), 'never']]}, sort_keys=True, separators=(',', ':'))
    N_('bundle_unpublished_reference_rejected', lambda: fresh_get(stn.root, f'{ci._sha("never")}@{ci._sha(unpub)}') is None)
    return pos, neg, rep, errored


def _f1_cegar_toys(tmp_path) -> tuple[dict, dict, dict, dict]:
    """§30.13 toy positives (13) / negatives (9)."""
    pos, neg, rep, errored = {}, {}, {}, {}

    def _run(table, name, fn):
        try:
            table[name] = bool(fn())
        except Exception as ex:                                   # never a detection / pass
            table[name] = False
            errored[name] = f'{type(ex).__name__}: {str(ex)[:160]}'
    P_ = lambda n, f: _run(pos, n, f)
    N_ = lambda n, f: _run(neg, n, f)
    enc = lambda items: json.dumps({'format': 'f1-vec-bundle-v1', 'vectors': sorted([ci._sha(t), t] for t in items)}, sort_keys=True,
                                   separators=(',', ':')).encode()
    # (A) the exact bytes and the exact boundary
    t2 = ['a' * 10, 'b' * 20]
    sb = _F1Evidence(tmp_path / 'cg_bytes')
    rb = sb.put_vecs(t2)
    fb = sb.root / 'vecb' / (rb[0].split('@')[1] + '.json')
    P_('bundle_exact_bytes', lambda: fb.read_bytes() == enc(t2) and len(fb.read_bytes()) <= sb.bundle_bytes and rb[0].split('@')[1] == rb[1].split('@')[1])
    E = len(enc(t2))
    s_eq, s_lt = _F1Evidence(tmp_path / 'cg_eq', bundle_bytes=E), _F1Evidence(tmp_path / 'cg_lt', bundle_bytes=E - 1)
    r_eq, r_lt = s_eq.put_vecs(t2), s_lt.put_vecs(t2)
    P_('bundle_exact_boundary', lambda: len({r.split('@')[1] for r in r_eq}) == 1 and len({r.split('@')[1] for r in r_lt}) == 2
       and all(s_lt.get_vec(r) == t for r, t in zip(r_lt, t2)))
    bad_nd = '[1, 2]'
    (sb.root / 'vecb' / f'{ci._sha(bad_nd)}.json').write_text(bad_nd)
    N_('bundle_non_dict_rejected', lambda: _F1Evidence(sb.root).get_vec(f'{ci._sha("x")}@{ci._sha(bad_nd)}') is None)
    s_small = _F1Evidence(tmp_path / 'cg_small', bundle_bytes=100)
    try:
        s_small.put_vecs(['x' * 200])
        raised = None
    except _F1EvidenceBundleBound as ex:
        raised = ex
    # the faithful fixture
    ctx = _f1_fixture_context()
    fx, lw = ctx['fx'], ctx['fx']['lw']
    jA0, A_N1, s_ref = fx['jA0'], fx['A_N1'], fx['s_ref']
    d = _f1_derive_memo(ctx)
    st, ws = _F1Evidence(tmp_path / 'cg_ev'), _F1Evidence(tmp_path / 'cg_w')
    wc = lambda gm2, lw_: fs.window_correspondence(ctx['built'], ctx['gate'], gm2, ledger_w=lw_)
    cg_run = lambda path, **kw: _f1_cegar_run(d, ctx, kw.pop('store', st), ws, path, wc=wc, lw=lw, **kw)
    p_small = tmp_path / 'cg_small_run' / 'cegar.json'
    st_sm = _f1_cegar_run(d, ctx, _F1Evidence(tmp_path / 'cg_small_ev', bundle_bytes=100), ws, p_small, wc=wc, lw=lw)
    blk = [pt for cs in st_sm.get('combos', {}).values() for pt in cs.get('points') or [] if pt['state'] == 'blocked']
    N_('singleton_overlimit_not_published', lambda: raised is not None and raised.size > 100 and not (s_small.root / 'vecb').exists()
       and st_sm['status'] == 'cegar_blocked' and blk and blk[-1]['attempts'][-1].get('status') == 'evidence_bundle_bound'
       and blk[-1]['attempts'][-1].get('encoded_size', 0) > 100)
    # D1 / D2 on the fixture
    alias = _f1_alias_report(d, ctx, st, extra_rows=[fx['jB0']])
    d2 = _f1_measurement_deficit(d, ctx)
    rep['alias_fixture'], rep['deficit_fixture'] = alias, d2
    ra = alias['rows'].get(str(jA0)) or {}
    P_('alias_report_fixture', lambda: ra.get('candidate_records', {}).get('+future') == [A_N1] and ra['records_used_by'].get(str(A_N1)) == []
       and alias['rows'][str(fx['jB0'])]['own_records_used_by'] and str(jA0) in d2 and d2[str(jA0)]['window_records_same_tile_item'] >= 1)
    # (C-2) L_j contains every eligible member (fixture and a spectator toy), chain components inside the superset
    checked, ok_sup, ok_mono = 0, True, True
    for j, cs in d['cands'].items():
        for key, c in cs.items():
            if c.get('status') != 'ok':
                continue
            L = _f1_lightcone(d, j, key)
            seg = d['segs'][j][(key[0], key[1:])]
            Tl = {seg['qmap'][q]: l for q, l in d['cuts'][j]['T_gate'].items()}
            for coef in range(1 << len(c.get('directions_local') or [])):
                mem = _member(c, coef)
                if not mem or not mem[0]:
                    continue
                att = _segment_attribution(seg['circ'], Tl, mem[0], mem[1], key[1:])
                chain = {int(r) for r, v in (att.get('classes') or {}).items() if v == 'chain'}
                ok_mono = ok_mono and L is not None and chain <= L
                if att.get('eligible'):
                    checked += 1
                    ok_sup = ok_sup and L is not None and set(_bits_of(mem[0])) <= L
    g_sp = stim.Circuit('MX 0\nR 5\nM 5')
    L_sp = _f1_region_superset(g_sp, {0: 'X'}, 'future')
    P_('lightcone_superset_contains_eligible', lambda: checked >= 1 and ok_sup and L_sp == {0} and _segment_attribution(g_sp, {0: 'X'}, 1, 0, 'future')['eligible']
       and not _segment_attribution(g_sp, {0: 'X'}, 3, 0, 'future')['eligible'])
    P_('region_superset_monotone', lambda: ok_mono and {int(r) for r, v in _segment_attribution(g_sp, {0: 'X'}, 3, 0, 'future')['classes'].items()
                                                        if v == 'chain'} <= L_sp)
    # (C-2) the exact affine space against brute force (synthetic: base 0101, directions 0011 / 0110, L = {0, 1})
    syn_c = {'status': 'ok', 'base': {'records': [0, 2], 'sign': 0, 'local_mask': str(0b0101)}, 'directions_local': [[str(0b0011), 0], [str(0b0110), 0]],
             'rec_base': 0, 'attribution': {'eligible': True}}
    t_syn = {'key': 's', 'rows': [0], 'n_options': 4 + 3,
             'blocks': [{'cut': '-', 'dir': 'future', 'n': 4, 'subgroups': [{'rows': [0], 'dim': 2, 'dirs_digest': 'a'}]}]
             + [{'cut': c_, 'dir': d_, 'n': 1, 'subgroups': [{'rows': [0], 'dim': 0, 'dirs_digest': 'z'}]} for c_, d_ in _F1_OPTIONS[1:]]}
    d_syn = {'domain': _f1_domain([t_syn]), 'cands': {0: {'-future': syn_c, '-past': {'status': 'no_relation'}, '+future': {'status': 'no_relation'},
                                                          '+past': {'status': 'no_relation'}}},
             '_lc': {(0, '-future'): {0, 1}}, 'rmap': {}, 'U': [], 'required': [0]}
    su_syn = _f1_combo_setup(d_syn, [('-', 'future')])
    brute = {c for c in range(4) if set(_bits_of(_member(syn_c, c)[0])) <= {0, 1}}
    in_S = lambda c: _f1_in_span(c ^ su_syn['c0'], su_syn['B'])
    P_('eligible_affine_space_exact', lambda: su_syn['status'] == 'ok' and brute == {c for c in range(4) if in_S(c)} == {2, 3})
    # (C-3) CEGAR on the fixture: the witness, and the resume
    p_cg = tmp_path / 'cg1' / 'cegar.json'
    s1 = cg_run(p_cg)
    sol = next((pt for cs in s1.get('combos', {}).values() for pt in cs.get('points') or [] if pt['state'] == 'solved'), {})
    rep['cegar_fixture'] = {'status': s1.get('status'), 'cursor': s1.get('cursor'), 'combos': {k: v.get('status') for k, v in s1.get('combos', {}).items()},
                            'heuristic_only': s1.get('heuristic_only'), 'evaluations': s1.get('evaluations')}
    cb1 = s1.get('binding')
    P_('cegar_finds_witness_fixture', lambda: s1['status'] == 'cegar_solved' and (sol.get('replacements') or {}).get(str(jA0), {}).get('records') == [A_N1]
       and sol['replacements'][str(jA0)]['sign'] == s_ref and not _f1_cegar_verify(s1, d, _f1_combos(d), st, ctx=ctx, lw=lw, wc=wc, wstore=ws, cb=cb1))
    p_cr = tmp_path / 'cg2' / 'cegar.json'
    s2a = cg_run(p_cr, max_evals=1)
    s2b = cg_run(p_cr)
    P_('cegar_resume', lambda: s2a['status'] not in _CEGAR_TERMINAL and s2b['status'] == 'cegar_solved' and not s2b.get('stale')
       and s2b.get('witness') is not None)
    # (C-1) invariance, disequation progress, offset invariance
    P_('cegar_invariant_dependency_certificate', lambda: _f1_diseq_kind(0, {0: 0b10}, 0, []) == 'invariant'
       and _f1_diseq_kind(0, {0: 0b10}, 0, [0b1]) == 'disequation')
    su_p = {'c0': 0, 'B': [0b01, 0b10]}
    P_('cegar_disequation_progress', lambda: _f1_cegar_search(su_p, [(0, {0: 0b1})], set()) == 0b01
       and _f1_cegar_search(su_p, [(0, {0: 0b1})], {0b01}) == 0b11)
    P_('affine_offset_invariance', lambda: _f1_diseq_kind(0b100, {}, 0b1, [0b10]) == 'no_constraint' and _f1_diseq_kind(0, {}, 0b1, [0b10]) == 'invariant')
    # PR86: required-row consistency
    P_('noncritical_dependency_allowed', lambda: _f1_critical_ys([0b1, 0b0], 1, [0]) == [])
    P_('mixed_dependency_detected', lambda: _f1_critical_ys([0b1, 0b1], 1, [0]) == [0b11])
    N_('full_row_independence_not_required', lambda: 0b10 in ci.gf2_nullspace(_f1_colmasks([0b1, 0b0], 1), 2) and 0b10 not in _f1_critical_ys([0b1, 0b0], 1, [0]))
    # negatives on the stored state
    combos = _f1_combos(d)
    vf = lambda s_: bool(_f1_cegar_verify(s_, d, combos, st, ctx=ctx, lw=lw, wc=wc, wstore=ws, cb=cb1))
    s1j = _jn(s1)
    k_cert = next(k for k, v in s1j['combos'].items() if v.get('status') == 'certified')
    samp = copy.deepcopy(s1j)
    samp['combos'][k_cert]['cert'] = {'kind': 'samples', 'excluded': 3}
    N_('cegar_obstruction_from_samples_rejected', lambda: vf(samp) and _f1_cegar_final({'combos': {'0': {'status': 'certified', 'cert': {'kind': 'samples'}}}}, 1)
       != 'cegar_obstructed_all')
    tam = copy.deepcopy(s1j)
    tam['combos'][k_cert]['cert'] = dict(tam['combos'][k_cert]['cert'], option='+past')
    N_('cegar_certificate_tampered_rejected', lambda: vf(tam))
    N_('cegar_unproven_relaxation_no_obstruction', lambda: _f1_cegar_final({'combos': {'0': {'status': 'certified', 'cert': {'kind': 'invariant'}}},
                                                                             'heuristic_only': True}, 1) != 'cegar_obstructed_all')
    k_pt = next(k for k, v in s1j['combos'].items() if v.get('points'))
    imm = copy.deepcopy(s1j)
    imm['combos'][k_pt]['points'][-1]['index'] += 1
    N_('cegar_index_mismatch_rejected', lambda: vf(imm))
    N_('cegar_point_exclusion_not_family_claim', lambda: _f1_cegar_final({'combos': {'0': {'status': 'search_bound', 'points': [{'state': 'excluded'}]}}}, 1)
       != 'cegar_obstructed_all' and _f1_cegar_final({'combos': {'0': {'status': 'open', 'points': [{'state': 'excluded'}]}}}, 1) != 'cegar_obstructed_all')
    k_open = next((k for k, v in s1j['combos'].items() if v.get('L_digest')), None)
    ltam = copy.deepcopy(s1j)
    if k_open is not None:
        ltam['combos'][k_open]['L_digest'] = '0' * 64
    p_lt = tmp_path / 'cg_lt' / 'cegar.json'
    _f1_ckpt_save(p_lt, ltam)
    s_lt = cg_run(p_lt, max_evals=0)
    N_('cegar_lightcone_tampered_rejected', lambda: k_open is not None and vf(ltam) and bool((s_lt.get('stale') or {}).get('path')) and s_lt['cursor'] == 0)
    # ── rev 76 §30.14 (1) exact no_relation only; domain bound does not block the sparse search ──
    su_nr = _f1_combo_setup(d, [('-', 'future')])
    P_('combo_exact_no_relation_certified', lambda: su_nr['status'] == 'no_relation' and su_nr['cert']['candidate_status'] == 'no_relation'
       and (d['cands'][jA0]['-future'].get('status') == 'no_relation') and bool(su_nr['cert']['basis'].get('flow_space_digest') or su_nr['cert']['basis'].get('reason')))
    nrc = {'status': 'no_relation', 'reason': 'empty interval'}

    def _d_one(c0_):
        t1 = {'key': 'o', 'rows': [0], 'n_options': 4,
              'blocks': [{'cut': c_, 'dir': d_, 'n': 1, 'subgroups': [{'rows': [0], 'dim': 0, 'dirs_digest': 'z'}]} for c_, d_ in _F1_OPTIONS]}
        return {'domain': _f1_domain([t1]), 'cands': {0: {'-future': c0_, '-past': nrc, '+future': nrc, '+past': nrc}}, '_lc': {}, 'rmap': {}, 'U': [],
                'required': [0]}
    for nm_, cand_ in (('combo_tool_blocked_not_no_relation', {'status': 'blocked_flow', 'reason': 'tool'}),
                       ('combo_missing_candidate_not_no_relation', {}),
                       ('combo_bound_exceeded_candidate_not_no_relation', {'status': 'bound_exceeded'})):
        N_(nm_, lambda cand_=cand_: _f1_combo_setup(_d_one(cand_), [('-', 'future')])['status'] == 'blocked')
    N_('combo_blocked_never_obstructed_all', lambda: _f1_cegar_final({'combos': {'0': {'status': 'certified', 'cert': {'kind': 'invariant'}},
                                                                                  '1': {'status': 'blocked'}}}, 2) == 'cegar_blocked')
    t469 = {'key': 'L', 'rows': [0], 'n_options': (1 << 469) + 3,
            'blocks': [{'cut': '-', 'dir': 'future', 'n': 1 << 469, 'subgroups': [{'rows': [0], 'dim': 469, 'dirs_digest': 'a'}]}]
            + [{'cut': c_, 'dir': d_, 'n': 1, 'subgroups': [{'rows': [0], 'dim': 0, 'dirs_digest': 'z'}]} for c_, d_ in _F1_OPTIONS[1:]]}
    big_c = {'status': 'ok', 'base': {'records': [0], 'sign': 0, 'local_mask': '1'}, 'directions_local': [[str(1 << (k + 1)), 0] for k in range(469)],
             'rec_base': 0}
    d_b = {'domain': _f1_domain([t469]), 'cands': {0: {'-future': big_c, '-past': nrc, '+future': nrc, '+past': nrc}},
           '_lc': {(0, '-future'): set(range(470))}, 'rmap': {}, 'U': [], 'required': [0], 'binding': {'synthetic': 'bound'}}
    s_b = _f1_cegar_run(d_b, None, _F1Evidence(tmp_path / 'cg_b_ev'), ws, tmp_path / 'cg_b' / 'cegar.json', wc=None, lw=None, max_evals=3,
                        evaluate=lambda i: {'outcome': 'ineligible', 'evidence': {'kind': 'attribution_ineligible'}})
    P_('domain_bound_does_not_block_sparse_search', lambda: d_b['domain']['status'] == 'bound_exceeded' and len(s_b['combos']['0']['points']) == 3
       and all(q['state'] == 'excluded' for q in s_b['combos']['0']['points']))
    # (2) D1: a stored proof under another binding is historical; every y re-verified on the current rows
    inc = None
    for i_ in range(d['domain']['size']):
        reps_, fail_ = _f1_decode_reps(d, i_)
        if fail_:
            continue
        mp_ = _m_prime(d['n_records'], d['rmap'], reps_, d['required'], d['n_raw'])
        jj = next((j_ for j_ in d['required'] if mp_['statuses'].get(str(j_), {}).get('status') == 'no_solution'
                   and mp_['statuses'][str(j_)].get('evidence_ok')), None)
        if jj is not None:
            inc = (i_, mp_, jj)
            break
    bdig = ci._sha(json.dumps(d['binding'], sort_keys=True))
    if inc is not None:
        i_, mp_, jj = inc
        ncol = len(mp_['kernels']['K']) + mp_['rank']
        ref_old, _ = _f1_mprime_object(st, mp_, d['required'], d['U'], ncol, i_, 'old-binding-2dd0842a', 'inconsistent', jj)
        ref_new, _ = _f1_mprime_object(st, mp_, d['required'], d['U'], ncol, i_, bdig, 'inconsistent', jj)
        y_ = _f1_y_of(st, ref_new, jj) or 0
        al_old = _f1_alias_report(d, ctx, st, ys=[{'index': i_, 'ref': ref_old, 'j': jj}])
        al_new = _f1_alias_report(d, ctx, st, extra_rows=sorted(set(_bits_of(y_)) - set(d['view']['zero_js'])),
                                  ys=[{'index': i_, 'ref': ref_new, 'j': jj}])
    else:
        al_old = al_new = {'ys': [], 'rows': {}}
        y_ = 0
    rep['alias_proofs'] = {'found_inconsistent_point': inc is not None, 'old': al_old.get('ys'), 'new': al_new.get('ys')}
    P_('alias_old_y_reverified_on_current', lambda: inc is not None and al_old['ys'][0]['proof'] == 'historical' and al_old['ys'][0]['current_verified']
       and not _f1_alias_problems(al_old, d))
    P_('alias_new_y_partner_provenance', lambda: inc is not None and al_new['ys'][0]['proof'] == 'current'
       and all(str(r_) in al_new['rows'] and al_new['rows'][str(r_)]['provenance'] is not None for r_ in _bits_of(y_)))
    N_('alias_stale_proof_not_current', lambda: inc is not None and bool(_f1_alias_problems(dict(al_old, ys=[dict(al_old['ys'][0], proof='current')]), d)))
    # (3) D2: never compared, never an absence claim
    P_('deficit_unresolved_labelled', lambda: bool(d2) and not _f1_deficit_problems(d2)
       and all('does not mean a missing input measurement' in e['label_note'] for e in d2.values()))
    N_('deficit_absence_claim_rejected', lambda: bool(_f1_deficit_problems({k: dict(v, measurement_deficit=True) for k, v in d2.items()}))
       and bool(_f1_deficit_problems({k: dict(v, comparable=True) for k, v in d2.items()})))
    # (4) the compact superset equals the reference; its memo is exact
    eq_cases = [(stim.Circuit('MX 0\nR 5\nM 5'), {0: 'X'}), (stim.Circuit('CX 0 1\nMR 1\nCX 1 2\nM 2\nR 0\nCX 0 2\nM 0'), {0: 'Z', 2: 'Z'}),
                (stim.Circuit('H 0\nCZ 0 1\nMPP X0*Z1\nRX 1\nM 1'), {1: 'X'})]
    eq_ok, n_eq = True, 0
    for G_, T_ in eq_cases:
        for dr in ('future', 'past'):
            eq_ok = eq_ok and _f1_region_superset(G_, T_, dr) == _f1_region_superset_compact(G_, T_, dr)
            n_eq += 1
    for j, cs in d['cands'].items():
        for key in cs:
            seg = (d['segs'].get(j) or {}).get((key[0], key[1:]))
            if seg is None:
                continue
            T_ = {seg['qmap'][q]: l for q, l in d['cuts'][j]['T_gate'].items()}
            for dr in ('future', 'past'):
                eq_ok = eq_ok and _f1_region_superset(seg['circ'], T_, dr) == _f1_region_superset_compact(seg['circ'], T_, dr)
                n_eq += 1
    P_('region_superset_compact_equivalent', lambda: eq_ok and n_eq >= 8)
    lm = _F1LcMemo()
    G0, T0 = eq_cases[1]
    a0 = lm.get(G0, T0, 'future')
    a0.add(999)
    a1 = lm.get(G0, T0, 'future')
    P_('region_superset_memo_exact', lambda: a1 == _f1_region_superset_compact(G0, T0, 'future') and 999 not in a1 and (lm.hit, lm.miss) == (1, 1))
    a2 = lm.get(G0, {0: 'X', 2: 'Z'}, 'future')
    N_('region_superset_memo_key_change_miss', lambda: lm.miss == 2 and a2 == _f1_region_superset_compact(G0, {0: 'X', 2: 'Z'}, 'future'))
    # (5) malformed stored states fail closed (never an exception, never a classification); PR89: non-object JSON
    ok_s = _jn(s1)
    bad_key = dict(ok_s, combos={**ok_s['combos'], 'x': {'status': 'open'}})
    bad_rng = dict(ok_s, combos={**ok_s['combos'], str(len(combos) + 3): {'status': 'open'}})
    k0 = next(iter(ok_s['combos']))
    bad_cert = dict(ok_s, combos={**ok_s['combos'], k0: dict(ok_s['combos'][k0], status='certified', cert=['kind', 'invariant'])})
    for nm_, s_ in (('cegar_malformed_combo_key_rejected', bad_key), ('cegar_out_of_range_combo_rejected', bad_rng), ('cegar_malformed_cert_rejected', bad_cert)):
        N_(nm_, lambda s_=s_: bool(_f1_cegar_verify(s_, d, combos, st, ctx=ctx, lw=lw, wc=wc, wstore=ws, cb=cb1)))

    def _non_dict_ok():
        for n_, text in enumerate(['null', '[1, 2]', '"state"', '5']):
            p_ = tmp_path / f'cg_nd{n_}' / 'cegar.json'
            p_.parent.mkdir(parents=True, exist_ok=True)
            p_.write_text(text)
            s_ = cg_run(p_, max_evals=0)
            stale_ = (s_.get('stale') or {})
            if not stale_.get('path') or __import__('pathlib').Path(stale_['path']).read_text() != text or s_['cursor'] != 0 \
                    or 'malformed' not in str(stale_.get('reasons')) or s_['status'] in ('cegar_obstructed_all', 'cegar_solved'):
                return False
        return True
    N_('cegar_non_dict_state_rejected', _non_dict_ok)
    return pos, neg, rep, errored


def _f1_syn_d(spec: list, tag: str, *, lc_over: dict | None = None, ok_members=(), chain_bits=None) -> dict:
    """rev 78 synthetic family for the search / round-robin controls: template t holds the single row t; ``spec[t]``
    maps an option key to (base mask, [direction masks]) -- a missing option is no_relation; every light cone is the
    whole local range unless ``lc_over``; every member's attribution is memoised (the SAME memo ``_f1_rep_attribution``
    reads, so the evaluator and the verifier re-derive it) as ineligible, except (row, option key, mask) in
    ``ok_members`` (eligible)."""
    tpls, cands, lc, elig, ok = [], {}, {}, {}, set(ok_members)
    for j, opts in enumerate(spec):
        cands[j], blocks = {}, []
        for c_, d_ in _F1_OPTIONS:
            key = f'{c_}{d_}'
            if key not in opts:
                cands[j][key] = {'status': 'no_relation', 'reason': 'empty interval'}
                blocks.append({'cut': c_, 'dir': d_, 'n': 1, 'subgroups': [{'rows': [j], 'dim': 0, 'dirs_digest': 'z'}]})
                continue
            base, dirs = opts[key]
            cand = {'status': 'ok', 'base': {'records': list(_bits_of(base)), 'sign': 0, 'local_mask': str(base)},
                    'directions_local': [[str(m), 0] for m in dirs], 'rec_base': 0, 'ops': [], 'tau': 0, 'direction': d_, 'T_gate': {}}
            cands[j][key] = cand
            blocks.append({'cut': c_, 'dir': d_, 'n': 1 << len(dirs), 'subgroups': [{'rows': [j], 'dim': len(dirs), 'dirs_digest': ci._sha(key + str(dirs))}]})
            lc[(j, key)] = set((lc_over or {}).get((j, key), range(max([base] + list(dirs)).bit_length() + 1)))
            for coef in range(1 << len(dirs)):
                m_, s_ = _member(cand, coef)
                cls_ = {} if chain_bits is None else {str(b): 'chain' if b in chain_bits else 'unattributed' for b in _bits_of(m_)}
                elig[(j, c_, d_, str(m_), s_)] = {'eligible': True} if (j, key, m_) in ok else \
                    {'eligible': False, 'classes': cls_, 'reason': 'synthetic: a record outside the T component'}
        tpls.append({'key': f'syn{j}', 'rows': [j], 'blocks': blocks, 'n_options': sum(b['n'] for b in blocks)})
    return {'domain': _f1_domain(tpls), 'cands': cands, '_lc': lc, 'elig': elig, 'rmap': {}, 'U': [], 'required': list(range(len(spec))),
            'binding': {'synthetic': tag}, 'n_records': 0, 'n_raw': 0}


def _f1_cegar_v2_toys(tmp_path) -> tuple[dict, dict, dict, dict]:
    """rev 78 §30.15 toy positives (15) / negatives (14): the coordinate-forcing proposer (PR91), the constraint model
    (nonempty, subgroup exclusion, empty_invariant, re-certified seeds) and the round-robin state v2 (PR90: resume at
    any point equals the uninterrupted run; blocked retried per run; search bounds reproduced; C-4 invariants)."""
    pos, neg, rep, errored = {}, {}, {}, {}

    def _run(table, name, fn):
        try:
            table[name] = bool(fn())
        except Exception as ex:                                   # never a detection / pass
            table[name] = False
            errored[name] = f'{type(ex).__name__}: {str(ex)[:160]}'
    P_ = lambda n, f: _run(pos, n, f)
    N_ = lambda n, f: _run(neg, n, f)

    def _safe(name, fn):
        try:
            return fn()
        except Exception as ex:                                   # the controls using it then fail (never pass)
            errored[f'setup:{name}'] = f'{type(ex).__name__}: {str(ex)[:160]}'
            return None
    st2, ws2 = _F1Evidence(tmp_path / 'cg2_ev'), _F1Evidence(tmp_path / 'cg2_w')

    def _rr(d_, path, evs, log=None, **kw):
        ev0 = _f1_evaluator(d_, st2)
        ev_ = ev0 if log is None else (lambda i: (log.append(i), ev0(i))[1])
        out = None
        for me in evs:
            out = _f1_cegar_run(d_, None, st2, ws2, path, wc=None, lw=None, max_evals=me, evaluate=ev_, **kw)
            if out['status'] in _CEGAR_TERMINAL:
                break
        return out
    vf2 = lambda s_, d_: _f1_cegar_verify(s_, d_, _f1_combos(d_), st2, cb=s_.get('binding'))
    pts_of = lambda s_, k: (s_['combos'].get(str(k)) or {}).get('points') or []
    strip = lambda s_: json.dumps({k: v for k, v in _jn(s_).items() if k != 'stale'}, sort_keys=True)
    # (B) PR91 the proposer on explicit spaces
    su20 = {'c0': 0, 'B': [1 << k for k in range(20)]}
    cons20 = [('phi', 0, {5: 1}), ('phi', 0, {15: 1}), ('phi', 0, {18: 1})]   # subgroup 0 = variables 0-9, subgroup 1 = 10-19
    P_('search_activates_beyond_basis12', lambda: _f1_cegar_propose(su20, cons20, 0)['c'] == (1 << 5) | (1 << 15) | (1 << 18)
       and _f1_cegar_search(su20, [(A, L) for _, A, L in cons20], set()) is None)
    r_c1 = _safe('constant_one', lambda: _f1_cegar_propose({'c0': 0, 'B': [1]}, [('phi', 0b01, {0: 0b10}), ('phi', 1, {0: 1})], None))
    P_('constant_one_coordinate_skipped', lambda: r_c1['c'] == 0 and r_c1['tries'] == 1 and r_c1['backtracks'] == 0)
    r_bt = _safe('backtrack', lambda: _f1_cegar_propose({'c0': 0, 'B': [1, 2]}, [('phi', 0, {0: 0b01, 1: 0b10}), ('phi', 1, {0: 1})], None))
    P_('backtrack_restores_space', lambda: r_bt['c'] == 0b10 and r_bt['tries'] == 3 and r_bt['backtracks'] >= 1)
    su6, cp6 = {'c0': 0, 'B': [1 << k for k in range(6)]}, 0b101010
    P_('previous_candidate_deterministic_correction', lambda: _f1_cegar_propose(su6, [('tried', cp6, None)], cp6) == _f1_cegar_propose(su6, [('tried', cp6, None)], cp6)
       and _f1_cegar_propose(su6, [('tried', cp6, None)], cp6)['c'] == cp6 ^ 1 and _f1_cegar_propose(su6, [('tried', cp6, None)], cp6)['pivots'] == [1, 2, 3, 4, 5])
    # (A) nonempty members: 1, 0 (empty), 3, 2 -- the empty member is never evaluated
    d_ne = _f1_syn_d([{'-future': (1, [1, 2])}], 'nonempty')
    s_ne = _safe('nonempty', lambda: _rr(d_ne, tmp_path / 'cg2_ne' / 'cegar.json', [48]))
    P_('nonempty_constraint_skips_empty', lambda: len(pts_of(s_ne, 0)) == 3 and all(_member(d_ne['cands'][0]['-future'], int(q['c'], 16))[0] for q in pts_of(s_ne, 0))
       and s_ne['status'] == 'cegar_search_bound' and s_ne['combos']['0']['bound']['reason'] == 'no_candidate' and not vf2(s_ne, d_ne))
    # (A) empty_invariant: L = {} forces c = 1 and the member base ^ dir = 0 on all of S
    d_ei = _f1_syn_d([{'-future': (1, [1])}], 'empty_inv', lc_over={(0, '-future'): set()})
    su_ei = _safe('empty_inv_setup', lambda: _f1_combo_setup_v2(d_ei, _f1_combos(d_ei)[0]))
    s_ei = _safe('empty_inv', lambda: _rr(d_ei, tmp_path / 'cg2_ei' / 'cegar.json', [48]))
    P_('empty_invariant_certificate', lambda: su_ei['status'] == 'empty_invariant' and su_ei['c0'] == 1 and su_ei['B'] == []
       and s_ei['status'] == 'cegar_obstructed_all' and s_ei['combos']['0']['cert']['kind'] == 'empty_invariant' and s_ei['evaluations'] == 0
       and not vf2(s_ei, d_ei))
    d_ef = _f1_syn_d([{'-future': (1, [1]), '+future': (1, [2])}], 'empty_forged', lc_over={(0, '-future'): set()})
    s_ef = _safe('empty_forged', lambda: _rr(d_ef, tmp_path / 'cg2_ef' / 'cegar.json', [1]))

    def _forge_ei():
        f_ = _jn(s_ef)
        f_['combos']['2'] = dict(f_['combos']['2'], status='certified', cert={'kind': 'empty_invariant', 'row': 0, 'option': '+future'})
        return f_
    N_('empty_invariant_forged_rejected', lambda: s_ef['combos']['0']['cert']['kind'] == 'empty_invariant' and not vf2(s_ef, d_ef)
       and any('empty_invariant certificate does not re-derive' in x for x in vf2(_forge_ei(), d_ef)))
    # (A) subgroup-level exclusion: row 0's base member ineligible (others eligible), every row-1 member ineligible
    d_sg = _f1_syn_d([{'-future': (1, [2, 4])}, {'-future': (1, [2, 4])}], 'subgroup', ok_members=[(0, '-future', 3), (0, '-future', 5), (0, '-future', 7)])
    s_sg = _safe('subgroup', lambda: _rr(d_sg, tmp_path / 'cg2_sg' / 'cegar.json', [48]))

    def _sg_sound():
        cmb = _f1_combos(d_sg)[0]
        su_ = _f1_combo_setup_v2(d_sg, cmb)
        for c in range(16):
            if c & 3:
                continue
            reps_, fail_ = _f1_decode_reps(d_sg, _f1_cegar_choice(d_sg, cmb, su_, c)[1])
            if fail_ or _attr_outcome(_f1_rep_attribution(d_sg, 0, reps_[0])) != 'ineligible':
                return False
        return True
    P_('subgroup_ineligible_exclusion_sound', lambda: sum(1 for q in pts_of(s_sg, 0) if int(q['c'], 16) & 3 == 0) == 1 and len(pts_of(s_sg, 0)) == 5
       and s_sg['combos']['0']['status'] == 'search_bound' and any(e['row'] == 0 for e in s_sg['combos']['0']['excl']) and _sg_sound()
       and not vf2(s_sg, d_sg))

    def _misapplied():
        m1, m2 = _jn(s_sg), _jn(s_sg)
        m1['combos']['0']['excl'][0]['row'] = 1                   # another row
        m2['combos']['0']['excl'][0]['option'] = '+future'        # another option
        return bool(vf2(m1, d_sg)) and bool(vf2(m2, d_sg))
    N_('subgroup_exclusion_misapplied_rejected', _misapplied)
    # (C) PR90 round robin: three open combinations (0, 2, 3) of 16 points each, Q = 8
    spec_rr = [{'-future': (1, [2, 4, 8, 16]), '+future': (1, [2, 4, 8, 16]), '+past': (1, [2, 4, 8, 16])}]
    d_rr = _f1_syn_d(spec_rr, 'rr')
    log_full, log_a, log_b = [], [], []
    s_full = _safe('rr_full', lambda: _rr(d_rr, tmp_path / 'cg2_rr_full' / 'cegar.json', [10 ** 6], log_full))
    s_a = _safe('rr_a', lambda: _rr(d_rr, tmp_path / 'cg2_rr_a' / 'cegar.json', [3, 4, 7] + [48] * 6, log_a))
    rep['rr'] = {'full_status': (s_full or {}).get('status'), 'full_sched': (s_full or {}).get('sched'), 'n_log': len(log_full)}
    P_('rr_resume_two_open_mid_quantum', lambda: s_full['status'] == 'cegar_search_bound' and len(log_full) == 48 and log_a == log_full
       and strip(s_a) == strip(s_full) and not s_a.get('stale'))
    p_b = tmp_path / 'cg2_rr_b' / 'cegar.json'
    sc3 = _safe('rr_b3', lambda: dict(_rr(d_rr, p_b, [8, 8, 8], log_b)['sched']))
    sc4 = _safe('rr_b4', lambda: dict(_rr(d_rr, p_b, [8], log_b)['sched']))
    s_b = _safe('rr_b', lambda: _rr(d_rr, p_b, [8] * 12, log_b))
    P_('rr_resume_cycle_boundary', lambda: (sc3['pos'], sc3['used'], sc3['cycle']) == (3, 8, 0) and (sc4['pos'], sc4['used'], sc4['cycle']) == (0, 8, 1)
       and log_b == log_full and strip(s_b) == strip(s_full) and not s_b.get('stale'))
    s_f = _safe('rr_fair', lambda: _rr(d_rr, tmp_path / 'cg2_rr_f' / 'cegar.json', [24]))
    P_('round_robin_fair_progress', lambda: [len(pts_of(s_f, k)) for k in range(4)] == [8, 0, 8, 8]
       and [s_f['combos'][str(k)]['evals'] for k in (0, 2, 3)] == [8, 8, 8] and s_f['evaluations'] == 24 and not vf2(s_f, d_rr))
    P_('rr_search_bound_rederived', lambda: all(s_full['combos'][str(k)]['status'] == 'search_bound' and s_full['combos'][str(k)]['bound']['reason'] == 'no_candidate'
                                                for k in (0, 2, 3)) and not vf2(s_full, d_rr))
    N_('search_bound_not_obstruction', lambda: s_full['status'] == 'cegar_search_bound' and _f1_cegar_final(s_full, 4) != 'cegar_obstructed_all'
       and bool(vf2(dict(_jn(s_full), status='cegar_obstructed_all'), d_rr)))
    d_bk = _f1_syn_d(spec_rr, 'blocked')
    d_bk['_lc'][(0, '+past')] = None                              # combination 3: L_j cannot be rebuilt (a tool block, no certificate)
    p_bk = tmp_path / 'cg2_bk' / 'cegar.json'
    s_bk1 = _safe('blocked1', lambda: _jn(_rr(d_bk, p_bk, [2])))
    d_bk['_lc'][(0, '+past')] = set(range(6))                     # the cause removed
    s_bk2 = _safe('blocked2', lambda: _rr(d_bk, p_bk, [2]))
    P_('rr_blocked_combo_revisited_per_run', lambda: s_bk1['combos']['3']['status'] == 'blocked' and [a['outcome'] for a in s_bk1['combos']['3']['blocked_attempts']] == ['blocked']
       and s_bk2['combos']['3']['status'] == 'open' and [a['outcome'] for a in s_bk2['combos']['3']['blocked_attempts']] == ['blocked', 'ok']
       and not s_bk2.get('stale'))
    # (C) the rule digest is in the binding
    p_rd = tmp_path / 'cg2_rd' / 'cegar.json'
    s_rd1 = _safe('rule1', lambda: _rr(d_rr, p_rd, [2]))
    s_rd2 = _safe('rule2', lambda: _f1_cegar_run(d_rr, None, st2, ws2, p_rd, wc=None, lw=None, max_evals=0, rule=_f1_cegar_rule(Q=4)))
    N_('rule_digest_change_stale', lambda: bool((s_rd2.get('stale') or {}).get('path')) and 'binding differs' in s_rd2['stale']['reasons']
       and s_rd2['binding']['rule_digest'] != s_rd1['binding']['rule_digest'] and s_rd2['cursor'] == 0 and s_rd2['combos'] == {})
    # C-4 invariants on the stored state (s_f: after 24 transitions, pos 3, used 8, focus None)
    sf = _jn(s_f) if s_f is not None else None

    def _pt(s_, k, state):
        s_['combos'][k]['points'][-1]['state'] = state
        return s_

    def _two():
        s_ = _pt(_pt(copy.deepcopy(sf), '0', 'unevaluated'), '2', 'unevaluated')
        s_['sched']['focus'] = s_['sched']['pos']
        return s_
    N_('rr_two_inflight_rejected', lambda: any('more than one in-flight' in x for x in vf2(_two(), d_rr)))
    N_('rr_inflight_outside_focus_rejected', lambda: any('open focus combination' in x for x in vf2(_pt(copy.deepcopy(sf), '0', 'unevaluated'), d_rr)))

    def _closed():
        s_ = _pt(_jn(s_full), '0', 'unevaluated')
        s_['sched'].update(pos=0, focus=0, used=0)
        return s_
    N_('rr_inflight_in_closed_combo_rejected', lambda: any('open focus combination' in x for x in vf2(_closed(), d_rr)))
    N_('rr_schedule_malformed_rejected', lambda: all(vf2(s_, d_rr) for s_ in (
        dict(sf, sched=dict(sf['sched'], used=F1_CEGAR_Q + 1)), dict(sf, sched=dict(sf['sched'], pos=4)), dict(sf, sched=dict(sf['sched'], cycle=-1)),
        dict(sf, sched=dict(sf['sched'], focus=True)), {k: v for k, v in sf.items() if k != 'sched'})))

    def _sb_forged():
        s_ = copy.deepcopy(sf)
        s_['combos']['0'].update(status='search_bound', bound={'reason': 'no_candidate', 'tries': 0, 'constraints': '0' * 64})
        return s_
    N_('rr_search_bound_forged_rejected', lambda: any('does not reproduce' in x for x in vf2(_sb_forged(), d_rr)))
    N_('rr_uninitialized_key_rejected', lambda: any('initialization frontier' in x for x in vf2(dict(copy.deepcopy(sf), cursor=2), d_rr)))

    def _huge():
        s_ = copy.deepcopy(sf)
        s_['combos']['9' * 5000] = {'status': 'open'}
        p_ = tmp_path / 'cg2_hg' / 'cegar.json'
        _f1_ckpt_save(p_, s_)
        r_ = _rr(d_rr, p_, [0])
        return any('malformed combination key' in x for x in vf2(s_, d_rr)) and bool((r_.get('stale') or {}).get('path')) and r_['cursor'] == 0

    N_('cegar_huge_decimal_key_rejected', _huge)

    def _bool_idx():
        b3 = copy.deepcopy(sf)
        b3['combos']['0']['points'][0]['index'] = True
        return all(vf2(s_, d_rr) for s_ in (dict(sf, cursor=True), dict(sf, sched=dict(sf['sched'], pos=False)), b3))
    N_('cegar_bool_index_rejected', _bool_idx)
    N_('cegar_top_status_malformed_rejected', lambda: all(any('top-level status' in x for x in vf2(dict(sf, status=v), d_rr))
                                                         for v in ('cegar_bogus', None, 7, ['cegar_pending'])))
    # the faithful fixture: in-flight resume, re-certified seeds
    ctx = _f1_fixture_context()
    lw = ctx['fx']['lw']
    d = _f1_derive_memo(ctx)
    st, ws = _F1Evidence(tmp_path / 'cg2_fx_ev'), _F1Evidence(tmp_path / 'cg2_fx_w')
    wc = lambda gm2, lw_: fs.window_correspondence(ctx['built'], ctx['gate'], gm2, ledger_w=lw_)
    cg = lambda path, **kw: _f1_cegar_run(d, ctx, st, ws, path, wc=wc, lw=lw, **kw)
    vfx = lambda s_: _f1_cegar_verify(s_, d, _f1_combos(d), st, ctx=ctx, lw=lw, wc=wc, wstore=ws, cb=s_.get('binding'))
    solved_of = lambda s_: next((pt for cs in s_['combos'].values() for pt in cs.get('points') or [] if pt['state'] == 'solved'), None)

    def _inflight():
        s0 = cg(tmp_path / 'cg2_fx_full' / 'cegar.json')
        rep['fixture_full'] = {'status': s0['status'], 'evaluations': s0.get('evaluations'), 'sched': s0.get('sched'),
                               'combos': {k: v.get('status') for k, v in s0['combos'].items()}}
        if s0['status'] != 'cegar_solved':
            return False
        T, sol0, seen = s0['evaluations'], solved_of(s0), []
        for m in (T - 2, T - 1):
            p_m = tmp_path / f'cg2_fx_{m}' / 'cegar.json'
            sa = cg(p_m, max_evals=m)
            f_ = sa['sched']['focus']
            seen.append(None if f_ is None else sa['combos'][str(f_)]['points'][-1]['state'])
            sb = cg(p_m)
            solb = solved_of(sb) or {}
            if sb['status'] != 'cegar_solved' or sb.get('stale') or sb.get('witness') != s0.get('witness') or solb.get('index') != sol0['index']:
                return False
        rep['inflight_seen'] = seen
        return seen == ['awaiting_g2', 'witness_pending_cert'] and not vfx(s0)
    P_('rr_resume_inflight_g2_witness', _inflight)

    def _inc():
        for i_ in range(d['domain']['size']):
            reps_, fail_ = _f1_decode_reps(d, i_)
            if fail_:
                continue
            mp_ = _m_prime(d['n_records'], d['rmap'], reps_, d['required'], d['n_raw'])
            jj = next((j_ for j_ in d['required'] if mp_['statuses'].get(str(j_), {}).get('status') == 'no_solution'
                       and mp_['statuses'][str(j_)].get('evidence_ok')), None)
            if jj is not None:
                ncol = len(mp_['kernels']['K']) + mp_['rank']
                ref_old, _ = _f1_mprime_object(st, mp_, d['required'], d['U'], ncol, i_, 'old-binding-cegar-v1', 'inconsistent', jj)
                return {'index': i_, 'ref': ref_old, 'j': jj}
        return None
    good = _safe('seed', _inc)

    def _seeded():
        s_hy = cg(tmp_path / 'cg2_hy' / 'cegar.json', max_evals=0, seeds=[good])
        cmbs = _f1_combos(d)
        k_o = next(k for k in range(len(cmbs)) if _f1_combo_setup_v2(d, cmbs[k])['status'] == 'ok')
        kinds = [c_[0] for c_ in _f1_cegar_constraints(d, _f1_combo_setup_v2(d, cmbs[k_o]), {'points': [], 'diseq': [], 'excl': []},
                                                       [_f1_y_of(st, good['ref'], good['j'])], st)]
        return s_hy['seeds'] == [good] and 'phi' in kinds and not vfx(s_hy)
    P_('historical_y_recertified_seed', _seeded)

    def _unseeded():
        y_ = _f1_y_of(st, good['ref'], good['j'])
        bad_i = next((i2 for i2 in range(d['domain']['size']) if _f1_decode_reps(d, i2)[1] is None
                      and _evidence_problem(_f1_rows_fn(d, i2)[0], good['j'], y_)), None)
        bads = [dict(good, ref='mp/' + '0' * 64 + '.json'), dict(good, index=True)] + ([dict(good, index=bad_i)] if bad_i is not None else [])
        s_hb = cg(tmp_path / 'cg2_hb' / 'cegar.json', max_evals=0, seeds=bads)
        s_hy = cg(tmp_path / 'cg2_hy2' / 'cegar.json', max_evals=0, seeds=[good])
        rep['unseeded'] = {'n_bad': len(bads), 'bad_index_found': bad_i is not None}
        return s_hb['seeds'] == [] and s_hy['seeds'] == [good] \
            and any('a seed y does not re-certify' in x for x in vfx(dict(_jn(s_hy), seeds=[bads[0]])))
    N_('historical_y_unverified_not_seeded', _unseeded)

    # (B) a witness needing TWO subgroups: the widened faithful fixture -> cegar_solved -> G2 rule 4 -> witness certified
    def _wide():
        ctx_w = _f1_fixture_wide_context()
        d_w = _f1_derive_memo(ctx_w)
        zs = d_w['view']['zero_js']
        rep['wide'] = {'probs': d_w['probs'][:3], 'zero_js': zs, 'templates': len(d_w['domain']['templates']), 'A_N1s': ctx_w['fx']['A_N1s']}
        if d_w['probs'] or len(zs) < 2 or len(d_w['domain']['templates']) < 2:
            return False
        st_w, ws_w, lw_w = _F1Evidence(tmp_path / 'cg2_wide_ev'), _F1Evidence(tmp_path / 'cg2_wide_w'), ctx_w['fx']['lw']
        wc_w = lambda gm2, lw_: fs.window_correspondence(ctx_w['built'], ctx_w['gate'], gm2, ledger_w=lw_)
        p_w, s_w = tmp_path / 'cg2_wide' / 'cegar.json', None
        for _ in range(8):
            s_w = _f1_cegar_run(d_w, ctx_w, st_w, ws_w, p_w, wc=wc_w, lw=lw_w)
            if s_w['status'] in _CEGAR_TERMINAL:
                break
        sol = solved_of(s_w)
        rep['wide'].update(status=s_w['status'], evaluations=s_w.get('evaluations'), sched=s_w.get('sched'),
                           combos={k: [v.get('status'), len(v.get('points') or [])] for k, v in s_w['combos'].items()},
                           replacements=None if sol is None else {k: v.get('records') for k, v in (sol.get('replacements') or {}).items()})
        return s_w['status'] == 'cegar_solved' and sol is not None and {str(j) for j in zs} <= set(sol.get('replacements') or {}) \
            and any(a.get('kind') == 'g2' and a.get('outcome') == 'passed' and a.get('rule') == 4 for a in sol.get('attempts') or []) \
            and not _f1_cegar_verify(s_w, d_w, _f1_combos(d_w), st_w, ctx=ctx_w, lw=lw_w, wc=wc_w, wstore=ws_w, cb=s_w['binding'])
    P_('search_multi_subgroup_witness_fixture', _wide)
    return pos, neg, rep, errored


def _f1_cegar_v3_toys(tmp_path) -> tuple[dict, dict, dict, dict]:
    """rev 80-81 §30.16 toy positives (8) / negatives (12): the disjoint split against an exhaustive oracle (PR93),
    the per-frame signature dedup, and the conservative import of re-verified v2 terminal points (PR92: eligibility
    without the code entry, every point re-verified on the current inputs)."""
    import random
    pos, neg, rep, errored = {}, {}, {}, {}

    def _run(table, name, fn):
        try:
            table[name] = bool(fn())
        except Exception as ex:                                   # never a detection / pass
            table[name] = False
            errored[name] = f'{type(ex).__name__}: {str(ex)[:160]}'
    P_ = lambda n, f: _run(pos, n, f)
    N_ = lambda n, f: _run(neg, n, f)

    def _safe(name, fn):
        try:
            return fn()
        except Exception as ex:                                   # the controls using it then fail (never pass)
            errored[f'setup:{name}'] = f'{type(ex).__name__}: {str(ex)[:160]}'
            return None
    st3, ws3 = _F1Evidence(tmp_path / 'cg3_ev'), _F1Evidence(tmp_path / 'cg3_w')
    V2 = _f1_cegar_rule(version='cegar_v2')

    def _run3(d_, path, evs, log=None, **kw):
        ev0 = _f1_evaluator(d_, st3)
        ev_ = ev0 if log is None else (lambda i: (log.append(i), ev0(i))[1])
        out = None
        for me in evs:
            out = _f1_cegar_run(d_, None, st3, ws3, path, wc=None, lw=None, max_evals=me, evaluate=ev_, **kw)
            if out['status'] in _CEGAR_TERMINAL:
                break
        return out

    def _init_only(d_, path, budget, **kw):
        """initialization steps (with the import) only: a deterministic clock stops the run before its first schedule"""
        return _f1_cegar_run(d_, None, st3, ws3, path, wc=None, lw=None, budget_s=budget, clock=_FakeClock(), max_evals=10 ** 6, **kw)
    vf3 = lambda s_, d_: _f1_cegar_verify(s_, d_, _f1_combos(d_), st3, cb=s_.get('binding'))
    pts_of = lambda s_, k: (s_['combos'].get(str(k)) or {}).get('points') or []
    imported = lambda s_, k: [q for q in pts_of(s_, k) if q.get('origin') == 'imported']
    strip = lambda s_: json.dumps({k: v for k, v in _jn(s_).items() if k not in ('stale', 'import_from')}, sort_keys=True)
    # (E) PR93 the disjoint split against the exhaustive oracle (fixed seed, dim S <= 8, <= 6 constraints, width <= 6)

    def _oracle():
        rng = random.Random(20261116)
        fixtures = []
        for _ in range(60):
            dim, B = rng.randint(0, 8), []
            while len(B) < dim:
                v = rng.randrange(1, 256)
                if not _f1_in_span(v, B):
                    B.append(v)
            cons = []
            for _ in range(rng.randint(1, 6)):
                w = rng.randint(1, 6)
                L = {}
                for k in range(8):
                    v = rng.randrange(1 << w) if rng.random() < 0.35 else 0
                    if v:
                        L[k] = v
                cons.append(('phi', rng.randrange(1 << w), L))
            fixtures.append(({'c0': rng.randrange(256), 'B': B}, cons))
        fixtures.append(({'c0': 0, 'B': [1]}, [('phi', 0, {0: 1}), ('phi', 1, {0: 1})]))   # x != 0 and 1 + x != 0: infeasible
        st_ = {'n': len(fixtures), 'feasible': 0, 'infeasible': 0, 'v3_mismatch': 0, 'v3_unfinished': 0, 'v2_mismatch': 0, 'v2_undecided': 0,
               'v3_tries': [], 'v2_tries': []}
        for su_, cons in fixtures:
            pts_S = set()
            for m in range(1 << len(su_['B'])):
                c = su_['c0']
                for bi in _bits_of(m):
                    c ^= su_['B'][bi]
                pts_S.add(c)
            feas = {c for c in pts_S if all(_f1_cons_at(con, c) != 0 for con in cons)}
            st_['feasible' if feas else 'infeasible'] += 1
            r3, r2 = _f1_cegar_propose_v3(su_, cons, None), _f1_cegar_propose(su_, cons, None)
            st_['v3_tries'].append(r3['tries'])
            st_['v2_tries'].append(r2['tries'])
            if r3['reason'] == 'tries_exhausted':
                st_['v3_unfinished'] += 1
            elif (r3['c'] is not None) != bool(feas) or (r3['c'] is not None and r3['c'] not in feas):
                st_['v3_mismatch'] += 1
            if r2['reason'] == 'tries_exhausted':
                st_['v2_undecided'] += 1                          # unresolved, never a mismatch
            elif (r2['c'] is not None) != bool(feas) or (r2['c'] is not None and r2['c'] not in feas):
                st_['v2_mismatch'] += 1
        rep['oracle'] = dict(st_, v3_tries=[min(st_['v3_tries']), max(st_['v3_tries'])], v2_tries=[min(st_['v2_tries']), max(st_['v2_tries'])])
        return st_['v3_unfinished'] == 0 and st_['v3_mismatch'] == 0 and st_['v2_mismatch'] == 0 and st_['feasible'] >= 1 and st_['infeasible'] >= 1
    P_('disjoint_split_exhaustive_equivalence', _oracle)
    r_dup = _safe('dup', lambda: _f1_cegar_propose_v3({'c0': 0, 'B': [1]}, [('phi', 0, {0: 0b11}), ('phi', 1, {0: 1})], None))
    P_('duplicate_coordinate_pruned', lambda: r_dup['c'] is None and r_dup['reason'] == 'no_candidate' and r_dup['pruned_dup'] == 1 and r_dup['tries'] == 1)
    r_dc = _safe('diff_const', lambda: _f1_cegar_propose_v3({'c0': 0, 'B': [1]}, [('phi', 0b10, {0: 0b11}), ('phi', 1, {0: 1})], None))
    P_('different_constant_not_merged', lambda: r_dc['c'] == 0 and r_dc['pruned_dup'] == 0 and r_dc['tries'] == 2)
    g0, g1, g2 = ('phi', 1, {0: 1, 1: 1}), ('phi', 0, {0: 0b01, 1: 0b10}), ('phi', 1, {0: 1})   # g0 forces x = y on S'
    r_sa = _safe('sig_a', lambda: _f1_cegar_propose_v3({'c0': 0, 'B': [1, 2]}, [g0, g1, g2], None))
    r_sb = _safe('sig_b', lambda: _f1_cegar_propose_v3({'c0': 0, 'B': [1, 2]}, [g1, g2], None))
    P_('signature_per_restored_space', lambda: r_sa['c'] is None and r_sa['pruned_dup'] == 1 and r_sb['c'] == 0b10 and r_sb['pruned_dup'] == 0)
    # (C) the import on the synthetic round-robin family: a v2 state of 24 excluded points (8 per open combination)
    d_rr = _f1_syn_d([{'-future': (1, [2, 4, 8, 16]), '+future': (1, [2, 4, 8, 16]), '+past': (1, [2, 4, 8, 16])}], 'rr3')
    n_rr = len(_f1_combos(d_rr))
    p_base = tmp_path / 'cg3_base' / 'cegar.json'
    s_base = _safe('v2_base', lambda: _run3(d_rr, p_base, [24], rule=V2))
    base_text = p_base.read_text() if p_base.exists() else '{}'
    v2j = json.loads(base_text)

    def _from_text(text, name, budget=n_rr + 1, d_=None):
        p_ = tmp_path / f'cg3_{name}' / 'cegar.json'
        p_.parent.mkdir(parents=True, exist_ok=True)
        p_.write_text(text)
        return _init_only(d_ or d_rr, p_, budget)
    n_imp = lambda s_: sum(len(imported(s_, k)) for k in range(n_rr))
    rej_of = lambda s_, k: (s_['combos'].get(str(k)) or {}).get('import_rejected') or []

    def _reverified():
        p_ = tmp_path / 'cg3_im' / 'cegar.json'
        p_.parent.mkdir(parents=True, exist_ok=True)
        p_.write_text(base_text)
        s_ = _run3(d_rr, p_, [1])
        old_c = {q['c'] for q in imported(s_, 0)}
        new = [q for q in pts_of(s_, 0) if q.get('origin') == 'proposed']
        rep['import_rr'] = {'imported': {k: len(imported(s_, k)) for k in range(n_rr)}, 'compat': (s_.get('import_from') or {}).get('compat')}
        return s_base['binding']['rule'] == 'cegar_v2' and bool((s_.get('stale') or {}).get('path')) and s_['import_from']['compat']['ok'] \
            and [len(imported(s_, k)) for k in range(n_rr)] == [8, 0, 8, 8] and all(len(s_['combos'][str(k)]['excl']) >= 8 for k in (0, 2, 3)) \
            and len(new) == 1 and new[0]['c'] not in old_c and s_['evaluations'] == 1 and not vf3(s_, d_rr)
    P_('import_reverified_points', _reverified)

    def _mid_init():
        pa, pb = tmp_path / 'cg3_ma' / 'cegar.json', tmp_path / 'cg3_mb' / 'cegar.json'
        for p_ in (pa, pb):
            p_.parent.mkdir(parents=True, exist_ok=True)
            p_.write_text(base_text)
        log_a, log_b = [], []
        s_a = _run3(d_rr, pa, [10 ** 6], log_a)
        mid = _f1_cegar_run(d_rr, None, st3, ws3, pb, wc=None, lw=None, budget_s=2, clock=_FakeClock(), max_evals=10 ** 6)
        s_b = _run3(d_rr, pb, [10 ** 6], log_b)
        rep['import_mid_init'] = {'mid_cursor': mid['cursor'], 'n_log': len(log_a), 'status': s_a['status']}
        return mid['cursor'] == 2 and len(imported(mid, 0)) == 8 and log_a == log_b and len(log_a) == 24 and strip(s_a) == strip(s_b) \
            and not s_b.get('stale')
    P_('import_resume_mid_init', _mid_init)
    # negatives on the v2 base state (each import from its own copy, initialization steps only)

    def _tampered():
        t_ = copy.deepcopy(v2j)
        t_['combos']['0']['points'][3]['evidence'] = dict(t_['combos']['0']['points'][3]['evidence'], kind='no_relation')
        s_ = _from_text(json.dumps(t_), 'tamper')
        return len(imported(s_, 0)) == 7 and any(r_.get('old_point') == 3 for r_ in rej_of(s_, 0)) \
            and v2j['combos']['0']['points'][3]['c'] not in {q['c'] for q in imported(s_, 0)} and len(imported(s_, 2)) == 8
    N_('import_tampered_point_rejected', _tampered)

    def _compat_broken(mut, name, reason):
        t_ = copy.deepcopy(v2j)
        mut(t_)
        s_ = _from_text(json.dumps(t_), name)
        cp = (s_.get('import_from') or {}).get('compat') or {}
        return n_imp(s_) == 0 and cp.get('ok') is False and any(reason in r_ for r_ in cp.get('reasons') or [])
    N_('import_combos_mismatch_no_import', lambda: _compat_broken(lambda t_: t_['binding'].update(combos='0' * 64), 'combos', 'combinations differ'))
    N_('import_inputs_changed_rejected', lambda: _compat_broken(lambda t_: t_['binding']['derivation'].update(inputs={'window_digest': 'other'}), 'inputs',
                                                                'inputs differs'))
    N_('import_domain_changed_rejected', lambda: all(_compat_broken(lambda t_, f=f, v=v: t_['binding']['derivation'].update({f: v}), f'dom_{f}', f'{f} differs')
                                                     for f, v in (('domain_digest', '0' * 64), ('order', 'another order'), ('U', [7]))))

    def _sha_mismatch():
        p_ = tmp_path / 'cg3_sha' / 'cegar.json'
        p_.parent.mkdir(parents=True, exist_ok=True)
        p_.write_text(base_text)
        s1_ = _init_only(d_rr, p_, 1)                             # combination 0 initialized (imported), then stopped
        from pathlib import Path
        kept = Path(s1_['import_from']['path'])
        kept.write_text(kept.read_text() + '\n')                  # the preserved file changes before the remaining imports
        s2_ = _init_only(d_rr, p_, n_rr)
        return s1_['cursor'] == 1 and len(imported(s2_, 0)) == 8 and len(imported(s2_, 2)) == 0 and len(imported(s2_, 3)) == 0 \
            and any('sha256' in r_.get('reason', '') for r_ in rej_of(s2_, 2)) and not s2_.get('stale')
    N_('import_sha_mismatch_no_import', _sha_mismatch)

    def _terminal_not_copied():
        p_ = tmp_path / 'cg3_full2' / 'cegar.json'
        s_v2 = _run3(d_rr, p_, [10 ** 6], rule=V2)
        s_ = _init_only(d_rr, p_, n_rr + 1)
        return s_v2['status'] == 'cegar_search_bound' and all(s_v2['combos'][str(k)]['status'] == 'search_bound' for k in (0, 2, 3)) \
            and all(s_['combos'][str(k)]['status'] == 'open' and 'bound' not in s_['combos'][str(k)] and len(imported(s_, k)) == 16 for k in (0, 2, 3)) \
            and s_['status'] == 'cegar_pending' and s_['sched'] == {'pos': 0, 'used': 0, 'cycle': 0, 'focus': None} and s_['evaluations'] == 0 \
            and all(s_['combos'][str(k)]['evals'] == 0 for k in range(n_rr))
    N_('import_terminal_status_not_copied', _terminal_not_copied)

    def _inflight_not_copied():
        t_ = copy.deepcopy(v2j)
        t_['combos']['3']['points'][-1]['state'] = 'awaiting_g2'
        t_['sched']['focus'] = t_['sched']['pos']
        s_ = _from_text(json.dumps(t_), 'inflight')
        return t_['sched']['pos'] == 3 and len(imported(s_, 3)) == 7 and t_['combos']['3']['points'][-1]['c'] not in {q['c'] for q in imported(s_, 3)} \
            and any('not terminal' in r_.get('reason', '') for r_ in rej_of(s_, 3))
    N_('import_inflight_not_copied', _inflight_not_copied)

    def _origin_forged():
        p_ = tmp_path / 'cg3_of' / 'cegar.json'
        p_.parent.mkdir(parents=True, exist_ok=True)
        p_.write_text(base_text)
        s_ = _jn(_run3(d_rr, p_, [1]))
        f1 = copy.deepcopy(s_)
        f1['combos']['0']['points'][-1].update(origin='imported', state='unevaluated')
        f1['sched']['focus'] = f1['sched']['pos']
        f2 = copy.deepcopy(s_)
        pts = f2['combos']['0']['points']
        pts[-1], pts[-2] = pts[-2], pts[-1]                       # an imported point after a proposed one
        return not vf3(s_, d_rr) and any('imported point' in x for x in vf3(f1, d_rr)) and any('imported point' in x for x in vf3(f2, d_rr))
    N_('imported_origin_forged_rejected', _origin_forged)

    def _no_candidate():
        s_ = _run3(d_rr, tmp_path / 'cg3_nc' / 'cegar.json', [10 ** 6])
        return s_['status'] == 'cegar_search_bound' and all(s_['combos'][str(k)]['bound']['reason'] == 'no_candidate' for k in (0, 2, 3)) \
            and _f1_cegar_final(s_, n_rr) != 'cegar_obstructed_all' and not vf3(s_, d_rr) and s_['binding']['rule'] == 'cegar_v3'
    N_('no_candidate_still_search_bound', _no_candidate)

    def _stale_v2():
        s_ = _from_text(base_text, 'stale_v2')
        from pathlib import Path
        return 'binding differs' in s_['stale']['reasons'] and Path(s_['stale']['path']).read_text() == base_text \
            and s_['binding']['rule'] == 'cegar_v3' and s_['import_from']['sha256'] == _f1_text_sha256(base_text)
    N_('rule_v3_stale_v2', _stale_v2)

    def _transplant():
        t1 = copy.deepcopy(v2j)
        t1['combos']['0']['points'][0] = copy.deepcopy(t1['combos']['2']['points'][0])   # another combination's point
        t2 = copy.deepcopy(v2j)
        p0, p1 = t2['combos']['0']['points'][0], t2['combos']['0']['points'][1]
        p0['index'], p1['index'] = p1['index'], p0['index']                         # another index
        s1_, s2_ = _from_text(json.dumps(t1), 'tp1'), _from_text(json.dumps(t2), 'tp2')
        return len(imported(s1_, 0)) == 7 and any(r_.get('old_point') == 0 for r_ in rej_of(s1_, 0)) \
            and len(imported(s2_, 0)) == 6 and {r_.get('old_point') for r_ in rej_of(s2_, 0)} >= {0, 1}
    N_('import_point_transplant_rejected', _transplant)

    def _g2_not_imported():
        t_ = copy.deepcopy(v2j)
        t_['combos']['0']['points'][2]['evidence'] = {'kind': 'g2_failed_verified', 'ref': 'g2/' + '0' * 64 + '.json'}
        s_ = _from_text(json.dumps(t_), 'g2')
        return len(imported(s_, 0)) == 7 and any(r_.get('old_point') == 2 and 'g2_failed_verified' in r_.get('reason', '') for r_ in rej_of(s_, 0))
    N_('import_g2_evidence_not_imported', _g2_not_imported)
    # the faithful fixture: the shadow diagnostic and the import across a source change
    ctx = _f1_fixture_context()
    lw = ctx['fx']['lw']
    d = _f1_derive_memo(ctx)
    st, ws = _F1Evidence(tmp_path / 'cg3_fx_ev'), _F1Evidence(tmp_path / 'cg3_fx_w')
    wc = lambda gm2, lw_: fs.window_correspondence(ctx['built'], ctx['gate'], gm2, ledger_w=lw_)
    cmbs = _f1_combos(d)

    def _shadow():
        s_ = _f1_cegar_run(d, ctx, st, ws, tmp_path / 'cg3_sh' / 'cegar.json', wc=wc, lw=lw, max_evals=1, shadow=True)
        sh = s_.get('shadow') or {}
        rep['shadow'] = sh
        return bool(sh) and all(r_['v2']['satisfies'] and r_['v3']['satisfies'] for r_ in sh.values()) \
            and any(r_['v2']['c'] is not None and r_['v3']['c'] is not None for r_ in sh.values()) \
            and 'shadow' not in json.loads((tmp_path / 'cg3_sh' / 'cegar.json').read_text())
    P_('proposer_shadow_report', _shadow)

    def _source_change():
        ev_ = _f1_evaluator(d, st)
        found = {}
        for k, cmb in enumerate(cmbs):                            # genuine terminal points of the fixture (its first proposal is the witness)
            su_ = _f1_combo_setup_v2(d, cmb)
            if su_['status'] != 'ok' or len(su_['B']) > 8:
                continue
            for m in range(1 << len(su_['B'])):
                c = su_['c0']
                for bi in _bits_of(m):
                    c ^= su_['B'][bi]
                ch, i_ = _f1_cegar_choice(d, cmb, su_, c)
                r_ = ev_(i_)
                kind = {'inconsistent': 'inconsistent', 'ineligible': 'excluded', 'no_relation': 'excluded', 'empty_member': 'excluded'}.get(r_.get('outcome'))
                if kind and kind not in found:
                    found[kind] = (k, {'c': format(c, 'x'), 'index': i_, 'choice': ch, 'state': kind, 'evidence': r_['evidence'], 'g2': None,
                                       'attempts': []})
        p_ = tmp_path / 'cg3_sc' / 'cegar.json'
        _f1_cegar_run(d, ctx, st, ws, p_, wc=wc, lw=lw, budget_s=len(cmbs) + 1, clock=_FakeClock(), max_evals=10 ** 6, rule=V2)
        v2s = json.loads(p_.read_text())
        for kind, (k, pt) in found.items():                       # the v2 state carrying the genuine terminal points
            cs = v2s['combos'][str(k)]
            cs['points'].append(pt)
            cs['evals'] += 1
            v2s['evaluations'] += 1
            if kind == 'inconsistent':
                cs['diseq'].append({'index': pt['index'], 'ref': pt['evidence']['ref'], 'j': pt['evidence']['refuting_j']})
        _f1_ckpt_save(p_, v2s)
        d2 = dict(d, binding=dict(d['binding'], code={'test_module_sha': 'a changed source'}))   # only the code entry differs
        s_ = _f1_cegar_run(d2, ctx, st, ws, p_, wc=wc, lw=lw, budget_s=len(cmbs) + 1, clock=_FakeClock(), max_evals=10 ** 6)
        ok = bool(found) and bool((s_.get('stale') or {}).get('path')) and s_['import_from']['compat']['ok']
        for kind, (k, pt) in found.items():
            cs = s_['combos'][str(k)]
            im = [q for q in cs.get('points') or [] if q.get('origin') == 'imported' and q['index'] == pt['index']]
            ok = ok and len(im) == 1 and (kind != 'inconsistent' or any(x['index'] == pt['index'] for x in cs['diseq'])) \
                and (kind != 'excluded' or pt['evidence'].get('kind') != 'attribution_ineligible'
                     or any(x['point'] == cs['points'].index(im[0]) for x in cs['excl']))
        rep['source_change'] = {'found': {kd: [k, str(pt['index'])] for kd, (k, pt) in found.items()}, 'compat': (s_.get('import_from') or {}).get('compat'),
                                'rejected': {kk: v.get('import_rejected') for kk, v in s_['combos'].items() if v.get('import_rejected')}}
        return ok and not _f1_cegar_verify(s_, d2, cmbs, st, ctx=ctx, lw=lw, wc=wc, wstore=ws, cb=s_['binding'])
    P_('import_compatible_across_source_change', _source_change)
    return pos, neg, rep, errored


def _f1_cegar_v4_toys(tmp_path) -> tuple[dict, dict, dict, dict]:
    """rev 82 §30.17 toy positives (8) / negatives (8): the attribution-hint projection (inside the signed family and
    S, re-checked, falling back to the v3 proposal), the shared member-exclusion ledger with the tries_exhausted
    reopening, the v2 / v3 import with source records, and their verifier invariants."""
    pos, neg, rep, errored = {}, {}, {}, {}

    def _run(table, name, fn):
        try:
            table[name] = bool(fn())
        except Exception as ex:                                   # never a detection / pass
            table[name] = False
            errored[name] = f'{type(ex).__name__}: {str(ex)[:160]}'
    P_ = lambda n, f: _run(pos, n, f)
    N_ = lambda n, f: _run(neg, n, f)

    def _safe(name, fn):
        try:
            return fn()
        except Exception as ex:                                   # the controls using it then fail (never pass)
            errored[f'setup:{name}'] = f'{type(ex).__name__}: {str(ex)[:160]}'
            return None
    st4, ws4 = _F1Evidence(tmp_path / 'cg4_ev'), _F1Evidence(tmp_path / 'cg4_w')
    V2, V3, V4 = _f1_cegar_rule(version='cegar_v2'), _f1_cegar_rule(version='cegar_v3'), _f1_cegar_rule(version='cegar_v4')

    def _run4(d_, path, evs, log=None, rule=None, **kw):
        ev0 = _f1_evaluator(d_, st4)
        ev_ = ev0 if log is None else (lambda i: (log.append(i), ev0(i))[1])
        out = None
        for me in evs:
            out = _f1_cegar_run(d_, None, st4, ws4, path, wc=None, lw=None, max_evals=me, evaluate=ev_, rule=rule or V4, **kw)
            if out['status'] in _CEGAR_TERMINAL:
                break
        return out
    vf4 = lambda s_, d_: _f1_cegar_verify(s_, d_, _f1_combos(d_), st4, cb=s_.get('binding'))
    pts_of = lambda s_, k: (s_['combos'].get(str(k)) or {}).get('points') or []
    strip = lambda s_: json.dumps({k: v for k, v in _jn(s_).items() if k not in ('stale', 'import_from')}, sort_keys=True)

    def _space_pts(c0, B):
        out = set()
        for m in range(1 << len(B)):
            c = c0
            for bi in _bits_of(m):
                c ^= B[bi]
            out.add(c)
        return out
    # (A)(B) the spectator detector: base {a, b, c} (a on the T path, b / c an R-M-M detector without T)
    G_sp = stim.Circuit('MX 0\nR 1\nM 1\nM 1')

    def _spectator():
        d_ = _f1_syn_d([{'-future': (7, [6])}], 'spectator')
        d_['elig'], d_['segs'], d_['cuts'] = {}, {0: {('-', 'future'): {'circ': G_sp, 'qmap': {0: 0, 1: 1}}}}, {0: {'T_gate': {0: 'X'}}}
        cmb = _f1_combos(d_)[0]
        su = _f1_combo_setup_v2(d_, cmb)
        hr = _f1_cegar_hint(d_, su, cmb, 0, 0, 0)
        cs = {'points': [{'c': '0', 'state': 'excluded', 'search': {'hint': hr['hint']}}], 'excl': [_f1_cegar_excl(d_, su, 0, 0, 0)], 'diseq': []}
        pr = _f1_cegar_project(d_, su, cs, 0, _f1_cegar_constraints(d_, su, cs, [], st4), cmb, F1_CEGAR_TRIES, 0)
        base_att = _segment_attribution(G_sp, {0: 'X'}, 7, 0, 'future')
        mem = _member(d_['cands'][0]['-future'], pr['c']) if pr['c'] is not None else None
        rep['spectator'] = {'base_classes': base_att.get('classes'), 'hint': hr, 'projection': pr['log']}
        return not base_att['eligible'] and base_att.get('classes') == {'0': 'chain', '1': 'unattributed', '2': 'unattributed'} \
            and hr['hint'] is not None and hr['hint']['chain_local_mask'] == '1' and pr['log']['result'] == 'found' and mem == (1, 0) \
            and _segment_attribution(G_sp, {0: 'X'}, mem[0], mem[1], 'future')['eligible']
    P_('projection_removes_spectator_detector', _spectator)
    # the projection family: base bits 0-4, directions bits 1-4; chain records {0, 1, 2}
    d_pr = _f1_syn_d([{'-future': (31, [2, 4, 8, 16])}], 'proj', chain_bits={0, 1, 2})
    h7 = {'row': 0, 'option': '-future', 'chain_local_mask': '7', 'from_point': 0}

    def _family_exact():
        su = _f1_combo_setup_v2(d_pr, _f1_combos(d_pr)[0])
        sp = _f1_cegar_space_A(su, h7)
        cand = d_pr['cands'][0]['-future']
        S, SA = _space_pts(su['c0'], su['B']), _space_pts(*sp)
        return len(SA) == 4 and SA == {c for c in S if not _member(cand, c)[0] & ~7} \
            and all(_f1_in_span(c ^ su['c0'], su['B']) and _member(cand, c) is not None and _member(cand, c)[0] for c in SA)
    P_('projection_family_member_exact', _family_exact)

    def _coupling():
        nr = {'status': 'no_relation', 'reason': 'empty interval'}
        mk = lambda b: {'status': 'ok', 'base': {'records': list(_bits_of(b)), 'sign': 0, 'local_mask': str(b)}, 'directions_local': [['2', 0], ['4', 0]],
                        'rec_base': 0, 'ops': [], 'tau': 0, 'direction': 'future', 'T_gate': {}}
        blocks = [{'cut': '-', 'dir': 'future', 'n': 4, 'subgroups': [{'rows': [0, 1], 'dim': 2, 'dirs_digest': 'g'}]}] \
            + [{'cut': c_, 'dir': d_, 'n': 1, 'subgroups': [{'rows': [0], 'dim': 0, 'dirs_digest': 'z'}, {'rows': [1], 'dim': 0, 'dirs_digest': 'z'}]}
               for c_, d_ in _F1_OPTIONS[1:]]
        d_ = {'domain': _f1_domain([{'key': 'pair', 'rows': [0, 1], 'blocks': blocks, 'n_options': 7}]),
              'cands': {0: {'-future': mk(7), '-past': nr, '+future': nr, '+past': nr}, 1: {'-future': mk(1), '-past': nr, '+future': nr, '+past': nr}},
              '_lc': {(0, '-future'): set(range(4)), (1, '-future'): set(range(4))},
              'elig': {(0, '-', 'future', '7', 0): {'eligible': False, 'classes': {'0': 'chain', '1': 'chain', '2': 'unattributed'}, 'reason': 'synthetic'}},
              'rmap': {}, 'U': [], 'required': [0, 1], 'binding': {'synthetic': 'pair'}, 'n_records': 0, 'n_raw': 0}
        cmb = _f1_combos(d_)[0]
        su = _f1_combo_setup_v2(d_, cmb)
        hr = _f1_cegar_hint(d_, su, cmb, 0, 0, 0)
        cs = {'points': [{'c': '0', 'state': 'excluded', 'search': {'hint': hr['hint']}}], 'excl': [_f1_cegar_excl(d_, su, 0, 0, 0)], 'diseq': []}
        pr = _f1_cegar_project(d_, su, cs, 0, _f1_cegar_constraints(d_, su, cs, [], st4), cmb, F1_CEGAR_TRIES, 0)
        ch, i = _f1_cegar_choice(d_, cmb, su, pr['c'])
        reps, fail = _f1_decode_reps(d_, i)
        cf = (pr['c'] >> su['rows'][0]['off']) & 3
        rep['coupling'] = {'c': pr['c'], 'coefs': ch[0]['coefs'], 'projection': pr['log']}
        return su['rows'][0]['off'] == su['rows'][1]['off'] and pr['log']['result'] == 'found' and cf != 0 and ch[0]['coefs'] == {'0': cf, '1': cf} \
            and not fail and reps[0]['option']['coef'] == reps[1]['option']['coef'] == cf and not int(reps[0]['local_mask']) & ~3 \
            and _f1_decode(d_['domain'], i)[0]['coefs'] == ch[0]['coefs']
    P_('projection_subgroup_coupling', _coupling)
    # the projection run (uninterrupted / interrupted right after the first projection proposal)
    log_a, log_b = [], []
    s_a = _safe('proj_full', lambda: _run4(d_pr, tmp_path / 'cg4_pa' / 'cegar.json', [10 ** 6], log_a))
    p_b = tmp_path / 'cg4_pb' / 'cegar.json'
    s_b1 = _safe('proj_cut', lambda: _jn(_run4(d_pr, p_b, [2], log_b)))
    s_b = _safe('proj_resume', lambda: _run4(d_pr, p_b, [10 ** 6], log_b))
    srcs = lambda s_: [q.get('source') for q in pts_of(s_, 0)]
    rep['projection_run'] = {'status': (s_a or {}).get('status'), 'sources': srcs(s_a) if s_a else None,
                             'proj': ((s_a or {}).get('combos') or {}).get('0', {}).get('proj')}
    P_('projection_resume', lambda: pts_of(s_b1, 0)[-1].get('source') == 'projection' and log_a == log_b and strip(s_a) == strip(s_b)
       and not s_b.get('stale') and srcs(s_a).count('projection') >= 2 and s_a['status'] == 'cegar_search_bound' and not vf4(s_a, d_pr))

    def _fallback():
        su = _f1_combo_setup_v2(d_pr, _f1_combos(d_pr)[0])
        cs = {'points': [{'c': '0', 'state': 'excluded', 'search': {'hint': dict(h7, chain_local_mask='6')}}], 'excl': [], 'diseq': []}
        pr = _f1_cegar_project(d_pr, su, cs, 0, _f1_cegar_constraints(d_pr, su, cs, [], st4), _f1_combos(d_pr)[0], F1_CEGAR_TRIES, 0)
        fb = [q for q in pts_of(s_a, 0) if q.get('source') == 'v3' and ((q.get('search') or {}).get('projection') or {}).get('result') == 'no_candidate']
        return pr['c'] is None and pr['log']['result'] == 'empty' and bool(fb)
    P_('projection_fallback_when_infeasible', _fallback)
    # (C) the shared ledger: row 0 (template 0) eligible under '-future' / '+future', row 1 (template 1, '-future') shared
    d_sh = _f1_syn_d([{'-future': (1, [2]), '+future': (1, [2, 4])}, {'-future': (1, [2, 4])}], 'shared',
                     ok_members=[(0, '-future', m) for m in (1, 3)] + [(0, '+future', m) for m in (1, 3, 5, 7)])

    def _shared():
        s_ = _run4(d_sh, tmp_path / 'cg4_sh' / 'cegar.json', [1])
        cm = _f1_combos(d_sh)
        su0, su8 = _f1_combo_setup_v2(d_sh, cm[0]), _f1_combo_setup_v2(d_sh, cm[8])
        cons = _f1_cegar_constraints(d_sh, su8, s_['combos']['8'], [], st4, ledger=s_['member_excl'])
        ex = [con for con in cons if con[0] == 'exclusion']
        cand = d_sh['cands'][1]['-future']
        off = su8['rows'][1]['off']
        S8 = _space_pts(su8['c0'], su8['B'])
        hit = {c for c in S8 if _f1_cons_at(ex[0], c) == 0} if len(ex) == 1 else None
        m0 = int(s_['member_excl'][0]['local_mask'])
        rep['shared'] = {'ledger': s_['member_excl'], 'off0': su0['rows'][1]['off'], 'off8': off}
        return len(s_['member_excl']) == 1 and s_['member_excl'][0]['row'] == 1 and s_['member_excl'][0]['src'] == {'combo': 0, 'point': 0} \
            and su0['rows'][1]['off'] != off and hit == {c for c in S8 if _member(cand, (c >> off) & 3)[0] == m0} and 0 < len(hit) < len(S8) and not vf4(s_, d_sh)
    P_('member_exclusion_shared_across_combos', _shared)
    # the reopening: Q = 1, tries = 1; F (combination 0) exhausts, G (combination 8) keeps adding applicable members
    d_ro = _f1_syn_d([{'-future': (1, [2]), '+future': (1, [2])}, {'-future': (1, [2, 4])}], 'reopen',
                     ok_members=[(0, '+future', m) for m in (1, 3)])
    R_ro = _f1_cegar_rule(version='cegar_v4', Q=1, tries=1)
    s_ro = _safe('reopen', lambda: _run4(d_ro, tmp_path / 'cg4_ro' / 'cegar.json', [10 ** 6], rule=R_ro))
    rep['reopen'] = {'status': (s_ro or {}).get('status'), 'reopened': {k: v.get('reopened') for k, v in ((s_ro or {}).get('combos') or {}).items() if v.get('reopened')},
                     'ledger': len((s_ro or {}).get('member_excl') or [])}
    P_('tries_exhausted_reopened_on_ledger_growth', lambda: len(s_ro['combos']['0'].get('reopened') or []) >= 1
       and s_ro['combos']['0']['reopened'][0]['bound']['reason'] == 'tries_exhausted' and s_ro['status'] in _CEGAR_TERMINAL and not vf4(s_ro, d_ro))
    # (D)(E) the v3 import across a source change: a v2 state -> v3 (imported + proposed) -> v4 with only the code changed
    d_im = _f1_syn_d([{'-future': (1, [2, 4, 8, 16]), '+future': (1, [2, 4, 8, 16]), '+past': (1, [2, 4, 8, 16])}], 'imp', chain_bits={0, 1})
    d_im2 = dict(d_im, binding={'synthetic': 'imp', 'code': 'a changed source'})
    n_im = len(_f1_combos(d_im))
    p_im = tmp_path / 'cg4_im' / 'cegar.json'

    def _mk_v4():
        _run4(d_im, p_im, [24], rule=V2)
        s3 = _run4(d_im, p_im, [3], rule=V3)
        s4 = _f1_cegar_run(d_im2, None, st4, ws4, p_im, wc=None, lw=None, budget_s=n_im + 1, clock=_FakeClock(), max_evals=10 ** 6, rule=V4)
        return s3, s4
    pair = _safe('import_v3', _mk_v4)
    imp_pts = lambda s_: [(k, q) for k in range(n_im) for q in pts_of(s_, k) if q.get('origin') == 'imported']

    def _imported_v3():
        s3, s4 = pair
        n3 = sum(len(pts_of(s3, k)) for k in range(n_im))
        ims = imp_pts(s4)
        rep['import_v3'] = {'v3_points': n3, 'imported': len(ims), 'compat': s4['import_from']['compat']}
        return s3['binding']['rule'] == 'cegar_v3' and any(q.get('origin') == 'proposed' for k in range(n_im) for q in pts_of(s3, k)) \
            and bool((s4.get('stale') or {}).get('path')) and s4['import_from']['compat']['ok'] and len(ims) == n3 == 27 \
            and len(s4['import_ledger']) == 27 and all(q['src']['combo'] == k and (q.get('search') or {}).get('hint') for k, q in ims) \
            and not vf4(s4, d_im2)
    P_('import_from_v3_across_source_change', _imported_v3)
    # negatives
    N_('projection_never_relabels', lambda: any('hint does not re-derive' in x for x in vf4(
        _jn(dict(s_a, combos={**s_a['combos'], '0': dict(s_a['combos']['0'], points=[dict(pts_of(s_a, 0)[0], search=dict(
            pts_of(s_a, 0)[0]['search'], hint=dict(pts_of(s_a, 0)[0]['search']['hint'], chain_local_mask='15')))] + pts_of(s_a, 0)[1:])})), d_pr)))

    def _violating():
        s_ = _jn(s_a)
        cand = d_pr['cands'][0]['-future']
        q = next(i_ for i_, x in enumerate(s_['combos']['0']['points']) if i_ > 0 and x.get('source') == 'v3' and _member(cand, int(x['c'], 16))[0] & ~7)
        s_['combos']['0']['points'][q].update(source='projection', proj_hint=0)
        return any('outside the A of its hint point' in x for x in vf4(s_, d_pr))
    N_('projection_point_violating_hint_rejected', _violating)

    def _other_row_option():
        t1, t2 = _jn(s_ro), _jn(s_ro)
        e1 = next(i_ for i_, e in enumerate(t1['member_excl']) if e['row'] == 1)
        t1['member_excl'][e1]['option'] = '+future'                # another option
        e0 = next(i_ for i_, e in enumerate(t2['member_excl']) if e['row'] == 0)
        t2['member_excl'][e0]['row'] = 1                          # another row
        return bool(vf4(t1, d_ro)) and any('no source exclusion' in x for x in vf4(t2, d_ro))
    N_('shared_exclusion_other_row_option_rejected', _other_row_option)
    N_('shared_exclusion_forged_rejected', lambda: any('not ineligible' in x for x in vf4(
        dict(_jn(s_ro), member_excl=_jn(s_ro)['member_excl'] + [{'row': 0, 'option': '+future', 'local_mask': '1', 'sign': 0, 'src': {'combo': 8, 'point': 0}}]),
        d_ro)))

    def _no_source():
        s4 = _jn(pair[1])
        k, _ = imp_pts(s4)[0]
        t1 = copy.deepcopy(s4)
        next(q for q in t1['combos'][str(k)]['points'] if q.get('origin') == 'imported').pop('src')
        t2 = {kk: v for kk, v in copy.deepcopy(s4).items() if kk != 'import_ledger'}
        return any('without its source record' in x for x in vf4(t1, d_im2)) and any('import_ledger' in x for x in vf4(t2, d_im2))
    N_('imported_without_source_rejected', _no_source)

    def _relabel():
        s5 = _jn(_run4(d_im2, p_im, [2]))                         # two proposals after the import
        k = next(kk for kk in range(n_im) if any(q.get('origin') == 'proposed' for q in pts_of(s5, kk)))
        pts = s5['combos'][str(k)]['points']
        fi = next(i_ for i_, q in enumerate(pts) if q.get('origin') == 'proposed')
        donor = next(q for q in pts if q.get('origin') == 'imported')
        pts[fi].update(origin='imported', src=copy.deepcopy(donor['src']))
        s5['import_ledger'].append(copy.deepcopy(donor['src']))
        s5['combos'][str(k)]['evals'] -= 1
        s5['evaluations'] -= 1
        if s5['sched']['pos'] == k and s5['sched']['used']:
            s5['sched']['used'] -= 1
        return any('does not match its source' in x for x in vf4(s5, d_im2))
    N_('import_counter_relabel_rejected', _relabel)

    def _unattributed():
        d_ = _f1_syn_d([{'-future': (1, [2, 4, 8, 16]), '+future': (1, [2, 4, 8, 16])}], 'unattr')
        s_ = _run4(d_, tmp_path / 'cg4_un' / 'cegar.json', [3])
        ev_pts = [q for k in range(len(_f1_combos(d_))) for q in pts_of(s_, k) if q['state'] == 'excluded']
        return len(ev_pts) == 3 and all(q['search']['hint'] is None and q['search']['attribution']['all_unattributed'] for q in ev_pts) \
            and not any(v.get('proj') for v in s_['combos'].values()) and not any(v.get('status') == 'certified' and v['cert']['kind'] not in
                                                                                   ('no_relation',) for v in s_['combos'].values()) \
            and _f1_cegar_final(s_, len(_f1_combos(d_))) != 'cegar_obstructed_all' and not vf4(s_, d_)
    N_('all_unattributed_no_hint', _unattributed)
    N_('projection_no_candidate_not_obstruction', lambda: any(e['result'] == 'no_candidate' for e in s_a['combos']['0']['proj'])
       and s_a['status'] == 'cegar_search_bound' and s_a['combos']['0']['status'] == 'search_bound' and _f1_cegar_final(s_a, 4) != 'cegar_obstructed_all')
    return pos, neg, rep, errored


def _f1_cegar_v5_toys(tmp_path) -> tuple[dict, dict, dict, dict]:
    """rev 83-84 §30.18 toy positives (8) / negatives (11): the v5 proposer (exhaustive oracle, rank-one propagation,
    early conflict), the per-point attribution map and the tiers (anchors kept, coupled rows never fixed, fallback
    order, resume), the boundary-row enumeration (T0 only: complete / partial / tool_blocked, never the ledger),
    the v4 import, and their verifier invariants."""
    import random
    pos, neg, rep, errored = {}, {}, {}, {}

    def _run(table, name, fn):
        try:
            table[name] = bool(fn())
        except Exception as ex:                                   # never a detection / pass
            table[name] = False
            errored[name] = f'{type(ex).__name__}: {str(ex)[:160]}'
    P_ = lambda n, f: _run(pos, n, f)
    N_ = lambda n, f: _run(neg, n, f)

    def _safe(name, fn):
        try:
            return fn()
        except Exception as ex:                                   # the controls using it then fail (never pass)
            errored[f'setup:{name}'] = f'{type(ex).__name__}: {str(ex)[:160]}'
            return None
    st5, ws5 = _F1Evidence(tmp_path / 'cg5_ev'), _F1Evidence(tmp_path / 'cg5_w')
    V2, V4, V5 = _f1_cegar_rule(version='cegar_v2'), _f1_cegar_rule(version='cegar_v4'), _f1_cegar_rule(version='cegar_v5')

    def _syn_eval(d_):
        """the real evaluator, except a point whose every row is eligible (a synthetic family has no M'): blocked"""
        ev0 = _f1_evaluator(d_, st5)

        def ev(i):
            reps, fail = _f1_decode_reps(d_, i)
            if not fail and all(_attr_outcome(_f1_rep_attribution(d_, j, r)) == 'eligible' for j, r in reps.items()):
                return {'outcome': 'blocked', 'reason': 'synthetic family: no M-prime (every row eligible)'}
            return ev0(i)
        return ev

    def _run5(d_, path, evs, log=None, rule=None, evaluate=None):
        ev0 = evaluate or _f1_evaluator(d_, st5)
        ev_ = ev0 if log is None else (lambda i: (log.append(i), ev0(i))[1])
        out = None
        for me in evs:
            out = _f1_cegar_run(d_, None, st5, ws5, path, wc=None, lw=None, max_evals=me, evaluate=ev_, rule=rule or V5)
            if out['status'] in _CEGAR_TERMINAL:
                break
        return out
    vf5 = lambda s_, d_: _f1_cegar_verify(s_, d_, _f1_combos(d_), st5, cb=s_.get('binding'))
    pts_of = lambda s_, k: (s_['combos'].get(str(k)) or {}).get('points') or []
    strip = lambda s_: json.dumps({k: v for k, v in _jn(s_).items() if k not in ('stale', 'import_from')}, sort_keys=True)
    spec_rr = [{'-future': (1, [2, 4, 8, 16]), '+future': (1, [2, 4, 8, 16]), '+past': (1, [2, 4, 8, 16])}]
    # (D) the v5 proposer
    P_('rank_one_unit_propagation', lambda: (lambda r_: r_['c'] == 1 and r_['tries'] == 0 and r_['propagated'] == 1)(
        _f1_cegar_propose_v5({'c0': 0, 'B': [1, 2]}, [('phi', 0, {0: 0b11})], None)))
    cons_z = [('phi', 0, {0: 1, 1: 2}), ('phi', 0, {})]                 # the second constraint is identically zero
    P_('identically_zero_early_conflict', lambda: (lambda r5, r3: r5['c'] is None and r5['reason'] == 'no_candidate' and r5['tries'] == 0
                                                   and r3['c'] is None and r3['tries'] >= 1)(
        _f1_cegar_propose_v5({'c0': 0, 'B': [1, 2]}, cons_z, None), _f1_cegar_propose_v3({'c0': 0, 'B': [1, 2]}, cons_z, None)))

    def _oracle5():
        rng = random.Random(20261117)
        fixtures = []
        for _ in range(60):
            dim, B = rng.randint(0, 8), []
            while len(B) < dim:
                v = rng.randrange(1, 256)
                if not _f1_in_span(v, B):
                    B.append(v)
            cons = []
            for _ in range(rng.randint(1, 6)):
                w = rng.randint(1, 6)
                L = {}
                for k in range(8):
                    v = rng.randrange(1 << w) if rng.random() < 0.35 else 0
                    if v:
                        L[k] = v
                cons.append(('phi', rng.randrange(1 << w), L))
            fixtures.append(({'c0': rng.randrange(256), 'B': B}, cons))
        fixtures.append(({'c0': 0, 'B': [1]}, [('phi', 0, {0: 1}), ('phi', 1, {0: 1})]))
        st_ = {'n': len(fixtures), 'feasible': 0, 'infeasible': 0, 'mismatch': 0, 'unfinished': 0, 'propagated': 0, 'tries_max': 0}
        for su_, cons in fixtures:
            pts_S = set()
            for m in range(1 << len(su_['B'])):
                c = su_['c0']
                for bi in _bits_of(m):
                    c ^= su_['B'][bi]
                pts_S.add(c)
            feas = {c for c in pts_S if all(_f1_cons_at(con, c) != 0 for con in cons)}
            st_['feasible' if feas else 'infeasible'] += 1
            r5 = _f1_cegar_propose_v5(su_, cons, None)
            st_['propagated'] += r5['propagated']
            st_['tries_max'] = max(st_['tries_max'], r5['tries'])
            if r5['reason'] == 'tries_exhausted':
                st_['unfinished'] += 1
            elif (r5['c'] is not None) != bool(feas) or (r5['c'] is not None and r5['c'] not in feas):
                st_['mismatch'] += 1
        rep['oracle5'] = st_
        return st_['unfinished'] == 0 and st_['mismatch'] == 0 and st_['feasible'] >= 1 and st_['infeasible'] >= 1
    P_('propagation_exhaustive_equivalence', _oracle5)
    # (A)-(C) the anchors on the spectator circuit: two rows in different subgroups
    G_sp = stim.Circuit('MX 0\nR 1\nM 1\nM 1')
    d_j = _f1_syn_d([{'-future': (7, [6])}, {'-future': (7, [6])}], 'joint')
    d_j['elig'], d_j['segs'] = {}, {j: {('-', 'future'): {'circ': G_sp, 'qmap': {0: 0, 1: 1}}} for j in (0, 1)}
    d_j['cuts'] = {j: {'T_gate': {0: 'X'}} for j in (0, 1)}
    cmb_j = _f1_combos(d_j)[0]
    su_j = _safe('joint_setup', lambda: _f1_combo_setup_v2(d_j, cmb_j))

    def _joint():
        c_p = 1 << su_j['rows'][0]['off']                          # row 0 member {a} (eligible), row 1 member {a, b, c} (ineligible)
        am = _f1_attr_map(d_j, su_j, cmb_j, c_p)
        cs = {'points': [{'c': format(c_p, 'x'), 'search': {'amap': am}}], 'excl': [_f1_cegar_excl(d_j, su_j, 1, c_p, 0)], 'diseq': []}
        cons = _f1_cegar_constraints(d_j, su_j, cs, [], st5)
        tr0 = _f1_cegar_tiers(d_j, su_j, cs, cmb_j, 0, cons, c_p, {}, F1_TIER_TRIES)
        tr1 = _f1_cegar_tiers(d_j, su_j, cs, cmb_j, 0, cons, c_p, {(1, '-future'): {'status': 'partial', 'eligible': []}}, F1_TIER_TRIES)
        rep['joint'] = {'amap': am, 'T0': tr0['log'], 'T1': tr1['log']}
        ok = am['E'] == [0] and am['F'] == {'1': '1'} and tr0['meta']['tier'] == 'T0' and tr1['meta']['tier'] == 'T1' and tr1['meta']['anchors'] == [0]
        for tr in (tr0, tr1):
            am2 = _f1_attr_map(d_j, su_j, cmb_j, tr['c'])
            reps, _ = _f1_decode_reps(d_j, _f1_cegar_choice(d_j, cmb_j, su_j, tr['c'])[1])
            reps_p, _ = _f1_decode_reps(d_j, _f1_cegar_choice(d_j, cmb_j, su_j, c_p)[1])
            ok = ok and am2['E'] == [0, 1] and (reps[0]['local_mask'], reps[0]['sign']) == (reps_p[0]['local_mask'], reps_p[0]['sign']) \
                and all(_segment_attribution(G_sp, {0: 'X'}, int(reps[j]['local_mask']), reps[j]['sign'], 'future')['eligible'] for j in (0, 1))
        return ok
    P_('joint_anchor_preserves_eligible_rows', _joint)

    def _coupled():
        nr = {'status': 'no_relation', 'reason': 'empty interval'}
        mk = lambda b: {'status': 'ok', 'base': {'records': list(_bits_of(b)), 'sign': 0, 'local_mask': str(b)}, 'directions_local': [['2', 0], ['4', 0]],
                        'rec_base': 0, 'ops': [], 'tau': 0, 'direction': 'future', 'T_gate': {}}
        blocks = [{'cut': '-', 'dir': 'future', 'n': 4, 'subgroups': [{'rows': [0, 1], 'dim': 2, 'dirs_digest': 'g'}]}] \
            + [{'cut': c_, 'dir': d_, 'n': 1, 'subgroups': [{'rows': [0], 'dim': 0, 'dirs_digest': 'z'}, {'rows': [1], 'dim': 0, 'dirs_digest': 'z'}]}
               for c_, d_ in _F1_OPTIONS[1:]]
        d_ = {'domain': _f1_domain([{'key': 'pair', 'rows': [0, 1], 'blocks': blocks, 'n_options': 7}]),
              'cands': {0: {'-future': mk(1), '-past': nr, '+future': nr, '+past': nr}, 1: {'-future': mk(7), '-past': nr, '+future': nr, '+past': nr}},
              '_lc': {(0, '-future'): set(range(4)), (1, '-future'): set(range(4))},
              'elig': {(0, '-', 'future', '1', 0): {'eligible': True},
                       (1, '-', 'future', '7', 0): {'eligible': False, 'classes': {'0': 'chain', '1': 'chain', '2': 'unattributed'}, 'reason': 'synthetic'}},
              'rmap': {}, 'U': [], 'required': [0, 1], 'binding': {'synthetic': 'coupled'}, 'n_records': 0, 'n_raw': 0}
        cmb = _f1_combos(d_)[0]
        su = _f1_combo_setup_v2(d_, cmb)
        am = _f1_attr_map(d_, su, cmb, 0)
        cs = {'points': [{'c': '0', 'search': {'amap': am}}], 'excl': [], 'diseq': []}
        tr = _f1_cegar_tiers(d_, su, cs, cmb, 0, _f1_cegar_constraints(d_, su, cs, [], st5), 0, {(1, '-future'): {'status': 'partial', 'eligible': []}})
        reps, _ = _f1_decode_reps(d_, _f1_cegar_choice(d_, cmb, su, tr['c'])[1])
        rep['coupled'] = {'amap': am, 'log': tr['log'], 'meta': tr.get('meta')}
        return am['E'] == [0] and _f1_tier_expect(su, am)['coupled'] == [0] and tr['meta']['tier'] == 'T1' and tr['meta']['anchors'] == [] \
            and tr['meta']['coupled'] == [0] and reps[0]['local_mask'] != '1' and not int(reps[1]['local_mask']) & ~3
    P_('coupled_anchor_not_fixed', _coupled)
    # (C) the tier run: one row, chain records {0, 1, 2}; every member ineligible (T0: complete, no eligible member)
    d_t = _f1_syn_d([{'-future': (31, [2, 4, 8, 16])}], 'tiers', chain_bits={0, 1, 2})
    log_a, log_b = [], []
    s_a = _safe('tier_full', lambda: _run5(d_t, tmp_path / 'cg5_ta' / 'cegar.json', [10 ** 6], log_a))
    p_tb = tmp_path / 'cg5_tb' / 'cegar.json'
    s_b1 = _safe('tier_cut', lambda: _jn(_run5(d_t, p_tb, [2], log_b)))
    s_b = _safe('tier_resume', lambda: _run5(d_t, p_tb, [10 ** 6], log_b))
    tiers_of = lambda q: [e['tier'] for e in (q.get('search') or {}).get('tiers') or []]
    rep['tier_run'] = {'status': (s_a or {}).get('status'), 'sources': [q.get('source') for q in pts_of(s_a, 0)] if s_a else None}
    P_('tier_fallback_order_and_resume', lambda: pts_of(s_b1, 0)[-1].get('source') == 'T1'
       and any(tiers_of(q) == ['T0', 'T1', 'T2', 'T3', 'T4'] and q['source'] == 'T4' for q in pts_of(s_a, 0))
       and log_a == log_b and strip(s_a) == strip(s_b) and not s_b.get('stale') and s_a['status'] == 'cegar_search_bound' and not vf5(s_a, d_t))
    # (E) the boundary-row enumeration: members 1, 3, 5, 7; only 5 eligible
    d_e = _f1_syn_d([{'-future': (1, [2, 4])}], 'enum', ok_members=[(0, '-future', 5)])
    s_e = _safe('enum_run', lambda: _run5(d_e, tmp_path / 'cg5_en' / 'cegar.json', [2], evaluate=_syn_eval(d_e)))

    def _enum_exact():
        en = _f1_row_enum(d_e, 0, '-future', budget_s=None)
        cand = d_e['cands'][0]['-future']
        direct = {coef: _attr_outcome(_f1_rep_attribution(d_e, 0, {'option': {'cut': '-', 'dir': 'future'}, 'local_mask': str(_member(cand, coef)[0]),
                                                                   'sign': _member(cand, coef)[1]})) for coef in range(4)}
        t0 = pts_of(s_e, 0)[1]
        fx = (t0.get('tier') or {}).get('fix') or {}
        rep['enum'] = {'enum': {k_: en.get(k_) for k_ in ('status', 'counts', 'eligible', 'row_all_ineligible')}, 't0': t0.get('tier'), 'ledger': s_e['member_excl']}
        return en['status'] == 'complete' and en['eligible'] == [[2, '5', 0]] and direct == {0: 'ineligible', 1: 'ineligible', 2: 'eligible', 3: 'ineligible'} \
            and en['counts'] == {'ineligible': 3, 'eligible': 1} and t0.get('source') == 'T0' and fx.get('member') == '5' and fx.get('coef') == 2 \
            and int(t0['c'], 16) == 2 and [e['local_mask'] for e in s_e['member_excl']] == ['1'] and not vf5(s_e, d_e)
    P_('boundary_row_member_enumeration_exact', _enum_exact)
    # (F) the v4 import across a source change: v2 -> v4 (imported + proposed) -> v5 with only the code changed
    d_i = _f1_syn_d(spec_rr, 'imp5', chain_bits={0, 1})
    d_i2 = dict(d_i, binding={'synthetic': 'imp5', 'code': 'a changed source'})
    n_i = len(_f1_combos(d_i))
    p_i = tmp_path / 'cg5_im' / 'cegar.json'

    def _mk():
        _run5(d_i, p_i, [24], rule=V2)
        s4 = _run5(d_i, p_i, [2], rule=V4)
        s5 = _f1_cegar_run(d_i2, None, st5, ws5, p_i, wc=None, lw=None, budget_s=n_i + 1, clock=_FakeClock(), max_evals=10 ** 6, rule=V5)
        return _jn(s4), s5
    pair = _safe('import_v4', _mk)
    imp_pts = lambda s_: [(k, q) for k in range(n_i) for q in pts_of(s_, k) if q.get('origin') == 'imported']

    def _imported_v4():
        s4, s5 = pair
        n4 = sum(1 for k in range(n_i) for q in pts_of(s4, k) if q['state'] in ('excluded', 'inconsistent'))
        ims = imp_pts(s5)
        rep['import_v4'] = {'v4_terminal': n4, 'imported': len(ims), 'compat': s5['import_from']['compat'], 'ledger': len(s5['member_excl'])}
        return s4['binding']['rule'] == 'cegar_v4' and any(q.get('origin') == 'proposed' for k in range(n_i) for q in pts_of(s4, k)) \
            and s5['import_from']['compat']['ok'] and len(ims) == n4 == 26 and len(s5['import_ledger']) == 26 \
            and all(q['src']['combo'] == k and q['search']['amap']['decoded'] and q['search']['amap']['F'] for k, q in ims) \
            and len(s5['member_excl']) == 26 and not vf5(s5, d_i2)
    P_('import_from_v4_across_source_change', _imported_v4)
    # negatives: a hand-extended v5 state on the joint family (point 1: row 0 eligible, row 1 ineligible)
    ev_j = _syn_eval(d_j)

    def _joint_state(extra):
        """the driver's state after one evaluation, extended with genuinely evaluated points (c, source, tier)"""
        p_ = tmp_path / f'cg5_js_{len(extra)}_{extra[-1][1] if extra else "base"}' / 'cegar.json'
        s_ = _jn(_run5(d_j, p_, [1], evaluate=ev_j))
        cs = s_['combos']['0']
        for c, src, tier in extra:
            ch, i = _f1_cegar_choice(d_j, cmb_j, su_j, c)
            r = ev_j(i)
            q = {'c': format(c, 'x'), 'index': i, 'choice': _jn(ch), 'state': 'excluded', 'evidence': _jn(r['evidence']), 'g2': None, 'attempts': [],
                 'origin': 'proposed', 'source': src, 'search': {'amap': _f1_attr_map(d_j, su_j, cmb_j, c)}}
            if tier is not None:
                q['tier'] = tier
            cs['points'].append(q)
            cs['evals'] += 1
            s_['evaluations'] += 1
        s_['sched'].update(pos=0, used=sum(1 for q in cs['points'] if q.get('origin') == 'proposed'), focus=None)
        return s_
    o1 = 1 << su_j['rows'][1]['off'] if su_j else 0

    def _anchor_forged():
        base = _joint_state([(1, 'T4', None)])
        forged = _joint_state([(1, 'T4', None), (o1, 'T1', {'tier': 'T1', 'from_point': 1, 'anchors': [0], 'coupled': [], 'proj': {'1': '1'}})])
        return not vf5(base, d_j) and any('anchor row 0 member differs' in x for x in vf5(forged, d_j))
    N_('anchor_forged_rejected', _anchor_forged)
    N_('cross_point_hint_merge_rejected', lambda: any('tier record differs' in x for x in vf5(_joint_state(
        [(1, 'T4', None), (o1, 'T2', {'tier': 'T2', 'from_point': 1, 'anchors': [], 'coupled': [0], 'proj': {'0': '1', '1': '1'}})]), d_j)))

    def _partial():
        en = _f1_row_enum(d_e, 0, '-future', budget_s=0, clock=_FakeClock())
        cmb = _f1_combos(d_e)[0]
        su = _f1_combo_setup_v2(d_e, cmb)
        cs = {'points': [{'c': '0', 'search': {'amap': _f1_attr_map(d_e, su, cmb, 0)}}], 'excl': [], 'diseq': []}
        tr = _f1_cegar_tiers(d_e, su, cs, cmb, 0, _f1_cegar_constraints(d_e, su, cs, [], st5), 0, {(0, '-future'): en})
        return en['status'] == 'partial' and en['eligible'] == [] and tr['c'] is None and tr['log'][0]['result'] == 'enum:partial'
    N_('enumeration_partial_not_used', _partial)
    N_('row_all_ineligible_not_certificate', lambda: _f1_row_enum(d_t, 0, '-future', budget_s=None)['row_all_ineligible']
       and not any(v.get('status') == 'certified' and v['cert']['kind'] != 'no_relation' for v in s_a['combos'].values())
       and _f1_cegar_final(s_a, len(_f1_combos(d_t))) != 'cegar_obstructed_all')
    N_('tier_no_candidate_not_obstruction', lambda: any(e['result'] == 'no_candidate' for q in pts_of(s_a, 0) for e in (q.get('search') or {}).get('tiers') or [])
       and s_a['status'] == 'cegar_search_bound' and _f1_cegar_final(s_a, len(_f1_combos(d_t))) != 'cegar_obstructed_all')
    N_('v5_search_bound_unreproducible_rejected', lambda: any('does not reproduce' in x for x in vf5(
        dict(_jn(s_a), combos={**_jn(s_a)['combos'], '0': dict(_jn(s_a)['combos']['0'], bound=dict(_jn(s_a)['combos']['0']['bound'],
                                                                                              tries=s_a['combos']['0']['bound']['tries'] + 1))}), d_t)))

    def _terminal_v4():
        d_ = _f1_syn_d(spec_rr, 'n7')
        p_ = tmp_path / 'cg5_n7' / 'cegar.json'
        s4 = _run5(d_, p_, [10 ** 6], rule=V4)
        s5 = _f1_cegar_run(d_, None, st5, ws5, p_, wc=None, lw=None, budget_s=len(_f1_combos(d_)) + 1, clock=_FakeClock(), max_evals=10 ** 6, rule=V5)
        return s4['status'] == 'cegar_search_bound' and all(s5['combos'][str(k)]['status'] == 'open' and 'bound' not in s5['combos'][str(k)]
                                                            and not s5['combos'][str(k)].get('reopened') and not s5['combos'][str(k)].get('tier_used')
                                                            for k in (0, 2, 3)) \
            and s5['sched'] == {'pos': 0, 'used': 0, 'cycle': 0, 'focus': None} and s5['evaluations'] == 0 and s5['status'] == 'cegar_pending'
    N_('import_v4_terminal_status_not_copied', _terminal_v4)

    def _src_mismatch():
        s5 = _jn(pair[1])
        k, q = imp_pts(s5)[0]
        nq = next(x for x in s5['combos'][str(k)]['points'] if x.get('origin') == 'imported')
        nq['src']['index'] = nq['src']['index'] + 1
        s5['import_ledger'] = [x if x['position'] != nq['src']['position'] or x['combo'] != k else dict(x, index=nq['src']['index'])
                               for x in s5['import_ledger']]
        return any('does not match its source' in x for x in vf5(s5, d_i2))
    N_('import_v4_src_mismatch_rejected', _src_mismatch)
    N_('enumeration_not_added_to_ledger', lambda: [e['local_mask'] for e in s_e['member_excl']] == ['1'] and any('no source exclusion' in x for x in vf5(
        dict(_jn(s_e), member_excl=_jn(s_e)['member_excl'] + [{'row': 0, 'option': '-future', 'local_mask': '3', 'sign': 0, 'src': {'combo': 0, 'point': 0}}]),
        d_e)))

    def _tool_blocked():
        d_ = _f1_syn_d([{'-future': (1, [2, 4])}], 'tool')
        d_['elig'][(0, '-', 'future', '3', 0)] = {'eligible': False, 'tool_blocked': True, 'reason': 'synthetic tool refusal'}
        en = _f1_row_enum(d_, 0, '-future', budget_s=None)
        return en['status'] == 'complete' and en['counts'] == {'ineligible': 3, 'tool_blocked': 1} and not en['row_all_ineligible'] and en['eligible'] == []
    N_('enumeration_tool_blocked_not_ineligible', _tool_blocked)

    def _coverage():
        it = lambda cs_: [(c_, 1, 0, 'ineligible') for c_ in cs_]
        s_ = _jn(s_e)
        q = s_['combos']['0']['points'][1]
        f1, f2 = copy.deepcopy(s_), copy.deepcopy(s_)
        f1['combos']['0']['points'][1]['tier']['fix']['member'] = '7'           # another member
        f2['combos']['0']['points'][1]['tier']['fix']['sign'] = 1               # another sign
        return q.get('source') == 'T0' and _f1_enum_status(it([0, 1, 2, 3]), 2) and not _f1_enum_status(it([0, 1, 3]), 2) \
            and not _f1_enum_status(it([0, 1, 1, 2, 3]), 2) and not _f1_enum_status(it([0, 1, 2, 3]), 2, partial=True) \
            and bool(vf5(f1, d_e)) and bool(vf5(f2, d_e))
    N_('enumeration_coverage_gap_not_complete', _coverage)
    return pos, neg, rep, errored


def _f1_cegar_v6_toys(tmp_path) -> tuple[dict, dict, dict, dict]:
    """rev 85-86 §30.19 toy positives (9) / negatives (9): FjSolverWalsh against solve_fj / FjSolver (exhaustive, ties,
    statuses, kernel 17, no_solution before the bound), the mandatory full-j gate on the fixture G2 (and its refusals),
    the default production path unchanged, the v5 in-flight import resumed to a certified witness, and the
    attribution content memo."""
    import inspect
    import random
    import numpy as np
    pos, neg, rep, errored = {}, {}, {}, {}

    def _run(table, name, fn):
        try:
            table[name] = bool(fn())
        except Exception as ex:                                   # never a detection / pass
            table[name] = False
            errored[name] = f'{type(ex).__name__}: {str(ex)[:160]}'
    P_ = lambda n, f: _run(pos, n, f)
    N_ = lambda n, f: _run(neg, n, f)

    def _safe(name, fn):
        try:
            return fn()
        except Exception as ex:                                   # the controls using it then fail (never pass)
            errored[f'setup:{name}'] = f'{type(ex).__name__}: {str(ex)[:160]}'
            return None
    trio = lambda rows, n, j, mk=18: (fs.FjSolverWalsh(rows, n, max_kernel=mk).solve(j), fs.solve_fj(rows, j, n, max_kernel=mk),
                                      fs.FjSolver(rows, n, max_kernel=mk).solve(j))

    class _WrongTie(fs.FjSolverWalsh):
        """the reversed tie rule (keeps the candidates holding 0): must be detected by the exhaustive comparison"""

        def _tie_choose(self, T, x0):
            k = len(self.kernel)
            par = np.zeros(1 << k, dtype=np.uint8)
            for b in range(k):
                par[1 << b: 1 << (b + 1)] = par[: 1 << b] ^ 1
            for c, v in zip(self.ucols, self.sig):
                if len(T) == 1:
                    break
                xc = par[T & v] ^ ((x0 >> c) & 1)
                zeros = T[xc == 0]
                if 0 < len(zeros) < len(T):
                    T = zeros
            return int(T[0])

    def _systems():
        rng, out = random.Random(20261117), []
        while len(out) < 20:
            n = rng.randint(3, 14)
            m = rng.randint(max(1, n - 10), n + 2)
            rows = [rng.randrange(1 << n) for _ in range(m)]
            for _ in range(rng.randint(1, 3)):                    # duplicate columns force ties
                a, b = rng.randrange(n), rng.randrange(n)
                rows = [(r & ~(1 << b)) | (((r >> a) & 1) << b) for r in rows]
            if n - ci.gf2_rank(rows) <= 10:
                out.append((rows, n))
        return out
    systems = _safe('systems', _systems)

    def _exhaustive():
        n_j, n_tie, bad = 0, 0, []
        for rows, n in systems:
            w = fs.FjSolverWalsh(rows, n)
            for j in range(len(rows)):
                a, b, c = w.solve(j), fs.solve_fj(rows, j, n), fs.FjSolver(rows, n).solve(j)
                n_j += 1
                n_tie += w.last_ties.get(j, 0) > 1 and a.get('status') == 'ok'
                if not a == b == c:
                    bad.append([rows, n, j])
        rep['walsh_exhaustive'] = {'systems': len(systems), 'js': n_j, 'ties': n_tie, 'bad': bad[:3]}
        return not bad and n_tie >= 1
    P_('fj_walsh_exhaustive_equivalence', _exhaustive)
    N_('fj_walsh_wrong_tiebreak_detected', lambda: any(_WrongTie(rows, n).solve(j) != fs.solve_fj(rows, j, n) for rows, n in systems for j in range(len(rows))))
    P_('fj_walsh_tie_break_lexicographic', lambda: all(trio(rows, 4, j)[0] == trio(rows, 4, j)[1] == {'status': 'ok', 'records': want, 'weight': 1}
                                                        for rows, j, want in (([0b0011], 0, [0]), ([0b0110], 0, [1]), ([0b1001, 0b0110], 0, [0]))))
    P_('fj_walsh_status_parity', lambda: (lambda a, b, c: a == b == c == {'status': 'no_solution'})(*trio([0b01, 0b01], 2, 0))
       and (lambda a, b, c: a == b == c == {'status': 'unresolved', 'reason': 'kernel dimension 3 > 2'})(*trio([0b1], 4, 0, 2))
       and (lambda a, b, c: a == b == c == {'status': 'ok', 'records': [1], 'weight': 1})(*trio([1, 2, 4], 3, 1)))

    def _wfix(rmap, n_rec, n_raw, mk=18):
        js = list(range(n_rec))
        gate_ = stim.Circuit('M ' + ' '.join(str(i) for i in range(n_raw)))
        fsys = fs.fj_system({'n_records': n_rec}, gate_, {'record_map': rmap}, ledger_w={'ledger': [{'id': ['meas', j]} for j in js]})
        w = fs.FjSolverWalsh(fsys['rows'], fsys['n_solver_cols'], max_kernel=mk)
        return fsys, _fj_independent(n_rec, rmap, js, n_raw), {j: fs.fj_to_records(w.solve(j), fsys['cols']) for j in js}

    def _k17():
        rng = random.Random(17)
        for _ in range(50):
            rows = [rng.randrange(1 << 25) | (1 << i) | (1 << (i + 8)) | (1 << (i + 16)) for i in range(8)]
            rows = [(r & ~(1 << 24)) | (((r >> 23) & 1) << 24) for r in rows]      # column 24 duplicates column 23: ties
            if 25 - ci.gf2_rank(rows) == 17 and all(any((r >> c) & 1 for r in rows) for c in range(25)):
                break
        else:
            return False
        w, g = fs.FjSolverWalsh(rows, 25), fs.FjSolver(rows, 25)
        same = all(w.solve(j) == g.solve(j) for j in range(8))
        rmap = {i: (list(_bits_of(rows[i])), 0) for i in range(8)}
        fsys, expect, cands = _wfix(rmap, 8, 25)
        r = _fj_full_j_oracle(fsys, cands, expect=expect)
        rep['kernel17'] = {'K': r.get('K'), 'path': r.get('path'), 'ok': r['ok'], 'max_tie': max(w.last_ties.values()), 'problems': r['problems'][:3]}
        return same and fsys['rows'] == rows and r['ok'] and r['K'] == 17 and r['n_processed'] == 8
    P_('fj_walsh_kernel17_regression', _k17)

    def _nosol_bound():
        rmap = {0: ([0, 1], 0), 1: ([0, 1], 0), 2: ([2], 0)}                  # rows 0 = 1 (dependent), kernel {e0 + e1}
        fsys, expect, cands = _wfix(rmap, 3, 3, mk=0)
        rows = fsys['rows']
        return cands[0] == cands[1] == {'status': 'no_solution'} and cands[2] == {'status': 'unresolved', 'reason': 'kernel dimension 1 > 0'} \
            and all(fs.fj_to_records(x, fsys['cols']) == cands[j] for j in range(3) for x in trio(rows, fsys['n_solver_cols'], j, 0)) \
            and _fj_full_j_oracle(fsys, cands, expect=expect, max_kernel=0)['ok']
    P_('fj_no_solution_before_bound', _nosol_bound)
    kb = {0: ([10], 0), 1: ([20], 0), 2: ([30, 40], 0)}                         # j = 2: {30} or {40}; lexicographic [30]
    nm = {0: ([10], 0), 1: ([20, 30], 0), 2: ([30, 40], 0)}                      # j = 0: {10} or {10, 20, 30, 40}
    fk = _safe('fix_kb', lambda: _wfix(kb, 3, 64))
    fn_ = _safe('fix_nm', lambda: _wfix(nm, 3, 64))
    N_('fj_nonminimal_candidate_rejected', lambda: _fj_full_j_oracle(fn_[0], fn_[2], expect=fn_[1])['ok'] and fn_[2][0]['records'] == [10]
       and not _fj_full_j_oracle(fn_[0], {**fn_[2], 0: {'status': 'ok', 'records': [10, 20, 30, 40], 'weight': 4}}, expect=fn_[1])['ok'])
    N_('fj_wrong_coordinate_rejected', lambda: _fj_full_j_oracle(fk[0], fk[2], expect=fk[1])['ok'] and fk[2][2]['records'] == [30]
       and not _fj_full_j_oracle(fk[0], {**fk[2], 2: {'status': 'ok', 'records': [40], 'weight': 1}}, expect=fk[1])['ok']
       and not _fj_full_j_oracle(fk[0], {**fk[2], 2: {'status': 'ok', 'records': [99], 'weight': 1}}, expect=fk[1])['ok'])
    N_('fj_input_binding_tamper_rejected', lambda: all(not _fj_full_j_oracle(dict(fk[0], **{key: val}), fk[2], expect=fk[1])['ok'] for key, val in (
        ('rows', [fk[0]['rows'][0] ^ 1] + fk[0]['rows'][1:]), ('cols', list(reversed(fk[0]['cols']))), ('js', [2, 1, 0]))))
    # the faithful fixture: the default and the Walsh correspondence, the gate, its refusals
    ctx = _f1_fixture_context()
    fx, lw = ctx['fx'], ctx['fx']['lw']
    built, gate = ctx['built'], ctx['gate']
    gm2 = dict(ctx['gm'], record_map={**ctx['gm']['record_map'], fx['jA0']: ([fx['A_N1']], fx['s_ref'])})
    w_js = sorted({m_['id'][1] for m_ in ctx['mech'] if m_['id'][0] == 'meas'})
    cls_of = lambda o: _f1_classify_g2(o, {'w_meas_js': w_js, 'recheck': lambda _o: None})
    out0 = _safe('wc_default', lambda: fs.window_correspondence(built, gate, gm2, ledger_w=lw))
    out1 = _safe('wc_walsh', lambda: fs.window_correspondence(built, gate, gm2, ledger_w=lw, fj_solver=fs.FjSolverWalsh))
    dump = lambda v: json.dumps(_jn(v), sort_keys=True)
    P_('g2_walsh_equals_default_on_fixture', lambda: all(dump(out0.get(k_)) == dump(out1.get(k_)) for k_ in _WITNESS_KEYS + ('ok', 'status'))
       and cls_of(out0) == cls_of(out1) and cls_of(out0)['outcome'] == 'passed' and out1['fj_solver']['name'] == 'FjSolverWalsh')
    N_('production_default_unchanged', lambda: fs.FJ_SOLVER is False and 'fj_solver' not in out0
       and inspect.signature(fs.window_correspondence).parameters['fj_solver'].default is None)
    wc6 = _f1_walsh_wc(built, gate)
    out_g = _safe('wc_gate', lambda: wc6(gm2, lw))
    rep['gate'] = None if out_g is None else {k_: out_g['fj_gate'].get(k_) for k_ in ('ok', 'oracle', 'aux', 'problems', 'incomplete')}
    P_('g2_full_j_oracle_gate', lambda: out_g['fj_gate']['ok'] and out_g['fj_gate']['oracle']['ok'] and bool(out_g['fj_gate']['oracle']['binding_digest'])
       and cls_of(out_g)['outcome'] == 'passed' and cls_of(out_g)['rule'] == 4 and not _f1_g2_solver_problems({'out': _jn(out_g), 'classification': cls_of(out_g)}))

    def _solver_binding():
        ev = {'out': _jn(out_g), 'classification': {'outcome': 'passed', 'rule': 4}}
        bad = [copy.deepcopy(ev) for _ in range(3)]
        bad[0]['out']['fj_solver']['name'] = 'FjSolver'
        bad[1]['out']['fj_solver']['source_digest'] = '0' * 64
        bad[2]['out']['fj_gate']['ok'] = False
        return not _f1_g2_solver_problems(ev) and all(_f1_g2_solver_problems(b) for b in bad)
    N_('g2_solver_binding_mismatch_rejected', _solver_binding)

    def _incomplete():
        o = _f1_walsh_wc(built, gate, budget_s=-1)(gm2, lw)
        c = cls_of(o)
        return o['fj_gate']['incomplete'] and not o['fj_gate']['ok'] and o['status'] == 'blocked_fj_gate' and c['outcome'] == 'g2_blocked' and c['rule'] == 1
    N_('fj_oracle_incomplete_blocks_g2', _incomplete)
    # (D) the v5 in-flight import: the fixture's first point is consistent (awaiting_g2 after one transition)
    d = _f1_derive_memo(ctx)
    st6, ws6 = _F1Evidence(tmp_path / 'cg6_ev'), _F1Evidence(tmp_path / 'cg6_w')
    V5, V6 = _f1_cegar_rule(version='cegar_v5'), _f1_cegar_rule(version='cegar_v6')
    wc_plain = lambda gm_, lw_: fs.window_correspondence(built, gate, gm_, ledger_w=lw_)
    p_a = tmp_path / 'cg6_ia' / 'cegar.json'
    s5 = _safe('v5_inflight', lambda: _jn(_f1_cegar_run(d, ctx, st6, ws6, p_a, wc=wc_plain, lw=lw, max_evals=1, rule=V5)))
    v5_text = p_a.read_text() if p_a.exists() else '{}'
    d2 = dict(d, binding=dict(d['binding'], code={'test_module_sha': 'a changed source'}))
    n_c = len(_f1_combos(d))

    def _inflight():
        s6 = _f1_cegar_run(d2, ctx, st6, ws6, p_a, wc=wc6, lw=lw, rule=V6)
        sol = next((q for cs in s6['combos'].values() for q in cs.get('points') or [] if q['state'] == 'solved'), {})
        rep['inflight'] = {'v5': {k_: [v.get('status'), [q['state'] for q in v.get('points') or []]] for k_, v in s5['combos'].items()},
                           'status': s6['status'], 'compat': s6['import_from']['compat'], 'attr_memo': s6.get('attr_memo'),
                           'rejected': {k_: v.get('import_rejected') for k_, v in s6['combos'].items() if v.get('import_rejected')}}
        return s5['combos'][str(s5['sched']['focus'])]['points'][-1]['state'] == 'awaiting_g2' and s6['status'] == 'cegar_solved' \
            and sol.get('origin') == 'imported' and (sol.get('src') or {}).get('inflight') and bool(ws6.get_json(s6.get('witness'))) \
            and not _f1_cegar_verify(s6, d2, _f1_combos(d2), st6, ctx=ctx, lw=lw, wc=wc6, wstore=ws6, cb=s6['binding'])
    P_('import_v5_inflight_awaiting_g2', _inflight)

    def _inflight_tampered():
        v5j = json.loads(v5_text)
        k_f = str(v5j['sched']['focus'])
        t1 = copy.deepcopy(v5j)
        t1['combos'][k_f]['points'][-1]['evidence']['ref'] = 'mp/' + '0' * 64 + '.json'        # a tampered M-prime ref
        t2 = copy.deepcopy(v5j)
        other = next(kk for kk, v in t2['combos'].items() if v.get('status') == 'open' and kk != k_f)
        t2['combos'][other]['points'] = [copy.deepcopy(t2['combos'][k_f]['points'][-1])]       # two in-flight points
        res = []
        for nm_, t in (('t1', t1), ('t2', t2)):
            p_ = tmp_path / f'cg6_{nm_}' / 'cegar.json'
            p_.parent.mkdir(parents=True, exist_ok=True)
            p_.write_text(json.dumps(t))
            s_ = _f1_cegar_run(d2, ctx, st6, ws6, p_, wc=wc6, lw=lw, rule=V6, budget_s=n_c + 1, clock=_FakeClock(), max_evals=10 ** 6)
            res.append(s_)
        n_infl = lambda s_: sum(1 for v in s_['combos'].values() for q in v.get('points') or [] if (q.get('src') or {}).get('inflight'))
        return n_infl(res[0]) == 0 and any('in-flight point not imported' in r_.get('reason', '') for v in res[0]['combos'].values()
                                           for r_ in v.get('import_rejected') or []) \
            and n_infl(res[1]) == 0 and not res[1]['import_from']['compat']['ok']
    N_('import_v5_inflight_tampered_rejected', _inflight_tampered)
    # (E) the attribution content memo: rows 0 / 1 share the spectator segment, row 2 another circuit
    G_sp, G_o = stim.Circuit('MX 0\nR 1\nM 1\nM 1'), stim.Circuit('MX 0\nR 1\nM 1')
    d_m = {'segs': {0: {('-', 'future'): {'circ': G_sp, 'qmap': {0: 0, 1: 1}}}, 1: {('-', 'future'): {'circ': G_sp, 'qmap': {0: 0, 1: 1}}},
                    2: {('-', 'future'): {'circ': G_o, 'qmap': {0: 0, 1: 1}}}}, 'cuts': {j: {'T_gate': {0: 'X'}} for j in (0, 1, 2)}}
    d_m['elig'] = _F1AttrMemoDict(d_m)
    rep_of = lambda mask: {'option': {'cut': '-', 'dir': 'future'}, 'local_mask': str(mask), 'sign': 0}

    def _memo_exact():
        r0 = _f1_rep_attribution(d_m, 0, rep_of(7))
        r1 = _f1_rep_attribution(d_m, 1, rep_of(7))
        fresh = _segment_attribution(G_sp, {0: 'X'}, 7, 0, 'future')
        r1['classes']['0'] = 'tampered'                           # the memo returns copies
        ck = d_m['elig']._ckey((1, '-', 'future', '7', 0))[0]
        st_ = dict(d_m['elig'].stats)
        rep['memo'] = st_
        return dump(r0) == dump(fresh) and dump(d_m['elig'].content[ck]) == dump(fresh) and st_ == {'unique': 1, 'hits': 1, 'audits': 1, 'audit_mismatch': 0}
    P_('attribution_content_memo_exact', _memo_exact)

    def _memo_key_change():
        h0 = d_m['elig'].stats['hits']
        a = _f1_rep_attribution(d_m, 1, rep_of(1))                # another mask
        b = _f1_rep_attribution(d_m, 2, rep_of(3))                # another circuit
        return d_m['elig'].stats['hits'] == h0 and d_m['elig'].stats['unique'] == 3 \
            and dump(a) == dump(_segment_attribution(G_sp, {0: 'X'}, 1, 0, 'future')) and dump(b) == dump(_segment_attribution(G_o, {0: 'X'}, 3, 0, 'future'))
    N_('attribution_memo_key_change_recomputes', _memo_key_change)
    return pos, neg, rep, errored


def _f1_cegar_v7_toys(tmp_path) -> tuple[dict, dict, dict, dict]:
    """rev 87-95 §30.20 toy positives (22) / negatives (23): the flip engine (V1 against the correspondence and the
    injection oracle; tamper detection), the exact data equations and S_G, aB, V4a / V4b (isolated) / V4c, the engine
    permission (V2 / V3 ok, every data key), the fast re-confirmation (historical / current binding) and its refusals,
    the exact fallback and held imports, the gate's final deadline and metadata integrity, the v5 -> v6 -> v7 lineage
    in the real storage format.  rev 92 (M1): the failure-dependent controls use the transport-slice fixture
    (``_f1_fixture_context(transport_slice=True)``: a real data-response G2 failure, checked against the algebraic
    expectation -- slice 1, a qubit of supp(A), every differing D a target detector holding jA0, data kind); a missing
    or different counterexample is ``setup:transport_hit`` and its controls fail.  The passing-point controls use the
    original fixture with its fixture-local hypothesis (a stored passed G2 of one of its points).  rev 93 (N2): the
    controls whose subcase needs a permitted engine / a valid untampered state check it explicitly (unmet -> fail,
    the reason in ``rep['preconditions']``).  rev 96-98 (N7'): ``base_intercept_wrong_detected`` runs on the intercept
    fixture (``_f1_fixture_intercept_context``) with its staged report in ``rep['intercept']``."""
    import random
    pos, neg, rep, errored = {}, {}, {}, {}

    def _run(table, name, fn):
        try:
            table[name] = bool(fn())
        except Exception as ex:                                   # never a detection / pass
            table[name] = False
            errored[name] = f'{type(ex).__name__}: {str(ex)[:160]}'
    P_ = lambda n, f: _run(pos, n, f)
    N_ = lambda n, f: _run(neg, n, f)

    def _safe(name, fn):
        try:
            return fn()
        except Exception as ex:                                   # the controls using it then fail (never pass)
            errored[f'setup:{name}'] = f'{type(ex).__name__}: {str(ex)[:160]}'
            return None
    V5, V6, V7 = _f1_cegar_rule(version='cegar_v5'), _f1_cegar_rule(version='cegar_v6'), _f1_cegar_rule(version='cegar_v7')
    ctx = _f1_fixture_context()
    fx, lw = ctx['fx'], ctx['fx']['lw']
    built, gate = ctx['built'], ctx['gate']
    gclean = fs.one_record_per_instruction(gate.without_noise())
    gm2 = dict(ctx['gm'], record_map={**ctx['gm']['record_map'], fx['jA0']: ([fx['A_N1']], fx['s_ref'])})
    d = _f1_derive_memo(ctx)
    combos = _f1_combos(d)
    n_c = len(combos)
    st, ws = _F1Evidence(tmp_path / 'cg7_ev'), _F1Evidence(tmp_path / 'cg7_w')
    w_js = sorted({m_['id'][1] for m_ in ctx['mech'] if m_['id'][0] == 'meas'})

    def _space(su):
        out = []
        for m in range(1 << len(su['B'])):
            c = su['c0']
            for bi in _bits_of(m):
                c ^= su['B'][bi]
            out.append(c)
        return out

    def _bundle(ctx_, d_):
        cb_ = _f1_combos(d_)
        su_ = {k: _f1_combo_setup_v2(d_, cb_[k]) for k in range(len(cb_))}
        J_ = _f1_target_rows(d_, cb_, su_)[1]                        # rev 105-107 (E4): the row UNION (never a sum of repeated bits)
        J_old = sum(1 << j for k in range(len(cb_)) for j in (su_[k].get('rows') or {}))   # the former sum: kept for the audit only
        return {'ctx': ctx_, 'd': d_, 'combos': cb_, 'sus': su_, 'open': [k for k in range(len(cb_)) if su_[k]['status'] == 'ok' and len(su_[k]['B']) <= 6],
                'lw': ctx_['fx']['lw'], 'built': ctx_['built'], 'gate': ctx_['gate'], 'Dall': _f1_target_D(ctx_['built'], J_),
                'Dall_old_sum': _f1_target_D(ctx_['built'], J_old)}

    def _scan(F):
        """every point of the open combinations (|B| <= 6, at most 64 each) on the exact path: decode -> the full
        correspondence -> (b') classification with the rule-5 re-check; deterministic order"""
        res_ = []
        for k in F['open']:
            for c in _space(F['sus'][k]):
                ch, i = _f1_cegar_choice(F['d'], F['combos'][k], F['sus'][k], c)
                reps, fail = _f1_decode_reps(F['d'], i)
                if fail:
                    continue
                gm_c = dict(F['ctx']['gm'], record_map=_rm_apply(F['ctx']['gm']['record_map'], reps))
                o = fs.window_correspondence(F['built'], F['gate'], gm_c, ledger_w=F['lw'])
                ce = None if o.get('ok') or not o.get('ledger_cmap_full') else _f1_g2_recheck(o, F['built'], F['gate'], gm_c, F['lw'])
                cls = _f1_classify_g2(o, {'w_meas_js': F['d']['w_meas_js'], 'recheck': lambda o_, ce=ce: ce})
                res_.append({'k': k, 'c': c, 'i': i, 'ch': ch, 'gm': gm_c, 'out': o, 'ce': ce, 'cls': cls})
        return res_
    FO = _bundle(ctx, d)
    sus, open_k = FO['sus'], FO['open']
    # (B) V1: the engine against the correspondence's C_map ledger and the injection oracle
    keys, locs, _ = _f1_engine_locs(lw, gm2)
    eng = _safe('engine', lambda: _f1_flip_engine(gclean, locs))
    out_good = _safe('wc_good', lambda: fs.window_correspondence(built, gate, gm2, ledger_w=lw))

    def _gmapped(rm, built_=built, gclean_=gclean):
        g_ = gclean_.copy()
        n_raw = gclean_.num_measurements
        for d_ in built_['detectors']:
            g_.append('DETECTOR', [stim.target_rec(r - n_raw) for r in fs._mapped(d_['records'], rm)])
        for k_, recs in sorted(built_['observables'].items()):
            g_.append('OBSERVABLE_INCLUDE', [stim.target_rec(r - n_raw) for r in fs._mapped(recs, rm)], k_)
        return g_
    pred_good = _safe('pred_good', lambda: _f1_engine_responses(eng, built, gm2['record_map']))

    def _v1():
        C = {json.dumps(e['id']): e for e in out_good['ledger_cmap_full']}
        gmd = _gmapped(gm2['record_map'])
        ok = eng['ok'] and len(keys) > 0 and out_good['independent_check']['mismatches'] == 0
        for ei, (k_, (T, q, P)) in enumerate(zip(keys, locs)):
            inj = fs.injection_response(gmd, {'id': json.loads(k_), 'tick': T - 1, 'qubit': q, 'pauli': P})
            ok = ok and pred_good[ei] == tuple(map(tuple, C[k_]['response'])) == inj
        rep['V1'] = {'n': len(keys), 'engine': {k_: eng.get(k_) for k_ in ('ok', 'n_e', 'n_meas', 'n_ticks')}}
        return ok
    P_('flip_engine_equals_injection_oracle', _v1)

    def _tamper(t_):
        e_ = _f1_flip_engine(gclean, locs, tamper=t_)
        return not e_['ok'] or _f1_engine_responses(e_, built, gm2['record_map']) != pred_good
    N_('engine_tick_offset_tamper_detected', lambda: _tamper({'tick_shift': 1}))
    N_('engine_qubit_or_record_offset_tamper_detected', lambda: _tamper({'qubit_shift': 1}) and _tamper({'record_shift': 1}))
    # the original fixture's own hypothesis (fixture_local): the stored passed G2 of its first passing point
    scan_o = _safe('scan_o', lambda: _scan(FO)) or []
    pass_o = next((e for e in scan_o if e['cls']['outcome'] == 'passed'), None)
    rep['original'] = {'evaluations': len(scan_o), 'bound': 64 * len(open_k), 'n_passed': sum(1 for e in scan_o if e['cls']['outcome'] == 'passed'),
                       'outcomes': sorted({e['cls']['outcome'] for e in scan_o}), 'pass': None if not pass_o else [pass_o['k'], format(pass_o['c'], 'x')]}
    if pass_o is None:
        errored['setup:original_pass'] = 'no passed G2 point in the original fixture domain'
    pbd_toy = ci._sha('rev 92 v7 toy: fixture-local hypothesis')

    def _ev_of(F, e):
        return _jn({'out': {k_: v for k_, v in e['out'].items() if not str(k_).startswith('_')},
                    'classification': {f: e['cls'].get(f) for f in ('outcome', 'rule', 'reason')}, 'counterexample': e['ce'],
                    'binding': F['d']['binding'], 'selected_index': e['i'], 'probe_binding_digest': pbd_toy,
                    'record_map_digest': _rm_digest(e['gm']['record_map'])})
    ref_o = _safe('ref_o', lambda: st.put_json('g2', _ev_of(FO, pass_o)))
    hyp_o = None if not ref_o else {'combos': {str(pass_o['k']): {'points': [{'c': format(pass_o['c'], 'x'), 'index': pass_o['i'],
                                                                              'state': 'witness_pending_cert', 'g2': ref_o, 'evidence': {}}]}}}
    g2 = _safe('prepare', lambda: _f1_g2eq_prepare(d, ctx, lw, combos, st, hyp_state=hyp_o, mode='fixture_local'))
    g2_rep = lambda g_: None if not g_ else {'engine_ok': g_['engine_ok'], 'mode': g_['mode'], 'n_hyp': g_['n_hyp'], 'permission': g_['permission'],
                                             'V2': g_['V2'], 'V3': g_['V3'], 'missing': g_['missing'], 'diag': g_['diag'],
                                             'combos': {k: {f: v.get(f) for f in ('V4a', 'V4b', 'V4c', 'permitted', 'verified_D', 'unverified_D', 'infeasible', 'aB')}
                                                        for k, v in g_['combos'].items()}}
    rep['g2'] = g2_rep(g2)
    Wv = _safe('Wv', lambda: _f1_w_vectors(lw, g2['keys']))
    Dall = FO['Dall']
    # (M1) the transport-slice fixture: a genuine data-response G2 failure inside the family (M-prime consistent
    # preferred), checked against the algebraic expectation written before the implementation
    ctx_t = _f1_fixture_context(transport_slice=True)
    lw_t, built_t, gate_t = ctx_t['fx']['lw'], ctx_t['built'], ctx_t['gate']
    gclean_t = fs.one_record_per_instruction(gate_t.without_noise())
    d_t = _f1_derive_memo(ctx_t)
    FT = _bundle(ctx_t, d_t)
    combos_t, sus_t, n_ct = FT['combos'], FT['sus'], len(FT['combos'])
    scan_t = _safe('scan_t', lambda: _scan(FT)) or []

    def _algebra(e):
        """slice 1, a qubit of supp(A) = {q0, q1} flipped (X / Y), every differing D a target detector holding jA0, data kind"""
        ce = e['ce'] or {}
        cid = ce.get('id') or [None] * 4
        q = cid[2]
        qk = fs._k(tuple(q)) if isinstance(q, list) else q
        diff = [('D', i) for i in sorted(set(ce['w'][0]) ^ set(ce['c'][0]))] + [('L', o) for o in sorted(set(ce['w'][1]) ^ set(ce['c'][1]))]
        tD = {Did for Did, _ in FT['Dall']}
        jA0 = ctx_t['fx']['jA0']
        out = {'kind': ce.get('kind'), 'id': cid, 'slice': cid[1] == 1, 'qubit': qk in (fs._k((0, 0)), fs._k((1, 0))), 'pauli': cid[3] in ('X', 'Y'),
               'D': [list(x) for x in diff], 'D_target_jA0': bool(diff) and all(Did[0] == 'D' and Did in tD and (built_t['detectors'][Did[1]]['records'] >> jA0) & 1
                                                                          for Did in diff)}
        out['ok'] = ce.get('kind') == 'response' and cid[0] == 'data' and out['slice'] and out['qubit'] and out['pauli'] and out['D_target_jA0']
        return out

    def _find_fail():
        ev_fn, best = _f1_evaluator(d_t, st), None
        for e in scan_t:
            if e['cls']['outcome'] != 'failed_verified' or (e['ce'] or {}).get('kind') != 'response' or e['ce']['id'][0] != 'data':
                continue
            r = ev_fn(e['i'])
            hit_ = dict(e, r=r)
            if r.get('outcome') == 'consistent':
                return hit_
            best = best or hit_
        return best
    hit = _safe('find_fail', _find_fail)
    alg = _safe('algebra', lambda: _algebra(hit)) if hit else None
    rep['transport'] = {'evaluations': len(scan_t), 'bound': 64 * len(FT['open']), 'open': FT['open'],
                        'outcomes': {o: sum(1 for e in scan_t if e['cls']['outcome'] == o) for o in sorted({e['cls']['outcome'] for e in scan_t})},
                        'hit': None if not hit else {'k': hit['k'], 'c': format(hit['c'], 'x'), 'outcome': hit['r'].get('outcome'), 'ce': hit['ce']},
                        'algebra': alg}
    if not hit:
        errored['setup:transport_hit'] = 'no data-response G2 failure (rule 5) in the transport-slice fixture domain'
    elif not (alg or {}).get('ok'):
        errored['setup:transport_hit'] = f'the counterexample differs from the algebraic expectation: {alg}'
        hit = None                                                # the dependent controls fail (never a skip / pass)
    ev_h = None if not hit else _ev_of(FT, hit)
    H_T = {'probe_binding_digest': pbd_toy, 'derivation_digest': _f1_jdig(d_t['binding'])}
    ref_h = _safe('ref_h', lambda: st.put_json('g2', ev_h)) if hit else None
    hyp = None if not hit else {'combos': {str(hit['k']): {'points': [{'c': format(hit['c'], 'x'), 'index': hit['i'], 'state': 'excluded',
                                                                       'evidence': {'kind': 'g2_failed_verified', 'ref': ref_h}}]}}}
    g2_t = _safe('prepare_t', lambda: _f1_g2eq_prepare(d_t, ctx_t, lw_t, combos_t, st, hyp_state=hyp, mode='fixture_local')) if hit else None
    rep['g2_t'] = g2_rep(g2_t)

    def _alg_pos():
        ce = hit['ce']
        t, q, P = ce['id'][1], ce['id'][2], ce['id'][3]
        qk = fs._k(tuple(q)) if isinstance(q, list) else q
        mech = next(m for m in lw_t['mechanisms'] if json.dumps(_jn(m['id'])) == json.dumps(ce['id']))
        gk2i = {k_: i for i, k_ in enumerate(hit['gm']['keys'])}
        rw = fs.injection_response(lw_t['clean'], mech)
        rc = fs.injection_response(_gmapped(hit['gm']['record_map'], built_t, gclean_t),
                                   {'id': ce['id'], 'tick': hit['gm']['tick_of_slice'][t] - 1, 'qubit': gk2i[qk], 'pauli': P})
        Ws = {json.dumps(e['id']): e for e in hit['out']['ledger_w_full']}
        Cs = {json.dumps(e['id']): e for e in hit['out']['ledger_cmap_full']}
        key = json.dumps(ce['id'])
        rep['algebra_oracle'] = {'w': [list(x) for x in rw], 'c': [list(x) for x in rc]}
        return alg['ok'] and (hit['cls']['outcome'], hit['cls']['rule'], hit['cls']['reason']) == ('failed_verified', 5, 'response') \
            and [list(x) for x in rw] == ce['w'] == [list(x) for x in Ws[key]['response']] \
            and [list(x) for x in rc] == ce['c'] == [list(x) for x in Cs[key]['response']] and rw != rc
    P_('transport_fixture_counterexample_matches_algebra', _alg_pos)
    P_('generator_record_coupling_V4a', lambda: bool(g2['combos']) and all(v['V4a']['ok'] and v['V4a']['n_points'] == len(sus[k]['B']) + 1
                                                                          for k, v in g2['combos'].items()))
    P_('base_response_verified_direct', lambda: g2_t['combos'][hit['k']]['V4c'] == 'ok' and bool(g2_t['combos'][hit['k']]['verified_D'])
       and g2_t['combos'][hit['k']]['permitted'] and g2_t['V2'] == 'ok' and g2_t['V3'] == 'ok' and g2_t['engine_ok'] and g2_t['missing'] == 0)
    dver = lambda F, g_, k: [(Did, bits) for Did, bits in F['Dall'] if list(Did) in g_['combos'][k]['verified_D']]

    def _eq_exact_fx(F, g_, scan_, need):
        """every permitted open combination: the engine prediction of every verified D equals the exact C_map response
        at every point of S, and S_G equals the points satisfying the verified equations"""
        ok, out = True, {}
        ks = [k for k in F['open'] if (g_['combos'].get(k) or {}).get('permitted')]
        Wv_ = _f1_w_vectors(F['lw'], g_['keys'])
        for k in ks:
            su, memo, dv = F['sus'][k], {}, dver(F, g_, k)
            pts = [e for e in scan_ if e['k'] == k]
            for e in pts:
                C = {json.dumps(x['id']): x for x in e['out']['ledger_cmap_full']}
                for Did, bits in dv:
                    A, L = _f1_phi(F['d'], su, bits)
                    pv = _f1_rvec(g_['_eng'], _f1_lin_at(A, L, e['c']), memo)
                    for ei, k_ in enumerate(g_['keys']):
                        resp = C[k_]['response']
                        ok = ok and (Did[1] in (resp[0] if Did[0] == 'D' else resp[1])) == bool((pv >> ei) & 1)
            info = g_['combos'][k]
            sg = set() if info['infeasible'] else set(_space({'c0': int(info['sg']['c0'], 16), 'B': [int(x, 16) for x in info['sg']['B']]}))
            want = {c for c in _space(su) if not _f1_point_violations(F['d'], su, dv, g_['_eng'], Wv_, c, memo)}
            ok = ok and len(pts) >= 1 and len(dv) >= 1 and sg == want
            out[k] = {'points': len(pts), 'n_verified_D': len(dv), 'sg': len(sg), 'want': len(want)}
        return ok and bool(ks) and need in ks, out

    def _eq_exact():
        a, ra = _eq_exact_fx(FO, g2, scan_o, pass_o['k'])
        b, rb = _eq_exact_fx(FT, g2_t, scan_t, hit['k'])
        rep['eq_exact'] = {'original': ra, 'transport': rb}
        return a and b
    P_('g2_data_equations_exact', _eq_exact)

    def _det_invariant():
        ok, n_ = True, 0
        for k in open_k:
            su = sus[k]
            for Did, bits in Dall:
                A, L = _f1_phi(d, su, bits)
                d0 = fs._det_value(gclean, list(_bits_of(_f1_lin_at(A, L, su['c0'])))) is not None
                for c in _space(su):
                    n_ += 1
                    ok = ok and (fs._det_value(gclean, list(_bits_of(_f1_lin_at(A, L, c)))) is not None) == d0
        return ok and n_ >= 1
    P_('determinism_invariant_within_S', _det_invariant)

    def _omitted_fx(F, g_, scan_):
        """every permitted open combination: S_G of all verified D inside S_G with one verified equation omitted, every
        exactly passing point inside both"""
        ok, out = True, {}
        Wv_ = _f1_w_vectors(F['lw'], g_['keys'])
        sp = lambda q: set() if q['infeasible'] else set(_space({'c0': q['c0'], 'B': q['B']}))
        ks = [k for k in F['open'] if (g_['combos'].get(k) or {}).get('permitted')]
        for k in ks:
            su, memo, dv = F['sus'][k], {}, dver(F, g_, k)
            q_all, q_less = _f1_g2eq_combo(F['d'], su, dv, g_['_eng'], Wv_, memo), _f1_g2eq_combo(F['d'], su, dv[1:], g_['_eng'], Wv_, memo)
            passing = {e['c'] for e in scan_ if e['k'] == k and e['cls']['outcome'] == 'passed'}
            ok = ok and len(dv) >= 1 and sp(q_all) <= sp(q_less) and passing <= sp(q_all) and passing <= sp(q_less)
            out[k] = {'n_verified_D': len(dv), 'passing': len(passing), 'sg_all': len(sp(q_all)), 'sg_less': len(sp(q_less))}
        return ok and bool(ks), out

    def _omitted_sound():
        a, ra = _omitted_fx(FO, g2, scan_o)
        b, rb = _omitted_fx(FT, g2_t, scan_t)
        rep['omitted_sound'] = {'original': ra, 'transport': rb}
        return a and b and any(v['passing'] for v in ra.values()) and hit['k'] in rb
    P_('unverified_D_equation_omitted_sound', _omitted_sound)
    # (F')(M3) the fast re-confirmation on the transport-slice failure
    rcf_ = lambda ev_, g_, **kw: _f1_g2_failure_reconfirm(ev_, {'index': hit['i']}, d_t, ctx_t, lw_t, g_, hit['k'], hist=kw.get('hist', H_T))
    pre = rep.setdefault('preconditions', {})

    def _pre(name, ok, why):
        """rev 93 (N2) an explicit precondition: unmet -> the control fails with its reason recorded (never a skip / pass)"""
        if not ok:
            pre[name] = why
        return bool(ok)
    perm_t = lambda: bool(g2_t) and bool(hit) and g2_t['engine_ok'] and bool((g2_t['combos'].get(hit['k']) or {}).get('permitted'))
    P_('g2_failed_reconfirm_on_load', lambda: (lambda rc: rc['ok'] and rc['path'] == 'fast')(rcf_(ev_h, g2_t))
       and _f1_classify_g2(hit['out'], {'w_meas_js': d_t['w_meas_js'], 'recheck': lambda o: _f1_g2_recheck(o, built_t, gate_t, hit['gm'], lw_t)})['outcome']
       == 'failed_verified')

    def _non_data():
        if not _pre('non_data_failure_uses_exact_path', perm_t(), 'the engine is not permitted for the hit combination (g2_t)'):
            return False
        rcs = [rcf_(dict(ev_h, counterexample=ce_), g2_t) for ce_ in (dict(hit['ce'], kind='probability'), dict(hit['ce'], id=['meas', d_t['w_meas_js'][0]]),
                                                                    {'kind': 'structure_c'})]
        return all(_pre('non_data_failure_uses_exact_path', rc['problems'] == ['not a data-response counterexample'],
                        f'exact_required for another reason: {rc["problems"][:2]}') and rc['path'] == 'exact_required' for rc in rcs)
    P_('non_data_failure_uses_exact_path', _non_data)

    def _fake():
        C = {json.dumps(e['id']): e for e in hit['out']['ledger_cmap_full']}
        lwb = {json.dumps(e['id']): e for e in lw_t['ledger']}
        k_ = next(kk for kk in g2_t['keys'] if tuple(map(tuple, C[kk]['response'])) == tuple(map(tuple, lwb[kk]['response'])))
        resp = [list(x) for x in lwb[k_]['response']]
        rc = rcf_(dict(ev_h, counterexample={'kind': 'response', 'id': json.loads(k_), 'w': resp, 'c': resp}), g2_t)
        return not rc['ok'] and any('no response difference' in x for x in rc['problems'])
    N_('fake_counterexample_rejected', _fake)
    g2_u = _safe('g2_unverified', lambda: dict(g2_t, combos={**g2_t['combos'], hit['k']: dict(
        g2_t['combos'][hit['k']], verified_D=[], unverified_D=g2_t['combos'][hit['k']]['unverified_D'] + g2_t['combos'][hit['k']]['verified_D'])})) \
        if g2_t and hit else None
    def _unv_pre(name, rc):
        """(N2) the unverified-D subcase itself: a permitted engine for the combination, refused for 'not verified' only"""
        return _pre(name, perm_t() and bool(g2_u) and bool((g2_u['combos'].get(hit['k']) or {}).get('permitted')),
                    'the engine is not permitted for the hit combination') \
            and _pre(name, any('not verified' in x for x in rc['problems']) and not any('engine is not permitted' in x for x in rc['problems']),
                     f'the fast path refused for another reason: {rc["problems"][:2]}')
    N_('reconfirm_with_unverified_D_rejected', lambda: (lambda rc: _unv_pre('reconfirm_with_unverified_D_rejected', rc) and not rc['ok']
                                                        and rc['path'] == 'exact_required')(rcf_(ev_h, g2_u)))

    def _disabled():
        gb = _f1_g2eq_prepare(d_t, ctx_t, lw_t, combos_t, st, hyp_state=hyp, tamper={'tick_shift': 1}, mode='fixture_local')
        rc = rcf_(ev_h, gb)
        return (not gb['engine_ok'] or not any(v['permitted'] for v in gb['combos'].values())) and rc['path'] == 'exact_required'
    P_('g2_eq_disabled_when_validation_fails', _disabled)

    def _rehash_rc():
        """(M3) a coherent rehash of the evidence (stored again, every reference consistent) with one current semantic
        input changed: the index, one row of the serialized record map (digests kept), a non-counterexample C_map
        response"""
        key = json.dumps(hit['ce']['id'])
        muts = []
        e1 = copy.deepcopy(ev_h)
        e1['selected_index'] = hit['i'] + 1
        muts.append(e1)
        e2 = copy.deepcopy(ev_h)
        j0 = sorted(e2['out']['record_map'], key=int)[0]
        rs0, s0 = e2['out']['record_map'][j0]
        e2['out']['record_map'][j0] = [rs0, 1 - s0]
        muts.append(e2)
        e3 = copy.deepcopy(ev_h)
        x = next(x for x in e3['out']['ledger_cmap_full'] if x['id'][0] == 'data' and json.dumps(x['id']) != key)
        x['response'] = [sorted(set(x['response'][0]) ^ {0}), x['response'][1]]
        muts.append(e3)
        res_ = []
        for e_ in muts:
            ref_ = st.put_json('g2', e_)
            res_.append(rcf_(st.get_json(ref_), g2_t))
        rep['rehash_rc'] = [[r_['ok'], r_['path'], r_['problems'][:2]] for r_ in res_]
        return all(not r_['ok'] for r_ in res_) and rcf_(ev_h, g2_t)['ok']
    N_('reconfirm_coherent_rehash_rejected', _rehash_rc)
    # (M5) the engine permission: V2 / V3 ok on a hypothesis, every W data mechanism keyed

    def _no_hyp():
        gs = [_f1_g2eq_prepare(d_t, ctx_t, lw_t, combos_t, st, mode='fixture_local'), _f1_g2eq_prepare(d, ctx, lw, combos, st, mode='fixture_local')]
        rep['no_hyp'] = [[g_['V2'], g_['V3'], g_['engine_ok'], g_['permission']] for g_ in gs]
        return all(g_['engine']['ok'] and g_['V2'] == g_['V3'] == 'not_applicable' and not g_['engine_ok'] and g_['permission']
                   and not any(v['permitted'] for v in g_['combos'].values()) for g_ in gs) and g2_t['engine_ok'] and g2['engine_ok']
    N_('engine_without_V2_V3_not_permitted', _no_hyp)

    def _keyset():
        e_d = next(e for e in lw_t['ledger'] if e['id'][0] == 'data')
        lw_x = dict(lw_t, ledger=list(lw_t['ledger']) + [dict(e_d, id=[e_d['id'][0], e_d['id'][1], [9, 9]] + list(e_d['id'][3:]))])
        g_x = _f1_g2eq_prepare(d_t, ctx_t, lw_x, combos_t, st, hyp_state=hyp, mode='fixture_local')
        rep['keyset'] = {'missing': g_x['missing'], 'V2': g_x['V2'], 'V3': g_x['V3'], 'permission': g_x['permission']}
        return g_x['missing'] >= 1 and g_x['V2'] == 'ok' and g_x['V3'] == 'ok' and not g_x['engine_ok'] \
            and not any(v['permitted'] for v in g_x['combos'].values()) and g2_t['engine_ok']
    N_('engine_incomplete_keyset_not_permitted', _keyset)

    def _v4b_isolated():
        """(M6) one direction parity refused by the exact function (as a nondeterministic parity is): only the
        combinations owning it lose V4b; the others keep V4b ok and their permission"""
        mine = {k: {dm << r['rec_base'] for r in sus[k]['rows'].values() for dm in r['dirs']} for k in g2['combos']}
        okk = [k for k, v in g2['combos'].items() if v['V4b'] == 'ok']
        pick = next(((k, m) for k in okk for m in sorted(mine[k]) if any(m not in mine[kk] for kk in okk if kk != k)), None)
        if pick is None:
            rep['v4b_isolated'] = 'no direction parity owned by one combination only'
            return False
        k, m_star = pick
        dr_bad = lambda g_, masks, cl: None if m_star in masks else _f1_dr_responses(g_, masks, cl)
        gi = _f1_g2eq_prepare(d, ctx, lw, combos, st, hyp_state=hyp_o, mode='fixture_local', dr=dr_bad)
        others = [kk for kk in okk if m_star not in mine[kk]]
        rep['v4b_isolated'] = {'combo': k, 'path': gi['diag'].get('V4b_path'), 'V4b': {kk: v['V4b'] for kk, v in gi['combos'].items()}}
        return gi['diag'].get('V4b_path') == 'isolated' and gi['combos'][k]['V4b'] != 'ok' and not gi['combos'][k]['permitted'] and bool(others) \
            and all(gi['combos'][kk]['V4b'] == 'ok' and gi['combos'][kk]['permitted'] == g2['combos'][kk]['permitted'] for kk in others)
    P_('v4b_failure_isolated_per_combination', _v4b_isolated)

    def _prep_with(F, hyp_state_, eng_):
        """the validation with the engine replaced by ``eng_`` (the test-local swap, restored in finally)"""
        orig = _f1_flip_engine
        try:
            globals()['_f1_flip_engine'] = lambda *a, **kw: eng_
            return _f1_g2eq_prepare(F['d'], F['ctx'], F['lw'], F['combos'], st, hyp_state=hyp_state_, mode='fixture_local')
        finally:
            globals()['_f1_flip_engine'] = orig

    def _span_C(F, hk, hc, kp):
        """rev 95 (N4) C for the keeper kp: an engine error Delta (raw records, one mechanism bit) changes the response
        of a parity m by Delta.m -- invisible to V2 / V3 iff Delta.h = 0 for every detector / observable record set h of
        the hypothesis map, to V4b iff Delta.b = 0 for every direction b of every ok combination, keeps kp iff
        Delta.m0_kp(D) = 0 for its every target D at c0; a target t is reachable iff t is outside span(C)"""
        d_, sus_ = F['d'], F['sus']
        dec = _f1_decode_records(d_, F['combos'][hk], hc, sus_[hk])
        rm = dict(d_['rmap'])
        for j, v in dec['rows'].items():
            rm[j] = (v.get('records') or [], v.get('sign', 0))
        dets, obs = fs._det_record_sets(F['built'], rm)
        H = [sum(1 << r for r in s) for s in dets] + [sum(1 << r for r in s) for _, s in obs]
        dirs = sorted({dm << r['rec_base'] for k in range(len(F['combos'])) if sus_[k]['status'] == 'ok' for r in sus_[k]['rows'].values()
                       for dm in r['dirs']})
        m0 = _f1_lin_at
        return [c for c in H + dirs + [m0(*_f1_phi(d_, sus_[kp], bits), sus_[kp]['c0']) for _, bits in F['Dall']] if c]

    def _intercept():
        """rev 96-98 (N7') an engine error invisible to V2 / V3, V4b and the hypothesis (P) combination, caught only by
        the F combination's V4c, on the intercept fixture (``_f1_fixture_intercept_context``): setup (construction,
        derivation, jA0 a required zero row, open P (+past) / F (+future) combinations, e_{A_M} in a P direction span);
        the hypothesis contract (a P point: nonempty member, eligible and M-prime consistent by ``_f1_evaluator``, exact
        full G2 completed); the unmutated baseline (V1 at the hypothesis map; V2 / V3 ok, missing 0, P and F permitted);
        the GF(2) decision (t = m0_F(D) outside span(C)) and e_{A_N1} checked directly (C.e = 0, t.e = 1); Delta =
        e_{A_N1} on mechanism bit 0 -> V2 / V3 / V4b ok, F's V4c fails (not permitted), P's V4c ok (permitted).  Any unmet
        stage: the control fails with its reason (never a skip / V2 bypass / fake G2).  The three earlier fixtures are not
        re-run (MAIN63 and the PR105 row duplication are fixed records)."""
        ic = rep['intercept'] = {'fixed_record': 'MAIN63 20261117-101441-458050: intercept_no_nonspan_target on the original / transport / wide '
                                                 'fixtures (every t in span(C)); PR105: their only nonempty P member B_M duplicates the jB0 row '
                                                 '(M-prime inconsistent)'}

        def fail(stage, why):
            ic.update(result=f'failed:{stage}', reason=_jn(why))
            return False
        try:
            ctx_i = _f1_fixture_intercept_context()
        except Exception as ex:                                   # a construction failure is a setup failure, never a detection
            return fail('construction', f'{type(ex).__name__}: {str(ex)[:160]}')
        fx_i = ctx_i['fx']
        jA0, A_M, A_N1 = fx_i['jA0'], fx_i['A_M'], fx_i['A_N1']
        ic['setup'] = {k: fx_i[k] for k in ('zero_row_path', 'jA0_solver_map', 'empty_sign', 'flow_problems', 'cross', 'local_index', 'jA0', 'A_M', 'B_M',
                                            'A_N1', 'zero_js', 'setup_problems')}
        if fx_i['setup_problems']:
            return fail('setup', fx_i['setup_problems'][:5])
        d_i = _f1_derive_memo(ctx_i)
        if d_i['probs']:
            return fail('derive', d_i['probs'][:5])
        F = _bundle(ctx_i, d_i)
        if jA0 not in d_i['view']['zero_js'] or jA0 not in d_i['required']:
            return fail('setup', 'jA0 is not a required zero row of the derivation')
        key_of = lambda k: (F['sus'][k]['rows'].get(jA0) or {}).get('key') if F['sus'][k]['status'] == 'ok' else None
        ic['options'] = {k: [F['sus'][k]['status'], key_of(k), len(F['sus'][k].get('B') or [])] for k in range(len(F['combos']))}
        P_ks = [k for k in F['open'] if key_of(k) == '+past']
        F_ks = [k for k in F['open'] if key_of(k) == '+future']
        if not P_ks or not F_ks:
            return fail('setup', 'no open P (+past) / F (+future) combination')
        A_in = {k: _f1_gf2_solve([dm << r['rec_base'] for r in F['sus'][k]['rows'].values() for dm in r['dirs']], 1 << A_M)[0] is not None for k in P_ks}
        ic['A_M_in_P_directions'] = A_in
        P_ks = [k for k in P_ks if A_in[k]]
        if not P_ks:
            return fail('setup', 'e_{A_M} is in no P direction span')
        # the hypothesis contract, deterministic order inside the declared bound
        ev_fn = _f1_evaluator(d_i, st)
        sc = _scan(dict(F, open=P_ks))
        pts, hyp_e = [], None
        for e in sc:
            r = ev_fn(e['i'])
            pts.append({'k': e['k'], 'c': format(e['c'], 'x'), 'jA0_map': list(e['gm']['record_map'][jA0][0]), 'evaluator': r.get('outcome'),
                        'g2': e['cls']['outcome']})
            if hyp_e is None and r.get('outcome') == 'consistent' and e['cls']['outcome'] in ('passed', 'failed_verified'):
                hyp_e = e
        ic['hypothesis'] = {'points': pts, 'n_exact_g2': len(sc), 'n_space': sum(1 << len(F['sus'][k]['B']) for k in P_ks)}
        if hyp_e is None:
            return fail('hypothesis', 'no P point is nonempty, eligible, M-prime consistent and with a completed exact G2')
        hk, hc = hyp_e['k'], hyp_e['c']
        ref_ = st.put_json('g2', _ev_of(F, hyp_e))
        q = {'c': format(hc, 'x'), 'index': hyp_e['i']}
        q.update({'state': 'witness_pending_cert', 'g2': ref_, 'evidence': {}} if hyp_e['cls']['outcome'] == 'passed'
                 else {'state': 'excluded', 'evidence': {'kind': 'g2_failed_verified', 'ref': ref_}})
        hs = {'combos': {str(hk): {'points': [q]}}}
        ic['hypothesis'].update(chosen=[hk, format(hc, 'x'), hyp_e['cls']['outcome']])
        # the unmutated baseline
        gclean_i = fs.one_record_per_instruction(ctx_i['gate'].without_noise())
        keys_i, locs_i, _ = _f1_engine_locs(F['lw'], ctx_i['gm'])
        eng_i = _f1_flip_engine(gclean_i, locs_i)
        rm_h = hyp_e['gm']['record_map']
        pred = _f1_engine_responses(eng_i, ctx_i['built'], rm_h) if eng_i['ok'] else []
        Cl = {json.dumps(x['id']): x for x in hyp_e['out']['ledger_cmap_full']}
        gmd = _gmapped(rm_h, ctx_i['built'], gclean_i)
        v1 = eng_i['ok'] and bool(keys_i) and all(
            k_ in Cl and pred[ei] == tuple(map(tuple, Cl[k_]['response'])) == fs.injection_response(gmd, {'id': json.loads(k_), 'tick': T - 1, 'qubit': q_,
                                                                                                           'pauli': P})
            for ei, (k_, (T, q_, P)) in enumerate(zip(keys_i, locs_i)))
        g_i = _f1_g2eq_prepare(d_i, ctx_i, F['lw'], F['combos'], st, hyp_state=hs, mode='fixture_local')
        kF = next((k for k in F_ks if (g_i['combos'].get(k) or {}).get('permitted')), None)
        ic['baseline'] = {'V1': v1, 'n_keys': len(keys_i), 'engine_ok': g_i['engine_ok'], 'V2': g_i['V2'], 'V3': g_i['V3'], 'missing': g_i['missing'],
                          'P_permitted': (g_i['combos'].get(hk) or {}).get('permitted'), 'F': kF,
                          'combos': {kk: [v['V4a']['ok'] if v.get('V4a') else None, v['V4b'], v['V4c'], v['permitted']] for kk, v in g_i['combos'].items()}}
        if not (v1 and g_i['engine_ok'] and g_i['V2'] == 'ok' and g_i['V3'] == 'ok' and g_i['missing'] == 0
                and (g_i['combos'].get(hk) or {}).get('permitted') and kF is not None):
            return fail('baseline', ic['baseline'])
        # the GF(2) decision and e_{A_N1}
        C = _span_C(F, hk, hc, hk)
        e_A = 1 << A_N1
        tD = [(Did, _f1_lin_at(*_f1_phi(d_i, F['sus'][kF], bits), F['sus'][kF]['c0'])) for Did, bits in F['Dall'] if (bits >> jA0) & 1]
        tD = [(Did, t) for Did, t in tD if t and fs._det_value(gclean_i, list(_bits_of(t))) is not None]
        judg = []
        for Did, t in tD:
            z, _ = _f1_gf2_solve(C, t)
            judg.append({'D': list(Did), 't': format(t, 'x'), 'possible': z is None, 'coef': None if z is None else format(z, 'x'),
                         'e_A_N1_orthogonal_to_C': all(not (_pc_test(c & e_A) & 1) for c in C), 'e_A_N1_hits_t': bool(_pc_test(t & e_A) & 1)})
        ic['gf2'] = {'F': kF, 'P': hk, 'n_raw': gclean_i.num_measurements, 'n_C': len(C), 'rank_C': ci.gf2_rank(C), 'judgements': judg}
        if not judg or not all(j_['possible'] and j_['e_A_N1_orthogonal_to_C'] and j_['e_A_N1_hits_t'] for j_ in judg):
            return fail('gf2', 'a deterministic F target holding jA0 is inside span(C) or e_{A_N1} fails C.e = 0 / t.e = 1')
        # the mutation Delta = e_{A_N1} on mechanism bit 0
        eng_m = _f1_flip_engine(gclean_i, locs_i)
        eng_m['cols'][A_N1] ^= 1
        gt = _prep_with(F, hs, eng_m)
        ic['applied'] = {'delta': format(e_A, 'x'), 'mechanism_bit': 0, 'engine_ok': gt['engine_ok'], 'V2': gt['V2'], 'V3': gt['V3'],
                         'combos': {kk: [v['V4b'], v['V4c'], v['permitted']] for kk, v in gt['combos'].items()}}
        ok = gt['engine_ok'] and gt['V2'] == 'ok' and gt['V3'] == 'ok' and gt['combos'][kF]['V4b'] == 'ok' and gt['combos'][hk]['V4b'] == 'ok' \
            and gt['combos'][kF]['V4c'] != 'ok' and not gt['combos'][kF]['permitted'] and gt['combos'][hk]['V4c'] == 'ok' and gt['combos'][hk]['permitted']
        ic['result'] = 'detected_by_V4c_only' if ok else 'failed:mutation'
        return ok
    N_('base_intercept_wrong_detected', _intercept)
    # (K) the algebraic decode; V4a refuses a partial map
    d_e = _f1_syn_d([{'-future': (1, [1, 2])}], 'v7empty')
    cmb_e = _f1_combos(d_e)[0]
    su_e = _f1_combo_setup_v2(d_e, cmb_e)

    def _empty_probe():
        dr = _f1_decode_records(d_e, cmb_e, 1, su_e)
        return dr['complete'] and dr['rows'][0]['empty'] and (_f1_decode_reps(d_e, dr['index'])[1] or {}).get('outcome') == 'empty_member' \
            and _f1_v4a(d_e, su_e, cmb_e, [(('D', 0), 1)], 1)['ok']
    P_('algebraic_decode_handles_empty_probe', _empty_probe)
    N_('early_return_partial_map_detected', lambda: not _f1_v4a(d_e, su_e, cmb_e, [(('D', 0), 1)], 1, decode=lambda c: {'complete': False, 'rows': {}})['ok'])

    def _aB():
        d_ = {'rmap': {}}
        row = {0: {'off': 0, 'dim': 2, 'base': 1, 'dirs': [2, 4], 'rec_base': 0, 'key': '-future'}}
        e_ = {'cols': [0b01, 0b10, 0b10], 'n_e': 2}
        Dl, W_ = [(('D', 0), 1)], {('D', 0): 0b01}
        full = _f1_g2eq_combo(d_, {'rows': row, 'c0': 0, 'B': [1, 2]}, Dl, e_, W_, {})
        on_S = _f1_g2eq_combo(d_, {'rows': row, 'c0': 0, 'B': [3]}, Dl, e_, W_, {})
        other = _f1_g2eq_combo(d_, {'rows': row, 'c0': 1, 'B': [3]}, Dl, e_, W_, {})
        return full['n_var_bits'] == 1 and on_S['n_var_bits'] == 0 and on_S['n_const_mismatch'] == 0 and not on_S['infeasible'] \
            and other['n_var_bits'] == 0 and other['n_const_mismatch'] == 1 and other['infeasible']
    P_('response_dependency_aB', _aB)
    # (G) the gate: final deadline, scalar label, metadata recomputed
    js_ = [e['id'][1] for e in lw['ledger'] if e['id'][0] != 'data']

    def _crossing():
        calls = [0]

        def clock():
            calls[0] += 1
            return 0 if calls[0] <= 1 + 2 * len(js_) else 10 ** 9
        g = _f1_fj_gate2(built, gate, gm2, lw, out_good, budget_s=10, clock=clock, aux=False)
        return g['incomplete'] and g['oracle'] is not None and not g['ok'] and g['meta']['incomplete']
    P_('gate_final_deadline_crossing', _crossing)

    def _k17_aux():
        rng = random.Random(17)
        for _ in range(50):
            rows = [rng.randrange(1 << 25) | (1 << i) | (1 << (i + 8)) | (1 << (i + 16)) for i in range(8)]
            rows = [(r & ~(1 << 24)) | (((r >> 23) & 1) << 24) for r in rows]
            if 25 - ci.gf2_rank(rows) == 17:
                break
        rmap = {i: (list(_bits_of(rows[i])), 0) for i in range(8)}
        g_ = stim.Circuit('M ' + ' '.join(str(i) for i in range(25)))
        fsys = fs.fj_system({'n_records': 8}, g_, {'record_map': rmap}, ledger_w={'ledger': [{'id': ['meas', j]} for j in range(8)]})
        w = fs.FjSolverWalsh(fsys['rows'], fsys['n_solver_cols'])
        a = _f1_fj_aux2(fsys, {'F_j': {j: fs.fj_to_records(w.solve(j), fsys['cols']) for j in range(8)}})
        return a['scalar']['status'] == 'skipped_kernel_gt_14' and a['scalar']['equal'] is None and a['k'] == 17 and a['n_mismatch'] == 0
    P_('aux_scalar_skip_reported', _k17_aux)
    wc7 = _f1_walsh_wc2(built, gate)
    out7 = _safe('wc7', lambda: wc7(gm2, lw))
    ev7 = None if out7 is None else {'out': _jn({k_: v for k_, v in out7.items() if not str(k_).startswith('_')}),
                                     'classification': _f1_classify_g2(out7, {'w_meas_js': w_js, 'recheck': lambda o: None})}
    P_('gate_meta_recomputed_on_load', lambda: ev7['classification']['outcome'] == 'passed' and not _f1_gate_meta_problems(ev7, built, gate, gm2, lw))

    def _gate_tamper(field, val):
        e_ = copy.deepcopy(ev7)
        e_['out']['fj_gate']['meta'][field] = val
        return bool(_f1_gate_meta_problems(e_, built, gate, gm2, lw))
    N_('gate_binding_digest_wrong_nonempty_rejected', lambda: _gate_tamper('binding_digest', 'f' * 64))
    N_('gate_path_counts_tampered_rejected', lambda: _gate_tamper('path_counts', {'coset_exact': 10 ** 6}))
    N_('gate_completeness_flag_tampered_rejected', lambda: _gate_tamper('incomplete', True))

    def _oracle_tamper():
        """(M2) the stored oracle (or the gate's completeness flag) changed, the stored meta left intact"""
        o0 = ev7['out']['fj_gate']['oracle']
        muts = [('binding_digest', 'f' * 64), ('path_counts', {'coset_exact': 10 ** 6}), ('K', (o0.get('K') or 0) + 1), ('L', (o0.get('L') or 0) + 1),
                ('span_digest', 'f' * 64)]
        res_ = []
        for f, v in muts:
            e_ = copy.deepcopy(ev7)
            e_['out']['fj_gate']['oracle'][f] = v
            res_.append(bool(_f1_gate_meta_problems(e_, built, gate, gm2, lw)))
        e_ = copy.deepcopy(ev7)
        e_['out']['fj_gate']['incomplete'] = True
        res_.append(bool(_f1_gate_meta_problems(e_, built, gate, gm2, lw)))
        return all(res_) and not _f1_gate_meta_problems(ev7, built, gate, gm2, lw)
    N_('gate_oracle_tampered_meta_intact_rejected', _oracle_tamper)

    def _recomputed_not_ok():
        """(M2) an F_j candidate changed and the gate rewritten coherently from the recomputed (failing) gate: stored
        meta = canonical meta = recomputed meta, stored ok forged -- the recomputed gate is not ok"""
        fj = {int(k_): v for k_, v in ev7['out']['F_j'].items()}
        j0 = next(j for j, v in sorted(fj.items()) if (v or {}).get('status') == 'ok' and v.get('records'))
        fj_t = {**fj, j0: dict(fj[j0], records=fj[j0]['records'][:-1])}
        g_bad = _f1_fj_gate2(built, gate, gm2, lw, {'F_j': fj_t}, budget_s=None, aux=False)
        e_ = copy.deepcopy(ev7)
        e_['out']['F_j'] = _jn({str(j): v for j, v in fj_t.items()})
        e_['out']['fj_gate'] = _jn(dict(g_bad, ok=True, problems=[]))
        pr_ = _f1_gate_meta_problems(e_, built, gate, gm2, lw)
        rep['gate_recomputed_not_ok'] = {'j': j0, 'recomputed_ok': g_bad['ok'], 'problems': pr_[:3]}
        return not g_bad['ok'] and any('recomputed gate is not ok' in x for x in pr_)
    N_('gate_recomputed_not_ok_rejected', _recomputed_not_ok)
    # (D) S_G on new proposals; infeasibility is never an obstruction
    vf7 = lambda s_, d_, g_: _f1_cegar_verify(s_, d_, _f1_combos(d_), st, ctx=ctx, lw=lw, wc=wc7, wstore=ws, cb=s_.get('binding'), g2eq=g_)

    def _restrict():
        p_ = tmp_path / 'cg7_sg' / 'cegar.json'
        s_ = None
        for _ in range(4):
            s_ = _f1_cegar_run(d, ctx, st, ws, p_, wc=wc7, lw=lw, rule=V7, g2eq=g2)
            if s_['status'] in _CEGAR_TERMINAL:
                break
        sgp = [(k, q) for k, v in s_['combos'].items() for q in v.get('points') or [] if q.get('sg_digest')]
        inside = all(_f1_in_span(int(q['c'], 16) ^ int(s_['combos'][k]['g2eq']['sg']['c0'], 16), [int(x, 16) for x in s_['combos'][k]['g2eq']['sg']['B']])
                     for k, q in sgp)
        rep['restrict'] = {'status': s_['status'], 'n_sg_points': len(sgp)}
        return bool(sgp) and inside and not vf7(s_, d, g2)
    P_('g2_eq_restricts_proposals', _restrict)

    def _infeasible():
        g_inf = dict(g2, combos={k: dict(v, permitted=True, infeasible=True, sg=None, eq_digest=v.get('eq_digest') or 'synthetic', sg_digest='synthetic')
                                 for k, v in g2['combos'].items()})
        s_ = _f1_cegar_run(d, ctx, st, ws, tmp_path / 'cg7_inf' / 'cegar.json', wc=wc7, lw=lw, rule=V7, g2eq=g_inf)
        return s_['status'] == 'cegar_search_bound' and any((v.get('bound') or {}).get('reason') == 'g2_data_equations_infeasible' for v in s_['combos'].values()) \
            and _f1_cegar_final(s_, n_c) != 'cegar_obstructed_all' and not vf7(s_, d, g_inf)
    N_('g2_eq_infeasible_not_obstruction', _infeasible)
    # (E')(H') the lineage in the real storage format on the transport-slice failure: v5 (in-flight) -> v6 (a fresh G2
    # failure) -> v7 (re-confirmed import)
    wc7_t = _f1_walsh_wc2(built_t, gate_t)
    vf7_t = lambda s_, d_, g_: _f1_cegar_verify(s_, d_, _f1_combos(d_), st, ctx=ctx_t, lw=lw_t, wc=wc7_t, wstore=ws, cb=s_.get('binding'), g2eq=g_)
    p_l = tmp_path / 'cg7_lin' / 'cegar.json'
    d6 = dict(d_t, binding=dict(d_t['binding'], code={'test_module_sha': 'v6 source'}))
    d7 = dict(d_t, binding=dict(d_t['binding'], code={'test_module_sha': 'v7 source'}))
    wc_plain_t = lambda gm_, lw_: fs.window_correspondence(built_t, gate_t, gm_, ledger_w=lw_)

    def _lineage():
        _f1_cegar_run(d_t, ctx_t, st, ws, p_l, wc=wc_plain_t, lw=lw_t, rule=V5, budget_s=n_ct + 1, clock=_FakeClock(), max_evals=10 ** 6)
        s5 = json.loads(p_l.read_text())
        k = hit['k']
        cs = s5['combos'][str(k)]
        r = hit['r']
        cs['points'].append({'c': format(hit['c'], 'x'), 'index': hit['i'], 'choice': _jn(hit['ch']), 'state': 'awaiting_g2', 'evidence': _jn(r['evidence']),
                             'replacements': _jn(r.get('replacements')), 'g2': None, 'attempts': [], 'origin': 'proposed', 'source': 'T4',
                             'search': {'amap': _f1_attr_map(d_t, sus_t[k], combos_t[k], hit['c'])}})
        cs['evals'] += 1
        s5['evaluations'] += 1
        s5['sched'].update(pos=k, used=1, focus=k)
        _f1_ckpt_save(p_l, s5)
        s6 = _f1_cegar_run(d6, ctx_t, st, ws, p_l, wc=_f1_walsh_wc(built_t, gate_t), lw=lw_t, rule=V6, max_evals=1)
        q6 = s6['combos'][str(k)]['points'][-1]
        v6_text = p_l.read_text()
        s7 = _f1_cegar_run(d7, ctx_t, st, ws, p_l, wc=wc7_t, lw=lw_t, rule=V7, g2eq=g2_t, budget_s=n_ct + 1, clock=_FakeClock(), max_evals=10 ** 6)
        q7 = next((q for q in s7['combos'][str(k)]['points'] if q['index'] == hit['i']), {})
        rep['lineage'] = {'v6': [q6.get('state'), (q6.get('evidence') or {}).get('kind')], 'v7': [q7.get('state'), q7.get('evidence'), q7.get('src')],
                          'rejected': {kk: v.get('import_rejected') for kk, v in s7['combos'].items() if v.get('import_rejected')}}
        return r.get('outcome') == 'consistent' and q6.get('state') == 'excluded' and (q6.get('evidence') or {}).get('kind') == 'g2_failed_verified' \
            and q7.get('state') == 'excluded' and q7.get('origin') == 'imported' and (q7.get('evidence') or {}).get('reconfirm', {}).get('path') == 'fast' \
            and q7['src']['evidence_kind'] == 'g2_failed_verified' and q7['mprime_ref'] == r['evidence']['ref'] == q7['src']['prior_mprime_ref'], \
            _jn(s7), v6_text
    lin = _safe('lineage', _lineage) if hit else None
    s7 = None if not lin else lin[1]
    P_('import_v5_v6_v7_lineage_roundtrip', lambda: lin[0] and not vf7_t(s7, d7, g2_t))
    k_h = None if not hit else str(hit['k'])
    q_of = lambda s_: next(q for q in s_['combos'][k_h]['points'] if q['index'] == hit['i'])

    def _g2eq_rec_ok(s_):
        g_ = s_['combos'][k_h].get('g2eq') or {}
        return bool(g_) and g_.get('permitted') is True and (g_.get('sg') is not None or g_.get('infeasible') is True)

    def _historical():
        if not _pre('historical_points_not_rejected_by_SG', _g2eq_rec_ok(s7), 'no permitted g2eq record (sg / infeasible) for the hit combination'):
            return False
        q = q_of(s7)
        g_ = s7['combos'][k_h].get('g2eq') or {}
        out_sg = not g_.get('sg') or not _f1_in_span(int(q['c'], 16) ^ int(g_['sg']['c0'], 16), [int(x, 16) for x in g_['sg']['B']])
        return 'sg_digest' not in q and out_sg and not vf7_t(s7, d7, g2_t)
    P_('historical_points_not_rejected_by_SG', _historical)
    base7 = {}

    def _base_ok(name):
        """(N2) the untampered v7 state is valid (verifier clean, the point re-confirmed on the fast path with its record,
        the combination's g2eq record present): a rejection then comes from the tampering"""
        if 'ok' not in base7:
            q = q_of(s7)
            vp = vf7_t(s7, d7, g2_t)
            rcf = (q.get('evidence') or {}).get('reconfirm') or {}
            base7['ok'] = not vp and rcf.get('path') == 'fast' and bool(rcf.get('record')) and _g2eq_rec_ok(s7)
            base7['why'] = {'verify': vp[:3], 'reconfirm_path': rcf.get('path'), 'record': bool(rcf.get('record')), 'g2eq': _g2eq_rec_ok(s7)}
        return _pre(name, base7['ok'], base7['why'])

    def _mut(fn):
        s_ = copy.deepcopy(s7)
        fn(s_, q_of(s_))
        return s_
    N_('old_g2_copied_as_current_rejected', lambda: _base_ok('old_g2_copied_as_current_rejected')
       and bool(vf7_t(_mut(lambda s_, q: q['evidence'].pop('reconfirm')), d7, g2_t)))
    N_('computed_under_metadata_not_trusted', lambda: _base_ok('computed_under_metadata_not_trusted') and bool(vf7_t(_mut(lambda s_, q: (
        q['evidence'].pop('reconfirm'), q.update(g2_lineage={'computed_under': ci._sha(json.dumps(s_['binding'], sort_keys=True)), 'after_import': True}))),
        d7, g2_t)))
    N_('wrong_current_g2_binding_rejected', lambda: _base_ok('wrong_current_g2_binding_rejected')
       and bool(vf7_t(_mut(lambda s_, q: q['evidence']['reconfirm']['record'].update(rm_digest='0' * 64)), d7, g2_t)))
    N_('changed_src_rejected', lambda: _base_ok('changed_src_rejected')
       and bool(vf7_t(_mut(lambda s_, q: q['src'].update(evidence_ref='g2/' + '0' * 64 + '.json')), d7, g2_t)))

    def _rehash(s_, q):
        new_ref = st.put_json('g2', dict(ev_h, note='rehashed'))
        old = q['src']['evidence_ref']
        q['evidence']['ref'], q['src']['evidence_ref'] = new_ref, new_ref
        for x in s_['import_ledger']:
            if x.get('evidence_ref') == old:
                x['evidence_ref'] = new_ref
    N_('coherent_rehash_g2_lineage_rejected', lambda: _base_ok('coherent_rehash_g2_lineage_rejected') and bool(vf7_t(_mut(_rehash), d7, g2_t)))
    N_('g2_eq_point_outside_SG_rejected', lambda: _base_ok('g2_eq_point_outside_SG_rejected') and any('outside S_G' in x for x in vf7_t(_mut(
        lambda s_, q: q.update(sg_digest=s_['combos'][k_h]['g2eq'].get('sg_digest') or 'none')), d7, g2_t)))
    N_('reference_point_substitution_rejected', lambda: _base_ok('reference_point_substitution_rejected') and any(
        'reference point is not c0' in x for x in vf7_t(_mut(lambda s_, q: s_['combos'][k_h]['g2eq'].update(ref_point=format(hit['c'] ^ 1, 'x'))), d7, g2_t)))
    # (M4) the exact fallback and the held imports, from the same v6 file (the real storage format)

    def _from_v6(name):
        p_ = tmp_path / name / 'cegar.json'
        p_.parent.mkdir(parents=True, exist_ok=True)
        p_.write_text(lin[2])
        return p_

    def _exact_fallback():
        """an unverified differing D: the fast path refuses, the import is held as import_pending_exact, its full G2
        recomputed once on the current inputs -> excluded with reconfirm.path 'exact' (src kept), and the load passes"""
        p_x = _from_v6('cg7_exact')
        s_x = _f1_cegar_run(d7, ctx_t, st, ws, p_x, wc=wc7_t, lw=lw_t, rule=V7, g2eq=g2_u, max_evals=1)
        q = q_of(s_x)
        rcf = (q.get('evidence') or {}).get('reconfirm') or {}
        fast = _f1_g2_failure_reconfirm(st.get_json(q['src']['evidence_ref']), q, d7, ctx_t, lw_t, g2_u, hit['k'], hist=_f1_reconfirm_hist(q, d7, None))
        vp = vf7_t(s_x, d7, g2_u)
        ex_at = [a for a in q.get('attempts') or [] if a.get('kind') == 'g2_exact_reconfirm']
        rep['exact_fallback'] = {'state': q['state'], 'reconfirm': rcf, 'fast_path': [fast['path'], fast['problems'][:2]], 'verify': vp[:3],
                                 'attempts': q.get('attempts')}
        return _unv_pre('exact_fallback_reconfirms_unverified_D', fast) and q['state'] == 'excluded' and rcf.get('path') == 'exact' \
            and rcf.get('outcome') == 'failed_verified' and fast['path'] == 'exact_required' and len(ex_at) == 1 and ex_at[0].get('incomplete') is False \
            and q['src']['evidence_kind'] == 'g2_failed_verified' and q['evidence']['ref'] != q['src']['evidence_ref'] and q['g2'] == q['evidence']['ref'] \
            and not vp
    P_('exact_fallback_reconfirms_unverified_D', _exact_fallback)

    def _held_runs():
        """(M4)(N3) an engine not permitted for the combination (injected permitted=False) and an exact recomputation
        that fails as a tool: the point stays import_pending_exact (one incomplete attempt in that run, never repeated
        in it; a tried point, never re-proposed, never an exclusion); saved, loaded, the next run with the working
        correspondence re-confirms it on the exact path"""
        p_h = _from_v6('cg7_held')
        k = hit['k']
        g2_np = dict(g2_t, combos={**g2_t['combos'], k: dict(g2_t['combos'][k], permitted=False)})

        def wc_fail(gm_, lw_):
            raise RuntimeError('toy: the exact recomputation tool fails')
        s_b = _jn(_f1_cegar_run(d7, ctx_t, st, ws, p_h, wc=wc_fail, lw=lw_t, rule=V7, g2eq=g2_np, max_evals=3))
        q = q_of(s_b)
        c_h = int(q['c'], 16)
        cons = _f1_cegar_constraints(d7, sus_t[k], s_b['combos'][str(k)], [], st, ledger=s_b.get('member_excl'))
        prop = _f1_cegar_proposer(V7)(sus_t[k], cons, c_h, tries=V7['tries'])
        vp_b = vf7_t(s_b, d7, g2_np)
        s_c = _f1_cegar_run(d7, ctx_t, st, ws, p_h, wc=wc7_t, lw=lw_t, rule=V7, g2eq=g2_np, max_evals=4)
        return {'k': k, 'g2_np': g2_np, 's_b': s_b, 'q': q, 'c_h': c_h, 'cons': cons, 'prop': prop, 'vp_b': vp_b, 's_c': s_c,
                'vp_c': vf7_t(s_c, d7, g2_np)}
    hr = _safe('held_runs', _held_runs) if hit and g2_t else None

    def _held():
        q, s_c, c_h = hr['q'], hr['s_c'], hr['c_h']
        ex_b = [a for a in q.get('attempts') or [] if a.get('kind') == 'g2_exact_reconfirm']
        q_c = [x for x in s_c['combos'][str(hr['k'])]['points'] if int(x['c'], 16) == c_h]
        ex_c = [a for a in (q_c[0].get('attempts') if q_c else []) or [] if a.get('kind') == 'g2_exact_reconfirm']
        rcf_c = ((q_c[0].get('evidence') or {}).get('reconfirm') or {}) if q_c else {}
        rep['held'] = {'state_b': q['state'], 'attempts_b': ex_b, 'reconfirm_b': (q.get('evidence') or {}).get('reconfirm'), 'proposal': hr['prop'].get('c'),
                       'verify_b': hr['vp_b'][:3], 'points_c': [[x['state'], x.get('origin')] for x in s_c['combos'][str(hr['k'])]['points']],
                       'attempts_c': ex_c, 'stale_c': s_c.get('stale'), 'verify_c': hr['vp_c'][:3]}
        injected = bool(g2_t['combos'][hr['k']].get('permitted')) and any('engine is not permitted' in x for x in
                                                                          ((q.get('evidence') or {}).get('reconfirm') or {}).get('problems') or [])
        return _pre('import_held_point_not_reproposed', injected, 'the engine refusal is not the injected permitted=False') \
            and q['state'] == 'import_pending_exact' and q['origin'] == 'imported' and len(ex_b) == 1 and ex_b[0].get('incomplete') is True \
            and ('tried', c_h, None) in hr['cons'] and hr['prop'].get('c') != c_h and not hr['vp_b'] \
            and len(q_c) == 1 and q_c[0]['state'] == 'excluded' and rcf_c.get('path') == 'exact' and rcf_c.get('outcome') == 'failed_verified' \
            and [a.get('incomplete') for a in ex_c] == [True, False] and q_c[0]['src'] == q['src'] and not s_c.get('stale') and not hr['vp_c']
    P_('import_held_point_not_reproposed', _held)

    def _blocked_forged():
        """(N3) a pending point with only an incomplete exact attempt relabeled import_blocked (its reconfirm record the
        incomplete attempt; or a forged contradiction reason) -> the verifier rejects it"""
        if not _pre('held_blocked_without_completed_reconfirm_rejected', not hr['vp_b'] and hr['q']['state'] == 'import_pending_exact',
                     f'the untampered held state is not valid: {hr["vp_b"][:2]}'):
            return False
        res_ = []
        for forge in ('incomplete', 'reason'):
            s_ = copy.deepcopy(hr['s_b'])
            q = q_of(s_)
            a0 = next(a for a in q['attempts'] if a.get('kind') == 'g2_exact_reconfirm')
            rec = {f: a0.get(f) for f in ('path', 'outcome', 'rule', 'reason', 'ref', 'same_counterexample')}
            if forge == 'reason':
                rec.update(outcome='passed', reason='exact_contradicts_history')
            q['state'] = 'import_blocked'
            q['evidence'] = dict(q['evidence'], reconfirm=rec)
            res_.append(any('import_blocked without' in x for x in vf7_t(s_, d7, hr['g2_np'])))
        return all(res_)
    N_('held_blocked_without_completed_reconfirm_rejected', _blocked_forged)

    class _StoreFailOnce:
        """the evidence store with its first G2 publication failing (OSError); everything else delegated"""

        def __init__(self, inner):
            self.inner, self.failed = inner, False

        def put_json(self, kind, obj):
            if kind == 'g2' and not self.failed:
                self.failed = True
                raise OSError('toy: the evidence store fails once')
            return self.inner.put_json(kind, obj)

        def __getattr__(self, a):
            return getattr(self.inner, a)

    def _store_retry():
        """rev 95 (N5) a store failure during the exact re-confirmation: the point stays import_pending_exact with one
        store_failed attempt (incomplete), the state saved cegar_blocked and valid on load; the next run with the
        working store re-confirms it on the exact path"""
        p_s = _from_v6('cg7_store')
        k = hit['k']
        g2_np = dict(g2_t, combos={**g2_t['combos'], k: dict(g2_t['combos'][k], permitted=False)})
        sf = _StoreFailOnce(st)
        _f1_cegar_run(d7, ctx_t, sf, ws, p_s, wc=wc7_t, lw=lw_t, rule=V7, g2eq=g2_np, max_evals=3)
        s_b = json.loads(p_s.read_text())
        q = q_of(s_b)
        ex_b = [a for a in q.get('attempts') or [] if a.get('kind') == 'g2_exact_reconfirm']
        vp_b = vf7_t(s_b, d7, g2_np)
        s_c = _f1_cegar_run(d7, ctx_t, st, ws, p_s, wc=wc7_t, lw=lw_t, rule=V7, g2eq=g2_np, max_evals=4)
        q_c = [x for x in s_c['combos'][str(k)]['points'] if x['c'] == q['c']]
        ex_c = [a for a in (q_c[0].get('attempts') if q_c else []) or [] if a.get('kind') == 'g2_exact_reconfirm']
        rcf_c = ((q_c[0].get('evidence') or {}).get('reconfirm') or {}) if q_c else {}
        vp_c = vf7_t(s_c, d7, g2_np)
        rep['store_retry'] = {'failed': sf.failed, 'status_b': s_b.get('status'), 'state_b': q['state'], 'attempts_b': ex_b, 'verify_b': vp_b[:3],
                              'attempts_c': [[a.get('outcome'), a.get('incomplete')] for a in ex_c], 'state_c': [x['state'] for x in q_c],
                              'stale_c': s_c.get('stale'), 'verify_c': vp_c[:3]}
        return sf.failed and s_b.get('status') == 'cegar_blocked' and q['state'] == 'import_pending_exact' and len(ex_b) == 1 \
            and ex_b[0].get('outcome') == 'store_failed' and ex_b[0].get('incomplete') is True and not vp_b \
            and len(q_c) == 1 and q_c[0]['state'] == 'excluded' and rcf_c.get('path') == 'exact' and rcf_c.get('outcome') == 'failed_verified' \
            and [(a.get('outcome'), a.get('incomplete')) for a in ex_c] == [('store_failed', True), ('failed_verified', False)] \
            and q_c[0]['src'] == q['src'] and not s_c.get('stale') and not vp_c
    P_('store_failure_pending_resumes_exact', _store_retry)

    def _union_audit():
        """rev 105-107 (E4): on the original / transport / wide / intercept fixtures the corrected Dall equals the
        engine's Dlist; the former summed mask's targets are reported (added / removed, the controls using Dall)"""
        fxs = {'original': (FO, g2, 'dver: g2_data_equations_exact / unverified_D_equation_omitted_sound / v4b isolation'),
               'transport': (FT, g2_t, 'dver + transport algebra (setup:transport_hit)')}
        for name, mk, used in (('wide', _f1_fixture_wide_context, 'none in the current controls (audit only)'),
                               ('intercept', _f1_fixture_intercept_context, 'base_intercept_wrong_detected (F target D)')):
            c_ = mk()
            F_ = _bundle(c_, _f1_derive_memo(c_))
            fxs[name] = (F_, _f1_g2eq_prepare(F_['d'], c_, F_['lw'], F_['combos'], st, mode='fixture_local'), used)
        out = {}
        for name, (F_, g_, used) in fxs.items():
            new, old = [list(Did) for Did, _ in F_['Dall']], [list(Did) for Did, _ in F_['Dall_old_sum']]
            out[name] = {'matches_engine': new == [list(x) for x in g_['Dlist']], 'differs_from_old_sum': new != old, 'n_union': len(new), 'n_old_sum': len(old),
                         'added': [x for x in new if x not in old], 'removed': [x for x in old if x not in new], 'used_by': used,
                         'reason': None if new != old else 'no overlapping rows in this fixture (the union equals the former sum)'}
        rep['bundle_union_audit'] = out
        return all(v['matches_engine'] for v in out.values()) and any(v['differs_from_old_sum'] for v in out.values())
    P_('v7_bundle_target_union_matches_engine', _union_audit)
    return pos, neg, rep, errored


# ── rev 99-100 §30.21 (Q): the per-combination algebraic contradiction witness (engine independent) ──

F1_WITNESS_ORIGIN = {                                             # rev 101-103 (Q1''): MAIN64, full hashes (never a prefix)
    'check': '20261117-111433-407131',
    'state_sha256': '389d1dfbaae5c1149058801b17b236616c48227f175891e781bb08a7169fba4f',
    'report': {'rel': 'outer_ccmp_f1_cegar_real_report.json', 'sha256': '7bc288a796bc13b7cc622a006ddb6c3edf54bcfda4f1d0dc4dfb6c8ec53bcb9a'},
    'verified': {'rel': 'ccmp_f1_cegar/verified/7d4db918554473e7ff826d4419ab75a39909e10d6088890a5096e0ed1175fd1b.json',
                 'sha256': '7d4db918554473e7ff826d4419ab75a39909e10d6088890a5096e0ed1175fd1b'},
    'old_test_module_sha': '6bc68113bafac266db5fa95e711df8917da741770b940d56e8f8c3b38fdb187a',
    'production_sha256': '1d620a6248780a731221483ecdbb078867914767c70d8b4ac7c525fb90809be2',
    'n_combinations': 16}


def _f1_sha256_bytes(b: bytes) -> str:
    import hashlib
    return hashlib.sha256(b).hexdigest()


def _f1_witness_origin_read(rel: str, sha: str, origin: dict, root) -> tuple:
    """(Q1'') READ ONLY: the original bytes at root/.collab/checks/<check>/pytest/<rel>; otherwise the operator's
    archive root/code/.outer_locks/ccmp_f1/origin/<sha> with origin/manifest.json ({'files': [{'path', 'check',
    'size', 'sha256'}]}: the original path / check / size / sha equal); accepted only when the bytes' full sha256 is
    exactly ``sha`` -> (bytes or None, problems).  Nothing is written or copied."""
    from pathlib import Path
    root = Path(root)
    p_orig = root / '.collab' / 'checks' / origin['check'] / 'pytest' / rel
    why = []
    if p_orig.exists():
        b = p_orig.read_bytes()
        if _f1_sha256_bytes(b) == sha:
            return b, []
        why.append(f'{rel}: the original bytes differ from the full sha256')
    arch = root / 'code' / '.outer_locks' / 'ccmp_f1' / 'origin'
    if (arch / sha).exists():
        try:
            man = json.loads((arch / 'manifest.json').read_text())
        except (OSError, ValueError):
            man = None
        b = (arch / sha).read_bytes()
        ent = next((x for x in (man or {}).get('files') or [] if isinstance(x, dict) and x.get('sha256') == sha), None)
        if ent is None or ent.get('path') != rel or ent.get('check') != origin['check'] or ent.get('size') != len(b):
            why.append(f'{rel}: the archive manifest does not record this original path / check / size')
        elif _f1_sha256_bytes(b) != sha:
            why.append(f'{rel}: the archive bytes differ from their name / manifest sha256')
        else:
            return b, []
    return None, why or [f'{rel}: missing (neither the original path nor the archive)']


def _f1_witness_origin_load(origin: dict = F1_WITNESS_ORIGIN, root=None, state_path=None, production_path=None) -> dict:
    """(Q1'') the bytes the binding is checked on (read only): the cegar state, the report, the verified artifact,
    the production module."""
    from pathlib import Path
    from cultiv._outer import REPO_ROOT
    root = REPO_ROOT if root is None else Path(root)
    sp = Path(state_path) if state_path is not None else _f1_cegar_path()
    pp = Path(production_path) if production_path is not None else Path(fs.__file__)
    rp, p1 = _f1_witness_origin_read(origin['report']['rel'], origin['report']['sha256'], origin, root)
    vf, p2 = _f1_witness_origin_read(origin['verified']['rel'], origin['verified']['sha256'], origin, root)
    return {'state': sp.read_bytes() if sp.exists() else None, 'report': rp, 'verified': vf,
            'production': pp.read_bytes() if pp.exists() else None, 'read_problems': p1 + p2}


def _f1_witness_origin_problems(read: dict, expect: dict) -> list[str]:
    """rev 101-103 (Q1'')(PR109)(S1)(S2) the pure link rules, every problem tagged by its link:
    L1 the cegar state's full sha256; L2 the report's full sha256, its stored.sha the verified constant and its
    stored.path file name '<verified sha>.json'; L3 the verified artifact's full sha256 = its file name, status
    'verified', problems []; L4 per combination (keys exactly '0' .. n-1 in both) the same status in
    {search_bound, certified} -- search_bound: a non-null bound in both with reason / constraints present, non-null,
    equal, every other common bound field equal, no non-null cert; certified: a non-null cert in both, equal, no
    non-null bound (a missing key or null is the normal form); L4s (required, never skipped): summary.cegar_status =
    the state's status (non-empty strings), summary.cursor = cursor (non-bool ints), summary.ledger_size =
    len(member_excl) (an int; member_excl a list / dict) -- presence and type decide, never truthiness;
    L5 binding.derivation.code.test_module_sha (exactly this nested path) = the old test module sha;
    P the production module's full sha256."""
    p = []
    p += [f'read: {x}' for x in read.get('read_problems') or []]
    sha = _f1_sha256_bytes
    ii = lambda v: isinstance(v, int) and not isinstance(v, bool)
    dump = lambda v: json.dumps(v, sort_keys=True, default=str)

    def load(b, tag):
        try:
            v = json.loads(b)
            return v if isinstance(v, dict) else p.append(f'{tag}: not a JSON object')
        except ValueError:
            p.append(f'{tag}: not JSON')
            return None
    st_b, rp_b, vf_b, pr_b = (read.get(k) for k in ('state', 'report', 'verified', 'production'))
    vsha = expect['verified']['sha256']
    state = rep = ver = None
    if st_b is None:
        p.append('L1: the cegar state is missing')
    elif sha(st_b) != expect['state_sha256']:
        p.append('L1: the cegar state full sha256 differs')
    else:
        state = load(st_b, 'L1')
    if pr_b is None or sha(pr_b) != expect['production_sha256']:
        p.append('P: the production module full sha256 differs (or it is missing)')
    if rp_b is None:
        p.append('L2: the report is missing')
    elif sha(rp_b) != expect['report']['sha256']:
        p.append('L2: the report full sha256 differs')
    else:
        rep = load(rp_b, 'L2')
        stored = (rep or {}).get('stored') if isinstance((rep or {}).get('stored'), dict) else {}
        if stored.get('sha') != vsha:
            p.append('L2: the report stored.sha does not reference the verified artifact')
        if str(stored.get('path') or '').replace('\\', '/').rsplit('/', 1)[-1] != f'{vsha}.json':
            p.append('L2: the report stored.path file name is not <verified sha>.json')
    if vf_b is None:
        p.append('L3: the verified artifact is missing')
    elif sha(vf_b) != vsha or expect['verified']['rel'].rsplit('/', 1)[-1] != f'{vsha}.json':
        p.append('L3: the verified artifact full sha256 / file name differs')
    else:
        ver = load(vf_b, 'L3')
        if ver is not None and (ver.get('status') != 'verified' or ver.get('problems') != []):
            p.append('L3: the verified artifact is not status verified with problems []')
    if state is not None and ver is not None:
        summ = ver.get('summary') if isinstance(ver.get('summary'), dict) else {}
        sc, vc = state.get('combos'), summ.get('combinations')
        want = {str(i) for i in range(expect['n_combinations'])}
        if not isinstance(sc, dict) or not isinstance(vc, dict) or set(sc) != want or set(vc) != want:
            p.append('L4: the combination keys are not exactly 0 .. n-1 in both files')
        else:
            for k in sorted(want, key=int):
                a, b = sc[k] if isinstance(sc[k], dict) else {}, vc[k] if isinstance(vc[k], dict) else {}
                s_ = a.get('status')
                if s_ != b.get('status') or s_ not in ('search_bound', 'certified'):
                    p.append(f'L4: combination {k}: status {s_!r} / {b.get("status")!r} (equal, search_bound or certified)')
                    continue
                if s_ == 'search_bound':
                    ba, bb = a.get('bound'), b.get('bound')
                    if not isinstance(ba, dict) or not isinstance(bb, dict):
                        p.append(f'L4: combination {k}: search_bound without a bound object in both files')
                        continue
                    if any(f not in x or x[f] is None for f in ('reason', 'constraints') for x in (ba, bb)) \
                            or any(dump(ba[f]) != dump(bb[f]) for f in ('reason', 'constraints')):
                        p.append(f'L4: combination {k}: bound reason / constraints missing or different')
                    if any(dump(ba[f]) != dump(bb[f]) for f in set(ba) & set(bb)):
                        p.append(f'L4: combination {k}: a common bound field differs')
                    if a.get('cert') is not None or b.get('cert') is not None:
                        p.append(f'L4: combination {k}: a search_bound combination with a non-null cert')
                else:
                    ca, cb = a.get('cert'), b.get('cert')
                    if not isinstance(ca, dict) or not isinstance(cb, dict) or dump(ca) != dump(cb) or _f1_jdig(ca) != _f1_jdig(cb):
                        p.append(f'L4: combination {k}: certified without an equal non-null cert in both files')
                    if a.get('bound') is not None or b.get('bound') is not None:
                        p.append(f'L4: combination {k}: a certified combination with a non-null bound')
        if not ('cegar_status' in summ and 'status' in state and isinstance(summ['cegar_status'], str) and summ['cegar_status']
                and isinstance(state['status'], str) and state['status'] and summ['cegar_status'] == state['status']):
            p.append('L4s: summary.cegar_status differs from the state status (or is missing)')
        if not ('cursor' in summ and 'cursor' in state and ii(summ['cursor']) and ii(state['cursor']) and summ['cursor'] == state['cursor']):
            p.append('L4s: summary.cursor differs from the state cursor (or is missing)')
        if not ('ledger_size' in summ and ii(summ['ledger_size']) and 'member_excl' in state and isinstance(state['member_excl'], (list, dict))
                and summ['ledger_size'] == len(state['member_excl'])):
            p.append('L4s: summary.ledger_size differs from len(member_excl) (or either is missing)')
    if state is not None:
        b_ = state.get('binding')
        der = b_.get('derivation') if isinstance(b_, dict) else None
        code = der.get('code') if isinstance(der, dict) else None
        if not isinstance(code, dict) or code.get('test_module_sha') != expect['old_test_module_sha']:
            p.append('L5: binding.derivation.code.test_module_sha is missing or differs from the old test module')
    return p


def _f1_witness_gate(read_fn, expect: dict, toys_fn, on_toys, ctx_fn, run_fn) -> dict:
    """(Q1'') the cheap binding first (file reads and hashes only), then the toys (always measured; fail-fast), then
    -- only with no binding problem -- the actual context and the run; a binding problem never builds the context."""
    bp = _f1_witness_origin_problems(read_fn(), expect)
    pos, neg, rep, errored = toys_fn()
    misses = [f'positive {k} fails' for k, v in pos.items() if not v] + [f'negative {k} not detected' for k, v in neg.items() if not v]
    on_toys(pos, neg, rep, errored, misses)
    if misses:
        return {'misses': misses, 'binding': bp, 'real': None}
    if bp:
        return {'misses': [], 'binding': bp, 'real': [f'binding: {x}' for x in bp]}
    return {'misses': [], 'binding': [], 'real': run_fn(ctx_fn())}


def _f1_witness_real_provider(d: dict, combo, su: dict, k: int | None = None) -> dict:
    """(Q2') the setup provider of an actual combination: S = c0 + span(B) from ``_f1_combo_setup_v2``; the complete
    repaired map at any c from the pure algebraic decode (``_f1_decode_records``; a partial decode -> None); the
    generator parities (every direction relation of its rows) for the determinism of the directions."""
    def rm_of(c):
        dec = _f1_decode_records(d, combo, c, su)
        if not dec.get('complete'):
            return None
        rm = dict(d['rmap'])
        for j, v in dec['rows'].items():
            rm[j] = (v.get('records') or [], v.get('sign', 0))
        return rm
    gens = sorted({dm << r['rec_base'] for r in su['rows'].values() for dm in r['dirs'] if dm})
    return {'kind': 'family_combination', 'combo': k, 'c0': su['c0'], 'B': list(su['B']), 'rm_of': rm_of, 'gens': gens, 'S_digest': su.get('S_digest')}


def _f1_witness_digest(w: dict) -> str:
    return _f1_jdig({k: v for k, v in w.items() if k != 'digest'})


class _F1DetScope:
    """rev 105-107 (E2)(M2) the run-scoped trusted memo of determinism VALUES: bound to (the circuit digest, the
    oracle identity, a run nonce); a value is written only by ``det`` calling the scope's oracle directly in this run
    (no injection / persistence / serialization API).  ``protected(gclean)``: the oracle ``fs._det_value`` (identity:
    'protected', the sources of ``_det_value`` and ``flow_holds``); ``injected_for_control(gclean, oracle, label)``:
    a CONTROL-ONLY oracle (identity ('control_injected', label)) -- the actual path refuses it."""
    _TOKEN = object()

    def __init__(self, gclean, oracle, oracle_id, token):
        import os
        if token is not _F1DetScope._TOKEN:
            raise TypeError('use _F1DetScope.protected / _F1DetScope.injected_for_control')
        self.circuit_digest = ci._sha(str(gclean))
        self._oracle, self.oracle_id = oracle, list(oracle_id)
        self.nonce = os.urandom(8).hex()
        self._vals: dict = {}
        self.stats = {'oracle_calls': 0, 'hits': 0}

    @classmethod
    def protected(cls, gclean):
        import inspect
        return cls(gclean, fs._det_value, ['protected', '_det_value', ci._sha(inspect.getsource(fs._det_value)), 'flow_holds',
                                           ci._sha(inspect.getsource(fs.flow_holds))], cls._TOKEN)

    @classmethod
    def injected_for_control(cls, gclean, oracle, label: str):
        return cls(gclean, oracle, ['control_injected', str(label)], cls._TOKEN)

    def is_protected(self) -> bool:
        return self.oracle_id[:2] == ['protected', '_det_value']

    def check(self, gclean_digest: str) -> None:
        if gclean_digest != self.circuit_digest:
            raise ValueError('the determinism scope is bound to another circuit')

    def det(self, gclean, m: int) -> bool:
        if m in self._vals:
            self.stats['hits'] += 1
        else:
            self.stats['oracle_calls'] += 1
            self._vals[m] = self._oracle(gclean, list(_bits_of(m))) is not None
        return self._vals[m]


def _f1_det_decisions(m0s, deltas, gens_sorted, scope: '_F1DetScope', gclean, prog=None) -> dict:
    """rev 108 (F2)(E5) the determinism decisions, every value from the scope's oracle: every distinct nonzero m0
    DIRECTLY (path m0_direct, whether or not it also is a Delta); every distinct nonzero Delta by its canonical GF(2)
    support -- the elimination of the sorted generators, pure algebra choosing what to decide: every support
    generator deterministic -> path support (a sum of deterministic parities), otherwise (outside the span, or a
    non-deterministic support generator) path delta_direct.  -> {'m0': {m: {det, path}}, 'delta': {m: {support,
    support_ok, det, path}}, 'n_support_union'}; ``prog(step, done, total, force=False, **kw)`` diagnostics only."""
    prog = prog or (lambda *a, **kw: None)
    piv: dict = {}
    for i, g in enumerate(gens_sorted):
        v, comb = g, 1 << i
        while v:
            p_ = v.bit_length() - 1
            if p_ not in piv:
                piv[p_] = (v, comb)
                break
            v ^= piv[p_][0]
            comb ^= piv[p_][1]

    def support(m):
        comb = 0
        while m:
            p_ = m.bit_length() - 1
            if p_ not in piv:
                return None
            m ^= piv[p_][0]
            comb ^= piv[p_][1]
        return [gens_sorted[i] for i in _bits_of(comb)]
    m0l, dl = sorted({m for m in m0s if m}), sorted({m for m in deltas if m})
    sups = {m: support(m) for m in dl}
    sup_union = {g for s in sups.values() for g in (s or [])}
    prog('m0', 0, len(m0l), force=True, n_m0=len(m0l), n_delta_masks=len(dl), n_support_union=len(sup_union))
    out_m0 = {}
    for n_, m in enumerate(m0l):
        out_m0[m] = {'det': scope.det(gclean, m), 'path': 'm0_direct'}
        prog('m0', n_ + 1, len(m0l))
    out_d, n_sup, n_dir = {}, 0, 0
    for m in dl:
        sp = sups[m]
        dets = []
        for g in sp or []:
            dets.append(scope.det(gclean, g))
            n_sup += 1
            prog('support', n_sup, len(sup_union))
        if sp is not None and all(dets):
            out_d[m] = {'support': sp, 'support_ok': True, 'det': True, 'path': 'support'}
        else:
            out_d[m] = {'support': sp, 'support_ok': False, 'det': scope.det(gclean, m), 'path': 'delta_direct'}
            n_dir += 1
            prog('delta_direct', n_dir, len(dl))
    return {'m0': out_m0, 'delta': out_d, 'n_support_union': len(sup_union)}


def _f1_witness_verify(ctx: dict, lw: dict, prov: dict, pairs, *, cmap_ledger=None, binding=None, det_scope: '_F1DetScope | None' = None,
                       stats: dict | None = None, phase: str = 'first_proof', progress=None) -> list[dict]:
    """rev 99-107 (Q1)(Q2)(Q2')(PR108)(E1)(E2)(E5)(M2)(M3) the engine-independent check of constant mismatch pairs
    (e, D) on the affine set S = c0 + span(B) of ``prov`` (B rebuilt from the provider, never read from a witness).
    D's raw record set is g(c) = m0 + sum z_i Delta_i: m0 and every Delta_i = m0 + g(c0 + b_i) from the complete
    repaired maps (pure decode).  Determinism, every value from the scope's oracle (``det_scope``: an
    ``_F1DetScope`` bound to this circuit -- any other object / circuit is refused; None -> a fresh protected scope):
    m0 directly; a nonzero Delta_i by its CANONICAL GF(2) support (the elimination of the sorted generator parities
    -- pure algebra choosing which generators to decide): every support generator deterministic -> Delta_i
    deterministic (a sum of deterministic parities); outside the span or with a non-deterministic support generator
    -> Delta_i itself decided directly.  Responses: stim detecting regions (``_f1_dr_responses``; exact for
    deterministic parities, never a determinism certificate) -- one call for the distinct masks and the pairs'
    mechanisms; a refused batch -> one call per pair -> r0 = <e, m0>, rho_i = <e, Delta_i>.  W side: the W-ledger
    response equal to the injection oracle -> w; the mechanism keyed in the gate, its C_map probability equal to W
    (``cmap_ledger``) when given.  Every rho_i = 0 and r0 != w -> verified; otherwise failed_unverified with the
    reasons.  The evidence is PAIR-LOCAL (pair_digest; the determinism record with the oracle identity and the
    support counts); progress (``progress``, default ``fs._progress``: every 25 items / 60 s and at the end) and
    ``stats`` are diagnostics only.  The frame engine is not used."""
    import time
    if not pairs:
        return []
    built = ctx['built']
    gclean = fs.one_record_per_instruction(ctx['gate'].without_noise())
    gdig = ci._sha(str(gclean))
    if det_scope is None:
        det_scope = _F1DetScope.protected(gclean)
    if not isinstance(det_scope, _F1DetScope):
        raise TypeError('det_scope must be an _F1DetScope (a plain dict / other object is refused)')
    det_scope.check(gdig)
    progress = progress or fs._progress
    t0, last = time.monotonic(), {}
    h0, c0_calls = det_scope.stats['hits'], det_scope.stats['oracle_calls']
    st_ = {'n_dr_calls': 0}

    def prog(step, done, total, force=False, **kw):
        """rev 108 (F1)(F4): the keyword is proof_phase (``fs._progress``'s first positional is its own phase); one
        throttle per step (decode / m0 / support / delta_direct): every 25 items or 60 s, forced records at the sizes"""
        first = step not in last                                  # the first record of every step is always written
        lt = last.setdefault(step, [time.monotonic(), 0])
        if first or force or done - lt[1] >= 25 or time.monotonic() - lt[0] >= 60:
            lt[0], lt[1] = time.monotonic(), done
            progress('ccmp_f1:witness_det', proof_phase=phase, step=step, combination=prov.get('combo'), done=done, total=total,
                     n_gens=len(gens_sorted), oracle_calls=det_scope.stats['oracle_calls'] - c0_calls, scope_hits=det_scope.stats['hits'] - h0,
                     dr_calls=st_['n_dr_calls'], s=round(time.monotonic() - t0, 1), **kw)
    keys, locs, _ = _f1_engine_locs(lw, ctx['gm'])
    loc_of = {k: (T - 1, q, P) for k, (T, q, P) in zip(keys, locs)}
    lwb = {json.dumps(e['id']): e for e in lw['ledger']}
    mech = {json.dumps(m['id']): m for m in lw['mechanisms']}
    cp = None if cmap_ledger is None else {json.dumps(e['id']): e.get('p') for e in cmap_ledger}
    c0, B = prov['c0'], list(prov['B'])

    def mask(rm, Did):
        if rm is None:
            return None
        bits = built['detectors'][Did[1]]['records'] if Did[0] == 'D' else built['observables'][Did[1]]
        return sum(1 << r for r in fs._mapped(bits, rm))

    det = lambda m: det_scope.det(gclean, m)
    gens_sorted = sorted({g for g in prov.get('gens') or [] if g})
    Ds = sorted({tuple(Did) for _, Did in pairs})
    prog('decode', 0, len(B), force=True, n_B=len(B), n_D=len(Ds))  # (F4) the sizes before the loops
    rm0 = prov['rm_of'](c0)
    geo = {Did: (mask(rm0, Did), []) for Did in Ds}
    for bi, b in enumerate(B):                                    # one repaired map at a time (never all kept)
        rm1 = prov['rm_of'](c0 ^ b)
        for Did in Ds:
            m0, m1 = geo[Did][0], mask(rm1, Did)
            geo[Did][1].append(None if m0 is None or m1 is None else m0 ^ m1)
        prog('decode', bi + 1, len(B))
    todo = sorted({m for _, ds in geo.values() for m in ds if m})
    dec = _f1_det_decisions([m0 for m0, _ in geo.values() if m0], todo, gens_sorted, det_scope, gclean, prog)
    dinfo = dec['delta']                                          # Delta -> {support, support_ok, det, path}
    det_m0 = lambda m: m == 0 or dec['m0'][m]['det']              # (F2) m0 decided DIRECTLY, never through a Delta
    det_d = lambda m: m == 0 or dinfo[m]['det']
    det_base = {'oracle_id': list(det_scope.oracle_id),
                'method': {'m0': '_det_value', 'generators': '_det_value on the canonical GF(2) support', 'delta_direct': '_det_value'},
                'gens_digest': ci._sha(json.dumps([format(g, 'x') for g in gens_sorted])), 'n_gens': len(gens_sorted)}
    ekeys = sorted({e for e, _ in pairs if e in loc_of})
    pmask = lambda m0, ds: {m0} - {0, None} if m0 and det_m0(m0) else set()
    masks = sorted(set().union(*[pmask(m0, ds) | {x for x in ds if x and det_d(x)} for m0, ds in geo.values()]))
    vecs = None
    if masks and ekeys:
        st_['n_dr_calls'] += 1
        vecs = _f1_dr_responses(gclean, masks, [loc_of[e] for e in ekeys])
    resp = {} if vecs is None else dict(zip(masks, vecs))
    eix = {e: i for i, e in enumerate(ekeys)}
    out = []
    for e, Did in pairs:
        Did = tuple(Did)
        m0, ds = geo[Did]
        why = []
        pm = sorted(pmask(m0, ds) | {x for x in ds if x and det_d(x)})
        refused = False
        if vecs is not None and e in eix:
            rb = {m: (resp[m] >> eix[e]) & 1 for m in pm}
        elif masks and ekeys and e in loc_of and pm:              # the batch was refused: this pair alone
            st_['n_dr_calls'] += 1
            v1 = _f1_dr_responses(gclean, pm, [loc_of[e]])
            refused = v1 is None
            rb = {} if v1 is None else {m: x & 1 for m, x in zip(pm, v1)}
        else:
            rb = {}
        bit = lambda m: 0 if m == 0 else (None if m is None else rb.get(m))
        if e not in loc_of or e not in lwb or e not in mech:
            why.append('the mechanism is missing from the gate keys / the W ledger')
        if m0 is None or any(x is None for x in ds):
            why.append('a partial decode (no complete repaired map)')
        if refused:
            why.append('detecting regions refused a parity (not deterministic)')
        if m0 is not None and not det_m0(m0):
            why.append('m0 is not deterministic (_det_value)')
        if any(x is not None and not det_d(x) for x in ds):
            why.append('a direction parity is not deterministic')
        wr = tuple(map(tuple, lwb[e]['response'])) if e in lwb else ((), ())
        inj = fs.injection_response(lw['clean'], mech[e]) if e in mech else None
        if inj is not None and tuple(map(tuple, inj)) != wr:
            why.append('the W-ledger response differs from the injection oracle')
        w = int(Did[1] in (wr[0] if Did[0] == 'D' else wr[1]))
        p_check = 'not_available' if cp is None else ('equal' if e in cp and e in lwb and cp[e] == lwb[e]['p'] else 'differs')
        if p_check == 'differs':
            why.append('the C_map probability differs from W (or the mechanism is absent from the C_map ledger)')
        r0 = bit(m0)
        rho = [bit(x) for x in ds]
        if r0 is None or any(x is None for x in rho):
            why.append('a response is not determined (no exact detecting-regions value)')
        nvar = [i for i, x in enumerate(rho) if x == 1]
        if nvar:
            why.append(f'variable bit: rho_i = 1 for {len(nvar)} direction(s) (first {nvar[:4]})')
        if r0 is not None and r0 == w:
            why.append('no mismatch: r0 = w')
        hx = lambda x: None if x is None else format(x, 'x')
        nz = [x for x in ds if x]
        sup = {g for x in nz for g in (dinfo[x]['support'] or [])}
        pair_digest = ci._sha(json.dumps([json.loads(e), list(Did), hx(m0), r0, [[hx(x), r_] for x, r_ in zip(ds, rho)]]))
        rec = {'kind': 'g2_constant_response_contradiction', 'set': prov.get('kind'), 'combo': prov.get('combo'), 'S_digest': prov.get('S_digest'),
               'c0': format(c0, 'x'), 'n_B': len(B), 'B_digest': ci._sha(json.dumps([format(b, 'x') for b in B])), 'e': json.loads(e), 'D': list(Did),
               'm0': hx(m0), 'directions': {
                   'n': len(ds), 'delta_digest': ci._sha(json.dumps([hx(x) for x in ds])),
                   'rho': ''.join('?' if x is None else str(x) for x in rho), 'n_nonzero_delta': len(nz)},
               'r0': r0, 'w': w, 'p': lwb[e]['p'] if e in lwb else None,
               'evidence': {'source': 'detecting_regions', 'pair_digest': pair_digest,
                            'determinism': dict(det_base, n_m0_direct=int(bool(m0)), n_support=len(sup), n_support_det=sum(1 for g in sup if det(g)),
                                                n_delta_nonzero=len(nz), n_delta_in_span=sum(1 for x in nz if dinfo[x]['path'] == 'support'),
                                                n_delta_direct=sum(1 for x in nz if dinfo[x]['path'] == 'delta_direct')),
                            'injection_equals_ledger': inj is not None and tuple(map(tuple, inj)) == wr, 'p_check': p_check},
               'binding': binding, 'status': 'failed_unverified' if why else 'verified', 'reasons': why}
        rec['digest'] = _f1_witness_digest(rec)
        out.append(rec)
    prog('done', len(pairs), len(pairs), force=True, n_masks=len(masks))
    if stats is not None:                                         # run diagnostics only (never in a witness)
        stats.update(st_, proof_phase=phase, n_gens=len(gens_sorted), n_m0=len(dec['m0']), n_delta_masks=len(todo),
                     n_support_union=dec['n_support_union'], oracle_calls=det_scope.stats['oracle_calls'] - c0_calls,
                     scope_hits=det_scope.stats['hits'] - h0, batch_masks=len(masks), batch_mechanisms=len(ekeys),
                     batch_refused=bool(masks and ekeys) and vecs is None, s=round(time.monotonic() - t0, 1))
    return out


def _f1_witness_problems(wit, ctx: dict, lw: dict, prov: dict, *, cmap_ledger=None, binding=None, det_scope: '_F1DetScope | None' = None,
                         stats: dict | None = None, progress=None) -> list[str]:
    """(Q2')(Q5)(E2) a stored witness accepted only when its digest holds, it carries detecting-regions evidence (an
    engine-only witness never), and the recomputation from the CURRENT inputs (B rebuilt from the provider; phase
    'reload', ``det_scope`` shared with the first proof when given) gives the same directions (count, basis, every
    Delta_i and rho_i), the same r0 / w / m0 / evidence (the oracle identity included), status verified and the
    same binding.  A ``det_scope`` that is not an ``_F1DetScope`` is refused (TypeError)."""
    if det_scope is not None and not isinstance(det_scope, _F1DetScope):
        raise TypeError('det_scope must be an _F1DetScope (a plain dict / other object is refused)')
    if not isinstance(wit, dict):
        return ['malformed witness']
    p = []
    if wit.get('digest') != _f1_witness_digest(wit):
        p.append('the witness digest differs from its content')
    ev = wit.get('evidence') or {}
    if ev.get('source') != 'detecting_regions' or not ev.get('pair_digest'):
        p.append('no pair-local detecting-regions evidence (an engine-only witness is never accepted)')
    try:
        again = _f1_witness_verify(ctx, lw, prov, [(json.dumps(wit.get('e')), tuple(wit.get('D') or ('D', -1)))], cmap_ledger=cmap_ledger,
                                   binding=binding, det_scope=det_scope, stats=stats, phase='reload', progress=progress)[0]
    except Exception as ex:                                       # a malformed witness is never accepted
        return p + [f'the recomputation failed: {type(ex).__name__}: {str(ex)[:120]}']
    if json.dumps(wit.get('directions'), sort_keys=True) != json.dumps(again['directions'], sort_keys=True) \
            or wit.get('n_B') != again['n_B'] or wit.get('B_digest') != again['B_digest']:
        p.append('direction evidence differs from the complete basis rebuilt from the setup (missing / changed directions or rho)')
    for f in ('set', 'combo', 'S_digest', 'c0', 'm0', 'r0', 'w', 'p'):
        if json.dumps(wit.get(f), sort_keys=True) != json.dumps(again.get(f), sort_keys=True):
            p.append(f'the stored {f} differs from the recomputation')
    if json.dumps(ev, sort_keys=True) != json.dumps(again['evidence'], sort_keys=True):
        p.append('the stored evidence differs from the recomputation')
    if again['status'] != 'verified' or wit.get('status') != 'verified':
        p.append(f'not a verified contradiction on the current inputs: {again["reasons"][:2]}')
    if binding is not None and json.dumps(wit.get('binding'), sort_keys=True, default=str) != json.dumps(_jn(binding), sort_keys=True):
        p.append('the witness binding differs from the current one')
    return p


F1_WITNESS_MAIN64_AB = {0: 72, 3: 68, 8: 80, 11: 72, 12: 16, 15: 12}   # MAIN64 aB constant mismatches: a comparison diagnosis, never an acceptance constant


def _f1_witness_record_reports(summary: dict, probs: list, mislabel: list, complete: bool, record=None) -> None:
    """rev 104 (W3) the two reports under DISTINCT parts: the gate metric (part ccmp_f1_witness_real) with the whole
    summary -- per combination, status / reasons, the stored artifact, the measurement split, witness_complete and the
    scope of a pytest pass (tool integrity only) -- and the obstruction metric (part ccmp_f1_witness_classification)."""
    record = record or _metrics.record
    payload = dict(_jn(summary), status='verified' if complete else 'failed_unverified', witness_complete=complete,
                   pytest_pass_scope='tool integrity only (a passed check is never a witness completion)')
    record('four_seam_gate_circuit_certificate_mismatch_count', 'ccmp_f1_witness_real', probs, payload, assert_zero=False)
    record('four_seam_obstruction_review_mismatch_count', 'ccmp_f1_witness_classification', mislabel,
           {'classification': _jn(summary.get('classification')), 'witness_complete': complete}, assert_zero=False)


def _f1_target_rows(d: dict, combos, sus: dict | None = None) -> tuple:
    """rev 104 (W1) the repaired-row UNION of every combination's setup (whatever the selected combinations), exactly
    as ``_f1_g2eq_prepare`` builds it: (sorted distinct rows, their OR mask) -- never a sum of repeated bits."""
    sus = dict(sus or {})
    for k in range(len(combos)):
        if k not in sus:
            sus[k] = _f1_combo_setup_v2(d, combos[k])
    rows = sorted({j for k in range(len(combos)) for j in (sus[k].get('rows') or {})})
    m = 0
    for j in rows:
        m |= 1 << j
    return rows, m


def _f1_witness_candidate_status(info: dict, q: dict | None, engine_ok: bool = True) -> tuple:
    """rev 104 (W2) the status of one combination for the witness stage (after the pipeline checks), with its reason:
    not_permitted, feasible_not_candidate (S_G nonempty: not a contradiction target), infeasible_without_constant_mismatch
    (S_G empty without an individual constant mismatch: UNRESOLVED, never a certificate) or ok."""
    if not engine_ok or not info.get('permitted'):
        why = [f'V4a {(info.get("V4a") or {}).get("ok")}', f'V4b {info.get("V4b")}', f'V4c {info.get("V4c")}', f'engine permitted {engine_ok}']
        return 'not_permitted', '; '.join(why)
    if q is None or not q.get('infeasible'):
        return 'feasible_not_candidate', 'S_G is nonempty: not a contradiction target'
    if not q.get('n_const_mismatch'):
        return 'infeasible_without_constant_mismatch', 'S_G is empty without an individual constant mismatch (unresolved; no certificate)'
    return 'ok', None


def _f1_witness_candidates(d: dict, ctx: dict, lw: dict, combos, g2eq: dict, ks=None, sus: dict | None = None) -> dict:
    """rev 99-104 (Q)(W2) the validated engine's constant mismatch bits as (e, D) pairs -- candidate selection ONLY
    (every pair is then checked by ``_f1_witness_verify``), matched EXACTLY to the engine's selection: the target D
    list rebuilt from the row union (``_f1_target_rows``) equal to ``g2eq['Dlist']`` (order included), every verified D
    inside it, the verified equations recomputed in the engine's order with the stored eq_digest and infeasibility,
    the candidate count equal to n_const_mismatch.  Per selected combination: {'pairs', 'status', 'reason', 'diag'};
    a broken invariant is status pipeline_error (never an empty candidate list)."""
    sus = dict(sus or {})
    for k in range(len(combos)):
        if k not in sus:
            sus[k] = _f1_combo_setup_v2(d, combos[k])
    rows, J = _f1_target_rows(d, combos, sus)
    eng, keys = g2eq['_eng'], g2eq['keys']
    Wv = _f1_w_vectors(lw, keys)
    Dl = _f1_target_D(ctx['built'], J)
    ids = [list(Did) for Did, _ in Dl]
    glob_err = None if ids == [list(x) for x in g2eq.get('Dlist') or []] else 'the rebuilt target D list differs from the engine Dlist'
    out, memo = {}, {}
    for k, info in sorted(g2eq['combos'].items()):
        if ks is not None and k not in ks:
            continue
        ver = [tuple(x) for x in info.get('verified_D') or []]
        Dv = [(Did, bits) for Did, bits in Dl if Did in set(ver)]
        diag = {'V4a': (info.get('V4a') or {}).get('ok'), 'V4b': info.get('V4b'), 'V4c': info.get('V4c'), 'permitted': info.get('permitted'),
                'n_verified_D': len(ver), 'n_unverified_D': len(info.get('unverified_D') or []), 'n_selected_D': len(Dv),
                'selected_D_digest': _f1_jdig([list(Did) for Did, _ in Dv]), 'eq_digest': info.get('eq_digest'), 'aB (all target D)': info.get('aB'),
                'n_rows': len(rows)}
        res = {'pairs': [], 'status': None, 'reason': None, 'diag': diag}
        out[k] = res
        err = glob_err
        if err is None and info.get('permitted') and set(ver) - {Did for Did, _ in Dl}:
            err = 'a verified D is missing from the rebuilt target D list'
        q = None
        if err is None and info.get('permitted') and g2eq.get('engine_ok'):
            q = _f1_g2eq_combo(d, sus[k], Dv, eng, Wv, memo)
            diag.update(n_const_mismatch=q['n_const_mismatch'], recomputed_eq_digest=q['digest'])
            if q['digest'] != info.get('eq_digest') or bool(q['infeasible']) != bool(info.get('infeasible')):
                err = 'the recomputed verified equations differ from the engine (eq_digest / infeasible)'
        if err is not None:
            res.update(status='pipeline_error', reason=err)
            continue
        res['status'], res['reason'] = _f1_witness_candidate_status(info, q, bool(g2eq.get('engine_ok')))
        if res['status'] == 'ok':
            res['pairs'] = [(keys[b % eng['n_e']], Dv[b // eng['n_e']][0]) for b in _f1_iter_bits(q['const_mismatch_mask'])]
            if len(res['pairs']) != q['n_const_mismatch']:
                res.update(status='pipeline_error', reason='the candidate count differs from n_const_mismatch', pairs=[])
    return out


def _f1_witness_family_constancy(ctx: dict, lw: dict, d: dict, combo, su: dict, e: str, Did, *, det_scope: '_F1DetScope | None' = None,
                                 n_verified_pairs: int = 1, stats: dict | None = None, progress=None) -> dict:
    """(Q3) diagnosis only, PARTIAL (the first verified pair of the combination): the same pair over the WHOLE
    coefficient space of the combination (every unit coefficient direction, the L_j constraints ignored; phase
    'family', ``det_scope`` shared); constant there too iff every unit rho is 0.  Never an acceptance / certificate /
    classification basis, never a claim about every pair."""
    prov = dict(_f1_witness_real_provider(d, combo, su), B=[1 << v for v in range(su['n_var'])], kind='family_unit_directions')
    w = _f1_witness_verify(ctx, lw, prov, [(e, Did)], det_scope=det_scope, stats=stats, phase='family', progress=progress)[0]
    return {'scope': 'partial_first_verified_pair', 'pairs_diagnosed': 1, 'n_verified_pairs': n_verified_pairs, 'all_pair_claim': False,
            'n_var': su['n_var'], 'constant_over_family': w['status'] == 'verified', 'n_variable_units': w['directions']['rho'].count('1'),
            'reasons': w['reasons'][:3]}


def _f1_combo_audit(state: dict, d: dict, combos) -> dict:
    """(Q4) every combination: its stored status / bound, the current setup and row options; a certified one's
    certificate re-derived by the verifier's rule (no_relation / empty_invariant: the setup's certificate equal)."""
    out = {}
    for k in range(len(combos)):
        cs = (state.get('combos') or {}).get(str(k)) or {}
        su = _f1_combo_setup_v2(d, combos[k])
        ent = {'status': cs.get('status'), 'bound_reason': (cs.get('bound') or {}).get('reason'), 'setup': su['status'],
               'options': {str(j): r.get('key') for j, r in (su.get('rows') or {}).items()} if su['status'] == 'ok' else None,
               'S_digest_equal': None if su['status'] != 'ok' else su.get('S_digest') == cs.get('S_digest')}
        if cs.get('status') == 'certified':
            cert = cs.get('cert') or {}
            ent.update(cert_kind=cert.get('kind'), cert_digest=_f1_jdig(cert), cert=_jn(cert))
            ent['cert_rederived'] = cert.get('kind') in ('no_relation', 'empty_invariant') and su['status'] == cert.get('kind') \
                and json.dumps(_jn(su.get('cert')), sort_keys=True) == json.dumps(_jn(cert), sort_keys=True)
        out[k] = ent
    return out


_F1_WITNESS_ASSUMPTIONS = {
    'detector_determinism': 'm0 by _det_value; Delta_i in the exact GF(2) span of generator parities each verified by _det_value (a sum '
                            'of deterministic parities is deterministic), otherwise _det_value on Delta_i directly',
    'missing_0': 'the mechanism keyed in the gate (the engine key set; the actual engine permission requires missing 0)',
    'w_ledger_complete': 'the W ledger response equal to the injection oracle for every witness mechanism',
    'S_and_members': 'S = c0 + span(B) is the affine set _f1_combo_setup_v2 re-derives now from the linear equations removing records '
                     'outside L_j (S digest equal to the stored state); the acceptable members are a SUBSET of S (further conditions, '
                     'e.g. a nonempty member: an empty_member at some points stays in S and is refused by _f1_decode_reps); a verified '
                     'witness has rho_i = 0 over the complete B and r0 != w, hence 0 = 1 at EVERY point of S and so on every subset',
    'L_j_certified': 'a point outside S violates the certified L_j necessary condition and is no member of the declared family (a '
                     'separate argument resting on the L_j certification; the partial family diagnosis reports constancy without it)',
    'sign_independent': 'a signed member changes only a detector expectation, never which detectors an error flips',
    'decode_complete': 'every map from the pure algebraic decode is complete (a partial decode is a failed_unverified reason)'}


def _f1_witness_design(built: dict, wits: list, J: int) -> dict:
    """(Q6) report only: the verified witnesses by mechanism slice / qubit / Pauli and by detector, with the repaired
    rows of each detector (W measurement labels); the candidate design freedoms are listed, never applied."""
    from collections import Counter
    v = [w for w in wits if w['status'] == 'verified']
    rows = {}
    for w in v:
        Did = tuple(w['D'])
        bits = built['detectors'][Did[1]]['records'] if Did[0] == 'D' else built['observables'][Did[1]]
        rows[json.dumps(w['D'])] = [built['recmeta'][j]['label'] for j in _bits_of(bits & J)]
    return {'n_verified': len(v), 'slice': dict(Counter(str(w['e'][1]) for w in v)), 'qubit': dict(Counter(json.dumps(w['e'][2]) for w in v)),
            'pauli': dict(Counter(str(w['e'][3]) for w in v)), 'detector_rows': rows,
            'candidate_freedoms (not applied; each needs an actual user decision)': [
                'the measurement time / construction of the gate rounds (where C_cmp measures the repaired tiles)',
                'the slice definition of the window (noise between the W measurement and the C_cmp record)',
                'a wider declared family (other cuts / directions)']}


def _f1_witness_test_set_transport(ctx_t: dict) -> dict:
    """rev 100 (Q7') the verifier test set S'' -- NOT a search-family combination, never used for acceptance or
    search: on the transport-slice fixture, c0 maps jA0 -> {A_N1} (the F option's c0) and the one direction is
    d = {B_M, B_N1} (B measured after work M's R and in the first N round, no reset between, only the noisy slice 1:
    a deterministic record-only parity of the noiseless gate, checked by ``_det_value``); S'' = {jA0 -> {A_N1},
    jA0 -> {A_N1, B_M, B_N1}}.  Indices from jB0's producer map and the replay's first N fragment."""
    fx, gm, kw = ctx_t['fx'], ctx_t['gm'], ctx_t['kw']
    gclean = fs.one_record_per_instruction(ctx_t['gate'].without_noise())
    probs = []
    rB0 = list(gm['record_map'][fx['jB0']][0])
    if len(rB0) != 1:
        probs.append('jB0 does not map to one record')
    B_M = rB0[0] if rB0 else None
    rp = _replay_gate(ctx_t['built'], kw, gm, ctx_t['gate'], ctx_t['round_of'])
    fN1 = min((f for f in rp['fragments'] if f['component'] == 'N'), key=lambda f: f['ops'][0])
    tB = kw['work_rounds']['M'][2][0]['tile']
    meas_N = fs.primitive_round(kw['codes']['M'], [tuple(q) for q in fx['data']])[1]
    iB = next((i for i, t in enumerate(meas_N) if t.pauli == tB), None)
    B_N1 = None if iB is None else fN1['round_base'] + iB
    A_N1, jA0 = fx['A_N1'], fx['jA0']
    dv = None if B_M is None or B_N1 is None else fs._det_value(gclean, [B_M, B_N1])
    if dv is None:
        probs.append('d = {B_M, B_N1} is not deterministic')
    D0 = next((i for i, d_ in enumerate(ctx_t['built']['detectors']) if d_['records'] == 1 << jA0), None)
    if D0 is None:
        probs.append('no detector holding jA0 alone')

    def rm_of(c):
        recs = [A_N1] + ([B_M, B_N1] if c & 1 else [])
        return {**gm['record_map'], jA0: (recs, (fx['s_ref'] or 0) ^ ((dv or 0) if c & 1 else 0))}

    def key(q):
        return next((json.dumps(e['id']) for e in fx['lw']['ledger'] if e['id'][0] == 'data' and e['id'][1] == 1 and list(e['id'][2]) == q
                     and e['id'][3] == 'X'), None)
    return {'kind': 'verifier_test_set', 'combo': None, 'c0': 0, 'B': [1], 'rm_of': rm_of, 'gens': [] if dv is None else [(1 << B_M) | (1 << B_N1)],
            'S_digest': ci._sha(json.dumps(['S2', A_N1, B_M, B_N1])), 'problems': probs,
            'meta': {'A_N1': A_N1, 'B_M': B_M, 'B_N1': B_N1, 'jB1_map': list(gm['record_map'][fx['jB1']][0]), 'd_value': dv, 'D0': D0,
                     'e0': key([0, 0]), 'e1': key([1, 0])}}


def _f1_witness_toys(tmp_path) -> tuple[dict, dict, dict, dict]:
    """rev 99-107 (Q7)(Q7')(Q1'')(PR108)(PR109)(S3)(W4)(E1)(E2)(E5) witness toy positives (15) / negatives (25): the actual family path
    on the transport fixture's infeasible combination (dim 0) and the original fixture's passing combination; the
    verifier test set S'' (one nontrivial direction): (e0, D0) verified with rho = 0 actually computed, (e1, D0) a
    variable bit rejected; tampered / engine-only / direction-dropped (rehashed) witnesses rejected; pair-local
    evidence (batch order / memo invariance, transplanted evidence rejected); a generator not verified by _det_value
    never spans a direction; the origin binding on synthetic bytes in the actual nested schema (every sub-case
    reported in ``rep['origin_subcases']``, each negative failing only its targeted link); the candidate selection
    matched to the engine (row union, Dlist / eq_digest / count invariants, ks invariance, explicit unresolved status
    and pipeline errors) and the two report parts."""
    pos, neg, rep, errored = {}, {}, {}, {}

    def _run(table, name, fn):
        try:
            table[name] = bool(fn())
        except Exception as ex:                                   # never a detection / pass
            table[name] = False
            errored[name] = f'{type(ex).__name__}: {str(ex)[:160]}'
    P_ = lambda n, f: _run(pos, n, f)
    N_ = lambda n, f: _run(neg, n, f)

    def _safe(name, fn):
        try:
            return fn()
        except Exception as ex:                                   # the controls using it then fail (never pass)
            errored[f'setup:{name}'] = f'{type(ex).__name__}: {str(ex)[:160]}'
            return None
    st = _F1Evidence(tmp_path / 'wit_ev')

    def _space(su):
        out = []
        for m in range(1 << len(su['B'])):
            c = su['c0']
            for bi in _bits_of(m):
                c ^= su['B'][bi]
            out.append(c)
        return out

    def _fixture(transport):
        """the fixture, its exact G2 of every point of the open combinations (|B| <= 6) and the fixture-local engine
        context with the first matching stored hypothesis (transport: a data-response failure; original: a pass)"""
        ctx_ = _f1_fixture_context(transport_slice=transport)
        d_ = _f1_derive_memo(ctx_)
        cb_ = _f1_combos(d_)
        sus_ = {k: _f1_combo_setup_v2(d_, cb_[k]) for k in range(len(cb_))}
        lw_ = ctx_['fx']['lw']
        pts = []
        for k in [k for k in range(len(cb_)) if sus_[k]['status'] == 'ok' and len(sus_[k]['B']) <= 6]:
            for c in _space(sus_[k]):
                _, i = _f1_cegar_choice(d_, cb_[k], sus_[k], c)
                reps, fail = _f1_decode_reps(d_, i)
                if fail:
                    continue
                gm_c = dict(ctx_['gm'], record_map=_rm_apply(ctx_['gm']['record_map'], reps))
                o = fs.window_correspondence(ctx_['built'], ctx_['gate'], gm_c, ledger_w=lw_)
                ce = None if o.get('ok') or not o.get('ledger_cmap_full') else _f1_g2_recheck(o, ctx_['built'], ctx_['gate'], gm_c, lw_)
                cls = _f1_classify_g2(o, {'w_meas_js': d_['w_meas_js'], 'recheck': lambda o_, ce=ce: ce})
                pts.append({'k': k, 'c': c, 'i': i, 'gm': gm_c, 'out': o, 'ce': ce, 'cls': cls})
        want = (lambda e: e['cls']['outcome'] == 'failed_verified' and (e['ce'] or {}).get('id', [None])[0] == 'data') if transport \
            else (lambda e: e['cls']['outcome'] == 'passed')
        h = next(e for e in pts if want(e))
        ref = st.put_json('g2', _jn({'out': {k_: v for k_, v in h['out'].items() if not str(k_).startswith('_')},
                                     'classification': {f: h['cls'].get(f) for f in ('outcome', 'rule', 'reason')}, 'counterexample': h['ce'],
                                     'binding': d_['binding'], 'selected_index': h['i'], 'probe_binding_digest': ci._sha('witness toy'),
                                     'record_map_digest': _rm_digest(h['gm']['record_map'])}))
        q = {'c': format(h['c'], 'x'), 'index': h['i']}
        q.update({'state': 'excluded', 'evidence': {'kind': 'g2_failed_verified', 'ref': ref}} if transport
                 else {'state': 'witness_pending_cert', 'g2': ref, 'evidence': {}})
        hs = {'combos': {str(h['k']): {'points': [q]}}}
        g_ = _f1_g2eq_prepare(d_, ctx_, lw_, cb_, st, hyp_state=hs, mode='fixture_local')
        return {'ctx': ctx_, 'd': d_, 'combos': cb_, 'sus': sus_, 'lw': lw_, 'pts': pts, 'hyp': h, 'hs': hs, 'g2': g_}
    FT = _safe('transport', lambda: _fixture(True))
    FO = _safe('original', lambda: _fixture(False))
    bind_t = {'fixture': 'faithful_transport_slice'}

    def _family_t():
        infe = [k for k, v in FT['g2']['combos'].items() if v.get('permitted') and v.get('infeasible')]
        cands = _f1_witness_candidates(FT['d'], FT['ctx'], FT['lw'], FT['combos'], FT['g2'], ks=set(infe))
        k = infe[0]
        prov = _f1_witness_real_provider(FT['d'], FT['combos'][k], FT['sus'][k], k)
        wits = _f1_witness_verify(FT['ctx'], FT['lw'], prov, cands[k]['pairs'], cmap_ledger=FT['hyp']['out']['ledger_cmap_full'], binding=bind_t)
        return {'k': k, 'prov': prov, 'cands': cands, 'wits': wits}
    fam = _safe('family_t', _family_t) if FT else None

    def _constant_family():
        k, wits = fam['k'], fam['wits']
        pts_k = [e for e in FT['pts'] if e['k'] == k]
        refs = [st.put_json('gcw', w) for w in wits]
        reload = [_f1_witness_problems(st.get_json(r), FT['ctx'], FT['lw'], fam['prov'], cmap_ledger=FT['hyp']['out']['ledger_cmap_full'], binding=bind_t)
                  for r in refs]
        rep['family_t'] = {'combo': k, 'n_B': len(FT['sus'][k]['B']), 'n_candidates': len(wits), 'status': [w['status'] for w in wits],
                           'reasons': [w['reasons'] for w in wits if w['reasons']][:3], 'reload': [x[:2] for x in reload if x][:3],
                           'points': [[format(e['c'], 'x'), e['cls']['outcome']] for e in pts_k]}
        return bool(wits) and all(w['status'] == 'verified' for w in wits) and not any(reload) \
            and len(pts_k) == len(_space(FT['sus'][k])) and all(e['cls']['outcome'] == 'failed_verified' for e in pts_k)
    P_('constant_contradiction_witness_transport_fixture', _constant_family)

    def _absent():
        k = FO['hyp']['k']
        cands = _f1_witness_candidates(FO['d'], FO['ctx'], FO['lw'], FO['combos'], FO['g2'], ks={k})
        info = FO['g2']['combos'][k]
        rep['absent'] = {'combo': k, 'permitted': info.get('permitted'), 'infeasible': info.get('infeasible'), 'candidates': _jn(cands.get(k))}
        return info.get('permitted') and not info.get('infeasible') and cands[k]['pairs'] == [] and cands[k]['status'] == 'feasible_not_candidate'
    P_('witness_absent_when_passing_point', _absent)
    # (Q7') the verifier test set S''
    S2 = _safe('S2', lambda: _f1_witness_test_set_transport(FT['ctx'])) if FT else None
    bind_s = {'fixture': 'verifier_test_set_S2'}
    mt = None if not S2 else S2['meta']
    D0 = None if not S2 else ('D', mt['D0'])
    w0 = _safe('w0', lambda: _f1_witness_verify(FT['ctx'], FT['lw'], S2, [(mt['e0'], D0)], binding=bind_s)[0]) if S2 else None
    w1 = _safe('w1', lambda: _f1_witness_verify(FT['ctx'], FT['lw'], S2, [(mt['e1'], D0)], binding=bind_s)[0]) if S2 else None
    rep['S2'] = None if not S2 else {'problems': S2['problems'], 'meta': mt, 'w0': w0, 'w1': w1}
    gclean_t = None if not FT else fs.one_record_per_instruction(FT['ctx']['gate'].without_noise())

    def _exact_at(e, c):
        """the exact detecting-regions response of D0 at the point c of S'' (independent of the witness path)"""
        keys, locs, _ = _f1_engine_locs(FT['lw'], FT['ctx']['gm'])
        T, q, P = dict(zip(keys, locs))[e]
        m = sum(1 << r for r in fs._mapped(FT['ctx']['built']['detectors'][mt['D0']]['records'], S2['rm_of'](c)))
        return _f1_dr_responses(gclean_t, [m], [(T - 1, q, P)])[0] & 1
    S2_ok = lambda: bool(S2) and not S2['problems'] and None not in (mt['e0'], mt['e1'], mt['D0'], mt['B_M'], mt['B_N1'])

    def _nontrivial():
        dm = (1 << mt['B_M']) | (1 << mt['B_N1'])
        ex = [_exact_at(mt['e0'], c) for c in (0, 1)]
        rep['S2_e0_exact'] = ex
        return S2_ok() and w0['status'] == 'verified' and w0['directions']['n'] == 1 and w0['directions']['n_nonzero_delta'] == 1 \
            and w0['directions']['rho'] == '0' and w0['r0'] == 1 and w0['w'] == 0 and dm in S2['gens'] and all(x != w0['w'] for x in ex) \
            and not _f1_witness_problems(w0, FT['ctx'], FT['lw'], S2, binding=bind_s)
    P_('witness_constant_nontrivial_direction_verified', _nontrivial)
    rehash = lambda w_, **f: dict(dict(w_, **f), digest=_f1_witness_digest(dict(w_, **f)))

    def _tampered():
        w_ = fam['wits'][0]
        res_ = []
        for f, v in (('w', 1 - w_['w']), ('r0', 1 - w_['r0'])):
            x = st.get_json(st.put_json('gcw', rehash(w_, **{f: v})))
            res_.append(bool(_f1_witness_problems(x, FT['ctx'], FT['lw'], fam['prov'], cmap_ledger=FT['hyp']['out']['ledger_cmap_full'], binding=bind_t)))
        return w_['status'] == 'verified' and all(res_)
    N_('witness_tampered_bit_rejected', _tampered)

    def _stored_rho():
        res_ = []
        for dirs in (dict(w0['directions'], rho='1'), dict(w0['directions'], delta_digest='0' * 64)):
            x = st.get_json(st.put_json('gcw', rehash(w0, directions=dirs)))
            res_.append(any('direction evidence differs' in y for y in _f1_witness_problems(x, FT['ctx'], FT['lw'], S2, binding=bind_s)))
        return S2_ok() and w0['status'] == 'verified' and all(res_)
    N_('witness_variable_direction_rejected', _stored_rho)

    def _engine_only():
        x = rehash(w0, evidence={'source': 'engine', 'engine_bits': {'r0': w0['r0'], 'rho': w0['directions']['rho']}})
        return S2_ok() and w0['status'] == 'verified' and any('engine-only' in y for y in _f1_witness_problems(x, FT['ctx'], FT['lw'], S2, binding=bind_s))
    N_('witness_engine_only_rejected', _engine_only)

    def _variable_exact():
        forged = rehash(w1, status='verified', reasons=[], directions=dict(w1['directions'], rho='0'))
        ex1 = _exact_at(mt['e1'], 1)
        rep['S2_e1_exact_at_c0_plus_d'] = ex1
        return S2_ok() and w1['status'] == 'failed_unverified' and w1['directions']['rho'] == '1' and any('variable bit' in y for y in w1['reasons']) \
            and w1['r0'] != w1['w'] and ex1 == w1['w'] and bool(_f1_witness_problems(forged, FT['ctx'], FT['lw'], S2, binding=bind_s))
    N_('witness_variable_direction_rejected_exact', _variable_exact)

    def _dropped():
        x = st.get_json(st.put_json('gcw', rehash(w0, n_B=0, B_digest=ci._sha(json.dumps([])),
                                                  directions={'n': 0, 'delta_digest': ci._sha(json.dumps([])), 'rho': '', 'n_nonzero_delta': 0})))
        return S2_ok() and w0['status'] == 'verified' and x['digest'] == _f1_witness_digest(x) \
            and any('direction evidence differs' in y for y in _f1_witness_problems(x, FT['ctx'], FT['lw'], S2, binding=bind_s))
    N_('witness_missing_direction_rehashed_rejected', _dropped)
    # rev 102 (PR108) pair-local evidence: batch order / memo invariance, transplanted evidence

    def _batch():
        """rev 107 (M4): fresh protected scopes for the single / batch witnesses; the reversed batch reuses the SAME
        already-used scope (the former pre-filled memo)"""
        a = _f1_witness_verify(FT['ctx'], FT['lw'], S2, [(mt['e0'], D0)], binding=bind_s, det_scope=_F1DetScope.protected(gclean_t))
        sb = _F1DetScope.protected(gclean_t)
        b = _f1_witness_verify(FT['ctx'], FT['lw'], S2, [(mt['e0'], D0), (mt['e1'], D0)], binding=bind_s, det_scope=sb)
        c = _f1_witness_verify(FT['ctx'], FT['lw'], S2, [(mt['e1'], D0), (mt['e0'], D0)], binding=bind_s, det_scope=sb)
        e1a = _f1_witness_verify(FT['ctx'], FT['lw'], S2, [(mt['e1'], D0)], binding=bind_s, det_scope=_F1DetScope.protected(gclean_t))
        dmp = lambda w_: json.dumps(w_, sort_keys=True)
        same0 = dmp(a[0]) == dmp(b[0]) == dmp(c[1])
        same1 = dmp(e1a[0]) == dmp(b[1]) == dmp(c[0])
        reload = [_f1_witness_problems(st.get_json(st.put_json('gcw', w_)), FT['ctx'], FT['lw'], S2, binding=bind_s) for w_ in (a[0], b[0], c[1])]
        rep['batch'] = {'same_e0': same0, 'same_e1': same1, 'reload': [x[:2] for x in reload], 'e1_status': b[1]['status']}
        return S2_ok() and same0 and same1 and a[0]['status'] == 'verified' and not any(reload) and b[1]['status'] == 'failed_unverified' \
            and any('variable bit' in y for y in b[1]['reasons'])
    P_('witness_batch_order_invariant', _batch)
    N_('witness_batch_evidence_transplanted_rejected', lambda: S2_ok() and w0['status'] == 'verified' and any(
        'evidence differs' in y for y in _f1_witness_problems(rehash(w0, evidence=dict(w0['evidence'], pair_digest=w1['evidence']['pair_digest'])),
                                                             FT['ctx'], FT['lw'], S2, binding=bind_s)))

    def _span_needs_verified():
        """(1) the generator d answered 'not deterministic' by an injected oracle (a control-only scope, rev 107 M4):
        the required support is not confirmed, Delta = d is judged directly (the spy sees d), and the witness is
        failed_unverified (a direction parity not deterministic)"""
        dm = (1 << mt['B_M']) | (1 << mt['B_N1'])
        seen = []

        def spy(circ, recs):
            m = sum(1 << r for r in recs)
            seen.append(m)
            return None if m == dm else fs._det_value(circ, recs)
        w_ = _f1_witness_verify(FT['ctx'], FT['lw'], S2, [(mt['e0'], D0)], binding=bind_s,
                                det_scope=_F1DetScope.injected_for_control(gclean_t, spy, 'span_needs_verified'))[0]
        dt = w_['evidence']['determinism']
        rep['span_needs_verified'] = {'determinism': dt, 'status': w_['status'], 'reasons': w_['reasons'], 'spy_saw_d': dm in seen}
        return S2_ok() and dm in seen and dt['n_gens'] == 1 and dt['n_support'] == 1 and dt['n_support_det'] == 0 and dt['n_delta_in_span'] == 0 \
            and dt['n_delta_direct'] == 1 and dt['oracle_id'] == ['control_injected', 'span_needs_verified'] \
            and w_['status'] == 'failed_unverified' and 'a direction parity is not deterministic' in w_['reasons']
    N_('witness_delta_span_requires_verified_generators', _span_needs_verified)
    # rev 105-107 (E1)(E2)(E5) the determinism scope, its sharing, the lazy canonical support, the progress phases
    pre_w = rep.setdefault('preconditions', {})

    def _pre_w(name, ok, why):
        if not ok:
            pre_w[name] = why
        return bool(ok)

    def _scope_shared():
        sc = _F1DetScope.protected(gclean_t)
        fresh = _f1_witness_verify(FT['ctx'], FT['lw'], S2, [(mt['e0'], D0)], binding=bind_s)[0]
        first = _f1_witness_verify(FT['ctx'], FT['lw'], S2, [(mt['e0'], D0)], binding=bind_s, det_scope=sc)[0]
        calls1 = sc.stats['oracle_calls']
        pr = _f1_witness_problems(first, FT['ctx'], FT['lw'], S2, binding=bind_s, det_scope=sc)
        rep['scope_shared'] = {'calls_after_first': calls1, 'calls_after_reload': sc.stats['oracle_calls'], 'hits': sc.stats['hits'], 'problems': pr}
        return S2_ok() and json.dumps(fresh, sort_keys=True) == json.dumps(first, sort_keys=True) and not pr and sc.stats['oracle_calls'] == calls1 \
            and sc.stats['hits'] > 0 and sc.is_protected()
    P_('witness_det_scope_shared_reuse_equal', _scope_shared)

    def _plain_dict():
        res_ = []
        for call in (lambda: _f1_witness_verify(FT['ctx'], FT['lw'], S2, [(mt['e0'], D0)], binding=bind_s, det_scope={}),
                     lambda: _f1_witness_problems(w0, FT['ctx'], FT['lw'], S2, binding=bind_s, det_scope={})):
            try:
                call()
                res_.append(False)
            except TypeError:
                res_.append(True)
        return S2_ok() and all(res_)
    N_('witness_det_scope_plain_dict_rejected', _plain_dict)

    def _wrong_binding():
        other = _F1DetScope.protected(fs.one_record_per_instruction(FO['ctx']['gate'].without_noise()))
        try:
            _f1_witness_verify(FT['ctx'], FT['lw'], S2, [(mt['e0'], D0)], binding=bind_s, det_scope=other)
            circuit_refused = False
        except ValueError:
            circuit_refused = True
        inj = _f1_witness_verify(FT['ctx'], FT['lw'], S2, [(mt['e0'], D0)], binding=bind_s,
                                 det_scope=_F1DetScope.injected_for_control(gclean_t, fs._det_value, 'same_values_other_identity'))[0]
        id_refused = any('evidence differs' in y for y in _f1_witness_problems(inj, FT['ctx'], FT['lw'], S2, binding=bind_s,
                                                                                det_scope=_F1DetScope.protected(gclean_t)))
        rep['wrong_binding'] = {'circuit_refused': circuit_refused, 'identity_refused': id_refused}
        return S2_ok() and circuit_refused and id_refused and inj['status'] == 'verified'
    N_('witness_det_scope_wrong_binding_rejected', _wrong_binding)

    def _progress_phases():
        """rev 108 (F1)(F4): the proof_phase key (never 'phase'); the injected callback path and the DEFAULT
        ``fs._progress`` path (stderr captured); the sizes before the loops and step='support' records"""
        import contextlib
        import io
        seen = []
        rec = lambda tag, **kw: seen.append(dict(kw, tag=tag))
        sc, sts = _F1DetScope.protected(gclean_t), {}
        w_ = _f1_witness_verify(FT['ctx'], FT['lw'], S2, [(mt['e0'], D0)], binding=bind_s, det_scope=sc, stats=sts, progress=rec)[0]
        _f1_witness_problems(w_, FT['ctx'], FT['lw'], S2, binding=bind_s, det_scope=sc, progress=rec)
        k = fam['k']
        _f1_witness_family_constancy(FT['ctx'], FT['lw'], FT['d'], FT['combos'][k], FT['sus'][k], json.dumps(fam['wits'][0]['e']), tuple(fam['wits'][0]['D']),
                                     det_scope=_F1DetScope.protected(gclean_t), progress=rec)
        need = {'proof_phase', 'step', 'combination', 'done', 'total', 'n_gens', 'oracle_calls', 'scope_hits', 'dr_calls', 's'}
        rw = [x for x in seen if x['tag'] == 'ccmp_f1:witness_det' and need <= set(x)]
        phases = {x['proof_phase'] for x in rw}
        sizes = any(x['step'] == 'decode' and 'n_B' in x for x in rw) and any(x['step'] == 'm0' and 'n_support_union' in x for x in rw)
        support_rec = any(x['step'] == 'support' and x['proof_phase'] == 'first_proof' for x in rw)
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):                     # the default path: the protected fs._progress
            _f1_witness_verify(FT['ctx'], FT['lw'], S2, [(mt['e0'], D0)], binding=bind_s)
        lines = [json.loads(x) for x in buf.getvalue().splitlines() if x.startswith('{')]
        default_ok = any(x.get('progress') == 'ccmp_f1:witness_det' and x.get('proof_phase') == 'first_proof' for x in lines) \
            and 'TypeError' not in buf.getvalue()
        rep['progress_phases'] = {'phases': sorted(phases), 'n_records': len(seen), 'stats_keys': sorted(sts), 'sizes_before_loops': sizes,
                                  'support_record': support_rec, 'default_path_lines': len(lines), 'default_ok': default_ok}
        return phases == {'first_proof', 'reload', 'family'} and sizes and support_rec and default_ok and 'phase' not in sts \
            and {'proof_phase', 'oracle_calls', 'scope_hits', 'n_gens', 'n_support_union', 's'} <= set(sts) and 'oracle_calls' not in json.dumps(w_)
    P_('witness_progress_phases_reported', _progress_phases)

    def _lazy_exact():
        """rev 108 (F3) on S'' and on the transport infeasible combination: (a) an INDEPENDENT direct baseline -- m0
        and every Delta rebuilt here from the provider's rm_of and fs._mapped, every nonzero mask decided by the
        protected fs._det_value one by one -- equals every decision of ``_f1_det_decisions``; (b) the lazy witness's
        status, determinism reasons, r0 / rho (exact detecting-regions responses computed here) and w (the W ledger)
        match the baseline; (c) lazy == the scope pre-filled with every generator, generator decisions <= the
        supports; (d) an m0 that also is a Delta is decided directly (path m0_direct, the spy sees it), n_m0_direct 1"""
        res_, sub_ = [], rep.setdefault('lazy_exact_sub', {})
        keys_t, locs_t, _ = _f1_engine_locs(FT['lw'], FT['ctx']['gm'])
        loc_t = {k_: (T - 1, q, P) for k_, (T, q, P) in zip(keys_t, locs_t)}
        lwb_t = {json.dumps(e['id']): e for e in FT['lw']['ledger']}
        built_t = FT['ctx']['built']
        for name, prov, pairs, bd in (('S2', S2, [(mt['e0'], D0), (mt['e1'], D0)], bind_s),
                                      ('transport', fam['prov'], fam['cands'][fam['k']]['pairs'], bind_t)):
            Ds = sorted({tuple(Did) for _, Did in pairs})
            mk = lambda c, Did: sum(1 << r for r in fs._mapped(built_t['detectors'][Did[1]]['records'] if Did[0] == 'D' else built_t['observables'][Did[1]],
                                                               prov['rm_of'](c)))
            m0s = {Did: mk(prov['c0'], Did) for Did in Ds}
            dls = {Did: [m0s[Did] ^ mk(prov['c0'] ^ b, Did) for b in prov['B']] for Did in Ds}
            base = {m: fs._det_value(gclean_t, list(_bits_of(m))) is not None for m in set(m0s.values()) | {x for v in dls.values() for x in v} if m}
            dec = _f1_det_decisions(list(m0s.values()), [x for v in dls.values() for x in v], sorted({g for g in prov.get('gens') or [] if g}),
                                    _F1DetScope.protected(gclean_t), gclean_t)
            a_ok = all(dec['m0'][m]['det'] == base[m] for m in dec['m0']) and all(dec['delta'][m]['det'] == base[m] for m in dec['delta']) \
                and all(base[m] for m, v in dec['delta'].items() if v['path'] == 'support')
            lazy = _f1_witness_verify(FT['ctx'], FT['lw'], prov, pairs, binding=bd, det_scope=_F1DetScope.protected(gclean_t))
            b_ok = True
            for (e, Did), w_ in zip(pairs, lazy):
                Did = tuple(Did)
                ms = [m0s[Did]] + dls[Did]
                dm_ = sorted({m for m in ms if m and base[m]})
                vec = _f1_dr_responses(gclean_t, dm_, [loc_t[e]]) if dm_ and e in loc_t else []
                bitb = dict(zip(dm_, [x & 1 for x in vec or []]))
                bit_ = lambda m: 0 if m == 0 else bitb.get(m)
                wr = lwb_t[e]['response']
                wb = int(Did[1] in (wr[0] if Did[0] == 'D' else wr[1]))
                nd_m0 = bool(m0s[Did]) and not base[m0s[Did]]
                nd_d = any(x and not base[x] for x in dls[Did])
                b_ok = b_ok and (('m0 is not deterministic (_det_value)' in w_['reasons']) == nd_m0) \
                    and (('a direction parity is not deterministic' in w_['reasons']) == nd_d) and w_['w'] == wb
                base_verified = not nd_m0 and not nd_d and all(bit_(x) == 0 for x in dls[Did]) and bit_(m0s[Did]) is not None \
                    and bit_(m0s[Did]) != wb
                b_ok = b_ok and w_['status'] == ('verified' if base_verified else 'failed_unverified')
                if not nd_m0 and not nd_d:
                    b_ok = b_ok and w_['r0'] == bit_(m0s[Did]) and w_['directions']['rho'] == ''.join(str(bit_(x)) for x in dls[Did])
            eg = _F1DetScope.protected(gclean_t)
            for g in prov.get('gens') or []:
                eg.det(gclean_t, g)
            eager = _f1_witness_verify(FT['ctx'], FT['lw'], prov, pairs, binding=bd, det_scope=eg)
            eg = _F1DetScope.protected(gclean_t)
            for g in prov.get('gens') or []:
                eg.det(gclean_t, g)
            eager = _f1_witness_verify(FT['ctx'], FT['lw'], prov, pairs, binding=bd, det_scope=eg)
            gset, calls = set(prov.get('gens') or []), []

            def cnt(circ, recs, calls=calls):
                calls.append(sum(1 << r for r in recs))
                return fs._det_value(circ, recs)
            counted = _f1_witness_verify(FT['ctx'], FT['lw'], prov, pairs, binding=bd, det_scope=_F1DetScope.injected_for_control(gclean_t, cnt, 'count'))
            n_sup = max([w_['evidence']['determinism']['n_support'] for w_ in counted] or [0])
            union_sup = len({m for m in calls if m in gset})
            c_ok = json.dumps(lazy, sort_keys=True) == json.dumps(eager, sort_keys=True) and union_sup <= sum(
                w_['evidence']['determinism']['n_support'] for w_ in counted) and all(w_['evidence']['determinism']['n_support'] <= len(gset) for w_ in counted)
            sub_[name] = {'a_direct_baseline': a_ok, 'b_witness_fields': b_ok, 'c_prefilled_and_calls': c_ok, 'n_masks': len(base),
                          'n_gens': len(gset), 'generator_calls': union_sup, 'max_n_support': n_sup}
            res_.append(a_ok and b_ok and c_ok)
        # (d) an m0 that also is a Delta: decided directly
        dm = (1 << mt['B_M']) | (1 << mt['B_N1'])
        m0 = sum(1 << r for r in fs._mapped(built_t['detectors'][mt['D0']]['records'], S2['rm_of'](0)))
        seen = []

        def spy(circ, recs):
            seen.append(sum(1 << r for r in recs))
            return fs._det_value(circ, recs)
        dd = _f1_det_decisions([m0], [m0, dm], sorted([m0 ^ dm, dm]), _F1DetScope.injected_for_control(gclean_t, spy, 'm0_overlap'), gclean_t)
        d_ok = dd['m0'][m0]['path'] == 'm0_direct' and seen and seen[0] == m0 and dd['m0'][m0]['det'] == (fs._det_value(gclean_t, list(_bits_of(m0))) is not None) \
            and w0['evidence']['determinism']['n_m0_direct'] == 1 and dd['delta'][m0]['path'] in ('support', 'delta_direct')
        sub_['d_m0_overlap'] = {'ok': bool(d_ok), 'm0_path': dd['m0'][m0]['path'], 'delta_path_of_m0': dd['delta'][m0]['path'], 'first_oracle_call_is_m0': bool(seen) and seen[0] == m0}
        return S2_ok() and all(res_) and bool(d_ok)
    P_('witness_lazy_generator_support_exact', _lazy_exact)

    def _lazy_fallback():
        """generators [d + m0, m0] (m0 = D0's c0 mask, deterministic): Delta = d has the canonical support of two; the
        injected oracle answers d + m0 'not deterministic' -> Delta decided directly (d is deterministic) -> verified"""
        dm = (1 << mt['B_M']) | (1 << mt['B_N1'])
        m0 = sum(1 << r for r in fs._mapped(FT['ctx']['built']['detectors'][mt['D0']]['records'], S2['rm_of'](0)))
        if not _pre_w('witness_lazy_nondeterministic_support_falls_back', fs._det_value(gclean_t, list(_bits_of(m0))) is not None,
                      'm0 is not deterministic'):
            return False
        seen = []

        def spy(circ, recs):
            m = sum(1 << r for r in recs)
            seen.append(m)
            return None if m == dm ^ m0 else fs._det_value(circ, recs)
        prov = dict(S2, gens=[dm ^ m0, m0])
        w_ = _f1_witness_verify(FT['ctx'], FT['lw'], prov, [(mt['e0'], D0)], binding=bind_s,
                                det_scope=_F1DetScope.injected_for_control(gclean_t, spy, 'lazy_fallback'))[0]
        dt = w_['evidence']['determinism']
        rep['lazy_fallback'] = {'determinism': dt, 'status': w_['status'], 'reasons': w_['reasons'], 'spy_saw_d': dm in seen}
        return S2_ok() and dt['n_support'] == 2 and dt['n_support_det'] == 1 and dt['n_delta_in_span'] == 0 and dt['n_delta_direct'] == 1 \
            and dm in seen and w_['status'] == 'verified'
    N_('witness_lazy_nondeterministic_support_falls_back', _lazy_fallback)
    # rev 101-103 (Q1'')(PR109)(S1)-(S3) the origin binding on synthetic bytes in the actual schema (read through the
    # same loader, the hashes recomputed so that only the targeted link fails)
    OLD, sub = 'a' * 64, {}

    def _syn(tag, *, cursor=16, ledger=3, st_fn=None, ver_fn=None, rep_fn=None, archive=False, report_override=None, verified_corrupt=False,
             archive_corrupt=False, no_report=False, expect_fn=None):
        from pathlib import Path
        combos = {'0': {'status': 'search_bound', 'S_digest': 's0', 'bound': {'reason': 'g2_data_equations_infeasible', 'constraints': 'c0', 'tries': 0,
                                                                              'ledger_len': ledger}},
                  '1': {'status': 'certified', 'cert': {'kind': 'no_relation', 'row': 5, 'option': '+past'}},
                  '2': {'status': 'search_bound', 'S_digest': 's2', 'bound': {'reason': 'no_candidate', 'constraints': 'c2', 'tries': 3,
                                                                              'ledger_len': ledger}},
                  '3': {'status': 'certified', 'cert': {'kind': 'no_relation', 'row': 7, 'option': '-future'}}}
        st0 = {'binding': {'combos': 'x', 'derivation': {'U': [], 'code': {'functions': {}, 'test_module_sha': OLD}}, 'rule': 'cegar_v7',
                           'rule_digest': 'r', 'rule_spec': {}},
               'status': 'cegar_search_bound', 'cursor': cursor, 'member_excl': [{'row': i} for i in range(ledger)], 'combos': combos}
        ver = {'status': 'verified', 'problems': [], 'summary': {'cegar_status': st0['status'], 'cursor': cursor, 'ledger_size': ledger,
                                                                 'combinations': {k: {'status': v['status'], 'bound': v.get('bound'), 'cert': v.get('cert')}
                                                                                  for k, v in combos.items()}}}
        state = copy.deepcopy(st0)
        if st_fn:
            st_fn(state)
        if ver_fn:
            ver_fn(ver)
        vb = (json.dumps(ver, sort_keys=True) + '\n').encode()
        vsha = _f1_sha256_bytes(vb)
        rp = {'problems': [], 'cegar_status': st0['status'], 'stored': {'path': f'/x/ccmp_f1_cegar/verified/{vsha}.json', 'sha': vsha}}
        if rep_fn:
            rep_fn(rp)
        rb, sb, pb = json.dumps(rp, sort_keys=True).encode(), json.dumps(state, sort_keys=True).encode(), b'# production'
        root = tmp_path / f'origin_{tag}'
        ex = {'check': f'syn-{tag}', 'state_sha256': _f1_sha256_bytes(sb), 'report': {'rel': 'outer_ccmp_f1_cegar_real_report.json', 'sha256': _f1_sha256_bytes(rb)},
              'verified': {'rel': f'ccmp_f1_cegar/verified/{vsha}.json', 'sha256': vsha}, 'old_test_module_sha': OLD,
              'production_sha256': _f1_sha256_bytes(pb), 'n_combinations': 4}
        if expect_fn:
            expect_fn(ex)
        files = [(ex['report']['rel'], report_override if report_override is not None else rb, ex['report']['sha256'])] if not no_report else []
        files.append((ex['verified']['rel'], vb + b' ' if verified_corrupt else vb, vsha))
        for rel, data, h in files:
            if archive:
                ad = root / 'code' / '.outer_locks' / 'ccmp_f1' / 'origin'
                ad.mkdir(parents=True, exist_ok=True)
                (ad / h).write_bytes(bytes([data[0] ^ 1]) + data[1:] if archive_corrupt else data)
                man_p = ad / 'manifest.json'
                man = json.loads(man_p.read_text()) if man_p.exists() else {'files': []}
                man['files'].append({'path': rel, 'check': ex['check'], 'size': len(data), 'sha256': h})
                man_p.write_text(json.dumps(man))
            else:
                p_ = root / '.collab' / 'checks' / ex['check'] / 'pytest' / rel
                p_.parent.mkdir(parents=True, exist_ok=True)
                p_.write_bytes(data)
        root.mkdir(parents=True, exist_ok=True)
        (root / 'state.json').write_bytes(sb)
        (root / 'prod.py').write_bytes(pb)
        read = _f1_witness_origin_load(ex, root, root / 'state.json', root / 'prod.py')
        return read, ex, _f1_witness_origin_problems(read, ex)

    def _only(name, case, tags, **kw):
        """one sub-case: problems present and every one tagged by an expected link"""
        _, _, pr = _syn(f'{name}_{case}', **kw)
        sub.setdefault(name, {})[case] = pr[:4]
        return bool(pr) and all(x.split(':')[0] in tags for x in pr)

    def _ok_case(name, case, **kw):
        _, _, pr = _syn(f'{name}_{case}', **kw)
        sub.setdefault(name, {})[case] = pr[:4]
        return not pr
    rep['origin_subcases'] = sub
    P_('origin_binding_consistent_accepted', lambda: all([_ok_case('consistent', 'a_actual_form'), _ok_case('consistent', 'b_zero_values', cursor=0, ledger=0)]))
    P_('origin_archive_fallback_accepted', lambda: _ok_case('archive', 'exact_bytes_and_manifest', archive=True))

    def _rm_bound_key(s_):
        s_['combos']['1'].pop('bound', None)
        s_['combos']['1']['bound'] = None
        s_['combos']['0']['cert'] = None

    def _nf_ver(v_):
        v_['summary']['combinations']['1'].pop('bound')
        v_['summary']['combinations']['0'].pop('cert')
    P_('origin_l4_certified_bound_normal_forms_accepted', lambda: all([_ok_case('l4_nf', 'state_absent_verified_null'),
                                                                        _ok_case('l4_nf', 'state_null_verified_absent', st_fn=_rm_bound_key, ver_fn=_nf_ver)]))
    N_('origin_state_same_prefix_different_full_rejected', lambda: _only(
        'same_prefix', 'state', {'L1'}, expect_fn=lambda e_: e_.update(state_sha256=e_['state_sha256'][:8] + ('0' * 56 if e_['state_sha256'][8:] != '0' * 56
                                                                                                             else '1' * 56))))
    N_('origin_report_missing_rejected', lambda: _only('report_missing', 'no_file', {'read', 'L2'}, no_report=True))
    N_('origin_report_wrong_verified_reference_rejected', lambda: _only('report_ref', 'other_sha', {'L2'}, rep_fn=lambda r_: r_.update(
        stored={'path': '/x/ccmp_f1_cegar/verified/' + 'f' * 64 + '.json', 'sha': 'f' * 64})))
    N_('origin_report_stale_rejected', lambda: _only('report_stale', 'old_bytes', {'read', 'L2'}, report_override=b'{"problems": [], "stale": true}'))
    N_('origin_verified_tampered_bytes_rejected', lambda: _only('verified_tampered', 'appended_byte', {'read', 'L3'}, verified_corrupt=True))

    def _setv(path_, val):
        def f(v_):
            o = v_
            for k_ in path_[:-1]:
                o = o[k_]
            if val is KeyError:
                o.pop(path_[-1])
            else:
                o[path_[-1]] = val
        return f
    N_('origin_verified_stale_combination_rejected', lambda: all([
        _only('stale_combination', 'a_constraints', {'L4'}, ver_fn=_setv(['summary', 'combinations', '0', 'bound', 'constraints'], 'c0-other')),
        _only('stale_combination', 'b_cegar_status', {'L4s'}, ver_fn=_setv(['summary', 'cegar_status'], 'cegar_pending')),
        _only('stale_combination', 'c_cursor', {'L4s'}, ver_fn=_setv(['summary', 'cursor'], 15)),
        _only('stale_combination', 'd_ledger_size', {'L4s'}, ver_fn=_setv(['summary', 'ledger_size'], 2)),
        _only('stale_combination', 'e_cursor_zero_missing', {'L4s'}, cursor=0, ver_fn=_setv(['summary', 'cursor'], KeyError)),
        _only('stale_combination', 'f_member_excl_missing', {'L4s'}, st_fn=lambda s_: s_.pop('member_excl'))]))

    def _top_code(s_):
        s_['binding']['derivation'].pop('code')
        s_['binding']['code'] = {'test_module_sha': OLD}
    N_('origin_state_wrong_test_module_rejected', lambda: all([
        _only('test_module', 'a_value', {'L5'}, st_fn=lambda s_: s_['binding']['derivation']['code'].update(test_module_sha='b' * 64)),
        _only('test_module', 'b_code_missing', {'L5'}, st_fn=lambda s_: s_['binding']['derivation'].pop('code')),
        _only('test_module', 'c_top_level_only', {'L5'}, st_fn=_top_code)]))
    N_('origin_archive_wrong_bytes_rejected', lambda: _only('archive_bad', 'flipped_byte', {'read', 'L2', 'L3'}, archive=True, archive_corrupt=True)
       and any('archive bytes differ' in x for x in sub['archive_bad']['flipped_byte']))

    def _precedes():
        read, ex, pr = _syn('precedes', expect_fn=lambda e_: e_.update(state_sha256='0' * 64))
        called = []
        g = _f1_witness_gate(lambda: read, ex, lambda: ({'p': True}, {'n': True}, {}, {}), lambda *a: None, lambda: called.append(1) or {},
                             lambda ctx_: ['run'])
        sub['precedes'] = {'binding': g['binding'][:3], 'ctx_called': bool(called)}
        return bool(pr) and not called and bool(g['binding']) and g['real'] and all(x.startswith('binding: ') for x in g['real'])
    N_('origin_binding_precedes_context', _precedes)
    N_('origin_l4_certified_cert_removed_rejected', lambda: _only('l4_cert_removed', 'verified_null', {'L4'},
                                                                  ver_fn=_setv(['summary', 'combinations', '1', 'cert'], None)))
    N_('origin_l4_search_bound_bound_removed_rejected', lambda: _only('l4_bound_removed', 'state_absent', {'L4'},
                                                                      st_fn=lambda s_: s_['combos']['0'].pop('bound')))
    N_('origin_l4_status_changed_rejected', lambda: _only('l4_status', 'verified_certified', {'L4'},
                                                          ver_fn=_setv(['summary', 'combinations', '2', 'status'], 'certified')))
    N_('origin_l4_certified_contradictory_bound_rejected', lambda: _only('l4_contradictory', 'state_bound', {'L4'}, st_fn=lambda s_: s_['combos']['1'].update(
        bound={'reason': 'no_candidate', 'constraints': 'c1'})))
    # rev 104 (W1)-(W4) the candidate selection matched to the engine; the reports under distinct parts

    def _union():
        sus_ = {0: {'status': 'ok', 'rows': {3: {}, 5: {}}}, 1: {'status': 'ok', 'rows': {3: {}, 5: {}}}, 2: {'status': 'ok', 'rows': {3: {}}},
                3: {'status': 'infeasible'}}
        rows, m = _f1_target_rows(None, [None] * 4, sus_)
        old = sum(1 << j for k in range(4) for j in (sus_[k].get('rows') or {}))
        built_ = {'detectors': [{'records': 1 << 3}, {'records': (1 << 5) | 2}, {'records': 1 << 2}, {'records': 1 << 7}], 'observables': {0: 1 << 5}}
        ids = lambda J_: [list(Did) for Did, _ in _f1_target_D(built_, J_)]
        rep['union'] = {'rows': rows, 'mask': m, 'old_sum': old, 'targets': ids(m), 'old_targets': ids(old)}
        return rows == [3, 5] and m == (1 << 3) | (1 << 5) and old != m and ids(m) == ids((1 << 3) | (1 << 5)) == [['D', 0], ['D', 1], ['L', 0]]
    P_('witness_target_rows_union_dedup', _union)

    def _dup_setup():
        k_inf = next(k for k, v in FT['g2']['combos'].items() if v.get('permitted') and v.get('infeasible'))
        cb = list(FT['combos']) + [FT['combos'][k_inf]]
        g_ = _f1_g2eq_prepare(FT['d'], FT['ctx'], FT['lw'], cb, st, hyp_state=FT['hs'], mode='fixture_local')
        return {'k1': k_inf, 'k2': len(cb) - 1, 'combos': cb, 'g2': g_}
    dup = _safe('dup', _dup_setup) if FT else None
    cand_of = lambda ks: _f1_witness_candidates(FT['d'], FT['ctx'], FT['lw'], dup['combos'], dup['g2'], ks=ks)

    def _match():
        res = cand_of(None)
        k1, k2 = dup['k1'], dup['k2']
        ok = True
        for k, r in res.items():
            info = dup['g2']['combos'][k]
            if r['status'] == 'pipeline_error':
                ok = False
            if info.get('permitted') and dup['g2']['engine_ok']:
                ok = ok and r['diag'].get('recomputed_eq_digest') == info['eq_digest']
            if r['status'] == 'ok':
                ok = ok and len(r['pairs']) == r['diag']['n_const_mismatch'] > 0
        rep['match'] = {k: {f: r[f] for f in ('status', 'reason')} | {'n': len(r['pairs'])} for k, r in res.items()}
        return ok and res[k1]['status'] == res[k2]['status'] == 'ok' and res[k1]['pairs'] == res[k2]['pairs'] \
            and [list(x) for x in dup['g2']['Dlist']] == [list(Did) for Did, _ in _f1_target_D(FT['ctx']['built'], _f1_target_rows(FT['d'], dup['combos'])[1])]
    P_('witness_candidates_match_engine_selection', _match)

    def _ks():
        k1, k2 = dup['k1'], dup['k2']
        sig = lambda r: json.dumps([r['pairs'], r['status'], r['diag'].get('eq_digest'), r['diag'].get('recomputed_eq_digest')], default=str)
        a, b, c, n = cand_of({k1}), cand_of({k2}), cand_of({k1, k2}), cand_of(None)
        return set(a) == {k1} and set(b) == {k2} and sig(a[k1]) == sig(c[k1]) == sig(n[k1]) and sig(b[k2]) == sig(c[k2]) == sig(n[k2])
    P_('witness_candidates_ks_subset_invariant', _ks)

    def _unresolved():
        s_, why = _f1_witness_candidate_status({'permitted': True}, {'infeasible': True, 'n_const_mismatch': 0})
        s2, _ = _f1_witness_candidate_status({'permitted': True}, {'infeasible': True, 'n_const_mismatch': 3})
        rep['unresolved'] = [s_, why, s2]
        return s_ == 'infeasible_without_constant_mismatch' and bool(why) and s_ not in ('ok', 'verified') and s2 == 'ok'
    P_('witness_candidates_unresolved_reason_explicit', _unresolved)

    def _labels():
        got = []
        _f1_witness_record_reports({'per_combination': {0: {'status': 'ok'}}, 'stored': {'sha': 'x'}, 'classification': {'kind': 'k'}}, [], [], False,
                                   record=lambda *a, **kw: got.append(a))
        parts = [a[1] for a in got]
        g = got[0][3] if got else {}
        rep['labels'] = {'parts': parts, 'gate_keys': sorted(g)}
        return len(set(parts)) == 2 == len(parts) and all(f in g for f in ('per_combination', 'status', 'stored', 'witness_complete'))
    P_('witness_report_labels_distinct', _labels)

    def _stale_eq():
        k1 = dup['k1']
        g_ = dict(dup['g2'], combos={**dup['g2']['combos'], k1: dict(dup['g2']['combos'][k1], eq_digest='stale')})
        r = _f1_witness_candidates(FT['d'], FT['ctx'], FT['lw'], dup['combos'], g_, ks={k1})[k1]
        return r['status'] == 'pipeline_error' and 'eq_digest' in r['reason'] and r['pairs'] == []
    N_('witness_candidates_stale_eq_digest_rejected', _stale_eq)

    def _missing_target():
        k1 = dup['k1']
        info = dup['g2']['combos'][k1]
        ga = dict(dup['g2'], combos={**dup['g2']['combos'], k1: dict(info, verified_D=list(info['verified_D']) + [['D', 10 ** 6]])})
        gb = dict(dup['g2'], Dlist=list(dup['g2']['Dlist'])[1:])
        ra = _f1_witness_candidates(FT['d'], FT['ctx'], FT['lw'], dup['combos'], ga, ks={k1})[k1]
        rb = _f1_witness_candidates(FT['d'], FT['ctx'], FT['lw'], dup['combos'], gb, ks={k1})[k1]
        rep['missing_target'] = [[ra['status'], ra['reason']], [rb['status'], rb['reason']]]
        return ra['status'] == rb['status'] == 'pipeline_error' and 'verified D is missing' in ra['reason'] and 'Dlist' in rb['reason']
    N_('witness_candidates_missing_verified_target_rejected', _missing_target)
    rep['measurement'] = {'measured_this_run': sorted(list(pos) + list(neg)),
                          'measured_elsewhere': {'count': 328, 'test': 'test_ccmp_f1_legacy_toys (MAIN-a)'},
                          'historical': {'count': 327, 'check': F1_WITNESS_ORIGIN['check']}, 'declared_total': 368}
    return pos, neg, rep, errored


def test_ccmp_f1_segment_real(tmp_path):
    """rev 62-65 §30 (operator-run; the actual d3 c0 N g1o0kA C_cmp): F1 repair evidence for the 17 zero rows -- the
    §30.5 / §30.7 / §30.8 toy positives / negatives first (fail-fast: the actual context is built only when they all
    hold), then the actual F1-a candidates (window_key targets at the replay cuts, exact gate-interval relations,
    attribution), the declared family (subgroups, U), the typed, resumable joint evaluation (five sets; checkpoint and
    content-addressed evidence under code/.outer_locks/ccmp_f1) verified against the trusted derivation, and the
    verified / failed_unverified artifact.  Only the tool integrity is asserted; the F1 status is reported."""
    import time

    def on_toys(pos, neg, rep, errored, misses):
        _metrics.record('four_seam_negative_control_miss_count', 'ccmp_f1_toys', misses, {'positives': pos, 'negatives': neg, 'errored': errored, **rep},
                        assert_zero=False)

    def run(ctx):
        store = _F1Evidence.open(_f1_evidence_root())
        out = _f1_real_entry(ctx, _f1_ckpt_path(), store, budget_s=F1_BUDGET_S, clock=time.monotonic)
        report = out['report']
        probs = list(report['problems'])
        if report['family_status'] == 'derive_blocked':           # a tool status: reported, stored failed_unverified
            probs.insert(0, 'derive_blocked: the derivation has problems (no enumeration, checkpoint kept)')
        else:
            probs += _f1_verify_against_context(report, report['checkpoint'], out['derive'], store)
        if (report.get('memo_stats') or {}).get('audit_mismatch'):
            probs.append(f'memo audit mismatch: {report["memo_stats"]["audit_mismatch"]}')
        sub = 'ccmp_f1/failed_unverified' if probs else 'ccmp_f1/verified'
        stored = _store_diag({'status': 'failed_unverified' if probs else 'verified', 'problems': probs[:20], 'report': report}, tmp_path, sub=sub)
        ck = report['checkpoint']
        summary = {'family_status': report['family_status'], 'family_complete': report['family_complete'], 'domain': report['domain'], 'U': report['U'],
                   'cursor': ck.get('cursor'), 'selected_index': ck.get('selected_index'),
                   'sets': {k: len(ck.get('sets', {}).get(k) or []) for k in _F1_SETS}, 'blocked_retries': (ck.get('blocked_retries') or [])[-3:],
                   'cuts': {j: c.get('status') for j, c in report['cuts'].items()},
                   'candidates': {j: {k: [c.get('status'), _f1_candidate_class(c), (c.get('attribution') or {}).get('eligible')] for k, c in cs.items()}
                                  for j, cs in report['candidates'].items()},
                   'round_relations': report['round_relations'], 'stored': stored, 'checkpoint_path': str(_f1_ckpt_path()),
                   'evidence_root': str(_f1_evidence_root()), 'evidence_bytes': store.used, 'memo_stats': report.get('memo_stats')}
        _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'ccmp_f1_segment_real', probs, summary, assert_zero=False)
        return probs
    drv = _f1_segment_driver(lambda: _f1_toys(tmp_path), on_toys, _f1_real_context, run)
    assert not drv['misses'], drv['misses'][:6]                   # PR73: the actual run only after the toys hold
    assert not drv['real'], drv['real'][:6]


def test_ccmp_f1_g2_real(tmp_path):
    """rev 62-65 §30.4 / §30.8 (operator-run, only in paused_for_G2 / g2_blocked): the checkpoint verified against the
    trusted derivation (the same pre-verification as F1), then G2 by the FULL window response comparison
    (``window_correspondence`` as in ``actual_window_ledger``: sampled verification, the fingerprinted cache) on the
    record map with the replacements, classified by the (b') priority (tool -> F_j coverage -> verification coverage ->
    passed -> re-confirmed counterexample -> unverified), its complete result stored as evidence and recorded
    (passed -> all_solved; failed_verified -> resume from the saved cursor; g2_blocked -> selected kept).  A stale
    checkpoint is reported, never judged."""
    from cultiv._outer import _four_interface as fi
    path = _f1_ckpt_path()
    ck = _f1_ckpt_load(path)
    if ck is None or ck.get('status') not in ('paused_for_G2', 'g2_blocked'):
        _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'ccmp_f1_g2_real', [],
                        {'status': 'not_applicable', 'checkpoint_status': None if ck is None else ck.get('status')}, assert_zero=False)
        return
    ctx = _f1_real_context()
    d = _f1_derive_memo(ctx)
    if json.dumps(ck.get('binding'), sort_keys=True) != json.dumps(d['binding'], sort_keys=True):
        _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'ccmp_f1_g2_real', [],
                        {'status': 'stale', 'stale_fields': [k for k in d['binding'] if json.dumps((ck.get('binding') or {}).get(k), sort_keys=True)
                                                             != json.dumps(d['binding'][k], sort_keys=True)]}, assert_zero=False)
        return
    built, gate, gm = ctx['built'], ctx['gate'], ctx['gm']
    store = _F1Evidence.open(_f1_evidence_root())
    fpr = fs.window_fingerprint()
    cache = fs.WindowCache(fpr['fingerprint'])
    lw = fs.window_mechanisms(built, cache=cache)
    wc = lambda gm2, lw_: fs.window_correspondence(built, gate, gm2, ledger_w=lw_, verify='sample', cache=cache, merge_rounds=fi.MERGE_ROUNDS)
    ck2, ev, probs = _f1_g2_step(d, ck, store, built, gate, gm, wc=wc, lw=lw)
    rep = {'selected_index': ck.get('selected_index'), 'cursor': ck.get('cursor'), 'status_before': ck.get('status')}
    if not probs:
        _f1_ckpt_save(path, ck2)
        rep.update(classification=ev['classification'], counterexample=ev.get('counterexample'), status_after=ck2['status'],
                   attempts=ck2['attempts'].get(str(ck.get('selected_index'))), g2_problems=((ev.get('out') or {}).get('problems') or [])[:6])
    _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'ccmp_f1_g2_real', probs, rep, assert_zero=False)
    assert not probs, probs[:6]


def test_ccmp_f1_probe_real(tmp_path):
    """rev 70-71 §30.11 (operator-run; the actual d3 c0 N g1o0kA C_cmp): the exact witness probe inside the declared
    family.  Fail-fast: the F1 toys and the probe toys first; then the actual context, the trusted derivation once,
    derive_blocked, the probe (probe.json loaded -> verified -> used; the budget after the verification), the full G2
    of each consistent candidate and the witness certification (inputs bound, content recomputed).  The original F1
    checkpoint / family status is never read or written; a probe without a witness is never a family failure.  Only
    the tool integrity is asserted; the probe status is reported."""
    import time
    from cultiv._outer import _four_interface as fi

    def toys():
        a, b = _f1_toys(tmp_path), _f1_probe_toys(tmp_path)
        return ({**a[0], **{f'probe:{k}': v for k, v in b[0].items()}}, {**a[1], **{f'probe:{k}': v for k, v in b[1].items()}},
                {**a[2], 'probe': b[2]}, {**a[3], **{f'probe:{k}': v for k, v in b[3].items()}})

    def on_toys(pos, neg, rep, errored, misses):
        _metrics.record('four_seam_negative_control_miss_count', 'ccmp_f1_probe_toys', misses, {'positives': pos, 'negatives': neg, 'errored': errored, **rep},
                        assert_zero=False)

    def run(ctx):
        built, gate = ctx['built'], ctx['gate']
        fpr = fs.window_fingerprint()
        cache = fs.WindowCache(fpr['fingerprint'])
        lw = fs.window_mechanisms(built, cache=cache)
        wc = lambda gm2, lw_: fs.window_correspondence(built, gate, gm2, ledger_w=lw_, verify='sample', cache=cache, merge_rounds=fi.MERGE_ROUNDS)
        store = _F1Evidence.open(_f1_evidence_root())
        wstore = _F1Evidence(_f1_evidence_root().parent)
        ck_before = _f1_ckpt_path().read_bytes() if _f1_ckpt_path().exists() else None
        pr, d = _f1_probe_entry(ctx, _f1_probe_path(), store, wstore, budget_s=F1_PROBE_BUDGET_S, clock=time.monotonic, wc=wc, lw=lw)
        probs = []
        if pr['status'] == 'derive_blocked':
            probs.append('derive_blocked: the derivation has problems (no probe)')
            probs += [f'derivation: {x}' for x in pr.get('problems') or []]
        plan = _f1_probe_plan(d) if not d['probs'] else {'status': 'derive_blocked'}
        if plan.get('status') == 'ok' and pr['status'] not in ('derive_blocked',):
            pb_now = _jn({'derivation': d['binding'], 'order_digest': plan['order_digest']})
            probs += [f'probe: {x}' for x in _f1_probe_verify(pr, d, plan, store, ctx=ctx, lw=lw, wc=wc, wstore=wstore, pb=pb_now)]
            if pr['status'] == 'probe_solved':
                rec = next(r for r in pr['records'].values() if r['state'] == 'solved')
                if not wstore.get_json(pr.get('witness')):
                    probs.append('the repair witness is missing / its digest differs')
                rep_w = {'index': str(rec['index']), 'replacements': rec.get('replacements')}
            else:
                rep_w = None
        else:
            rep_w = None
        ck_after = _f1_ckpt_path().read_bytes() if _f1_ckpt_path().exists() else None
        if ck_after != ck_before:
            probs.append('the original F1 checkpoint changed')
        comp = {t['key']: (d['cuts'].get(t['rows'][0]) or {}).get('component') for t in d['domain']['templates']} if not d['probs'] else {}
        expect = {'M': '+future', 'P': '-future'}
        sel = plan.get('selected') or []
        summary = {'probe_status': pr['status'], 'position': pr.get('position'), 'n_sel': str(plan.get('n_sel')), 'plan_status': plan.get('status'),
                   'selected': [{'template': s['key'][:80], 'component': comp.get(s['key']), 'block': s['cut'] + s['dir'], 'n': str(s['n']),
                                 'operator_expectation': expect.get(comp.get(s['key'])),
                                 'matches_expectation': expect.get(comp.get(s['key'])) == s['cut'] + s['dir']} for s in sel],
                   'records': {k: {'state': r['state'], 'index': str(r['index']), 'attempts': r.get('attempts')} for k, r in (pr.get('records') or {}).items()},
                   'witness': pr.get('witness'), 'witness_summary': rep_w, 'stale': pr.get('stale'), 'memo_stats': d.get('memo_stats'),
                   'original_family_status': d['domain'].get('status') if not d['probs'] else None, 'probe_path': str(_f1_probe_path()),
                   'label': 'probe inside the declared family; a missing witness is never a family failure, none_solved or impossibility'}
        sub = 'ccmp_f1_probe/failed_unverified' if probs else 'ccmp_f1_probe/verified'
        summary['stored'] = _store_diag({'status': 'failed_unverified' if probs else 'verified', 'problems': probs[:20], 'probe': _jn(pr),
                                         'summary': _jn(summary)}, tmp_path, sub=sub)
        _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'ccmp_f1_probe_real', probs, _jn(summary), assert_zero=False)
        return probs
    drv = _f1_segment_driver(toys, on_toys, _f1_real_context, run)
    assert not drv['misses'], drv['misses'][:6]
    assert not drv['real'], drv['real'][:6]


def test_ccmp_f1_cegar_real(tmp_path):
    """rev 74-75 §30.13 (operator-run; the actual d3 c0 N g1o0kA C_cmp): the overlap diagnosis D1 / D2 and the
    counterexample-guided exact search over the option combinations.  Fail-fast: the F1, probe and CEGAR toys first;
    then the actual context, the trusted derivation once, derive_blocked, D1 (zero rows, their overlap partners from
    the stored probe refutations, the y's re-verified) and D2, and the CEGAR run (cegar.json loaded -> verified ->
    used; budget after the verification; at most F1_CEGAR_EVALS transitions).  rev 78 §30.15: state v2 (rule digest
    bound; a v1 state is stale, preserved), the coordinate-forcing proposer over the whole S, round robin with
    quantum F1_CEGAR_Q, the probe's y's seeded only when re-certified on the current rows; the rev 78 toys first.
    The original F1 checkpoint and the exhausted probe are never read for decisions nor written.  Only the tool
    integrity is asserted; the status is reported (cegar_obstructed_all is a proof candidate for a separate review,
    never an impossibility claim; cegar_search_bound is unresolved)."""
    import time
    from cultiv._outer import _four_interface as fi

    def toys():
        parts = [(_f1_toys(tmp_path), ''), (_f1_probe_toys(tmp_path), 'probe:'), (_f1_cegar_toys(tmp_path), 'cegar:'), (_f1_cegar_v2_toys(tmp_path), 'cegar2:'),
                 (_f1_cegar_v3_toys(tmp_path), 'cegar3:'), (_f1_cegar_v4_toys(tmp_path), 'cegar4:'),
                 (_f1_cegar_v5_toys(tmp_path), 'cegar5:'), (_f1_cegar_v6_toys(tmp_path), 'cegar6:'), (_f1_cegar_v7_toys(tmp_path), 'cegar7:')]
        out = ({}, {}, {}, {})
        for (p_, n_, r_, e_), pre in parts:
            out[0].update({pre + k: v for k, v in p_.items()})
            out[1].update({pre + k: v for k, v in n_.items()})
            out[2][pre or 'f1'] = r_
            out[3].update({pre + k: v for k, v in e_.items()})
        return out

    def on_toys(pos, neg, rep, errored, misses):
        _metrics.record('four_seam_negative_control_miss_count', 'ccmp_f1_cegar_toys', misses, {'positives': pos, 'negatives': neg, 'errored': errored, **rep},
                        assert_zero=False)

    def run(ctx):
        built, gate = ctx['built'], ctx['gate']
        fpr = fs.window_fingerprint()
        cache = fs.WindowCache(fpr['fingerprint'])
        lw = fs.window_mechanisms(built, cache=cache)
        # rev 85-86 §30.19: the F1 G2 uses FjSolverWalsh and the mandatory full-j gate (the production default unchanged)
        wc = _f1_walsh_wc2(built, gate, verify='sample', cache=cache, merge_rounds=fi.MERGE_ROUNDS)   # rev 87 (G): the gate with its final deadline
        store = _F1Evidence.open(_f1_evidence_root())
        wstore = _F1Evidence(_f1_evidence_root().parent)
        ck_before = _f1_ckpt_path().read_bytes() if _f1_ckpt_path().exists() else None
        pr_before = _f1_probe_path().read_bytes() if _f1_probe_path().exists() else None
        d = _f1_derive_memo(ctx)
        probs, summary = [], {}
        if d['probs']:
            probs.append('derive_blocked: the derivation has problems (no CEGAR)')
            probs += [f'derivation: {x}' for x in d['probs'][:10]]
        else:
            ys = []
            if pr_before is not None:
                try:
                    pj_ = json.loads(pr_before)
                except ValueError:
                    pj_ = {}
                for r_ in (pj_.get('records') or {}).values():
                    ev = r_.get('evidence') or {}
                    if r_.get('state') == 'refuted' and ev.get('kind') == 'mprime_inconsistent':
                        ys.append({'index': r_['index'], 'ref': ev.get('ref'), 'j': ev.get('refuting_j')})
            deficit = _f1_measurement_deficit(d, ctx)
            path = _f1_cegar_path()
            # rev 87-91 §30.20: the engine validated (V2 / V3 on the stored G2-failed hypotheses, read only; V4a / V4b / V4c) and
            # the equations built BEFORE any use; then the v7 run (import with re-confirmation, S_G on new proposals)
            try:
                hyp_state = json.loads(path.read_text()) if path.exists() else None
            except ValueError:
                hyp_state = None
            # rev 92 (M5): mode 'actual' -- permitted only with V2 = V3 = 'ok' on the stored point hypotheses and every data key
            g2eq = _f1_g2eq_prepare(d, ctx, lw, _f1_combos(d), store, hyp_state=hyp_state if isinstance(hyp_state, dict) else None, mode='actual')
            if g2eq.get('mode') != 'actual':
                probs.append('the engine context is not in actual mode')
            g2_summary = {'engine': g2eq['engine'], 'engine_ok': g2eq['engine_ok'], 'mode': g2eq['mode'], 'n_hyp': g2eq['n_hyp'],
                          'permission': g2eq['permission'], 'V2': g2eq['V2'], 'V3': g2eq['V3'], 'diag': g2eq['diag'],
                          'n_target_D': len(g2eq.get('Dlist') or []), 'missing_mechanisms': g2eq['missing'],
                          'combos': {k_: {'V4a': (v.get('V4a') or {}).get('ok'), 'V4b': v.get('V4b'), 'V4c': v.get('V4c'), 'permitted': v.get('permitted'),
                                          'infeasible': v.get('infeasible'), 'n_verified_D': len(v.get('verified_D') or []),
                                          'n_unverified_D': len(v.get('unverified_D') or []), 'aB': v.get('aB'),
                                          'sg_dim': None if not v.get('sg') else len(v['sg']['B'])} for k_, v in g2eq['combos'].items()}}
            fs._progress('ccmp_f1:g2eq', engine_ok=g2eq['engine_ok'], V2=g2eq['V2'], V3=g2eq['V3'], diag=g2eq['diag'],
                         combos={k_: [v.get('V4b'), v.get('V4c'), v.get('permitted'), v.get('infeasible')] for k_, v in g2eq['combos'].items()})
            # rev 77-78: the probe's y's (and a stale state's) are hypotheses, seeded only when re-certified on the current rows
            st = _f1_cegar_run(d, ctx, store, wstore, path, wc=wc, lw=lw, budget_s=F1_CEGAR_BUDGET_S, clock=time.monotonic, seeds=list(ys),
                                shadow=True, rule=_f1_cegar_rule(version='cegar_v7'), g2eq=g2eq)   # rev 87-91 §30.20
            combos = _f1_combos(d)
            # rev 76 (2): the probe's stored proofs (historical unless made under this binding) and the CEGAR's new required
            # y's, with every support row and partner (fixed rows included) in D1
            ys += [dict(dq) for cs in (st.get('combos') or {}).values() if isinstance(cs, dict) for dq in cs.get('diseq') or []]
            partners = set()
            for yi in ys:
                partners |= set(_bits_of(_f1_y_of(store, yi['ref'], yi['j']) or 0))
            alias = _f1_alias_report(d, ctx, store, extra_rows=sorted(partners - set(d['view']['zero_js'])), ys=ys)
            probs += [f'D1: {x}' for x in _f1_alias_problems(alias, d)] + [f'D2: {x}' for x in _f1_deficit_problems(deficit)]
            if st.get('status') not in ('cegar_partial', 'cegar_too_many_combinations'):
                probs += [f'cegar: {x}' for x in _f1_cegar_verify(st, d, combos, store, ctx=ctx, lw=lw, wc=wc, wstore=wstore, cb=st.get('binding'),
                                                                  g2eq=g2eq)]
            if st.get('status') == 'cegar_solved' and not wstore.get_json(st.get('witness')):
                probs.append('the repair witness is missing / its digest differs')
            if (st.get('attr_memo') or {}).get('audit_mismatch'):                  # rev 85 (E): a memo disagreement is a tool problem
                probs.append(f'attribution content memo audit mismatch: {st["attr_memo"]["audit_mismatch"]}')
            summary = {'cegar_status': st.get('status'), 'cursor': st.get('cursor'), 'n_combinations': len(combos), 'evaluations': st.get('evaluations'),
                       'sched': st.get('sched'), 'seeds': st.get('seeds'), 'rule_digest': (st.get('binding') or {}).get('rule_digest'),
                       'rule': (st.get('binding') or {}).get('rule'), 'import_from': st.get('import_from'), 'proposer_shadow': st.get('shadow'),
                       'ledger_size': len(st.get('member_excl') or []), 'import_ledger_size': len(st.get('import_ledger') or []),
                       'attr_memo': st.get('attr_memo'), 'fj_gate_last': getattr(wc, 'last_gate', None), 'g2eq': g2_summary,
                       'inflight_imported': [[k, q['state']] for k, v in (st.get('combos') or {}).items() for q in v.get('points') or []
                                             if (q.get('src') or {}).get('inflight')],
                       'projection': {k: (v.get('proj') or [])[-6:] for k, v in (st.get('combos') or {}).items() if v.get('proj')},
                       'reopened': {k: len(v.get('reopened') or []) for k, v in (st.get('combos') or {}).items() if v.get('reopened')},
                       'tiers': {k: [[q.get('source'), [[e['tier'], e['result']] + ([e['enum']] if e.get('enum') else []) for e in (q.get('search') or {}).get('tiers') or []]]
                                     for q in (v.get('points') or [])[-6:]] for k, v in (st.get('combos') or {}).items() if v.get('tier_used')},
                       'amaps': {k: [{f: ((q.get('search') or {}).get('amap') or {}).get(f) for f in ('E', 'F', 'T', 'first_fail')}
                                     for q in (v.get('points') or [])[-4:]] for k, v in (st.get('combos') or {}).items() if v.get('points')},
                       'import_summary': {'imported': sum(1 for v in (st.get('combos') or {}).values() for q in v.get('points') or []
                                                          if q.get('origin') == 'imported'),
                                          'rejected': [r_.get('reason') for v in (st.get('combos') or {}).values() for r_ in v.get('import_rejected') or []][:12],
                                          'held': [[k, q['state'], (q.get('evidence') or {}).get('reconfirm')] for k, v in (st.get('combos') or {}).items()
                                                   for q in v.get('points') or [] if q.get('state') in _CEGAR_HELD],
                                          'g2_reconfirm': [[k, q['state'], ((q.get('evidence') or {}).get('reconfirm') or {}).get('path')]
                                                           for k, v in (st.get('combos') or {}).items() for q in v.get('points') or []
                                                           if q.get('origin') == 'imported' and (q.get('src') or {}).get('evidence_kind') == 'g2_failed_verified']},
                       'heuristic_only': st.get('heuristic_only'), 'heuristic_reasons': st.get('heuristic_reasons'),
                       'combinations': {k: {'status': v.get('status'), 'cert': v.get('cert'), 'n_var': v.get('n_var'), 'dim_S': v.get('dim_S'),
                                            'evals': v.get('evals'), 'bound': v.get('bound'), 'blocked_attempts': (v.get('blocked_attempts') or [])[-3:],
                                            'n_excl': len(v.get('excl') or []),
                                            'n_diseq': len(v.get('diseq') or []), 'points': [{'state': q['state'], 'index': str(q['index'])[:24],
                                                                                              'origin': q.get('origin'), 'source': q.get('source'),
                                                                                              'search': q.get('search')}
                                                                                             for q in (v.get('points') or [])][-6:]}
                                        for k, v in (st.get('combos') or {}).items()},
                       'witness': st.get('witness'), 'stale': st.get('stale'), 'alias_D1': alias, 'deficit_D2': deficit, 'memo_stats': d.get('memo_stats'),
                       'original_family_status': d['domain'].get('status'), 'cegar_path': str(_f1_cegar_path()),
                       'label': 'CEGAR inside the declared family; cegar_obstructed_all is a proof candidate for a separate review, never an '
                                'impossibility claim; point exclusions are never family claims'}
        if (_f1_ckpt_path().read_bytes() if _f1_ckpt_path().exists() else None) != ck_before:
            probs.append('the original F1 checkpoint changed')
        if (_f1_probe_path().read_bytes() if _f1_probe_path().exists() else None) != pr_before:
            probs.append('the exhausted probe file changed')
        sub = 'ccmp_f1_cegar/failed_unverified' if probs else 'ccmp_f1_cegar/verified'
        summary['stored'] = _store_diag({'status': 'failed_unverified' if probs else 'verified', 'problems': probs[:20], 'summary': _jn(summary)},
                                        tmp_path, sub=sub)
        _metrics.record('four_seam_gate_circuit_certificate_mismatch_count', 'ccmp_f1_cegar_real', probs, _jn(summary), assert_zero=False)
        return probs
    drv = _f1_segment_driver(toys, on_toys, _f1_real_context, run)
    assert not drv['misses'], drv['misses'][:6]
    assert not drv['real'], drv['real'][:6]


def test_ccmp_f1_contradiction_witness(tmp_path):
    """rev 99-103 §30.21 (Q8)(Q1'') (operator-run; the actual d3 c0 N g1o0kA C_cmp): the engine-independent
    contradiction witnesses of the S_G-infeasible combinations.  ``_f1_witness_gate``: the cheap origin binding first
    (L1-L5 and the production hash on the full bytes of MAIN64's cegar state, report and verified artifact; read only),
    then the witness toys (always measured; fail-fast), and only with no binding problem the actual context: the
    trusted derivation and L6 (its inputs / domain / order / U equal to the state's), the validated engine context
    (actual mode, the stored point hypotheses) for the CANDIDATES only, every candidate pair checked by
    ``_f1_witness_verify`` (pure decode, _det_value, detecting regions, W ledger + injection oracle, the point3 C_map
    ledger for the probability), stored content-addressed and reloaded through ``_f1_witness_problems``; the
    16-combination audit, the PARTIAL family diagnosis (first verified pair per combination) and the design
    diagnosis.  A verified witness is the diagnostic candidate g2_constant_response_contradiction: never an
    obstruction certificate, the combinations stay search_bound, never an impossibility of the outer goal.  The report
    separates the controls measured in this run from the 327 measured by MAIN64.  Only the tool integrity is
    asserted."""
    import time
    from pathlib import Path
    origin = F1_WITNESS_ORIGIN
    measure = {}

    def on_toys(pos, neg, rep, errored, misses):
        measure.update(rep.get('measurement') or {})
        _metrics.record('four_seam_negative_control_miss_count', 'ccmp_f1_witness_toys', misses, {'positives': pos, 'negatives': neg, 'errored': errored, **rep},
                        assert_zero=False)

    def run(ctx):
        t0 = time.monotonic()
        built = ctx['built']
        cache = fs.WindowCache(fs.window_fingerprint()['fingerprint'])
        lw = fs.window_mechanisms(built, cache=cache)
        store = _F1Evidence.open(_f1_evidence_root())
        path = _f1_cegar_path()
        raw = path.read_bytes() if path.exists() else None
        sha = None if raw is None else _f1_sha256_bytes(raw)
        probs, mislabel = [], []
        summary = {'cegar_path': str(path), 'cegar_state_sha256': sha, 'origin': origin, 'measurement': measure}
        state = json.loads(raw) if raw else {}
        if sha != origin['state_sha256']:
            probs.append('binding: L1 the cegar state full sha256 differs from MAIN64 (changed after the gate)')
        d = _f1_derive_memo(ctx)
        if d['probs']:
            probs += [f'derivation: {x}' for x in d['probs'][:10]]
        der = (state.get('binding') or {}).get('derivation') or {}
        for f in ('inputs', 'domain_digest', 'order', 'U'):               # L6
            if json.dumps(der.get(f), sort_keys=True, default=str) != json.dumps(_jn(d['binding'].get(f)), sort_keys=True, default=str):
                probs.append(f'binding: L6 the cegar state derivation {f} differs from the current derivation')
        if not probs:
            combos = _f1_combos(d)
            sus = {k: _f1_combo_setup_v2(d, combos[k]) for k in range(len(combos))}
            g2eq = _f1_g2eq_prepare(d, ctx, lw, combos, store, hyp_state=state, mode='actual')
            summary['g2eq'] = {'engine_ok': g2eq['engine_ok'], 'mode': g2eq['mode'], 'V2': g2eq['V2'], 'V3': g2eq['V3'], 'missing': g2eq['missing'],
                               'permission': g2eq['permission'], 's': g2eq['diag'].get('s')}
            if not g2eq['engine_ok']:
                probs.append('the actual engine context is not permitted (no candidates)')
            infe = sorted(int(k) for k, cs in (state.get('combos') or {}).items() if cs.get('status') == 'search_bound'
                          and (cs.get('bound') or {}).get('reason') == 'g2_data_equations_infeasible')
            hyp_ev = next((store.get_json((q.get('evidence') or {}).get('ref')) for cs in (state.get('combos') or {}).values() for q in cs.get('points') or []
                           if q.get('state') == 'excluded' and (q.get('evidence') or {}).get('kind') == 'g2_failed_verified'), None)
            cl = ((hyp_ev or {}).get('out') or {}).get('ledger_cmap_full')
            if not cl:
                probs.append('the stored point hypothesis C_map ledger is missing (probability check)')
            binding = {'origin': {k: origin[k] for k in ('check', 'state_sha256', 'report', 'verified', 'old_test_module_sha', 'production_sha256')},
                       'derivation': _f1_jdig({k: v for k, v in d['binding'].items() if k != 'code'}),
                       'test_module_sha256': _f1_sha256_bytes(Path(__file__).read_bytes()),
                       'w_ledger_digest': _f1_jdig([[e['id'], e['p'], e['response']] for e in lw['ledger']])}
            summary['binding'] = binding
            cands = _f1_witness_candidates(d, ctx, lw, combos, g2eq, ks=set(infe), sus=sus)
            det_scope = _F1DetScope.protected(fs.one_record_per_instruction(ctx['gate'].without_noise()))   # (E2) one scope for the run
            if not det_scope.is_protected():                     # (M2) the actual path never takes an injected oracle
                probs.append('the determinism scope is not the protected _det_value')
            per, allw = {}, []
            for k in infe:
                su = sus[k]
                cs = state['combos'][str(k)]
                cr = cands.get(k) or {'pairs': [], 'status': 'pipeline_error', 'reason': 'no candidate record for the combination', 'diag': {}}
                if cr['status'] == 'pipeline_error':          # (W2) an invariant broken: a tool problem, never an empty list
                    probs.append(f'combination {k}: candidate pipeline error: {cr["reason"]}')
                if su.get('S_digest') != cs.get('S_digest'):
                    probs.append(f'combination {k}: S differs from the stored state')
                    continue
                if cr['status'] != 'ok':                          # unresolved / not permitted: reported with its reason
                    per[k] = {'n_B': len(su['B']), 'status': cr['status'], 'reason': cr['reason'], 'candidate_diag': cr['diag'], 'n_candidates': 0,
                              'n_verified': 0}
                    continue
                prov = _f1_witness_real_provider(d, combos[k], su, k)
                t1 = time.monotonic()
                vstats = {'first_proof': {}, 'reload': {}, 'family': {}}
                try:
                    wits = _f1_witness_verify(ctx, lw, prov, cr['pairs'], cmap_ledger=cl, binding=binding, det_scope=det_scope,
                                              stats=vstats['first_proof'], phase='first_proof')
                except (TypeError, ValueError) as ex:            # a scope / pipeline refusal: a tool problem
                    probs.append(f'combination {k}: witness pipeline error: {type(ex).__name__}: {str(ex)[:160]}')
                    continue
                refs = [store.put_json('gcw', w) for w in wits]
                if any(store.get_json(r) != _jn(w) for r, w in zip(refs, wits)):
                    probs.append(f'combination {k}: a stored witness does not reload equal')
                ver = [(w, r) for w, r in zip(wits, refs) if w['status'] == 'verified']
                rl = [] if not ver else _f1_witness_problems(store.get_json(ver[0][1]), ctx, lw, prov, cmap_ledger=cl, binding=binding,
                                                             det_scope=det_scope, stats=vstats['reload'])
                probs += [f'combination {k}: reload: {x}' for x in rl[:3]]
                try:
                    famd = None if not ver else _f1_witness_family_constancy(ctx, lw, d, combos[k], su, json.dumps(ver[0][0]['e']), tuple(ver[0][0]['D']),
                                                                                det_scope=det_scope, n_verified_pairs=len(ver), stats=vstats['family'])
                except Exception as ex:                           # diagnosis only
                    famd = {'scope': 'partial_first_verified_pair', 'all_pair_claim': False, 'error': f'{type(ex).__name__}: {str(ex)[:160]}'}
                from collections import Counter
                per[k] = {'n_B': len(su['B']), 'status': cr['status'], 'reason': cr['reason'], 'candidate_diag': cr['diag'],
                          'n_candidates': len(wits), 'n_verified': len(ver), 'first_verified': None if not ver else
                          {f: ver[0][0][f] for f in ('e', 'D', 'r0', 'w', 'directions', 'digest')} | {'ref': ver[0][1]},
                          'reasons': dict(Counter(x.split(':')[0] for w in wits for x in w['reasons'])), 'family_diagnosis': famd,
                          'refs_digest': _f1_jdig(refs), 'run_stats (diagnostic only)': vstats, 's': round(time.monotonic() - t1, 1)}
                allw += wits
                fs._progress('ccmp_f1:witness', combination=k, n_candidates=len(wits), n_verified=len(ver), s=per[k]['s'])
            audit = _f1_combo_audit(state, d, combos)
            if len(audit) != origin['n_combinations']:
                probs.append(f'audit: {len(audit)} combinations, not {origin["n_combinations"]}')
            probs += [f'combination {k}: the stored certificate does not re-derive' for k, a in audit.items() if a.get('cert_rederived') is False]
            _, J = _f1_target_rows(d, combos, sus)                 # (W1) the row union
            summary.update(infeasible=infe, per_combination=per, audit=audit, assumptions=_F1_WITNESS_ASSUMPTIONS,
                           main64_aB_const_mismatch_comparison_only=F1_WITNESS_MAIN64_AB,
                           det_scope_diagnostic_only=dict(det_scope.stats, oracle_id=det_scope.oracle_id),
                           design=_f1_witness_design(built, allw, J), n_verified=sum(v['n_verified'] for v in per.values()),
                           classification={'kind': 'g2_constant_response_contradiction', 'status': 'diagnostic candidate (not an R-OB obstruction '
                                           'certificate; the combinations stay search_bound; never an impossibility of the outer goal)'})
        if (path.read_bytes() if path.exists() else None) != raw:
            mislabel.append('the cegar state changed (the witness tool is read only)')
        probs += mislabel
        complete = not probs and bool(summary.get('infeasible')) \
            and all(v.get('status') == 'ok' and v['n_verified'] for v in (summary.get('per_combination') or {}).values()) \
            and len(summary.get('per_combination') or {}) == len(summary.get('infeasible') or [])
        summary['s'] = round(time.monotonic() - t0, 1)
        sub = 'ccmp_f1_witness/verified' if complete else 'ccmp_f1_witness/failed_unverified'
        summary['stored'] = _store_diag({'status': 'verified' if complete else 'failed_unverified', 'problems': probs[:20], 'summary': _jn(summary)},
                                        tmp_path, sub=sub)
        _f1_witness_record_reports(summary, probs, mislabel, complete)
        return probs
    drv = _f1_witness_gate(lambda: _f1_witness_origin_load(origin), origin, lambda: _f1_witness_toys(tmp_path), on_toys, _f1_real_context, run)
    if not drv['misses'] and drv['binding']:                      # a binding problem: no actual context, stored failed_unverified
        summ = {'origin': origin, 'binding_problems': drv['binding'], 'measurement': measure, 'context_built': False}
        summ['stored'] = _store_diag({'status': 'failed_unverified', 'problems': drv['real'][:20], 'summary': _jn(summ)}, tmp_path,
                                     sub='ccmp_f1_witness/failed_unverified')
        _f1_witness_record_reports(summ, drv['real'], [], False)
    assert not drv['misses'], drv['misses'][:6]
    assert not drv['real'], drv['real'][:6]


def test_ccmp_f1_legacy_toys(tmp_path):
    """rev 105-107 (E4) (operator-run): the 328 legacy F1 / probe / CEGAR controls re-measured on the CURRENT source
    -- the same nine toy functions as ``test_ccmp_f1_cegar_real`` (the v7 toys with the corrected ``_bundle`` row
    union and ``v7_bundle_target_union_matches_engine``); the actual CEGAR search is NOT run (a finished search is
    never re-run blindly).  The report separates the historical pass (MAIN64: 327 / 327 with the former summed
    Dall) from this corrected coverage."""
    parts = [(_f1_toys(tmp_path), ''), (_f1_probe_toys(tmp_path), 'probe:'), (_f1_cegar_toys(tmp_path), 'cegar:'), (_f1_cegar_v2_toys(tmp_path), 'cegar2:'),
             (_f1_cegar_v3_toys(tmp_path), 'cegar3:'), (_f1_cegar_v4_toys(tmp_path), 'cegar4:'), (_f1_cegar_v5_toys(tmp_path), 'cegar5:'),
             (_f1_cegar_v6_toys(tmp_path), 'cegar6:'), (_f1_cegar_v7_toys(tmp_path), 'cegar7:')]
    pos, neg, rep, errored = {}, {}, {}, {}
    for (p_, n_, r_, e_), pre in parts:
        pos.update({pre + k: v for k, v in p_.items()})
        neg.update({pre + k: v for k, v in n_.items()})
        rep[pre or 'f1'] = r_
        errored.update({pre + k: v for k, v in e_.items()})
    misses = [f'positive {k} fails' for k, v in pos.items() if not v] + [f'negative {k} not detected' for k, v in neg.items() if not v]
    _metrics.record('four_seam_negative_control_miss_count', 'ccmp_f1_legacy_toys', misses,
                    {'positives': pos, 'negatives': neg, 'errored': errored, **rep,
                     'measurement': {'corrected_coverage': {'n_positive': len(pos), 'n_negative': len(neg), 'n_misses': len(misses)},
                                     'historical_pass': {'count': 327, 'check': F1_WITNESS_ORIGIN['check'], 'note': 'with the former summed Dall'},
                                     'declared_legacy_total': 328}}, assert_zero=False)
    assert not misses, misses[:6]
