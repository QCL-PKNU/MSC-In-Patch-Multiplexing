"""Stage-1 round-2 artifact generators (plan-12 R12; one node per artifact).

Node seconds are recorded (``stage1_generation_seconds.json`` next to ``COLLAB_METRICS_FILE``); under
the operator-confirmed operating policy of 2026-10-30 they are not a failure condition.
Order (one check call may carry several ``--target`` nodes):
``::test_contract``, ``::test_r2``, ``::test_cell[...]`` (needs the R2 artifact; writes a pending_best
cell for d3, the final input_contract cell for d5), ``::test_best[...]`` (best evidence, then the
integrated final cell), ``::test_slices[...]`` and ``::test_opp[...]`` (need the final cell),
``::test_fixtures`` and finally ``::test_manifest``.  Output: ``packing_stage1_r2/``;
``packing_stage1/`` is never written.
These generators are part of the Stage-1 source fingerprint; the acceptance tests are not.
"""

import json
import os
import time
from pathlib import Path

import pytest
import stim

from cultiv import _packed_contract as pc
from cultiv import _stage1_artifacts as sa
from cultiv._construction import _common_interface as ci
from cultiv._construction import _packed_certification as cert
from cultiv._construction import _packed_normalisation as pn
from cultiv._construction import _packed_realisation as pr


# ── payloads (also used by the acceptance recomputation of R1 / R2) ──────

def contract_payload() -> dict:
    out = {'output_contract': {}, 'winners': {}, 'reserved_ledgers': {},
           'tied_square_origins': pc.tied_origins_note()}
    jobs = [(env, d) for env in pc.ENVELOPE_NAMES for d in pc.DCOLORS]
    contracts = dict(zip(jobs, pn.parallel_map(pn.output_contract_job, jobs)))
    for env in pc.ENVELOPE_NAMES:
        out['reserved_ledgers'][env] = pc.reserved_ledger(env)
        for d in pc.DCOLORS:
            out['output_contract'][f'{env}/d{d}'] = contracts[(env, d)]
    for d in pc.DCOLORS:
        for c in pc.CORNERS:
            out['winners'][f'd{d}/c{c}'] = pc.winner_record(d, c)
    # h2 (comparison diagnostic, not a path): the BR_B output (B, standard) on every envelope
    out['h2_BR_B_output'] = {}
    for env in pc.ENVELOPE_NAMES:
        code = ci.rect_code(*pc.rect_of(pc.ENVELOPES[env]), 'B', 'standard', name=f'(B,standard)[{env}]')
        dd = ci.code_distances(code, brute=False, stim_cross=True)
        out['h2_BR_B_output'][env] = {'check': ci.code_check(code),
                                      'distances': {k: dd[k].get('value') for k in 'XZ'},
                                      'bulk_tiles_differing_from_P*': sum(
                                          1 for t in code.tiles if len(t.pauli) == 4
                                          and t.pauli not in pc.pstar(env).tile_paulis),
                                      'scope': 'comparison diagnostic only'}
    out['h3'] = {'fixture': pc.h3_fixture(), 'records': pc.h3_records()}
    return out


def r2_payload() -> dict:
    jobs = [(d, c) for d in pc.DCOLORS for c in pc.CORNERS]
    recs = {f'd{d}/c{c}': rec for (d, c), rec in zip(jobs, pn.parallel_map(pn.escape_output_job, jobs))}
    return {'records': recs, 'per_cell': 'every (dcolor, envelope, corner) cell uses the record of its (dcolor, corner); '
                                         'the Escape output does not depend on the envelope',
            'rule': 'only k_tile = 1 and S_act = S_tile cells are evaluated with the k = 1 contract',
            'regressions': r2_regressions()}


def r2_regressions() -> dict:
    """Hand examples of the extraction: an entangled outside qubit, and a fixed extra stabilizer (k_tile = 2)."""
    out = {}
    # Q0 = {0, 1}, tile Z0Z1, X = X0X1, Z = Z0; body R(2), CX 0->2 entangles qubit 2; R = qubit 3
    c = stim.Circuit('MPP Z0*Z1\nMPP X3*X0*X1\nMPP Z3*Z0\nR 2\nCX 0 2')
    t = [stim.PauliString('ZZ__')]
    rec = cert.output_extraction(c, 4, [0, 1], 3, t, stim.PauliString('XX__'), stim.PauliString('Z___'))
    rec.pop('_extra')
    out['entangled_outside_qubit'] = {'record': rec, 'ok': rec['d']['entangled_outside_qubits'] == [2]
                                      and rec['d']['S_Q0_R'] == 1 and not rec['e']['valid']}
    # Q0 = {0, 1, 2}, tile Z1Z2 only (k_tile = 2), X = X0, Z = Z0; body M(X1X2) fixes an extra stabilizer
    c2 = stim.Circuit('MPP Z1*Z2\nMPP X3*X0\nMPP Z3*Z0\nMPP X1*X2')
    t2 = [stim.PauliString('_ZZ_')]
    rec2 = cert.output_extraction(c2, 4, [0, 1, 2], 3, t2, stim.PauliString('X___'), stim.PauliString('Z___'))
    rec2.pop('_extra')
    out['fixed_extra_stabilizer'] = {'record': rec2, 'ok': rec2['c']['k_tile'] == 2 and rec2['a']['k_act'] == 1
                                     and rec2['c']['n_extra_generators'] == 1 and not rec2['S_act_equals_S_tile']
                                     and rec2['e']['valid']}
    out['ok'] = all(v['ok'] for v in out.values())
    return out


def _harness_h_regression() -> dict:
    """1-qubit H channel with a noiseless reference: d_win = 1 (stim = BFS = exhaustive)."""
    c = stim.Circuit('MPP X1*X0\nMPP Z1*Z0\nTICK\nX_ERROR(0.001) 0\nZ_ERROR(0.001) 0\nTICK\nH 0\n'
                     'MPP X1*Z0\nMPP Z1*X0\nOBSERVABLE_INCLUDE(0) rec[-4] rec[-2]\nOBSERVABLE_INCLUDE(1) rec[-3] rec[-1]')
    dem = c.detector_error_model(decompose_errors=False)
    errs = cert._dem_errors(dem)
    out = {}
    for obs in (0, 1):
        f = cert._filter_dem(dem, obs)
        sg = len(f.shortest_graphlike_error())
        bw, _ = cert.bfs_distance(errs, dem.num_detectors, obs)
        ex = min((1 for d, o in errs if not d and obs in o), default=None)
        out[f'obs{obs}'] = {'stim': sg, 'bfs': bw, 'exhaustive': ex}
    out['ok'] = all(v == {'stim': 1, 'bfs': 1, 'exhaustive': 1} for k, v in out.items() if k.startswith('obs'))
    return out


def regressions_payload() -> dict:
    """Kept R6 regressions and oracles (plan-10/11; impl-01 window builder, recorded unchanged)."""
    out = {}
    one = ci.Code('1q', (0,), (), ci.pauli([(0, 'X')]), ci.pauli([(0, 'Z')]))
    b = cert.build_window(one, [], noise=None, rounds={'start': 0, 'mid': 0, 'end': 0})
    rk = cert.rank_check(b)
    out['identity_1q'] = {'rank': rk, 'detectors': len(b['detectors']),
                          'ok': rk['M_B'] == 2 and rk['random_B'] == 0 and rk['rank_body_projection'] == 2
                          and rk['equation_holds'] and not b['detectors']}
    z0 = ci.Code('<Z0>', (0,), (ci.Tile(ci.pauli([(0, 'Z')])),), None, None)
    steps = [{'label': 'MX', 'stages': [ci.stage_m([ci.pauli([(0, 'X')])])], 'code': ci.Code('x', (0,), (), None, None)},
             {'label': 'MZ', 'stages': [ci.stage_m([ci.pauli([(0, 'Z')])])], 'code': ci.Code('z', (0,), (), None, None)}]
    b2 = cert.build_window(z0, steps, harness=False, noise=None, rounds={'start': 0, 'mid': 0, 'end': 0},
                           inject={0: [(0, 'X')]})
    resp = cert.injection_response(b2, {0: [(0, 'X')]})
    out['z0_then_mx_mz'] = {'detectors': len(b2['detectors']), 'x0_error_fired': resp[0],
                            'ok': not b2['detectors'] and not resp[0]}
    out['single_qubit_H'] = _harness_h_regression()
    small = ci.rect_code(0, 1, 0, 1, 'A', 'standard', name='2x2')
    b3 = cert.build_window(small, [], rounds={'start': 1, 'mid': 1, 'end': 1})
    dist = cert.window_distances(b3)
    ex = {o: cert.exhaustive_distance(b3, k) for k, o in ((0, 'X'), (1, 'Z'))}
    out['exhaustive_2x2'] = {'stim_bfs': {o: dist[o]['value'] for o in 'XZ'}, 'exhaustive': ex,
                             'mechanisms': dist['n_errors'], 'ok': all(dist[o]['value'] == ex[o] for o in 'XZ')}
    rows = {}
    for size, name in (('5x5', 'D1'), ('5x5', 'BR_c1'), ('5x7', 'D1'), ('5x7', 'BR_c1')):
        ch = ci.candidate_channel(size, name)
        steps = [{'label': f'{name}:{k}', 'stages': [st], 'code': ch['codes'][k + 1] if k + 1 < len(ch['codes']) else ch['codes'][-1]}
                 for k, st in enumerate(ch['stages'])]
        steps[-1]['code'] = ch['codes'][-1]
        bw = cert.build_window(ch['codes'][0], steps, rounds={'start': 2, 'mid': 0, 'end': 2}, noise_slices={2})
        d = cert.window_distances(bw)
        rows[f'{size}/{name}'] = {o: {kk: d[o].get(kk) for kk in ('status', 'value', 'witness_verified')} for o in 'XZ'}
    out['stage0_reproduction'] = {'rows_stage0_model': rows,
                                  'stage0_values': 'D1 / BR_c1 transition windows (single layer): verified weight 1',
                                  'ok': all(min(r[o]['value'] for o in 'XZ') == 1 for r in rows.values())}
    return out


def _window_summary(w: dict) -> dict:
    g = w.get('G_tool', {})
    return {'status': w.get('status'), 'classification': w.get('classification'), 'C': w.get('C'), 'S_R': w.get('S_R'),
            'G_tool_failed': g.get('failed'), 'rank_equation': g.get('i_rank_equation'),
            'terminal': [{k: t[k] for k in ('basis', 'kind', 'class')} for t in w.get('terminal', [])],
            'classical_correlation': w.get('classical_correlation'), 'R5_terminal': w.get('R5_terminal')}


def gate_fixtures() -> dict:
    """plan-12 R4/R6/R3/R5 fixtures with the expectations fixed in the plan (harness rounds 0)."""
    one = cert._C('1q', [0], [], [(0, 'X')], [(0, 'Z')])
    bell = cert._C('bell-resource', [0, 1, 2], [[(1, 'X'), (2, 'X')], [(1, 'Z'), (2, 'Z')]], [(0, 'X')], [(0, 'Z')])
    tel = [ci.stage_m([ci.pauli([(0, 'X'), (1, 'X')])]), ci.stage_m([ci.pauli([(0, 'Z'), (1, 'Z')])])]
    back = [ci.stage_m([ci.pauli([(1, 'X'), (2, 'X')])]), ci.stage_m([ci.pauli([(1, 'Z'), (2, 'Z')])])]
    two = cert._C('2q', [0, 1], [[(0, 'Z'), (1, 'Z')]], [(0, 'X'), (1, 'X')], [(0, 'Z')])
    s2 = [ci.stage_m([ci.pauli([(0, 'Z'), (1, 'Z')])])]
    mz = [ci.stage_m([ci.pauli([(0, 'Z')])])]
    aw = lambda built: pn.window_record(cert.analyse_window(built, None))
    out = {
        'H': aw(cert.run_window_generic(one, [ci.stage_u([('H', [0])])], one, noise=None)),
        'M_Z': aw(cert.run_window(one, mz, one, noise=None)),
        'CE2_misdesignation': aw(cert.run_window(bell, tel, bell, noise=None)),
        'CE2_restoration': aw(cert.run_window(bell, tel + back, bell, noise=None)),
        'two_qubit_positive': aw(cert.run_window(two, s2, two, noise=None)),
    }
    for v in ('drop_detector', 'drop_obs_x', 'dup_detector', 'drop_prep_mpp', 'dependent_observable'):
        out[f'two_qubit_{v}'] = aw(cert.run_window(two, s2, two, noise=None, variant=v))
    summ = {k: _window_summary(v) for k, v in out.items()}
    i = lambda k: summ[k]['rank_equation'] or {}
    checks = {
        'H': (summ['H']['status'] == 'fail_R4' and summ['H']['classification'] == 'non_identity_unitary'
              and summ['H']['C'] == {'X': ['Z'], 'Z': ['X']} and summ['H']['S_R'] == 1
              and i('H').get('M_B') == 2 and i('H').get('random_B') == 1 and i('H').get('O_present') == 0
              and i('H').get('T_rel') == 1),
        'M_Z': (summ['M_Z']['classification'] == 'information_loss' and summ['M_Z']['S_R'] == 0
                and summ['M_Z']['classical_correlation'] == ['Z'] and i('M_Z').get('M_B') == 3
                and i('M_Z').get('random_B') == 2 and i('M_Z').get('D') == 0 and i('M_Z').get('O_present') == 1
                and i('M_Z').get('T_rel') == 0),
        'CE2_misdesignation': summ['CE2_misdesignation']['classification'] == 'output_mismatch',
        'CE2_restoration': summ['CE2_restoration']['classification'] == 'identity',
        'two_qubit_positive': summ['two_qubit_positive']['classification'] == 'identity',
        'b_detector_deleted': summ['two_qubit_drop_detector']['status'] == 'tool_failure'
        and 'i_rank_equation' in summ['two_qubit_drop_detector']['G_tool_failed'],
        'c_observable_X_deleted': summ['two_qubit_drop_obs_x']['status'] == 'tool_failure'
        and {'i_rank_equation', 'vii_terminal'} <= set(summ['two_qubit_drop_obs_x']['G_tool_failed']),
        'duplicate_detector': summ['two_qubit_dup_detector']['status'] == 'tool_failure',
        'preparation_mpp_missing': summ['two_qubit_drop_prep_mpp']['status'] == 'tool_failure',
        'dependent_observable': summ['two_qubit_dependent_observable']['status'] == 'tool_failure',
    }
    # R3 / R5 three-qubit fixture
    c3 = cert._C('c0', [0, 1], [[(0, 'Z'), (1, 'Z')]], [(0, 'X'), (1, 'X')], [(0, 'Z')])
    p3 = cert._C('P', [0, 1, 2], [[(0, 'Z'), (1, 'Z')], [(1, 'Z'), (2, 'Z')]], [(0, 'X'), (1, 'X'), (2, 'X')], [(0, 'Z')])
    zab, zbc = ci.pauli([(0, 'Z'), (1, 'Z')]), ci.pauli([(1, 'Z'), (2, 'Z')])
    pos = [ci.stage_r([(2, 'X')]), ci.stage_m([zab, zbc]), ci.stage_m([zab, zbc])]
    r3neg = [ci.stage_r([(2, 'X')]), ci.stage_m([zab, zbc]), ci.stage_m([zab])]
    r5neg = [ci.stage_r([(2, 'X')]), ci.stage_m([zab]), ci.stage_m([zab])]
    w_pos = aw(cert.run_window(c3, pos, p3, noise=None))
    w_r3 = aw(cert.run_window(c3, r3neg, p3, noise=None))
    w_r5 = aw(cert.run_window(c3, r5neg, p3, noise=None))
    r3 = pn.schedule_consistency(cert.schedule_meta(pos), {'R14': cert.schedule_meta(r3neg)})
    t5 = w_r5['R5_terminal']
    checks['R5_three_qubit_positive'] = w_pos['R5_terminal']['equal'] and w_pos['R5_terminal']['rank_S_T_data'] == 2
    checks['R3_three_qubit_negative'] = (not r3['ok'] and r3['path']['n_meas'] == 4
                                         and r3['consumers']['R14']['n_meas'] == 3 and w_r3['R5_terminal']['equal'])
    checks['R5_three_qubit_negative'] = (t5['missing'] == [ci.pj(zbc)] and t5['extra'] == [[[2, 'X']]]
                                         and t5['rank_intersection'] == 1 and not t5['equal']
                                         and w_r5['classification'] == 'identity')
    # propagation regressions
    prop_ce2 = pn.fixture_propagation(bell, [(bell, tel, bell), (bell, back, bell)])
    prop_mz = pn.fixture_propagation(one, [(one, mz, one), (one, [ci.stage_m([ci.pauli([(0, 'X')])])], one)])
    p3v = [ci.stage_m([ci.pauli([(0, 'Z'), (1, 'Z')])])]
    prop_p3 = pn.fixture_propagation(one, [(one, p3v, one)])
    checks['propagation_CE2_then_restore'] = (prop_ce2['propagated_from'] is None
                                              and prop_ce2['segments'][0]['classification'] == 'output_mismatch'
                                              and prop_ce2['full_window_classification'] == 'identity')
    checks['propagation_MZ_then_any'] = prop_mz['propagated_from'] == 0 and prop_mz['segments'][0]['p2'] \
        and prop_mz['segments'][0]['p3']
    checks['propagation_p3_violation'] = prop_p3['propagated_from'] is None and not prop_p3['segments'][0]['p3']
    return {'windows': summ, 'three_qubit': {'positive': w_pos['R5_terminal'], 'R3_negative': r3,
                                             'R5_negative': t5, 'R3_negative_R5': w_r3['R5_terminal']},
            'propagation': {'CE2_then_restore': prop_ce2, 'MZ_then_any': prop_mz, 'p3_violation': prop_p3},
            'checks': checks, 'all_ok': all(checks.values())}


def real_cell_controls() -> dict:
    """d3 rect c0 best path: R3 negative (last tile measurement of the final round removed: R3 mismatch,
    R5 passes) and the R5 t* negative (plan-11 rule)."""
    cell = pn.Cell(3, 'rect', 0)
    pid = ('A1', ('tip_first', 'all', ('X', 'X')), 'sim', ('none',))
    sched = cell.path_schedule(pid)
    S = sched['stages']
    last = len(S) - 1
    s_r3 = S[:last] + [dict(S[last], paulis=S[last]['paulis'][:-1])]
    centres = pr.centre_map(pn.path_codes(cell, pid))
    r14 = pr.r14_full(cell.w, s_r3, cell.pstar, centres)
    r3 = pn.schedule_consistency(sched['meta'], {'R14': r14['schedule']})
    w3 = cert.analyse_window(cert.run_window(cell.w, s_r3, cell.pstar, noise=None), None)
    out = {'path': pn.pid_str(pid), 'R3_negative': {'R3': r3, 'R5_terminal_equal': w3['terminal_group']['equal'],
                                                    'ok': not r3['ok'] and len(r3['mismatches']) == 1
                                                    and w3['terminal_group']['equal']}}
    # t*: first P* tile (sorted) not in the tracked group just before the first M stage of the last step
    steps = cell.path_steps(pid)
    n_last = len(steps[-1]['stages']) + cert.R_END
    first_last = len(S) - n_last
    k_m = next(i for i in range(first_last, len(S)) if S[i]['type'] == 'M')
    st = cert.CssState(cert._qubit_order(set(cell.w.data) | set(cell.pstar.data) | cert.stage_qubits(S), [cert.REF]),
                       protected=[cert.REF])
    for p in cert._tile_paulis(cell.w):
        st.measure(p)
    for stg in S[:k_m]:
        st.run_stage(stg)
    cand = [p for p in cert._tile_paulis(cell.pstar) if not st.in_group(p)]
    if not cand:
        out['R5_t_star'] = {'status': 'not_applicable'}
        return out
    t_star = cand[0]
    s5 = S[:first_last] + [dict(x, paulis=[p for p in x['paulis'] if p != t_star]) if x['type'] == 'M' else x
                           for x in S[first_last:]]
    w5 = cert.analyse_window(cert.run_window(cell.w, s5, cell.pstar, noise=None), None)
    tg = w5['terminal_group']
    out['R5_t_star'] = {'t_star': ci.pj(t_star), 'terminal': tg,
                        'ok': ci.pj(t_star) in tg['missing'] and tg['rank_intersection'] == tg['rank_P'] - 1
                        and not tg['equal']}
    return out


def fixtures_payload() -> dict:
    out = {'gates': gate_fixtures(), 'real_cell_controls': real_cell_controls(), 'r7': cert.r7_fixtures(),
           'r6_regressions': regressions_payload(), 'r14_controls': pr.r14_controls(),
           'superdense_closures': {f'd{d}/c{c}': pr.superdense_extraction_check(d, c) for d in pc.DCOLORS
                                   for c in pc.CORNERS}}
    cell = pn.Cell(3, 'rect', 0)
    pid = ('A1', ('tip_first', 'all', ('nb', 'nb')), 'sim', ('none',))
    stages = cell.path_stages(pid)
    w = cell.w.data
    a, b = sorted(q for q in w if pc.is_int_site(q))[100:102]
    tampered = list(stages)
    tampered.insert(1, ci.stage_m([ci.pauli([(a, 'X'), (b, 'X')]), ci.pauli([(a, 'Z'), (b, 'Z')])]))
    reordered = list(stages)[::-1]
    out['membership_controls'] = {'genuine': pn.membership(cell, pid, stages),
                                  'bell_measurement_inserted': pn.membership(cell, pid, tampered),
                                  'stages_reordered': pn.membership(cell, pid, reordered)}
    out['membership_controls']['ok'] = (out['membership_controls']['genuine'] == 'A'
                                        and out['membership_controls']['bell_measurement_inserted'] == 'none'
                                        and out['membership_controls']['stages_reordered'] == 'none')
    out['alpha_comparison'] = {f'd{d}': pn.alpha_comparison(d) for d in pc.DCOLORS}
    out['escape_growth_comparison'] = {f'd{d}/c{c}': pn.escape_growth_comparison(d, c)
                                       for d in pc.DCOLORS for c in pc.CORNERS}
    out['gamma_negative_controls'] = ['gamma_measurement_one_slot_move', 'gamma_swap_one_slot_move']
    out['multi_propagation'] = pn.fixture_multi_propagation()
    out['initial_occupancy'] = pr.occupancy_regressions()
    return out


def payload(name: str) -> dict:
    if name == sa.CONTRACT_NAME:
        return contract_payload()
    if name == sa.R2_NAME:
        return r2_payload()
    if name == sa.FIXTURES_NAME:
        return fixtures_payload()
    kind, x = sa.parse_name(name)
    if kind == 'cell':
        # evaluable cell: pending_best (finalised by the best node); input_contract cell: already final
        d, env, c = x
        r2 = sa.read_data(sa.R2_NAME)['records'][f'd{d}/c{c}']
        return pn.evaluate_cell(d, env, c, r2=r2)
    if kind == 'slices':
        units = pn.r6_source_units(sa.read_data(sa.cell_name(*x)))
        return {'units': pn.unit_slice_diagnostics(*x, units), 'scope': 'recorded only; never a criterion'}
    if kind == 'opp':
        d, env, c, k = x
        pids = pn.path_ids(c)[k * sa.OPP_PART_SIZE:(k + 1) * sa.OPP_PART_SIZE]
        return pn.opp_records(d, env, c, pids)
    raise ValueError(name)


# ── generator nodes ───────────────────────────────────────────────────────

def _log_seconds(node: str, seconds: float) -> None:
    """Record a node's wall seconds (information only, never a failure condition)."""
    path = os.environ.get('COLLAB_METRICS_FILE')
    if not path:
        return
    p = Path(path).with_name('stage1_generation_seconds.json')
    try:
        rows = json.loads(p.read_text())
    except (OSError, ValueError):
        rows = {}
    rows[node] = round(seconds, 1)
    p.write_text(json.dumps(rows, indent=1) + '\n')


def _generate(name: str, node: str) -> None:
    t0 = time.time()
    data = payload(name)
    sa.write(name, data, generator=node)
    _log_seconds(node, time.time() - t0)


def test_contract():
    _generate(sa.CONTRACT_NAME, '_packed_normalisation_run_test.py::test_contract')


def test_r2():
    _generate(sa.R2_NAME, '_packed_normalisation_run_test.py::test_r2')


def _cid(x) -> str:
    return '-'.join([f'd{x[0]}', x[1], f'c{x[2]}'] + ([f'p{x[3]}'] if len(x) > 3 else []))


@pytest.mark.parametrize('cell', [_cid(x) for x in sa.CELLS])
def test_cell(cell):
    d, env, c = cell.split('-')
    _generate(sa.cell_name(int(d[1:]), env, int(c[1:])), f'_packed_normalisation_run_test.py::test_cell[{cell}]')


@pytest.mark.parametrize('cell', [_cid(x) for x in sa.D3_CELLS])
def test_best(cell):
    """Best evidence of a pending_best cell, then its integration into the final cell (plan-16 R9 (A))."""
    t0 = time.time()
    d, env, c = cell.split('-')
    x = (int(d[1:]), env, int(c[1:]))
    node = f'_packed_normalisation_run_test.py::test_best[{cell}]'
    pending = sa.read_data(sa.cell_name(*x))
    assert pending.get('integration') == 'pending_best', f'{cell}: cell is not pending_best'
    best = pn.best_path_evidence(*x, pending)
    gen_id = sa.write(sa.best_name(*x), best, generator=node)
    stored_best = sa.read_data(sa.best_name(*x))
    sa.write(sa.cell_name(*x), pn.integrate_cell(pending, stored_best, gen_id), generator=node)
    _log_seconds(node, time.time() - t0)


@pytest.mark.parametrize('cell', [_cid(x) for x in sa.D3_CELLS])
def test_slices(cell):
    d, env, c = cell.split('-')
    _generate(sa.slices_name(int(d[1:]), env, int(c[1:])), f'_packed_normalisation_run_test.py::test_slices[{cell}]')


@pytest.mark.parametrize('part', [_cid((*x, k)) for x in sa.D3_CELLS for k in range(sa.opp_parts(x[2]))])
def test_opp(part):
    d, env, c, k = part.split('-')
    _generate(sa.opp_name(int(d[1:]), env, int(c[1:]), int(k[1:])), f'_packed_normalisation_run_test.py::test_opp[{part}]')


def test_fixtures():
    _generate(sa.FIXTURES_NAME, '_packed_normalisation_run_test.py::test_fixtures')


def test_manifest():
    for d in pc.DCOLORS:
        cells = {}
        for env in pc.ENVELOPE_NAMES:
            for c in pc.CORNERS:
                path = sa.STAGE1_DIR / sa.cell_name(d, env, c)
                if path.exists():
                    cells[f'{env}/c{c}'] = {'status': sa.p1.read_artifact(path)['data']['cell_status']['status']}
        sa.write_svg(sa.svg_name(d), pc.render_svg(d, cells))
    sa.build_manifest(generator='_packed_normalisation_run_test.py::test_manifest')
