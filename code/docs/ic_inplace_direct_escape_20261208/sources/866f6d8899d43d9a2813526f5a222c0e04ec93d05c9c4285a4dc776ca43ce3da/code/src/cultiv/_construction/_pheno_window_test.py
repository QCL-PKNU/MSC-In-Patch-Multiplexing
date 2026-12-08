"""Acceptance of the phenomenological window tools (plan-26 R4; metric ``pheno_window_tool_mismatch_count``,
shots=4, seed=0, asserted exactly 0).

Fixtures (hand expectations fixed before running): 1-qubit H d=1 (stim = BFS = exhaustive); 2x2 window
exhaustive = BFS = stim = 2; a single measurement flip fires a detector pair and never flips a logical
with the noiseless endpoint; decomposition lower-bound DEM toys (L = 4 exact on a 4-mechanism cycle, L = 1
<= true 2 on a two-hyperedge toy); 5x5 standard code L <= 5 <= U with L = U = 5; witness re-injection
positive (verified) and negatives (a non-witness fires detectors / does not flip); a window whose only
evidence is an upper bound does not pass; signed extra-generator (g_c) sign propagation toy (branch
certificate over every record branch); composition rule (two bodies joined: zero internal harness
records); endpoint convention (last-slice X_q + Z-syndrome flip: weight-2 undetected logical under the
logical-only convention, an endpoint detector fires under syndrome closure; the terminal MPPs are absent
from the production circuit); TimeMap layer count == production schedule and B_conv-crossing / early
neighbour-memory errors detected (interface toy).
"""

import collections
import json
import os
from pathlib import Path

import stim

from cultiv._construction import _common_interface as ci
from cultiv._construction import _packed_certification as cert
from cultiv._construction import _pheno_window as pw
from cultiv._construction import _surface_finish_interface as sfi
from cultiv._construction import _surface_finish_circuit as sfc

METRIC_SHOTS = 4
METRIC_SEED = 0
_METRICS = collections.Counter()


def _record(name: str, problems: list, report: dict) -> None:
    _METRICS[name] = len(problems)
    path = os.environ.get('COLLAB_METRICS_FILE')
    if path:
        p = Path(path)
        try:
            metrics = dict(json.loads(p.read_text()).get('metrics', {}))
        except (OSError, ValueError):
            metrics = {}
        metrics.update({k: float(v) for k, v in _METRICS.items()})
        p.write_text(json.dumps({'metrics': metrics, 'shots': METRIC_SHOTS, 'seed': METRIC_SEED}, indent=2) + '\n')
        p.with_name('pheno_window_report.json').write_text(json.dumps({'problems': problems, **report}, indent=1, default=str) + '\n')
    assert not problems, problems[:10]


def _one_qubit() -> ci.Code:
    return ci.Code('1q', (0,), (), ci.pauli([(0, 'X')]), ci.pauli([(0, 'Z')]))


def _pairs(code: ci.Code, ref=cert.REF):
    return [(ref, code.logical_x, code.logical_z)]


def _terminal(code: ci.Code, ref=cert.REF):
    return [('X', pw.ref_pauli(ref, 'X', code.logical_x)), ('Z', pw.ref_pauli(ref, 'Z', code.logical_z))]


def _memory(code: ci.Code, rounds: int, **kw):
    prog = [pw.prep(code, _pairs(code), 'prep'), pw.body(pw.rounds_stages(code, rounds), 'mem')]
    return pw.build_window(prog, final_codes=[code], terminal=_terminal(code), **kw)


def test_pheno_window_tools():
    probs: list[str] = []
    rep: dict = {}
    # 1. one-qubit identity window (no tiles): d = 1 for both observables
    one = _one_qubit()
    b1 = _memory(one, 1)
    d1 = pw.window_distances(b1, required=15)
    ex1 = {k: pw.exhaustive_distance(b1, k) for k in (0, 1)}
    rep['one_qubit'] = {'distances': {k: v.get('value') for k, v in d1['observables'].items()}, 'exhaustive': ex1}
    if not all(d1['observables'][k]['value'] == 1 and d1['observables'][k]['status'] == 'exact' and ex1[k] == 1 for k in (0, 1)):
        probs.append('one-qubit window distance != 1')
    # 2. 2x2 window: exhaustive = BFS = stim = 2
    two = ci.rect_code(0, 1, 0, 1, 'A', 'standard', name='2x2')
    b2 = _memory(two, 1)
    d2 = pw.window_distances(b2)
    ex2 = {k: pw.exhaustive_distance(b2, k) for k in (0, 1)}
    rep['two_by_two'] = {'distances': {k: v.get('value') for k, v in d2['observables'].items()}, 'exhaustive': ex2}
    if not all(d2['observables'][k]['value'] == 2 and ex2[k] == 2 for k in (0, 1)):
        probs.append('2x2 window distance != 2')
    # 3. measurement flip: a single flipped record fires exactly two detectors (its round and the next / endpoint)
    three = ci.rect_code(0, 2, 0, 2, 'A', 'standard', name='3x3')
    b3 = _memory(three, 2, noise=None)
    first_body = next(r['record'] for r in b3['recmeta'] if r['phase'] == 'body')
    resp = pw.injection_response(b3, {}, flips=[first_body])
    rep['measurement_flip'] = resp
    if len(resp['detectors_fired']) != 2 or resp['observables_flipped']:
        probs.append(f'single measurement flip: {resp}')
    # 4. decomposition lower-bound toys (hand values)
    toy_a = stim.DetectorErrorModel('error(0.01) D0 D1 L0\nerror(0.01) D0\nerror(0.01) D1 D2 ^ D2 D3\nerror(0.01) D3\n')
    la = pw.lower_bound(toy_a, 0)
    toy_b = stim.DetectorErrorModel('error(0.01) D0 L0 ^ D1\nerror(0.01) D0 ^ D1\n')
    lb = pw.lower_bound(toy_b, 0)
    toy_c = stim.DetectorErrorModel('error(0.01) D0 D1 D2 L0\nerror(0.01) D0\n')
    lc = pw.lower_bound(toy_c, 0)
    rep['lower_bound_toys'] = {'a': la, 'b': lb, 'c': lc}
    if not (la['available'] and abs(la['L'] - 4.0) < 1e-9 and la['L_ceil'] == 4):
        probs.append(f'lower bound toy a: {la}')
    if not (lb['available'] and abs(lb['L'] - 1.0) < 1e-9):
        probs.append(f'lower bound toy b: {lb}')
    if lc['available'] or lc['hyper_parts'] != 1:
        probs.append(f'lower bound toy c (undecomposable) must be unavailable: {lc}')
    # 5. distance-5 standard code: L = U = 5 exact (graphlike), passes at required 5, fails at 15
    five = ci.rect_code(0, 4, 0, 4, 'A', 'standard', name='5x5')
    b5 = _memory(five, 2)
    d5 = pw.window_distances(b5, required=5)
    d5b = pw.window_distances(b5, required=15, verify=False)
    rep['five'] = {k: {kk: v.get(kk) for kk in ('status', 'value', 'L', 'U', 'passes')} for k, v in d5['observables'].items()}
    if not all(v['status'] == 'exact' and v['value'] == 5 and v['L'] == 5 and v['U'] == 5 and v['passes'] for v in d5['observables'].values()):
        probs.append(f'5x5: {rep["five"]}')
    if d5b['all_pass']:
        probs.append('5x5 passes at required 15')
    # 6. re-injection positive / negatives
    wit = pw.witness_mechanisms(d5['observables'][0]['witness'])
    pos = pw.verify_witness(b5, wit, 0)
    neg_single = pw.verify_witness(b5, wit[:1], 0)
    q0 = sorted(five.data)[0]
    neg_pauli = pw.verify_witness(b5, [{'tick': 0, 'paulis': [(q0, 'Z')], 'flip': None}], 1)
    neg_flip = pw.verify_witness(b5, [{'tick': 0, 'paulis': [], 'flip': next(r['record'] for r in b5['recmeta'] if r['phase'] == 'body')}], 0)
    rep['reinjection'] = {'positive': pos, 'single_part': neg_single, 'single_pauli': neg_pauli, 'single_flip': neg_flip}
    if not pos['verified'] or neg_single['verified'] or neg_pauli['verified'] or neg_flip['verified']:
        probs.append('re-injection positive/negative controls')
    if not (neg_single['detectors_fired'] and neg_pauli['detectors_fired'] and neg_flip['detectors_fired']):
        probs.append('non-witnesses must fire a detector')
    # 7. non-graphlike window: star code (qubit 0 in three Z checks); obs 0 exact 1, obs 1 has a hyperedge
    star = ci.Code('star', (0, 1, 2, 3), (ci.Tile(ci.pauli([(0, 'Z'), (1, 'Z')])), ci.Tile(ci.pauli([(0, 'Z'), (2, 'Z')])),
                                          ci.Tile(ci.pauli([(0, 'Z'), (3, 'Z')]))),
                   ci.pauli([(q, 'X') for q in range(4)]), ci.pauli([(0, 'Z')]))
    bs = _memory(star, 1)
    ds = pw.window_distances(bs)
    rep['star'] = {'graphlike': ds['graphlike'], 'obs': {k: {kk: v.get(kk) for kk in ('status', 'value', 'L', 'U', 'passes')}
                                                        for k, v in ds['observables'].items()}}
    if ds['graphlike'] or ds['observables'][0].get('status') not in ('exact', 'failed') or ds['observables'][0].get('value') != 1:
        probs.append(f'star window obs0: {rep["star"]}')
    o1 = ds['observables'][1]
    if o1.get('passes') or o1.get('status') not in ('exact', 'failed', 'unresolved') or (o1.get('U') is not None and o1['U'] != 4):
        probs.append(f'star window obs1 (upper bound only / exact 4) must not pass: {o1}')
    # 8. signed extra generator: a k_tile=2 code whose extra Z generator is prepared with a random sign; the
    #    body re-measures it; branch certificate holds on every record branch (including the -1 branch)
    base = ci.Code('k2', (0, 1, 2), (ci.Tile(ci.pauli([(1, 'Z'), (2, 'Z')])),), ci.pauli([(0, 'X')]), ci.pauli([(0, 'Z')]))
    extra = ci.Tile(ci.pauli([(0, 'Z'), (1, 'Z')]))
    act = ci.Code('k2+g', base.data, base.tiles + (extra,), base.logical_x, base.logical_z)
    bg = _memory(act, 2, noise=None)
    cert_g = pw.branch_certificate(bg)
    rep['signed_extra_generator'] = cert_g
    if not cert_g['ok'] or cert_g['branches'] < 2:
        probs.append(f'g_c sign toy: {cert_g}')
    # 9. composition: two bodies joined -> zero internal harness records; endpoint only at the end
    prog = [pw.prep(three, _pairs(three), 'prep'), pw.body(pw.rounds_stages(three, 2), 'b1'), pw.body(pw.rounds_stages(three, 1), 'b2')]
    bc = pw.build_window(prog, final_codes=[three], terminal=_terminal(three))
    internal = [r for r in bc['recmeta'] if r['phase'] in ('prep', 'end', 'final')
                and bc['boundaries'][1]['records'][0] <= r['record'] < bc['boundaries'][2]['records'][1]]
    rep['composition'] = {'internal_harness_records': len(internal), 'end_records': bc['end_records'], 'n_tau': bc['n_tau']}
    if internal or bc['end_records'][0] != bc['n_tau']:
        probs.append('composition rule: internal harness records present')
    # 10. endpoint convention fixture: 3x3, last-slice X_q (anticommutes with Z_L) + flip of the Z syndrome
    #     measurement of the last round that detects it
    bl = _memory(three, 2, endpoint='logical', noise=None)
    bsyn = _memory(three, 2, endpoint='syndrome', noise=None)
    q = next(q for q, _ in three.logical_z)
    last_slice = len(bl['slices']) - 1
    zt = [r for r in bl['recmeta'] if r['phase'] == 'body' and ci.p_basis(r['pauli']) == 'Z' and q in ci.p_support(r['pauli'])]
    last_round_flip = [r['record'] for r in zt if r['label'].startswith('mem:s1:')]
    resp_l = pw.injection_response(bl, {last_slice: [(q, 'X')]}, flips=last_round_flip)
    resp_s = pw.injection_response(bsyn, {last_slice: [(q, 'X')]}, flips=last_round_flip)
    rep['endpoint_convention'] = {'logical_only': resp_l, 'syndrome_closure': resp_s, 'flips': last_round_flip,
                                  'weight': 1 + len(last_round_flip)}
    if resp_l['detectors_fired'] or 1 not in resp_l['observables_flipped']:
        probs.append(f'logical-only convention: expected an undetected logical flip: {resp_l}')
    if not resp_s['detectors_fired'] or not all(lbl.startswith('end:') for lbl in resp_s['detector_labels']):
        probs.append(f'syndrome closure: endpoint detector must fire: {resp_s}')
    if bl['n_end_detectors'] != 0 or bsyn['n_end_detectors'] != len(three.tiles):
        probs.append('endpoint detector counts')
    # the endpoint harness is a test-only object: the production stream of the circuit module has no terminal MPP
    prod = sfc.toy_production_stream()
    if prod['terminal_mpp_count'] != 0 or prod['harness_records'] != 0:
        probs.append('production stream carries terminal MPPs')
    # 11. TimeMap layer count == production schedule; 12. B_conv crossing and early N_T errors are detected
    tm = sfi.toy_timemap_consistency()
    rep['timemap'] = tm
    if not tm['ok']:
        probs.append(f'TimeMap layer count vs production schedule: {tm}')
    cross = sfi.toy_crossing_errors()
    rep['crossing_errors'] = cross
    if not cross['ok']:
        probs.append(f'B_conv crossing / early N_T errors: {cross}')
    # 13. production timeline (D3 / D10): hand event sequences, simultaneous events (one slice), delta =
    #     delta + 6, the aligned approximation rejected, D-glob / D-code inclusion and d_glob <= d_code on
    #     the toy for all six phases, single-code windows identical to the approved P2, diagnostic values
    #     never accepted as C_full acceptance
    from cultiv._construction import _surface_finish_timeline as sft
    tlf = sft.timeline_fixtures()
    rep['timeline'] = tlf
    for k, v in tlf.items():
        if isinstance(v, dict) and not v.get('ok'):
            probs.append(f'timeline fixture {k}: {str(v)[:300]}')
    # 14. retry-insertion lemma Phi on the reduced toy (0..3 inserted N_T rounds) and its premises
    rl = sft.retry_lemma_fixture()
    rep['retry_lemma'] = rl
    if not rl['ok']:
        probs.append(f'retry lemma fixture: {rl}')
    _record('pheno_window_tool_mismatch_count', probs, rep)
