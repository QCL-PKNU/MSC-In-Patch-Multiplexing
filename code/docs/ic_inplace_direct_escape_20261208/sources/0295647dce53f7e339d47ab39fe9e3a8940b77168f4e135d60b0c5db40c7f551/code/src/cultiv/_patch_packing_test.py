"""Acceptance for the paper 4-corner packing geometry (plan-10 R1–R4; shots=4, seed=0, all exactly 0).

Metrics:
  * packing_baseline_reconfirmation_mismatch_count — 449; 485/510; 36/61; 8/33; 12/37; union bounds
    (operator probe); production-sampler set equality (recorded by the generator); corner frames;
    full IC-set and IC-edge recomputation (all corners); corner-0 Escape stage site and edge
    recomputation; recorded union edge count == baseline; computed winner-type table.
  * packing_stage_set_mismatch_count — stage partition identities for sites and edges (recorded by the
    generator against the compiled E2E circuits) + union / protrusion first-use partition / loser-reset /
    edge-union identities recomputed here from the fingerprint-verified recorded sets and a fresh B449.
  * packing_candidate_minimality_mismatch_count — envelope search recomputed on the recorded union:
    rect 16x17 (-1,-1) 578 unique, square 17x17 613 at {(-2,-1),(-1,-1)}, unused 93/68 and 128/103,
    lower bound attained, every one-smaller candidate violated, 3 oracles, 2 circumscription examples,
    paper IC rectangles (EXPECTED_PAPER_BOUNDS, disjoint, no shared reserved site, padding not active).
  * packing_code_compatibility_mismatch_count — shingle == P_c restriction, union ⊆ E, shingle roles,
    type table, P* commuting k=1 with exact dX=Dv / dZ=Du (both envelopes), XZ-flip identity.
The 36/61 protrusion counts are positions outside B449, not added qubits.
"""

import collections
import json
import os
import time
from pathlib import Path

from cultiv import _ic_packing as geo
from cultiv import _packing_artifacts as pa
from cultiv import _patch_packing as pp
from cultiv._ic_packing_test import EXPECTED_PAPER_BOUNDS

METRIC_SHOTS = 4
METRIC_SEED = 0
_METRICS = collections.Counter()

EXPECTED_BASELINE = {
    3: {'B449': 449, 'union_sites': 485, 'outside_B449': 36, 'outside_B481': 8, 'outside_Hull': 12,
        'union_bounds_uv': [-1.0, 14.5, -1.0, 15.0]},
    5: {'B449': 449, 'union_sites': 510, 'outside_B449': 61, 'outside_B481': 33, 'outside_Hull': 37,
        'union_bounds_uv': [-1.5, 14.5, -1.5, 15.5]},
}
EXPECTED_ENVELOPES = {
    'rect': {'size': [16, 17], 'optima': [[-1, -1, 16, 17]], 'reserved': 578},
    'square': {'size': [17, 17], 'optima': [[-2, -1, 17, 17], [-1, -1, 17, 17]], 'reserved': 613},
}
EXPECTED_UNUSED = {('rect', 3): 93, ('rect', 5): 68, ('square', 3): 128, ('square', 5): 103}
PREDICTED_TYPES = {'0': 'A/standard', '1': 'A/exchanged', '2': 'B/exchanged', '3': 'B/exchanged'}


def _record_metrics(values: dict[str, float]) -> None:
    for k, v in values.items():
        _METRICS[k] = v
    path = os.environ.get('COLLAB_METRICS_FILE')
    if not path:
        return
    p = Path(path)
    try:
        metrics = dict(json.loads(p.read_text()).get('metrics', {}))
    except (OSError, ValueError):
        metrics = {}
    metrics.update({k: float(v) for k, v in _METRICS.items()})
    p.write_text(json.dumps({'metrics': metrics, 'shots': METRIC_SHOTS, 'seed': METRIC_SEED}, indent=2) + '\n')


def _report(section: str, data) -> None:
    path = os.environ.get('COLLAB_METRICS_FILE')
    if not path:
        return
    p = Path(path).with_name('patch_packing_report.json')
    try:
        existing = json.loads(p.read_text())
    except (OSError, ValueError):
        existing = {}
    existing[section] = data
    p.write_text(json.dumps(existing, indent=1, default=str) + '\n')


_CACHE: dict = {}


def _geometry(d: int) -> dict:
    if d not in _CACHE:
        payload = pa.p1.read_artifact(pa.PACKING_DIR / pa.geometry_name(d))
        fp = pa.source_fingerprint()['combined']
        assert payload['source_fingerprint']['combined'] == fp, 'fingerprint mismatch: regenerate geometry'
        assert payload['inputs'] == pa.canonical(pa.expected_inputs(pa.geometry_name(d)))
        rec = payload['data']['records'][0]
        assert rec['key'] == f'geometry/d{d}' and rec['execution_status'] == 'completed', rec.get('error')
        _CACHE[d] = rec
    return _CACHE[d]


def _uvset(rows) -> set:
    return {tuple(float(x) for x in r) for r in rows}


def _edgeset(rows) -> set:
    return {tuple(sorted(tuple(float(x) for x in q) for q in e)) for e in rows}


_T0 = {'t': time.monotonic()}


def _lap(label: str) -> None:
    now = time.monotonic()
    _report(f'seconds_{label}', round(now - _T0['t'], 2))
    _T0['t'] = now


def test_baseline_reconfirmation():
    _T0['t'] = time.monotonic()
    problems = []
    for d in (3, 5):
        rec = _geometry(d)
        base = rec['baseline']
        for k, v in EXPECTED_BASELINE[d].items():
            if base[k] != v:
                problems.append(f'd{d} {k}: {base[k]} != {v}')
        if not rec['sampler_comparison']['all_equal'] or rec['sampler_comparison']['num_qubits'] != EXPECTED_BASELINE[d]['union_sites']:
            problems.append(f'd{d}: production sampler sets differ from the stage extraction')
        if not rec['corner_frames']['equal_to_sampler_combined_transforms'] or rec['corner_frames']['inward_shift_used']:
            problems.append(f'd{d}: corner frames differ from the sampler transforms')
        if not pp.corner_frames()['equal_to_sampler_combined_transforms']:
            problems.append(f'd{d}: current corner frames differ from the sampler transforms')
        ic = pp.ic_sets(d)                                   # full IC recomputation (all corners)
        for c in range(4):
            if _uvset(pp.uvs(ic[c]['sites'])) != _uvset(rec['sets_uv']['ic'][str(c)]):
                problems.append(f'd{d} corner {c}: recomputed IC set differs')
        loser = {w: set().union(*(_uvset(pp.uvs(ic[c]['sites'])) for c in range(4) if c != w)) for w in range(4)}
        for w in range(4):
            if loser[w] != _uvset(rec['sets_uv']['loser_reset'][str(w)]):
                problems.append(f'd{d} winner {w}: loser-reset set differs')
        edges = rec['sets_uv']['edges']
        for c in range(4):                                   # full IC edge recomputation (all corners)
            if _edgeset(pp.uv_edges(ic[c]['edges'])) != _edgeset(edges['ic'][str(c)]):
                problems.append(f'd{d} corner {c}: recomputed IC edges differ')
        esc = pp.escape_stage_sets(d, 0)                     # one corner's Escape support recomputed
        for k in pp.ESCAPE_STAGES:
            if _uvset(pp.uvs(esc[k][0])) != _uvset(rec['sets_uv']['escape']['0'][k]):
                problems.append(f'd{d} corner 0 Escape {k}: recomputed support differs')
            if _edgeset(pp.uv_edges(esc[k][1])) != _edgeset(edges['escape']['0'][k]):
                problems.append(f'd{d} corner 0 Escape {k}: recomputed edges differ')
        if len(_edgeset(edges['union'])) != base['union_edges']:
            problems.append(f'd{d}: recorded union edges {len(_edgeset(edges["union"]))} != baseline {base["union_edges"]}')
        fresh = pp.winner_type_table(d)
        if fresh['computed'] != rec['winner_types']['computed']:
            problems.append(f'd{d}: winner type table {fresh["computed"]} != recorded {rec["winner_types"]["computed"]}')
        _report(f'd{d}', {'baseline': {k: base[k] for k in EXPECTED_BASELINE[d]},
                          'winner_types_computed': fresh['computed'], 'winner_types_predicted': PREDICTED_TYPES,
                          'prediction_matches': fresh['computed'] == PREDICTED_TYPES,
                          'protrusion_first_use': rec['stage_identities']['protrusion_first_use'],
                          'note': 'outside_B449 is a position count, not added qubits'})
    _lap('baseline')
    _record_metrics({'packing_baseline_reconfirmation_mismatch_count': len(problems)})
    print(f'[baseline] problems={problems}')
    observed = len(problems)
    assert observed == 0


def test_stage_sets():
    _T0['t'] = time.monotonic()
    problems = []
    b449 = _uvset(pp.uvs(geo.standard_patch(pp.DSURFACE)[0]))
    for d in (3, 5):
        rec = _geometry(d)
        for row in rec['stage_identities']['identities']:
            if not row['holds']:
                problems.append(f'd{d}: {row["identity"]}')
        # recomputed from the (fingerprint-verified) recorded stage sets, independently of the generator
        sets = rec['sets_uv']
        union = _uvset(sets['union'])
        per = {c: {'ic': _uvset(sets['ic'][str(c)]), 'loser_reset': _uvset(sets['loser_reset'][str(c)]),
                   **{k: _uvset(sets['escape'][str(c)][k]) for k in pp.ESCAPE_STAGES}} for c in range(4)}
        if set().union(*(per[c][k] for c in range(4) for k in ('ic',) + pp.ESCAPE_STAGES)) != union:
            problems.append(f'd{d}: union of recorded stage sets != recorded H4E2E')
        prot, seen, first = union - b449, set(), {}
        for k in pp.STAGE_ORDER:
            s = set().union(*(per[c][k] for c in range(4))) & prot
            first[k] = len(s - seen)
            seen |= s
        if first != rec['stage_identities']['protrusion_first_use'] or sum(first.values()) != len(prot) \
                or len(prot) != EXPECTED_BASELINE[d]['outside_B449'] or len(union & b449) + len(prot) != len(union):
            problems.append(f'd{d}: protrusion first-use partition {first} (|P|={len(prot)})')
        ic_all = set().union(*(per[c]['ic'] for c in range(4)))
        for w in range(4):
            if per[w]['loser_reset'] != ic_all - per[w]['ic']:
                problems.append(f'd{d} winner {w}: loser-reset set != other corners\' IC union')
        edges = sets['edges']
        stage_edges = set().union(*(_edgeset(edges['ic'][str(c)]) for c in range(4)),
                                  *(_edgeset(edges['escape'][str(c)][k]) for c in range(4) for k in pp.ESCAPE_STAGES))
        if stage_edges != _edgeset(edges['union']):
            problems.append(f'd{d}: union of recorded corner/stage edges ({len(stage_edges)}) != recorded H4E2E edges '
                            f'({len(_edgeset(edges["union"]))})')
        if any(not ({a, b} <= union) for a, b in _edgeset(edges['union'])):
            problems.append(f'd{d}: an H4E2E edge has an endpoint outside the recorded union sites')
    _lap('stage_sets')
    _record_metrics({'packing_stage_set_mismatch_count': len(problems)})
    print(f'[stage sets] problems={problems}')
    observed = len(problems)
    assert observed == 0


def test_candidate_minimality():
    _T0['t'] = time.monotonic()
    problems = []
    for d in (3, 5):
        rec = _geometry(d)
        pts = [tuple(p) for p in rec['sets_uv']['union']]
        for fam, exp in EXPECTED_ENVELOPES.items():
            r = pp.envelope_search(pts, fam)
            got = {'size': r['size'], 'optima': r['optima'], 'reserved': r['reserved']}
            if got != exp:
                problems.append(f'd{d} {fam}: {got} != {exp}')
            if r['bounding_box_lower_bound']['reserved'] != r['reserved'] or not r['lower_bound_attained']:
                problems.append(f'd{d} {fam}: lower bound not attained')
            if not r['one_smaller_all_violate'] or r['one_smaller_candidates'] == 0:
                problems.append(f'd{d} {fam}: a one-smaller candidate has no violating site')
            if r['reserved'] - len(pts) != EXPECTED_UNUSED[(fam, d)]:
                problems.append(f'd{d} {fam}: unused {r["reserved"] - len(pts)} != {EXPECTED_UNUSED[(fam, d)]}')
            if pa.canonical(r) != rec['envelopes'][fam]:
                problems.append(f'd{d} {fam}: recorded envelope search differs from recomputation')
        for name, o in pp.oracle_results().items():
            if not o['match']:
                problems.append(f'oracle/extension {name}: {o["got"]} != {o["expected"]}')
        paper = geo.placement(d, pp.DSURFACE, 0j)
        for c in paper['corners']:
            if tuple(c['bounds_uv']) != tuple(EXPECTED_PAPER_BOUNDS[d][c['corner']]):
                problems.append(f'd{d} corner {c["corner"]}: IC rectangle {c["bounds_uv"]}')
        if paper['any_rectangles_intersect'] or paper['total_shared_reserved_sites']:
            problems.append(f'd{d}: paper IC rectangles overlap')
        if rec['ic_rectangles_paper']['padding_charged_as_active'] is not False:
            problems.append(f'd{d}: padding recorded as active cost')
        _report(f'table_d{d}', rec['table'])
    _lap('minimality')
    _record_metrics({'packing_candidate_minimality_mismatch_count': len(problems)})
    print(f'[minimality] problems={problems}')
    observed = len(problems)
    assert observed == 0


def test_code_compatibility():
    _T0['t'] = time.monotonic()
    problems = []
    for d in (3, 5):
        rec = _geometry(d)
        union = [tuple(p) for p in rec['sets_uv']['union']]
        for row in rec['winner_types']['rows']:
            if not row['roles']['shingle_data_integer_measure_half']:
                problems.append(f'd{d} corner {row["corner"]}: shingle roles off the surface sublattices')
        types = rec['winner_types']['computed']
        for name, e in pp.REFERENCE_ENVELOPES.items():
            comp = pp.compatibility(d, e, distances=True, union_uv=union)
            if not comp['union_inside']:
                problems.append(f'd{d} {name}: H4E2E not inside E')
            for c in comp['corners']:
                if c['shingle_vs_P_c_restriction_mismatches']:
                    problems.append(f'd{d} {name} corner {c["corner"]}: {c["shingle_vs_P_c_restriction_mismatches"]} '
                                    f'shingle tiles differ from the P_c restriction')
                if c['P_c_type'] != types[str(c['corner'])] or not c['P_c_equals_rect_code_of_its_type'] or not c['P_c_valid_k1']:
                    problems.append(f'd{d} {name} corner {c["corner"]}: P_c type {c["P_c_type"]} vs winner {types[str(c["corner"])]}')
            ps = comp['P_star']
            if not ps['check']['valid_k1'] or not ps['dX_equals_Dv'] or not ps['dZ_equals_Du']:
                problems.append(f'd{d} {name}: P* not a k=1 code with exact dX=Dv, dZ=Du')
            for t in 'XZ':
                if ps['distances'][t]['stim_graphlike'] != ps['distances'][t]['value']:
                    problems.append(f'd{d} {name}: stim cross-check d{t} differs')
            if not comp['xz_flip_identity']:
                problems.append(f'd{d} {name}: (B, exchanged) != XZ-flip(A, standard)')
            if pa.canonical(comp) != rec['compatibility'][name]:
                problems.append(f'd{d} {name}: recorded compatibility differs from recomputation')
    _lap('compatibility')
    _record_metrics({'packing_code_compatibility_mismatch_count': len(problems)})
    print(f'[compatibility] problems={problems}')
    observed = len(problems)
    assert observed == 0
