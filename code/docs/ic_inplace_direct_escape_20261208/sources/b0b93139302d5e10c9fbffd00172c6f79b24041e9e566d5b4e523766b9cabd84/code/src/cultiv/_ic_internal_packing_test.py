"""Acceptance of the internal IC padding / packing milestone (plan-19 I0-I11; 10 metrics, shots=4, seed=0,
each asserted exactly 0).

* I0 the deferred outer surface-finish draft is byte-identical to its start record (no outer node is run).
* I1 ``ic_internal_layout_builder_mismatch_count``: the paper builder (master = sampler positions) reproduces
  ``merged_cult_instructions`` (d3, d5), probe points, index-overlap interleaving, record-controlled rejection,
  1- / 2-IC partial layouts, non-corner Escape raises, overlapping layout rejected.
* I2 ``ic_internal_footprint_ledger_mismatch_count``: hand table d3 15 / 6 / 21 and d5 42 / 24 / 66 per IC,
  executed support == chunk support, roles cover the support, d3 cat qubit transient / role-changing, sum of
  the four supports == lifetime ``ic_activated[-1]``, padding disjoint from every active support.
* I3 / I4 ``ic_internal_projection_equivalence_mismatch_count``: exact lossless projection identity (B_read /
  B_open x noiseless / noisy x four ICs), splitter verifications, masks equal to the sampler's, ownership.
* I5 ``ic_internal_structural_independence_violation_count`` and ``ic_internal_padding_activation_count``.
* I6 ``ic_internal_cross_ic_dem_mechanism_count`` and ``ic_internal_single_vs_parallel_dem_mismatch_terms``.
* I7 ``ic_internal_injection_response_mismatch_count`` (strip fixture + exhaustive injection).
* I8 ``ic_internal_negative_control_miss_count`` (N1-N12 and the C0 / C3 role fixture).
* I9 / I10 ``ic_internal_artifact_verify_mismatch_count`` (stored artifacts re-derived, forgeries rejected,
  guard status rule).
"""

import collections
import hashlib
import json
import os
import shutil
from pathlib import Path

from cultiv import _ic_internal_packing as ip

METRIC_SHOTS = 4
METRIC_SEED = 0
DCOLORS = (3, 5)
HAND_FOOTPRINT = {3: (15, 6, 21), 5: (42, 24, 66)}      # active / padding / reserved per corner (hand table)
CODE_ROOT = Path(__file__).parents[2]
OUTER_DRAFT_RECORD = CODE_ROOT / 'docs' / 'ic_internal' / 'outer_draft_sha256_start.json'
OUTER_DRAFT_GLOBS = ('src/cultiv/**/*surface_finish*', 'src/cultiv/_construction/_pheno_window*.py',
                     'src/cultiv/_construction/_exact_flow.py', 'docs/surface_finish_reference/*',
                     'assets/gen/lifetime_cost/surface_finish/*')
_PARTS: dict = {}


def _record(metric: str, part: str, problems: list, report: dict) -> None:
    _PARTS[(metric, part)] = len(problems)
    path = os.environ.get('COLLAB_METRICS_FILE')
    if path:
        p = Path(path)
        try:
            metrics = dict(json.loads(p.read_text()).get('metrics', {}))
        except (OSError, ValueError):
            metrics = {}
        metrics[metric] = float(sum(v for (m, _), v in _PARTS.items() if m == metric))
        p.write_text(json.dumps({'metrics': metrics, 'shots': METRIC_SHOTS, 'seed': METRIC_SEED}, indent=2) + '\n')
        p.with_name(f'ic_internal_{part}_report.json').write_text(json.dumps({'problems': problems, **report}, indent=1, default=str) + '\n')
    assert not problems, problems[:10]


def ev(d: int) -> dict:
    return ip.evaluate_default(d)


def outer_draft_hashes() -> dict:
    files = sorted({p for g in OUTER_DRAFT_GLOBS for p in CODE_ROOT.glob(g) if p.is_file()})
    return {str(p.relative_to(CODE_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def test_scope_preserved():
    got = outer_draft_hashes()
    path = os.environ.get('COLLAB_METRICS_FILE')
    if path:
        Path(path).with_name('ic_internal_outer_draft_sha256.json').write_text(json.dumps(got, indent=1) + '\n')
    want = json.loads(OUTER_DRAFT_RECORD.read_text())
    assert got == want['files'], sorted(set(got.items()) ^ set(want['files'].items()))[:10]


def test_builder():
    probs, rep = [], {}
    for d in DCOLORS:
        b = ev(d)['builder']
        rep[d] = b
        probs += [f'd{d}: {k}' for k, v in b['checks'].items() if not v]
    _record('ic_internal_layout_builder_mismatch_count', 'builder', probs, rep)


def test_footprint_ledger():
    probs, rep = [], {}
    for d in DCOLORS:
        a = ev(d)['audit']
        rep[d] = a
        for ic, row in a['rows'].items():
            got = (row['n_active'], row['n_padding'], row['n_reserved'])
            if got != HAND_FOOTPRINT[d]:
                probs.append(f'd{d} IC{ic}: active/padding/reserved {got} != hand {HAND_FOOTPRINT[d]}')
            if not row['executed_equals_support']:
                probs.append(f'd{d} IC{ic}: executed support differs from the chunk support')
            if not row['roles_cover_support']:
                probs.append(f'd{d} IC{ic}: roles do not cover the active support {row["roles"]}')
            if d == 3 and not row.get('d3_cat_role_changing_or_transient'):
                probs.append(f'd3 IC{ic}: cat qubit {row.get("d3_cat_qubit_xy")} not transient / role-changing')
            ex = row.get('execution', {})
            if sorted(ex) != ['open', 'read']:
                probs.append(f'd{d} IC{ic}: execution audit boundaries {sorted(ex)}')
            for bnd, e in ex.items():
                bad = [k for k, v in e['checks'].items() if v is False]
                if bad:
                    probs.append(f'd{d} IC{ic} {bnd}: execution audit checks failed {bad}')
                n_ticks = len(e['operations_per_tick'])
                if not (len(e['qubits_used_per_tick']) == len(e['activated_qubits_per_tick']) == len(e['operation_span_qubits_per_tick'])
                        == len(e['qubits_used_sets_per_tick']) == n_ticks):
                    probs.append(f'd{d} IC{ic} {bnd}: per-tick series lengths differ')
                if e['activated_qubits_per_tick'][-1] != row['n_active']:
                    probs.append(f'd{d} IC{ic} {bnd}: activated occupancy at the boundary end '
                                 f'{e["activated_qubits_per_tick"][-1]} != active support {row["n_active"]}')
                if any(len(s) != u for s, u in zip(e['qubits_used_sets_per_tick'], e['qubits_used_per_tick'])):
                    probs.append(f'd{d} IC{ic} {bnd}: qubit sets and counts differ')
                if sum(len(v) for v in e['qubit_ops'].values()) < sum(e['operations_per_tick']):
                    probs.append(f'd{d} IC{ic} {bnd}: per-qubit operation list shorter than the operation count')
        if not a['execution_audit_fixture']['ok']:
            probs.append(f'd{d}: execution audit hand fixture {a["execution_audit_fixture"]}')
        lo = a['ledger_tick_correspondence']['open']
        if lo.get('unmatched_layers') or not lo.get('final_equal') or lo.get('n_layers', 0) == 0:
            probs.append(f'd{d}: lifetime ledger layers not matched to TICK boundaries: {lo}')
        if not a['lifetime_ledger'].get('equal'):
            probs.append(f'd{d}: four supports != lifetime ic_activated[-1]: {a["lifetime_ledger"]}')
        if a['padding_active_overlap']:
            probs.append(f'd{d}: padding intersects an active support')
        if a['mismatch'] and not probs:
            probs.append(f'd{d}: audit mismatch {a["mismatch"]}')
    _record('ic_internal_footprint_ledger_mismatch_count', 'footprint', probs, rep)


def test_projection_equivalence():
    probs, rep = [], {}
    for d in DCOLORS:
        p = ev(d)['projection']
        rep[d] = {'rows': {k: {x: v[x] for x in ('ok', 'first_difference', 'n_fails', 'spectators_S', 'spectators_R', 'ticks',
                                                  'measurements', 'detectors', 'hash_S', 'hash_R', 'fails_S', 'fails_R',
                                                  'spectator_examples', 'relations_S')} for k, v in p['rows'].items()},
                  'masks': p['masks'], 'splitter': p['splitter'], 'labels': p['labels']}
        if len(p['rows']) != 16:
            probs.append(f'd{d}: {len(p["rows"])} projection rows != 2 boundaries x 2 variants x 4 ICs')
        for k, row in p['rows'].items():
            if not row['ok']:
                probs.append(f'd{d} {k}: {row["first_difference"]} fails={row["fails_S"][:2] + row["fails_R"][:2]} '
                             f'spectators={row["spectators_S"]}/{row["spectators_R"]}')
            if row['relations_S']['label'] != ip.NOT_A_PARITY:
                probs.append(f'd{d} {k}: relation report not labelled as a syntactic offset')
            rel = row['relations_S']
            if not row['relations_equal'] or len(rel['rows']) != rel['n'] or rel['n'] < row['detectors'][0]:
                probs.append(f'd{d} {k}: (a, b) rows missing or different from the reference')
            if any(not {'id', 'block', 'a', 'b'} <= set(x) or x['b'] not in (0, 1) for x in rel['rows']):
                probs.append(f'd{d} {k}: malformed (a, b) row')
        for bnd, m in p['masks'].items():
            for ic, r in m['per_ic'].items():
                if not (r['production_equals_S'] and r['S_equals_reference']):
                    probs.append(f'd{d} {bnd} IC{ic}: selection mask {r}')
        for ic, s in p['splitter'].items():
            if not (s['noiseless']['ok'] and s['noisy']['ok']):
                probs.append(f'd{d} IC{ic}: splitter verification {s}')
        if p['mismatch'] and not probs:
            probs.append(f'd{d}: projection mismatch {p["mismatch"]} (ownership completeness)')
        if p['labels']['open_observables'] != ip.OPEN_FRAGMENT:
            probs.append(f'd{d}: open observable fragments not labelled')
    _record('ic_internal_projection_equivalence_mismatch_count', 'projection', probs, rep)


def test_structural_independence():
    probs, pad, rep = [], [], {}
    for d in DCOLORS:
        s = ev(d)['structural']
        rep[d] = s
        for bnd, row in s['rows'].items():
            if row['n_violations'] or not row['masks_disjoint_and_complete']:
                probs.append(f'd{d} {bnd}: {row["violations"]} {row["examples"][:3]}')
            if row['padding_activation']:
                pad.append(f'd{d} {bnd}: {row["padding_activation"]} padding activations')
    _record('ic_internal_padding_activation_count', 'padding', pad, {})
    _record('ic_internal_structural_independence_violation_count', 'structural', probs, rep)


def test_dem_crosscheck():
    cross, terms, rep = [], [], {}
    for d in DCOLORS:
        r = ev(d)['dem']
        rep[d] = r
        for bnd, row in r['rows'].items():
            if row.get('error'):
                terms.append(f'd{d} {bnd}: {row["error"]}')
            if row['cross_ic_mechanisms']:
                cross.append(f'd{d} {bnd}: {row["cross_ic_mechanisms"]} cross-IC mechanisms')
            if row['mismatch_terms']:
                terms.append(f'd{d} {bnd}: {row["mismatch_terms"]} mismatched terms {row.get("rows")}')
            if not row['noiseless_deterministic'] or row['noiseless_detectors_fired']:
                terms.append(f'd{d} {bnd}: noiseless circuit not deterministic / detectors fired')
    _record('ic_internal_cross_ic_dem_mechanism_count', 'dem_cross', cross, rep)
    _record('ic_internal_single_vs_parallel_dem_mismatch_terms', 'dem_terms', terms, {})


def test_injection_response():
    probs, rep = [], {}
    for d in DCOLORS:
        inj = ev(d)['injection']
        rep[d] = inj
        if not inj['strip_fixture']['ok']:
            probs.append(f'd{d}: strip fixture {inj["strip_fixture"]}')
        if len(inj['rows']) != 8:
            probs.append(f'd{d}: {len(inj["rows"])} injection rows != 2 boundaries x 4 ICs')
        for k, row in inj['rows'].items():
            if not row['ok']:
                probs.append(f'd{d} {k}: {row}')
            if row.get('reference_responsive_cases', 0) == 0:
                probs.append(f'd{d} {k}: no injected case produced a reference response')
    _record('ic_internal_injection_response_mismatch_count', 'injection', probs, rep)


REQUIRED = {'N1_cross_ic_CX': {'C1', 'C0', 'C2', 'C3'}, 'N2_record_alias': {'C1', 'C0'}, 'N3_duplicate_use': {'C1'},
            'N3b_interior_mpp_overlap': {'C1'}, 'N3c_open_mpp_overlap': {'C1'},
            'N4_padding_RX': {'padding_check', 'C0_ownership'}, 'N5_overlapping_layout': {'layout_validation'},
            'N6_foreign_reset': {'C0'}, 'N7_cross_ic_DEPOLARIZE2': {'C1', 'C2'},
            'N8_loser_reset_includes_winner': {'loser_only_rule'}, 'N9_physical_X_output': {'C0'}, 'N10_reset_basis': {'C0'},
            'N11a_result_inverted': {'C0'}, 'N11b_detector_record_changed': {'C0'}, 'N12_layer_optimised_reference': {'C0_or_splitter'}}


def test_negative_controls():
    probs, rep = [], {}
    for d in DCOLORS:
        n = ev(d)['negatives']
        rep[d] = n
        if set(n['rows']) != set(REQUIRED):
            probs.append(f'd{d}: controls {sorted(n["rows"])} != {sorted(REQUIRED)}')
        for name, req in REQUIRED.items():
            row = n['rows'].get(name, {'detected_by': {}})
            for det in sorted(req):
                if not row['detected_by'].get(det):
                    probs.append(f'd{d} {name}: required detector {det} missed')
        if not (n['role_fixture']['C0_rejects'] and n['role_fixture']['C3_identical_response']):
            probs.append(f'd{d}: C0 / C3 role fixture {n["role_fixture"]}')
        if n['rows'].get('N8_loser_reset_includes_winner', {}).get('observation', {}).get('actual_reset_violations') not in ([0, 0, 0, 0],):
            probs.append(f'd{d}: the production loser resets touch a winner qubit')
    _record('ic_internal_negative_control_miss_count', 'negatives', probs, rep)


def test_artifacts(tmp_path):
    probs, rep = [], {}
    fresh = {d: ev(d) for d in DCOLORS}
    probs += ip.verify_artifacts(fresh)
    for d, payload in fresh.items():
        g = payload['guard']
        status = g['additional_guard_for_fixed_paper_layout_in_declared_model']
        if status not in ('not_needed', 'unresolved'):
            probs.append(f'd{d}: guard status {status!r} outside the allowed set')
        if ip.padding_status(g['checks'])['additional_guard_for_fixed_paper_layout_in_declared_model'] != status:
            probs.append(f'd{d}: guard status differs from its derivation')
        fx = g['rule_fixture_record_alias']
        if fx['additional_guard_for_fixed_paper_layout_in_declared_model'] != 'unresolved' or 'C1' not in fx['causes']:
            probs.append(f'd{d}: a failed check is not reported unresolved: {fx}')
        for ic, m in payload['minimality'].items():
            row = next(r for r in payload['ics'] if str(r['ic_id']) == ic)
            if m['F_support']['reserved'] != row['n_active'] or m['F_rect']['reserved'] != row['n_reserved']:
                probs.append(f'd{d} IC{ic}: minimality values differ from the footprint')
    # forgeries on a copy (only meaningful when the real artifacts exist)
    forg = {}
    if ip.ARTIFACT_DIR.exists() and not ip.verify_artifacts(fresh):
        def copy(tag):
            dst = tmp_path / tag
            shutil.copytree(ip.ARTIFACT_DIR, dst)
            return dst

        dst = copy('guard')
        js = dst / ip.artifact_names(3)[0]
        data = json.loads(js.read_text())
        data['guard']['additional_guard_for_fixed_paper_layout_in_declared_model'] = 'needed'
        js.write_text(ip.dumps(data))
        forg['guard_status'] = bool(ip.verify_artifacts(fresh, dst))
        dst = copy('svg')
        sv = dst / ip.artifact_names(5)[1]
        sv.write_text(sv.read_text().replace('IC 0', 'IC 9'))
        forg['svg_altered'] = bool(ip.verify_artifacts(fresh, dst))
        dst = copy('fingerprint')
        js = dst / ip.artifact_names(5)[0]
        data = json.loads(js.read_text())
        data['source_fingerprint']['combined'] = '0' * 64
        js.write_text(ip.dumps(data))
        forg['fingerprint'] = bool(ip.verify_artifacts(fresh, dst))
        dst = copy('metric')
        js = dst / ip.artifact_names(3)[0]
        data = json.loads(js.read_text())
        data['metrics']['ic_internal_padding_activation_count'] = 7
        js.write_text(ip.dumps(data))
        forg['metric_value'] = bool(ip.verify_artifacts(fresh, dst))
        dst = copy('extra')
        (dst / 'unexpected.json').write_text('{}')
        forg['extra_file'] = bool(ip.verify_artifacts(fresh, dst))
        probs += [f'forgery {k} not rejected' for k, v in forg.items() if not v]
    rep['forgeries'] = forg
    rep['fingerprint'] = ip.source_fingerprint()
    _record('ic_internal_artifact_verify_mismatch_count', 'artifacts', probs, rep)
