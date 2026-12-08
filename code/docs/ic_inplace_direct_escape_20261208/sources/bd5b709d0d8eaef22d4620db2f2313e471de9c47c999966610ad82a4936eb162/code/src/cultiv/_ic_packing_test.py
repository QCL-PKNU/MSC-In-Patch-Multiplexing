"""Acceptance tests for the IC packing geometry (plan R0).

Metrics (COLLAB_METRICS_FILE, shots=4, seed=0; both asserted exactly 0):
  * ic_packing_geometry_mismatch_count       — hand coordinate table (plan R0 acceptance)
                                               vs ``_ic_packing`` computations.
  * ic_packing_resource_count_mismatch_count — operator footprint table (plan section 1,
                                               corner-1 mirror) vs the verified
                                               ``geometry_footprint.json.gz`` artifact.
The rot180 corner-1 configurations are reported only.
"""

import collections
import json
import os
from pathlib import Path

import pytest

from cultiv import _ic_packing as geo
from cultiv import _phase1_artifacts as art
from cultiv._decoding._shared_qubit_sampler import _COMBINED_TRANSFORMS, _ORIGINAL_TRANSFORMS

METRIC_SHOTS = 4
METRIC_SEED = 0
_METRICS = collections.Counter()

# ── hand tables (plan R0 acceptance / operator intake observations) ────────
EXPECTED_IC_SITES = {3: 15, 5: 42}
EXPECTED_RESERVED = {3: 21, 5: 66}
EXPECTED_PADDING = {3: 6, 5: 24}
EXPECTED_P1_BOUNDS = {
    3: {0: (0, 3, 0, 2.5), 1: (11.5, 14, 11, 14), 2: (0, 2.5, 11, 14), 3: (11.5, 14, 0, 3)},
    5: {0: (0, 5, 0, 5.5), 1: (8.5, 14, 9, 14), 2: (0, 5.5, 9, 14), 3: (8.5, 14, 0, 5)},
}
EXPECTED_PAPER_BOUNDS = {
    3: {0: (-1, 2, 0, 2.5), 1: (11.5, 14, 12, 15), 2: (0, 2.5, 12, 15), 3: (11.5, 14, -1, 2)},
    5: {0: (-1, 4, 0, 5.5), 1: (8.5, 14, 10, 15), 2: (0, 5.5, 10, 15), 3: (8.5, 14, -1, 4)},
}
EXPECTED_PAPER_IC_OUTSIDE_RECT = {3: 1, 5: 4}        # per corner, outside the data+ancilla rectangle (B481)
EXPECTED_D5_DS12_SHARED_RESERVED = 5
EXPECTED_D5_SWEEP_REJECT = {9, 10, 11, 12}
EXPECTED_D5_SWEEP_ACCEPT = {13, 15, 17, 19}
# operator F3 table (corner-1 mirror): union sites, outside B449, outside B481, outside Hull,
# added sites vs paper, added edges vs paper — per dcolor.
EXPECTED_FOOTPRINT = {
    'paper':          {3: (485, 36, 8, 12, 0, 0),      5: (510, 61, 33, 37, 0, 0)},
    'inset14_(2,0)':  {3: (461, 13, 0, 1, 0, 0),       5: (463, 15, 0, 1, 0, 0)},
    'inset14_(1,-1)': {3: (460, 27, 0, 3, 0, 1),       5: (462, 27, 0, 3, 0, 1)},
    'shift15_(1,-1)': {3: (553, 105, 73, 81, 71, 137), 5: (553, 105, 73, 81, 55, 110)},
    'shift15_(2,0)':  {3: (589, 140, 108, 116, 104, 201), 5: (589, 140, 108, 116, 81, 163)},
}
EXPECTED_HULL_UV = [[-0.5, 1.5], [0.0, 0.0], [0.5, -0.5], [12.5, -0.5], [14.0, 0.0], [14.5, 0.5],
                    [14.5, 12.5], [14.0, 14.0], [13.5, 14.5], [1.5, 14.5], [0.0, 14.0], [-0.5, 13.5]]


def _record_metrics(values: dict[str, float]) -> None:
    _METRICS.update({})
    for k, v in values.items():
        _METRICS[k] = v
    path = os.environ.get('COLLAB_METRICS_FILE')
    if not path:
        return
    p = Path(path)
    try:
        existing = json.loads(p.read_text())
        metrics = dict(existing.get('metrics', {}))
    except (OSError, ValueError):
        metrics = {}
    metrics.update({k: float(v) for k, v in _METRICS.items()})
    p.write_text(json.dumps({'metrics': metrics, 'shots': METRIC_SHOTS, 'seed': METRIC_SEED}, indent=2) + '\n')


def _report(section: str, data) -> None:
    path = os.environ.get('COLLAB_METRICS_FILE')
    if not path:
        return
    p = Path(path).with_name('ic_packing_report.json')
    try:
        existing = json.loads(p.read_text())
    except (OSError, ValueError):
        existing = {}
    existing.setdefault(section, []).append(data)
    p.write_text(json.dumps(existing, indent=1, default=str) + '\n')


def _approx(a, b) -> bool:
    return all(abs(float(x) - float(y)) < 1e-9 for x, y in zip(a, b)) and len(a) == len(b)


# ── corner frames ─────────────────────────────────────────────────────────

def test_corner_frames_linear_and_tips():
    probes = (1, 1j, 2 + 3j, -1.5 + 0.5j)
    for corner1 in geo.CORNER1_TRANSFORMS:
        for c in range(4):
            for a in probes:
                for b in probes:
                    assert geo.canon(geo.corner_linear(c, a + b, corner1)) == \
                        geo.canon(geo.corner_linear(c, a, corner1) + geo.corner_linear(c, b, corner1))
            assert geo.corner_linear(c, 0, corner1) == 0
            assert abs(geo.corner_linear(c, 1, corner1)) == 1
    for c in range(4):
        assert geo.canon(geo.corner_tip(c, 15)) == geo.canon(_COMBINED_TRANSFORMS[c](0))
        for q in probes:
            assert geo.canon(geo.place(c, 15, q, 0j)) == geo.canon(_COMBINED_TRANSFORMS[c](q))
            assert geo.canon(geo.corner_linear(c, q)) == geo.canon(_ORIGINAL_TRANSFORMS[c](q))
            # shift is applied in the local frame before the linear part, tip afterwards
            assert geo.canon(geo.place(c, 15, q, geo.SHIFT_P1)) == \
                geo.canon(geo.corner_linear(c, q + geo.SHIFT_P1) + geo.corner_tip(c, 15))
    data = {geo.canon(q) for q in geo.standard_patch(15)[0] if geo.uv(q)[0] == int(geo.uv(q)[0])}
    for c in range(4):
        assert {geo.canon(geo.place(c, 15, q, 0j)) for q in data} == data, c
    u, v = geo.uv(geo.SHIFT_P1)
    assert (u, v) == (1, 0) and geo.uv(geo.SHIFT_P2) == (1, 1)
    assert geo.physical(*geo.uv(3 - 2j)) == 3 - 2j


def test_boundaries():
    std_sites, std_edges = geo.standard_patch(15)
    assert len(std_sites) == 449
    assert all(abs(a - b) == pytest.approx(1.0) for a, b in (tuple(e) for e in std_edges))
    env = geo.envelope_sites(15)
    assert len(env) == 481 and std_sites <= env and len(env - std_sites) == 32
    hull = geo.standard_hull(15)
    assert [list(p) for p in hull] == EXPECTED_HULL_UV
    assert all(geo.in_hull(q) for q in std_sites)
    assert sum(not geo.in_hull(q) for q in env) > 0
    assert sum(not geo.in_data_square(q) for q in std_sites) > 0


# ── hand table → metric 1 ────────────────────────────────────────────────

def test_ic_geometry_hand_table():
    mismatches = 0
    rows = []
    for d in (3, 5):
        sup = geo.ic_support(d)
        if not sup['declared_equals_active']:
            mismatches += 1
        if len(sup['active']) != EXPECTED_IC_SITES[d]:
            mismatches += 1
        p1 = geo.placement(d, 15, geo.SHIFT_P1)
        paper = geo.placement(d, 15, 0j)
        for c in range(4):
            row = p1['corners'][c]
            if not _approx(row['bounds_uv'], EXPECTED_P1_BOUNDS[d][c]):
                mismatches += 1
            if row['n_reserved_sites'] != EXPECTED_RESERVED[d] or row['n_padding_sites'] != EXPECTED_PADDING[d]:
                mismatches += 1
            if row['n_ic_sites'] != EXPECTED_IC_SITES[d]:
                mismatches += 1
            if not row['contained_in_data_square']:
                mismatches += 1
            if row['reserved_sites_outside_standard'] or row['ic_edges_outside_standard'] or row['ic_sites_outside_standard']:
                mismatches += 1
            prow = paper['corners'][c]
            if not _approx(prow['bounds_uv'], EXPECTED_PAPER_BOUNDS[d][c]):
                mismatches += 1
            n_out = sum(q not in geo.envelope_sites(15) for q in prow['sites'])
            if n_out != EXPECTED_PAPER_IC_OUTSIDE_RECT[d]:
                mismatches += 1
            if prow['contained_in_data_square']:
                mismatches += 1
        for pair in p1['pairs']:
            if pair['shared_reserved_sites'] or pair['shared_ic_sites'] or pair['rectangles_intersect']:
                mismatches += 1
        if not p1['feasible']:
            mismatches += 1
        # area vs site count distinction
        area = p1['corners'][0]['area_uv']
        if not (abs(area - {3: 7.5, 5: 27.5}[d]) < 1e-9):
            mismatches += 1
        sweep = geo.feasibility_sweep(d)
        by_ds = {s['dsurface']: s for s in sweep}
        if d == 5:
            if by_ds[12]['pair_reserved_overlap_total'] != EXPECTED_D5_DS12_SHARED_RESERVED:
                mismatches += 1
            for ds in EXPECTED_D5_SWEEP_REJECT:
                if by_ds[ds]['feasible'] or by_ds[ds]['pair_reserved_overlap_total'] == 0:
                    mismatches += 1
            for ds in EXPECTED_D5_SWEEP_ACCEPT:
                if not by_ds[ds]['feasible'] or by_ds[ds]['pair_reserved_overlap_total'] != 0:
                    mismatches += 1
            # loose inequality 2*max(w,h) <= D-1 is satisfied at D=12 yet sites are shared
            w = EXPECTED_P1_BOUNDS[5][0][1] - EXPECTED_P1_BOUNDS[5][0][0]
            h = EXPECTED_P1_BOUNDS[5][0][3] - EXPECTED_P1_BOUNDS[5][0][2]
            assert 2 * max(w, h) <= 12 - 1
        rows.append({'d': d, 'ic_sites': len(sup['active']), 'ic_edges': len(sup['edges']),
                     'p1_bounds': [list(c['bounds_uv']) for c in p1['corners']],
                     'paper_bounds': [list(c['bounds_uv']) for c in paper['corners']],
                     'reserved': p1['corners'][0]['n_reserved_sites'], 'padding': p1['corners'][0]['n_padding_sites'],
                     'sweep': sweep, 'feasible_P1_D15': p1['feasible'],
                     'P2_feasible_D15': geo.placement(d, 15, geo.SHIFT_P2)['feasible']})
        _report('hand_table', rows[-1])
        print(f"[geometry] d={d} sites={len(sup['active'])} reserved={rows[-1]['reserved']} padding={rows[-1]['padding']} "
              f"P1 feasible={p1['feasible']} sweep={[(s['dsurface'], s['feasible'], s['pair_reserved_overlap_total']) for s in sweep]}")
    _record_metrics({'ic_packing_geometry_mismatch_count': mismatches})
    assert isinstance(mismatches, int) and mismatches >= 0
    observed = mismatches
    assert observed == 0


# ── artifact vs operator table → metric 2 ────────────────────────────────

def test_footprint_artifact_matches_operator_table():
    path = art.PHASE1_DIR / art.GEOMETRY_ARTIFACT
    assert path.exists(), f'artifact missing: {path} (run _ic_packing_run_test.py::test_footprint[d3]/[d5])'
    payload = art.read_artifact(path)
    fp = art.source_fingerprint()['combined']
    assert payload['status'] == 'completed'
    assert payload['source_fingerprint']['combined'] == fp, 'fingerprint mismatch: regenerate the artifact'
    assert payload['inputs'] == geo.FOOTPRINT_INPUTS
    mismatches = 0
    for d in (3, 5):
        sec = payload['data']['dcolor'].get(str(d))
        assert sec is not None and sec['status'] == 'completed' and sec['source_fingerprint'] == fp
        configs = {(c['layout'], c['corner1']): c for c in sec['configurations']}
        for layout, table in EXPECTED_FOOTPRINT.items():
            cfg = configs[(layout, 'mirror')]
            if not cfg['all_corners_compile']:
                mismatches += 6
                continue
            got = (cfg['union_sites'], cfg['union_outside_standard449'], cfg['union_outside_481_envelope'],
                   cfg['union_outside_standard_hull'], cfg['added_sites_vs_paper_mirror'], cfg['added_edges_vs_paper_mirror'])
            diff = sum(int(a != b) for a, b in zip(got, table[d]))
            mismatches += diff
            if cfg['union_sites'] != cfg['union_declared_sites']:
                mismatches += 1
            if any(not r['declared_equals_gate_sites'] for r in cfg['corners']):
                mismatches += 1
            print(f'[footprint] d={d} {layout:>16} mirror: got={got} expected={table[d]} diff={diff}')
            rot = configs[(layout, 'rot180')]
            if rot['all_corners_compile']:
                print(f"[footprint] d={d} {layout:>16} rot180: union={rot['union_sites']} "
                      f"outside449={rot['union_outside_standard449']} outside481={rot['union_outside_481_envelope']} "
                      f"hull={rot['union_outside_standard_hull']} added={rot['added_sites_vs_paper_mirror']}/"
                      f"{rot['added_edges_vs_paper_mirror']} (reported only)")
            else:
                print(f'[footprint] d={d} {layout:>16} rot180: did not compile (reported only)')
            _report('footprint', {'d': d, 'layout': layout, 'mirror': got, 'expected': table[d],
                                  'rot180': {k: rot.get(k) for k in ('all_corners_compile', 'union_sites',
                                                                        'union_outside_standard449',
                                                                        'union_outside_481_envelope',
                                                                        'union_outside_standard_hull',
                                                                        'added_sites_vs_paper_mirror',
                                                                        'added_edges_vs_paper_mirror')}})
        if sec['placement_P1']['feasible'] is not True:
            mismatches += 1
    _record_metrics({'ic_packing_resource_count_mismatch_count': mismatches})
    assert isinstance(mismatches, int) and mismatches >= 0
    observed = mismatches
    assert observed == 0
