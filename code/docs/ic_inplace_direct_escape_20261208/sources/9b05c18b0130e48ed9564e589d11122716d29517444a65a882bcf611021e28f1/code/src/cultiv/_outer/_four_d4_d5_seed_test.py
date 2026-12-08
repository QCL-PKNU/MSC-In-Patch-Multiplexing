"""Restricted d5 searches retaining a verified d3 seam away from the graft.

The restriction is a search heuristic, never an impossibility certificate.
Every result still undergoes the complete current-target algebra/distance
checks. Input-code constraints are imported only from the identical d5 domain.
"""

import json
import os
from pathlib import Path

import pytest

from cultiv._outer import REPO_ROOT, _metrics
from cultiv._outer import _four_d4 as d4
from cultiv._outer import _four_d4_candidate as candidate
from cultiv._outer import _four_d4_joint as joint
from cultiv._outer import _four_seam as fs


@pytest.mark.parametrize('radius', [2, 4])
def test_d5_same_outer_seam_restricted_search(tmp_path, radius):
    source = Path(__file__).resolve().parents[3] / 'docs/outer/d4_d3c0W_g3o0kB_distance_candidate_20261118.json'
    old = candidate.rebuild(source, d=3, c=0, side='W', cand='g3o0kB')
    old_rows = {(old['dom']['zc'][j].pauli, tuple(sorted(old['dom']['centres_of'][j]))) for j in old['selected']}
    dom = d4.augmented_domain(fs.seam_domain(5, 0, 'W', 'g3o0kB', 'D3'), 'D4b', include_rho=True)
    model = joint.JointModel(dom, require_strip_x_coverage=True, precheck_z_pairs=True, backend='finite_domain')
    source = REPO_ROOT / '.collab/checks/20261118-112300-125589/pytest-outer-diagnostic/d4_d5c0W_non_graphlike_batch_search.json'
    model.seed_constraints(json.loads(source.read_text()), minimum_distance=15)
    forced, excluded = [], []
    for j, tile in enumerate(dom['zc']):
        sites = [q for q, _ in tile.pauli]+list(dom['centres_of'][j])
        if any(max(abs(q[0]-g[0]), abs(q[1]-g[1])) <= radius for q in sites for g in dom['graft_data']):
            continue
        selected = (tile.pauli, tuple(sorted(dom['centres_of'][j]))) in old_rows
        model.boolean.solver.add(model.boolean.selected[j] == selected)
        (forced if selected else excluded).append(j)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    restriction = {'radius': radius, 'forced_selected': forced, 'forced_excluded': excluded,
                   'scope': 'restricted heuristic only; no full-domain UNSAT conclusion'}
    (folder / f'd4_d5c0W_outer_seed_r{radius}_restriction.json').write_text(json.dumps(restriction, indent=2)+'\n')
    result = model.solve(timeout_seconds=180, minimum_distance=15, iterations=100,
                         checkpoint=folder / f'd4_d5c0W_outer_seed_r{radius}_search.json')
    _metrics.record('four_d4_joint_tool_mismatch_count', f'd4_d5c0W_outer_seed_r{radius}', [],
                    {'restriction': restriction, 'result': result})


def test_d5_continued_without_coverage_restriction(tmp_path):
    dom = d4.augmented_domain(fs.seam_domain(5, 0, 'W', 'g3o0kB', 'D3'), 'D4b', include_rho=True)
    model = joint.JointModel(dom, require_strip_x_coverage=False, backend='finite_domain')
    source = REPO_ROOT / '.collab/checks/20261118-112300-125589/pytest-outer-diagnostic/d4_d5c0W_non_graphlike_batch_search.json'
    model.seed_constraints(json.loads(source.read_text()), minimum_distance=15)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    result = model.solve(timeout_seconds=600, minimum_distance=15, iterations=100,
                         checkpoint=folder / 'd4_d5c0W_no_coverage_continue.json')
    _metrics.record('four_d4_joint_tool_mismatch_count', 'd4_d5c0W_no_coverage_continue', [], result)
