"""Continue common-layout synthesis with all previous necessary constraints."""

import json
import os
from pathlib import Path

from cultiv._outer import REPO_ROOT, _metrics
from cultiv._outer import _four_d4 as d4
from cultiv._outer import _four_d4_joint as joint
from cultiv._outer import _four_seam as fs


def test_common_north_a_c2_continued_search(tmp_path):
    source = REPO_ROOT / '.collab/checks/20261118-112407-633351/pytest-outer-diagnostic/d4_d3c2N_common_colour_A.json'
    dom = d4.augmented_domain(fs.seam_domain(3, 2, 'N', 'g3o0kA', 'D3'), 'D4b', include_rho=True)
    model = joint.JointModel(dom, require_strip_x_coverage=False, backend='finite_domain')
    model.seed_constraints(json.loads(source.read_text()), minimum_distance=15)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    result = model.solve(timeout_seconds=600, iterations=100, minimum_distance=15,
                         checkpoint=folder / 'd4_d3c2N_common_colour_A_continue.json')
    _metrics.record('four_d4_joint_tool_mismatch_count', 'd4_d3c2N_common_colour_A_continue', [], result)


def test_common_north_a_c2_smt_backend(tmp_path):
    source = REPO_ROOT / '.collab/checks/20261118-114013-522295/pytest-outer-diagnostic/d4_d3c2N_common_colour_A_continue.json'
    dom = d4.augmented_domain(fs.seam_domain(3, 2, 'N', 'g3o0kA', 'D3'), 'D4b', include_rho=True)
    model = joint.JointModel(dom, require_strip_x_coverage=False, backend='smt')
    model.seed_constraints(json.loads(source.read_text()), minimum_distance=15)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    result = model.solve(timeout_seconds=180, iterations=100, minimum_distance=15,
                         checkpoint=folder / 'd4_d3c2N_common_colour_A_smt.json')
    _metrics.record('four_d4_joint_tool_mismatch_count', 'd4_d3c2N_common_colour_A_smt', [], result)


def test_common_north_a_c2_reflected_constraints(tmp_path):
    from cultiv._outer import _four_d4_transfer as transfer
    source = REPO_ROOT / '.collab/checks/20261118-114013-522295/pytest-outer-diagnostic/d4_d3c2N_common_colour_A_continue.json'
    other = REPO_ROOT / '.collab/checks/20261118-111332-760638/pytest-outer-diagnostic/d4_d3c1N_common_colour_no_coverage.json'
    dom = d4.augmented_domain(fs.seam_domain(3, 2, 'N', 'g3o0kA', 'D3'), 'D4b', include_rho=True)
    old = d4.augmented_domain(fs.seam_domain(3, 1, 'N', 'g3o0kB', 'D3'), 'D4b', include_rho=True)
    model = joint.JointModel(dom, require_strip_x_coverage=False, backend='finite_domain')
    model.seed_constraints(json.loads(source.read_text()), minimum_distance=15)
    counts = transfer.seed_isometry_constraints(json.loads(other.read_text()), {'dom': old}, model,
                                                lambda x, y: (14-x, y), minimum_distance=15)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    result = model.solve(timeout_seconds=180, iterations=100, minimum_distance=15,
                         checkpoint=folder / 'd4_d3c2N_common_colour_A_reflected.json')
    _metrics.record('four_d4_joint_tool_mismatch_count', 'd4_d3c2N_common_colour_A_reflected', [],
                    {'imported_constraints': counts, 'result': result})
