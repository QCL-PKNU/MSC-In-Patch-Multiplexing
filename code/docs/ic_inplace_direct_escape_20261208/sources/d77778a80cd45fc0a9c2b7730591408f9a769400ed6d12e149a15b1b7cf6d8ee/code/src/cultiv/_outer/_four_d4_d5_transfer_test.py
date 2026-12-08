"""Search another d5 orientation using only universal ambient constraints."""

import json
import os
from pathlib import Path
import pytest

from cultiv._outer import REPO_ROOT, _metrics
from cultiv._outer import _four_d4 as d4
from cultiv._outer import _four_d4_joint as joint
from cultiv._outer import _four_d4_transfer as transfer
from cultiv._outer import _four_seam as fs


def test_d5_c2n_target_domain_search(tmp_path):
    source = REPO_ROOT / '.collab/checks/20261118-114828-004608/pytest-outer-diagnostic/d4_d5c0W_no_coverage_continue.json'
    old = d4.augmented_domain(fs.seam_domain(5, 0, 'W', 'g3o0kB', 'D3'), 'D4b', include_rho=True)
    dom = d4.augmented_domain(fs.seam_domain(5, 2, 'N', 'g3o0kB', 'D3'), 'D4b', include_rho=True)
    model = joint.JointModel(dom, require_strip_x_coverage=False, backend='finite_domain')
    state = json.loads(source.read_text())
    transform = lambda x, y: (y, 14-x)
    # The d3 reflection is not an exact d5 physical-input equivalence.
    # Reject it explicitly and import only universally necessary ambient cuts.
    with pytest.raises(ValueError, match='exact physical input isometry'):
        transfer.seed_isometry_constraints(state, {'dom': old}, model, transform, minimum_distance=15)
    counts = transfer.seed_ambient_constraints(state, old, model, transform, minimum_distance=15)
    assert counts['projection_witnesses'] == counts['R_b_witnesses'] == 0
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    result = model.solve(timeout_seconds=180, iterations=100, minimum_distance=15,
                         checkpoint=folder / 'd4_d5c2N_target_domain_search.json')
    _metrics.record('four_d4_joint_tool_mismatch_count', 'd4_d5c2N_target_domain_search', [],
                    {'input_isometry_rejected': True, 'imported_ambient_constraints': counts, 'result': result})
