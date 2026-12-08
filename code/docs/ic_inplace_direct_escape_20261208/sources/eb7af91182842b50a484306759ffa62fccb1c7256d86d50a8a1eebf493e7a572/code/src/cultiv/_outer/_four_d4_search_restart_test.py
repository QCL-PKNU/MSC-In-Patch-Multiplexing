"""Bounded solver restarts of unchanged domains and necessary constraints."""

import json
import os
from pathlib import Path
import pytest

from cultiv._outer import REPO_ROOT, _metrics
from cultiv._outer import _four_d4 as d4
from cultiv._outer import _four_d4_joint as joint
from cultiv._outer import _four_seam as fs


@pytest.mark.parametrize('d,c,side,cand,source,backend,seed', [
    (3, 2, 'N', 'g3o0kA', '20261118-120908-615001/d4_d3c2N_common_colour_A_reflected.json', 'finite_domain', 17),
    (3, 2, 'N', 'g3o0kA', '20261118-120908-615001/d4_d3c2N_common_colour_A_reflected.json', 'finite_domain', 53),
    (5, 2, 'N', 'g3o0kB', '20261118-122115-693330/d4_d5c2N_target_domain_search.json', 'smt', 17),
])
def test_unchanged_domain_solver_restart(tmp_path, d, c, side, cand, source, backend, seed):
    run_restart(tmp_path, d, c, side, cand, source, backend, seed, timeout=120, iterations=40)


def run_restart(tmp_path, d, c, side, cand, source, backend, seed, *, timeout, iterations):
    check, file = source.split('/')
    state = json.loads((REPO_ROOT / '.collab/checks' / check / 'pytest-outer-diagnostic' / file).read_text())
    dom = d4.augmented_domain(fs.seam_domain(d, c, side, cand, 'D3'), 'D4b', include_rho=True)
    model = joint.JointModel(dom, require_strip_x_coverage=False, backend=backend)
    model.seed_constraints(state, minimum_distance=15)
    model.boolean.solver.set(random_seed=seed)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    name = f'd4_d{d}c{c}{side}_{cand}_{backend}_seed{seed}_timeout{timeout}'
    result = model.solve(timeout_seconds=timeout, iterations=iterations, minimum_distance=15, checkpoint=folder / (name+'.json'))
    _metrics.record('four_d4_joint_tool_mismatch_count', name, [],
                    {'random_seed': seed, 'source_check': check, 'result': result})


@pytest.mark.parametrize('d,c,side,cand,source', [
    (3, 2, 'N', 'g3o0kA', '20261118-120908-615001/d4_d3c2N_common_colour_A_reflected.json'),
    (5, 0, 'W', 'g3o0kB', '20261118-114828-004608/d4_d5c0W_no_coverage_continue.json'),
])
def test_unchanged_domain_longer_solver_budget(tmp_path, d, c, side, cand, source):
    run_restart(tmp_path, d, c, side, cand, source, 'finite_domain', 17, timeout=600, iterations=4)


def test_common_layout_with_new_full_span_cuts(tmp_path):
    run_restart(tmp_path, 3, 2, 'N', 'g3o0kA',
                '20261118-141638-907689/d4_d3c2N_g3o0kA_finite_domain_seed17_timeout600.json',
                'smt', 53, timeout=120, iterations=4)
