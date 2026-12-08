import json
import os
from pathlib import Path

import pytest

from cultiv._construction import _common_interface as ci
from cultiv._outer import _four_d4 as d4
from cultiv._outer import _four_d4_joint as joint
from cultiv._outer import _four_seam as fs
from cultiv._outer import _metrics


@pytest.mark.parametrize('backend', ['smt', 'finite_domain'])
def test_joint_physical_control_and_role_conflict(tmp_path, backend):
    p, n, s, ab, aa = (-.5, -.5), (1, 1), (0, 1), (.5, .5), (0, 0)
    def code(name, q):
        return ci.Code(name, (q,), (), ci.pauli([(q, 'X')]), ci.pauli([(q, 'Z')]))
    primitive = d4.Primitive(ab, aa, (s,), (p,))
    dom = {'pw': code('P', p), 'nw': code('N', n), 'strip': [s], 'capacity': 2,
           'zc': [ci.Tile(ci.pauli([(n, 'Z'), (s, 'Z')]), ab),
                  ci.Tile(ci.pauli([(p, 'Z'), (s, 'Z')]), aa)],
           'xc': [], 'anc': [aa, ab], 'd4_primitives': [primitive],
           'centres_of': [(ab,), (aa, ab)]}
    result = joint.JointModel(dom, backend=backend).solve(timeout_seconds=10)
    assert result['status'] == 'local_candidate'
    assert result['selected'] == [0, 1]
    xlogical = joint.JointModel(dom, backend=backend)
    xlogical.add_distance_witness('X', [p, n, s])
    assert xlogical.solve(timeout_seconds=10)['status'] == 'solver_unsat_unverified'
    xdetected = joint.JointModel(dom, backend=backend)
    xdetected.add_distance_witness('X', [p, n])
    assert xdetected.solve(timeout_seconds=10)['status'] == 'local_candidate'
    short = joint.JointModel(dom, backend=backend).solve(timeout_seconds=10, minimum_distance=2)
    assert short['status'] == 'solver_unsat_unverified'
    assert short['distance_witnesses'][0]['weight'] == 1
    bad = dict(dom, centres_of=[(ab,), (aa, s)])
    rejected = joint.JointModel(bad, backend=backend).solve(timeout_seconds=10)
    assert rejected['status'] == 'solver_unsat_unverified'


@pytest.mark.parametrize('backend', ['smt', 'finite_domain'])
def test_flux_closure_constraint_against_all_small_witnesses(backend):
    p, n, s, t = (0, 0), (4, 0), (1, 0), (2, 0)
    def code(name, q):
        return ci.Code(name, (q,), (), ci.pauli([(q, 'X')]), ci.pauli([(q, 'Z')]))
    znew = [ci.Tile(ci.pauli((q, 'Z') for q in row), centre)
            for row, centre in [((p, s, t), (0, 3)), ((n, s, t), (4, 3))]]
    dom = {'pw': code('P', p), 'nw': code('N', n), 'strip': [s, t], 'capacity': 2,
           'zc': znew, 'xc': [ci.Tile(ci.pauli([(s, 'X'), (t, 'X')]), (2, 3))],
           'd4_primitives': [], 'anc': [(0, 3), (4, 3), (2, 3)],
           'centres_of': [((0, 3),), ((4, 3),)]}
    for witness in range(16):
        model = joint.JointModel(dom, backend=backend)
        model.add_full_span_witness(witness)
        b = model.boolean
        b.solver.add(*b.selected)
        assert len(model.xselected) == 1
        for use_flux in (False, True):
            b.solver.push()
            b.solver.add(model.xselected[0] == use_flux)
            result = b.solver.check()
            expected = use_flux or (witness & 3).bit_count() % 2 == 0
            assert (result == b.z3.sat) == expected
            b.solver.pop()
    result = joint.JointModel(dom, backend=backend).solve(timeout_seconds=10)
    assert result['status'] == 'local_candidate'
    rejected = joint.JointModel(dict(dom, xc=[]), backend=backend).solve(timeout_seconds=10)
    assert rejected['status'] == 'solver_unsat_unverified'


def test_distance_cut_allows_a_stabilizer_and_an_absent_site():
    p, n, s, t = (0, 0), (4, 0), (1, 0), (2, 0)
    def code(name, q):
        return ci.Code(name, (q,), (), ci.pauli([(q, 'X')]), ci.pauli([(q, 'Z')]))
    supports = [(p, s), (n, s), (t,)]
    dom = {'pw': code('P', p), 'nw': code('N', n), 'strip': [s, t], 'capacity': 2,
           'zc': [ci.Tile(ci.pauli((q, 'Z') for q in support), (i, 3)) for i, support in enumerate(supports)],
           'centres_of': [((i, 3),) for i in range(3)], 'anc': [(i, 3) for i in range(3)],
           'xc': [], 'd4_primitives': []}
    model = joint.JointModel(dom)
    model.add_distance_witness('Z', [t])
    b = model.boolean
    for active in (False, True):
        b.solver.push()
        b.solver.add(b.selected[0], b.selected[1], b.selected[2] == active)
        assert b.solver.check() == b.z3.sat
        b.solver.pop()


def test_logical_distance_cut_equals_explicit_stabilizer_membership():
    p, n, s, t = (0, 0), (4, 0), (1, 0), (2, 0)
    def code(name, q):
        return ci.Code(name, (q,), (), ci.pauli([(q, 'X')]), ci.pauli([(q, 'Z')]))
    supports = [(p, s, t), (n, s, t)]
    dom = {'pw': code('P', p), 'nw': code('N', n), 'strip': [s, t], 'capacity': 2,
           'zc': [ci.Tile(ci.pauli((q, 'Z') for q in support), (i, 3)) for i, support in enumerate(supports)],
           'centres_of': [((i, 3),) for i in range(2)], 'anc': [(i, 3) for i in range(3)],
           'xc': [ci.Tile(ci.pauli([(s, 'X'), (t, 'X')]), (2, 3))], 'd4_primitives': []}
    zspan = {0, 0b0111, 0b1011, 0b1100}
    for error in range(16):
        model = joint.JointModel(dom)
        model.add_distance_witness('Z', [q for i, q in enumerate([s, t, p, n]) if error >> i & 1])
        b = model.boolean
        b.solver.add(*b.selected, *model.xselected)
        expected = error in zspan or (error & 3).bit_count() % 2 == 1
        assert (b.solver.check() == b.z3.sat) == expected
    prechecked = joint.JointModel(dom, require_strip_x_coverage=True, precheck_z_pairs=True)
    assert prechecked.z_pair_precheck_count == 1
    # The sole covered strip pair is an undetected logical Z of weight two.
    prechecked.boolean.solver.add(*prechecked.boolean.selected, *prechecked.xselected)
    assert prechecked.boolean.solver.check() == prechecked.boolean.z3.unsat


@pytest.mark.parametrize('cand', ['g2o0kA', 'g3o0kA', 'g2o0kB', 'g3o0kB'])
def test_actual_joint_search(tmp_path, cand):
    dom = d4.augmented_domain(fs.seam_domain(3, 0, 'W', cand, 'D3'), 'D4b', include_rho=True)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    model = joint.JointModel(dom)
    result = model.solve(timeout_seconds=60, minimum_distance=15, checkpoint=folder / f'd4_joint_{cand}.json')
    _metrics.record('four_d4_joint_tool_mismatch_count', 'd4_joint_'+cand, [], result)


@pytest.mark.parametrize('coverage', [False, True])
def test_continue_g3_distance_search(tmp_path, coverage):
    source = Path(__file__).resolve().parents[3] / 'docs/outer/d4_d3c0W_g3o0kA_distance_search_20261118.json'
    seed = json.loads(source.read_text())
    dom = d4.augmented_domain(fs.seam_domain(3, 0, 'W', 'g3o0kA', 'D3'), 'D4b', include_rho=True)
    model = joint.JointModel(dom, require_strip_x_coverage=coverage)
    model.seed_constraints(seed, minimum_distance=15)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    result = model.solve(timeout_seconds=180 if not coverage else 60, minimum_distance=15,
                         checkpoint=folder / f'd4_distance_continue_coverage_{coverage}.json')
    _metrics.record('four_d4_joint_tool_mismatch_count', f'd4_distance_continue_{coverage}', [],
                    {'seed': source.name, 'result': result, 'scope': 'distance-constrained diagnostic only'})


def test_g3b_distance_search(tmp_path):
    source = Path(__file__).resolve().parents[3] / 'docs/outer/d4_d3c0W_g3o0kB_local_candidate_20261118.json'
    dom = d4.augmented_domain(fs.seam_domain(3, 0, 'W', 'g3o0kB', 'D3'), 'D4b', include_rho=True)
    model = joint.JointModel(dom, require_strip_x_coverage=True)
    model.seed_constraints(json.loads(source.read_text()), minimum_distance=15)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    result = model.solve(timeout_seconds=60, minimum_distance=15, checkpoint=folder / 'd4_g3B_distance_search.json')
    _metrics.record('four_d4_joint_tool_mismatch_count', 'd4_g3B_distance_search', [], result)


@pytest.mark.parametrize('solver_seed', [0, 7])
def test_continue_g3b_distance_search(tmp_path, solver_seed):
    source = Path(__file__).resolve().parents[3] / 'docs/outer/d4_d3c0W_g3o0kB_distance_search_v2_20261118.json'
    dom = d4.augmented_domain(fs.seam_domain(3, 0, 'W', 'g3o0kB', 'D3'), 'D4b', include_rho=True)
    model = joint.JointModel(dom, require_strip_x_coverage=True)
    model.seed_constraints(json.loads(source.read_text()), minimum_distance=15)
    model.boolean.solver.set(random_seed=solver_seed)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    result = model.solve(timeout_seconds=180, minimum_distance=15,
                         checkpoint=folder / f'd4_g3B_distance_continue_{solver_seed}.json')
    _metrics.record('four_d4_joint_tool_mismatch_count', f'd4_g3B_distance_continue_{solver_seed}', [],
                    {'seed': source.name, 'solver_seed': solver_seed, 'result': result})


def test_g3b_all_local_pairs_prechecked(tmp_path):
    source = Path(__file__).resolve().parents[3] / 'docs/outer/d4_d3c0W_g3o0kB_distance_search_v2_20261118.json'
    dom = d4.augmented_domain(fs.seam_domain(3, 0, 'W', 'g3o0kB', 'D3'), 'D4b', include_rho=True)
    model = joint.JointModel(dom, require_strip_x_coverage=True, precheck_z_pairs=True)
    model.seed_constraints(json.loads(source.read_text()), minimum_distance=15)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    result = model.solve(timeout_seconds=180, minimum_distance=15, checkpoint=folder / 'd4_g3B_pairs_prechecked.json')
    _metrics.record('four_d4_joint_tool_mismatch_count', 'd4_g3B_pairs_prechecked', [], result)


def test_g3b_combined_constraints(tmp_path):
    source = Path(__file__).resolve().parents[3] / 'docs/outer/d4_d3c0W_g3o0kB_combined_constraints_20261118.json'
    dom = d4.augmented_domain(fs.seam_domain(3, 0, 'W', 'g3o0kB', 'D3'), 'D4b', include_rho=True)
    model = joint.JointModel(dom, require_strip_x_coverage=True, precheck_z_pairs=True)
    model.seed_constraints(json.loads(source.read_text()), minimum_distance=15)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    result = model.solve(timeout_seconds=180, minimum_distance=15, checkpoint=folder / 'd4_g3B_combined_search.json')
    _metrics.record('four_d4_joint_tool_mismatch_count', 'd4_g3B_combined_search', [], result)


def test_g3b_seeded_batch_distance_search(tmp_path):
    from cultiv._outer import _four_d4_candidate as candidate
    from cultiv._outer import _four_d4_distance as distance
    source = Path(__file__).resolve().parents[3] / 'docs/outer/d4_d3c0W_g3o0kB_local_candidate_20261118.json'
    built = candidate.rebuild(source, d=3, c=0, side='W', cand='g3o0kB')
    errors = distance.short_errors(built['code'], 'Z', 15)
    assert len(errors) > 1
    model = joint.JointModel(built['dom'], require_strip_x_coverage=True,
                             precheck_z_pairs=True, backend='finite_domain')
    model.seed_constraints(json.loads(source.read_text()), minimum_distance=15)
    for support in errors:
        model.add_distance_witness('Z', support)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    result = model.solve(timeout_seconds=180, minimum_distance=15,
                         checkpoint=folder / 'd4_g3B_seeded_batch_search.json')
    _metrics.record('four_d4_joint_tool_mismatch_count', 'd4_g3B_seeded_batch_search', [],
                    {'initial_verified_short_errors': len(errors), 'result': result})


def test_g3b_regular_z_band_search(tmp_path):
    source = Path(__file__).resolve().parents[3] / 'docs/outer/d4_d3c0W_g3o0kB_local_candidate_20261118.json'
    dom = d4.augmented_domain(fs.seam_domain(3, 0, 'W', 'g3o0kB', 'D3'), 'D4b', include_rho=True)
    model = joint.JointModel(dom, require_strip_x_coverage=True, precheck_z_pairs=True,
                             regular_half_strip_radius=2, regular_z_band=True, backend='finite_domain')
    assert model.forced_regular_z
    model.seed_constraints(json.loads(source.read_text()), minimum_distance=15)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    result = model.solve(timeout_seconds=180, minimum_distance=15,
                         checkpoint=folder / 'd4_g3B_regular_z_band_search.json')
    _metrics.record('four_d4_joint_tool_mismatch_count', 'd4_g3B_regular_z_band_search', [], result)


def test_continue_c1n_batch_distance_search(tmp_path):
    from cultiv._outer import REPO_ROOT
    source = REPO_ROOT / '.collab/checks/20261118-102149-079671/pytest-outer-diagnostic/d4_d3c1N_finite_domain_search.json'
    dom = d4.augmented_domain(fs.seam_domain(3, 1, 'N', 'g3o0kB', 'D3'), 'D4b', include_rho=True)
    model = joint.JointModel(dom, require_strip_x_coverage=True, precheck_z_pairs=True, backend='finite_domain')
    model.seed_constraints(json.loads(source.read_text()), minimum_distance=15)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    result = model.solve(timeout_seconds=180, minimum_distance=15,
                         checkpoint=folder / 'd4_d3c1N_batch_search.json')
    _metrics.record('four_d4_joint_tool_mismatch_count', 'd4_d3c1N_batch_search', [], result)


def test_common_north_colour_c1n_continue(tmp_path):
    from cultiv._outer import REPO_ROOT
    source = REPO_ROOT / '.collab/checks/20261118-105040-957393/pytest-outer-diagnostic/d4_d3c1N_batch_search.json'
    dom = d4.augmented_domain(fs.seam_domain(3, 1, 'N', 'g3o0kB', 'D3'), 'D4b', include_rho=True)
    model = joint.JointModel(dom, require_strip_x_coverage=True, precheck_z_pairs=True, backend='finite_domain')
    model.seed_constraints(json.loads(source.read_text()), minimum_distance=15)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    result = model.solve(timeout_seconds=600, minimum_distance=15, iterations=100,
                         checkpoint=folder / 'd4_d3c1N_common_colour_continue.json')
    _metrics.record('four_d4_joint_tool_mismatch_count', 'd4_d3c1N_common_colour_continue', [], result)


def test_common_north_colour_without_coverage_restriction(tmp_path):
    from cultiv._outer import REPO_ROOT
    source = REPO_ROOT / '.collab/checks/20261118-110743-041975/pytest-outer-diagnostic/d4_d3c1N_common_colour_continue.json'
    dom = d4.augmented_domain(fs.seam_domain(3, 1, 'N', 'g3o0kB', 'D3'), 'D4b', include_rho=True)
    model = joint.JointModel(dom, require_strip_x_coverage=False, backend='finite_domain')
    model.seed_constraints(json.loads(source.read_text()), minimum_distance=15)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    result = model.solve(timeout_seconds=600, minimum_distance=15, iterations=100,
                         checkpoint=folder / 'd4_d3c1N_common_colour_no_coverage.json')
    _metrics.record('four_d4_joint_tool_mismatch_count', 'd4_d3c1N_common_colour_no_coverage', [], result)


def test_common_north_colour_a_c2_search(tmp_path):
    source = Path(__file__).resolve().parents[3] / 'docs/outer/d4_d3c2N_g3o0kB_distance_candidate_20261118.json'
    errors = json.loads(source.read_text())['distance_witnesses']
    dom = d4.augmented_domain(fs.seam_domain(3, 2, 'N', 'g3o0kA', 'D3'), 'D4b', include_rho=True)
    model = joint.JointModel(dom, require_strip_x_coverage=False, backend='finite_domain')
    for error in errors:
        support = [ci.qk(q) for q in error['support']]
        if error['basis'] == 'Z' and set(support) <= set(model.alg.strip+model.alg.pn):
            model.add_distance_witness('Z', support)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    result = model.solve(timeout_seconds=300, minimum_distance=15, iterations=100,
                         checkpoint=folder / 'd4_d3c2N_common_colour_A.json')
    _metrics.record('four_d4_joint_tool_mismatch_count', 'd4_d3c2N_common_colour_A', [], result)


def test_d5c0w_batch_distance_search(tmp_path):
    dom = d4.augmented_domain(fs.seam_domain(5, 0, 'W', 'g3o0kB', 'D3'), 'D4b', include_rho=True)
    model = joint.JointModel(dom, require_strip_x_coverage=True, precheck_z_pairs=True, backend='finite_domain')
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    result = model.solve(timeout_seconds=180, minimum_distance=15, iterations=100,
                         checkpoint=folder / 'd4_d5c0W_batch_search.json')
    _metrics.record('four_d4_joint_tool_mismatch_count', 'd4_d5c0W_batch_search', [], result)


def test_continue_d5c0w_batch_distance_search(tmp_path):
    from cultiv._outer import REPO_ROOT
    source = REPO_ROOT / '.collab/checks/20261118-105410-929862/pytest-outer-diagnostic/d4_d5c0W_batch_search.json'
    dom = d4.augmented_domain(fs.seam_domain(5, 0, 'W', 'g3o0kB', 'D3'), 'D4b', include_rho=True)
    model = joint.JointModel(dom, require_strip_x_coverage=True, precheck_z_pairs=True, backend='finite_domain')
    model.seed_constraints(json.loads(source.read_text()), minimum_distance=15)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    result = model.solve(timeout_seconds=600, minimum_distance=15, iterations=100,
                         checkpoint=folder / 'd4_d5c0W_batch_continue.json')
    _metrics.record('four_d4_joint_tool_mismatch_count', 'd4_d5c0W_batch_continue', [], result)


def test_d5c0w_short_error_seed_search(tmp_path):
    from cultiv._outer import REPO_ROOT
    source = REPO_ROOT / '.collab/checks/20261118-105410-929862/pytest-outer-diagnostic/d4_d5c0W_batch_search.json'
    errors = json.loads((Path(__file__).resolve().parents[3] /
                        'docs/outer/d4_d3c0W_g3o0kB_distance_candidate_20261118.json').read_text())['distance_witnesses']
    dom = d4.augmented_domain(fs.seam_domain(5, 0, 'W', 'g3o0kB', 'D3'), 'D4b', include_rho=True)
    model = joint.JointModel(dom, require_strip_x_coverage=True, precheck_z_pairs=True, backend='finite_domain')
    model.seed_constraints(json.loads(source.read_text()), minimum_distance=15)
    added = 0
    for error in errors:
        support = [ci.qk(q) for q in error['support']]
        # Every short Z operator must be absent, detected or a stabilizer in
        # a valid distance-15 target, even if it was never logical in d5.
        # Do not import d3 input-stabilizer/R-b/projection decisions.
        if error['basis'] == 'Z' and set(support) <= set(model.alg.strip+model.alg.pn):
            model.add_distance_witness('Z', support)
            added += 1
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    result = model.solve(timeout_seconds=180, minimum_distance=15, iterations=100,
                         checkpoint=folder / 'd4_d5c0W_short_error_seed_search.json')
    _metrics.record('four_d4_joint_tool_mismatch_count', 'd4_d5c0W_short_error_seed_search', [],
                    {'necessary_short_operator_constraints': added, 'result': result})


def test_d5c0w_non_graphlike_batch_search(tmp_path):
    from cultiv._outer import _four_d4_candidate as candidate
    from cultiv._outer import _four_d4_distance as distance
    source = Path(__file__).resolve().parents[3] / 'docs/outer/d4_d5c0W_g3o0kB_rejected_local_candidate_20261118.json'
    seed = json.loads(source.read_text())
    built = candidate.rebuild(source, d=5, c=0, side='W', cand='g3o0kB')
    support = [ci.qk(q) for q in seed['distances']['Z']['witness']]
    errors = distance.nearby_errors(built['code'], 'Z', support, 15)
    model = joint.JointModel(built['dom'], require_strip_x_coverage=True, precheck_z_pairs=True, backend='finite_domain')
    model.seed_constraints(seed, minimum_distance=15)
    old = {tuple(sorted(map(ci.qk, e['support']))) for e in seed['distance_witnesses'] if e['basis'] == 'Z'}
    for error in errors:
        if tuple(sorted(error)) not in old:
            model.add_distance_witness('Z', error)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    result = model.solve(timeout_seconds=180, minimum_distance=15, iterations=100,
                         checkpoint=folder / 'd4_d5c0W_non_graphlike_batch_search.json')
    _metrics.record('four_d4_joint_tool_mismatch_count', 'd4_d5c0W_non_graphlike_batch_search', [],
                    {'initial_verified_nearby_errors': len(errors), 'result': result})


@pytest.mark.parametrize('c,side', [(0, 'W'), (1, 'N')])
def test_finite_domain_backend_actual_search(tmp_path, c, side):
    dom = d4.augmented_domain(fs.seam_domain(3, c, side, 'g3o0kB', 'D3'), 'D4b', include_rho=True)
    model = joint.JointModel(dom, require_strip_x_coverage=True, precheck_z_pairs=True, backend='finite_domain')
    if c == 0:
        source = Path(__file__).resolve().parents[3] / 'docs/outer/d4_d3c0W_g3o0kB_combined_constraints_20261118.json'
        model.seed_constraints(json.loads(source.read_text()), minimum_distance=15)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    result = model.solve(timeout_seconds=180, minimum_distance=15,
                         checkpoint=folder / f'd4_d3c{c}{side}_finite_domain_search.json')
    _metrics.record('four_d4_joint_tool_mismatch_count', f'd4_d3c{c}{side}_finite_domain_search', [], result)


@pytest.mark.parametrize('radius', [2, 4])
def test_g3b_regular_strip_away_from_graft(tmp_path, radius):
    source = Path(__file__).resolve().parents[3] / 'docs/outer/d4_d3c0W_g3o0kB_combined_constraints_20261118.json'
    dom = d4.augmented_domain(fs.seam_domain(3, 0, 'W', 'g3o0kB', 'D3'), 'D4b', include_rho=True)
    model = joint.JointModel(dom, require_strip_x_coverage=True, precheck_z_pairs=True,
                             regular_half_strip_radius=radius)
    model.seed_constraints(json.loads(source.read_text()), minimum_distance=15)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    result = model.solve(timeout_seconds=180, minimum_distance=15,
                         checkpoint=folder / f'd4_g3B_regular_radius_{radius}.json')
    _metrics.record('four_d4_joint_tool_mismatch_count', f'd4_g3B_regular_radius_{radius}', [], result)


@pytest.mark.parametrize('c,side', [(1, 'N'), (2, 'N'), (3, 'S')])
def test_other_d3_grafted_distance_search(tmp_path, c, side):
    dom = d4.augmented_domain(fs.seam_domain(3, c, side, 'g3o0kB', 'D3'), 'D4b', include_rho=True)
    model = joint.JointModel(dom, require_strip_x_coverage=True, precheck_z_pairs=True)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    result = model.solve(timeout_seconds=60, minimum_distance=15,
                         checkpoint=folder / f'd4_d3c{c}{side}_g3B_distance.json')
    _metrics.record('four_d4_joint_tool_mismatch_count', f'd4_d3c{c}{side}_g3B_distance', [], result)
