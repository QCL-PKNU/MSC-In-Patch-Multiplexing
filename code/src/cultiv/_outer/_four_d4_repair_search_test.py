import itertools
import json
import os
from pathlib import Path

import pytest

from cultiv._outer import REPO_ROOT, _four_seam as fs, _metrics
from cultiv._outer import _four_d4 as d4, _four_d4_candidate as candidate
from cultiv._outer import _four_d4_joint as joint, _four_d4_sat as sat
from cultiv._outer import _four_d4_repair_search as repair


def test_change_budget_matches_exhaustive_assignments():
    from types import SimpleNamespace
    z3 = sat.solver_module()
    ctx = z3.Context()
    variables = [z3.Bool(f'v{i}', ctx) for i in range(4)]
    preferred = [True, False, False, True]
    for budget in range(5):
        solver = z3.Solver(ctx=ctx)
        boolean = SimpleNamespace(z3=z3, context=ctx, solver=solver)
        repair.limit_changes(boolean, list(zip(variables, preferred)), budget)
        for values in itertools.product((False, True), repeat=4):
            solver.push()
            solver.add(*[v == value for v, value in zip(variables, values)])
            assert (solver.check() == z3.sat) == (sum(a != b for a, b in zip(values, preferred)) <= budget)
            solver.pop()
    with pytest.raises(ValueError):
        repair.limit_changes(boolean, [], -1)


def test_budget_reuse_releases_previous_restrictions():
    from types import SimpleNamespace
    z3 = sat.solver_module()
    ctx = z3.Context()
    variables = [z3.Bool(f'v{i}', ctx) for i in range(4)]
    boolean = SimpleNamespace(z3=z3, context=ctx, solver=z3.Solver(ctx=ctx))
    reused = repair.BudgetSolver(boolean)
    boolean.solver = reused
    preferences = list(zip(variables, [True, False, False, True]))
    # This necessary constraint must remain active while budgets change.
    reused.add(variables[0] == variables[1])
    for budget in (0, 3, 1, 4, 0, 2):
        reused.activate(repair.change_bound(boolean, preferences, budget))
        for values in itertools.product((False, True), repeat=4):
            result = reused.check(*[v == value for v, value in zip(variables, values)])
            expected = values[0] == values[1] and sum(value != want for value, (_, want) in zip(values, preferences)) <= budget
            assert (result == z3.sat) == expected


def rebuild(d, c, side, cand):
    path = REPO_ROOT/f'code/docs/outer/d4_d{d}c{c}{side}_{cand}_distance_candidate_20261118.json'
    return candidate.rebuild(path, d=d, c=c, side=side, cand=cand)


def test_zero_changes_recovers_verified_d3_candidate(tmp_path):
    built = rebuild(3, 0, 'W', 'g3o0kB')
    model = joint.JointModel(built['dom'], backend='finite_domain')
    preferences, report = repair.template_preferences(model, built)
    assert report['unavailable_template_Z'] == report['unavailable_template_X'] == 0
    repair.limit_changes(model.boolean, preferences, 0)
    result = model.solve(timeout_seconds=30, iterations=4, minimum_distance=15)
    assert result['status'] == 'static_distance_candidate'
    assert result['selected'] == built['selected']
    assert all(v['value'] >= 15 for v in result['distances'].values())
    _metrics.record('four_d4_repair_control_mismatch_count', 'zero_change_recovery', [], result)


@pytest.mark.parametrize('d,c,side,cand,source_c,seed_check,seed_file', [
    (3, 2, 'N', 'g3o0kA', 1, '20261118-141638-907689',
        'd4_d3c2N_g3o0kA_finite_domain_seed17_timeout600.json'),
    (5, 0, 'W', 'g3o0kB', 0, '20261118-141638-907689',
        'd4_d5c0W_g3o0kB_finite_domain_seed17_timeout600.json'),
])
def test_target_local_repair(tmp_path, d, c, side, cand, source_c, seed_check, seed_file):
    built = rebuild(3, source_c, side, cand)
    dom = d4.augmented_domain(fs.seam_domain(d, c, side, cand, 'D3'), 'D4b', include_rho=True)
    state = json.loads((REPO_ROOT/f'.collab/checks/{seed_check}/pytest-outer-diagnostic'/seed_file).read_text())
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    name = f'd4_d{d}c{c}{side}_{cand}_template_repair'
    history = []
    model = joint.JointModel(dom, backend='finite_domain')
    model.seed_constraints(state, minimum_distance=15)
    preferences, template_report = repair.template_preferences(model, built)
    reuse = repair.BudgetSolver(model.boolean)
    model.boolean.solver = reuse
    for budget in (0, 8, 24, 64):
        report = dict(template_report, model_reused=True)
        reuse.activate(repair.change_bound(model.boolean, preferences, budget))
        report.update(maximum_changes=budget, source_case=[3, source_c, side, cand])
        (folder/f'{name}_budget{budget}_restriction.json').write_text(json.dumps(report, indent=2)+'\n')
        state = model.solve(timeout_seconds=45, iterations=3, minimum_distance=15,
                            checkpoint=folder/f'{name}_budget{budget}.json')
        history.append(dict(report, result_status=state['status']))
        (folder/f'{name}_summary.json').write_text(json.dumps(history, indent=2)+'\n')
        if state['status'] in ('static_distance_candidate', 'local_candidate_distance_unresolved'):
            break
    _metrics.record('four_d4_repair_search_tool_mismatch_count', name, [],
        {'restrictions': history, 'result': state, 'physical_acceptance': False})


def test_d5_repair_around_rejected_native_candidate(tmp_path):
    """Repair the target's own local code; its known distance-three fault stays cut."""
    path = REPO_ROOT/'code/docs/outer/d4_d5c0W_g3o0kB_rejected_local_candidate_20261118.json'
    built = candidate.rebuild(path, d=5, c=0, side='W', cand='g3o0kB')
    rejected = json.loads(path.read_text())
    seed = REPO_ROOT/'.collab/checks/20261118-141638-907689/pytest-outer-diagnostic/d4_d5c0W_g3o0kB_finite_domain_seed17_timeout600.json'
    model = joint.JointModel(built['dom'], backend='finite_domain')
    model.seed_constraints(json.loads(seed.read_text()), minimum_distance=15)
    witness = rejected['distances']['Z']
    assert witness['value'] == 3 and witness['witness_verified']
    from cultiv._construction import _common_interface as ci
    model.add_distance_witness('Z', [ci.qk(q) for q in witness['witness']])
    preferences, report = repair.template_preferences(model, built)
    assert report['unavailable_template_Z'] == report['unavailable_template_X'] == 0
    reuse = repair.BudgetSolver(model.boolean)
    model.boolean.solver = reuse
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    history = []
    for budget in (4, 16, 48):
        reuse.activate(repair.change_bound(model.boolean, preferences, budget))
        state = model.solve(timeout_seconds=90, iterations=4, minimum_distance=15,
            checkpoint=folder/f'd4_d5_native_repair_budget{budget}.json')
        history.append(dict(report, maximum_changes=budget, result_status=state['status'],
            model_reused=True, source_rejected_for_distance=3))
        (folder/'d4_d5_native_repair_summary.json').write_text(json.dumps(history, indent=2)+'\n')
        if state['status'] in ('static_distance_candidate', 'local_candidate_distance_unresolved'):
            break
    _metrics.record('four_d4_repair_search_tool_mismatch_count', 'd5_native_repair', [],
        {'restrictions': history, 'result': state, 'physical_acceptance': False})
