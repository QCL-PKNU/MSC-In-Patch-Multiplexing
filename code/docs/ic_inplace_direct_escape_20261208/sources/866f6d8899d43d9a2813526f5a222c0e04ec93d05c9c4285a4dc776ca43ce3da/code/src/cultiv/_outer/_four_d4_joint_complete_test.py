import ast
import inspect

from cultiv._outer import _four_d4_joint as joint, _four_d4_repair_search as repair
from cultiv._outer._four_d4_joint_complete import CompletionModel
from cultiv._outer._four_d4_repair_search_test import rebuild


def test_completion_keeps_original_acceptance_code():
    old = inspect.getsource(joint.JointModel.solve)
    new = inspect.getsource(CompletionModel.solve)
    begin = new.index('            # Complete the fixed-Z candidate')
    end = new.index('            ns = len(alg.strip)', begin)
    new = new[:begin]+new[end:]
    import textwrap
    assert ast.dump(ast.parse(textwrap.dedent(old))) == ast.dump(ast.parse(textwrap.dedent(new)))


def test_completion_recovers_verified_distance_candidate():
    built = rebuild(3, 0, 'W', 'g3o0kB')
    model = CompletionModel(built['dom'], backend='finite_domain')
    preferences, _ = repair.template_preferences(model, built)
    repair.limit_changes(model.boolean, preferences, 0)
    result = model.solve(timeout_seconds=30, iterations=4, minimum_distance=15)
    assert result['status'] == 'static_distance_candidate'
    assert result['selected'] == built['selected']
    assert all(v['status'] == 'exact' and v['value'] >= 15 for v in result['distances'].values())
