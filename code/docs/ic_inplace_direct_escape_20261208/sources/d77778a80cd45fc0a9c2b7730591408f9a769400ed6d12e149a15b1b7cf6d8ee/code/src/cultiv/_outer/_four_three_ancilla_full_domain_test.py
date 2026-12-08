"""All allowed three-site X paths at the unchanged d5 input and geometry."""
from cultiv._outer import REPO_ROOT
from cultiv._outer._four_three_ancilla_search_test import run_joint_repair
from cultiv._outer._four_three_ancilla_relaxed import RelaxedThreeModel


def test_d5_all_allowed_three_ancilla_paths():
    run_joint_repair(enumerate_all=True, budgets=(32,64), iterations=8,
        timeout_seconds=180, model_type=RelaxedThreeModel,
        witness_sources=((REPO_ROOT/'.collab/checks/20261119-012317-049043/pytest-outer-diagnostic/three_joint_repair_budget32.json',4),))
