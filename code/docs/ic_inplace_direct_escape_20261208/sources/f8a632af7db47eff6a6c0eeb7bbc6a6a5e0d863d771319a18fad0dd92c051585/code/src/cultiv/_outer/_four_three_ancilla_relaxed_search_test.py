"""Z-first search over the same three-ancilla subset and unchanged final judges."""
from cultiv._outer import REPO_ROOT
from cultiv._outer._four_three_ancilla_search_test import run_joint_repair
from cultiv._outer._four_three_ancilla_relaxed import RelaxedThreeModel


def test_z_first_d5_joint_repair():
    run_joint_repair(
        resume_path=REPO_ROOT/'.collab/checks/20261119-012317-049043/pytest-outer-diagnostic/three_joint_repair_budget32.json',
        budgets=(32,64), iterations=8, timeout_seconds=180, model_type=RelaxedThreeModel)
