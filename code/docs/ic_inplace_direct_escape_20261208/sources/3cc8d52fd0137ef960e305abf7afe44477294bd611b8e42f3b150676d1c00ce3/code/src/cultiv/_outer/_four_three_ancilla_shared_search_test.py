"""Same diagnostic search with explicit shared physical-X eligibility."""
from cultiv._outer import REPO_ROOT
from cultiv._outer._four_three_ancilla_search_test import run_joint_repair
from cultiv._outer._four_three_ancilla_shared import SharedRelaxedThreeModel


def test_d5_shared_eligibility_search():
    run_joint_repair(
        resume_path=REPO_ROOT/'.collab/checks/20261119-012317-049043/pytest-outer-diagnostic/three_joint_repair_budget32.json',
        budgets=(16,),iterations=3,timeout_seconds=180,model_type=SharedRelaxedThreeModel)
