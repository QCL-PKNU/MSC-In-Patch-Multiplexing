"""Continue the same approved diagnostic, retaining all checked constraints."""
from cultiv._outer import REPO_ROOT
from cultiv._outer._four_three_ancilla_search_test import run_joint_repair


def test_resume_joint_three_ancilla_diagnostic():
    run_joint_repair(resume_path=REPO_ROOT/'.collab/checks/20261119-004117-894978/pytest-outer-diagnostic/three_joint_repair_budget16.json',
                     budgets=(16,),iterations=10)
