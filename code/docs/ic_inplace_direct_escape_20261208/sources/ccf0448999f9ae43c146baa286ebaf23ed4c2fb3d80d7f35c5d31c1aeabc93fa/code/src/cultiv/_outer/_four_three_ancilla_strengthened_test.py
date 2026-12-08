"""Same authorized geometry, with necessary cuts rebuilt for the new X set."""
from cultiv._outer import REPO_ROOT
from cultiv._outer._four_three_ancilla_search_test import run_joint_repair


def test_strengthened_joint_repair():
    root = REPO_ROOT/'.collab/checks'
    run_joint_repair(
        resume_path=root/'20261119-005150-843129/pytest-outer-diagnostic/three_joint_repair_budget16.json',
        witness_sources=(
            (root/'20261118-233657-958558/pytest-outer-diagnostic/d5_resume_candidate.json', 2),
            (root/'20261119-005150-334712/pytest-outer-diagnostic/three_joint_pinned_distance1.json', 4)),
        budgets=(16, 32), iterations=8, timeout_seconds=180)
