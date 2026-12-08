"""Same diagnostic domains and exact judges using the existing SMT backend.

Backend choice changes search only. Capacity4 and three ancillas remain
unadopted diagnostics; timeout is not a physical impossibility result.
"""
from cultiv._outer import REPO_ROOT
from cultiv._outer._four_three_ancilla_relaxed import RelaxedThreeModel
from cultiv._outer._four_three_ancilla_search_test import run_joint_repair
from cultiv._outer._four_three_ancilla_common_test import run_common_north_a_three_ancilla_search


class SMTRelaxedThreeModel(RelaxedThreeModel):
    def __init__(self, dom, *, backend='finite_domain'):
        super().__init__(dom, backend='smt')


def test_d5_same_domain_smt_search():
    run_joint_repair(
        resume_path=REPO_ROOT/'.collab/checks/20261119-012317-049043/pytest-outer-diagnostic/three_joint_repair_budget32.json',
        budgets=(16,64), iterations=8, timeout_seconds=180,
        model_type=SMTRelaxedThreeModel)


def test_common_d3_same_domain_smt_search():
    run_common_north_a_three_ancilla_search(model_type=SMTRelaxedThreeModel)
