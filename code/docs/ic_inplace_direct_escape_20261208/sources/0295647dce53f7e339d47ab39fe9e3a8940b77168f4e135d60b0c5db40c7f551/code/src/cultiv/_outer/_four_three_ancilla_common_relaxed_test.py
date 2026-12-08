"""The full declared common-layout X domain with Z-first search only."""
from cultiv._outer._four_three_ancilla_common_test import run_common_north_a_three_ancilla_search
from cultiv._outer._four_three_ancilla_relaxed import RelaxedThreeModel


def test_common_z_first_search():
    run_common_north_a_three_ancilla_search(RelaxedThreeModel)
