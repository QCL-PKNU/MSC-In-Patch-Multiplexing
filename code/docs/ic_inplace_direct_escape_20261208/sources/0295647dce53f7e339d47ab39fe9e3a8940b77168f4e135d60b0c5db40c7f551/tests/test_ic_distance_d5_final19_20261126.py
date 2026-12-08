"""D19 final optimization can run while the independent D23 search completes."""
from test_ic_distance_d5_best_20261126 import run_expanded_family


def test_final_d5_family_D19():
    run_expanded_family(19,larger=True)

