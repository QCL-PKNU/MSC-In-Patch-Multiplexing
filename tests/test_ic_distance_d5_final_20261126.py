"""Use larger-area d5 candidates only after their selected branches pass audit."""
import pytest
from test_ic_distance_d5_best_20261126 import run_expanded_family


@pytest.mark.parametrize('D',[23])
def test_final_d5_family(D):
    run_expanded_family(D,larger=True)

