"""Construct remaining complete families; independent k6 anchors are a separate check."""
import pytest
from cultiv._outer._four_d4_full_program_test import CASES
from cultiv._outer._four_d4_retry_family_test import run_complete_retry_family

@pytest.mark.parametrize('case',CASES[2:],ids=['c2','c3'])
def test_remaining_complete_family_construction(case):
    run_complete_retry_family(case,k6_anchor=False)
