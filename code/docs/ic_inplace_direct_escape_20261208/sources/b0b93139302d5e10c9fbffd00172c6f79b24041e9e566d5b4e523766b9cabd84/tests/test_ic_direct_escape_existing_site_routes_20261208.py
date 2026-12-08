"""Apply the unchanged flagged-measurement route repair to other site classes."""
import pytest

from test_ic_direct_escape_existing_structure_20261208 import run_candidate


@pytest.mark.parametrize('key',['d3_D15_j0075','d5_D15_j0280'])
def test_syndrome_root_other_sites(key):
    run_candidate(key,'syndrome_root')
