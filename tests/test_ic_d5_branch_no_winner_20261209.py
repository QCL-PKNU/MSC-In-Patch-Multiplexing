"""D5 branch acceptance with explicit legitimate no-passing-IC trials."""
import pytest
import test_ic_d5_spaced_scale_20261209 as main
import ic_d5_spaced_branches_20261209 as fixed

@pytest.mark.parametrize('sub',['','alternatives','center'])
def test_d15_branches(sub,monkeypatch):
    folder=main.OUT/sub
    monkeypatch.setattr(main.validation,'LAYOUTS',folder/'layouts')
    monkeypatch.setattr(main.validation,'OUT',folder/'validation')
    fixed.test_all_winners_in_full_parallel_layout(5,15)
