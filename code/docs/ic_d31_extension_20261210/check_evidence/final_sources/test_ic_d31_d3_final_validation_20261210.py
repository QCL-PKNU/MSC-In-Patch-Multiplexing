"""Complete frozen canonical parts and the original full-parallel D31 d3 check."""
import test_ic_d31_d3_incremental_acceptance_20261210 as acceptance
import test_ic_d31_validation_20261210 as validation

def test_01_accept_d3_canonical():
    acceptance.test_02_complete_canonical_acceptance()

def test_02_all_d3_winners(monkeypatch):
    validation.test_04_all_winners(3,monkeypatch)
