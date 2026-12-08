import pytest
import stim

from cultiv._outer import _four_d4_case_body as case, _four_d4_post_transport as tr


def test_measurement_candidate_does_not_claim_gate_equivalence():
    keys = {0: 'a', 1: 'b'}
    a = tr.atoms(stim.Circuit('R 0 1\nCX 0 1\nM 0 1'), keys)
    b = tr.atoms(stim.Circuit('R 0 1\nCX 1 0\nM 1 0'), keys)
    with pytest.raises(ValueError, match='graphs differ'):
        tr.transport_disjoint(a, b)
    mapped = case.measurement_identity_candidate(a, b)
    assert mapped['candidate_only'] and mapped['record_map'] == {0: 1, 1: 0}


@pytest.mark.parametrize('changed', ['M !0 1', 'MX 0\nM 1', 'M 0'])
def test_missing_or_changed_measurement_rejects_candidate(changed):
    keys = {0: 'a', 1: 'b'}
    with pytest.raises(ValueError, match='identities differ'):
        case.measurement_identity_candidate(tr.atoms(stim.Circuit('M 0 1'), keys),
                                             tr.atoms(stim.Circuit(changed), keys))
