"""Reject two-interface and algebraically decorative three-interface layouts."""
from dataclasses import replace
from cultiv._construction._anchored_graft import SeamCheck
from cultiv._construction._direct_graft import load_direct_graft_candidate
from cultiv._construction._interior_three_boundary import make_three_boundary_base
from cultiv._construction._three_boundary_certificate import three_boundary_certificate


def test_old_interior_is_not_a_three_interface_graft():
    c,_=load_direct_graft_candidate('interior',halo=True)
    result=three_boundary_certificate(c)
    assert not result['crossing_checks']['left']
    assert not result['three_interface_witness_passed']


def test_bell_pair_decoration_is_rejected_even_with_a_geometric_surface_path():
    c=make_three_boundary_base(extended_basis='XZ')
    o=c.frame.origin;extra=frozenset([o+2j,o+1+3j])
    checks=[SeamCheck(b,extra,(o+3j,)) for b in 'XZ']
    for dx in (0,-2,-4):
        m=o+dx+3j
        checks.append(SeamCheck('X',frozenset(m+d for d in (1,-1,1j,-1j)),(m,)))
    result=three_boundary_certificate(replace(c,added=checks))
    assert all(result['crossing_checks'].values())
    assert result['third_exterior_path']
    assert result['third_added_data_is_pure_tensor_factor']
    assert not result['three_interface_witness_passed']


def test_correlated_exterior_is_still_rejected_when_the_extension_cancels():
    c=make_three_boundary_base(extended_basis='Z')
    o=c.frame.origin;extra=frozenset([o+2j,o+1+3j])
    checks=[SeamCheck('Z',extra,(o+3j,))]
    for dx in (0,-2,-4):
        m=o+dx+3j
        checks.append(SeamCheck('X',frozenset(m+d for d in (1,-1,1j,-1j)),(m,)))
    result=three_boundary_certificate(replace(c,added=checks))
    assert result['third_exterior_path']
    assert result['third_added_data_local_stabilizer_rank']==1
    assert not result['third_added_data_is_pure_tensor_factor']
    assert result['extension_parities']['Z']['exterior_parity_is_stabilizer']
    assert not result['three_interface_witness_passed']
