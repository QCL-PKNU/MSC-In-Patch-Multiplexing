"""The virtual input must reach both protected logical boundaries."""
import gen
from cultiv._construction._surface_code import make_surface_code
from cultiv._construction._inplace_encoded_site import anchor_reaches_logical_boundaries


def test_surface_data_sites_reach_both_logical_boundaries():
    code=make_surface_code(5,5)
    assert all(anchor_reaches_logical_boundaries(code,q) for q in code.data_set)


def test_isolated_bell_component_is_not_an_input_to_the_surface_logical():
    code=make_surface_code(5,5)
    a,b=100+0j,102+0j
    extended=gen.StabilizerCode(stabilizers=[*code.tiles,
        gen.Tile(data_qubits=[a,b],bases='X',measure_qubit=101+0j),
        gen.Tile(data_qubits=[a,b],bases='Z',measure_qubit=101+1j)],logicals=code.logicals)
    extended.verify()
    assert not anchor_reaches_logical_boundaries(extended,a)
    assert not anchor_reaches_logical_boundaries(extended,b)
