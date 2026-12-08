"""Transport the actual cultivated state before the original Gidney graft.

This is a distinct Escape protocol. It does NOT claim the initial Gidney graft
is performed at the original IC location. The IC prefix is unchanged; every
data move is a physical nearest-neighbor RZ-CX-MX hop with measured Pauli frame.
The output code is the original d5 matchable code, without changing hardware.
"""
from ._fixed_boundary_escape import FixedBoundaryEscape,_reference_at_origin
from ._positioned_escape import PositionedEscape,SiteFrame,_chunk_qubits
from ._color_code import make_color_code
from ._routed_d5_boundary_escape import route_code_isometry


def make_transported_ic_escape(*,dsurface,origin,allocation,reflected_endpoint=False):
    ref=_reference_at_origin(5,dsurface,5,2)
    frame=SiteFrame(origin=origin)
    ic=[c.with_transformed_coords(frame) for c in ref.ic_chunks]
    initial=make_color_code(5,obs_location='all').with_transformed_coords(frame)
    def target_map(q):
        z=q-origin
        return z.conjugate() if reflected_endpoint else z
    def endpoint_map(q):
        if q is None:return None
        return q.conjugate() if reflected_endpoint else q
    target_initial,transport,info=route_code_isometry(initial,target_map,allocation)
    assert target_initial==make_color_code(5,obs_location='all').with_transformed_coords(endpoint_map)
    escape=[c.with_transformed_coords(endpoint_map) for c in ref.escape_chunks]
    final=ref.final_code.with_transformed_coords(endpoint_map)
    chunks=[*ic,transport,*escape]
    required=_chunk_qubits(chunks)
    assert required<=allocation
    reference=PositionedEscape(frame=frame,ic_chunks=ic,escape_chunks=escape,
        hybrid_code=ref.hybrid_code.with_transformed_coords(endpoint_map),final_code=final,
        required_qubits=required)
    return FixedBoundaryEscape(chunks=chunks,reference=reference,core=initial,final_code=final,
        metadata=dict(dcolor=5,dsurface=dsurface,origin=[origin.real,origin.imag],
            core_width=5,final_encoded_qubits=2,endpoint_reflected=reflected_endpoint,
            exact_original_endpoint_stabilizers=True,original_IC_prefix_unchanged=True,
            original_Gidney_escape_suffix_unchanged=True,
            original_graft_at_IC_location=False,
            physical_encoded_state_transport_before_graft=True,
            target_state_reprepared=False,routing=info,
            simulation_basis='Clifford Y proxy',experimental=True))
