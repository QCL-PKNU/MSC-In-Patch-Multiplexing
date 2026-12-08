"""Restore the exact original d5 matchable endpoint after surface deformation.

The selected IC first undergoes its original in-place Gidney Escape. The
logical state is retained through surface-code deformation. A physical inverse
of a verified boundary measurement then grows the original d5 matchable code
at the prescribed final patch. No internal ideal MPP or extra hardware is used.

This preserves the target logical channel, not an arbitrary second logical
input: the original d5 input is one encoded IC state. The final stabilizer
code, including its static k=2 rank, is exactly the original reference code.
"""
import gen
from ._transported_boundary_escape import make_transported_boundary_escape
from ._fixed_boundary_escape import rectangle,shrink_to_rectangle,_reflow
from ._allocated_boundary_escape import remove_unused_coordinates
from ._escape_stage import make_post_escape_matchable_code,make_hybrid_code_round_chunk
from ._surface_code import make_surface_code_idle_chunk
from ._anchored_graft import _rank


def encoded_qubits(code):
    qs={q:i for i,q in enumerate(sorted(code.data_set,key=lambda q:(q.real,q.imag)))}
    rows={b:[] for b in 'XZ'}
    for tile in code.tiles:
        if tile.data_set:
            rows[tile.basis].append(sum(1<<qs[q] for q in tile.data_set))
    return len(qs)-_rank(rows['X'])-_rank(rows['Z'])


def stabilizer_inputs(code):
    return {t.to_data_pauli_string() for t in code.tiles if t.data_set}|{
        code.get_observable_by_basis(0,'Y').keyed(0)}


def make_restored_d5_boundary_escape(*,dsurface,dcolor=5,origin,allocation,
                                     r_growing=5,r_local=2,r_deform=5,quarter_turns=0):
    if dcolor!=5:
        raise ValueError('this adapter retains the original d5 endpoint')
    e=make_transported_boundary_escape(dsurface=dsurface,dcolor=5,origin=origin,
        allocation=allocation,r_growing=r_growing,r_local=r_local,
        r_deform=r_deform,quarter_turns=quarter_turns,target_parity=0)
    D=dsurface
    right=rectangle((0,D-1,0,D-1),parity=0,logical_u=D-1,logical_v=D-1)
    assert {t.to_data_pauli_string() for t in e.final_code.tiles}=={
        t.to_data_pauli_string() for t in right.tiles}
    chunks=[*e.chunks,_reflow(stabilizer_inputs(e.final_code),stabilizer_inputs(right))]
    target=make_post_escape_matchable_code(dcolor=5,dsurface=D)
    core=rectangle((5,D-1,5,D-1),parity=0,logical_u=D-1,logical_v=D-1)
    chunks.extend(remove_unused_coordinates(ch,allocation) for ch in
                  shrink_to_rectangle(right,core,origin=0j,basis='Y'))
    chunks.append(make_surface_code_idle_chunk(core,'Y')*r_deform)
    removal,_=shrink_to_rectangle(target,core,origin=0j,basis='Y')
    restoration=removal.time_reversed()
    restoration.verify()
    starts={f.key_start for f in restoration.flows if f.start}
    chunks.append(_reflow(stabilizer_inputs(core),starts))
    chunks.append(remove_unused_coordinates(restoration,allocation))
    idle=make_hybrid_code_round_chunk(code=target,obs_basis='Y')
    idle.verify()
    chunks.append(idle*r_deform)
    assert encoded_qubits(target)==2
    e.chunks=chunks
    e.final_code=target
    e.metadata.update(final_encoded_qubits=2,original_d5_endpoint_restored=True,
        exact_original_endpoint_stabilizers=True,
        endpoint_restore_method='inverse physical boundary measurement, then original matchable rounds',
        endpoint_restore_core_width=D-5,endpoint_restore_rounds=r_deform,
        target_parity=0,second_unknown_logical_input_claimed=False)
    assert e.as_winner_branch().required_qubits<=allocation
    return e
