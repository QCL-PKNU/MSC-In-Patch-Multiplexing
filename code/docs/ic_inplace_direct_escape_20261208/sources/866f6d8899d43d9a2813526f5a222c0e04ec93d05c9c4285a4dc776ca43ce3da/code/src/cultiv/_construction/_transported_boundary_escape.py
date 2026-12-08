"""Keep the IC fixed, then align the escaped surface-code data lattice.

The alignment happens AFTER Gidney grafting/ablation and contraction to a
surface-code core. Each step teleports all core data to adjacent free sites
using RZ, parallel nearest-neighbor CX, and MX. Pauli frames come from the
actual MX records. It does not move or reprepare the selected IC at the join.
"""
import math
import gen
from ._fixed_boundary_escape import (
    uv,rectangle,shrink_to_rectangle,grow_rectangle,_reference_at_site,FixedBoundaryEscape)
from ._surface_code import make_surface_code_idle_chunk
from ._allocated_boundary_escape import remove_unused_coordinates


def teleport_surface_step(code,delta,allocation):
    if abs(delta)!=1:raise ValueError('only one nearest-neighbor step is allowed')
    nxt=code.with_transformed_coords(lambda q:q+delta)
    if code.data_set&nxt.data_set:raise ValueError('transversal transfer needs disjoint data sets')
    if not (code.data_set|nxt.data_set)<=allocation:raise ValueError('transfer data outside hardware')
    builder=gen.Builder.for_qubits(code.data_set|nxt.data_set)
    builder.append('R',nxt.data_set);builder.append('TICK')
    builder.append('CX',[(q,q+delta) for q in sorted(code.data_set,key=lambda q:(q.real,q.imag))])
    builder.append('TICK');builder.append('MX',code.data_set)
    flows=[]
    for t in code.tiles:
        flows.append(gen.Flow(start=t.to_data_pauli_string(),
            end=t.to_data_pauli_string().with_transformed_coords(lambda q:q+delta),
            measurement_indices='auto',center=t.measure_qubit,flags=t.flags,sign=False))
    start=code.get_observable_by_basis(0,'Y');end=nxt.get_observable_by_basis(0,'Y')
    flows.append(gen.Flow(start=start,end=end,measurement_indices='auto',obs_key=0,sign=False))
    chunk=gen.Chunk(circuit=builder.circuit,q2i=builder.q2i,flows=flows);chunk.verify()
    # Independent X and Z certificates establish preservation of an arbitrary
    # input state, not only the sampled Y proxy.
    for basis in 'XZ':
        gen.Chunk(circuit=builder.circuit,q2i=builder.q2i,flows=[gen.Flow(
            start=code.get_observable_by_basis(0,basis),end=nxt.get_observable_by_basis(0,basis),
            measurement_indices='auto',obs_key=0,sign=False)]).verify()
    return nxt,chunk


def make_transported_boundary_escape(*,dsurface,dcolor,origin,allocation,r_growing=None,r_local=2,r_deform=None,quarter_turns=0,target_parity=None):
    if quarter_turns!=0:raise ValueError('canonical IC orientation must remain unchanged')
    r_growing=dcolor if r_growing is None else r_growing
    r_deform=dcolor if r_deform is None else r_deform
    u0,v0=uv(origin)
    integer=u0.is_integer() and v0.is_integer()
    paths=[(),(1,1j),(1,-1j),(-1,1j),(-1,-1j)] if integer else [(1,),(-1,),(1j,),(-1j,)]
    selected=None
    for L in range(math.floor(min(dsurface-u0,dsurface-v0)),2*dcolor-1,-1):
        ref=_reference_at_site(dcolor,L,r_growing,r_local,origin)
        if not ref.required_qubits<=allocation:continue
        native=rectangle((dcolor,L-1,dcolor,L-1),parity=0,logical_u=L-1,logical_v=L-1)
        core=native.with_transformed_coords(lambda q:q+origin)
        for steps in paths:
            shift=sum(steps,0j);su,sv=uv(shift)
            a,b=u0+su,v0+sv
            if not a.is_integer() or not b.is_integer():continue
            a,b=int(a),int(b)
            if target_parity is not None and (a+b)%2!=target_parity:continue
            bounds=(a+dcolor,a+L-1,b+dcolor,b+L-1)
            if min(bounds[0],bounds[2])<0 or max(bounds[1],bounds[3])>=dsurface:continue
            final=rectangle((0,dsurface-1,0,dsurface-1),parity=(a+b)%2,
                            logical_u=bounds[1],logical_v=bounds[3])
            if not final.used_set<=allocation:continue
            moving=core;transfer=[]
            try:
                for delta in steps:
                    moving,ch=teleport_surface_step(moving,delta,allocation)
                    transfer.append(ch)
                    if not moving.used_set<=allocation:raise ValueError('transfer measurement ancillas outside hardware')
                    transfer.append(make_surface_code_idle_chunk(moving,'Y')*r_deform)
            except ValueError:continue
            selected=(ref,core,moving,transfer,steps,bounds,(a+b)%2,L)
            break
        if selected is not None:break
    if selected is None:raise ValueError('no contained Gidney intermediate and surface-lattice alignment found')
    ref,core,current,transfer,steps,bounds,parity,L=selected
    chunks=[*ref.ic_chunks,*ref.escape_chunks,
        *[remove_unused_coordinates(ch,allocation) for ch in shrink_to_rectangle(ref.final_code,core,origin=origin,basis='Y')],
        make_surface_code_idle_chunk(core,'Y')*r_deform,*transfer]
    lu,lv=bounds[1],bounds[3];stages=[]
    for axis,value,prep in [(0,0,'Z'),(1,dsurface-1,'Z'),(2,0,'X'),(3,dsurface-1,'X')]:
        if bounds[axis]==value:continue
        changed=list(bounds);changed[axis]=value;changed=tuple(changed)
        nxt=rectangle(changed,parity=parity,logical_u=lu,logical_v=lv)
        chunks.extend(remove_unused_coordinates(ch,allocation) for ch in grow_rectangle(current,nxt,preparation=prep,basis='Y'))
        chunks.append(make_surface_code_idle_chunk(nxt,'Y')*r_deform)
        stages.append(dict(bounds=changed,preparation=prep,rounds=r_deform))
        current=nxt;bounds=changed
    return FixedBoundaryEscape(chunks=chunks,reference=ref,core=core,final_code=current,
        metadata=dict(dcolor=dcolor,dsurface=dsurface,origin=[origin.real,origin.imag],intermediate_size=L,
            core_width=L-dcolor,common_target_moved=False,original_graft_and_ablation_unchanged=True,
            boundary_growth_stages=stages,surface_transfer_steps=[[s.real,s.imag] for s in steps],
            transfer_occurs_only_after_original_Gidney_escape=True,final_encoded_qubits=1,
            simulation_basis='Clifford Y proxy',experimental=True))
