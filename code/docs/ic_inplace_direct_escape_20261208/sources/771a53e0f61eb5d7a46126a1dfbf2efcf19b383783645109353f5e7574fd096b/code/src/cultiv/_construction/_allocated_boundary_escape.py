"""Gidney Escape followed by growth measured inside a fixed allocation.

Only unavailable surface-boundary measurement ancillas are replaced, using
an available nearest-neighbor ancilla and sequential reuse. No data qubit,
stabilizer, or logical is dropped to fit the hardware. The resulting circuits
require complete channel/fault audits and have additional measurement cost.
"""
from dataclasses import replace
import gen
import stim
from ._anchored_graft import AnchoredGraftCandidate,SeamCheck
from ._direct_graft import make_direct_graft_round
from ._fixed_boundary_escape import (
    uv,rectangle,shrink_to_rectangle,grow_rectangle,_reference_at_site,FixedBoundaryEscape)
from ._positioned_escape import SiteFrame


def allocated_surface_round(code,allocation,basis='Y'):
    fixed=[];added=[]
    for t in code.tiles:
        if t.measure_qubit in allocation:
            fixed.append(t.with_edits(flags={f'basis={t.basis}',
                'cycle=shingle' if len(t.data_set)==4 else 'cycle=shingle-boundary'}))
        else:
            possible=sorted([a for a in allocation-code.data_set if all(abs(a-q)==1 for q in t.data_set)],
                            key=lambda q:(q.real,q.imag))
            if not possible:raise ValueError('no allocated local ancilla for surface boundary check')
            added.append(SeamCheck(t.basis,t.data_set,(possible[0],)))
    candidate=AnchoredGraftCandidate(code,code,gen.StabilizerCode(stabilizers=fixed,logicals=code.logicals),
        tuple(sorted(code.data_set,key=lambda q:(q.real,q.imag))),added,[],SiteFrame(),(),3,0)
    raw=make_direct_graft_round(candidate)
    flows=[]
    for t in code.tiles:flows.extend([t.to_prepare_flow('auto'),t.to_measure_flow('auto')])
    flows.extend(code.auto_obs_passthrough_flows(obs_basis=basis))
    result=gen.Chunk(circuit=raw.circuit,q2i=raw.q2i,flows=flows);result.verify()
    assert set(result.q2i)<=allocation
    return result


def remove_unused_coordinates(chunk,allocation):
    """Remove declaration-only old ancillas; reject any real use outside A."""
    if not isinstance(chunk,gen.Chunk):return chunk
    outside={i for q,i in chunk.q2i.items() if q not in allocation}
    q2i={q:i for i,q in enumerate(sorted(set(chunk.q2i)&allocation,key=lambda q:(q.real,q.imag)))}
    remap={old:q2i[q] for q,old in chunk.q2i.items() if q in q2i}
    from ._integration import _reindex_target
    circuit=stim.Circuit()
    for op in chunk.circuit.flattened():
        if op.name=='QUBIT_COORDS' and any(t.value in outside for t in op.targets_copy()):continue
        assert not any(t.is_qubit_target and t.value in outside for t in op.targets_copy())
        circuit.append(op.name,[_reindex_target(t,remap) for t in op.targets_copy()],op.gate_args_copy())
    # Reindex retained declarations and gates together; no physical operation
    # or hidden idle is permitted on a removed declaration-only qubit.
    result=chunk.with_edits(circuit=circuit,q2i=q2i)
    result.verify()
    return result


def make_allocated_boundary_escape(*,dsurface,dcolor,origin,allocation,r_growing=None,r_local=2,r_deform=None,quarter_turns=0):
    if quarter_turns!=0:raise ValueError('use canonical frozen site; do not change its IC orientation')
    r_growing=dcolor if r_growing is None else r_growing
    r_deform=dcolor if r_deform is None else r_deform
    u0,v0=uv(origin)
    if not u0.is_integer() or not v0.is_integer():raise ValueError('site requires a separate data-lattice transition')
    u0,v0=int(u0),int(v0)
    L=min(dsurface-u0,dsurface-v0)
    if min(u0,v0)<0 or L<2*dcolor:raise ValueError('insufficient inward intermediate space')
    ref=_reference_at_site(dcolor,L,r_growing,r_local,origin)
    if not ref.required_qubits<=allocation:raise ValueError('original local Gidney graft itself exceeds allocation')
    bounds=(u0+dcolor,u0+L-1,v0+dcolor,v0+L-1)
    lu,lv=bounds[1],bounds[3];parity=(u0+v0)%2
    core=rectangle(bounds,parity=parity,logical_u=lu,logical_v=lv)
    chunks=[*ref.ic_chunks,*ref.escape_chunks,
        *[remove_unused_coordinates(ch,allocation) for ch in shrink_to_rectangle(ref.final_code,core,origin=origin,basis='Y')],
        allocated_surface_round(core,allocation)*r_deform]
    current=core;stages=[]
    for axis,value,prep in [(0,0,'Z'),(1,dsurface-1,'Z'),(2,0,'X'),(3,dsurface-1,'X')]:
        if bounds[axis]==value:continue
        changed=list(bounds);changed[axis]=value;changed=tuple(changed)
        nxt=rectangle(changed,parity=parity,logical_u=lu,logical_v=lv)
        if not nxt.data_set<=allocation:raise ValueError('grown data outside allocation')
        chunks.extend(remove_unused_coordinates(ch,allocation) for ch in grow_rectangle(current,nxt,preparation=prep,basis='Y'))
        chunks.append(allocated_surface_round(nxt,allocation)*r_deform)
        stages.append(dict(bounds=changed,preparation=prep,rounds=r_deform))
        current=nxt;bounds=changed
    return FixedBoundaryEscape(chunks=chunks,reference=ref,core=core,final_code=current,
        metadata=dict(dcolor=dcolor,dsurface=dsurface,origin=[origin.real,origin.imag],
            intermediate_size=L,core_width=L-dcolor,common_target_moved=False,
            original_graft_and_ablation_unchanged=True,boundary_growth_stages=stages,
            measurement_ancillas_reassigned_within_hardware=True,final_encoded_qubits=1,
            simulation_basis='Clifford Y proxy',experimental=True))
