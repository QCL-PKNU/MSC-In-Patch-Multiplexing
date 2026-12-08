"""Physical core reflection after Gidney Escape, with an original d5 endpoint.

Every transport hop is RZ(destination), CX(source,destination), MX(source).
Live encoded data never interact with one another during routing. Independent
hops are scheduled together, preserving the order at each physical qubit.
"""
from collections import deque
import math
import gen
from ._fixed_boundary_escape import (
    _reference_at_site,rectangle,shrink_to_rectangle,grow_rectangle,_reflow,uv,FixedBoundaryEscape)
from ._transported_boundary_escape import teleport_surface_step
from ._allocated_boundary_escape import remove_unused_coordinates
from ._surface_code import make_surface_code_idle_chunk
from ._escape_stage import make_post_escape_matchable_code,make_hybrid_code_round_chunk
from ._restored_d5_boundary_escape import encoded_qubits,stabilizer_inputs


def route_code_isometry(code,transform,allocation):
    order=lambda q:(q.real,q.imag)
    tokens=sorted(code.data_set,key=order)
    goals={q:transform(q) for q in tokens}
    assert len(set(goals.values()))==len(tokens)
    assert set(goals.values())<=allocation
    positions={q:q for q in tokens};moves=[];parked=set()
    forbidden=set(tokens)|set(goals.values())
    # A parked state inside a future dense core could be enclosed when its
    # neighbors are refilled. Reserve the entire two core rectangles, including
    # their interstitial ancilla sites, during evacuation.
    for support in (tokens,list(goals.values())):
        coords=[uv(q) for q in support]
        lo=[min(p[k] for p in coords)-.5 for k in (0,1)]
        hi=[max(p[k] for p in coords)+.5 for k in (0,1)]
        forbidden.update(q for q in allocation if all(lo[k]<=uv(q)[k]<=hi[k] for k in (0,1)))

    def path(start,blocked,goal):
        prev={start:None};queue=deque([start])
        while queue:
            q=queue.popleft()
            if goal(q):
                result=[]
                while q is not None:result.append(q);q=prev[q]
                return result[::-1]
            for delta in (1,1j,-1,-1j):
                p=q+delta
                if p in allocation and p not in blocked and p not in prev:
                    prev[p]=q;queue.append(p)
        return None

    def execute(token,route):
        assert route[0]==positions[token]
        occupied=set(positions.values())-{positions[token]}
        assert not occupied & set(route[1:])
        moves.extend(zip(route,route[1:]))
        positions[token]=route[-1]

    # Evacuate a dense core from its boundary first. Parking stays sparse and
    # outside both code supports, keeping paths for the later refill open.
    remaining=set(tokens)
    while remaining:
        options=[]
        for token in sorted(remaining,key=order):
            start=positions[token];blocked=set(positions.values())-{start}
            route=path(start,blocked,lambda q:q not in forbidden and
                all(abs(q.real-p.real)+abs(q.imag-p.imag)>=3 for p in parked))
            if route:options.append((len(route),order(token),token,route))
        if not options:raise ValueError('no sparse parking route inside hardware')
        _,_,token,route=min(options)
        execute(token,route);parked.add(route[-1]);remaining.remove(token)

    guv=[uv(q) for q in goals.values()]
    lo=[min(p[k] for p in guv) for k in (0,1)]
    hi=[max(p[k] for p in guv) for k in (0,1)]
    def depth(q):
        a,b=uv(q);return min(a-lo[0],hi[0]-a,b-lo[1],hi[1]-b)
    remaining=set(tokens)
    while remaining:
        chosen=None
        for token in sorted(remaining,key=lambda t:(-depth(goals[t]),order(goals[t]))):
            start=positions[token]
            route=path(start,set(positions.values())-{start},lambda q:q==goals[token])
            if route:chosen=(token,route);break
        if chosen is None:raise ValueError('no refill route inside hardware')
        token,route=chosen;execute(token,route);remaining.remove(token)
    assert positions==goals

    # Only reorder hops on disjoint physical qubits. This preserves occupancy
    # and causal measurement order while avoiding unnecessary serial idles.
    last={};layers=[]
    for a,b in moves:
        layer=max(last.get(a,-1),last.get(b,-1))+1
        while len(layers)<=layer:layers.append([])
        layers[layer].append((a,b));last[a]=last[b]=layer
    used={q for move in moves for q in move}|code.data_set
    builder=gen.Builder.for_qubits(used)
    for layer_index,layer in enumerate(layers):
        assert len({q for pair in layer for q in pair})==2*len(layer)
        builder.append('R',[b for a,b in layer]);builder.append('TICK')
        builder.append('CX',layer);builder.append('TICK')
        builder.append('MX',[a for a,b in layer],measure_key_func=lambda q:(layer_index,q));builder.append('TICK')
    nxt=code.with_transformed_coords(transform)
    flows=[gen.Flow(start=t.to_data_pauli_string(),
        end=t.to_data_pauli_string().with_transformed_coords(transform),
        measurement_indices='auto',center=transform(t.measure_qubit),flags=t.flags,sign=False)
        for t in code.tiles if t.data_set]
    flows.append(gen.Flow(start=code.get_observable_by_basis(0,'Y'),
        end=nxt.get_observable_by_basis(0,'Y'),measurement_indices='auto',obs_key=0,sign=False))
    chunk=gen.Chunk(circuit=builder.circuit,q2i=builder.q2i,flows=flows);chunk.verify()
    for basis in 'XZ':
        gen.Chunk(circuit=builder.circuit,q2i=builder.q2i,flows=[gen.Flow(
            start=code.get_observable_by_basis(0,basis),end=nxt.get_observable_by_basis(0,basis),
            measurement_indices='auto',obs_key=0,sign=False)]).verify()
    return nxt,chunk,dict(hops=len(moves),parallel_layers=len(layers),
                          transported_data_qubits=len(tokens),physical_qubits_used=len(used),
                          live_data_never_interact=True,all_hops_nearest_neighbor=True)


def make_routed_d5_boundary_escape(*,dsurface,origin,allocation,r_growing=5,r_local=2,r_deform=5):
    D=dsurface;o=origin;u0,v0=uv(o)
    integer=u0.is_integer() and v0.is_integer()
    paths=[(),(1,1j),(1,-1j),(-1,1j),(-1,-1j)] if integer else [(1,),(-1,),(1j,),(-1j,)]
    selected=None
    for L in range(math.floor(min(D-u0,D-v0)),9,-1):
        ref=_reference_at_site(5,L,r_growing,r_local,o)
        if not ref.required_qubits<=allocation:continue
        small=rectangle((L-5,L-1,L-5,L-1),parity=0,logical_u=L-1,logical_v=L-1).with_transformed_coords(lambda q:q+o)
        if not small.used_set<=allocation:continue
        for steps in paths:
            shift=sum(steps,0j);su,sv=uv(shift);a,b=u0+su,v0+sv
            if not a.is_integer() or not b.is_integer() or (a+b)%2:continue
            bounds=(int(a)+L-5,int(a)+L-1,int(b)+L-5,int(b)+L-1)
            if min(bounds[0],bounds[2])<0 or max(bounds[1],bounds[3])>=D:continue
            moving=small;transfer=[]
            try:
                for delta in steps:
                    moving,ch=teleport_surface_step(moving,delta,allocation)
                    if not moving.used_set<=allocation:raise ValueError('alignment ancilla outside allocation')
                    transfer.extend([ch,make_surface_code_idle_chunk(moving,'Y')*r_deform])
            except ValueError:continue
            if not {q.conjugate() for q in moving.used_set}<=allocation:continue
            selected=(ref,small,moving,transfer,steps,bounds,L);break
        if selected is not None:break
    if selected is None:raise ValueError('no contained original d5 graft and width-5 routing core')
    ref,small,current,transfer,steps,bounds,L=selected
    chunks=[*ref.ic_chunks,*ref.escape_chunks,
        *[remove_unused_coordinates(ch,allocation) for ch in shrink_to_rectangle(ref.final_code,small,origin=o,basis='Y')],
        make_surface_code_idle_chunk(small,'Y')*r_deform,*transfer]
    reflected,routing,route_info=route_code_isometry(current,lambda q:q.conjugate(),allocation)
    chunks.extend([routing,make_surface_code_idle_chunk(reflected,'Y')*r_deform])
    # Construct the remaining code deformation in the native frame, then
    # reflect its physical operations. The output is the exact reflected
    # original d5 code; the caller's site reflection restores the common frame.
    native_allocation=frozenset(q.conjugate() for q in allocation)
    tail=[];lu,lv=bounds[1],bounds[3];stages=[]
    for axis,value,prep in [(0,0,'Z'),(1,D-1,'Z'),(2,0,'X'),(3,D-1,'X')]:
        if bounds[axis]==value:continue
        changed=list(bounds);changed[axis]=value;changed=tuple(changed)
        nxt=rectangle(changed,parity=0,logical_u=lu,logical_v=lv)
        tail.extend(grow_rectangle(current,nxt,preparation=prep,basis='Y'))
        tail.append(make_surface_code_idle_chunk(nxt,'Y')*r_deform)
        stages.append(dict(bounds=changed,preparation=prep,rounds=r_deform))
        current=nxt;bounds=changed
    right=rectangle((0,D-1,0,D-1),parity=0,logical_u=D-1,logical_v=D-1)
    tail.append(_reflow(stabilizer_inputs(current),stabilizer_inputs(right)))
    target=make_post_escape_matchable_code(dcolor=5,dsurface=D)
    endpoint_core=rectangle((5,D-1,5,D-1),parity=0,logical_u=D-1,logical_v=D-1)
    tail.extend(shrink_to_rectangle(right,endpoint_core,origin=0j,basis='Y'))
    tail.append(make_surface_code_idle_chunk(endpoint_core,'Y')*r_deform)
    removal,_=shrink_to_rectangle(target,endpoint_core,origin=0j,basis='Y')
    restore=removal.time_reversed();restore.verify()
    tail.extend([_reflow(stabilizer_inputs(endpoint_core),{f.key_start for f in restore.flows if f.start}),
                 restore,make_hybrid_code_round_chunk(code=target,obs_basis='Y')*r_deform])
    for ch in tail:
        ch=remove_unused_coordinates(ch,native_allocation)
        chunks.append(ch.with_transformed_coords(lambda q:None if q is None else q.conjugate()))
    target=target.with_transformed_coords(lambda q:q.conjugate())
    assert encoded_qubits(target)==2
    result=FixedBoundaryEscape(chunks=chunks,reference=ref,core=small,final_code=target,
        metadata=dict(dcolor=5,dsurface=D,origin=[o.real,o.imag],intermediate_size=L,
            core_width=5,original_graft_and_ablation_unchanged=True,common_target_moved=False,
            final_encoded_qubits=2,original_d5_endpoint_restored=True,endpoint_reflected=True,
            exact_original_endpoint_stabilizers=True,boundary_growth_stages=stages,
            surface_transfer_steps=[[s.real,s.imag] for s in steps],routing=route_info,
            routing_occurs_only_after_original_Gidney_escape=True,
            simulation_basis='Clifford Y proxy',experimental=True))
    assert result.as_winner_branch().required_qubits<=allocation
    return result
