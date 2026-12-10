"""In-place reference escape followed by local surface boundary deformation.

The translated Gidney patch is an INTERMEDIATE code. The final data domain is
the same prescribed square in (u,v) for every winner. No state is moved before
escape, and no artificial MPP is inserted at any internal interface.
This construction is experimental until its physical fault audits pass.
"""
from dataclasses import dataclass
from functools import lru_cache

import gen
from ._positioned_escape import SiteFrame, PositionedEscape, make_positioned_escape, _chunk_qubits
from ._surface_code import make_surface_code_idle_chunk
from ._integration import flow_to_extra_coords


def uv(q):
    return (q.real-q.imag)/2, (q.real+q.imag)/2


@lru_cache(maxsize=32)
def _reference_at_origin(dcolor, distance, r_growing, r_local):
    # Read-only template. The actual site always receives transformed copies.
    return make_positioned_escape(dcolor=dcolor,dsurface=distance,frame=SiteFrame(),
        r_growing=r_growing,r_end=r_local)


def _reference_at_site(dcolor, distance, r_growing, r_local, origin):
    template=_reference_at_origin(dcolor,distance,r_growing,r_local)
    frame=SiteFrame(origin=origin)
    def transform(q):return None if q is None else frame(q)
    return PositionedEscape(frame=frame,
        ic_chunks=[c.with_transformed_coords(transform) for c in template.ic_chunks],
        escape_chunks=[c.with_transformed_coords(transform) for c in template.escape_chunks],
        hybrid_code=template.hybrid_code.with_transformed_coords(transform),
        final_code=template.final_code.with_transformed_coords(transform),
        required_qubits=frozenset(frame(q) for q in template.required_qubits))


def rectangle(bounds, *, parity, logical_u, logical_v):
    u0,u1,v0,v1=bounds
    tiles=[]
    for u in range(u0-1,u1+1):
        for v in range(v0-1,v1+1):
            basis='Z' if (u+v-parity)%2==0 else 'X'
            if (u<u0 or u>=u1) and basis=='X':continue
            if (v<v0 or v>=v1) and basis=='Z':continue
            data=[complex(a+b,b-a) for a,b in ((u,v),(u+1,v),(u+1,v+1),(u,v+1))
                  if u0<=a<=u1 and v0<=b<=v1]
            if len(data) not in (2,4):continue
            tiles.append(gen.Tile(measure_qubit=complex(u+v+1,v-u),
                data_qubits=data,bases=basis,flags={f'basis={basis}'}))
    x=gen.PauliMap(xs=[complex(logical_u+v,v-logical_u) for v in range(v0,v1+1)])
    z=gen.PauliMap(zs=[complex(u+logical_v,logical_v-u) for u in range(u0,u1+1)])
    result=gen.StabilizerCode(stabilizers=tiles,logicals=[(x,z)])
    result.verify()
    return result


def _reflow(inputs, outputs):
    inputs=set(inputs);outputs=set(outputs)
    r=gen.ChunkReflow.from_auto_rewrite(inputs=inputs,
        out2in={p:([p] if p in inputs else 'auto') for p in outputs})
    used={p for factors in r.out2in.values() for p in factors}
    return gen.ChunkReflow(out2in=r.out2in,discard_in=inputs-used)


def shrink_to_rectangle(prev, next_code, *, origin, basis):
    """Measure the removed region, retaining every compatible old check."""
    lost=prev.data_set-next_code.data_set
    assert next_code.data_set<=prev.data_set
    measured={q:('Z' if (q-origin).imag>=0 else 'X') for q in lost}
    builder=gen.Builder.for_qubits(prev.used_set|next_code.used_set)
    for b in 'XZ':builder.append('M'+b,[q for q,v in measured.items() if v==b])
    flows=[];discard=[]
    for t in prev.tiles:
        p=t.to_data_pauli_string()
        if not p:continue
        if any(measured.get(q,b)!=b for q,b in p.items()):
            discard.append(p);continue
        end=gen.PauliMap({q:b for q,b in p.items() if q not in lost})
        flows.append(gen.Flow(start=p,end=end,measurement_indices=builder.lookup_recs(p.keys()&lost),
            center=t.measure_qubit,flags=t.flags,sign=False))
    start=prev.get_observable_by_basis(0,basis)
    end=next_code.get_observable_by_basis(0,basis)
    if gen.PauliMap({q:b for q,b in start.items() if q not in lost})!=end:
        raise ValueError('shrink requires the retained logical representative')
    flows.append(gen.Flow(start=start,end=end,measurement_indices=builder.lookup_recs(start.keys()&lost),
        obs_key=0,sign=False))
    chunk=gen.Chunk(builder.circuit,q2i=builder.q2i,flows=flows,discarded_inputs=discard)
    chunk.verify()
    outputs={f.key_end for f in chunk.flows if f.end}
    desired={t.to_data_pauli_string() for t in next_code.tiles}
    desired.add(next_code.get_observable_by_basis(0,basis).keyed(0))
    return [chunk,_reflow(outputs,desired)]


def grow_rectangle(prev, next_code, *, preparation, basis):
    gained=next_code.data_set-prev.data_set
    assert prev.data_set<=next_code.data_set
    builder=gen.Builder.for_qubits(prev.used_set|next_code.used_set)
    builder.append('R'+preparation,gained)
    flows=[];discard_out=[]
    for t in next_code.tiles:
        p=t.to_data_pauli_string()
        if t.basis!=preparation and p.keys()&gained:
            discard_out.append(p);continue
        start=gen.PauliMap({q:b for q,b in p.items() if q not in gained})
        flows.append(gen.Flow(start=start,end=p,measurement_indices=[],
            center=t.measure_qubit,flags=t.flags,sign=False))
    end=next_code.get_observable_by_basis(0,basis)
    if any(b!=preparation for q,b in end.items() if q in gained):
        raise ValueError('logical representative crosses an incompatible reset')
    start=gen.PauliMap({q:b for q,b in end.items() if q not in gained})
    flows.append(gen.Flow(start=start,end=end,measurement_indices=[],obs_key=0,sign=False))
    chunk=gen.Chunk(builder.circuit,q2i=builder.q2i,flows=flows,discarded_outputs=discard_out)
    chunk.verify()
    inputs={t.to_data_pauli_string() for t in prev.tiles}
    inputs.add(prev.get_observable_by_basis(0,basis).keyed(0))
    desired={f.key_start for f in chunk.flows if f.start}
    return [_reflow(inputs,desired),chunk]


@dataclass
class FixedBoundaryEscape:
    chunks: list
    reference: object
    core: gen.StabilizerCode
    final_code: gen.StabilizerCode
    metadata: dict

    def circuit(self):
        return gen.compile_chunks_into_circuit(self.chunks,add_mpp_boundaries=True,
            flow_to_extra_coords_func=flow_to_extra_coords)

    def as_winner_branch(self):
        """Reuse the physical prefix/suffix executor, with this fixed endpoint."""
        n=len(self.reference.ic_chunks)
        return PositionedEscape(frame=self.reference.frame,
            ic_chunks=self.chunks[:n],escape_chunks=self.chunks[n:],
            hybrid_code=self.reference.hybrid_code,final_code=self.final_code,
            required_qubits=_chunk_qubits(self.chunks))


def choose_inward_turn(*, dsurface, dcolor, origin):
    """Maximize the available intermediate square without moving the IC."""
    u,v=uv(origin)
    if not u.is_integer() or not v.is_integer() or not (0<=u<dsurface and 0<=v<dsurface):
        raise ValueError('IC origin must be a data-lattice point in the fixed domain')
    center=dsurface-1
    options=[]
    for turn in range(4):
        a,b=uv(center+(origin-center)/(1j**turn))
        options.append((min(dsurface-a,dsurface-b),-turn))
    size,negative_turn=max(options)
    if size<2*dcolor:raise ValueError('insufficient intermediate space for every orientation')
    return -negative_turn


def make_fixed_boundary_escape(*, dsurface=15, dcolor=3, origin=8+0j,
                               r_growing=None, r_local=None, r_deform=None, basis='Y',
                               quarter_turns=None):
    """A fixed-outcome winner branch, not an adaptive multiplexing sampler.

    Initially support inward-facing, integer (u,v) sites with space for a
    reference intermediate patch. The explicit fit guard is not a claim that
    other sites are impossible. Gidney IC uses the Clifford Y proxy.
    """
    if quarter_turns is None:
        quarter_turns=choose_inward_turn(dsurface=dsurface,dcolor=dcolor,origin=origin)
    if quarter_turns not in range(4):raise ValueError('quarter_turns must be 0..3')
    if quarter_turns:
        center=dsurface-1
        rotation=1j**quarter_turns
        canonical=(origin-center)/rotation+center
        e=make_fixed_boundary_escape(dsurface=dsurface,dcolor=dcolor,origin=canonical,
            r_growing=r_growing,r_local=r_local,r_deform=r_deform,basis=basis,quarter_turns=0)
        def transform(q):return None if q is None else center+(q-center)*rotation
        e.chunks=[c.with_transformed_coords(transform) for c in e.chunks]
        ref=e.reference
        e.reference=PositionedEscape(frame=SiteFrame(origin=origin,x_axis=rotation),
            ic_chunks=[c.with_transformed_coords(transform) for c in ref.ic_chunks],
            escape_chunks=[c.with_transformed_coords(transform) for c in ref.escape_chunks],
            hybrid_code=ref.hybrid_code.with_transformed_coords(transform),
            final_code=ref.final_code.with_transformed_coords(transform),
            required_qubits=frozenset(transform(q) for q in ref.required_qubits))
        e.core=e.core.with_transformed_coords(transform)
        e.final_code=e.final_code.with_transformed_coords(transform)
        e.metadata.update(origin=[origin.real,origin.imag],quarter_turns=quarter_turns)
        return e
    r_growing=dcolor if r_growing is None else r_growing
    r_local=dcolor if r_local is None else r_local
    r_deform=dcolor if r_deform is None else r_deform
    if min(r_growing,r_local,r_deform)<1:raise ValueError('round counts must be positive')
    u0,v0=uv(origin)
    if not u0.is_integer() or not v0.is_integer():raise ValueError('site must share surface data lattice')
    u0,v0=int(u0),int(v0)
    local_size=min(dsurface-u0,dsurface-v0)
    if min(u0,v0)<0 or local_size<2*dcolor:raise ValueError('insufficient inward intermediate space')
    if basis!='Y':raise ValueError('connected IC is the Y proxy')
    ref=_reference_at_site(dcolor,local_size,r_growing,r_local,origin)
    # Remove the entire non-surface part after the original ablation. The
    # surviving ordinary rectangle never narrows below the IC distance.
    trim=dcolor
    bounds=(u0+trim,u0+local_size-1,v0+trim,v0+local_size-1)
    lu,lv=bounds[1],bounds[3]
    parity=(u0+v0)%2
    core=rectangle(bounds,parity=parity,logical_u=lu,logical_v=lv)
    chunks=[*ref.ic_chunks,*ref.escape_chunks,
            *shrink_to_rectangle(ref.final_code,core,origin=origin,basis=basis),
            make_surface_code_idle_chunk(core,basis)*r_deform]
    current=core
    stages=[]
    for axis,value,prep in [(0,0,'Z'),(1,dsurface-1,'Z'),(2,0,'X'),(3,dsurface-1,'X')]:
        if bounds[axis]==value:continue
        changed=list(bounds);changed[axis]=value;changed=tuple(changed)
        nxt=rectangle(changed,parity=parity,logical_u=lu,logical_v=lv)
        chunks.extend(grow_rectangle(current,nxt,preparation=prep,basis=basis))
        chunks.append(make_surface_code_idle_chunk(nxt,basis)*r_deform)
        stages.append(dict(bounds=changed,preparation=prep,rounds=r_deform))
        current=nxt;bounds=changed
    return FixedBoundaryEscape(chunks=chunks,reference=ref,core=core,final_code=current,
        metadata=dict(dcolor=dcolor,dsurface=dsurface,origin=[origin.real,origin.imag],
            intermediate_size=local_size,core_width=local_size-trim,common_target_moved=False,
            original_graft_and_ablation_unchanged=True,boundary_growth_stages=stages,
            r_growing=r_growing,r_local=r_local,r_deform=r_deform,quarter_turns=0,
            simulation_basis='Clifford Y proxy',experimental=True))
