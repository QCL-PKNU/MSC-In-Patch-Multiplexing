"""New graphlike ablation target in the SAME full-D data domain.

This is not Gidney's original local tile recipe. It follows the code-deformation
principle: replace the color/hybrid checks by commuting surface-type checks,
retaining both physical target logical representatives and all IC data sites.
Only full physical channel and fault audits can approve this construction.
"""
import random
import gen
from ._inplace_encoded_site import code_rank,subdivide_exterior_edge,_tile_identity


def surface_ablation_target(graft,*,seed=0):
    target=graft.target;data=graft.grown.data_set;rng=random.Random(seed)
    removed=target.data_set-data
    assert not any(set(p.keys())&removed for pair in target.logicals for p in pair)
    tiles=[t.with_edits(flags=t.flags|{f'inplace_outer_id={i}'}) for i,t in enumerate(target.tiles)]
    for q in sorted(removed,key=lambda z:(z.real,z.imag)):
        basis=rng.choice('XZ');anti=[t for t in tiles if t.basis!=basis and q in t.data_set]
        pivot=min(anti,key=lambda t:len(t.data_set)) if anti else None
        out=[]
        for t in tiles:
            if t is pivot:continue
            qs=set(t.data_set)
            if q in qs:
                if t.basis==basis:qs.remove(q)
                else:qs.symmetric_difference_update(pivot.data_set)
                t=t.with_edits(data_qubits=qs,flags=t.flags|{'inplace_modified'})
            if qs:out.append(t)
        tiles=out
    code=gen.StabilizerCode(stabilizers=tiles,logicals=graft.grown.logicals);code.verify()
    for i,extra in enumerate(sorted(data-code.data_set,key=lambda z:(z.real,z.imag))):
        choices=[]
        protected=set().union(*(set(p.keys()) for pair in code.logicals for p in pair))
        for parent in code.data_set-protected:
            for b in 'XZ':
                opposite='Z' if b=='X' else 'X'
                ids=[_tile_identity(t) for t in code.tiles if t.basis==opposite and parent in t.data_set]
                if ids:choices.append((abs(parent-extra),rng.random(),parent,b,ids[0]))
        _,_,parent,b,identity=min(choices)
        code=subdivide_exterior_edge(code,parent,extra,b,-1000-i,extra,identity)
    assert code.data_set==data
    assert code.logicals==graft.grown.logicals
    assert code_rank(code)['k']==1
    assert all(sum(t.basis==b and q in t.data_set for t in code.tiles)<=2 for q in data for b in 'XZ')
    return code


def pad_shared_data_domain(graft,allocation,D,limit=100):
    from dataclasses import replace
    from ._inplace_encoded_site import exact_graphlike_target_distance
    g=replace(graft,padding=list(graft.padding))
    for _ in range(limit):
        distances={b:exact_graphlike_target_distance(g.final,b) for b in 'XZ'}
        short=[b for b in 'XZ' if distances[b]['distance']<D]
        if not short:return g,distances
        b=min(short,key=lambda b:(distances[b]['distance'],b));opposite='Z' if b=='X' else 'X'
        choices=[]
        for parent in map(lambda p:complex(*p),distances[b]['witness_xy']):
            if parent in g.initial.data_set or any(parent in block for block in g.preparation_blocks):continue
            ids=[[ _tile_identity(t) for t in c.tiles if t.basis==opposite and parent in t.data_set] for c in (g.grown,g.final)]
            if not all(ids) or any(None in v for v in ids):continue
            if len(ids[0])>2:continue
            for delta in (1,-1,1j,-1j):
                extra=parent+delta;u,v=(extra.real-extra.imag)/2,(extra.real+extra.imag)/2
                if extra not in allocation-g.grown.data_set-g.reserved_ancillas:continue
                if not(0<=u<=D-1 and 0<=v<=D-1):continue
                choices.append((min(abs(parent-q) for q in g.initial.data_set),parent.real,parent.imag,extra.real,extra.imag,parent,extra,ids))
        if not choices:raise ValueError('no in-domain spare site to lengthen the final logical')
        *_,parent,extra,ids=min(choices)
        index=len(g.padding)
        grown=subdivide_exterior_edge(g.grown,parent,extra,b,index,extra,ids[0][0])
        final=subdivide_exterior_edge(g.final,parent,extra,b,index,extra,ids[1][0])
        assert grown.logicals==final.logicals
        g=replace(g,grown=grown,final=final,padding=g.padding+[dict(parent_xy=[parent.real,parent.imag],extra_xy=[extra.real,extra.imag],lengthened_error_basis=b)])
    raise ValueError('padding budget exhausted')


def route_changed_checks_generically(code):
    from ._regular_layout_graft import SURFACE_FLAGS
    tiles=[]
    for i,t in enumerate(code.tiles):
        if _tile_identity(t) is None or 'inplace_modified' in t.flags:
            t=t.with_edits(flags={f'basis={t.basis}','inplace_modified',f'inplace_outer_id={i}'})
        elif _tile_identity(t) is None:t=t.with_edits(flags=t.flags|{f'inplace_outer_id={i}'})
        tiles.append(t)
    return gen.StabilizerCode(stabilizers=tiles,logicals=code.logicals)


def padding_resource_prefix(graft,q2i):
    """Encode only fresh exterior resources for the static edge subdivisions.

    For an X-edge subdivision prepare the new qubit in Z and apply CX(parent,
    extra); for a Z-edge subdivision prepare it in X and apply CX(extra,parent).
    These are nearest-neighbor CNOTs on NEW exterior data only. The IC data
    are never touched by this resource preparation.
    """
    builder=gen.Builder.for_qubits(q2i)
    assert builder.q2i==q2i
    for step in graft.padding:
        if step.get('kind')=='prepared_repetition':continue
        parent=complex(*step['parent_xy']);extra=complex(*step['extra_xy'])
        assert parent not in graft.initial.data_set and extra not in graft.initial.data_set
        assert abs(parent-extra)==1
        pair=(parent,extra) if step['lengthened_error_basis']=='X' else (extra,parent)
        builder.append('CX',[pair]);builder.append('TICK')
    return gen.Chunk(circuit=builder.circuit,q2i=builder.q2i,flows=[])
