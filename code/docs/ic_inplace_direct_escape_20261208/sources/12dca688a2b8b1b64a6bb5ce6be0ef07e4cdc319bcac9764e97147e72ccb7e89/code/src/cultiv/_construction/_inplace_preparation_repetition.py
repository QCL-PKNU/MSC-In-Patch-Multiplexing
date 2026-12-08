"""Protect vulnerable exterior X/Z preparations inside the same D hardware.

This is a NEW resource design. It encodes known Pauli eigenstates in repetition
blocks, all present in the FIRST full-D graft. It does not encode, relocate,
reset, or re-prepare the winning IC. No small magic-state patch is escaped.
"""
from dataclasses import replace
from ._anchored_graft import AnchoredGraftCandidate
from ._inplace_encoded_site import subdivide_exterior_edge,_tile_identity,code_rank
from ._inplace_preparation_patterns import compatible_preparation,initial_syndromes_recoverable


def candidate(g):
    return AnchoredGraftCandidate(g.target,g.initial,g.grown,tuple(sorted(g.grown.data_set,key=lambda q:(q.real,q.imag))),[],[],g.frame,(),0,0)


def unsafe_preparations(g,init):
    c=candidate(g)
    return [q for q in init if not compatible_preparation(c,{r:b for r,b in init.items() if r!=q})]


def protect_preparations(graft,initialization,allocation,*,distance,D):
    g=replace(graft,padding=list(graft.padding),preparation_blocks=tuple(graft.preparation_blocks));init=dict(initialization)
    assert compatible_preparation(candidate(g),init)
    assert not initial_syndromes_recoverable(candidate(g),init)
    unsafe=sorted(unsafe_preparations(g,init),key=lambda q:(q.real,q.imag))
    blocks=[]
    for root in unsafe:
        prep=init[root];error_basis='Z' if prep=='X' else 'X';block=[root]
        for _ in range(distance-1):
            choices=[]
            free=allocation-g.grown.data_set-g.reserved_ancillas-set(g.measurement_pair)
            protected=set(g.initial.data_set)|set(unsafe)|set(block)|set().union(*blocks)
            for parent in reversed(block):
                ids=[[_tile_identity(t) for t in code.tiles if t.basis==prep and parent in t.data_set] for code in (g.grown,g.final)]
                if not all(ids) or any(None in v for v in ids):continue
                for extra in free:
                    u,v=(extra.real-extra.imag)/2,(extra.real+extra.imag)/2
                    if not(0<=u<=D-1 and 0<=v<=D-1):continue
                    if abs(extra-root)>6:continue
                    next_protected=protected|{extra}
                    affected={extra}|{extra+delta for delta in (1,-1,1j,-1j) if extra+delta in protected}
                    if any(not any(q+delta in allocation-next_protected for delta in (1,-1,1j,-1j)) for q in affected):continue
                    choices.append((abs(extra-root),abs(extra-parent),extra.real,extra.imag,parent,extra,ids))
            if not choices:raise ValueError(f'no in-domain repetition resource site for {root}, length {len(block)}')
            *_,parent,extra,ids=min(choices,key=lambda c:(*c[:4],c[4].real,c[4].imag))
            index=10000+len(g.padding)
            grown=subdivide_exterior_edge(g.grown,parent,extra,error_basis,index,extra,ids[0][0])
            final=subdivide_exterior_edge(g.final,parent,extra,error_basis,index,extra,ids[1][0])
            assert grown.logicals==final.logicals
            g=replace(g,grown=grown,final=final,padding=g.padding+[dict(kind='prepared_repetition',
                parent_xy=[parent.real,parent.imag],extra_xy=[extra.real,extra.imag],lengthened_error_basis=error_basis,
                preparation_basis=prep,root_xy=[root.real,root.imag])])
            init[extra]=prep;block.append(extra)
        blocks.append(frozenset(block))
    g=replace(g,preparation_blocks=tuple(blocks))
    assert g.grown.data_set<=allocation and code_rank(g.grown)['k']==1
    assert code_rank(g.final)['k']==code_rank(graft.final)['k']
    assert compatible_preparation(candidate(g),init)
    assert not initial_syndromes_recoverable(candidate(g),init)
    remaining=unsafe_preparations(g,init)
    assert not remaining,remaining
    return g,init,dict(original_unsafe=len(unsafe),repetition_distance=distance,added_data=len(init)-len(initialization),
        final_data=len(g.grown.data_set),all_single_preparation_omissions_verified=True,
        blocks=[[[q.real,q.imag] for q in sorted(b,key=lambda q:(q.real,q.imag))] for b in blocks])
