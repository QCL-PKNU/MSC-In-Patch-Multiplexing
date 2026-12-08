"""Research: complete a fixed-D surface around the actual Gidney color core.

Projection below is CLASSICAL stabilizer algebra used to design checks. It is
not a circuit acting on the selected IC and does not relocate its state.
No candidate produced here is accepted without physical and fault validation.
"""
from dataclasses import replace
import random
import gen
from ._anchored_graft import _add,_reduce,AnchoredGraftCandidate
from ._color_code import make_color_code
from ._positioned_escape import SiteFrame
from ._escape_stage import make_hybrid_color_surface_code,make_post_escape_matchable_code
from ._regular_layout_graft import target_for_hardware,logical_choices,SURFACE_FLAGS
from ._inplace_encoded_site import code_rank,EncodedSiteGraft


def support_rank(tiles,qs):
    qi={q:i for i,q in enumerate(qs)};p={}
    for t in tiles:_add(sum(1<<qi[q] for q in t.data_set),p)
    return p,qi


def project_checks(tiles,desired,*,seed=0):
    rng=random.Random(seed);tiles=list(tiles);wanted=list(desired)
    if seed:rng.shuffle(wanted)
    for check in wanted:
        anti=[t for t in tiles if t.basis!=check.basis and len(t.data_set&check.data_set)%2]
        if anti:
            pivot=min(anti,key=lambda t:(sum(len(t.data_set^a.data_set) for a in anti if a is not t),rng.random()))
            new=[]
            for t in tiles:
                if t is pivot:continue
                if t in anti:t=t.with_edits(data_qubits=t.data_set^pivot.data_set,flags=t.flags|{'inplace_modified'})
                new.append(t)
            tiles=new+[check]
        else:
            same=[t for t in tiles if t.basis==check.basis]
            qs=set(check.data_set)|set().union(*(t.data_set for t in same))
            p,qi=support_rank(same,qs)
            if _reduce(sum(1<<qi[q] for q in check.data_set),p):tiles.append(check)
    # Retain the physically meaningful desired generators, then complete their
    # span from the projected exterior constraints.
    out=[];p={'X':{},'Z':{}}
    qs=set().union(*(t.data_set for t in tiles));qi={q:i for i,q in enumerate(qs)}
    for t in [*desired,*sorted(tiles,key=lambda t:len(t.data_set))]:
        if t.data_set and _add(sum(1<<qi[q] for q in t.data_set),p[t.basis]):out.append(t)
    return out


def make_projected_graft(d,D,origin,A,*,reflected=False,seed=0,dual_core=False,edge_extended=False,surface_shift=0j,halo=0):
    frame=SiteFrame(origin);target=target_for_hardware(D,reflected)
    initial=make_color_code(d,obs_location='all').with_transformed_coords(frame)
    if surface_shift:
        # A NEW exterior cellulation: reassign only interior surface data
        # coordinates during classical circuit design. No quantum operation
        # translates a state. All four geometric D boundaries stay fixed.
        uv=lambda q:((q.real-q.imag)/2,(q.real+q.imag)/2)
        boundary={q for q in target.data_set if any(v in (0,D-1) for v in uv(q))}
        moving={q for q in target.data_set-boundary if min(abs(q-r) for r in initial.data_set)<=3 and q+surface_shift in A}
        mapping={q:q+surface_shift for q in moving}
        assert len({mapping.get(q,q) for q in target.data_set})==len(target.data_set)
        assert not set(mapping.values())&boundary
        tiles=[]
        for t in target.tiles:
            changed=bool(t.data_set&moving)
            tiles.append(t.with_edits(data_qubits=[mapping.get(q,q) if q is not None else None for q in t.data_qubits],
                flags=t.flags|({'inplace_modified'} if changed else set())))
        target=gen.StabilizerCode(stabilizers=tiles,logicals=target.logicals);target.verify()
        assert target.data_set<=A
    cores=[]
    for factory in (make_hybrid_color_surface_code,make_post_escape_matchable_code):
        c=(factory(dcolor=d,dsurface=D,obs_location='right') if factory is make_hybrid_color_surface_code else factory(dcolor=d,dsurface=D))
        if dual_core:
            from ._regular_graft_phase import css_flip_code
            c=css_flip_code(c)
        selected=[]
        for t in c.tiles:
            tt=t.with_transformed_coords(frame)
            keep=not t.flags&SURFACE_FLAGS
            if halo and tt.data_set:
                keep=keep or bool(tt.data_set&initial.data_set) or min(abs(tt.measure_qubit-q) for q in initial.data_set)<=halo+1
            if keep:selected.append(tt)
        cores.append(selected)
    grown_core,final_core=cores
    allcore=gen.Patch(grown_core+final_core)
    assert allcore.used_set<=A,('unavailable core',allcore.used_set-A)
    assert not allcore.measure_set&allcore.data_set
    logicals=next(pair for _,_,pair in logical_choices(target)
                  if not any(set(p.keys())&allcore.used_set for p in pair))
    target=gen.StabilizerCode(stabilizers=target.tiles,logicals=[logicals])
    # Eliminate unavailable surface data without changing the prescribed far
    # boundary logicals; all new local data are part of the first full-D graft.
    removed=target.data_set&allcore.measure_set
    tiles=list(target.tiles)
    rng=random.Random(seed)
    for q in sorted(removed,key=lambda z:(z.real,z.imag)):
        basis=rng.choice('XZ')
        anti=[t for t in tiles if t.basis!=basis and q in t.data_set]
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
    data=(target.data_set-removed)|allcore.data_set
    if edge_extended:
        from ._inplace_encoded_site import subdivide_exterior_edge,_tile_identity
        tiles=[t.with_edits(flags=t.flags|{f'inplace_outer_id={i}'}) for i,t in enumerate(tiles)]
        exterior=gen.StabilizerCode(stabilizers=tiles,logicals=[logicals]);exterior.verify()
        protected=set().union(*(set(p.keys()) for p in logicals))
        for i,extra in enumerate(sorted(data-exterior.data_set,key=lambda z:(z.real,z.imag))):
            options=[]
            for parent in exterior.data_set-protected:
                for b in 'XZ':
                    opposite='Z' if b=='X' else 'X'
                    ids=[_tile_identity(t) for t in exterior.tiles if t.basis==opposite and parent in t.data_set]
                    if ids:options.append((abs(parent-extra),rng.random(),parent,b,ids[0]))
            _,_,parent,b,identity=min(options)
            exterior=subdivide_exterior_edge(exterior,parent,extra,b,-2000-i,extra,identity)
        assert exterior.logicals==target.logicals
        tiles=list(exterior.tiles)
    else:
        for q in data-target.data_set:
            tiles.append(gen.Tile(bases=rng.choice('XZ'),data_qubits=[q],measure_qubit=q,flags={'inplace_modified'}))
    # Flag all exterior generators for generic physical routing unless they
    # are unmodified standard surface checks. Color core retains its schedule.
    tiles=[t.with_edits(flags=t.flags|{f'inplace_outer_id={i}'}) for i,t in enumerate(tiles)]
    grown=gen.StabilizerCode(stabilizers=project_checks(tiles,grown_core,seed=seed),logicals=[logicals]);grown.verify()
    final=gen.StabilizerCode(stabilizers=project_checks(list(grown.tiles),final_core,seed=seed),logicals=[logicals]);final.verify()
    assert grown.data_set==final.data_set==data
    assert code_rank(grown)['k']==1
    return EncodedSiteGraft(initial,grown,final,target,target,frame,origin,[],{}, {},reserved_ancillas=frozenset(allcore.measure_set))


def reduce_check_incidence(code,limit,*,seed=0,steps=3000):
    """Change only the measured generator basis, preserving its exact span."""
    rng=random.Random(seed);result=[]
    for b in 'XZ':
        tiles=[t for t in code.tiles if t.basis==b and t.data_set]
        sets=[set(t.data_set) for t in tiles]
        degrees={q:sum(q in ss for ss in sets) for q in code.data_set}
        score=lambda dd:sum(max(0,v-limit)*100+v for v in dd.values())
        current=score(degrees);best=current;best_sets=[set(s) for s in sets]
        for step in range(steps):
            if max(degrees.values())<=limit:break
            moves=[]
            active={q for q,v in degrees.items() if v>limit}
            for i,a in enumerate(sets):
                if not a&active:continue
                for j,bb in enumerate(sets):
                    if i==j or not a&bb:continue
                    delta=sum((max(0,degrees[q]+(1 if q not in a else -1)-limit)-max(0,degrees[q]-limit))*100
                              +(1 if q not in a else -1) for q in bb)
                    if delta<=0:moves.append((delta,rng.random(),i,j))
            if not moves:break
            delta,_,i,j=min(moves)
            for q in sets[j]:degrees[q]+=1 if q not in sets[i] else -1
            sets[i]^=sets[j];current+=delta
            if current<best:best=current;best_sets=[set(s) for s in sets]
        for i,(t,s) in enumerate(zip(tiles,best_sets)):
            if s!=set(t.data_set):t=t.with_edits(data_qubits=s,flags={'inplace_modified',f'inplace_outer_id={b}{i}'})
            result.append(t)
    out=gen.StabilizerCode(stabilizers=result,logicals=code.logicals);out.verify()
    for b in 'XZ':
        old=[t for t in code.tiles if t.basis==b]
        new=[t for t in out.tiles if t.basis==b]
        p,qi=support_rank(old,code.data_set)
        assert len(p)==len(support_rank(new,code.data_set)[0])
        assert all(not _reduce(sum(1<<qi[q] for q in t.data_set),p) for t in new)
    return out
