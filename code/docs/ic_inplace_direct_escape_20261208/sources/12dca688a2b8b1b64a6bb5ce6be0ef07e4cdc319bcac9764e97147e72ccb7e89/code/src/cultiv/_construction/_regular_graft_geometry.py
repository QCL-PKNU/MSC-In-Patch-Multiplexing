"""Rebuild the folded-code data/ancilla geometry at an actual boundary.

The reference graft determines local data roles, but not fixed boundary
operators. Unavailable reference sites are never allocated. The boundary
operators must then be solved and physically audited from scratch.
"""
from dataclasses import replace

import gen
from ._anchored_graft import AnchoredGraftCandidate
from ._color_code import make_color_code
from ._escape_stage import make_hybrid_color_surface_code, make_post_escape_matchable_code
from ._interior_three_boundary import rebuild_pool
from ._positioned_escape import SiteFrame
from ._regular_layout_graft import target_for_hardware, logical_choices, SURFACE_FLAGS
from ._direct_graft import protect_reference_bulk


def adaptive_base(d,D,origin,allocation,*,reflected=False,logical_sides=(1,1),extent=1):
    frame=SiteFrame(origin)
    initial=make_color_code(d,obs_location='all').with_transformed_coords(frame)
    target=target_for_hardware(D,reflected)
    logicals=next(pair for x,z,pair in logical_choices(target) if (x,z)==logical_sides)
    reference=make_hybrid_color_surface_code(dcolor=d,dsurface=D,obs_location='right')
    lp=gen.Patch([t.with_transformed_coords(frame) for t in reference.tiles if not t.flags & SURFACE_FLAGS])
    final_ref=make_post_escape_matchable_code(dcolor=d,dsurface=D)
    fp=gen.Patch([t.with_transformed_coords(frame) for t in final_ref.tiles if not t.flags & SURFACE_FLAGS])
    reserved=lp.measure_set|fp.measure_set
    assert not reserved & initial.data_set
    data=((target.data_set-reserved)|lp.data_set)&allocation
    assert initial.data_set<=data
    local=[t for t in initial.tiles if len(t.data_set)==6]
    fixed=list(local);dropped=[]
    uv=lambda q:((q.real-q.imag)/2,(q.real+q.imag)/2)
    local_points=lp.used_set&allocation
    us=[uv(q)[0] for q in local_points];vs=[uv(q)[1] for q in local_points]
    def corridor(q):
        u,v=uv(q)
        return ((0<=u<=max(us)+1 and min(vs)-1<=v<=max(vs)+1) or
                (0<=v<=max(vs)+1 and min(us)-1<=u<=max(us)+1))
    for t in target.tiles:
        if (corridor(t.measure_qubit) or t.measure_qubit in lp.used_set or not t.data_set<=data
                or t.measure_qubit in data
                or any(t.basis!=a.basis and len(t.data_set&a.data_set)%2 for a in local)):
            dropped.append(t)
        else:
            fixed.append(t.with_edits(flags={f'basis={t.basis}',
                'cycle=shingle' if len(t.data_set)==4 else 'cycle=shingle-boundary'}))
    code=gen.StabilizerCode(stabilizers=fixed,logicals=[logicals]);code.verify()
    base=AnchoredGraftCandidate(target,initial,code,tuple(sorted(data,key=lambda q:(q.real,q.imag))),
        [],[],frame,tuple(dropped),d,D)
    base=protect_reference_bulk(base)
    assert set(base.data)|base.fixed.used_set <= allocation
    base=rebuild_pool(base)
    return replace(base,pool=[t for t in base.pool if set(t.ancillas)<=allocation and len(t.data)>=2],added=[])
