"""Direct graft research on the fixed full-D allocation.

The IC stays at its original coordinates. Only new exterior data are prepared.
Ablation candidates include local keep/drop/shorten/split operations, including
four-body shortened checks that the previous two-body-only pool omitted.
Construction is NOT a fault-tolerance certificate.
"""
from dataclasses import replace
import gen
from ._anchored_graft import SeamCheck
from ._escape_stage import make_post_escape_matchable_code
from ._interior_three_boundary import rebuild_pool
from ._regular_layout_graft import SURFACE_FLAGS
from ._routed_regular_graft_v2 import PathCheck, path_between, add_routed_pool


def split_ablation_pool(first, allocation):
    """Use only unchanged checks or subsets of actual grown checks.

    Preserve the ordinary far-field surface checks exactly. Permit two- and
    four-body pieces (and shorter boundary pieces) of local checks. The solver
    separately enforces commutation, degree <=2, final k, and fixed logicals.
    Each non-star measurement has an explicit nearest-neighbor CNOT path;
    its intermediates are uncomputed, never swapped or reset.
    """
    fixed=[t for t in first.fixed.tiles if t.flags & SURFACE_FLAGS]
    base=replace(first, fixed=gen.StabilizerCode(stabilizers=fixed,logicals=first.fixed.logicals),added=[])
    base=add_routed_pool(rebuild_pool(base), allocation)
    old=[(b,frozenset(qs)) for b,qs in first.all_checks]
    fixed_keys={(t.basis,t.data_set) for t in fixed}
    pool={}
    def valid(b,qs):
        return bool(qs) and any(bb==b and qs<=ss for bb,ss in old)
    for t in [*first.pool,*first.added,*base.pool]:
        if not valid(t.basis,t.data) or (t.basis,t.data) in fixed_keys:continue
        if not set(t.ancillas)<=allocation-set(first.data):continue
        if any(a.basis!=t.basis and len(a.data_set&t.data)%2 for a in fixed):continue
        pool.setdefault((t.basis,t.data),t)
    # Preserve exact reference split/shortening supports where they fit this
    # actual graft; these need not be single/two-adjacent-ancilla stars.
    ref=make_post_escape_matchable_code(dcolor=first.dcolor,dsurface=first.dsurface)
    for tile in ref.tiles:
        if tile.flags&SURFACE_FLAGS:continue
        t=tile.with_transformed_coords(first.frame)
        if not valid(t.basis,t.data_set) or not t.data_set<=set(first.data):continue
        if t.measure_qubit not in allocation-set(first.data):continue
        if any(a.basis!=t.basis and len(a.data_set&t.data_set)%2 for a in fixed):continue
        paths=tuple(path_between(t.measure_qubit,q,allocation) for q in
                    sorted(t.data_set,key=lambda q:(q.real,q.imag)))
        if any(p is None for p in paths):continue
        pool.setdefault((t.basis,t.data_set),PathCheck(t.basis,t.data_set,(t.measure_qubit,),paths))
    return replace(base,pool=list(pool.values()))


def variable_geometry_base(d,D,origin,allocation,*,reflected=False,logical_sides=(1,1),extent=1):
    """Open the seam to the fixed outer boundary and solve its physical roles.

    Previous builders fixed every non-IC site to the surface lattice's data
    parity before constructing a new boundary. Here local data/ancilla choices
    are left free, while IC data and the untouched outer surface stay fixed.
    """
    from itertools import combinations
    from ._anchored_graft import AnchoredGraftCandidate
    from ._color_code import make_color_code
    from ._positioned_escape import SiteFrame
    from ._regular_layout_graft import target_for_hardware,logical_choices
    frame=SiteFrame(origin)
    initial=make_color_code(d,obs_location='all').with_transformed_coords(frame)
    target=target_for_hardware(D,reflected)
    logicals=next(pair for x,z,pair in logical_choices(target) if (x,z)==logical_sides)
    local=[t for t in initial.tiles if len(t.data_set)==6]
    lp=gen.Patch(local)
    uv=lambda q:((q.real-q.imag)/2,(q.real+q.imag)/2)
    us=[uv(q)[0] for q in initial.used_set];vs=[uv(q)[1] for q in initial.used_set]
    def open_seam(q):
        u,v=uv(q)
        return ((u<=max(us)+extent and min(vs)-extent<=v<=max(vs)+extent) or
                (v<=max(vs)+extent and min(us)-extent<=u<=max(us)+extent))
    fixed=list(local);dropped=[]
    for t in target.tiles:
        if (open_seam(t.measure_qubit) or t.measure_qubit in initial.data_set or
                bool(t.data_set & lp.measure_set) or
                any(t.basis!=a.basis and len(t.data_set&a.data_set)%2 for a in local)):
            dropped.append(t)
        else:
            fixed.append(t.with_edits(flags={f'basis={t.basis}',
                'cycle=shingle' if len(t.data_set)==4 else 'cycle=shingle-boundary'}))
    code=gen.StabilizerCode(stabilizers=fixed,logicals=[logicals]);code.verify()
    mandatory=initial.data_set|code.data_set|set().union(*(set(p.keys()) for p in logicals))
    if mandatory & code.measure_set:raise ValueError('fixed data/measurement conflict')
    possible_data=(target.data_set | initial.data_set |
                   {q for q in allocation if open_seam(q) and 0<=uv(q)[0]<=D-1 and 0<=uv(q)[1]<=D-1})-code.measure_set
    assert mandatory<=possible_data<=allocation
    ancillas=allocation-mandatory
    order=lambda q:(q.real,q.imag)
    pool=[]
    forbidden_logicals={b:set(logicals[1 if b=='X' else 0].keys()) for b in 'XZ'}
    known={(t.basis,t.data_set) for t in fixed if t.data_set}
    for a in sorted(ancillas,key=order):
        if not open_seam(a):continue
        groups=[(a,)]+[(a,b) for b in (a+1,a+1j) if b in ancillas]
        for aa in groups:
            near=sorted(({q+delta for q in aa for delta in (1,-1,1j,-1j)}&possible_data)-set(aa),key=order)
            for size in range(1,min(6,len(near))+1):
                for support in combinations(near,size):
                    qs=frozenset(support)
                    for b in 'XZ':
                        if (b,qs) in known or len(qs&forbidden_logicals[b])%2:continue
                        if any(t.basis!=b and len(t.data_set&qs)%2 for t in fixed):continue
                        pool.append(SeamCheck(b,qs,aa))
    base=AnchoredGraftCandidate(target,initial,code,tuple(sorted(possible_data,key=order)),[],pool,
                               frame,tuple(dropped),d,D)
    return base,mandatory,target.data_set|initial.data_set
