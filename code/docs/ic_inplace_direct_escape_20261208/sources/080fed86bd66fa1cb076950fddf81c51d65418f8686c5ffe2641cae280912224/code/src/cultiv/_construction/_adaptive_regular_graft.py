"""Boundary redesign candidates using Gidney growth and keep/drop/split logic.

Only the six-body interior color-code checks are fixed. Boundary checks and
product preparation bases are solved jointly on the actual hardware. No input
data may be reset. This module does not certify an Escape by construction.
"""
from dataclasses import replace

import gen
from ._anchored_graft import AnchoredGraftCandidate
from ._color_code import make_color_code
from ._positioned_escape import SiteFrame
from ._regular_layout_graft import target_for_hardware, logical_choices, SURFACE_FLAGS
from ._interior_three_boundary import rebuild_pool


def adaptive_base(d,D,origin,allocation,*,reflected=False,logical_sides=(1,1),extent=2):
    initial=make_color_code(d,obs_location='all').with_transformed_coords(SiteFrame(origin))
    target=target_for_hardware(D,reflected)
    logicals=next(pair for x,z,pair in logical_choices(target) if (x,z)==logical_sides)
    # Leave the completed IC data at exactly their existing sites. Existing
    # IC ancillas remain available for local boundary parity measurements.
    local=[t for t in initial.tiles if len(t.data_set)==6]
    data=(target.data_set-initial.measure_set)|initial.data_set
    fixed=list(local);dropped=[]
    near={q+dx+1j*dy for q in initial.used_set
          for dx in range(-extent,extent+1) for dy in range(-extent,extent+1)
          if abs(dx)+abs(dy)<=extent}
    for t in target.tiles:
        if (t.measure_qubit in near or not t.data_set<=data or t.measure_qubit in data
                or any(t.basis!=a.basis and len(t.data_set&a.data_set)%2 for a in local)):
            dropped.append(t)
        else:
            fixed.append(t.with_edits(flags={f'basis={t.basis}',
                'cycle=shingle' if len(t.data_set)==4 else 'cycle=shingle-boundary'}))
    code=gen.StabilizerCode(stabilizers=fixed,logicals=[logicals]);code.verify()
    base=AnchoredGraftCandidate(target,initial,code,tuple(sorted(data,key=lambda q:(q.real,q.imag))),
        [],[],SiteFrame(origin),tuple(dropped),d,D)
    assert set(base.data)|base.fixed.used_set <= allocation
    base=rebuild_pool(base)
    return replace(base,pool=[t for t in base.pool if set(t.ancillas)<=allocation and len(t.data)>=2],added=[])


def ablation_pool(first,colors,allocation):
    """Drop red-X and green-Z checks, allow physical two-body splitting.

    All resulting measurements commute with the prescribed output X and Z.
    Logical degree, signed flow and fault tolerance are separate audits.
    """
    from ._anchored_graft import SeamCheck
    fixed=[];kept=[]
    for t in first.fixed.tiles:
        if t.flags & SURFACE_FLAGS:
            fixed.append(t)
        elif t.data_set and colors.get((t.basis,t.data_set))!=('r' if t.basis=='X' else 'g'):
            # Retain an actual local parity check; one/two ancilla schedules
            # are generated below, avoiding partially deleted Bell partners.
            pass
    base=replace(first,fixed=gen.StabilizerCode(stabilizers=fixed,logicals=first.fixed.logicals),added=[])
    base=rebuild_pool(base)
    physical={(t.basis,t.data):t for t in [*first.pool,*base.pool] if set(t.ancillas)<=allocation}
    for b,qs in first.all_checks:
        if colors.get((b,frozenset(qs)))==('r' if b=='X' else 'g'):continue
        if any(t.basis==b and t.data_set==qs for t in fixed):continue
        if (b,frozenset(qs)) in physical:kept.append(physical[b,frozenset(qs)])
    pool={(t.basis,t.data):t for t in kept}
    for t in physical.values():
        if len(t.data)==2:pool.setdefault((t.basis,t.data),t)
    # Revalidate all available checks against the remaining far-field checks.
    allowed=[t for t in pool.values() if not any(a.basis!=t.basis and len(a.data_set&t.data)%2 for a in fixed)]
    return replace(base,pool=allowed),[(t.basis,t.data) for t in kept]
