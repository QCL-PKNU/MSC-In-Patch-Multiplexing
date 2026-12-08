"""Explicit product preparation candidates, independently checked over GF(2)."""
from ._anchored_graft import _add,_reduce


def compatible_preparation(c,init):
    qi={q:i for i,q in enumerate(c.data)}
    bits=lambda qs:sum(1<<qi[q] for q in qs)
    for b in 'XZ':
        pivots={}
        for bb,qs in c.all_checks:
            if bb==b:_add(bits(qs),pivots)
        for t in c.initial.tiles:
            if t.basis==b:_add(bits(t.data_set),pivots)
        for q,bb in init.items():
            if bb==b:_add(1<<qi[q],pivots)
        difference=set(c.initial.get_observable_by_basis(0,b).keys())^set(c.fixed.get_observable_by_basis(0,b).keys())
        if _reduce(bits(difference),pivots):return False
    return True


def patterns(c):
    new=set(c.data)-c.initial.data_set;seen=set()
    for a,b in [(0,1),(1,0),(1,1),(1,-1),(-1,1),(-1,-1),(-1,0),(0,-1),(1,2),(2,1),(1,-2),(2,-1)]:
      for shift in [0,-1,1,-2,2,-3,3,-4,4,-5,5,-6,6,-8,8,-10,10]:
        init={q:'Z' if a*(q-c.frame.origin).real+b*(q-c.frame.origin).imag<shift else 'X' for q in new}
        sig=frozenset(q for q,v in init.items() if v=='Z')
        if sig in seen:continue
        seen.add(sig)
        yield dict(line=[a,b],shift=shift),init
