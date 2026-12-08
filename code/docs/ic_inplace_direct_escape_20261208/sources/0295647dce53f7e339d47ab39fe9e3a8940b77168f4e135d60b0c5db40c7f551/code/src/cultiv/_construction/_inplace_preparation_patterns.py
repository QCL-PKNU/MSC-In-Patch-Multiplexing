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


def solve_fault_detecting_preparation(c,preferred,*,time_limit=90):
    """Require a logical-flow witness even when any one new preparation is omitted.

    Counterexample-guided constraints share actual X/Z assignment variables.
    This is an INITIALIZATION screen, not a gate-level fault certificate.
    All returned assignments and every single-omission relation are checked
    independently over GF(2), then actual noisy circuit tests remain required.
    """
    import sys,time
    sys.path.insert(0,'/tmp/ic-capacity-scip-20261126')
    from pyscipopt import Model
    from ._inplace_known_preparation_search import quotient_remainder
    qi={q:i for i,q in enumerate(c.data)};bits=lambda qs:sum(1<<qi[q] for q in qs)
    new=sorted(set(c.data)-c.initial.data_set,key=lambda q:(q.real,q.imag))
    quotients={};demands={}
    for b in 'XZ':
        p={}
        for bb,qs in c.all_checks:
            if bb==b:_add(bits(qs),p)
        for t in c.initial.tiles:
            if t.basis==b:_add(bits(t.data_set),p)
        quotients[b]={q:quotient_remainder(1<<qi[q],p) for q in new}
        difference=set(c.initial.get_observable_by_basis(0,b).keys())^set(c.fixed.get_observable_by_basis(0,b).keys())
        demands[b]=quotient_remainder(bits(difference),p)
    m=Model();m.hideOutput();m.setIntParam('parallel/maxnthreads',1)
    z={q:m.addVar(vtype='B',obj=-1 if preferred[q]=='Z' else 1) for q in new}
    constrained=set()
    def add_relation(b,excluded):
        key=(b,excluded)
        if key in constrained:return
        constrained.add(key);rows={}
        for q,v in quotients[b].items():
            if q==excluded or not v:continue
            coefficient=m.addVar(vtype='B')
            m.addCons(coefficient<=z[q] if b=='Z' else coefficient+z[q]<=1)
            while v:
                k=(v&-v).bit_length()-1;v&=v-1;rows.setdefault(k,[]).append(coefficient)
        rhs=demands[b]
        for k in set(rows)|{i for i in range(len(qi)) if rhs>>i&1}:
            vs=rows.get(k,[])
            if vs:m.addConsXor(vs,bool(rhs>>k&1))
            elif rhs>>k&1:
                impossible=m.addVar(vtype='B',lb=0,ub=0);m.addCons(impossible==1)
    for b in 'XZ':add_relation(b,None)
    start=time.monotonic();rounds=[]
    while time.monotonic()-start<time_limit:
        m.setRealParam('limits/time',max(.01,time_limit-(time.monotonic()-start)))
        m.optimize();sol=m.getBestSol();status=str(m.getStatus())
        if sol is None:return None,dict(status=status,rounds=rounds,seconds=time.monotonic()-start)
        init={q:'Z' if m.getSolVal(sol,z[q])>.5 else 'X' for q in new}
        assert compatible_preparation(c,init)
        bad=[]
        for q in new:
            reduced={r:b for r,b in init.items() if r!=q}
            if not compatible_preparation(c,reduced):bad.append(q)
        rounds.append(dict(status=status,unsafe_preparations=len(bad),constraints=len(constrained)))
        if not bad:return init,dict(status=status,rounds=rounds,seconds=time.monotonic()-start,single_preparation_omissions_verified=len(new))
        m.freeTransform()
        for q in bad:add_relation(init[q],q)
    return None,dict(status='wall_timeout',rounds=rounds,seconds=time.monotonic()-start)


def initial_syndromes_recoverable(c,init):
    qi={q:i for i,q in enumerate(c.data)};bits=lambda qs:sum(1<<qi[q] for q in qs)
    missing=[]
    for b in 'XZ':
        p={}
        for bb,qs in c.all_checks:
            if bb==b:_add(bits(qs),p)
        for q,bb in init.items():
            if bb==b:_add(1<<qi[q],p)
        missing.extend(str(t.to_data_pauli_string()) for t in c.initial.tiles if t.basis==b and _reduce(bits(t.data_set),p))
    return missing


def solve_syndrome_complete_initialization(c,*,time_limit=30):
    """Find logical-flow AND complete input-syndrome preparation constraints."""
    import sys,time
    sys.path.insert(0,'/tmp/ic-capacity-scip-20261126')
    from pyscipopt import Model
    from ._inplace_known_preparation_search import quotient_remainder
    qi={q:i for i,q in enumerate(c.data)};bits=lambda qs:sum(1<<qi[q] for q in qs)
    new=sorted(set(c.data)-c.initial.data_set,key=lambda q:(q.real,q.imag))
    model=Model();model.hideOutput();model.setIntParam('parallel/maxnthreads',1)
    model.setIntParam('limits/solutions',1)
    z={q:model.addVar(vtype='B') for q in new};counts={}
    for b in 'XZ':
        p={}
        for bb,qs in c.all_checks:
            if bb==b:_add(bits(qs),p)
        columns={q:quotient_remainder(1<<qi[q],p) for q in new}
        demands={quotient_remainder(bits(t.data_set),p) for t in c.initial.tiles if t.basis==b}
        difference=set(c.initial.get_observable_by_basis(0,b).keys())^set(c.fixed.get_observable_by_basis(0,b).keys())
        demands.add(quotient_remainder(bits(difference),p));demands.discard(0)
        counts[b]=len(demands)
        for rhs in demands:
            rows={}
            for q,v in columns.items():
                if not v:continue
                x=model.addVar(vtype='B');model.addCons(x<=z[q] if b=='Z' else x+z[q]<=1)
                while v:
                    k=(v&-v).bit_length()-1;v&=v-1;rows.setdefault(k,[]).append(x)
            for k in set(rows)|{i for i in range(len(qi)) if rhs>>i&1}:
                variables=rows.get(k,[])
                if variables:model.addConsXor(variables,bool(rhs>>k&1))
                elif rhs>>k&1:
                    impossible=model.addVar(vtype='B',lb=0,ub=0);model.addCons(impossible==1)
    model.setRealParam('limits/time',time_limit);start=time.monotonic();model.optimize();sol=model.getBestSol()
    info=dict(status=str(model.getStatus()),nonzero_relations=counts,seconds=time.monotonic()-start)
    if sol is None:return None,info
    init={q:'Z' if model.getSolVal(sol,z[q])>.5 else 'X' for q in new}
    assert compatible_preparation(c,init)
    assert not initial_syndromes_recoverable(c,init)
    info['all_input_syndromes_verified']=True
    return init,info
