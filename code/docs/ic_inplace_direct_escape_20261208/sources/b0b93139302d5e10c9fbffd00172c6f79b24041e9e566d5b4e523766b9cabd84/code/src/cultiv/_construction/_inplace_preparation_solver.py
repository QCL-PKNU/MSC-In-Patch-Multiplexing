"""Fault-aware exterior preparation with the input syndromes fixed first.

The selected IC remains untouched. A partial product preparation is minimized
while retaining every IC syndrome. The remaining choices satisfy both logical
Pauli channels and counterexample-guided single-preparation-error constraints.
Returned designs still need actual signed and circuit-level fault audits.
"""
import sys,time
from ._anchored_graft import _add
from ._inplace_known_preparation_search import quotient_remainder
from ._inplace_preparation_patterns import compatible_preparation,initial_syndromes_recoverable


def solve_preparation(c,reference,*,time_limit=120):
    sys.path.insert(0,'/tmp/ic-capacity-scip-20261126')
    from pyscipopt import Model
    start=time.monotonic();fixed=dict(reference)
    if initial_syndromes_recoverable(c,fixed):return None,dict(status='reference_does_not_preserve_input_syndromes')
    order=sorted(fixed,key=lambda q:(-min(abs(q-r) for r in c.initial.data_set),q.real,q.imag))
    for q in order:
        trial={r:b for r,b in fixed.items() if r!=q}
        if not initial_syndromes_recoverable(c,trial):fixed=trial
    qi={q:i for i,q in enumerate(c.data)};bits=lambda qs:sum(1<<qi[q] for q in qs)
    new=sorted(reference,key=lambda q:(q.real,q.imag));free=[q for q in new if q not in fixed]
    columns={};demands={}
    for b in 'XZ':
        p={}
        for bb,qs in c.all_checks:
            if bb==b:_add(bits(qs),p)
        for t in c.initial.tiles:
            if t.basis==b:_add(bits(t.data_set),p)
        for q,bb in fixed.items():
            if bb==b:_add(1<<qi[q],p)
        columns[b]={q:quotient_remainder(1<<qi[q],p) for q in free}
        diff=set(c.initial.get_observable_by_basis(0,b).keys())^set(c.fixed.get_observable_by_basis(0,b).keys())
        demands[b]=quotient_remainder(bits(diff),p)
    m=Model();m.hideOutput();m.setIntParam('parallel/maxnthreads',1);m.setIntParam('limits/solutions',1)
    flips={q:m.addVar(vtype='B',obj=1) for q in free};constraints=set();rounds=[]
    def add_relation(b,excluded=None):
        key=b,excluded
        if key in constraints:return
        constraints.add(key);rows={}
        for q,v in columns[b].items():
            if not v or q==excluded:continue
            coefficient=m.addVar(vtype='B')
            allowed=1-flips[q] if reference[q]==b else flips[q]
            m.addCons(coefficient<=allowed)
            while v:
                k=(v&-v).bit_length()-1;v&=v-1;rows.setdefault(k,[]).append(coefficient)
        rhs=demands[b]
        for k in set(rows)|{i for i in range(len(qi)) if rhs>>i&1}:
            vs=rows.get(k,[])
            if vs:m.addConsXor(vs,bool(rhs>>k&1))
            elif rhs>>k&1:
                impossible=m.addVar(vtype='B',lb=0,ub=0);m.addCons(impossible==1)
    for b in 'XZ':add_relation(b)
    info=dict(fixed_preparations=[dict(xy=[q.real,q.imag],basis=b) for q,b in fixed.items()],rounds=rounds)
    while time.monotonic()-start<time_limit:
        m.setRealParam('limits/time',max(.01,time_limit-(time.monotonic()-start)))
        m.optimize();sol=m.getBestSol();status=str(m.getStatus())
        if sol is None:return None,dict(**info,status=status,seconds=time.monotonic()-start)
        init=dict(fixed)
        for q in free:init[q]=('Z' if reference[q]=='X' else 'X') if m.getSolVal(sol,flips[q])>.5 else reference[q]
        assert compatible_preparation(c,init) and not initial_syndromes_recoverable(c,init)
        bad=[q for q in new if not compatible_preparation(c,{r:b for r,b in init.items() if r!=q})]
        rounds.append(dict(status=status,unsafe_preparations=len(bad),constraints=len(constraints)))
        if not bad:return init,dict(**info,status=status,seconds=time.monotonic()-start,all_single_preparation_omissions_verified=True)
        if set(bad)&set(fixed):
            return None,dict(**info,status='fixed_local_preparation_not_fault_robust',seconds=time.monotonic()-start)
        m.freeTransform()
        for q in bad:add_relation(init[q],q)
    return None,dict(**info,status='wall_timeout',seconds=time.monotonic()-start)
