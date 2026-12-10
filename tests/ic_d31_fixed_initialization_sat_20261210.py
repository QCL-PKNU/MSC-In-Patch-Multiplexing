"""Isolated D31 clone with optional fixed product-preparation search guidance.

Cloned from ic_d5_d23_free_initialization_sat_20261209.py. The only new
constraints fix a requested subset of already-permitted new-data X/Z choices.
Every original clause and independent check is retained. Restricted UNSAT is
not unrestricted graft UNSAT, and physical/channel acceptance is unchanged.
"""
import sys
import time
from threading import Timer
from dataclasses import replace
sys.path.insert(0,'/tmp/ic-capacity-sat-20261126')
from pysat.card import CardEnc,EncType
from pysat.formula import IDPool
from pysat.solvers import Solver
from cultiv._construction._anchored_graft import _add,_reduce
from cultiv._construction._direct_graft import ablate_reference_graft


def solve_sat(candidate, *, time_limit=40,max_degree=3,choose_checks=True,
              preserve_all_inputs=True,require_single_logical=False,
              require_final_degree_two=False,final_fixed_candidate=None,min_degree=0,
              required_checks=(),required_anticommutations=(),enforce_input_channel=True,
              preparation_mismatch_cost=.00001,final_extra_checks=(),
              fixed_initialization=None):
    assert choose_checks and preserve_all_inputs and enforce_input_channel
    start=time.monotonic()
    fixed=[(t.basis,t.data_set) for t in candidate.fixed.tiles if t.data_set]
    final_fixed=[]
    pool=list(candidate.pool)
    if require_final_degree_two:
        fc=(ablate_reference_graft(replace(candidate,added=[]))
            if final_fixed_candidate is None else final_fixed_candidate)
        final_fixed=[(t.basis,t.data_set) for t in fc.fixed.tiles if t.data_set]+list(final_extra_checks)
        pool=[t for t in pool if not any(t.basis!=b and len(t.data&set(qs))%2 for b,qs in final_fixed)]
    qi={q:i for i,q in enumerate(candidate.data)};n=len(qi)
    def bits(b,qs):return sum(1<<qi[q] for q in qs)<<(n if b=='Z' else 0)
    fixed_pivots={}
    for b,qs in fixed:_add(bits(b,qs),fixed_pivots)
    pool=[t for t in pool if _reduce(bits(t.basis,t.data),fixed_pivots)]
    vp=IDPool();selected=[vp.id() for _ in pool];clauses=[]
    def atmost(xs,k):
        if k<0:clauses.append([]);return
        if k>=len(xs):return
        clauses.extend(CardEnc.atmost(xs,bound=k,vpool=vp,encoding=EncType.seqcounter).clauses)
    def atleast(xs,k):
        if k<=0:return
        if k>len(xs):clauses.append([]);return
        clauses.extend(CardEnc.atleast(xs,bound=k,vpool=vp,encoding=EncType.seqcounter).clauses)
    def parity(xs,rhs):
        if not xs:
            if rhs:clauses.append([])
            return
        a=xs[0]
        for b in xs[1:]:
            out=vp.id()
            clauses.extend([[a,b,-out],[-a,-b,-out],[a,-b,out],[-a,b,out]])
            a=out
        clauses.append([a if rhs else -a])
    for b,qs in required_checks:
        qs=frozenset(qs)
        if (b,qs) not in fixed:
            clauses.append([selected[i] for i,t in enumerate(pool) if t.basis==b and t.data==qs])
    for b,qs in required_anticommutations:
        qs=set(qs)
        if not any(bb!=b and len(ss&qs)%2 for bb,ss in fixed):
            clauses.append([selected[i] for i,t in enumerate(pool) if t.basis!=b and len(t.data&qs)%2])
    required=n-1-len(fixed_pivots)
    atmost(selected,required);atleast(selected,required)
    for i,t in enumerate(pool):
        for j,other in enumerate(pool[:i]):
            if t.basis!=other.basis and len(t.data&other.data)%2:
                clauses.append([-selected[i],-selected[j]])
    for b in 'XZ':
        for q in qi:
            xs=[selected[i] for i,t in enumerate(pool) if t.basis==b and q in t.data]
            count=sum(bb==b and q in qs for bb,qs in fixed)
            atmost(xs,max_degree-count);atleast(xs,max(0,min_degree-count))
            if require_final_degree_two:
                count=sum(bb==b and q in qs for bb,qs in final_fixed)
                atmost(xs,2-count);atleast(xs,max(0,min_degree-count))
    new=sorted(set(qi)-candidate.initial.data_set,key=lambda q:(q.real,q.imag))
    prep={q:vp.id() for q in new}  # true X, false Z
    fixed_initialization={} if fixed_initialization is None else dict(fixed_initialization)
    assert set(fixed_initialization)<=set(new), 'Only existing new-data preparation variables may be fixed.'
    assert all(b in ('X','Z') for b in fixed_initialization.values())
    for q,b in fixed_initialization.items():clauses.append([prep[q] if b=='X' else -prep[q]])
    relations=[(t.basis,set(t.data_set)) for t in candidate.initial.tiles]
    for b in 'XZ':
        relations.append((b,set(candidate.initial.get_observable_by_basis(0,b).keys())^
                             set(candidate.fixed.get_observable_by_basis(0,b).keys())))
    for b,support in relations:
        terms={q:[] for q in qi}
        for bb,qs in fixed:
            if bb==b:
                coeff=vp.id()
                for q in qs:terms[q].append(coeff)
        for i,t in enumerate(pool):
            if t.basis!=b:continue
            coeff=vp.id();clauses.append([-coeff,selected[i]])
            for q in t.data:terms[q].append(coeff)
        for q in new:
            coeff=vp.id();clauses.append([-coeff,prep[q] if b=='X' else -prep[q]])
            terms[q].append(coeff)
        for q,xs in terms.items():parity(xs,int(q in support))
    info=dict(engine='glucose42 SAT',solver_status=1,feasible=False,
              single_logical_required=True,full_input_syndrome_required=True,
              final_degree_two_required=require_final_degree_two,input_channel_constraints=True,
              variables=vp.top,clauses=len(clauses),candidate_checks=len(pool),dependency_cuts=0,
              fixed_initialization_count=len(fixed_initialization),
              fixed_initialization=[dict(xy=[q.real,q.imag],basis=fixed_initialization[q])
                  for q in sorted(fixed_initialization,key=lambda q:(q.real,q.imag))],
              preparation_guidance_restricted=bool(fixed_initialization),
              all_original_constraints_and_independent_checks_retained=True)
    default=[prep[q] if (q-candidate.frame.origin).imag>=0 else -prep[q] for q in new]
    remaining=max(.01,time_limit-(time.monotonic()-start))
    with Solver(name='glucose42',bootstrap_with=clauses) as solver:
        solver.set_phases(default)
        timer=Timer(remaining,solver.interrupt);timer.daemon=True;timer.start()
        try:
            # All original product choices remain free except the explicitly
            # requested subset restricted by unit clauses above.
            assumptions=[]
            while time.monotonic()-start<time_limit:
                sat=solver.solve_limited(assumptions=assumptions,expect_interrupt=True)
                if sat is None:break
                if not sat:
                    if assumptions:
                        assumptions=[]
                        continue
                    info.update(solver_status=2,
                        solver_message=('UNSAT under the supplied fixed-preparation subset; '
                            'unrestricted graft feasibility is unresolved' if fixed_initialization else
                            'UNSAT in the stated one-logical graft constraints'),
                        restricted_UNSAT=bool(fixed_initialization))
                    return None,None,info
                values={v for v in solver.get_model() if v>0}
                indices=[i for i,v in enumerate(selected) if v in values]
                pivots={k:(v,0) for k,v in fixed_pivots.items()}
                dependencies=[]
                for i in indices:
                    v=bits(pool[i].basis,pool[i].data);comb=1<<i
                    while v and v.bit_length()-1 in pivots:
                        a,b=pivots[v.bit_length()-1];v^=a;comb^=b
                    if v:pivots[v.bit_length()-1]=(v,comb)
                    else:dependencies.append([j for j in indices if comb>>j&1])
                if dependencies:
                    for dep in dependencies:solver.add_clause([-selected[j] for j in dep])
                    info['dependency_cuts']+=len(dependencies)
                    continue
                result=replace(candidate,added=[pool[i] for i in indices])
                init={q:'X' if prep[q] in values else 'Z' for q in new}
                assert all(init[q]==b for q,b in fixed_initialization.items())
                diag=result.diagnose()
                assert diag['encoded_qubits']==1 and not diag['anticommuting_pairs']
                all_checks=list(result.all_checks)
                for b in 'XZ':
                    for q in qi:
                        degree=sum(bb==b and q in qs for bb,qs in all_checks)
                        assert min_degree<=degree<=max_degree
                        if require_final_degree_two:
                            degree=sum(bb==b and q in qs for bb,qs in final_fixed)+sum(
                                t.basis==b and q in t.data for t in result.added)
                            assert min_degree<=degree<=2
                    span={}
                    for bb,qs in all_checks:
                        if bb==b:_add(sum(1<<qi[q] for q in qs),span)
                    for q,bb in init.items():
                        if bb==b:_add(1<<qi[q],span)
                    for bb,ss in relations:
                        if bb==b:assert _reduce(sum(1<<qi[q] for q in ss),span)==0
                for b,qs in required_checks:assert (b,frozenset(qs)) in all_checks
                for b,qs in required_anticommutations:
                    assert any(bb!=b and len(set(ss)&set(qs))%2 for bb,ss in all_checks)
                info.update(solver_status=0,solver_message='independently verified SAT witness',
                            feasible=True,diagnosis=diag,reference_initialization=bool(assumptions))
                return result,init,info
        finally:timer.cancel()
    info['solver_message']='SAT time limit; unknown, not UNSAT'
    return None,None,info

