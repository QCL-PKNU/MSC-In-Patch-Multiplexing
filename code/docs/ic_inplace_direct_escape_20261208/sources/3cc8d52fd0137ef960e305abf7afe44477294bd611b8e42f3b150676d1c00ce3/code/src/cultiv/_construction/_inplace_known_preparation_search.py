"""Graft synthesis after eliminating a specified product preparation over GF(2).

Only candidate generation is simplified. A returned integer witness is checked
against every constraint, then exact physical X/Y/Z channel and fault checks
remain mandatory. No measurements, input syndromes, or faults are discarded.
"""
from dataclasses import replace
import time
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
from ._anchored_graft import _add,_reduce


def quotient_remainder(value,pivots):
    # The rank helper _reduce stops at the first non-pivot bit. Quotient
    # coordinates must instead clear EVERY pivot, including lower bits.
    for k in sorted(pivots,reverse=True):
        if value>>k&1:value^=pivots[k]
    return value


def solve_known_preparation(candidate,initialization,*,time_limit=60,max_degree=3,logical_qubits=1,final_fixed_candidate=None):
    qi={q:i for i,q in enumerate(candidate.data)}; n=len(qi)
    assert set(initialization)==set(qi)-candidate.initial.data_set
    def bits(qs):return sum(1<<qi[q] for q in qs)
    fixed=[(t.basis,t.data_set) for t in candidate.fixed.tiles if t.data_set]
    fixed_rank={}
    for b,qs in fixed:_add(bits(qs)<<(n if b=='Z' else 0),fixed_rank)
    pool=[t for t in candidate.pool if _reduce(bits(t.data)<<(n if t.basis=='Z' else 0),fixed_rank)]
    if final_fixed_candidate is not None:
        final_checks=final_fixed_candidate.all_checks
        pool=[t for t in pool if not any(t.basis!=b and len(t.data&qs)%2 for b,qs in final_checks)]
    # Different measurement realizations of a Pauli are unnecessary when all
    # physical data/ancilla roles are already fixed.
    pool=list({(t.basis,t.data):t for t in reversed(pool)}.values())
    costs=[];upper=[];rows=[];low=[];high=[]
    def var(cost=0,bound=1):
        j=len(costs);costs.append(cost);upper.append(bound);return j
    def con(terms,lo,hi):rows.append(terms);low.append(lo);high.append(hi)
    selected=[var(.0001*len(t.data)) for t in pool]
    required=n-logical_qubits-len(fixed_rank)
    con({j:1 for j in selected},required,required)
    incidence={}
    for j,t in enumerate(pool):
        for q in t.data:incidence.setdefault((t.basis,q),[]).append(j)
    for i,t in enumerate(pool):
        other='Z' if t.basis=='X' else 'X';odd=set()
        for q in t.data:odd.symmetric_difference_update(j for j in incidence.get((other,q),()) if j<i)
        for j in odd:con({selected[i]:1,selected[j]:1},0,1)
    for b in 'XZ':
        for q in qi:
            count=sum(bb==b and q in qs for bb,qs in fixed)
            con({selected[j]:1 for j in incidence.get((b,q),[])},0,max_degree-count)
            if final_fixed_candidate is not None:
                count_final=sum(bb==b and q in qs for bb,qs in final_checks)
                con({selected[j]:1 for j in incidence.get((b,q),[])},0,2-count_final)
    quotient_sizes={}
    for b in 'XZ':
        pivots={}
        for bb,qs in fixed:
            if bb==b:_add(bits(qs),pivots)
        for q,bb in initialization.items():
            if bb==b:_add(1<<qi[q],pivots)
        grouped={}
        for j,t in enumerate(pool):
            if t.basis!=b:continue
            v=quotient_remainder(bits(t.data),pivots)
            if v:grouped.setdefault(v,[]).append(j)
        demands=[bits(t.data_set) for t in candidate.initial.tiles if t.basis==b]
        inp=candidate.initial.get_observable_by_basis(0,b)
        out=candidate.fixed.get_observable_by_basis(0,b)
        demands.append(bits(set(inp.keys())^set(out.keys())))
        demands=[quotient_remainder(v,pivots) for v in demands]
        quotient_sizes[b]=dict(dim=n-len(pivots),columns=len(grouped),nonzero_relations=sum(bool(v) for v in demands))
        for demand in demands:
            if not demand:continue
            parity={}
            for v,indices in grouped.items():
                coeff=var()
                con({coeff:1,**{selected[j]:-1 for j in indices}},-len(indices),0)
                while v:
                    k=(v&-v).bit_length()-1;v&=v-1
                    parity.setdefault(k,{})[coeff]=1
            for k in set(parity)|{i for i in range(n) if demand>>i&1}:
                terms=parity.get(k,{})
                rhs=(demand>>k)&1
                terms[var(bound=len(terms)+1)]=-2
                con(terms,rhs,rhs)
    start=time.monotonic();cuts=0
    while True:
        rr=[];cc=[];vv=[]
        for i,terms in enumerate(rows):
            for j,v in terms.items():rr.append(i);cc.append(j);vv.append(v)
        matrix=coo_matrix((vv,(rr,cc)),shape=(len(rows),len(costs))).tocsc()
        result=milp(c=np.array(costs),integrality=np.ones(len(costs)),
            bounds=Bounds(np.zeros(len(costs)),upper),constraints=LinearConstraint(matrix,low,high),
            options={'time_limit':max(.01,time_limit-(time.monotonic()-start))})
        if result.x is None:break
        vec=np.rint(result.x).astype(int)
        assert np.all(matrix@vec>=np.array(low)-1e-6) and np.all(matrix@vec<=np.array(high)+1e-6)
        assert np.all(vec>=0) and np.all(vec<=upper)
        pivots={k:(v,0) for k,v in fixed_rank.items()};dependencies=[]
        for j,t in enumerate(pool):
            if not vec[selected[j]]:continue
            v=bits(t.data)<<(n if t.basis=='Z' else 0);comb=1<<j
            while v and v.bit_length()-1 in pivots:
                a,c=pivots[v.bit_length()-1];v^=a;comb^=c
            if v:pivots[v.bit_length()-1]=(v,comb)
            else:dependencies.append([k for k in range(len(pool)) if comb>>k&1])
        if not dependencies:break
        if time.monotonic()-start>=time_limit:
            result.x=None;result.status=1;result.message='timeout before an independent rank witness';break
        for ids in dependencies:con({selected[j]:1 for j in ids},0,len(ids)-1);cuts+=1
    info=dict(feasible=result.x is not None,solver_status=int(result.status),solver_message=result.message,
        candidate_checks=len(pool),variables=len(costs),constraints=len(rows),dependency_cuts=cuts,
        quotient=quotient_sizes,full_input_syndrome_required=True,fixed_product_initialization=True)
    if result.x is None:return None,info
    result=replace(candidate,added=[t for j,t in enumerate(pool) if vec[selected[j]]])
    assert result.diagnose()['encoded_qubits']==logical_qubits
    assert not result.diagnose()['anticommuting_pairs']
    info['diagnosis']=result.diagnose()
    return result,info


def preparation_diagnostics(candidate,initialization):
    """Necessary Pauli-span conditions, before commuting/rank selection.

    Failure here is a proof only for this fixed pool and product preparation.
    Success does not imply simultaneous compatible checks or a valid circuit.
    """
    qi={q:i for i,q in enumerate(candidate.data)}
    def bits(qs):return sum(1<<qi[q] for q in qs)
    result={}
    for b in 'XZ':
        pivots={}
        for bb,qs in candidate.all_checks:
            if bb==b:_add(bits(qs),pivots)
        for q,bb in initialization.items():
            if bb==b:_add(1<<qi[q],pivots)
        columns={}
        for t in candidate.pool:
            if t.basis==b:_add(quotient_remainder(bits(t.data),pivots),columns)
        demands=[('input_stabilizer',bits(t.data_set)) for t in candidate.initial.tiles if t.basis==b]
        inp=candidate.initial.get_observable_by_basis(0,b)
        out=candidate.fixed.get_observable_by_basis(0,b)
        missing=set(out.keys())-set(qi)
        if missing:
            result[b]=dict(output_data_missing=[[q.real,q.imag] for q in missing],reachable=False);continue
        demands.append(('logical',bits(set(inp.keys())^set(out.keys()))))
        failures=[]
        for kind,v in demands:
            residue=quotient_remainder(quotient_remainder(v,pivots),columns)
            if residue:failures.append(dict(kind=kind,residue_xy=[[q.real,q.imag] for q,i in qi.items() if residue>>i&1]))
        result[b]=dict(quotient_dimension=len(qi)-len(pivots),column_rank=len(columns),failures=failures,reachable=not failures)
    result['all_reachable']=all(result[b]['reachable'] for b in 'XZ')
    return result
