"""Exact GF(2) elimination of free parity coefficients before the same MILP.

Only zero-cost binary variables that appear exclusively in parity equations
are eliminated. Every returned witness is reconstructed and checked against
the original integer model, including all bounds.
"""
import sys
import time
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,'/tmp/ic-capacity-scip-20261126')
from pyscipopt import Model,quicksum

def reduced_milp(c, *, integrality,bounds,constraints,options):
    start=time.monotonic()
    assert np.all(np.asarray(integrality)==1)
    A=constraints.A.tocsr();nr,nv=A.shape
    lo=np.broadcast_to(constraints.lb,(nr,));hi=np.broadcast_to(constraints.ub,(nr,))
    lb=np.broadcast_to(bounds.lb,(nv,));ub=np.broadcast_to(bounds.ub,(nv,))
    counts=np.asarray(A.astype(bool).sum(axis=0)).ravel()
    parity={};slacks=set();ordinary=[]
    for i in range(nr):
        ids=A.indices[A.indptr[i]:A.indptr[i+1]];v=A.data[A.indptr[i]:A.indptr[i+1]]
        neg=[int(j) for j,x in zip(ids,v) if x==-2]
        pos=[int(j) for j,x in zip(ids,v) if x==1]
        if (lo[i]==hi[i] and lo[i] in (0,1) and len(neg)==1 and len(pos)+1==len(ids)
            and all(lb[j]==0 and ub[j]==1 for j in pos)
            and counts[neg[0]]==1 and c[neg[0]]==0
            and lb[neg[0]]==0 and ub[neg[0]]>=len(pos)/2):
            parity[i]=(pos,neg[0],int(lo[i]));slacks.add(neg[0])
        else:ordinary.append(i)
    constrained=set(A[ordinary].indices)
    free={j for j in range(nv) if j not in constrained and j not in slacks
          and lb[j]==0 and ub[j]==1 and c[j]==0}
    free_mask=sum(1<<j for j in free)
    basis={};reduced=[]
    for pos,_,rhs in parity.values():
        mask=sum(1<<j for j in pos)
        while mask & free_mask:
            p=(mask & free_mask).bit_length()-1
            if p in basis:
                other,r=basis[p];mask^=other;rhs^=r
            else:
                basis[p]=(mask,rhs);break
        else:
            if mask==0 and rhs:
                return SimpleNamespace(x=None,status=2,message='Exact free-coefficient GF(2) contradiction')
            if mask:reduced.append((mask,rhs))
    active=[j for j in range(nv) if j not in slacks and j not in free]
    model=Model();model.hideOutput();model.setIntParam('parallel/maxnthreads',1)
    variables={j:model.addVar(vtype='B' if lb[j]==0 and ub[j]==1 else 'I',
        lb=float(lb[j]),ub=float(ub[j]),obj=float(c[j])*100000) for j in active}
    for i in ordinary:
        ids=A.indices[A.indptr[i]:A.indptr[i+1]];v=A.data[A.indptr[i]:A.indptr[i+1]]
        expr=quicksum(float(x)*variables[int(j)] for j,x in zip(ids,v))
        if lo[i]==hi[i]:model.addCons(expr==float(lo[i]))
        else:
            if np.isfinite(lo[i]):model.addCons(expr>=float(lo[i]))
            if np.isfinite(hi[i]):model.addCons(expr<=float(hi[i]))
    for mask,rhs in reduced:
        js=[]
        while mask:
            bit=mask & -mask;js.append(bit.bit_length()-1);mask^=bit
        model.addConsXor([variables[j] for j in js],bool(rhs))
    model.setRealParam('limits/time',max(.01,options.get('time_limit',30)-(time.monotonic()-start)))
    model.optimize();status=str(model.getStatus());sol=model.getBestSol();values=None
    if sol is not None:
        values=np.zeros(nv)
        for j,var in variables.items():values[j]=round(model.getSolVal(sol,var))
        ones=sum(1<<j for j in active if values[j])
        for p,(mask,rhs) in sorted(basis.items()):
            value=rhs ^ ((mask & ones).bit_count()%2)
            values[p]=value
            if value:ones|=1<<p
        for pos,slack,rhs in parity.values():values[slack]=(sum(values[j] for j in pos)-rhs)/2
        assert np.all(values==np.rint(values))
        assert np.all(values>=lb) and np.all(values<=ub)
        got=A@values
        assert np.all(got>=lo-1e-6) and np.all(got<=hi+1e-6)
    return SimpleNamespace(x=values,status=0 if status=='optimal' else 2 if status=='infeasible' else 1,
        message=f'SCIP {status}; exact GF(2) eliminated {len(free)} free coefficients and {len(slacks)} slacks; {len(reduced)} remaining XORs; original matrix independently checked')
