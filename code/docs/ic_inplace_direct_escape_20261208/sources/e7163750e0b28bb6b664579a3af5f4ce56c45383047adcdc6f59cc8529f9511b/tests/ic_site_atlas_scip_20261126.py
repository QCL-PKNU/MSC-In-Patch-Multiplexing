"""SCIP diagnostic for the exact original MILP, with redundant native XORs."""
import sys
import time
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,'/tmp/ic-capacity-scip-20261126')
from pyscipopt import Model,quicksum

def scip_milp(c, *, integrality,bounds,constraints,options):
    start=time.monotonic()
    assert np.all(np.asarray(integrality)==1), 'This adapter is for integer graft models only'
    A=constraints.A.tocsr()
    lo=np.broadcast_to(constraints.lb,(A.shape[0],))
    hi=np.broadcast_to(constraints.ub,(A.shape[0],))
    lower=np.broadcast_to(bounds.lb,(A.shape[1],))
    upper=np.broadcast_to(bounds.ub,(A.shape[1],))
    model=Model();model.hideOutput()
    model.setIntParam('parallel/maxnthreads',1)
    variables=[model.addVar(vtype='B' if upper[j]<=1 and lower[j]>=0 else 'I',
        lb=float(lower[j]),ub=float(upper[j]),obj=float(c[j])*100000) for j in range(len(c))]
    xor_count=0
    for i in range(A.shape[0]):
        ids=A.indices[A.indptr[i]:A.indptr[i+1]]
        vals=A.data[A.indptr[i]:A.indptr[i+1]]
        expr=quicksum(float(v)*variables[int(j)] for j,v in zip(ids,vals))
        if lo[i]==hi[i]:model.addCons(expr==float(lo[i]))
        else:
            if np.isfinite(lo[i]):model.addCons(expr>=float(lo[i]))
            if np.isfinite(hi[i]):model.addCons(expr<=float(hi[i]))
        negative=[j for j,v in zip(ids,vals) if v==-2]
        positives=[j for j,v in zip(ids,vals) if v==1]
        if (lo[i]==hi[i] and lo[i] in (0,1) and len(negative)==1 and
                len(positives)+1==len(ids) and all(upper[j]<=1 for j in positives)):
            model.addConsXor([variables[int(j)] for j in positives],bool(lo[i]))
            xor_count+=1
    model.setRealParam('limits/time',max(.01,options.get('time_limit',30)-(time.monotonic()-start)))
    model.optimize()
    status=str(model.getStatus())
    sol=model.getBestSol()
    values=None if sol is None else np.array([model.getSolVal(sol,v) for v in variables])
    if values is not None:
        rounded=np.rint(values)
        assert np.max(abs(values-rounded))<1e-5
        actual=A@rounded
        assert np.all(actual>=lo-1e-6) and np.all(actual<=hi+1e-6)
        values=rounded
    return SimpleNamespace(x=values,status=0 if status=='optimal' else 2 if status=='infeasible' else 1,
        message=f'SCIP {status}; {xor_count} redundant native XOR constraints; independently checked original linear constraints')

