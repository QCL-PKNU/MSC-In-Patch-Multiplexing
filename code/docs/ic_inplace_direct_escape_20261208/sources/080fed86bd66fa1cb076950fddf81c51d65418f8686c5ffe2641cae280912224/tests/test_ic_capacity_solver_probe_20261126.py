import json
import os
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.optimize._highspy import _core as h
from cultiv.ic_capacity import existing_allocation,enumerate_placements,order


def test_probe():
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/'solver_api.txt').write_text('\n'.join(str(getattr(h._Highs,n).__doc__) for n in ['setSolution','setOptionValue','getSolution','getInfo'])+'\n'+str(dir(h.HighsSolution())))
    summaries=[]
    for D in (15,19,23):
        avail=existing_allocation(D)
        cand=enumerate_placements(avail)
        qi={q:i for i,q in enumerate(sorted(avail,key=order))}
        rows=[];cols=[]
        for j,(_,s) in enumerate(cand):
            for q in s:rows.append(qi[q]);cols.append(j)
        a=coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(len(avail),len(cand))).tocsc()
        r=linprog(np.ones(len(avail)),A_ub=-a.T,b_ub=-np.ones(len(cand)),bounds=(0,None),method='highs')
        assert r.success
        scale=1000000
        weights=np.ceil(np.maximum(r.x,0)*scale).astype(np.int64)
        assert min(a.T@weights)>=scale
        summaries.append(dict(D=D,LP=r.fun,integer_cover_upper=int(weights.sum()//scale),scale=scale,weights=weights.tolist()))
    (out/'dual_covers.json').write_text(json.dumps(summaries,indent=2)+'\n')
