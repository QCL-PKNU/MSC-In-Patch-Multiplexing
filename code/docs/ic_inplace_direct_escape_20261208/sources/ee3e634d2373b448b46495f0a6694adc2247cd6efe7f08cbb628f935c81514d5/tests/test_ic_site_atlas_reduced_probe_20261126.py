import itertools
import json
import time
import traceback
import numpy as np
from scipy.optimize import Bounds,LinearConstraint
from scipy.sparse import csr_matrix
import ic_site_atlas_20261126 as atlas
from ic_site_atlas_reduced_scip_20261126 import reduced_milp

def test_exact_elimination():
    # The first three bits have costs/ordinary constraints; the other four
    # are free parity coefficients. Compare with exhaustive binary search.
    rng=np.random.default_rng(20261126)
    for _ in range(16):
        bits=rng.integers(0,2,size=(5,7));rhs=rng.integers(0,2,size=5)
        c=np.array([-1,-2,1,0,0,0,0,0,0,0,0,0])
        a=np.zeros((6,12));a[:5,:7]=bits;a[:5,7:]=-2*np.eye(5);a[5,:3]=1
        lower=np.r_[rhs,1];upper=np.r_[rhs,2]
        expected=[]
        for x in itertools.product((0,1),repeat=7):
            x=np.array(x)
            if 1<=sum(x[:3])<=2 and np.array_equal(bits@x%2,rhs):
                expected.append(c[:7]@x)
        result=reduced_milp(c,integrality=np.ones(12),bounds=Bounds(np.zeros(12),np.r_[np.ones(7),np.full(5,4)]),
            constraints=LinearConstraint(csr_matrix(a),lower,upper),options=dict(time_limit=10))
        if expected:assert result.x is not None and c@result.x==min(expected)
        else:assert result.status==2 and result.x is None

def test_reduced_probe():
    old=atlas.direct_graft_module.milp;atlas.direct_graft_module.milp=reduced_milp
    rows=[]
    try:
        for d,D,origin in [(3,15,[5,1]),(3,23,[8,-2]),(3,23,[16,0]),(5,23,[12,6])]:
            inv=json.loads((atlas.OUT/f'd{d}_D{D}'/'inventory.json').read_text())
            job=next(j for j in inv['jobs'] if j['origin_xy']==origin and not j['reflected_allocation'])
            row=dict(d=d,D=D,origin_xy=origin,passed=False);start=time.monotonic()
            try:
                e,initial,final,evidence=atlas.construct(job,seconds=20);row['construction']=evidence
                if e is not None:
                    row['audit']=atlas.audit(e,initial,final);row['passed']=row['audit']['passed']
            except Exception as ex:row.update(error=repr(ex),traceback=traceback.format_exc())
            row['seconds']=time.monotonic()-start;rows.append(row)
            atlas.write(atlas.OUT/'reduced_scip_probe.json',rows)
    finally:atlas.direct_graft_module.milp=old
