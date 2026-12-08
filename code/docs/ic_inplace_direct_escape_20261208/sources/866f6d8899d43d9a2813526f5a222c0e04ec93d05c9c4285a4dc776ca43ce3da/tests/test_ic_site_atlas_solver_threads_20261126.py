import multiprocessing
import warnings
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
import ic_site_atlas_20261126 as atlas

def sequence(threads):
    rows=[]
    for t in threads:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r=milp(np.array([-1.,-2.,-3.]),integrality=np.ones(3),
                bounds=Bounds(0,1),constraints=LinearConstraint([[1,1,1]],0,2),
                options=dict(threads=t,time_limit=10))
        rows.append(dict(threads=t,status=int(r.status),message=r.message,solution=r.x.tolist() if r.x is not None else None))
    return rows

def test_thread_consistency():
    with multiprocessing.get_context('spawn').Pool(1,maxtasksperchild=1) as pool:
        different=pool.apply(sequence,((0,1),))
        consistent=pool.apply(sequence,((1,1),))
    assert all(r['status']==0 for r in consistent)
    atlas.write(atlas.OUT/'solver_thread_consistency.json',
        dict(mixed_settings=different,consistent_settings=consistent,
             reproduced_conflict=different[0]['status']==0 and different[1]['status']==4))
