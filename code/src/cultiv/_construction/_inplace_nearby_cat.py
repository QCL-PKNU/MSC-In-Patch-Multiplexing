"""Assign existing cat endpoints near data without adding verification stages."""
from dataclasses import replace
import random

import numpy as np
from scipy.optimize import linear_sum_assignment

from ._inplace_encoded_site_circuit import shortest_path
from ._inplace_verified_cat import VerifiedCatCheck


def nearby_cat_candidate(graft, base, allocation):
    data=set(base.data);free=set(allocation)-data
    protected=set(graft.initial.data_set)|set().union(*graft.preparation_blocks)
    result=[]
    for check in base.added:
        order=sorted(check.data,key=lambda q:(q.real,q.imag))
        options={}
        for q in order:
            paths={}
            for a in sorted(free,key=lambda a:(abs(a-q),a.real,a.imag)):
                try:path=shortest_path(a,q,allocation,avoid=protected-{q})
                except ValueError:continue
                paths[a]=path
                if len(paths)>=40:break
            options[q]=paths
        pool=sorted(set().union(*(set(v) for v in options.values())),key=lambda q:(q.real,q.imag))
        if len(pool)<len(order):raise ValueError('Insufficient distinct existing cat sites')
        cost=np.full((len(order),len(pool)),1e12)
        for i,q in enumerate(order):
            for k,a in enumerate(pool):
                if a in options[q]:
                    path=options[q][a]
                    cost[i,k]=1000*sum(r in data for r in path[1:-1])+10*(len(path)-1)
        rng=random.Random(20261208);found=None
        for attempt in range(32):
            trial=cost if attempt==0 else cost+np.array([
                [rng.random()*(10 if attempt<16 else 100) for _ in pool] for _ in order])
            rows,cols=linear_sum_assignment(trial)
            if len(rows)!=len(order) or any(cost[i,k]>=1e12 for i,k in zip(rows,cols)):continue
            cats=tuple(pool[k] for k in cols);catset=set(cats)
            try:
                paths=tuple(shortest_path(a,q,allocation,
                    avoid=(protected-{q})|(catset-{a})) for a,q in zip(cats,order))
            except ValueError:continue
            for root in sorted(catset,key=lambda r:(sum(abs(r-q) for q in cats),r.real,r.imag)):
                try:
                    prep=tuple(shortest_path(root,q,allocation,avoid=protected|(catset-{root,q}))
                               for q in cats if q!=root)
                except ValueError:continue
                for verifier in sorted(free-catset,key=lambda r:(sum(abs(r-q) for q in cats),r.real,r.imag)):
                    try:
                        verification=tuple(shortest_path(verifier,q,allocation,
                            avoid=protected|(catset-{q})) for q in cats)
                    except ValueError:continue
                    found=(cats,root,verifier,prep,verification,paths);break
                if found:break
            if found:break
        if found is None:raise ValueError(f'No nearby existing-cat layout for {check.basis} {order}')
        cats,root,verifier,prep,verification,paths=found
        target_by_cat=dict(zip(cats,order))
        data_path={p[0]:p for p in paths};verification_path={p[-1]:p for p in verification}
        cats=tuple(sorted(cats,key=lambda q:(q!=root,q.real,q.imag)))
        result.append(VerifiedCatCheck(check.basis,check.data,tuple([*cats,verifier]),
            tuple(target_by_cat[a] for a in cats),cats,verifier,prep,
            tuple(verification_path[a] for a in cats),tuple(data_path[a] for a in cats)))
    candidate=replace(base,added=result)
    assert tuple(candidate.all_checks)==tuple(base.all_checks)
    assert candidate.data==base.data
    return candidate
