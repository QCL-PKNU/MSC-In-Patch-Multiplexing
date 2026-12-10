"""Rank-independent subpool heuristics; failures do not exclude the full pool."""
from dataclasses import replace
import multiprocessing
from pathlib import Path
import random
import ic_d5_d23_completion_20261209 as c
from cultiv._construction._anchored_graft import _add,_reduce


def worker(task):
    template,seed=task;tag=f'basis_t{template}_s{seed}'
    def solver(candidate,*,time_limit=120,**kwargs):
        source=c.main.source(23)/'jobs'/f'{template:04d}.json';old=c.main.read(source)
        delta=candidate.frame.origin-complex(*old['origin_xy'])
        preferred={(t['basis'],frozenset(complex(*q)+delta for q in t['data'])) for t in old['construction']['first_recipe']['selected']}
        final=c.study.atlas.ablate_reference_graft(candidate)
        final_checks=[(t.basis,t.data_set) for t in final.fixed.tiles if t.data_set]
        allowed=[t for t in candidate.pool if not any(t.basis!=b and len(t.data&qs)%2 for b,qs in final_checks)]
        qi={q:i for i,q in enumerate(candidate.data)};n=len(qi)
        def bits(t):return sum(1<<qi[q] for q in t.data)<<(n if t.basis=='Z' else 0)
        pivots={}
        for t in candidate.fixed.tiles:
            if t.data_set:_add(sum(1<<qi[q] for q in t.data_set)<<(n if t.basis=='Z' else 0),pivots)
        fixed_rank=len(pivots);target={(t.basis,t.data_set) for t in candidate.target.tiles}
        rng=random.Random(seed);rng.shuffle(allowed)
        if seed%4==0:allowed.sort(key=lambda t:((t.basis,t.data) not in preferred,(t.basis,t.data) not in target,abs(len(t.data)-4)))
        elif seed%4==1:allowed.sort(key=lambda t:((t.basis,t.data) not in preferred,(t.basis,t.data) not in target))
        elif seed%4==2:allowed.sort(key=lambda t:((t.basis,t.data) not in target,(t.basis,t.data) not in preferred))
        else:allowed.sort(key=lambda t:((t.basis,t.data) not in preferred,))
        pool=[]
        for t in allowed:
            if _add(bits(t),pivots):pool.append(t)
        assert len(pivots)==fixed_rank+len(pool)
        reduced=replace(candidate,pool=pool)
        kwargs['require_single_logical']=True
        result,init,info=c.exact_long(reduced,time_limit=time_limit,tag=tag,**kwargs)
        info.update(heuristic='independent subpool; no-witness is not a full-pool exclusion',
            original_pool=len(candidate.pool),reduced_pool=len(pool),template=template,seed=seed,
            template_sha256=c.study.sha(source),adapter_sha256=c.study.sha(Path(__file__)))
        if result is not None:
            assert set(result.added)<=set(candidate.pool)
            result=replace(result,pool=candidate.pool)
        return result,init,info
    return c.run(tag,solver,120)


def test_independent_subpools():
    tasks=[(t,s) for t in (151,77) for s in range(4)]
    with multiprocessing.get_context('spawn').Pool(4) as pool:rows=list(pool.imap_unordered(worker,tasks))
    assert all(r['completed'] for r in rows)
    c.study.atlas.write(c.OUT/'basis_summary.json',dict(completed=True,rows=rows,passed=sum(r['passed'] for r in rows)))
