"""Bounded independent-subpool search with every original acceptance gate."""
from dataclasses import replace
from pathlib import Path
import multiprocessing
import random
import ic_d31_reuse_seams_20261210 as reuse
from cultiv._construction._anchored_graft import _add
c=reuse.c

def worker(job):
    prior=c.native_solve
    def solve(candidate,*,seconds,free,progress,**kwargs):
        if kwargs.get('final_fixed_candidate') is None:
            return prior(candidate,seconds=seconds,free=free,progress=progress,**kwargs)
        qi={q:i for i,q in enumerate(candidate.data)};n=len(qi)
        bits=lambda b,qs:sum(1<<qi[q] for q in qs)<<(n if b=='Z' else 0)
        fixed={}
        for t in candidate.fixed.tiles:
            if t.data_set:_add(bits(t.basis,t.data_set),fixed)
        final=kwargs['final_fixed_candidate']
        checks=[(t.basis,t.data_set) for t in final.fixed.tiles if t.data_set]
        allowed=[t for t in candidate.pool if not any(t.basis!=b and len(t.data&qs)%2 for b,qs in checks)]
        required=set(kwargs.get('required_checks',()))
        target={(t.basis,t.data_set) for t in candidate.target.tiles}
        attempts=[];info={}
        for seed in range(6):
            order=list(allowed);random.Random(seed).shuffle(order)
            order.sort(key=lambda t:((t.basis,t.data) not in required,
                (t.basis,t.data) not in target,abs(len(t.data)-4) if seed<3 else 0))
            pivots=dict(fixed);pool=[]
            for t in order:
                if _add(bits(t.basis,t.data),pivots):pool.append(t)
            result,init,info=prior(replace(candidate,pool=pool),seconds=30,free=free,
                progress=progress.with_name(f'independent_{seed}_progress.json'),**kwargs)
            attempts.append(dict(seed=seed,pool=len(pool),solver=dict(info)))
            c.ex.write(progress.with_name('independent_attempts.json'),dict(attempts=attempts,
                heuristic_source_sha256=c.ex.study.sha(__file__)))
            if result is not None:
                info.update(independent_subpool_attempts=attempts,heuristic_source_sha256=c.ex.study.sha(__file__))
                return result,init,info
        info=dict(info,independent_subpool_attempts=attempts,
            heuristic_source_sha256=c.ex.study.sha(__file__),bounded_subpools_only=True,
            interpretation='No accepted witness in these six restricted pools; not full-pool UNSAT or a no-go proof.')
        return None,None,info
    c.native_solve=solve
    first_rank=1000 if job in (332,922) else 0
    third=(c.ex.ROOT/'code/docs/ic_d3_spaced_scale_20261209/validation/d3_D19/jobs/0078.json' if job==332 else
        c.ex.OUT/'attempts/d3/j1040_t0_free/result.json' if job in (1475,1554) else
        c.ex.ROOT/'code/docs/ic_d3_d23_central_escape_20261209/validation/d3_D23/jobs/0282.json')
    try:
        return reuse.worker((job,c.ex.OUT/f'attempts/d3/j{job:04d}_t{first_rank}_free/first_recipe.json',
            third,None,4000,180))
    finally:c.native_solve=prior

def test_independent_third():
    rows=[]
    with multiprocessing.get_context('spawn').Pool(4) as pool:
        for row in pool.imap_unordered(worker,[332,922,1210,1353,1475,1554]):
            rows.append(row)
            c.ex.write(c.ex.OUT/'d3_independent_third_progress.json',dict(completed=len(rows),total=6,
                rows=[dict(job=r['job'],passed=r['passed'],status=r['status'],error=r.get('error')) for r in rows]))
    c.ex.write(c.ex.OUT/'d3_independent_third_summary.json',dict(completed=True,rows=rows))
    assert all(r['completed'] for r in rows)
