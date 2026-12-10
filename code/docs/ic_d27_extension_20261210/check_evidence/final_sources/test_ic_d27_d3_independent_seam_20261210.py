"""Existing D23 independent-subpool heuristic, with all original D27 gates."""
from dataclasses import replace
import multiprocessing
import random
import ic_d27_circuits_20261210 as c
import test_ic_d27_d3_reuse_first_20261210 as reuse
from cultiv._construction._anchored_graft import _add

def worker(job):
    before=c.native_solve
    def solve(candidate,*,seconds,free,progress,**kwargs):
        if kwargs.get('final_fixed_candidate') is None:
            return before(candidate,seconds=seconds,free=free,progress=progress,**kwargs)
        qi={q:i for i,q in enumerate(candidate.data)};n=len(qi)
        bits=lambda b,qs:sum(1<<qi[q] for q in qs)<<(n if b=='Z' else 0)
        fixed={}
        for t in candidate.fixed.tiles:
            if t.data_set:_add(bits(t.basis,t.data_set),fixed)
        final=kwargs['final_fixed_candidate']
        checks=[(t.basis,t.data_set) for t in final.fixed.tiles if t.data_set]
        allowed=[t for t in candidate.pool if not any(t.basis!=b and len(t.data&qs)%2 for b,qs in checks)]
        template=set(kwargs.get('required_checks',()))
        target={(t.basis,t.data_set) for t in candidate.target.tiles}
        attempts=[]
        for seed in range(12):
            order=list(allowed);random.Random(seed).shuffle(order)
            order.sort(key=lambda t:((t.basis,t.data) not in template,
                (t.basis,t.data) not in target,abs(len(t.data)-4) if seed<6 else 0))
            pivots=dict(fixed);pool=[]
            for t in order:
                if _add(bits(t.basis,t.data),pivots):pool.append(t)
            result,init,info=before(replace(candidate,pool=pool),seconds=60,free=free,
                progress=progress.with_name(f'independent_{seed}_progress.json'),**kwargs)
            attempts.append(dict(seed=seed,pool=len(pool),solver=info))
            c.ex.write(progress.with_name('independent_attempts.json'),dict(attempts=attempts))
            if result is not None:
                info.update(independent_subpool_attempts=attempts,heuristic_source_sha256=c.ex.study.sha(__file__))
                return result,init,info
        result,init,info=before(candidate,seconds=seconds,free=free,progress=progress,**kwargs)
        info.update(independent_subpool_attempts=attempts,heuristic_source_sha256=c.ex.study.sha(__file__))
        return result,init,info
    c.native_solve=solve
    try:return reuse.worker((job,'local'))
    finally:c.native_solve=before

def test_independent_third_seam():
    rows=[]
    with multiprocessing.get_context('spawn').Pool(3) as pool:
        for row in pool.imap_unordered(worker,[493,692,790]):
            rows.append(row)
            c.ex.write(c.ex.OUT/'d3_independent_progress.json',dict(completed=len(rows),total=3,
                rows=[dict(job=r['job'],tag=r['tag'],passed=r['passed'],status=r['status']) for r in rows]))
    assert all(r['completed'] for r in rows)
    c.ex.write(c.ex.OUT/'d3_independent_summary.json',dict(completed=True,rows=rows))
