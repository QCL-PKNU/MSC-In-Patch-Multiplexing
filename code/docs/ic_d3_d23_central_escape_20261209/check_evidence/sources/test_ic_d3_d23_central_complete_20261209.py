"""Complete the third interface after the successful central first graft.

Use a rank-independent subpool as a search heuristic, then the full permitted
pool if needed. A failed subpool is never a global exclusion. Save each solved
stage immediately so later physical refinement can reuse its exact recipe.
"""
from dataclasses import replace
import hashlib
import json
import multiprocessing
from pathlib import Path
import random

import test_ic_d3_d23_central_escape_20261209 as central
from test_ic_d3_d23_central_refine_20261209 import solve_extended
from cultiv._construction._anchored_graft import _add, _reduce

OUT=central.OUT/'completion'


def seed_requirements(candidate, kwargs):
    source=central.SOURCE/'jobs/0118.json';old=central.read(source)
    stage='third_recipe' if kwargs.get('final_fixed_candidate') is not None else 'first_recipe'
    delta=candidate.frame.origin-complex(*old['origin_xy'])
    qi={q:i for i,q in enumerate(candidate.data)};n=len(qi)
    def bits(b,qs):return sum(1<<qi[q] for q in qs)<<(n if b=='Z' else 0)
    pivots={}
    for t in candidate.fixed.tiles:
        if t.data_set:_add(bits(t.basis,t.data_set),pivots)
    pool={(t.basis,t.data) for t in candidate.pool}
    fixed={(t.basis,t.data_set) for t in candidate.fixed.tiles}
    required=list(kwargs.get('required_checks',()))
    for t in old['construction'][stage]['selected']:
        support=frozenset(complex(*q)+delta for q in t['data']);key=t['basis'],support
        distance=min(abs((q-a).real)+abs((q-a).imag) for q in support for a in candidate.initial.data_set)
        if distance<=4 and key in pool|fixed and key not in required:
            if key in fixed or _reduce(bits(*key),pivots):required.append(key)
    return required,stage,qi,pivots,bits


def solve_completion(candidate, *, time_limit=120, **kwargs):
    required,stage,qi,fixed_pivots,bits=seed_requirements(candidate,kwargs)
    kwargs['required_checks']=required
    tag=f'{int(candidate.frame.origin.real)}_{int(candidate.frame.origin.imag)}_{stage}'
    path=OUT/'stages'/f'{tag}.json'
    signature=hashlib.sha256(repr((candidate,kwargs)).encode()).hexdigest()
    if path.exists():
        saved=central.read(path)
        if saved.get('signature')==signature:
            restored=central.scale.previous.restore(candidate,saved['recipe'])
            init={complex(*q['xy']):q['basis'] for q in saved['recipe']['initialization']}
            return restored,init,saved['solver']
    attempts=[];result=None;init=None;info=None
    if stage=='third_recipe':
        final=kwargs['final_fixed_candidate']
        final_checks=[(t.basis,t.data_set) for t in final.fixed.tiles if t.data_set]
        allowed=[t for t in candidate.pool if not any(t.basis!=b and len(t.data&qs)%2 for b,qs in final_checks)]
        template=set(required)
        target={(t.basis,t.data_set) for t in candidate.target.tiles}
        for seed in range(4):
            rng=random.Random(seed);order=list(allowed);rng.shuffle(order)
            order.sort(key=lambda t:((t.basis,t.data) not in template,
                                    (t.basis,t.data) not in target,
                                    abs(len(t.data)-4) if seed<2 else 0))
            pivots=dict(fixed_pivots);pool=[]
            for t in order:
                if _add(bits(t.basis,t.data),pivots):pool.append(t)
            reduced=replace(candidate,pool=pool)
            result,init,info=solve_extended(reduced,time_limit=25,**kwargs)
            attempts.append(dict(method='independent_subpool',seed=seed,original_pool=len(candidate.pool),pool=len(pool),solver=info))
            if result is not None:break
    if result is None:
        budget=360 if stage=='third_recipe' else 120
        result,init,info=solve_extended(candidate,time_limit=budget,**kwargs)
        attempts.append(dict(method='full_pool_with_local_template',seconds=budget,solver=info))
    info=dict(info,completion_attempts=attempts,local_template_job=118)
    central.study.atlas.write(OUT/'stages'/f'{tag}_attempts.json',dict(attempts=attempts,solved=result is not None))
    if result is not None:
        central.study.atlas.write(path,dict(signature=signature,recipe=central.study.atlas.recipe(result,init),solver=info,
            diagnosis=result.diagnose(),source_sha256=central.study.sha(Path(__file__))))
    return result,init,info


def worker(job):
    import ic_site_atlas_cryptosat_20261126 as backend
    backend.solve_native=solve_completion
    central.OUT=OUT
    row=central.run_probe(job)
    row['adapter_sha256']=central.study.sha(Path(__file__))
    central.study.atlas.write(OUT/'probes'/f'{job:04d}.json',row)
    return row


def test_complete_central_interface():
    with multiprocessing.get_context('spawn').Pool(2) as pool:
        rows=list(pool.imap_unordered(worker,[282,430]))
    assert all(r['completed'] for r in rows)
    central.study.atlas.write(OUT/'summary.json',dict(completed=True,rows=rows,
        passed_jobs=[r['job'] for r in rows if r['passed']]))
