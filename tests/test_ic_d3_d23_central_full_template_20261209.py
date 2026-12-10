"""Extend all compatible checks of a validated third-interface template."""
import multiprocessing
from pathlib import Path

import test_ic_d3_d23_central_escape_20261209 as central
from test_ic_d3_d23_central_complete_20261209 import seed_requirements
from test_ic_d3_d23_central_refine_20261209 import solve_extended
from cultiv._construction._anchored_graft import _reduce

OUT=central.OUT/'full_template'


def solve_full_template(candidate, *, time_limit=120, **kwargs):
    if kwargs.get('final_fixed_candidate') is None:
        p=central.OUT.parent/'completion/stages'/f'{int(candidate.frame.origin.real)}_{int(candidate.frame.origin.imag)}_first_recipe.json'
        saved=central.read(p)
        restored=central.scale.previous.restore(candidate,saved['recipe'])
        init={complex(*q['xy']):q['basis'] for q in saved['recipe']['initialization']}
        return restored,init,dict(saved['solver'],reused_stage=str(p.relative_to(central.ROOT)),reused_sha256=central.study.sha(p))
    required,stage,qi,pivots,bits=seed_requirements(candidate,kwargs)
    old_path=central.SOURCE/'jobs/0118.json';old=central.read(old_path)
    delta=candidate.frame.origin-complex(*old['origin_xy'])
    pool={(t.basis,t.data) for t in candidate.pool}
    fixed={(t.basis,t.data_set) for t in candidate.fixed.tiles}
    for t in old['construction'][stage]['selected']:
        qs=frozenset(complex(*q)+delta for q in t['data']);key=t['basis'],qs
        if key in pool|fixed and key not in required:
            if key in fixed or _reduce(bits(*key),pivots):required.append(key)
    kwargs['required_checks']=required
    result,init,info=solve_extended(candidate,time_limit=180,**kwargs)
    info.update(full_template_required_checks=len(required),local_template_job=118)
    if result is not None:
        central.study.atlas.write(OUT/'stages'/f'{int(candidate.frame.origin.real)}_{int(candidate.frame.origin.imag)}_third_recipe.json',
            dict(recipe=central.study.atlas.recipe(result,init),solver=info,diagnosis=result.diagnose()))
    return result,init,info


def worker(job):
    import ic_site_atlas_cryptosat_20261126 as backend
    backend.solve_native=solve_full_template
    central.OUT=OUT
    row=central.run_probe(job)
    row['adapter_sha256']=central.study.sha(Path(__file__))
    central.study.atlas.write(OUT/'probes'/f'{job:04d}.json',row)
    return row


def test_complete_template_search():
    with multiprocessing.get_context('spawn').Pool(2) as pool:
        rows=list(pool.imap_unordered(worker,[282,430]))
    assert all(r['completed'] for r in rows)
    central.study.atlas.write(OUT/'summary.json',dict(completed=True,rows=rows,
        passed_jobs=[r['job'] for r in rows if r['passed']]))
