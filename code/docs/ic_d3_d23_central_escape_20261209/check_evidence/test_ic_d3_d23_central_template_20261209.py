"""Seed central seams with a translated, validated local connection pattern.

Only the allowed one/two-ancilla stabilizer pool is used. Boundary completion
is solved at the full D23 size, with the original input syndrome, k=1, signed
channel and fault gates. Translation is of the design before IC, not a state
transport operation. Rejected template choices are never no-go certificates.
"""
import multiprocessing
from pathlib import Path

import test_ic_d3_d23_central_escape_20261209 as central
from test_ic_d3_d23_central_refine_20261209 import solve_extended


def solve_template(candidate, *, time_limit=120, **kwargs):
    source=central.SOURCE/'jobs/0118.json'
    old=central.read(source)
    stage='third_recipe' if kwargs.get('final_fixed_candidate') is not None else 'first_recipe'
    delta=candidate.frame.origin-complex(*old['origin_xy'])
    pool={(t.basis,t.data) for t in candidate.pool}
    fixed={(t.basis,t.data_set) for t in candidate.fixed.tiles}
    required=list(kwargs.pop('required_checks',()))
    for t in old['construction'][stage]['selected']:
        support=frozenset(complex(*q)+delta for q in t['data'])
        key=(t['basis'],support)
        # A local seam template; all distant connections remain free.
        distance=min(abs((q-a).real)+abs((q-a).imag) for q in support for a in candidate.initial.data_set)
        if distance<=4 and key in pool|fixed and key not in required:
            required.append(key)
    result,init,info=solve_extended(candidate,time_limit=time_limit,required_checks=required,**kwargs)
    info.update(local_template_source=str(source.relative_to(central.ROOT)),
                local_template_sha256=central.study.sha(source),local_template_stage=stage,
                required_template_and_original_checks=len(required))
    return result,init,info


def worker(job):
    import ic_site_atlas_cryptosat_20261126 as backend
    backend.solve_native=solve_template
    central.OUT=central.OUT/'template'
    row=central.run_probe(job)
    row['adapter_sha256']=central.study.sha(Path(__file__))
    central.study.atlas.write(central.OUT/'probes'/f'{job:04d}.json',row)
    return row


def test_template_central_search():
    with multiprocessing.get_context('spawn').Pool(2) as pool:
        rows=list(pool.imap_unordered(worker,[282,430]))
    assert all(r['completed'] for r in rows)
    central.study.atlas.write(central.OUT/'template/summary.json',dict(completed=True,rows=rows,
        passed_jobs=[r['job'] for r in rows if r['passed']]))
