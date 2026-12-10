"""Complete a D23 interior using compatible translated d5 seam templates."""
import multiprocessing
from pathlib import Path
import test_ic_d5_spaced_probes_20261209 as probes
from test_ic_d3_d23_central_refine_20261209 import solve_extended
from cultiv._construction._anchored_graft import _add,_reduce
main=probes.main
study=main.study
TEMPLATE=151

def solve_template(candidate,*,time_limit=180,**kwargs):
    source=main.source(23)/'jobs'/f'{TEMPLATE:04d}.json';old=main.read(source)
    delta=candidate.frame.origin-complex(*old['origin_xy']);qi={q:i for i,q in enumerate(candidate.data)};n=len(qi)
    def bits(b,qs):return sum(1<<qi[q] for q in qs)<<(n if b=='Z' else 0)
    pivots={}
    for t in candidate.fixed.tiles:
        if t.data_set:_add(bits(t.basis,t.data_set),pivots)
    final=study.atlas.ablate_reference_graft(candidate)
    final_checks=[(t.basis,t.data_set) for t in final.fixed.tiles if t.data_set]
    pool={(t.basis,t.data) for t in candidate.pool if not any(t.basis!=b and len(t.data&qs)%2 for b,qs in final_checks)}
    fixed={(t.basis,t.data_set) for t in candidate.fixed.tiles}
    required=list(kwargs.pop('required_checks',()))
    for t in old['construction']['first_recipe']['selected']:
        qs=frozenset(complex(*q)+delta for q in t['data']);key=t['basis'],qs
        if key in pool|fixed and key not in required:
            if key in fixed or _reduce(bits(*key),pivots):required.append(key)
    result,init,info=solve_extended(candidate,time_limit=time_limit,required_checks=required,**kwargs)
    info.update(template_job=TEMPLATE,template_source_sha256=study.sha(source),compatible_required_checks=len(required))
    return result,init,info

def worker(template):
    global TEMPLATE
    TEMPLATE=template;probes.OUT=main.OUT/f'templates/{template}';probes.solve_extended=solve_template
    row=probes.worker((23,519));row['template_adapter_sha256']=study.sha(Path(__file__))
    study.atlas.write(probes.OUT/'d5_D23/0519.json',row)
    return row

def test_template_search():
    with multiprocessing.get_context('spawn').Pool(2) as pool:rows=list(pool.imap_unordered(worker,[151,77]))
    assert all(r['completed'] for r in rows)
    study.atlas.write(main.OUT/'templates/summary.json',dict(completed=True,rows=rows,passed=sum(r['passed'] for r in rows)))
