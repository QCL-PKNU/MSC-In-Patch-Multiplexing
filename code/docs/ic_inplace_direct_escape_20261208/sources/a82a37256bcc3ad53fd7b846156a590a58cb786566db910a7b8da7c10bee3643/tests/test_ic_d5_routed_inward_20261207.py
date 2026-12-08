"""Regular d5 layouts with reflected endpoint routing after original Escape."""
import math
from pathlib import Path
import pytest
import test_ic_edge_first_layout_20261207 as geometry
import test_ic_edge_first_validation_20261207 as v

g=geometry.g
ROOT=g.ROOT
OUT=ROOT/'code/docs/ic_d5_routed_inward_20261207'
LAYOUTS=OUT/'layouts'


@pytest.mark.parametrize('D',[15,19,23])
def test_01_choose_layout(D):
    v.study.configure()
    ip=g.SOURCE/f'd5_D{D}/inventory.json';pp=g.SOURCE/f'd5_D{D}/packing.json'
    sp=g.SOURCE/f'd3_D{D}/inventory.json';oldlp=v.LAYOUTS/f'd5_D{D}.json'
    hashes={str(p.relative_to(ROOT)):g.sha(p) for p in (ip,pp,sp,oldlp)}
    inv,pack,seed_inv,previous=map(g.read,(ip,pp,sp,oldlp))
    seed=g.support(next(s for s in seed_inv['sites'] if g.original(s,D) and s['turn']==0))
    passed=set(pack['passed_jobs']);allocation=frozenset(complex(*q) for q in inv['allocation_xy'])
    eligible=set();screening=[];refs={}
    for job in inv['jobs']:
        o=complex(*job['origin_xy']);u,w=geometry.uv(o)
        maximum=math.floor(min(D-u,D-w))
        A=allocation if not job['reflected_allocation'] else frozenset(q.conjugate() for q in allocation)
        fits=[]
        if min(u,w)>=0:
            for L in range(maximum,9,-1):
                if L not in refs:refs[L]=v.study.reference(5,L).required_qubits
                if all(q+o in A for q in refs[L]):fits.append(L)
        allowed=bool(fits) or job['job'] in passed
        if allowed:eligible.add(job['job'])
        screening.append(dict(job=job['job'],origin_xy=job['origin_xy'],
            maximum_directional_width=maximum,contained_reference_sizes=fits,
            prior_direct_escape_passed=job['job'] in passed,eligible=allowed))
    sites=[s for s in inv['sites'] if s['job'] in eligible]
    corners,edges=geometry.regular_edges(sites,D,seed)
    interior=geometry.interior_lattice(sites,corners+edges['selected'],D,seed)
    chosen=corners+edges['selected']+interior['selected']
    g.check_layout(corners+edges['selected'],allocation,D,seed,c4=True)
    g.check_layout(chosen,allocation,D,seed,c4=False)
    desc=g.describe(chosen,D,seed,passed)
    record=dict(d=5,D=D,allocation_xy=inv['allocation_xy'],corners=corners,edges=edges,
        interior=interior,layout=desc,source_sha256=hashes,analysis_source_sha256=g.sha(Path(__file__)),geometry_only=True)
    g.write(LAYOUTS/f'd5_D{D}.json',record)
    jobs={s['job'] for s in chosen}
    g.write(OUT/f'd5_D{D}/plan.json',dict(jobs=[j for j in inv['jobs'] if j['job'] in jobs],
        screening=screening,layout_sha256=g.sha(LAYOUTS/f'd5_D{D}.json'),source_sha256=hashes,
        counts={k:desc[k] for k in ('N','corner','edge','interior')},
        previous_counts={k:previous['layout'][k] for k in ('N','corner','edge','interior')}))
    assert hashes=={p:g.sha(ROOT/p) for p in hashes}
