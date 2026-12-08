"""d5 regular layouts selected jointly with original-k2 Escape witnesses."""
from pathlib import Path
import pytest
import test_ic_edge_first_layout_20261207 as geometry
import test_ic_edge_first_validation_20261207 as v

g=geometry.g
ROOT=g.ROOT
OUT=ROOT/'code/docs/ic_d5_regular_repair_20261207'
LAYOUTS=OUT/'layouts'


@pytest.mark.parametrize('D',[15,19,23])
def test_01_known_k2_layouts(D):
    v.study.configure()
    folder=g.SOURCE/f'd5_D{D}'
    ip=folder/'inventory.json';pp=folder/'packing.json'
    sp=g.SOURCE/f'd3_D{D}/inventory.json'
    before={str(p.relative_to(ROOT)):g.sha(p) for p in (ip,pp,sp)}
    inv,pack,seed_inv=map(g.read,(ip,pp,sp))
    seed=g.support(next(s for s in seed_inv['sites'] if g.original(s,D) and s['turn']==0))
    passed=set(pack['passed_jobs'])
    sites=[s for s in inv['sites'] if s['job'] in passed]
    corners,edges=geometry.regular_edges(sites,D,seed)
    interior=geometry.interior_lattice(sites,corners+edges['selected'],D,seed)
    chosen=corners+edges['selected']+interior['selected']
    allocation=frozenset(complex(*q) for q in inv['allocation_xy'])
    g.check_layout(corners+edges['selected'],allocation,D,seed,c4=True)
    g.check_layout(chosen,allocation,D,seed,c4=False)
    desc=g.describe(chosen,D,seed,passed)
    assert desc['original_corners']==4 and desc['sites_requiring_escape']==0
    r=dict(d=5,D=D,allocation_xy=inv['allocation_xy'],corners=corners,edges=edges,
           interior=interior,layout=desc,source_sha256=before,
           analysis_source_sha256=g.sha(Path(__file__)),
           requires_fresh_full_parallel_validation=True,
           rule='Original four corners; maximum regular edge count among original-k2 audited witnesses; then maximum uniform interior lattice.')
    g.write(LAYOUTS/f'd5_D{D}.json',r)
    jobs={s['job'] for s in chosen}
    g.write(OUT/f'd5_D{D}/plan.json',dict(jobs=[j for j in inv['jobs'] if j['job'] in jobs],
        source_sha256=before,layout_sha256=g.sha(LAYOUTS/f'd5_D{D}.json'),
        counts={k:desc[k] for k in ('N','corner','edge','interior')},
        edge_family=edges['family'],edge_pitch=edges['pitch'],end_gaps=edges['end_gaps'],
        full_IC_only_reference_counts=g.read(v.LAYOUTS/f'd5_D{D}.json')['layout']['N']))
    assert before=={p:g.sha(ROOT/p) for p in before}
    print(D,{k:desc[k] for k in ('N','corner','edge','interior')},
          'edge',edges['family'],edges['pitch'],edges['end_gaps'])
