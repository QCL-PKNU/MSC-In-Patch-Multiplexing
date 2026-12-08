"""Geometry ceiling for regular d5 layouts before selecting Escape routes."""
from pathlib import Path
import pytest
import test_ic_d5_complete_20261207 as previous

g=previous.g;geometry=previous.geometry;v=previous.v;ROOT=g.ROOT
OUT=ROOT/'code/docs/ic_d5_transport_layout_20261207'
LAYOUTS=OUT/'layouts'


@pytest.mark.parametrize('D',[15,19,23])
def test_regular_geometry_ceiling(D):
    inv=g.read(g.SOURCE/f'd5_D{D}/inventory.json');pack=g.read(g.SOURCE/f'd5_D{D}/packing.json')
    si=g.read(g.SOURCE/f'd3_D{D}/inventory.json')
    seed=g.support(next(s for s in si['sites'] if g.original(s,D) and s['turn']==0))
    sites=inv['sites'];corners,options=geometry.regular_edges(sites,D,seed,include_candidates=True)
    max_edge=options['max_per_side_without_centering'];seen=set();best=None;trials=[]
    for edge in options['candidates']:
        key=tuple(sorted(s['index'] for s in edge['selected']))
        if edge['n']!=max_edge or key in seen:continue
        seen.add(key)
        interior=geometry.interior_lattice(sites,corners+edge['selected'],D,seed)
        score=(-len(interior['selected']),edge['imbalance'],edge['pitch'] or 0,edge['family'],edge['first'])
        trials.append(dict(edge_indices=list(key),interior_count=len(interior['selected']),imbalance=edge['imbalance']))
        if best is None or score<best[0]:best=(score,edge,interior)
    assert best is not None
    _,edges,interior=best;chosen=corners+edges['selected']+interior['selected']
    A=frozenset(complex(*q) for q in inv['allocation_xy'])
    g.check_layout(corners+edges['selected'],A,D,seed,c4=True)
    g.check_layout(chosen,A,D,seed,c4=False)
    desc=g.describe(chosen,D,seed,set(pack['passed_jobs']))
    r=dict(d=5,D=D,allocation_xy=inv['allocation_xy'],corners=corners,edges=edges,interior=interior,layout=desc,
        geometry_only=True,analysis_source_sha256=g.sha(Path(__file__)),
        rule='Four corners, maximum regular edge count, maximum uniform interior lattice, then minimum edge imbalance.')
    g.write(LAYOUTS/f'd5_D{D}.json',r)
    jobs={s['job'] for s in chosen}
    g.write(OUT/f'd5_D{D}/plan.json',dict(jobs=[j for j in inv['jobs'] if j['job'] in jobs],
        counts={k:desc[k] for k in ('N','corner','edge','interior')},layout_sha256=g.sha(LAYOUTS/f'd5_D{D}.json'),
        edge_candidates_compared=trials))
