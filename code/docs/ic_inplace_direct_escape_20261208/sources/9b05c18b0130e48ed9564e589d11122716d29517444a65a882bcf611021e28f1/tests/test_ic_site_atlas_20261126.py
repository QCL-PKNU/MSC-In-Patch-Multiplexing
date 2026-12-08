"""Enumerate every contained IC support and audit explicit Escape witnesses."""
import json
import os
from pathlib import Path
from collections import Counter
import multiprocessing
import pytest
import ic_site_atlas_20261126 as atlas

@pytest.mark.parametrize('d,D',[(d,D) for d in (3,5) for D in (15,19,23)])
def test_inventory(d,D):
    r=atlas.inventory(d,D)
    atlas.write(atlas.OUT/f'd{d}_D{D}'/'inventory.json',r)
    summary=dict(d=d,D=D,sites=len(r['sites']),jobs=len(r['jobs']),
                 local_fit=sum(not j['local_missing_xy'] for j in r['jobs']))
    atlas.write(Path(os.environ['COLLAB_METRICS_FILE']).parent/f'inventory_d{d}_D{D}.json',summary)
    print(summary,flush=True)

@pytest.mark.parametrize('d,D',[(d,D) for d in (3,5) for D in (15,19,23)],
                         ids=[f'd{d}_D{D}' for d in (3,5) for D in (15,19,23)])
def test_search(d,D):
    folder=atlas.OUT/f'd{d}_D{D}'
    r=json.loads((folder/'inventory.json').read_text())
    rows=[]
    ctx=multiprocessing.get_context('spawn')
    with ctx.Pool(8 if D==23 else 4) as pool:
        for row in pool.imap_unordered(atlas.worker,r['jobs'],chunksize=1):
            rows.append(row)
            atlas.write(folder/'status.json',dict(d=d,D=D,completed_jobs=len(rows),
                total_jobs=len(r['jobs']),counts=dict(Counter(x['status'] for x in rows))))
    assert len(rows)==len(r['jobs'])
    atlas.write(folder/'search_summary.json',dict(d=d,D=D,completed=True,
        counts=dict(Counter(x['status'] for x in rows)),
        validated_jobs=[x['job'] for x in rows if x['passed']]))

def test_pilot():
    rows=[]
    for d,D,origin in [(3,15,[0,0]),(3,15,[6,6]),(3,15,[8,0]),(3,15,[12,0]),
                       (5,15,[4,0]),(5,15,[6,-2]),(5,19,[12,0]),(5,23,[16,0])]:
        inv=json.loads((atlas.OUT/f'd{d}_D{D}'/'inventory.json').read_text())
        job=next(j for j in inv['jobs'] if j['origin_xy']==origin and not j['reflected_allocation'])
        row=atlas.worker(job)
        rows.append({k:row.get(k) for k in ('d','D','origin_xy','status','error','seconds')})
        atlas.write(atlas.OUT/'pilot.json',rows)
    assert all(r['status']=='validated' for r in rows if r['origin_xy']!=[12,0])

def test_inventory_exhaustive_frames():
    rows=[]
    for d in (3,5):
        for D in (15,19,23):
            inv=json.loads((atlas.OUT/f'd{d}_D{D}'/'inventory.json').read_text())
            actual={(tuple(s['origin_xy']),s['turn'],s['reflected']) for s in inv['sites']}
            raw=set();A=atlas.cmp.existing_allocation(D)
            for reflected in (False,True):
                for turn in range(4):
                    shape={1j**turn*(q.conjugate() if reflected else q) for q in atlas.cmp.footprint(d)}
                    anchor=min(shape,key=atlas.cmp.order)
                    for target in A:
                        o=target-anchor
                        if {o+q for q in shape}<=A:
                            raw.add(((o.real,o.imag),turn,reflected))
            assert raw==actual,(d,D,len(raw),len(actual))
            rows.append(dict(d=d,D=D,all_contained_frames=len(raw),missing_frames=0))
    atlas.write(atlas.OUT/'enumeration_completeness.json',rows)



