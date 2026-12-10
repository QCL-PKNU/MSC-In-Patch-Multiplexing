"""Audit the original corner construction at D31 without changing its protocol."""
import multiprocessing
import ic_d31_circuits_20261210 as c

def test_corner_circuits():
    tasks=[]
    for d in (3,5):
        jobs=c.ex.read(c.ex.OUT/f'd{d}_D31/inventory.json')['jobs']
        j=next(j for j in jobs if j['origin_xy']==[0,0] and not j['reflected_allocation'])
        tasks.append((d,j['job'],0,True,360))
    with multiprocessing.get_context('spawn').Pool(2) as pool:
        rows=list(pool.imap_unordered(c.worker,tasks))
    c.ex.write(c.ex.OUT/'corner_circuits_summary.json',dict(completed=True,rows=rows))
    assert all(r['passed'] for r in rows)
