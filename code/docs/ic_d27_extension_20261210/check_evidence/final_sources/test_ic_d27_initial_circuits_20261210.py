import multiprocessing
import ic_d27_circuits_20261210 as c

def test_initial_circuits():
    tasks=[]
    for d in (3,5):
        inv=c.ex.read(c.ex.OUT/f'd{d}_D27/inventory.json')
        for origin in ([[0,0],[6,6],[8,0]] if d==3 else [[0,0],[6,-6],[8,-6],[24,-2]]):
            matches=[j for j in inv['jobs'] if j['origin_xy']==origin and not j['reflected_allocation']]
            assert len(matches)==1
            tasks.append((d,matches[0]['job'],0,False,120))
    rows=[]
    with multiprocessing.get_context('spawn').Pool(4,maxtasksperchild=1) as pool:
        for row in pool.imap_unordered(c.worker,tasks):
            rows.append(row)
            c.ex.write(c.ex.OUT/'initial_circuits_progress.json',dict(completed=len(rows),total=len(tasks),
                rows=[dict(d=r['d'],job=r['job'],origin=r['origin_xy'],passed=r['passed'],status=r['status'],error=r.get('error')) for r in rows]))
    assert all(r['completed'] for r in rows)
    c.ex.write(c.ex.OUT/'initial_circuits_summary.json',dict(completed=True,rows=rows))
