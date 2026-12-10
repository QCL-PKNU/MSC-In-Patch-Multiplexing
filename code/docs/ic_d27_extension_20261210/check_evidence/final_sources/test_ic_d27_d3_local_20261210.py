import multiprocessing
import ic_d27_circuits_20261210 as c

def test_local_first_then_full_third():
    layout=c.ex.read(c.ex.OUT/'layouts/d3_D27.json')
    inv=c.ex.read(c.ex.OUT/'d3_D27/inventory.json');jobs={j['job']:j for j in inv['jobs']}
    tasks=[]
    for j in layout['canonical_jobs']:
        job=jobs[j]
        if job['location_class']!='interior':continue
        choices=c.ranked_sources(job)
        rank=next(i for i,(_,r) in enumerate(choices) if r['D']==23 and r['origin_xy']==[10,2])
        tasks.append((3,j,1000+rank,False,240))
    rows=[]
    with multiprocessing.get_context('spawn').Pool(4) as pool:
        for row in pool.imap_unordered(c.worker,tasks):
            rows.append(row)
            c.ex.write(c.ex.OUT/'d3_local_progress.json',dict(completed=len(rows),total=len(tasks),
                rows=[dict(job=r['job'],tag=r['tag'],passed=r['passed'],status=r['status'],error=r.get('error')) for r in rows]))
    assert all(r['completed'] for r in rows)
    c.ex.write(c.ex.OUT/'d3_local_summary.json',dict(completed=True,rows=rows))
