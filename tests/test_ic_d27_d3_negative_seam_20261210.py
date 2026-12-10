"""Try the existing negative-offset seam without changing the measurements."""
import multiprocessing
import ic_d27_circuits_20261210 as c

def test_negative_offset_template():
    jobs={j['job']:j for j in c.ex.read(c.ex.OUT/'d3_D27/inventory.json')['jobs']}
    tasks=[]
    for j in [268,330,493]:
        choices=c.ranked_sources(jobs[j])
        rank=next(i for i,(_,r) in enumerate(choices) if r['D']==19 and r['origin_xy']==[8,-2])
        tasks.append((3,j,1000+rank,True,360))
    rows=[]
    with multiprocessing.get_context('spawn').Pool(3) as pool:
        for row in pool.imap_unordered(c.worker,tasks):
            rows.append(row)
            c.ex.write(c.ex.OUT/'d3_negative_progress.json',dict(completed=len(rows),total=len(tasks),
                rows=[dict(job=r['job'],tag=r['tag'],passed=r['passed'],status=r['status']) for r in rows]))
    assert all(r['completed'] for r in rows)
    c.ex.write(c.ex.OUT/'d3_negative_summary.json',dict(completed=True,rows=rows))
