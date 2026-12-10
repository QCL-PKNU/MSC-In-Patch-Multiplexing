import multiprocessing
import ic_d27_circuits_20261210 as c

def test_d5_free_initialization_search():
    tasks=[(5,j,rank,True,360) for j in (257,871) for rank in (0,1)]
    rows=[]
    with multiprocessing.get_context('spawn').Pool(4) as pool:
        for row in pool.imap_unordered(c.worker,tasks):
            rows.append(row)
            c.ex.write(c.ex.OUT/'d5_refinement_progress.json',dict(completed=len(rows),total=len(tasks),
                rows=[dict(job=r['job'],tag=r['tag'],passed=r['passed'],status=r['status'],error=r.get('error')) for r in rows]))
    assert all(r['completed'] for r in rows)
    c.ex.write(c.ex.OUT/'d5_refinement_summary.json',dict(completed=True,rows=rows))
