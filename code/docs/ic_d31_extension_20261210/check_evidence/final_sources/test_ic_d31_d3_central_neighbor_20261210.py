"""Use the newly audited nearby D31 central seam, retaining each original first stage."""
import multiprocessing
import ic_d31_reuse_seams_20261210 as reuse
c=reuse.c

def test_central_neighbor_seams():
    source=c.ex.OUT/'attempts/d3/j0922_t3000_free/result.json'
    tasks=[(job,c.ex.OUT/f'attempts/d3/j{job:04d}_t0_free/first_recipe.json',source,None,9000,1200)
           for job in (1210,1353)]
    rows=[]
    with multiprocessing.get_context('spawn').Pool(2) as pool:
        for row in pool.imap_unordered(reuse.worker,tasks):
            rows.append(row)
            c.ex.write(c.ex.OUT/'d3_central_neighbor_progress.json',dict(completed=len(rows),total=2,
                rows=[dict(job=r['job'],passed=r['passed'],status=r['status']) for r in rows]))
    c.ex.write(c.ex.OUT/'d3_central_neighbor_summary.json',dict(completed=True,rows=rows))
    assert all(r['completed'] for r in rows)
