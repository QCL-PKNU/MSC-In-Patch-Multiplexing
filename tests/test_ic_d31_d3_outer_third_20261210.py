"""Reuse a newly validated D31 seam along the same diagonal boundary."""
import multiprocessing
import ic_d31_reuse_seams_20261210 as reuse
c=reuse.c

def test_outer_third():
    tasks=[]
    for job in (1353,1365,1475,1554):
        source=(c.ex.ROOT/'code/docs/ic_d3_d23_central_escape_20261209/validation/d3_D23/jobs/0282.json'
            if job==1353 else c.ex.OUT/'attempts/d3/j1040_t0_free/result.json')
        tasks.append((job,c.ex.OUT/f'attempts/d3/j{job:04d}_t0_free/first_recipe.json',source,None,3000,900))
    rows=[]
    with multiprocessing.get_context('spawn').Pool(4) as pool:
        for row in pool.imap_unordered(reuse.worker,tasks):
            rows.append(row)
            c.ex.write(c.ex.OUT/'d3_outer_third_progress.json',dict(completed=len(rows),total=len(tasks),
                rows=[dict(job=r['job'],passed=r['passed'],status=r['status'],error=r.get('error')) for r in rows]))
    c.ex.write(c.ex.OUT/'d3_outer_third_summary.json',dict(completed=True,rows=rows))
    assert all(r['completed'] for r in rows)
