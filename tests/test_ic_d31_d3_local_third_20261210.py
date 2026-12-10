"""Keep solved D31 first seams and search third interfaces with local guidance."""
import multiprocessing
import ic_d31_reuse_seams_20261210 as reuse
c=reuse.c

def test_local_third():
    tasks=[]
    for job in (208,276,332,590,922,1210):
        rank=0 if job==1210 else 1000
        first=c.ex.OUT/f'attempts/d3/j{job:04d}_t{rank}_free/first_recipe.json'
        source=c.ex.ROOT/c.ex.read(first)['solver']['template_source']
        tasks.append((job,first,source,8,2000,900))
    rows=[]
    with multiprocessing.get_context('spawn').Pool(4) as pool:
        for row in pool.imap_unordered(reuse.worker,tasks):
            rows.append(row)
            c.ex.write(c.ex.OUT/'d3_local_third_progress.json',dict(completed=len(rows),total=len(tasks),
                rows=[dict(job=r['job'],passed=r['passed'],status=r['status'],error=r.get('error')) for r in rows]))
    c.ex.write(c.ex.OUT/'d3_local_third_summary.json',dict(completed=True,rows=rows))
    assert all(r['completed'] for r in rows)
