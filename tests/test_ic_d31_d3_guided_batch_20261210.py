"""Parallel isolated searches with optional local preparation guidance."""
import multiprocessing
import test_ic_d31_d3_preparation_guided_20261210 as guided
c=guided.c

def test_guided_batch():
    specs=[(1210,'j1475_t3000_free'),(1353,'j0590_t2000_free')]
    tasks=[(job,c.ex.OUT/f'attempts/d3/j{job:04d}_t0_free/first_recipe.json',
        c.ex.OUT/f'attempts/d3/{source}/result.json',6,8,7000,900) for job,source in specs]
    rows=[]
    with multiprocessing.get_context('spawn').Pool(2) as pool:
        for row in pool.imap_unordered(guided.worker,tasks):
            rows.append(row)
            c.ex.write(c.ex.OUT/'d3_guided_batch_progress.json',dict(completed=len(rows),total=2,
                rows=[dict(job=r['job'],passed=r['passed'],status=r['status']) for r in rows]))
    c.ex.write(c.ex.OUT/'d3_guided_batch_summary.json',dict(completed=True,rows=rows))
    assert all(r['completed'] for r in rows)
