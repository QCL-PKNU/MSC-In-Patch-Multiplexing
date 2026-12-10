"""Refine optional seam guidance after complete prior physical audits."""
import multiprocessing
import ic_d31_reuse_seams_20261210 as reuse
c = reuse.c

def test_remaining_refinement():
    specs = [
        (1554, c.ex.OUT/'attempts/d3/j1475_t3000_free/result.json', None),
        (1210, c.ex.OUT/'attempts/d3/j1365_t3000_free/result.json', 8),
        (1353, c.ex.ROOT/'code/docs/ic_d27_extension_20261210/compatible/validation/d3_D27/jobs/0493.json', 8),
    ]
    tasks = [(job, c.ex.OUT/f'attempts/d3/j{job:04d}_t0_free/first_recipe.json', source, radius, 5000, 1800)
             for job, source, radius in specs]
    rows = []
    with multiprocessing.get_context('spawn').Pool(3) as pool:
        for row in pool.imap_unordered(reuse.worker, tasks):
            rows.append(row)
            c.ex.write(c.ex.OUT/'d3_remaining_refinement_progress.json', dict(completed=len(rows), total=len(tasks),
                rows=[dict(job=r['job'], passed=r['passed'], status=r['status'], error=r.get('error')) for r in rows]))
    c.ex.write(c.ex.OUT/'d3_remaining_refinement_summary.json', dict(completed=True, rows=rows))
    assert all(r['completed'] for r in rows)
