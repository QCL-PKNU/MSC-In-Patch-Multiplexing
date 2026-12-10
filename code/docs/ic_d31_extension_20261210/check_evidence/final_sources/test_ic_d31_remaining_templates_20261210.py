"""Additional existing-template searches for unresolved D31 circuits."""
import multiprocessing
import ic_d31_reuse_seams_20261210 as reuse
c=reuse.c

def worker(d):
    if d==5:return c.worker((5,957,1000,True,900))
    return reuse.worker((922,c.ex.OUT/'attempts/d3/j0922_t1000_free/first_recipe.json',
        c.ex.ROOT/'code/docs/ic_d3_d23_central_escape_20261209/validation/d3_D23/jobs/0282.json',
        None,3000,1800))

def test_remaining_templates():
    with multiprocessing.get_context('spawn').Pool(2) as pool:
        rows=list(pool.imap_unordered(worker,[3,5]))
    c.ex.write(c.ex.OUT/'remaining_templates_summary.json',dict(completed=True,rows=rows))
    assert all(r['completed'] for r in rows)
