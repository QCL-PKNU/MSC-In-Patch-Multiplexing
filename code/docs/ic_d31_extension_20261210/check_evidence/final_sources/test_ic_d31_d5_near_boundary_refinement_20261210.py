"""Keep physical criteria while trying edge guidance and unrestricted seam selection."""
import multiprocessing
import ic_d31_circuits_20261210 as c

def worker(rank):
    if rank==-1:return c.worker((5,468,-1,True,900))
    source=c.ex.ROOT/'code/docs/ic_d27_extension_20261210/validation/d5_D27/jobs/0038.json'
    row=c.ex.read(source)
    assert row['completed'] and row['passed']
    old=c.ranked_sources;c.ranked_sources=lambda _:[(source,row)]
    try:return c.worker((5,468,8000,True,900))
    finally:c.ranked_sources=old

def test_near_boundary_refinement():
    rows=[]
    with multiprocessing.get_context('spawn').Pool(2) as pool:
        for row in pool.imap_unordered(worker,[-1,8000]):
            rows.append(row)
            c.ex.write(c.ex.OUT/'d5_near_boundary_refinement_progress.json',dict(completed=len(rows),total=2,
                rows=[dict(tag=r['tag'],passed=r['passed'],status=r['status']) for r in rows]))
    c.ex.write(c.ex.OUT/'d5_near_boundary_refinement_summary.json',dict(completed=True,rows=rows))
    assert all(r['completed'] for r in rows)
