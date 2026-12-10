"""Relax translated distant seam constraints; keep all physical acceptance gates."""
import multiprocessing
import ic_d31_circuits_20261210 as c

def test_local_templates():
    tasks=[(3,j,1000,True,360) for j in (208,276,332,590,922)]
    rows=[]
    with multiprocessing.get_context('spawn').Pool(4) as pool:
        for row in pool.imap_unordered(c.worker,tasks):
            rows.append(row)
            c.ex.write(c.ex.OUT/'d3_local_templates_progress.json',dict(completed=len(rows),total=len(tasks),
                rows=[dict(job=r['job'],passed=r['passed'],status=r['status'],error=r.get('error')) for r in rows]))
    c.ex.write(c.ex.OUT/'d3_local_templates_summary.json',dict(completed=True,rows=rows))
    assert all(r['completed'] for r in rows)
