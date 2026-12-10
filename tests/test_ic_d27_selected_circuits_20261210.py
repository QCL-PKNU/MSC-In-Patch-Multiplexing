import multiprocessing
import pytest
import ic_d27_circuits_20261210 as c

@pytest.mark.parametrize('d',[3,5])
def test_selected(d):
    layout=c.ex.read(c.ex.OUT/f'proposals/d{d}_D27.json')
    tasks=[(d,j,0,False,180) for j in layout['canonical_jobs'] if j!=1]
    rows=[]
    with multiprocessing.get_context('spawn').Pool(4) as pool:
        for row in pool.imap_unordered(c.worker,tasks):
            rows.append(row)
            c.ex.write(c.ex.OUT/f'selected_d{d}_progress.json',dict(completed=len(rows),total=len(tasks),
                rows=[dict(job=r['job'],origin=r['origin_xy'],passed=r['passed'],status=r['status'],error=r.get('error')) for r in rows]))
    assert all(r['completed'] for r in rows)
    c.ex.write(c.ex.OUT/f'selected_d{d}_summary.json',dict(completed=True,rows=rows))
