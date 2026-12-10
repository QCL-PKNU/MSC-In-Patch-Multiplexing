"""Physical circuits for the separately filtered D31 d5 geometry proposal."""
import multiprocessing
from pathlib import Path
import ic_d31_circuits_20261210 as c

def worker(jobid):
    job=next(j for j in c.ex.read(c.ex.OUT/'d5_D31/inventory.json')['jobs'] if j['job']==jobid)
    origin=complex(*job['origin_xy'])
    choices=c.ranked_sources(job)
    for p in sorted((c.ex.OUT/'attempts/d5').glob('*/result.json')):
        row=c.ex.read(p)
        if row.get('completed') and row.get('passed') and row.get('construction',{}).get('first_recipe'):
            choices.append((p,row))
    choices.sort(key=lambda x:(x[1].get('location_class')!=job['location_class'],
        abs(origin-complex(*x[1]['origin_xy'])), -x[1]['D'],str(x[0])))
    old=c.ranked_sources
    c.ranked_sources=lambda _:choices
    try:return c.worker((5,jobid,6000,True,900))
    finally:c.ranked_sources=old

def test_filtered_proposal_circuits():
    proposal=c.ex.read(c.ex.OUT/'filtered_geometry/proposals/d5_D31.json')
    existing={}
    for p in sorted((c.ex.OUT/'attempts/d5').glob('*/result.json')):
        r=c.ex.read(p)
        if r.get('completed') and r.get('passed'):existing[r['job']]=str(p.relative_to(c.ex.ROOT))
    tasks=[j for j in proposal['canonical_jobs'] if j not in existing]
    rows=[]
    with multiprocessing.get_context('spawn').Pool(min(5,max(1,len(tasks)))) as pool:
        for r in pool.imap_unordered(worker,tasks):
            rows.append(r)
            c.ex.write(c.ex.OUT/'d5_filtered_circuits_progress.json',dict(completed=len(rows),total=len(tasks),
                existing=existing,rows=[dict(job=x['job'],passed=x['passed'],status=x['status']) for x in rows]))
    c.ex.write(c.ex.OUT/'d5_filtered_circuits_summary.json',dict(completed=True,existing=existing,rows=rows,
        proposal_sha256=c.ex.study.sha(c.ex.OUT/'filtered_geometry/proposals/d5_D31.json'),
        driver_sha256=c.ex.study.sha(Path(__file__))))
    assert all(r['completed'] for r in rows)
