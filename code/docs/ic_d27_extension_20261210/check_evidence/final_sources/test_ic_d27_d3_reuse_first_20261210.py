"""Reuse an independently solved D27 first stage, search only the third seam."""
import multiprocessing
import ic_d27_circuits_20261210 as c

def worker(task):
    jobid,mode=task
    jobs={j['job']:j for j in c.ex.read(c.ex.OUT/'d3_D27/inventory.json')['jobs']}
    job=jobs[jobid];origin=complex(*job['origin_xy'])
    oldp=next(p for p,r in c.sources(3) if r['D']==23 and r['origin_xy']==[16,0])
    old=c.ex.read(oldp);delta=origin-complex(*old['origin_xy'])
    firstp=next(p for p in sorted((c.ex.OUT/'attempts/d3').glob(f'j{jobid:04d}_*free/first_recipe.json')))
    first=c.ex.read(firstp)['recipe']
    third=dict(old['construction']['third_recipe']);selected=[]
    for item in third['selected']:
        t=dict(item)
        for key in ('data','ancillas'):
            t[key]=[[z.real,z.imag] for z in (complex(*q)+delta for q in item[key])]
        if mode=='local' and min(abs(complex(*q)-origin) for q in t['data'])>8:continue
        selected.append(t)
    third['selected']=selected
    source=c.ex.OUT/f'reuse_first_templates/j{jobid:04d}_{mode}.json'
    c.ex.write(source,dict(origin_xy=job['origin_xy'],construction=dict(first_recipe=first,third_recipe=third),
        first_source=str(firstp.relative_to(c.ex.ROOT)),first_source_sha256=c.ex.study.sha(firstp),
        third_source=str(oldp.relative_to(c.ex.ROOT)),third_source_sha256=c.ex.study.sha(oldp),
        template_filter=mode,acceptance_constraints_unchanged=True))
    before=c.ranked_sources
    c.ranked_sources=lambda _: [(source,c.ex.read(source))]
    try:return c.worker((3,jobid,2000 if mode=='full' else 3000,True,900))
    finally:c.ranked_sources=before

def test_reuse_first_full_third():
    tasks=[(j,'full') for j in [493,692,790]]
    rows=[]
    with multiprocessing.get_context('spawn').Pool(3) as pool:
        for row in pool.imap_unordered(worker,tasks):
            rows.append(row)
            c.ex.write(c.ex.OUT/'d3_reuse_first_progress.json',dict(completed=len(rows),total=len(tasks),
                rows=[dict(job=r['job'],tag=r['tag'],passed=r['passed'],status=r['status']) for r in rows]))
    assert all(r['completed'] for r in rows)
    c.ex.write(c.ex.OUT/'d3_reuse_first_summary.json',dict(completed=True,rows=rows))
