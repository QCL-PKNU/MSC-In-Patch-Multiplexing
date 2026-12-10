"""Translate a newly audited D27 seam along the same lower edge."""
import ic_d27_circuits_20261210 as c

def test_nearby_D27_template():
    job=next(j for j in c.ex.read(c.ex.OUT/'d3_D27/inventory.json')['jobs'] if j['job']==493)
    oldp=c.ex.OUT/'attempts/d3/j0330_t1001_free/result.json';old=c.ex.read(oldp)
    assert old['passed']
    delta=complex(*job['origin_xy'])-complex(*old['origin_xy'])
    firstp=c.ex.OUT/'attempts/d3/j0493_t1001_free/first_recipe.json'
    third=dict(old['construction']['third_recipe']);selected=[]
    for item in third['selected']:
        t=dict(item)
        for key in ('data','ancillas'):
            t[key]=[[z.real,z.imag] for z in (complex(*q)+delta for q in item[key])]
        selected.append(t)
    third['selected']=selected
    source=c.ex.OUT/'reuse_first_templates/j0493_nearby_D27.json'
    c.ex.write(source,dict(origin_xy=job['origin_xy'],construction=dict(
        first_recipe=c.ex.read(firstp)['recipe'],third_recipe=third),
        first_source=str(firstp.relative_to(c.ex.ROOT)),first_source_sha256=c.ex.study.sha(firstp),
        third_source=str(oldp.relative_to(c.ex.ROOT)),third_source_sha256=c.ex.study.sha(oldp),
        acceptance_constraints_unchanged=True))
    before=c.ranked_sources;c.ranked_sources=lambda _: [(source,c.ex.read(source))]
    try:row=c.worker((3,493,4000,True,900))
    finally:c.ranked_sources=before
    assert row['completed']
    c.ex.write(c.ex.OUT/'d3_nearby_summary.json',dict(completed=True,row=row))
