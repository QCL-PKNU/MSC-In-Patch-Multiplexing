import ic_site_atlas_20261126 as atlas
from ic_site_atlas_rank_bound_20261126 import bound_from_rows,candidate_bound

def test_algebraic_examples():
    assert bound_from_rows([1],[1])['maximum_commuting_rank_upper']==1
    assert bound_from_rows([1,2],[1,2])['maximum_commuting_rank_upper']==2
    assert bound_from_rows([3],[3])['maximum_commuting_rank_upper']==2
    assert bound_from_rows([1],[2])['maximum_commuting_rank_upper']==2
    assert bound_from_rows([1,1,2,3],[1,2,3])==bound_from_rows([1,2],[1,2])

def test_bound_probe():
    rows=[]
    for d,D,origin in [(3,15,8j*0),(3,23,8+0j),(3,23,10+2j),(3,23,16+0j),(5,19,12+6j),(5,23,12+6j)]:
        A=atlas.cmp.existing_allocation(D)
        first=atlas.make_base(d,D,origin,A)
        r=dict(d=d,D=D,origin_xy=[origin.real,origin.imag],
               first=candidate_bound(first,atlas.ablate_reference_graft(first)))
        if d==3 and origin:
            third=atlas.three_base(D,origin,A)
            r['third']=candidate_bound(third,atlas.ablate_three_boundary(third))
        rows.append(r)
    atlas.write(atlas.OUT/'rank_bound_probe.json',rows)
