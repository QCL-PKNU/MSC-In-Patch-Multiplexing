"""Independent stabilizer-span-preserving basis simplification."""
import json
import ic_corner_inclusive_20261126 as study
from test_ic_inplace_direct_escape_20261208 import OUT,write
from cultiv._construction._inplace_projected_graft import make_projected_graft,reduce_check_incidence
from cultiv._construction._inplace_encoded_site import code_rank,exact_graphlike_target_distance


def test_d3_projected_basis():
    study.configure();key='d3_D15_j0075';j=json.loads((OUT/'contract.json').read_text())['jobs'][key]['input'];A=study.allocation(15)
    g=make_projected_graft(3,15,complex(*j['origin_xy']),A,seed=5)
    rows=[]
    for name,code,limit in [('grown',g.grown,3),('final',g.final,2)]:
      for seed in range(8):
        c=reduce_check_incidence(code,limit,seed=seed,steps=1000)
        row=dict(stage=name,seed=seed,rank=code_rank(c),max_degree=max(sum(t.basis==b and q in t.data_set for t in c.tiles) for b in 'XZ' for q in c.data_set))
        if row['max_degree']<=2:row['distances']={b:exact_graphlike_target_distance(c,b)[0] for b in 'XZ'}
        rows.append(row);write(OUT/'projected_graft/basis_reduction.json',rows)
        if row['max_degree']<=limit:break
    assert rows
