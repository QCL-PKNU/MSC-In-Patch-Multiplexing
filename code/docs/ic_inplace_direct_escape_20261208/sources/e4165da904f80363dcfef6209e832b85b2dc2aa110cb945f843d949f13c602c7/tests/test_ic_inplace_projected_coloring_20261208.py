"""Search equivalent grown measurement bases compatible with the existing decoder."""
import json
import ic_corner_inclusive_20261126 as study
from test_ic_inplace_direct_escape_20261208 import OUT,write
from cultiv._construction._inplace_projected_graft import make_projected_graft,reduce_check_incidence
from cultiv._construction._inplace_surface_ablation import route_changed_checks_generically
from cultiv._construction._inplace_encoded_site_circuit import physical_candidate
from cultiv._construction._anchored_matchable import assign_seam_colors


def test_coloring():
    study.configure();key='d3_D15_j0075';j=json.loads((OUT/'contract.json').read_text())['jobs'][key]['input'];A=study.allocation(15)
    g=make_projected_graft(3,15,complex(*j['origin_xy']),A,seed=5);rows=[]
    for seed in range(80):
        code=route_changed_checks_generically(reduce_check_incidence(g.grown,3,seed=seed,steps=1500))
        row=dict(seed=seed,passed=False);rows.append(row)
        try:
            c=physical_candidate(g,code,A,d=3,D=15)
            colors,info=assign_seam_colors(c,time_limit=5)
            row.update(passed=True,coloring=info)
        except Exception as e:row['error']=repr(e)
        write(OUT/'projected_graft/grown_coloring.json',rows)
        if row['passed']:break
    assert rows
