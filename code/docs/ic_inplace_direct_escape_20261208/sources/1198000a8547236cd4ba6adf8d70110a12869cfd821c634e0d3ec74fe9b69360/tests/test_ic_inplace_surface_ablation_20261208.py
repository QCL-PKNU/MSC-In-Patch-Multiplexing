"""Static ablation design screening, preserving the full D boundary and IC data."""
import json
import ic_corner_inclusive_20261126 as study
from test_ic_inplace_direct_escape_20261208 import OUT,write
from cultiv._construction._inplace_projected_graft import make_projected_graft,reduce_check_incidence
from cultiv._construction._inplace_surface_ablation import surface_ablation_target
from cultiv._construction._inplace_encoded_site import exact_graphlike_target_distance


def test_surface_ablation():
    study.configure();key='d3_D15_j0075';j=json.loads((OUT/'contract.json').read_text())['jobs'][key]['input'];A=study.allocation(15)
    g=make_projected_graft(3,15,complex(*j['origin_xy']),A,seed=5);rows=[]
    for seed in range(12):
        c=surface_ablation_target(g,seed=seed)
        rows.append(dict(seed=seed,distances={b:exact_graphlike_target_distance(c,b) for b in 'XZ'}))
        write(OUT/'projected_graft/surface_ablation.json',rows)
    assert len(rows)==12
