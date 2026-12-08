"""Search and independently check a full-rank RGB basis of the same code."""
import json
import gen
import ic_corner_inclusive_20261126 as study
from cultiv._construction._inplace_projected_graft import make_projected_graft
from cultiv._construction._inplace_colored_basis import colored_basis
from cultiv._construction._anchored_matchable import assign_seam_colors
from cultiv._construction._anchored_graft import AnchoredGraftCandidate
from test_ic_inplace_direct_escape_20261208 import OUT,write


def test_colored_basis():
    study.configure();j=json.loads((OUT/'contract.json').read_text())['jobs']['d3_D15_j0075']['input'];A=study.allocation(15)
    g=make_projected_graft(3,15,complex(*j['origin_xy']),A,seed=5)
    c,info=colored_basis(g.grown,time_limit=240,pool_limit=500,fix_far_bipartition=True)
    row=dict(search=info,found=c is not None,physical_accepted=False)
    if c:
        candidate=AnchoredGraftCandidate(g.target,g.initial,c,tuple(sorted(c.data_set,key=lambda q:(q.real,q.imag))),[],[],g.frame,(),3,15)
        colors,ci=assign_seam_colors(candidate,time_limit=10);row['independent_coloring']=ci
        row['checks']=[dict(basis=t.basis,data_xy=[[q.real,q.imag] for q in t.data_set],measure_xy=[t.measure_qubit.real,t.measure_qubit.imag],flags=sorted(t.flags)) for t in c.tiles]
    write(OUT/'projected_graft/colored_basis.json',row)
