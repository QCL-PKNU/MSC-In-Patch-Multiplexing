"""Preserve all IC syndrome information across the first fixed-D graft."""
import json
import ic_corner_inclusive_20261126 as study
import cultiv._construction._anchored_graft as algebra
from cultiv._construction._inplace_projected_graft import make_projected_graft
from cultiv._construction._inplace_preparation_patterns import solve_syndrome_complete_initialization,initial_syndromes_recoverable
from cultiv._construction._inplace_transition_diagnostic import preparation_fault_screen
from test_ic_inplace_direct_escape_20261208 import OUT,write


def test_complete_syndrome_preparation():
    study.configure();jobs=json.loads((OUT/'contract.json').read_text())['jobs'];rows=[]
    for key,seed,dual in [('d3_D15_j0075',5,True),('d5_D15_j0119',2,False),('d5_D15_j0119',2,True)]:
        j=jobs[key]['input'];d,D=j['d'],j['D'];g=make_projected_graft(d,D,complex(*j['origin_xy']),study.allocation(D),seed=seed,dual_core=dual)
        c=algebra.AnchoredGraftCandidate(g.target,g.initial,g.grown,tuple(sorted(g.grown.data_set,key=lambda q:(q.real,q.imag))),[],[],g.frame,(),d,D)
        init,info=solve_syndrome_complete_initialization(c,time_limit=45)
        row=dict(key=key,seed=seed,dual=dual,solver=info,physical_accepted=False);rows.append(row)
        if init:
            row['preparation']=[dict(xy=[q.real,q.imag],basis=b) for q,b in init.items()]
            row['screen']=preparation_fault_screen(c,init,input_data_errors=True)
        write(OUT/'syndrome_complete_preparation.json',rows)
    assert rows
