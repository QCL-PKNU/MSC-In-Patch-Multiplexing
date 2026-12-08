"""Constructively enforce detection of every single preparation fault."""
import json
import ic_corner_inclusive_20261126 as study
import cultiv._construction._anchored_graft as algebra
from cultiv._construction._inplace_projected_graft import make_projected_graft
from cultiv._construction._inplace_preparation_patterns import solve_fault_detecting_preparation
from cultiv._construction._inplace_transition_diagnostic import preparation_fault_screen
from test_ic_inplace_direct_escape_20261208 import OUT,write


def test_robust_preparation():
    study.configure();jobs=json.loads((OUT/'contract.json').read_text())['jobs'];rows=[]
    for key,seed in [('d3_D15_j0075',5),('d5_D15_j0119',2)]:
        j=jobs[key]['input'];d,D=j['d'],j['D'];g=make_projected_graft(d,D,complex(*j['origin_xy']),study.allocation(D),seed=seed)
        c=algebra.AnchoredGraftCandidate(g.target,g.initial,g.grown,tuple(sorted(g.grown.data_set,key=lambda q:(q.real,q.imag))),[],[],g.frame,(),d,D)
        preferred={q:'Z' if (q-g.frame.origin).imag<0 else 'X' for q in set(c.data)-c.initial.data_set}
        init,info=solve_fault_detecting_preparation(c,preferred,time_limit=120)
        row=dict(key=key,seed=seed,solver=info,physical_accepted=False);rows.append(row)
        if init:
            row['preparation']=[dict(xy=[q.real,q.imag],basis=b) for q,b in init.items()]
            row['ideal_screen']=preparation_fault_screen(c,init)
            assert not row['ideal_screen']['undetected_preparation_logicals']
        write(OUT/'robust_preparation.json',rows)
    assert rows
