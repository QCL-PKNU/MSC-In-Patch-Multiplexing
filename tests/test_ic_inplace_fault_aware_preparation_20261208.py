"""Exact signed circuit cross-check of syndrome-complete robust preparations."""
import json
import ic_corner_inclusive_20261126 as study
import cultiv._construction._anchored_graft as algebra
from cultiv._construction._inplace_projected_graft import make_projected_graft
from cultiv._construction._inplace_preparation_solver import solve_preparation
from cultiv._construction._inplace_transition_diagnostic import preparation_fault_screen
from test_ic_inplace_direct_escape_20261208 import OUT,write


def worker(key,seed,dual):
    study.configure();j=json.loads((OUT/'contract.json').read_text())['jobs'][key]['input'];d,D=j['d'],j['D']
    g=make_projected_graft(d,D,complex(*j['origin_xy']),study.allocation(D),seed=seed,dual_core=dual)
    c=algebra.AnchoredGraftCandidate(g.target,g.initial,g.grown,tuple(sorted(g.grown.data_set,key=lambda q:(q.real,q.imag))),[],[],g.frame,(),d,D)
    ref={q:'Z' if (q-g.frame.origin).imag<0 else 'X' for q in set(c.data)-g.initial.data_set}
    if dual:ref={q:'Z' if b=='X' else 'X' for q,b in ref.items()}
    init,info=solve_preparation(c,ref,time_limit=180)
    row=dict(key=key,seed=seed,dual=dual,solver=info,physical_accepted=False)
    if init:
        row['preparation']=[dict(xy=[q.real,q.imag],basis=b) for q,b in init.items()]
        row['screen']=preparation_fault_screen(c,init,input_data_errors=True)
        assert not row['screen']['undetected_preparation_logicals']
    write(OUT/'fault_aware_preparation'/f'{key}_dual{int(dual)}.json',row)
    return row


def test_fault_aware_preparation():
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    with ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork')) as pool:
        futures=[pool.submit(worker,*j) for j in [('d3_D15_j0075',5,True),('d5_D15_j0119',2,False)]]
        rows=[f.result() for f in futures]
    assert len(rows)==2
