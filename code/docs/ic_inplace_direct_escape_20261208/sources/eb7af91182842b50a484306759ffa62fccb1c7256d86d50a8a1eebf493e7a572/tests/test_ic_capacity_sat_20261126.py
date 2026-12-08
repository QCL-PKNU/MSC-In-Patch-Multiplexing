"""Independent Boolean formulation of the unrestricted packing problem.

Optional diagnostic solver installed in /tmp, not a runtime dependency.
"""
import json
import os
import sys
import time
from pathlib import Path
from threading import Timer
import pytest
sys.path.insert(0,'/tmp/ic-capacity-sat-20261126')
pytest.importorskip('pysat',reason='optional packing diagnostic; see report for pinned solver installation')
from pysat.card import CardEnc,EncType
from pysat.formula import IDPool
from pysat.solvers import Solver
from cultiv.ic_capacity import existing_allocation,enumerate_placements,order,xy


def run_sat(D,target,solver_name='glucose42',encoding=EncType.cardnetwrk,timeout=240):
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    avail=existing_allocation(D);candidates=enumerate_placements(avail)
    vpool=IDPool(start_from=len(candidates)+1)
    supports={q:[] for q in avail}
    for j,(_,s) in enumerate(candidates):
        for q in s:supports[q].append(j+1)
    clauses=[]
    for q in sorted(avail,key=order):
        clauses.extend(CardEnc.atmost(supports[q],bound=1,vpool=vpool,encoding=EncType.seqcounter).clauses)
    clauses.extend(CardEnc.atleast(list(range(1,len(candidates)+1)),bound=target,vpool=vpool,encoding=encoding).clauses)
    result=dict(D=D,target=target,variables=vpool.top,clauses=len(clauses),solver=solver_name,encoding=encoding,sat=None)
    result_path=out/f'sat_D{D}_target{target}.json'
    result_path.write_text(json.dumps(result,indent=2)+'\n')
    start=time.monotonic()
    with Solver(name=solver_name,bootstrap_with=clauses) as solver:
        timer=Timer(timeout,solver.interrupt)
        timer.start()
        try:sat=solver.solve_limited(expect_interrupt=True)
        finally:timer.cancel()
        result.update(sat=sat,elapsed_seconds=time.monotonic()-start,stats=solver.accum_stats())
        if sat:
            model=set(solver.get_model());ids=[i for i in range(len(candidates)) if i+1 in model]
            used=set()
            for i in ids:
                assert not used&candidates[i][1];used.update(candidates[i][1])
            assert len(ids)>=target
            result.update(d1=3,allocation_qubits=len(avail),allocation_xy=xy(avail),qubits_per_IC=15,
                candidate_count=len(candidates),lower_bound=len(ids),
                placements=[dict(candidate_index=i,origin=[candidates[i][0].origin.real,candidates[i][0].origin.imag],
                    quarter_turns=next(t for t in range(4) if 1j**t==candidates[i][0].x_axis),
                    reflected=candidates[i][0].reflected,support_xy=xy(candidates[i][1])) for i in ids])
        if sat is False:result['upper_bound']=target-1
    result_path.write_text(json.dumps(result,indent=2)+'\n')


@pytest.mark.parametrize('D,target',[(15,30),(19,47),(23,69)])
def test_sat(D,target):
    run_sat(D,target)


@pytest.mark.parametrize('D,target',[(15,30),(19,47),(23,69)])
def test_sat_sequential(D,target):
    run_sat(D,target,solver_name='minisat22',encoding=EncType.seqcounter,timeout=240)
