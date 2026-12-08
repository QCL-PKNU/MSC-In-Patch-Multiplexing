"""Independent warm-started SCIP check of the new d5 packing bounds."""
import json
import math
import os
from pathlib import Path
import sys
import time

import pytest
sys.path.insert(0, '/tmp/ic-capacity-scip-20261126')
from pyscipopt import Model, quicksum
from cultiv import ic_distance_comparison as cmp

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'code/docs/ic_distance_comparison_20261126'


@pytest.mark.parametrize('D', (15,19,23))
def test_independent_bounds(D):
    previous=json.loads((OUT/f'd5_D{D}_packing.json').read_text())
    candidates=cmp.placements(5,D)
    model=Model('d5_same_hardware')
    log=Path(os.environ['COLLAB_METRICS_FILE']).parent/f'd5_D{D}_scip.log'
    model.setLogfile(str(log))
    model.hideOutput()
    model.setRealParam('limits/time',600. if D==23 else 60.)
    model.setRealParam('limits/absgap',.999999)
    model.setIntParam('parallel/maxnthreads',1)
    xs=[model.addVar(vtype='B',name=f'IC{i}') for i in range(len(candidates))]
    by_q={q:[] for q in cmp.existing_allocation(D)}
    for i,(_,support) in enumerate(candidates):
        for q in support:by_q[q].append(i)
    for q in sorted(by_q,key=cmp.order):
        model.addCons(quicksum(xs[i] for i in by_q[q])<=1)
    model.setObjective(quicksum(xs),'maximize')
    sol=model.createSol()
    for p in previous['placements']:
        model.setSolVal(sol,xs[p['candidate_index']],1)
    assert model.addSol(sol,free=True)
    model.writeProblem(str(OUT/f'd5_D{D}_packing.cip'))
    start=time.monotonic()
    model.optimize()
    sol=model.getBestSol()
    values=[model.getSolVal(sol,x) for x in xs]
    assert all(abs(v-round(v))<1e-5 for v in values)
    ids=[i for i,v in enumerate(values) if v>.5]
    row=cmp.pack_record(5,D,ids)
    row.update(upper_bound=min(previous['upper_bound'],math.floor(model.getDualbound()+1e-6)),
        solver='SCIP 10 / PySCIPOpt 6.3.0', solver_status=str(model.getStatus()),
        elapsed_seconds=time.monotonic()-start, log_path=str(log),
        previous_solver_upper_bound=previous['upper_bound'],
        independent_solver_upper_bound=math.floor(model.getDualbound()+1e-6))
    row['proven_optimal']=row['lower_bound']==row['upper_bound']
    assert row['lower_bound']>=previous['lower_bound']
    (OUT/f'd5_D{D}_independent_packing.json').write_text(json.dumps(row,indent=2)+'\n')
    (log.parent/f'd5_D{D}_independent_packing.json').write_text(json.dumps(row,indent=2)+'\n')

