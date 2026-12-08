import json
import math
import os
import sys
import time
from pathlib import Path
import pytest
sys.path.insert(0,'/tmp/ic-capacity-scip-20261126')
pytest.importorskip('pyscipopt',reason='optional packing diagnostic; see report for pinned solver installation')
from pyscipopt import Model,quicksum
from cultiv.ic_capacity import existing_allocation,enumerate_placements,order,xy


@pytest.mark.parametrize('D',[15,19,23])
def test_scip(D):
    root=Path(__file__).resolve().parents[1]
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    name='20261126-095728-327441/pytest-outer-diagnostic/packing_D15.json' if D==15 else f'20261126-100044-479553/pytest-outer-diagnostic/symmetric_D{D}.json'
    packing=json.loads((root/'.collab/checks'/name).read_text())
    avail=existing_allocation(D);candidates=enumerate_placements(avail)
    model=Model('IC_packing');model.setLogfile(str(out/f'scip_D{D}.log'))
    model.setRealParam('limits/time',600.)
    model.setRealParam('limits/absgap',.999999)
    xs=[model.addVar(vtype='B',name=f'IC{i}') for i in range(len(candidates))]
    by_q={q:[] for q in avail}
    for i,(_,s) in enumerate(candidates):
        for q in s:by_q[q].append(i)
    for q in sorted(avail,key=order):model.addCons(quicksum(xs[i] for i in by_q[q])<=1)
    model.setObjective(quicksum(xs),'maximize')
    sol=model.createSol()
    for p in packing['placements']:model.setSolVal(sol,xs[p['candidate_index']],1)
    assert model.addSol(sol,free=True)
    start=time.monotonic();model.optimize();sol=model.getBestSol()
    assert sol is not None
    values=[model.getSolVal(sol,x) for x in xs]
    assert all(abs(v-round(v))<1e-5 for v in values)
    ids=[i for i,v in enumerate(values) if v>.5]
    used=set()
    for i in ids:
        assert not used&candidates[i][1];used.update(candidates[i][1])
    upper=math.floor(model.getDualbound()+1e-6)
    r=dict(D=D,d1=3,allocation_qubits=len(avail),allocation_xy=xy(avail),qubits_per_IC=15,
        candidate_count=len(candidates),lower_bound=len(ids),upper_bound=upper,proven_optimal=len(ids)==upper,
        solver='SCIP via pyscipopt 6.3.0',solver_status=str(model.getStatus()),elapsed_seconds=time.monotonic()-start,
        placements=[dict(candidate_index=i,origin=[candidates[i][0].origin.real,candidates[i][0].origin.imag],
            quarter_turns=next(t for t in range(4) if 1j**t==candidates[i][0].x_axis),
            reflected=candidates[i][0].reflected,support_xy=xy(candidates[i][1])) for i in ids])
    (out/f'scip_D{D}.json').write_text(json.dumps(r,indent=2)+'\n')
    assert len(ids)>=len(packing['placements'])
