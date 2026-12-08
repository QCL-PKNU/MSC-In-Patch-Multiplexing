"""Exact packing of every allocation-contained isometry of audited d3 branches."""
import json
import os
from pathlib import Path
import numpy as np
import stim
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from cultiv import ic_distance_comparison as cmp

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'code/docs/ic_distance_comparison_20261126'
BASELINE=ROOT/'code/docs/escape_postselection_fix_20261125/baseline'


def test_d3_audited_isometry_capacity():
    rows=[]
    for D in (15,19,23):
        available=cmp.existing_allocation(D)
        candidates=[];excluded=[]
        for kind,origin in [('corner',0j),('edge',6+6j),('interior',8+0j)]:
            reference=stim.Circuit((BASELINE/f'{kind}_D{D}.stim').read_text())
            required={complex(*p[:2]) for p in reference.get_final_qubit_coordinates().values()}
            for reflected in (False,True):
                for turn in range(4):
                    def transform(q):
                        q=q-(D-1)
                        if reflected:q=q.conjugate()
                        return D-1+1j**turn*q
                    missing={transform(q) for q in required}-available
                    record=dict(kind=kind,turn=turn,reflected=reflected,
                        origin_xy=[transform(origin).real,transform(origin).imag])
                    if missing:
                        excluded.append(dict(**record,missing_qubits=cmp.xy(missing)));continue
                    support={transform(origin+q) for q in cmp.footprint(3)}
                    candidates.append(dict(**record,support=cmp.xy(support)))
        qi={q:i for i,q in enumerate(sorted(available,key=cmp.order))}
        rr=[];cc=[]
        for j,c in enumerate(candidates):
            for p in c['support']:rr.append(qi[complex(*p)]);cc.append(j)
        a=coo_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(qi),len(candidates))).tocsc()
        result=milp(-np.ones(len(candidates)),integrality=np.ones(len(candidates)),
            bounds=Bounds(0,1),constraints=LinearConstraint(a,0,1),
            options={'time_limit':60})
        assert result.success
        selected=np.flatnonzero(result.x>.5).tolist()
        assert (a[:,selected].sum(axis=1)<=1).all()
        rows.append(dict(d=3,D=D,candidate_count=len(candidates),candidates=candidates,
            excluded=excluded,selected=selected,maximum_in_this_family=len(selected),
            optimal=True,scope='all dihedral isometries of the 12 already audited branches; not all possible grafts'))
    data=json.dumps(rows,indent=2)+'\n'
    (OUT/'d3_audited_isometry_capacity.json').write_text(data)
    (Path(os.environ['COLLAB_METRICS_FILE']).parent/'d3_audited_isometry_capacity.json').write_text(data)

