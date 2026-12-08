"""Audit actual gate supports before deciding any new physical construction."""
import json
import os
from pathlib import Path
from cultiv import ic_distance_comparison as cmp

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'code/docs/ic_distance_comparison_20261126'


def test_actual_reference_support():
    rows=[]
    for d in (3,5):
        for D in (15,19,23):
            site=cmp.make_positioned_escape(dcolor=d,dsurface=D,frame=cmp.SiteFrame(),r_growing=d,r_end=2)
            circuit=site.connected_circuit().flattened()
            coordinates={i:complex(*p[:2]) for i,p in circuit.get_final_qubit_coordinates().items()}
            annotations={'QUBIT_COORDS','DETECTOR','OBSERVABLE_INCLUDE','SHIFT_COORDS','TICK'}
            active=set()
            operations={}
            for inst in circuit:
                if inst.name in annotations:continue
                for target in inst.targets_copy():
                    if target.is_qubit_target or target.is_x_target or target.is_y_target or target.is_z_target:
                        q=coordinates[target.value];active.add(q)
                        operations.setdefault(q,set()).add(inst.name)
            available=cmp.existing_allocation(D)
            missing=active-available
            rows.append(dict(d=d,D=D,declared=len(site.required_qubits),active=len(active),
                missing_active=[dict(xy=[q.real,q.imag],operations=sorted(operations[q])) for q in sorted(missing,key=cmp.order)]))
    (OUT/'actual_reference_support.json').write_text(json.dumps(rows,indent=2)+'\n')
    (Path(os.environ['COLLAB_METRICS_FILE']).parent/'actual_reference_support.json').write_text(json.dumps(rows,indent=2)+'\n')

