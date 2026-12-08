"""Count existing measurement constraints, without adding or relabeling detectors."""
import json
import os
from pathlib import Path
from cultiv.direct_graft_escape import make_direct_graft_escape
from cultiv._construction._simultaneous_three_boundary import simultaneous_example
from cultiv._construction._anchored_graft import _rank


def test_determined_measurement_constraint_inventory():
    rows=[]
    for label,e in [('corner',make_direct_graft_escape(kind='corner')),
                    ('staged',make_direct_graft_escape(kind='interior')),
                    ('simultaneous',simultaneous_example())]:
        c=e.circuit.flattened();measurements=0;det=[];obs={}
        import stim
        for inst in c:
            if inst.name in ('DETECTOR','OBSERVABLE_INCLUDE'):
                mask=0
                for t in inst.targets_copy():mask ^= 1 << (measurements+t.value)
                if inst.name=='DETECTOR':det.append(mask)
                else:
                    index=int(inst.gate_args_copy()[0]);obs[index]=obs.get(index,0)^mask
            else:
                one=stim.Circuit();one.append(inst);measurements+=one.num_measurements
        rank=_rank(det+list(obs.values()))
        determined=c.count_determined_measurements()
        rows.append(dict(kind=label,measurements=measurements,detectors=c.num_detectors,
            detector_rank=_rank(det),detector_and_observable_rank=rank,
            determined_measurements=determined,unrepresented_constraint_count=determined-rank))
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/'simultaneous_detector_inventory.json').write_text(json.dumps(rows,indent=2)+'\n')
    assert all(r['unrepresented_constraint_count']>=0 for r in rows)
