"""Resource preparation variations, with all three interfaces opened together."""
import json
import os
from pathlib import Path
import gen
import numpy as np
from cultiv._construction._simultaneous_three_boundary import make_simultaneous_three_boundary_escape
from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
from cultiv._decoding._desaturation_sampler import _DemError


def test_bell_prepared_simultaneous_candidates():
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    rows=[]
    for bridge in (9+2j,8+3j):
        for first in (True,False):
            row=dict(bridge=str(bridge),seam_first=first,scientific_gate_passed=False)
            try:
                c,parts=make_simultaneous_three_boundary_escape(bell_bridge=bridge,seam_first=first)
                row.update(input_channel=parts['input_channel']['quantum_channel_preserved'],
                           ticks=c.num_ticks,qubits=c.num_qubits)
                (out/f'bell_{len(rows)}.stim').write_text(str(c)+'\n')
                noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(c)
                dem=noisy.detector_error_model(allow_gauge_detectors=False)
                faults=[_DemError.from_error_instruction(e) for e in dem.flattened() if e.type=='error']
                seen={};collisions=[]
                for e in faults:
                    if e.det_set in seen and seen[e.det_set]!=e.obs_mask:collisions.append(sorted(e.det_set))
                    seen[e.det_set]=e.obs_mask
                row.update(single_terms=len(faults),collisions=collisions,
                    undetected_logicals=sum(not e.det_set and bool(e.obs_mask) for e in faults))
                decoder=AnchoredDesaturationDecoder(noisy);errors=kept=0
                for start in range(0,len(faults),1024):
                    batch=faults[start:start+1024];dets=np.zeros((len(batch),dem.num_detectors),dtype=bool)
                    for i,e in enumerate(batch):dets[i,list(e.det_set)]=True
                    keep,pred,gaps=decoder.decode(dets)
                    assert np.isfinite(gaps[keep]).all()
                    actual=np.array([bool(e.obs_mask) for e in batch])
                    errors+=int(np.count_nonzero(pred[keep]^actual[keep]));kept+=int(keep.sum())
                row.update(misdecoded=errors,kept=kept,doublets=decoder.num_doublets)
                row['scientific_gate_passed']=not(collisions or errors or row['undetected_logicals'])
            except Exception as ex:
                row['exception']=dict(type=type(ex).__name__,message=str(ex))
            rows.append(row)
            (out/'simultaneous_bell_search.json').write_text(json.dumps(rows,indent=2)+'\n')
            print(json.dumps(row),flush=True)
    assert len(rows)==4
