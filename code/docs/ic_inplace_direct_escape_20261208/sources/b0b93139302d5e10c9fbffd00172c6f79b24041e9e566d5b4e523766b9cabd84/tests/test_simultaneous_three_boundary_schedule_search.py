"""Independent further scheduling experiments, without changing defaults."""
import hashlib
import itertools
import json
import os
import time
from pathlib import Path

import gen
import numpy as np

from cultiv._construction._simultaneous_three_boundary import make_simultaneous_three_boundary_escape
from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
from cultiv._decoding._desaturation_sampler import _DemError


def test_separate_simultaneous_z_and_block_schedules():
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    rows=[]
    options=[dict(seam_sort=s) for s in ('reverse','x_first','z_first')]
    options += [dict(z_order=p) for p in itertools.permutations((-1j,1,-1,1j))]
    options += [dict(seam_sort=s,fixed_position=p)
                for s in ('original','reverse','x_first','z_first') for p in range(1,5)]
    if os.environ.get('SIM_ONLY_BLOCKS') == '1':
        options=[option for option in options if 'fixed_position' in option]
    for i,option in enumerate(options):
        start=time.monotonic()
        row=dict(index=i,option={k:[str(q) for q in v] if isinstance(v,tuple) else v
                                  for k,v in option.items()},scientific_gate_passed=False)
        try:
            circuit,parts=make_simultaneous_three_boundary_escape(**option)
            row.update(input_channel=parts['input_channel']['quantum_channel_preserved'],
                       ticks=circuit.num_ticks,qubits=circuit.num_qubits,
                       circuit_sha256=hashlib.sha256(str(circuit).encode()).hexdigest())
            noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(circuit)
            dem=noisy.detector_error_model(allow_gauge_detectors=False)
            faults=[_DemError.from_error_instruction(e) for e in dem.flattened() if e.type=='error']
            seen={};collisions=[]
            for e in faults:
                if e.det_set in seen and seen[e.det_set]!=e.obs_mask:
                    collisions.append(sorted(e.det_set))
                seen[e.det_set]=e.obs_mask
            row.update(single_terms=len(faults),collisions=collisions,
                undetected_logicals=sum(not e.det_set and bool(e.obs_mask) for e in faults))
            if not collisions:
                decoder=AnchoredDesaturationDecoder(noisy)
                errors=kept=0
                for s in range(0,len(faults),1024):
                    batch=faults[s:s+1024]
                    dets=np.zeros((len(batch),dem.num_detectors),dtype=np.bool_)
                    for j,e in enumerate(batch):dets[j,list(e.det_set)]=True
                    keep,pred,gaps=decoder.decode(dets)
                    assert np.isfinite(gaps[keep]).all()
                    actual=np.array([bool(e.obs_mask) for e in batch])
                    errors+=int(np.count_nonzero(pred[keep]^actual[keep]));kept+=int(keep.sum())
                row.update(misdecoded=errors,kept=kept,doublets=decoder.num_doublets)
                row['scientific_gate_passed']=not(errors or row['undetected_logicals'])
            (out/f'simultaneous_schedule_{i}.stim').write_text(str(circuit)+'\n')
        except Exception as ex:
            row['exception']=dict(type=type(ex).__name__,message=str(ex))
        row['seconds']=time.monotonic()-start;rows.append(row)
        (out/'simultaneous_schedule_search.json').write_text(json.dumps(rows,indent=2)+'\n')
        print(json.dumps(row),flush=True)
        if row['scientific_gate_passed']:break
    assert rows
