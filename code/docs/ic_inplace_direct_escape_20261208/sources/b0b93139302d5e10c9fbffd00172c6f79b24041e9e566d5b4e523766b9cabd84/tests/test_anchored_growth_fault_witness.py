"""Regression witness: the experimental first growth is not fault tolerant."""
import json
import os
from pathlib import Path
import pytest
import stim
from cultiv.anchored_escape import make_anchored_escape_example

@pytest.mark.parametrize('kind,position',[('edge',7+5j),('interior',15+9j)])
def test_first_growth_single_z_fault_is_not_detected(kind,position):
    example=make_anchored_escape_example(kind=kind)
    flat=example.circuit.flattened()
    q2i={complex(*v[:2]):k for k,v in flat.get_final_qubit_coordinates().items()}
    fault=stim.Circuit();ticks=0;inserted=False
    for inst in flat:
        fault.append(inst)
        if inst.name=='TICK':
            ticks+=1
            if ticks==84:
                fault.append('Z_ERROR',[q2i[position]],1)
                inserted=True
    assert inserted
    det,obs=fault.compile_detector_sampler(seed=519).sample(128,separate_observables=True)
    assert not det.any() and obs.all()
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    name=f'undetected_growth_Z_{kind}'
    (out/f'{name}.stim').write_text(str(fault)+'\n')
    (out/f'{name}.json').write_text(json.dumps(dict(kind=kind,pauli='Z',xy=[position.real,position.imag],
        tick=84,shots=128,detector_flips=0,logical_flips=128,
        conclusion='Physical single-fault witness; no syndrome-only decoder can detect this shot.'),indent=2)+'\n')
