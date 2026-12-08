"""Acceptance of execution/decoding functionality, not distance or fidelity."""
import json
import os
from pathlib import Path
import numpy as np
import pytest
import gen
from cultiv.anchored_escape import make_anchored_escape_example
from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
from cultiv._construction._surface_code import make_surface_code


@pytest.mark.parametrize('distance',[15,19,23])
@pytest.mark.parametrize('kind',['corner','edge','interior'])
@pytest.mark.parametrize('turn',range(4))
def test_actual_anchored_escape(distance,kind,turn):
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    example=make_anchored_escape_example(kind=kind,dsurface=distance,quarter_turns=turn)
    circuit=example.circuit
    assert example.target.data_set==make_surface_code(distance,distance).data_set
    assert example.metadata['common_target_moved'] is False
    assert example.metadata['input_XYZ_preserved'] is True
    assert example.initial.data_set
    for name,part in example.physical_parts.items():
        part.verify()
        assert all(inst.name!='MPP' for inst in part.circuit)
        if name=='growth':
            i2q={i:q for q,i in part.q2i.items()}
            for inst in part.circuit:
                if inst.name in ('R','RX','RY','RZ'):
                    assert not {i2q[t.value] for t in inst.targets_copy()}&example.initial.data_set
    coordinates={i:complex(*xy[:2]) for i,xy in circuit.get_final_qubit_coordinates().items()}
    for inst in circuit.flattened():
        if inst.name=='CX':
            targets=inst.targets_copy()
            for a,b in zip(targets[::2],targets[1::2]):
                if a.is_qubit_target and b.is_qubit_target:
                    assert abs(coordinates[a.value]-coordinates[b.value])==1
    for b in 'XZ':
        for q in set().union(*(qs for _,qs in example.final_checks)):
            assert sum(bb==b and q in qs for bb,qs in example.final_checks)<=2
    circuit.detector_error_model(allow_gauge_detectors=False)
    det,obs=circuit.compile_detector_sampler(seed=519).sample(128,separate_observables=True)
    assert not det.any() and not obs.any()
    noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(circuit)
    decoder=AnchoredDesaturationDecoder(noisy)
    assert decoder.num_doublets>0
    det,obs=noisy.compile_detector_sampler(seed=519).sample(512,separate_observables=True)
    keep,pred,gaps=decoder.decode(det)
    assert keep.any() and np.isfinite(gaps[keep]).all()
    assert np.all(gaps[keep]>=0)
    counts={}
    for cutoff in [0,10,20]:
        accepted=keep&(gaps>=cutoff)
        counts[cutoff]=dict(kept=int(accepted.sum()),errors=int(np.count_nonzero(pred[accepted]^obs[accepted,0])))
    row={**example.metadata,'physical_checks_passed':True,'ideal_shots':128,'ideal_errors':0,
         'noise':.0001,'shots':512,'seed':519,'doublets':decoder.num_doublets,
         'ticks':circuit.num_ticks,'qubits':circuit.num_qubits,'detectors':circuit.num_detectors,
         'gap_cutoffs_db':counts,'observable_gauge':sorted(decoder.observable_gauge),
         'functional_execution_verified':True,'distance_verified':False,'T_fidelity_verified':False}
    name=f'anchored_{kind}_D{distance}_r{turn}'
    (out/f'{name}.json').write_text(json.dumps(row,indent=2)+'\n')
    (out/f'{name}.stim').write_text(str(circuit)+'\n')
