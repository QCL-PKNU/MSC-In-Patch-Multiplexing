"""Independent checks of observable frames and all surviving fault syndromes."""
import json
import os
from pathlib import Path
import numpy as np
import pytest
import stim
import gen
from cultiv.anchored_escape import make_anchored_escape_example
from cultiv._decoding._anchored_desaturation import canonicalize_triplet_frame,AnchoredDesaturationDecoder
from cultiv._decoding._desaturation_sampler import _DemError
from cultiv._construction._escape_stage import make_color_code_to_big_matchable_code_escape_chunks


def test_triplet_observable_frame_and_inconsistent_frame_rejection():
    circuit=stim.Circuit('''
        R 0 1 2
        X_ERROR(0.001) 0
        CX 0 1 0 2
        M 0 1 2
        DETECTOR(0,0,0,0,0) rec[-3]
        DETECTOR(1,0,0,0,1) rec[-2]
        DETECTOR(2,0,0,0,2) rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-3]
    ''')
    changed,dem,gauge=canonicalize_triplet_frame(circuit,circuit.detector_error_model())
    assert gauge and all(not _DemError.from_error_instruction(i).obs_mask for i in dem if i.type=='error')
    a,b=circuit.compile_detector_sampler(seed=17).sample(1000,separate_observables=True)
    c,d=changed.compile_detector_sampler(seed=17).sample(1000,separate_observables=True)
    assert np.array_equal(a,c)
    assert np.array_equal(b[:,0]^a[:,sorted(gauge)].sum(axis=1).astype(bool),d[:,0])
    invalid=stim.DetectorErrorModel('''
        error(0.001) D0 D1 D2 L0
        error(0.002) D0 D1 D2
        detector(0,0,0,0,0) D0
        detector(1,0,0,0,1) D1
        detector(2,0,0,0,2) D2
    ''')
    with pytest.raises(ValueError,match='no consistent syndrome frame'):
        canonicalize_triplet_frame(circuit,invalid)


def test_repeated_equal_fault_symptoms_keep_combined_probability():
    circuit=stim.Circuit('''
        R 0
        REPEAT 3 {
            X_ERROR(0.001) 0
            TICK
        }
        M 0
        DETECTOR(0,0,0,0,6) rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-1]
    ''')
    changed,dem,gauge=canonicalize_triplet_frame(circuit,circuit.detector_error_model())
    assert not gauge
    assert changed==circuit.flattened()
    assert dem==changed.detector_error_model().flattened()


@pytest.mark.parametrize('distance',[15,19,23])
def test_reference_corner_xyz_flows(distance):
    for basis in 'XYZ':
        chunks=make_color_code_to_big_matchable_code_escape_chunks(dcolor=3,dsurface=distance,
            basis=basis,r_growing=3,r_end=2)
        for chunk in chunks:chunk.verify()


@pytest.mark.parametrize('kind',['corner','edge','interior'])
def test_every_surviving_fault_has_a_finite_matching_gap(kind):
    example=make_anchored_escape_example(kind=kind)
    noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(example.circuit)
    decoder=AnchoredDesaturationDecoder(noisy)
    faults=[_DemError.from_error_instruction(i) for i in decoder.dem.flattened() if i.type=='error']
    errors=kept=0;undetected_logicals=0
    for start in range(0,len(faults),1024):
        batch=faults[start:start+1024]
        dets=np.zeros((len(batch),decoder.dem.num_detectors),dtype=np.bool_)
        for i,e in enumerate(batch):dets[i,list(e.det_set)]=True
        keep,pred,gaps=decoder.decode(dets)
        assert np.isfinite(gaps[keep]).all()
        actual=np.array([bool(e.obs_mask) for e in batch])
        errors+=int(np.count_nonzero(pred[keep]^actual[keep]));kept+=int(keep.sum())
        undetected_logicals+=sum(not e.det_set and bool(e.obs_mask) for e in batch)
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/f'fault_audit_{kind}.json').write_text(json.dumps(dict(
        kind=kind,total_error_mechanisms=len(faults),surviving_mechanisms=kept,
        finite_gaps_for_all_surviving_mechanisms=True,misdecoded_mechanisms=errors,
        undetected_logical_mechanisms=undetected_logicals,
        note='Finite gap is execution coverage, not a correctability or fidelity certificate.'),indent=2)+'\n')
