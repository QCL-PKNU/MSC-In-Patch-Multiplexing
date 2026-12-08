import json
import os
from pathlib import Path

import numpy as np
import pytest
import gen
from cultiv._construction._fixed_boundary_escape import make_fixed_boundary_escape, shrink_to_rectangle
from cultiv._construction._surface_code import make_surface_code
from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
from cultiv._decoding._desaturation_sampler import _DemError


def _expanded_chunks(chunks):
    for chunk in chunks:
        if isinstance(chunk,gen.ChunkLoop):
            for _ in range(chunk.repetitions):yield from _expanded_chunks(chunk.chunks)
        else:yield chunk


@pytest.mark.parametrize('origin',[0j,6+6j,8+0j,7+5j,9-1j])
def test_fixed_boundary_branch(origin):
    e=make_fixed_boundary_escape(origin=origin)
    assert e.final_code.data_set==make_surface_code(15,15).data_set
    for c in e.chunks:
        if isinstance(c,(gen.Chunk,gen.ChunkLoop)):c.verify()
    circuit=e.circuit()
    coords={i:complex(*xy[:2]) for i,xy in circuit.get_final_qubit_coordinates().items()}
    for inst in circuit.flattened():
        if inst.name=='CX':
            targets=inst.targets_copy()
            for a,b in zip(targets[::2],targets[1::2]):assert abs(coords[a.value]-coords[b.value])==1
    det,obs=circuit.compile_detector_sampler(seed=519).sample(128,separate_observables=True)
    assert not det.any() and not obs.any()
    noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(circuit)
    decoder=AnchoredDesaturationDecoder(noisy)
    faults=[_DemError.from_error_instruction(i) for i in decoder.dem.flattened() if i.type=='error']
    symptom_frames={}
    for fault in faults:
        if fault.det_set in symptom_frames:assert symptom_frames[fault.det_set]==fault.obs_mask
        symptom_frames[fault.det_set]=fault.obs_mask
    errors=kept=undetected=0
    for start in range(0,len(faults),1024):
        batch=faults[start:start+1024]
        dets=np.zeros((len(batch),decoder.dem.num_detectors),dtype=np.bool_)
        for i,f in enumerate(batch):dets[i,list(f.det_set)]=True
        keep,pred,gaps=decoder.decode(dets)
        assert np.isfinite(gaps[keep]).all()
        actual=np.array([bool(f.obs_mask) for f in batch])
        errors+=int(np.count_nonzero(pred[keep]^actual[keep]));kept+=int(keep.sum())
        undetected+=sum(not f.det_set and bool(f.obs_mask) for f in batch)
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    name=f'fixed_{int(origin.real)}_{int(origin.imag)}'
    (out/f'{name}.stim').write_text(str(circuit))
    (out/f'{name}.json').write_text(json.dumps({**e.metadata,'fault_patterns':len(faults),
        'surviving':kept,'misdecoded':errors,'undetected_logicals':undetected,
        'ticks':circuit.num_ticks,'qubits':circuit.num_qubits,'doublets':decoder.num_doublets},indent=2))
    assert undetected==0
    assert errors==0


@pytest.mark.parametrize('dcolor,distance',[(3,15),(3,19),(3,23),(5,19),(5,23)])
@pytest.mark.parametrize('kind',['corner','edge','interior'])
@pytest.mark.parametrize('turn',range(4))
def test_geometry_and_signed_quantum_channel(dcolor,distance,kind,turn):
    base={'corner':0j,'edge':6+6j,'interior':8+0j}[kind]
    origin=distance-1+(base-(distance-1))*1j**turn
    e=make_fixed_boundary_escape(dcolor=dcolor,dsurface=distance,origin=origin,quarter_turns=turn)
    assert e.final_code.data_set==make_surface_code(distance,distance).data_set
    assert e.core.data_set<=e.final_code.data_set
    assert e.reference.frame.origin==origin
    assert e.metadata['core_width']>=dcolor
    assert list(_expanded_chunks(e.chunks[:len(e.reference.ic_chunks)]))==list(_expanded_chunks(e.reference.ic_chunks))
    for chunk in e.chunks:
        if isinstance(chunk,(gen.Chunk,gen.ChunkLoop)):chunk.verify()
        parts=chunk.chunks if isinstance(chunk,gen.ChunkLoop) else [chunk]
        for part in parts:
            if isinstance(part,gen.Chunk):
                assert all(i.name!='MPP' for i in part.circuit.flattened())
    for basis in 'XYZ':
        for c in shrink_to_rectangle(e.reference.final_code,e.core,origin=origin,basis=basis) if turn==0 else []:
            if isinstance(c,gen.Chunk):c.verify()
    c=e.circuit()
    c.detector_error_model(allow_gauge_detectors=False)
    det,obs=c.compile_detector_sampler(seed=621).sample(64,separate_observables=True)
    assert not det.any() and not obs.any()
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/f'geometry_d{dcolor}_D{distance}_{kind}_r{turn}.json').write_text(json.dumps({**e.metadata,
        'physical_execution_verified':True,'ideal_shots':64,'final_data_qubits':len(e.final_code.data_set)},indent=2))
