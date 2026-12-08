"""Physical public-API checks, including the formerly untouched third boundary."""
import json
import os
from pathlib import Path
import numpy as np
import pytest
import gen
from cultiv.direct_graft_escape import make_direct_graft_escape
from cultiv._construction._color_code import make_color_code
from cultiv._construction._surface_code import make_surface_code
from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
from cultiv._decoding._desaturation_sampler import _DemError


@pytest.mark.parametrize('distance',[15,19,23])
@pytest.mark.parametrize('turn',range(4))
def test_three_interface_physical_channel(distance,turn):
    e=make_direct_graft_escape(kind='interior',dsurface=distance,quarter_turns=turn)
    assert e.metadata['variant']=='three-sided'
    assert e.metadata['third_interface_complete']
    assert e.target==make_surface_code(distance,distance)
    assert not e.metadata['seed_moved'] and not e.metadata['post_escape_boundary_deformation']
    # Independent requirement: the previously four-body green Z boundary is
    # now measured as the six-body parity extending into the third sector.
    expected=gen.PauliMap(zs=[e.frame(q) for q in (1+1j,2+1j,2+3j,3+2j,2j,1+3j)])
    assert any(f.end==expected for f in e.physical_parts['third_attachment'].flows)
    assert e.metadata['rounds_by_stage']==dict(first_common_graft=3,three_interface_graft=3,matchable=2)
    assert e.metadata['third_attachment_channel']['quantum_channel_preserved']
    assert e.metadata['ablation_channel']['quantum_channel_preserved']
    assert not e.metadata['third_attachment_channel']['removed_data']
    cert=e.metadata['interfaces_in_canonical_frame']
    assert cert['three_interface_witness_passed']
    assert not cert['extension_parities']['Z']['exterior_parity_is_stabilizer']
    seed=make_color_code(3,obs_location='all').with_transformed_coords(e.frame)
    for part in e.physical_parts.values():
        i2q={i:q for q,i in part.q2i.items()}
        for inst in part.circuit.flattened():
            if inst.name in ('R','RX','RY','RZ'):
                assert not {i2q[t.value] for t in inst.targets_copy()}&seed.data_set
        part.verify()
        assert all(inst.name!='MPP' for inst in part.circuit.flattened())
    assert all(e.metadata['input_channel'][b]['preserved'] for b in 'XYZ')
    assert e.metadata['grown']['encoded_qubits']==e.metadata['final']['encoded_qubits']==1
    coords={i:complex(*p[:2]) for i,p in e.circuit.get_final_qubit_coordinates().items()}
    for inst in e.circuit.flattened():
        if inst.name=='CX':
            ts=inst.targets_copy()
            assert all(abs(coords[a.value]-coords[b.value])==1 for a,b in zip(ts[::2],ts[1::2]))
    for b in 'XZ':
        for q in {q for _,qs in e.final_checks for q in qs}:
            assert sum(bb==b and q in qs for bb,qs in e.final_checks)<=2
    e.circuit.detector_error_model(allow_gauge_detectors=False)
    det,obs=e.circuit.compile_detector_sampler(seed=20261125).sample(128,separate_observables=True)
    assert not det.any() and not obs.any()
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/f'three_contract_D{distance}_r{turn}.json').write_text(json.dumps({**e.metadata,
        'ideal_shots':128,'nearest_neighbor':True,'seed_data_not_reset':True,
        'physical_qubits':e.circuit.num_qubits,'ticks':e.circuit.num_ticks},indent=2)+'\n')


@pytest.mark.parametrize('distance',[15,19,23])
def test_three_interface_all_single_error_terms(distance):
    e=make_direct_graft_escape(kind='interior',dsurface=distance)
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/f'three_audit_D{distance}.stim').write_text(str(e.circuit)+'\n')
    noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(e.circuit)
    decoder=AnchoredDesaturationDecoder(noisy)
    faults=[_DemError.from_error_instruction(i) for i in decoder.dem.flattened() if i.type=='error']
    errors=kept=undetected=collisions=0;seen={}
    for f in faults:
        if f.det_set in seen and seen[f.det_set]!=f.obs_mask:collisions+=1
        seen[f.det_set]=f.obs_mask
    for start in range(0,len(faults),1024):
        batch=faults[start:start+1024]
        dets=np.zeros((len(batch),decoder.dem.num_detectors),dtype=np.bool_)
        for i,f in enumerate(batch):dets[i,list(f.det_set)]=True
        keep,pred,gaps=decoder.decode(dets)
        assert np.isfinite(gaps[keep]).all()
        actual=np.array([bool(f.obs_mask) for f in batch])
        errors+=int(np.count_nonzero(pred[keep]^actual[keep]));kept+=int(keep.sum())
        undetected+=sum(not f.det_set and bool(f.obs_mask) for f in batch)
    row=dict(distance=distance,single_terms=len(faults),surviving=kept,misdecoded=errors,
             undetected_logicals=undetected,single_error_syndrome_collisions=collisions,
             doublets=decoder.num_doublets)
    (out/f'three_audit_D{distance}.json').write_text(json.dumps(row,indent=2)+'\n')
    assert errors==undetected==collisions==0
