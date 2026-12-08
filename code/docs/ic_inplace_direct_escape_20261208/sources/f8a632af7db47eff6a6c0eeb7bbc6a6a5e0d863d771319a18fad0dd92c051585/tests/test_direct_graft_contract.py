"""In-place IC, fixed common target, physical locality, and ideal channel checks."""
import json
import os
from pathlib import Path
import pytest
import gen
from cultiv.direct_graft_escape import make_direct_graft_escape
from cultiv._construction._color_code import make_color_code
from cultiv._construction._surface_code import make_surface_code


@pytest.mark.parametrize('distance',[15,19,23])
@pytest.mark.parametrize('kind',['corner','edge','interior'])
@pytest.mark.parametrize('turn',range(4))
def test_direct_geometric_contract(distance,kind,turn):
    e=make_direct_graft_escape(kind=kind,dsurface=distance,quarter_turns=turn,variant='halo')
    assert e.target==make_surface_code(distance,distance)
    assert not e.metadata['seed_moved']
    assert not e.metadata['post_escape_boundary_deformation']
    circuit=e.circuit
    coords={i:complex(*p[:2]) for i,p in circuit.get_final_qubit_coordinates().items()}
    reached_end=False
    for inst in circuit.flattened():
        if inst.name=='MPP':reached_end=True
        if reached_end:assert inst.name in ('MPP','DETECTOR','OBSERVABLE_INCLUDE','SHIFT_COORDS','QUBIT_COORDS','TICK')
        if inst.name=='CX':
            ts=inst.targets_copy()
            for a,b in zip(ts[::2],ts[1::2]):assert abs(coords[a.value]-coords[b.value])==1
    seed=make_color_code(3,obs_location='all').with_transformed_coords(e.frame)
    if kind!='corner':
        growth=e.physical_parts['growth']
        i2q={i:q for q,i in growth.q2i.items()}
        for inst in growth.circuit.flattened():
            if inst.name in ('R','RX','RY','RZ'):
                assert not {i2q[t.value] for t in inst.targets_copy()}&seed.data_set
        assert e.metadata['grown']['encoded_qubits']==1
        assert e.metadata['final']['encoded_qubits']==1
        assert all(e.metadata['input_channel'][b]['preserved'] for b in 'XYZ')
    for part in e.physical_parts.values():
        part.verify()
        assert all(inst.name!='MPP' for inst in part.circuit.flattened())
    for b in 'XZ':
        for q in {q for _,qs in e.final_checks for q in qs}:
            assert sum(bb==b and q in qs for bb,qs in e.final_checks)<=2
    circuit.detector_error_model(allow_gauge_detectors=False)
    det,obs=circuit.compile_detector_sampler(seed=20261125).sample(128,separate_observables=True)
    assert not det.any() and not obs.any()
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/f'contract_D{distance}_{kind}_r{turn}.json').write_text(json.dumps({
        **e.metadata,'ideal_shots':128,'nearest_neighbor':True,'seed_data_not_reset':True,
        'physical_qubits':circuit.num_qubits,'ticks':circuit.num_ticks,
    },indent=2)+'\n')
