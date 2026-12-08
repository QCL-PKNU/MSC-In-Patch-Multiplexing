"""Continuous IC-to-candidate execution; also demonstrate its distance failure."""
import json
import os
from pathlib import Path
import pytest
import stim
from cultiv._construction._anchored_graft import (
    make_anchored_graft_candidate,solve_product_initialization,make_connected_candidate,distance_witness,
)
from cultiv._construction._positioned_escape import SiteFrame


@pytest.mark.parametrize('kind,origin,order,seed,extent',[
    ('edge',7+5j,'random',0,'local'),
    ('interior',9-1j,'long',2,'to_boundaries'),
])
def test_connected_candidate_and_undetected_error(kind,origin,order,seed,extent):
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    c=make_anchored_graft_candidate(dcolor=3,dsurface=15,frame=SiteFrame(origin=origin),
        local_policy='bulk_only',check_order=order,order_seed=seed,seam_extent=extent)
    initialization,search=solve_product_initialization(c,time_limit=30)
    assert initialization is not None
    circuit,parts=make_connected_candidate(c,initialization,rounds=3)
    # Boundary harnesses are external only. No fresh IC is prepared at escape.
    assert all(i.name!='MPP' for part in ('growth','idle') for i in parts[part].circuit)
    for inst in parts['growth'].circuit:
        if inst.name in ('R','RX','RY','RZ'):
            i2q={i:q for q,i in parts['growth'].q2i.items()}
            assert not {i2q[t.value] for t in inst.targets_copy()} & c.initial.data_set
    circuit.detector_error_model(allow_gauge_detectors=False)
    det,obs=circuit.compile_detector_sampler(seed=51).sample(128,separate_observables=True)
    assert not det.any() and not obs.any()
    witness=distance_witness(c,'X',time_limit=10)
    assert witness.get('weight',15)<15
    coords=circuit.get_final_qubit_coordinates()
    q2i={complex(*xy[:2]):i for i,xy in coords.items()}
    flat=circuit.flattened()
    annotations={'MPP','QUBIT_COORDS','DETECTOR','OBSERVABLE_INCLUDE','TICK','SHIFT_COORDS'}
    last_physical=max(i for i,inst in enumerate(flat) if inst.name not in annotations)
    terminal_start=next(i for i in range(last_physical+1,len(flat)) if flat[i].name=='MPP')
    # Inject before ALL terminal stabilizer/observable readout, not just the
    # final logical readout where ordinary single-qubit errors could be missed.
    faulty=flat[:terminal_start]
    faulty.append('X_ERROR',[q2i[complex(*xy)] for xy in witness['qubits_xy']],1)
    faulty+=flat[terminal_start:]
    det,obs=faulty.compile_detector_sampler(seed=51).sample(128,separate_observables=True)
    assert not det.any() and obs.all(), 'short logical witness should be undetected'
    (out/f'anchored_connected_{kind}.stim').write_text(str(circuit)+'\n')
    (out/f'anchored_connected_{kind}.json').write_text(json.dumps({
        'kind':kind,'d1':3,'target_d2':15,'origin_xy':[origin.real,origin.imag],
        'common_target_moved':False,'initialization':search,
        'input_XYZ_preserved':True,'ideal_shots':128,'ideal_flips':0,
        'undetected_X_error':witness,'injected_shots':128,'injected_detector_flips':0,
        'injected_observable_flips':128,'qubits':circuit.num_qubits,'ticks':circuit.num_ticks,
        'accepted_escape':False,'reason':'verified undetected logical error below target distance',
    },indent=2)+'\n')
