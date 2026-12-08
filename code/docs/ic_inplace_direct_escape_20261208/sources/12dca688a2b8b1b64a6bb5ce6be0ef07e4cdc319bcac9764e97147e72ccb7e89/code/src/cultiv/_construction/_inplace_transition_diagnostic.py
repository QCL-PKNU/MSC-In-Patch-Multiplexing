"""Ideal-measurement screening only; never a physical Escape certificate."""
import gen
import stim
from ._anchored_graft import make_connected_candidate


def ideal_round(candidate):
    builder=gen.Builder.for_qubits(candidate.data)
    flows=[]
    for k,(basis,qs) in enumerate(candidate.all_checks):
        p=gen.PauliMap({q:basis for q in qs})
        builder.append('MPP',[p],measure_key_func=lambda _:k)
        builder.append('TICK')
        flows.extend([gen.Flow(start=p,measurement_indices=[k],center=0),
                      gen.Flow(end=p,measurement_indices=[k],center=0)])
    flows+=candidate.fixed.auto_obs_passthrough_flows(obs_basis='X')
    flows+=candidate.fixed.auto_obs_passthrough_flows(obs_basis='Z')
    c=gen.Chunk(circuit=builder.circuit,q2i=builder.q2i,flows=flows);c.verify()
    return c


def preparation_fault_screen(candidate,initialization,*,input_data_errors=False):
    c,parts=make_connected_candidate(candidate,initialization,rounds=2,
        round_factory=ideal_round,preserve_boundary_detectors=True,measured_round_records=True)
    coords={i:complex(*p[:2]) for i,p in c.get_final_qubit_coordinates().items()}
    new=set(candidate.data)-candidate.initial.data_set
    from ._cultivation_stage import make_inject_and_cultivate_chunks_d3,make_inject_and_cultivate_chunks_d5
    from cultiv._decoding._shared_qubit_sampler import _ic_measurement_count,_split_tick_index
    factory=make_inject_and_cultivate_chunks_d3 if candidate.dcolor==3 else make_inject_and_cultivate_chunks_d5
    ic=[ch.with_transformed_coords(candidate.frame) for ch in factory(style='unitary')]
    split=_split_tick_index(c.flattened(),_ic_measurement_count(ic))
    noisy=stim.Circuit()
    for index,inst in enumerate(c.flattened()):
        if input_data_errors and index==split+1:
            noisy.append('DEPOLARIZE1',[i for i,q in coords.items() if q in candidate.initial.data_set],.0001)
        noisy.append(inst)
        if index>split and inst.name in ('R','RZ','RX'):
            targets=[t.value for t in inst.targets_copy() if coords[t.value] in new]
            if targets:noisy.append('Z_ERROR' if inst.name=='RX' else 'X_ERROR',targets,.0001)
    dem=noisy.detector_error_model()
    faults=[t for t in dem.flattened() if t.type=='error']
    undetected=[str(t) for t in faults if any(a.is_logical_observable_id() for a in t.targets_copy())
        and not any(a.is_relative_detector_id() for a in t.targets_copy())]
    return dict(ideal_measurement_diagnostic_only=True,input_data_errors_included=input_data_errors,preparation_error_terms=len(faults),
        undetected_preparation_logicals=undetected,channel=parts['input_channel'])
