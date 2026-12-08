"""Experimental connector for preparing exterior resource states before growth.

Copied from _anchored_graft.make_connected_candidate, retaining the signed
X/Y/Z input-channel certificate, actual preparations, boundary detectors, and
ablation product tracking. The sole behavior change: a resource-preparation
prefix is not asserted to preserve the *grown-code input* stabilizers before
the grown code exists. Its output stabilizers remain checked; the genuine
initial color-code channel is checked separately by input_channel_certificate.
This module is used only by the separate simultaneous Bell experiments.
"""
import gen
from ._anchored_graft import make_candidate_round, input_channel_certificate, _order

def make_resource_connected_candidate(candidate, initialization, *, rounds=3,
                             round_factory=make_candidate_round, check_colors=None,
                             final_candidate=None, final_rounds=2,
                             preserve_boundary_detectors=False,
                             preserve_transition_products=False,
                             growth_prefix=None, return_chunks=False):
    """Connect actual unitary IC to the candidate, without a boundary MPP.

    This is a diagnostic circuit, NOT an accepted d2 escape. In particular,
    short-distance candidates must not be passed off as successful escapes.
    """
    from ._cultivation_stage import make_inject_and_cultivate_chunks_d3, make_inject_and_cultivate_chunks_d5
    from ._integration import flow_to_extra_coords
    if rounds<1:
        raise ValueError('rounds must be positive')
    raw_round=round_factory(candidate)
    growth_round=raw_round
    if growth_prefix is not None:
        from cultiv._decoding._shared_qubit_sampler import _to_physical_frame,_as_circuit
        prefix=growth_prefix(candidate)
        if not set(prefix.q2i)<=set(raw_round.q2i):raise ValueError('growth resource preparation requires an unallocated qubit')
        remap={i:raw_round.q2i[q] for q,i in prefix.q2i.items()}
        circuit=_as_circuit(_to_physical_frame(prefix.circuit.flattened(),remap,0,0))+raw_round.circuit
        growth_round=gen.Chunk(circuit=circuit,q2i=raw_round.q2i,
            flows=[f.with_edits(measurement_indices='auto') for f in raw_round.flows if not f.start])
        growth_round.verify()
    cert=input_channel_certificate(candidate,growth_round,initialization=initialization)
    if not cert['quantum_channel_preserved']:
        raise ValueError('candidate does not preserve the input logical channel')
    stabs=[t.to_data_pauli_string() for t in candidate.initial.tiles]
    ly_in=candidate.initial.get_observable_by_basis(0,'Y')
    ly_out=candidate.fixed.get_observable_by_basis(0,'Y')
    used_stabs=[stabs[i] for i in cert['Y']['measurement_indices'] if i<len(stabs)]
    actual_start=ly_in
    for p in used_stabs:
        actual_start *= p
    reflow=gen.ChunkReflow(out2in={
        **{p:[p] for p in stabs},actual_start.keyed(0):[ly_in.keyed(0),*used_stabs],
    })
    reflow.verify()
    builder=gen.Builder.for_qubits(raw_round.q2i.keys())
    assert builder.q2i==raw_round.q2i
    assert set(initialization)==set(candidate.data)-candidate.initial.data_set
    for b in 'XZ':
        builder.append('R'+b,[q for q,v in initialization.items() if v==b])
    builder.append('TICK')
    builder.circuit += growth_round.circuit
    prepare=[]
    measure=[]
    for b,qs in candidate.all_checks:
        p=gen.PauliMap({q:b for q in qs})
        center=min(qs,key=_order)
        flags={f'basis={b}'}
        if check_colors is not None and (b,frozenset(qs)) in check_colors:
            flags.add('color='+check_colors[b,frozenset(qs)])
        prepare.append(gen.Flow(end=p,measurement_indices='auto',center=center,flags=flags))
        measure.append(gen.Flow(start=p,measurement_indices='auto',center=center,flags=flags))
    growth=gen.Chunk(circuit=builder.circuit,q2i=builder.q2i,discarded_inputs=stabs,
        flows=[*prepare,gen.Flow(start=actual_start,end=ly_out,measurement_indices='auto',obs_key=0)])
    if preserve_boundary_detectors:
        from ._anchored_matchable import growth_boundary_flows
        prepared=[f for f in growth.flows if f.end and f.obs_key is None]
        products,measured,initialized=growth_boundary_flows(builder.circuit,builder.q2i,stabs,prepared,candidate.frame.origin)
        reflow=gen.ChunkReflow(out2in={**reflow.out2in,**products})
        reflow.verify()
        growth=gen.Chunk(circuit=builder.circuit,q2i=builder.q2i,
            discarded_inputs=set(stabs)-products.keys(),
            flows=[*growth.flows,*measured,*initialized])
    growth.verify()
    idle=gen.Chunk(circuit=raw_round.circuit,q2i=raw_round.q2i,flows=[*prepare,*measure,
        gen.Flow(start=ly_out,end=ly_out,measurement_indices='auto',obs_key=0)])
    idle.verify()
    factory=make_inject_and_cultivate_chunks_d3 if candidate.dcolor==3 else make_inject_and_cultivate_chunks_d5
    ic=[c.with_transformed_coords(candidate.frame) for c in factory(style='unitary')]
    chunks=[*ic,reflow,growth,idle*(rounds-1)]
    parts=dict(input_channel=cert,growth=growth,idle=idle)
    if final_candidate is not None:
        if final_rounds<1:
            raise ValueError('final_rounds must be positive')
        if final_candidate.data!=candidate.data or final_candidate.fixed.logicals!=candidate.fixed.logicals:
            raise ValueError('ablation must keep data coordinates and output logicals')
        final_raw=round_factory(final_candidate)
        previous={gen.PauliMap({q:b for q in qs}) for b,qs in candidate.all_checks}
        final_paulis={gen.PauliMap({q:b for q in qs}) for b,qs in final_candidate.all_checks}
        final_prepare=[];final_measure=[]
        for b,qs in final_candidate.all_checks:
            p=gen.PauliMap({q:b for q in qs});center=min(qs,key=_order);flags={f'basis={b}'}
            final_prepare.append(gen.Flow(end=p,measurement_indices='auto',center=center,flags=flags))
            final_measure.append(gen.Flow(start=p,measurement_indices='auto',center=center,flags=flags))
        obs_flow=gen.Flow(start=ly_out,end=ly_out,measurement_indices='auto',obs_key=0)
        transition=gen.Chunk(circuit=final_raw.circuit,q2i=final_raw.q2i,
            discarded_inputs=previous-final_paulis,
            flows=[*final_prepare,*[f for f in final_measure if f.start in previous],obs_flow])
        if preserve_transition_products:
            from ._anchored_matchable import growth_boundary_flows
            old=list(sorted(previous,key=str))
            products,measured,initialized=growth_boundary_flows(
                final_raw.circuit,final_raw.q2i,old,
                [f for f in transition.flows if f.end and f.obs_key is None],candidate.frame.origin)
            annotated=[]
            for f in measured:
                bases=set(f.start.values())
                flags={f'basis={next(iter(bases))}'} if len(bases)==1 else {'stage=cultivation'}
                if len(bases)==1 and check_colors is not None:
                    color=check_colors.get((next(iter(bases)),frozenset(f.start.keys())))
                    if color is not None:flags.add('color='+color)
                annotated.append(f.with_edits(flags=flags))
            transition_reflow=gen.ChunkReflow(out2in={
                **{p:[p] for p in old},**products,ly_out.keyed(0):[ly_out.keyed(0)]})
            transition_reflow.verify()
            transition=gen.Chunk(circuit=final_raw.circuit,q2i=final_raw.q2i,
                discarded_inputs=previous-products.keys(),
                flows=[*final_prepare,*annotated,*initialized,obs_flow])
            chunks.append(transition_reflow)
            parts['transition_reflow']=transition_reflow
        transition.verify()
        final_idle=gen.Chunk(circuit=final_raw.circuit,q2i=final_raw.q2i,
            flows=[*final_prepare,*final_measure,obs_flow])
        final_idle.verify()
        chunks.extend([transition,final_idle*(final_rounds-1)])
        parts.update(transition=transition,final_idle=final_idle)
    connected=gen.compile_chunks_into_circuit(chunks,
        add_mpp_boundaries=True,flow_to_extra_coords_func=flow_to_extra_coords)
    if return_chunks:
        parts['construction_chunks']=chunks
    return connected,parts

