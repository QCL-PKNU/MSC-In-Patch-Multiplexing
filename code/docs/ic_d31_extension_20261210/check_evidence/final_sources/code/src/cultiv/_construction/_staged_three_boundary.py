"""Research third-interface attachment after stabilization in the common domain.

No seed relocation, local corner Escape, or contraction/regrowth is performed.
All code changes are physical preparation, parity measurement and data removal.
This schedule is a candidate until its fault tests pass.
"""
import gen

from ._anchored_graft import make_connected_candidate
from ._anchored_matchable import assign_seam_colors, growth_boundary_flows
from ._direct_graft import load_direct_graft_candidate, make_direct_graft_round
from ._integration import flow_to_extra_coords


def code_change(old, new, *, initialization, round_factory, old_colors=None,
                measured_round_records=False):
    """Measure every surviving old stabilizer product at a physical code change."""
    if old.fixed.logicals != new.fixed.logicals:
        raise ValueError('the common output logicals must stay fixed')
    if old.initial != new.initial:
        raise ValueError('the IC must stay fixed')
    removed=set(old.data)-set(new.data)
    added=set(new.data)-set(old.data)
    if (removed|added)&old.initial.data_set:
        raise ValueError('code change would remove or reset IC data')
    raw=round_factory(new)
    builder=gen.Builder.for_qubits(set(raw.q2i)|removed)
    # A data site becoming an ancilla is measured before that ancilla is reset.
    for b in 'XZ':
        builder.append('M'+b,[q for q in removed if initialization.get(q,'X')==b],
                       measure_key_func=None)
        builder.append('R'+b,[q for q in added if initialization.get(q,'X')==b])
    builder.append('TICK')
    measurement_offset=builder.circuit.num_measurements
    from cultiv._decoding._shared_qubit_sampler import _to_physical_frame,_as_circuit
    remap={i:builder.q2i[q] for q,i in raw.q2i.items()}
    builder.circuit += _as_circuit(_to_physical_frame(raw.circuit.flattened(),remap,0,0))
    ly=old.fixed.get_observable_by_basis(0,'Y')
    previous={gen.PauliMap({q:b for q in qs}) for b,qs in old.all_checks}
    prepares=[];measures=[]
    new_colors,_=assign_seam_colors(new)
    for b,qs in new.all_checks:
        p=gen.PauliMap({q:b for q in qs})
        flags={f'basis={b}'}
        color=new_colors.get((b,frozenset(qs)))
        if color is not None:flags.add('color='+color)
        center=min(qs,key=lambda q:(q.real,q.imag))
        prepares.append(gen.Flow(end=p,measurement_indices='auto',center=center,flags=flags))
        measures.append(gen.Flow(start=p,measurement_indices='auto',center=center,flags=flags))
    transition_prepares=prepares
    if measured_round_records:
        from ._escape_measurement_records import with_round_measurement_records
        prepares=with_round_measurement_records(prepares,raw)
        measures=with_round_measurement_records(measures,raw)
        transition_prepares=with_round_measurement_records(prepares,raw,
            measurement_offset=measurement_offset)
    obs=gen.Flow(start=ly,end=ly,measurement_indices='auto',obs_key=0)
    # Resolve preparation measurements before computing all boundary relations.
    provisional=gen.Chunk(circuit=builder.circuit,q2i=builder.q2i,
        discarded_inputs=previous,flows=[*transition_prepares,obs])
    products,measured,initialized=growth_boundary_flows(builder.circuit,builder.q2i,
        sorted(previous,key=str),[f for f in provisional.flows if f.end and f.obs_key is None],
        old.frame.origin)
    annotated=[]
    for f in measured:
        bases=set(f.start.values())
        flags={f'basis={next(iter(bases))}'} if len(bases)==1 else {'stage=cultivation'}
        if len(bases)==1 and old_colors:
            color=old_colors.get((next(iter(bases)),frozenset(f.start.keys())))
            if color is not None:flags.add('color='+color)
        annotated.append(f.with_edits(flags=flags))
    # The reflow is an invertible change of generator basis. Do not duplicate
    # old generators when a new measured product already spans their parity.
    from ._anchored_graft import _add
    ordered=sorted(previous,key=str)
    index={p:i for i,p in enumerate(ordered)}
    pivots={}
    rewritten={}
    for p,factors in products.items():
        mask=0
        for factor in factors:mask^=1<<index[factor]
        if not _add(mask,pivots):raise ValueError('dependent measured input product')
        rewritten[p]=factors
    for p in ordered:
        if _add(1<<index[p],pivots):rewritten[p]=[p]
    reflow=gen.ChunkReflow(out2in={**rewritten,ly.keyed(0):[ly.keyed(0)]})
    reflow.verify()
    transition=gen.Chunk(circuit=builder.circuit,q2i=builder.q2i,
        discarded_inputs=rewritten.keys()-products.keys(),
        flows=[*transition_prepares,*annotated,*initialized,obs])
    transition.verify()
    idle=gen.Chunk(circuit=raw.circuit,q2i=raw.q2i,
        flows=[*prepares,*measures,obs])
    idle.verify()
    # Independent logical X and Z flow checks, not only the simulated Y observable.
    for b in 'XZ':
        p=old.fixed.get_observable_by_basis(0,b)
        gen.Chunk(circuit=builder.circuit,q2i=builder.q2i,
                  flows=[gen.Flow(start=p,end=p,measurement_indices='auto',obs_key=0)]).verify()
    info=dict(added_data=[[q.real,q.imag] for q in sorted(added,key=lambda q:(q.real,q.imag))],
              removed_data=[[q.real,q.imag] for q in sorted(removed,key=lambda q:(q.real,q.imag))],
              quantum_channel_preserved=True,
              measured_input_products=len(products),initialization_relations=len(initialized))
    return reflow,transition,idle,info


def make_staged_three_boundary(candidate, final, initialization, *,
                               first_rounds=3, third_rounds=3, final_rounds=2,
                               measured_round_records=False):
    if min(first_rounds,third_rounds,final_rounds)<1:raise ValueError('positive rounds required')
    first,first_init=load_direct_graft_candidate('interior',halo=True,dsurface=candidate.dsurface)
    colors,_=assign_seam_colors(first)
    _,parts=make_connected_candidate(first,first_init,rounds=first_rounds,
        round_factory=make_direct_graft_round,check_colors=colors,
        preserve_boundary_detectors=True,return_chunks=True,
        measured_round_records=measured_round_records)
    chunks=parts.pop('construction_chunks')
    factory=lambda c:make_direct_graft_round(c,seam_first=True)
    reflow,transition,idle,info=code_change(first,candidate,initialization=initialization,
        round_factory=factory,old_colors=colors,measured_round_records=measured_round_records)
    chunks.extend([reflow,transition,idle*(third_rounds-1)])
    parts.update(third_attachment=transition,third_idle=idle,third_attachment_channel=info)
    colors,_=assign_seam_colors(candidate)
    reflow,transition,idle,info=code_change(candidate,final,initialization=initialization,
        round_factory=factory,old_colors=colors,measured_round_records=measured_round_records)
    chunks.extend([reflow,transition,idle*(final_rounds-1)])
    parts.update(transition=transition,final_idle=idle,ablation_channel=info)
    connected=gen.compile_chunks_into_circuit(chunks,add_mpp_boundaries=True,
        flow_to_extra_coords_func=flow_to_extra_coords)
    return connected,parts
