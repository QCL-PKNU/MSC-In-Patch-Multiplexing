"""Experimental same-allocation grafts; no candidate is accepted by construction."""
from dataclasses import replace
from pathlib import Path
import json

import gen
from .ic_distance_comparison import existing_allocation
from ._construction._anchored_graft import make_anchored_graft_candidate, make_connected_candidate, SeamCheck
from ._construction._direct_graft import (
    reserve_ablation_ancillas, protect_reference_bulk, ablate_reference_graft,
    make_direct_graft_round,
)
from ._construction._anchored_matchable import assign_seam_colors
from ._construction._positioned_escape import SiteFrame
from ._construction._cultivation_stage import make_inject_and_cultivate_chunks_d5
from .direct_graft_escape import DirectGraftEscape


def load_candidate(recipe, D=None, *, diagnose_reference_auxiliary_logical=False):
    D=recipe['D'] if D is None else D
    frame=SiteFrame(origin=complex(*recipe['origin_xy']))
    candidate=make_anchored_graft_candidate(dcolor=5,dsurface=D,frame=frame,
        local_policy='reference',seam_extent='to_boundaries')
    candidate=protect_reference_bulk(reserve_ablation_ancillas(candidate))
    selected=[SeamCheck(t['basis'],frozenset(complex(*q) for q in t['data']),
        tuple(complex(*q) for q in t['ancillas'])) for t in recipe['selected']]
    if not set(selected)<=set(candidate.pool):
        raise ValueError('frozen seam absent from physical candidate pool')
    candidate=replace(candidate,added=selected)
    if candidate.diagnose()['encoded_qubits']!=1:
        raise ValueError('candidate does not encode exactly one logical qubit')
    final=ablate_reference_graft(candidate)
    expected_final_k=2 if diagnose_reference_auxiliary_logical else 1
    if final.diagnose()['encoded_qubits']!=expected_final_k or final.diagnose()['anticommuting_pairs']:
        raise ValueError('final candidate is not a commuting single-logical code')
    allocation=existing_allocation(D)
    required=set(candidate.data)|candidate.fixed.used_set|final.fixed.used_set
    required.update(q for t in selected for q in t.ancillas)
    if required-allocation:
        raise ValueError('graft outside unchanged physical allocation')
    initialization={complex(*r['xy']):r['basis'] for r in recipe['initialization']}
    initialization={q:initialization.get(q,'Z' if (q-frame.origin).imag<0 else 'X')
                    for q in set(candidate.data)-candidate.initial.data_set}
    return candidate,final,initialization


def build_candidate(recipe, D=None, *, diagnose_reference_auxiliary_logical=False):
    candidate,final,initialization=load_candidate(recipe,D,
        diagnose_reference_auxiliary_logical=diagnose_reference_auxiliary_logical)
    colors,info=assign_seam_colors(candidate)
    circuit,parts=make_connected_candidate(candidate,initialization,rounds=5,
        round_factory=make_direct_graft_round,check_colors=colors,final_candidate=final,
        final_rounds=2,preserve_boundary_detectors=True,preserve_transition_products=True,
        measured_round_records=True)
    ic=[c.with_transformed_coords(candidate.frame) for c in make_inject_and_cultivate_chunks_d5(style='unitary')]
    example=DirectGraftEscape(frame=candidate.frame,ic_chunks=ic,circuit=circuit,
        target=candidate.target,final_checks=tuple(final.all_checks),physical_parts=parts,
        metadata=dict(exploratory=True,dcolor=5,target_size=candidate.dsurface,
            input_channel=parts['input_channel'],coloring=info,rounds=[5,2],
            accepted_escape=False,reference_auxiliary_logical_diagnostic=diagnose_reference_auxiliary_logical))
    if not example.required_qubits<=existing_allocation(candidate.dsurface):
        raise ValueError('physical circuit outside unchanged allocation')
    return example,candidate,final

def candidate_isometry(example, *, turn, reflected=False):
    """Move a whole common-domain construction by a symmetry of its target."""
    D=example.metadata['target_size']
    center=D-1
    def transform(q):
        if q is None:
            return None
        z=q-center
        return center+1j**turn*(z.conjugate() if reflected else z)
    if {transform(q) for q in example.target.data_set} != example.target.data_set:
        raise ValueError('isometry changed common target data domain')
    frame=SiteFrame(origin=transform(example.frame.origin),
        x_axis=1j**turn*(example.frame.x_axis.conjugate() if reflected else example.frame.x_axis),
        reflected=example.frame.reflected ^ reflected)
    return DirectGraftEscape(frame=frame,
        ic_chunks=[c.with_transformed_coords(transform) for c in example.ic_chunks],
        circuit=gen.stim_circuit_with_transformed_coords(example.circuit,transform),
        target=example.target,
        final_checks=tuple((b,frozenset(transform(q) for q in qs)) for b,qs in example.final_checks),
        physical_parts={k:v.with_transformed_coords(transform) if isinstance(v,gen.Chunk) else v
            for k,v in example.physical_parts.items()},
        metadata={**example.metadata,'turn':turn,'reflected':reflected})


def pack_examples(examples, D):
    """Certified finite-family packing; makes no global-graft optimality claim."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix
    from ._construction._positioned_escape import _chunk_qubits
    available=existing_allocation(D)
    valid=[e for e in examples if e.required_qubits<=available]
    qi={q:i for i,q in enumerate(sorted(available,key=lambda q:(q.real,q.imag)))}
    supports=[_chunk_qubits(e.ic_chunks) for e in valid]
    rr=[];cc=[]
    for j,support in enumerate(supports):
        for q in support:rr.append(qi[q]);cc.append(j)
    a=coo_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(qi),len(valid))).tocsc()
    result=milp(-np.ones(len(valid)),integrality=np.ones(len(valid)),
        bounds=Bounds(0,1),constraints=LinearConstraint(a,0,1),
        options={'time_limit':60})
    if not result.success:raise ValueError('finite-family capacity optimum not certified')
    selected=np.flatnonzero(result.x>.5).tolist()
    if not (a[:,selected].sum(axis=1)<=1).all():raise AssertionError('IC collision')
    return [valid[j] for j in selected],dict(
        candidate_count=len(examples),contained_candidates=len(valid),
        selected=selected,maximum_in_this_family=len(selected),optimal=True,
        candidates=[dict(origin_xy=[e.frame.origin.real,e.frame.origin.imag],
            axis_xy=[e.frame.x_axis.real,e.frame.x_axis.imag],reflected=e.frame.reflected,
            turn=e.metadata.get('turn',0)) for e in valid])


def sampler_for_examples(examples, D, *, noise_strength=.0001, seed=None, batch_size=500):
    """Reuse the existing actual adaptive execution with an explicit allocation."""
    import numpy as np
    from .fixed_boundary_escape import FixedBoundaryEscapeSampler
    from ._construction._positioned_escape import make_positioned_escape_branches
    from ._decoding._anchored_desaturation import AnchoredDesaturationDecoder
    sampler=FixedBoundaryEscapeSampler.__new__(FixedBoundaryEscapeSampler)
    sampler.batch_size=batch_size
    sampler.examples=examples
    if any(e.target!=examples[0].target for e in examples):
        raise ValueError('winner changed common target')
    noise=gen.NoiseModel.uniform_depolarizing(noise_strength) if noise_strength else None
    sampler.branches=make_positioned_escape_branches(examples,
        allocation=existing_allocation(D),noise_model=noise)
    sampler.num_qubits=len(sampler.branches.allocation)
    sampler.num_sites=len(examples)
    sampler.num_ic_detectors=sampler.branches.prefix.num_detectors
    groups=[[] for _ in examples]
    for i,coords in sampler.branches.prefix.get_detector_coordinates().items():
        if len(coords)<6 or int(coords[5]) not in range(len(examples)):
            raise ValueError('missing IC site annotation')
        groups[int(coords[5])].append(i)
    sampler.ic_detectors=[np.array(g,dtype=np.int64) for g in groups]
    sampler.decoders=[]
    for i,c in enumerate(sampler.branches.single_circuits):
        if len(sampler.ic_detectors[i])+sampler.branches.suffixes[i].num_detectors!=c.num_detectors:
            raise ValueError('detector record linkage changed')
        sampler.decoders.append(AnchoredDesaturationDecoder(c) if noise else None)
    a,b=np.random.SeedSequence(seed).spawn(2)
    sampler._winner_rng=np.random.default_rng(a)
    sampler._noise_rng=np.random.default_rng(b)
    return sampler


