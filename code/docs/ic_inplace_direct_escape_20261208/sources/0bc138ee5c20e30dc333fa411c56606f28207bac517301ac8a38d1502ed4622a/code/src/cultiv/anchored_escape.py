"""Executable anchored Escape examples with Gidney-style desaturation.

Experimental d1=3 Clifford/Y-proxy examples, NOT a general arbitrary-position
construction or a claim of distance d2. The common diamond is fixed before a
winner is chosen. Quarter turns permute that same diamond, and never translate
the final patch to make a selected edge/interior seed into a corner.

Known failure: the D15 edge/interior templates have undetected single faults
at the IC/growth interface and during first growth. MWPM/gap execution does
not fix these faults. These examples must not replace production escapes.
"""
from dataclasses import dataclass,replace
from functools import lru_cache
import json
from pathlib import Path
import gen
import stim
from ._construction._anchored_graft import (
    SeamCheck,make_anchored_graft_candidate,solve_product_initialization,make_connected_candidate,
)
from ._construction._anchored_matchable import (
    assign_seam_colors,ablate_to_degree_two,make_parallel_candidate_round,
)
from ._construction._positioned_escape import SiteFrame,make_positioned_escape
from ._construction._color_code import make_color_code
from ._construction._surface_code import make_surface_code


@dataclass
class AnchoredEscapeExample:
    circuit: stim.Circuit
    initial: gen.StabilizerCode
    target: gen.StabilizerCode
    final_checks: tuple
    physical_parts: dict
    metadata: dict


@lru_cache(maxsize=32)
def _canonical(kind,dsurface):
    target=make_surface_code(dsurface,dsurface)
    recipes=json.loads((Path(__file__).parent/'_construction/_anchored_seam_examples.json').read_text())
    recipe=recipes[kind]
    origin=((dsurface-1)/2+((dsurface-1)/2-2)*1j if kind=='edge' else dsurface-6-1j)
    delta=origin-complex(*recipe['origin_xy'])
    candidate=make_anchored_graft_candidate(dcolor=3,dsurface=dsurface,frame=SiteFrame(origin=origin),
        local_policy=recipe['policy'],seam_extent=recipe['extent'])
    added=[SeamCheck(t['basis'],frozenset(complex(*q)+delta for q in t['data']),
        tuple(complex(*q)+delta for q in t['ancillas'])) for t in recipe['selected']]
    pool_keys={(t.basis,t.data,t.ancillas) for t in candidate.pool}
    if any((t.basis,t.data,t.ancillas) not in pool_keys for t in added):
        raise ValueError('translated local seam is incompatible with the fixed target')
    candidate=replace(candidate,added=added)
    if candidate.diagnose()['anticommuting_pairs']:
        raise ValueError('seam checks do not commute with the fixed target')
    if dsurface==15:
        init={complex(*r['xy']):r['basis'] for r in recipe['initialization']}
    else:
        init,info=solve_product_initialization(candidate,time_limit=30)
        if init is None:raise ValueError(f'no verified initialization found: {info}')
    colors,info=assign_seam_colors(candidate)
    final=ablate_to_degree_two(candidate,colors)
    circuit,parts=make_connected_candidate(candidate,init,rounds=3,
        round_factory=make_parallel_candidate_round,check_colors=colors,final_candidate=final,
        preserve_boundary_detectors=True)
    meta=dict(kind=kind,dcolor=3,target_size=dsurface,claimed_distance=None,
        grown=candidate.diagnose(),final=final.diagnose(),coloring=info,
        input_XYZ_preserved=parts['input_channel']['quantum_channel_preserved'],
        scope='experimental template family; not arbitrary positions')
    return circuit,candidate.initial,target,tuple(final.all_checks),parts,meta


def make_anchored_escape_example(*,kind,dsurface=15,quarter_turns=0):
    """Build one corner, edge or interior template in the fixed common diamond.

    Supported template sizes are 15+4*n. Validation must accompany any new size;
    a successful construction is not a distance or fidelity certificate.
    """
    if kind not in ('corner','edge','interior'):raise ValueError(kind)
    if dsurface<15 or (dsurface-15)%4:raise ValueError('template family requires dsurface=15+4*n')
    if quarter_turns not in range(4):raise ValueError('quarter_turns must be 0..3')
    if kind=='corner':
        site=make_positioned_escape(dcolor=3,dsurface=dsurface,frame=SiteFrame(),r_growing=3,r_end=2)
        circuit=site.connected_circuit();initial=make_color_code(3,obs_location='all')
        target=make_surface_code(dsurface,dsurface)
        final=tuple((t.basis,t.data_set) for t in site.final_code.tiles if t.data_set)
        parts={}
        meta=dict(kind=kind,dcolor=3,target_size=dsurface,claimed_distance=None,
                  reference_Gidney_corner=True,input_XYZ_preserved=True)
    else:
        circuit,initial,target,final,parts,meta=_canonical(kind,dsurface)
    center=dsurface-1
    transform=lambda q:None if q is None else center+(1j**quarter_turns)*(q-center)
    # A rotation about the fixed center must map the common target onto itself.
    assert {transform(q) for q in target.data_set}==target.data_set
    return AnchoredEscapeExample(
        circuit=gen.stim_circuit_with_transformed_coords(circuit,transform),
        initial=initial.with_transformed_coords(transform),target=target,
        final_checks=tuple((b,frozenset(transform(q) for q in qs)) for b,qs in final),
        physical_parts={k:v.with_transformed_coords(transform) for k,v in parts.items()
                        if isinstance(v,gen.Chunk)},
        metadata={**meta,'quarter_turns':quarter_turns,'common_target_moved':False,
                  'production_ready':False,'fault_tolerance_certified':False,
                  'known_D15_single_fault_failure':kind in ('edge','interior') and dsurface==15,
                  'seed_data_xy':[[q.real,q.imag] for q in sorted(initial.with_transformed_coords(transform).data_set,
                                       key=lambda q:(q.real,q.imag))]},
    )
