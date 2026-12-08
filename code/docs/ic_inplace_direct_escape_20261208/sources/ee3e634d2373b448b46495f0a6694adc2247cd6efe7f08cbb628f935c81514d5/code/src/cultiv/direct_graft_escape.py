"""Research circuits grafting an in-place IC directly into a common domain.

No local corner Escape or post-Escape shrink/grow is used for edge/interior
branches. The final code retains Gidney's ablated local region. Frozen layouts
are finite construction witnesses, not an arbitrary-site algorithm or a
certificate of distance d2. Inspect the accompanying validation report before
using any layout as a protocol. Published samplers/results are not modified.
"""
from dataclasses import dataclass
from functools import lru_cache

import gen
import stim

from ._construction._anchored_graft import make_connected_candidate
from ._construction._anchored_matchable import assign_seam_colors
from ._construction._cultivation_stage import make_inject_and_cultivate_chunks_d3
from ._construction._direct_graft import (
    load_direct_graft_candidate,ablate_reference_graft,make_direct_graft_round,
)
from ._construction._positioned_escape import SiteFrame,make_positioned_escape
from ._construction._surface_code import make_surface_code


@dataclass
class DirectGraftEscape:
    frame: SiteFrame
    ic_chunks: list
    circuit: stim.Circuit
    target: gen.StabilizerCode
    final_checks: tuple
    physical_parts: dict
    metadata: dict

    @property
    def required_qubits(self):
        return frozenset(complex(*p[:2]) for p in self.circuit.get_final_qubit_coordinates().values())

    def connected_circuit(self):
        return self.circuit.copy()


@lru_cache(maxsize=32)
def _canonical(kind,dsurface,variant,r_growing,r_attaching,r_end):
    if kind=='corner':
        reference=make_positioned_escape(dcolor=3,dsurface=dsurface,frame=SiteFrame(),
                                        r_growing=r_growing,r_end=r_end)
        return (reference.connected_circuit(),reference.ic_chunks,0j,
                tuple((t.basis,t.data_set) for t in reference.final_code.tiles if t.data_set),
                {},dict(original_corner_reference=True))
    interface_certificate=None
    if variant=='three-sided':
        from ._construction._interior_three_boundary import load_three_boundary_candidate
        candidate,final,initialization,interface_certificate=load_three_boundary_candidate(dsurface=dsurface)
    else:
        candidate,initialization=load_direct_graft_candidate(
            kind,joint=variant=='joint',wide=variant=='wide',halo=variant=='halo',dsurface=dsurface)
        final=ablate_reference_graft(candidate)
    for b in 'XZ':
        if any(sum(bb==b and q in qs for bb,qs in final.all_checks)>2 for q in final.data):
            raise ValueError('final single-basis data error is not graphlike')
    colors,info=assign_seam_colors(candidate)
    if variant=='three-sided':
        from ._construction._staged_three_boundary import make_staged_three_boundary
        circuit,parts=make_staged_three_boundary(candidate,final,initialization,
            first_rounds=r_growing,third_rounds=r_attaching,final_rounds=r_end,
            measured_round_records=True)
    else:
        circuit,parts=make_connected_candidate(candidate,initialization,rounds=r_growing,
            round_factory=make_direct_graft_round,check_colors=colors,final_candidate=final,
            final_rounds=r_end,preserve_boundary_detectors=True,preserve_transition_products=True,
            measured_round_records=True)
    ic=[c.with_transformed_coords(candidate.frame) for c in make_inject_and_cultivate_chunks_d3(style='unitary')]
    meta=dict(grown=candidate.diagnose(),final=final.diagnose(),coloring=info,
              input_channel=parts['input_channel'],origin_xy=[candidate.frame.origin.real,candidate.frame.origin.imag])
    if interface_certificate is not None:
        meta['interfaces_in_canonical_frame']=interface_certificate
        meta['third_interface_complete']=True
        meta['third_attachment_channel']=parts['third_attachment_channel']
        meta['ablation_channel']=parts['ablation_channel']
        meta['rounds_by_stage']={'first_common_graft':r_growing,'three_interface_graft':r_attaching,'matchable':r_end}
        meta['simultaneous_three_interface_attachment']=False
    return circuit,ic,candidate.frame.origin,tuple(final.all_checks),parts,meta


def make_direct_graft_escape(*,kind,dsurface=15,quarter_turns=0,variant=None,
                            r_growing=3,r_attaching=3,r_end=2):
    """Construct a finite D>=15 odd-size family; successful build is not acceptance.

    Supported IC origins before rotation are corner=0, edge=6+6j, interior=8.
    Rotations are about the fixed common domain center and preserve its outer
    geometry. No IC state is rotated or moved after it has been prepared.
    The interior default opens its third interface after r_growing rounds
    in the common domain, then stabilizes for r_attaching rounds and ablates.
    This adds real time; only the default 3/3/2 schedule has been fault audited.
    """
    if kind not in ('corner','edge','interior'):raise ValueError(kind)
    if variant is None:variant='three-sided' if kind=='interior' else 'halo'
    if dsurface<15 or dsurface%2!=1:raise ValueError('require odd dsurface >= 15')
    if quarter_turns not in range(4):raise ValueError('quarter_turns must be 0..3')
    if variant not in ('joint','wide','halo','three-sided'):raise ValueError(variant)
    if variant=='three-sided' and kind!='interior':raise ValueError('three-sided variant requires an interior IC')
    if min(r_growing,r_attaching,r_end)<1:raise ValueError('round counts must be positive')
    circuit,ic,origin,checks,parts,meta=_canonical(kind,dsurface,variant,r_growing,r_attaching,r_end)
    center=dsurface-1
    rotation=1j**quarter_turns
    transform=lambda q:None if q is None else center+rotation*(q-center)
    target=make_surface_code(dsurface,dsurface)
    if {transform(q) for q in target.data_set}!=target.data_set:
        raise AssertionError('rotation moved the common target')
    return DirectGraftEscape(
        frame=SiteFrame(origin=transform(origin),x_axis=rotation),
        ic_chunks=[c.with_transformed_coords(transform) for c in ic],
        circuit=gen.stim_circuit_with_transformed_coords(circuit,transform),target=target,
        final_checks=tuple((b,frozenset(transform(q) for q in qs)) for b,qs in checks),
        physical_parts={k:v.with_transformed_coords(transform) for k,v in parts.items() if isinstance(v,gen.Chunk)},
        metadata={**meta,'kind':kind,'dcolor':3,'target_size':dsurface,'quarter_turns':quarter_turns,
                  'variant':variant,'direct_to_common_domain':True,'seed_moved':False,
                  'post_escape_boundary_deformation':False,'claimed_circuit_distance':None,
                  'arbitrary_T_fidelity_verified':False,'production_ready':False},
    )


from .fixed_boundary_escape import FixedBoundaryEscapeSampler


class DirectGraftEscapeSampler(FixedBoundaryEscapeSampler):
    """Run actual parallel ICs, select a passing site, and directly graft it.

    Sites are (kind, quarter_turns) pairs from the finite layout family.
    Existing ideal loser-reset conventions are retained. No post-Escape
    contraction or boundary growth is inserted. Gap thresholds remain a
    caller-controlled analysis choice; sample_batch returns the raw gaps.
    """
    def __init__(self,*,sites=(('corner',0),('edge',0),('interior',0)),dsurface=15,
                 noise_strength=.0001,seed=None,batch_size=256,r_growing=3,r_attaching=3,r_end=2):
        import math
        import numpy as np
        from ._construction._positioned_escape import make_positioned_escape_branches
        from ._decoding._anchored_desaturation import AnchoredDesaturationDecoder
        sites=tuple(sites)
        if not sites:raise ValueError('need at least one IC site')
        if not math.isfinite(noise_strength) or not 0<=noise_strength<.5:
            raise ValueError('noise_strength must be finite and in [0,.5)')
        if not isinstance(batch_size,int) or batch_size<1:raise ValueError('batch_size must be positive')
        self.batch_size=batch_size
        self.examples=[make_direct_graft_escape(kind=k,quarter_turns=r,dsurface=dsurface,
                        r_growing=r_growing,r_attaching=r_attaching,r_end=r_end) for k,r in sites]
        target=self.examples[0].target
        if any(e.target!=target for e in self.examples):raise ValueError('common target changed by winner')
        noise=gen.NoiseModel.uniform_depolarizing(noise_strength) if noise_strength else None
        self.branches=make_positioned_escape_branches(self.examples,noise_model=noise)
        self.num_qubits=len(self.branches.allocation)
        self.num_sites=len(sites)
        self.num_ic_detectors=self.branches.prefix.num_detectors
        grouped=[[] for _ in sites]
        for i,coords in self.branches.prefix.get_detector_coordinates().items():
            if len(coords)<6 or int(coords[5]) not in range(self.num_sites):
                raise ValueError('missing IC site annotation')
            grouped[int(coords[5])].append(i)
        self.ic_detectors=[np.array(ids,dtype=np.int64) for ids in grouped]
        self.decoders=[]
        for i,c in enumerate(self.branches.single_circuits):
            if len(self.ic_detectors[i])+self.branches.suffixes[i].num_detectors!=c.num_detectors:
                raise ValueError('selected-branch detector record count changed')
            self.decoders.append(None if noise is None else AnchoredDesaturationDecoder(c))
        a,b=np.random.SeedSequence(seed).spawn(2)
        self._winner_rng=np.random.default_rng(a)
        self._noise_rng=np.random.default_rng(b)
