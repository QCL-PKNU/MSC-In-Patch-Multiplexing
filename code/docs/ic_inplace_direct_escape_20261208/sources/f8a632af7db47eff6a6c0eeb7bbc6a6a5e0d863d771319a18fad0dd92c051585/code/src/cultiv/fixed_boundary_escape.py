"""Experimental in-place, fixed-final-domain multiplexed escape.

Original Gidney grafting and ablation at each IC location are followed by a
surface-code contraction and boundary growth to the common final domain.
The added deformation has a real time/cost overhead. This is not the original
four-corner protocol's cost, nor a distance-d2 or T-state fidelity certificate.
"""
import math

import numpy as np
import gen
from cultiv._construction._fixed_boundary_escape import make_fixed_boundary_escape
from cultiv._construction._positioned_escape import make_positioned_escape_branches
from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
from cultiv.positioned_escape import PositionedEscapeSampler, EscapeBatch, select_passing_site


class FixedBoundaryEscapeSampler(PositionedEscapeSampler):
    """Select uniformly among actual passing ICs and continue that same state.

    Sites are (physical origin, inward quarter-turn orientation) pairs. All
    branches end on the same physical data domain. IC supports must be
    disjoint; the future escape domains may overlap after loser cleanup.
    """
    def __init__(self, *, sites, dsurface=15, dcolor=3, noise_strength=.0001,
                 seed=None, batch_size=256, r_growing=None, r_local=None, r_deform=None):
        sites=tuple(sites)
        if not sites:raise ValueError('need at least one IC site')
        if not math.isfinite(noise_strength) or not 0<=noise_strength<.5:
            raise ValueError('noise_strength must be finite and in [0,.5)')
        if not isinstance(batch_size,int) or batch_size<1:raise ValueError('batch_size must be positive')
        self.batch_size=batch_size
        self.examples=[make_fixed_boundary_escape(dsurface=dsurface,dcolor=dcolor,origin=q,
            quarter_turns=r,r_growing=r_growing,r_local=r_local,r_deform=r_deform) for q,r in sites]
        domain=self.examples[0].final_code.data_set
        if any(e.final_code.data_set!=domain for e in self.examples):
            raise ValueError('winner branches have different final domains')
        noise=gen.NoiseModel.uniform_depolarizing(noise_strength) if noise_strength else None
        self.branches=make_positioned_escape_branches(
            [e.as_winner_branch() for e in self.examples],noise_model=noise)
        self.num_qubits=len(self.branches.allocation)
        self.num_sites=len(sites)
        self.num_ic_detectors=self.branches.prefix.num_detectors
        grouped=[[] for _ in sites]
        for i,coords in self.branches.prefix.get_detector_coordinates().items():
            if len(coords)<6 or int(coords[5]) not in range(self.num_sites):
                raise ValueError('missing physical IC site annotation')
            grouped[int(coords[5])].append(i)
        self.ic_detectors=[np.array(ids,dtype=np.int64) for ids in grouped]
        self.decoders=[]
        for i,c in enumerate(self.branches.single_circuits):
            if len(self.ic_detectors[i])+self.branches.suffixes[i].num_detectors!=c.num_detectors:
                raise ValueError('connected detector records differ from selected branch')
            self.decoders.append(None if noise is None else AnchoredDesaturationDecoder(c))
        a,b=np.random.SeedSequence(seed).spawn(2)
        self._winner_rng=np.random.default_rng(a)
        self._noise_rng=np.random.default_rng(b)

    def _decode(self, sim, site, mask):
        all_dets=sim.get_detector_flips()
        ic=all_dets[self.ic_detectors[site]][:,mask]
        if ic.any():raise AssertionError('selected IC did not pass')
        dets=np.concatenate([ic,all_dets[self.num_ic_detectors:,mask]],axis=0).T
        actual=sim.get_observable_flips()[site,mask]
        decoder=self.decoders[site]
        if decoder is None:
            if dets.any():raise AssertionError('nonzero noiseless detector')
            return np.ones(len(actual),dtype=np.bool_),actual,np.full(len(actual),np.inf)
        keep,pred,gaps=decoder.decode(dets)
        errors=np.zeros(len(actual),dtype=np.bool_)
        errors[keep]=pred[keep]^actual[keep]
        return keep,errors,gaps


__all__=['make_fixed_boundary_escape','FixedBoundaryEscapeSampler','EscapeBatch','select_passing_site']
