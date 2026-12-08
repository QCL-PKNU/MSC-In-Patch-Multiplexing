"""Reference diagnostic: translated whole-patch adaptive Gidney escape.

NOT the requested fixed-common-target corner/edge/interior implementation.
Its successful tests must not be cited as verification of that implementation.

Only the selected site's entire grafted patch executes. Its boundary moves with
the IC; the allocation is the union of all possible winner footprints. There
is no independently imposed background surface-code grid. This is the existing
Clifford/Y proxy, with the reference noise and desaturation postselection rules.
"""
import collections
import math
import time
from dataclasses import dataclass
from typing import AbstractSet, Sequence

import numpy as np
import sinter
import stim

import gen
from cultiv._construction._positioned_escape import (
    EscapeOutsideAllocation,
    PositionedEscape,
    PositionedEscapeBranches,
    SiteFrame,
    make_positioned_escape,
    make_positioned_escape_branches,
)
from cultiv._decoding._desaturation_sampler import CompiledDesaturationSampler


def select_passing_site(passed: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Uniform choice among passing sites per shot; -1 means every site failed."""
    passed = np.asarray(passed, dtype=np.bool_)
    if passed.ndim != 2 or passed.shape[0] == 0:
        raise ValueError('passed must have shape (positive site count, shot count)')
    counts = passed.sum(axis=0)
    ranks = rng.integers(np.maximum(counts, 1))
    winners = np.argmax(passed.cumsum(axis=0) > ranks, axis=0)
    winners[counts == 0] = -1
    return winners


@dataclass
class EscapeBatch:
    """Shot-level evidence; errors are defined only on kept shots."""

    passed: np.ndarray
    winners: np.ndarray
    kept: np.ndarray
    errors: np.ndarray
    gaps: np.ndarray
    seconds: float

    def stats(self) -> sinter.AnonTaskStats:
        counts = collections.Counter()
        counts['ic_discard'] = int(np.count_nonzero(self.winners < 0))
        counts['escape_discard'] = int(np.count_nonzero((self.winners >= 0) & ~self.kept))
        for site in range(self.passed.shape[0]):
            counts[f'selected_site_{site}'] = int(np.count_nonzero(self.winners == site))
        for error, gap in zip(self.errors[self.kept], self.gaps[self.kept]):
            label = str(round(float(gap))) if np.isfinite(gap) else 'ideal'
            counts[('E' if error else 'C') + label] += 1
        return sinter.AnonTaskStats(
            shots=len(self.winners), discards=int(np.count_nonzero(~self.kept)),
            errors=int(np.count_nonzero(self.errors)), seconds=self.seconds,
            custom_counts=counts,
        )


class PositionedEscapeSampler:
    """Run IC, select once, continue its state/records, then matching-decode.

    IC failures are determined after the whole parallel prefix. Losing ICs are
    reset with the existing ideal, zero-duration cleanup convention. No second
    winner is chosen after escape postselection fails. Seeds reproduce runs
    with the same Stim version, machine, batch size and sequence of calls.
    """

    def __init__(
        self, *, dcolor: int, dsurface: int, frames: Sequence[SiteFrame],
        noise_strength: float = .001, r_growing: int | None = None,
        r_end: int = 2, allocation: AbstractSet[complex] | None = None,
        seed: int | None = None, batch_size: int = 256,
    ):
        if not frames:
            raise ValueError('need at least one IC site')
        if not math.isfinite(noise_strength) or not 0 <= noise_strength < .5:
            raise ValueError('noise_strength must be finite and in [0, .5)')
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        self.batch_size = batch_size
        # Construct the physics once, then transform ALL chunks and both codes.
        base = make_positioned_escape(
            dcolor=dcolor, dsurface=dsurface, frame=SiteFrame(),
            r_growing=dcolor if r_growing is None else r_growing, r_end=r_end,
        )
        sites = [PositionedEscape(
            frame=f,
            ic_chunks=[c.with_transformed_coords(f) for c in base.ic_chunks],
            escape_chunks=[c.with_transformed_coords(f) for c in base.escape_chunks],
            hybrid_code=base.hybrid_code.with_transformed_coords(f),
            final_code=base.final_code.with_transformed_coords(f),
            required_qubits=frozenset(f(q) for q in base.required_qubits),
        ) for f in frames]
        noise = gen.NoiseModel.uniform_depolarizing(noise_strength) if noise_strength else None
        self.branches: PositionedEscapeBranches = make_positioned_escape_branches(
            sites, allocation=allocation, noise_model=noise,
        )
        self.num_qubits = len(self.branches.allocation)
        self.num_sites = len(sites)
        self.num_ic_detectors = self.branches.prefix.num_detectors
        grouped = [[] for _ in sites]
        for index, coords in self.branches.prefix.get_detector_coordinates().items():
            if len(coords) < 6 or int(coords[5]) not in range(self.num_sites):
                raise ValueError('missing site annotation in IC detector')
            grouped[int(coords[5])].append(index)
        self.ic_detectors = [np.array(ids, dtype=np.int64) for ids in grouped]
        self.decoders = []
        for site, circuit in enumerate(self.branches.single_circuits):
            if len(self.ic_detectors[site]) + self.branches.suffixes[site].num_detectors != circuit.num_detectors:
                raise ValueError('IC/escape detector count does not match connected reference')
            # At p=0 there is no matching graph. This mode checks noiseless
            # execution directly; it is not an error-correcting decoder.
            self.decoders.append(None if noise is None else CompiledDesaturationSampler.from_task(
                sinter.Task(circuit=circuit, detector_error_model=circuit.detector_error_model(
                    decompose_errors=True, ignore_decomposition_failures=True)),
            ))
        winner_seed, noise_seed = np.random.SeedSequence(seed).spawn(2)
        self._winner_rng = np.random.default_rng(winner_seed)
        self._noise_rng = np.random.default_rng(noise_seed)

    def _seed(self) -> int:
        return int(self._noise_rng.integers(0, 2**63))

    def _run_ic(self, shots: int) -> stim.FlipSimulator:
        sim = stim.FlipSimulator(batch_size=shots, num_qubits=self.num_qubits, seed=self._seed())
        sim.do(self.branches.prefix)
        return sim

    def _run_escape(self, sim: stim.FlipSimulator, site: int) -> stim.FlipSimulator:
        result = sim.copy(seed=self._seed())
        result.do(self.branches.reset_losers[site])
        result.do(self.branches.suffixes[site])
        return result

    def _decode(self, sim: stim.FlipSimulator, site: int, mask: np.ndarray):
        all_dets = sim.get_detector_flips()
        ic = all_dets[self.ic_detectors[site]][:, mask]
        if ic.any():
            raise AssertionError('selected site failed IC')
        dets = np.concatenate([ic, all_dets[self.num_ic_detectors:, mask]], axis=0).T
        actual = sim.get_observable_flips()[site, mask]
        n = int(mask.sum())
        errors = np.zeros(n, dtype=np.bool_)
        gaps = np.full(n, np.nan)
        decoder = self.decoders[site]
        if decoder is None:
            if dets.any():
                raise AssertionError('nonzero syndrome in noiseless execution')
            return np.ones(n, dtype=np.bool_), actual, np.full(n, np.inf)
        padded = np.zeros((n, decoder.num_dets), dtype=np.bool_)
        padded[:, :dets.shape[1]] = dets
        packed = np.packbits(padded, axis=1, bitorder='little')
        keep = ~np.any(packed & decoder._discard_mask, axis=1)
        if keep.any():
            predicted, gap = decoder._decode_batch_overwrite_last_byte(packed[keep])
            errors[keep] = predicted ^ actual[keep]
            gaps[keep] = gap
        return keep, errors, gaps

    def sample_batch(self, shots: int) -> EscapeBatch:
        if not isinstance(shots, int) or shots < 1:
            raise ValueError('sample_batch requires a positive integer shot count')
        start = time.monotonic()
        sim = self._run_ic(shots)
        dets = sim.get_detector_flips()
        passed = np.array([~dets[indices].any(axis=0) for indices in self.ic_detectors])
        winners = select_passing_site(passed, self._winner_rng)
        kept = np.zeros(shots, dtype=np.bool_)
        errors = np.zeros(shots, dtype=np.bool_)
        gaps = np.full(shots, np.nan)
        for site in np.unique(winners[winners >= 0]):
            mask = winners == site
            escaped = self._run_escape(sim, int(site))
            kept[mask], errors[mask], gaps[mask] = self._decode(escaped, int(site), mask)
        return EscapeBatch(passed, winners, kept, errors, gaps, time.monotonic() - start)

    def sample(self, shots: int) -> sinter.AnonTaskStats:
        if not isinstance(shots, int) or shots < 0:
            raise ValueError('shots must be a nonnegative integer')
        result = sinter.AnonTaskStats()
        while shots:
            n = min(shots, self.batch_size)
            result += self.sample_batch(n).stats()
            shots -= n
        return result


__all__ = ['SiteFrame', 'EscapeOutsideAllocation', 'PositionedEscapeSampler',
           'EscapeBatch', 'select_passing_site']
