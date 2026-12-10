"""Positioned Gidney escape circuits, with explicit allocation checks.

An embedding moves the WHOLE reference escape patch. It does not turn an
interior seed into an interior graft of an unchanged outer boundary. Callers
may supply an allocation; out-of-domain gates are rejected, never clipped.
Without one, all required positions (including protrusions) are allocated.
The reference operations, stabilizer labels, and measurement schedule are
preserved exactly. No state transport or nonlocal gates are introduced.
"""
from dataclasses import dataclass
from typing import AbstractSet, Literal, Sequence

import stim

import gen
from ._cultivation_stage import (
    make_inject_and_cultivate_chunks_d3,
    make_inject_and_cultivate_chunks_d5,
)
from ._escape_stage import (
    make_color_code_to_big_matchable_code_escape_chunks,
    make_hybrid_color_surface_code,
    make_post_escape_matchable_code,
)
from ._integration import flow_to_extra_coords


@dataclass(frozen=True)
class SiteFrame:
    """Square-lattice isometry of an IC and its associated escape patch."""

    origin: complex = 0
    x_axis: complex = 1
    reflected: bool = False

    def __post_init__(self):
        if self.x_axis not in (1, -1, 1j, -1j):
            raise ValueError('x_axis must be a square-lattice unit direction')
        if not (float(self.origin.real).is_integer() and float(self.origin.imag).is_integer()):
            raise ValueError('origin must lie on the integer physical lattice')

    def __call__(self, q: complex) -> complex:
        return self.origin + self.x_axis * (q.conjugate() if self.reflected else q)


class EscapeOutsideAllocation(ValueError):
    def __init__(self, missing: AbstractSet[complex]):
        self.missing = frozenset(missing)
        super().__init__(f'escape requires {len(missing)} qubit positions outside allocation')


@dataclass
class PositionedEscape:
    frame: SiteFrame
    ic_chunks: list
    escape_chunks: list
    hybrid_code: gen.StabilizerCode
    final_code: gen.StabilizerCode
    required_qubits: frozenset[complex]

    def connected_circuit(self) -> stim.Circuit:
        """One compilation; there is no artificial MPP at the IC/escape join."""
        return gen.compile_chunks_into_circuit(
            [*self.ic_chunks, *self.escape_chunks],
            add_mpp_boundaries=True,
            flow_to_extra_coords_func=flow_to_extra_coords,
        )


def _chunk_qubits(chunks) -> frozenset[complex]:
    result = set()
    for chunk in chunks:
        if isinstance(chunk, gen.ChunkLoop):
            result.update(_chunk_qubits(chunk.chunks))
        elif isinstance(chunk, gen.Chunk):
            result.update(chunk.q2i)
    return frozenset(result)


def make_positioned_escape(
    *,
    dcolor: int,
    dsurface: int,
    frame: SiteFrame,
    allocation: AbstractSet[complex] | None = None,
    basis: Literal['X', 'Y', 'Z'] = 'Y',
    r_growing: int = 3,
    r_end: int = 2,
) -> PositionedEscape:
    """Embed the reference escape, rejecting insufficient physical space.

    Build all gates in the canonical frame BEFORE transforming their positions.
    Passing a translation into the old direction-based builder is not safe:
    its initialization half-plane and shingle directions assume origin zero.
    """
    if dcolor not in (3, 5):
        raise ValueError('unitary IC is implemented for dcolor=3 or 5')
    if dsurface < 2 * dcolor or r_growing < 1 or r_end < 0:
        raise ValueError('require dsurface >= 2*dcolor, r_growing >= 1, r_end >= 0')
    if basis != 'Y':
        raise ValueError('connected unitary cultivation currently uses the Y proxy')
    factory = (make_inject_and_cultivate_chunks_d3 if dcolor == 3
               else make_inject_and_cultivate_chunks_d5)
    ic = [c.with_transformed_coords(frame) for c in factory(style='unitary')]
    escape = [c.with_transformed_coords(frame) for c in
              make_color_code_to_big_matchable_code_escape_chunks(
                  dcolor=dcolor, dsurface=dsurface, basis=basis,
                  r_growing=r_growing, r_end=r_end)]
    required = _chunk_qubits([*ic, *escape])
    if allocation is not None and (missing := required - allocation):
        raise EscapeOutsideAllocation(missing)
    return PositionedEscape(
        frame=frame, ic_chunks=ic, escape_chunks=escape,
        hybrid_code=make_hybrid_color_surface_code(
            dcolor=dcolor, dsurface=dsurface, obs_location='right'
        ).with_transformed_coords(frame),
        final_code=make_post_escape_matchable_code(
            dcolor=dcolor, dsurface=dsurface
        ).with_transformed_coords(frame),
        required_qubits=required,
    )


@dataclass
class PositionedEscapeBranches:
    """Parallel IC prefix and continuous escape for each possible winner.

    branch(winner) is a FIXED-outcome diagnostic circuit. The caller must use
    actual IC detector outcomes to select a passing winner. It does not itself
    simulate adaptive selection or estimate multiplexing acceptance/cost.
    """

    prefix: stim.Circuit
    suffixes: list[stim.Circuit]
    reset_losers: list[stim.Circuit]
    sites: tuple[PositionedEscape, ...]
    allocation: frozenset[complex]
    single_circuits: tuple[stim.Circuit, ...]

    def branch(self, winner: int) -> stim.Circuit:
        if not 0 <= winner < len(self.sites):
            raise ValueError('winner index outside site list')
        result = stim.Circuit()
        for inst in (self.prefix + self.reset_losers[winner] + self.suffixes[winner]).flattened():
            if inst.name == 'OBSERVABLE_INCLUDE':
                if inst.gate_args_copy() != [winner]:
                    continue
                result.append('OBSERVABLE_INCLUDE', inst.targets_copy(), 0)
            else:
                result.append(inst)
        return result


def make_positioned_escape_branches(
    sites: Sequence[PositionedEscape], *, allocation: AbstractSet[complex] | None = None,
    noise_model: gen.NoiseModel | None = None,
) -> PositionedEscapeBranches:
    """Interleave disjoint ICs, reset losers, and retain winner record links.

    Noise follows the existing shared sampler: apply it once to the parallel
    prefix; take each suffix from its connected noisy single-site circuit.
    Loser cleanup resets retain the existing ideal zero-duration convention.
    """
    from cultiv._decoding._shared_qubit_sampler import (
        _as_circuit, _ic_measurement_count, _split_tick_index,
        _to_physical_frame, _interleave_with_record_map, _remap_suffix_records,
    )
    if not sites:
        raise ValueError('need at least one IC')
    available = (frozenset().union(*(s.required_qubits for s in sites))
                 if allocation is None else frozenset(allocation))
    master = {q: i for i, q in enumerate(sorted(available, key=lambda q: (q.real, q.imag)))}
    occupied, supports = set(), []
    prefixes, suffixes = [], []
    singles = []
    measurement_count = None
    for i, site in enumerate(sites):
        if missing := site.required_qubits - available:
            raise EscapeOutsideAllocation(missing)
        support = _chunk_qubits(site.ic_chunks)
        if occupied & support:
            raise ValueError('IC supports overlap')
        occupied.update(support)
        supports.append(support)
        n = _ic_measurement_count(site.ic_chunks)
        if measurement_count is not None and n != measurement_count:
            raise ValueError('all ICs must have the same measurement schedule')
        measurement_count = n
        circuit = site.connected_circuit().flattened()
        coords = circuit.get_final_qubit_coordinates()
        remap = {j: master[complex(*xy[:2])] for j, xy in coords.items()}
        split = _split_tick_index(circuit, n)
        prefixes.append(_to_physical_frame(circuit[:split+1], remap, 0, i))
        suffix_circuit = (noise_model.noisy_circuit_skipping_mpp_boundaries(circuit).flattened()
                          if noise_model is not None else circuit)
        suffix_split = _split_tick_index(suffix_circuit, n)
        singles.append(suffix_circuit)
        suffixes.append(_to_physical_frame(suffix_circuit[suffix_split+1:], remap, 0, i))
    merged, records = _interleave_with_record_map(prefixes)
    header = stim.Circuit()
    for q, i in master.items():
        header.append('QUBIT_COORDS', [i], [q.real, q.imag])
    prefix = header + _as_circuit(merged)
    if noise_model is not None:
        prefix = noise_model.noisy_circuit_skipping_mpp_boundaries(prefix)
    resets, tails = [], []
    for i in range(len(sites)):
        reset = stim.Circuit()
        reset.append('R', sorted(master[q] for q in occupied - supports[i]))
        resets.append(reset)
        tails.append(_as_circuit(_remap_suffix_records(
            suffixes[i], records[i], prefix.num_measurements)))
    return PositionedEscapeBranches(prefix, tails, resets, tuple(sites), available, tuple(singles))
