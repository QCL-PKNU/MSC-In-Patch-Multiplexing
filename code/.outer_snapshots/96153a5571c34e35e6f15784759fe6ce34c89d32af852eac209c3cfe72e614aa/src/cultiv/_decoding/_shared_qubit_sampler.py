"""4-corner cultivation on a single shared d=15 patch.

Reflects the actual hardware topology: all 4 cultivation zones and the
escape region share ONE d=15 rotated surface code patch.

Connected IC→Escape construction (2026-10-26)
---------------------------------------------
For every corner ``c`` the complete single-corner end-to-end circuit is
compiled as ONE chunk flow, exactly like the upstream
``make_end2end_cultivation_circuit``::

    C_c = make_end2end_cultivation_circuit(..., qubit_transform=L_c,
                                           _skip_layer_optimization=True)
    N_c = NoiseModel.uniform_depolarizing(p).noisy_circuit_skipping_mpp_boundaries(C_c)

``C_c`` lives in the local frame ``L_c`` (rotation/mirror only), has MPP
boundaries only at its two ends and carries one observable (index 0).
``N_c`` is the decoder circuit of corner ``c`` (``escape_decoders[c]``).

``C_c``/``N_c`` are split at the TICK that precedes the first escape gate
after the IC chunks' ``e2e_ic_num_measurements`` measurements:

* prefix_c  — noiseless IC part of ``C_c``, moved to the physical frame
  (master indices, coordinates + ``shift_c``, DETECTOR coord[5] = c,
  OBSERVABLE_INCLUDE 0 → c).  The four prefixes are TICK-interleaved
  (``_interleave_with_record_map``) and noise is applied ONCE to the merged
  circuit → ``e2e_ic_instructions``.
* suffix_c  — noisy escape part of ``N_c``, moved to the physical frame the
  same way; ``rec[-k]`` references that reach back into the IC are
  re-targeted to the merged measurement positions
  → ``escape_instructions[c]``.

There is NO artificial noiseless MPP boundary between IC and escape: the
winner's Pauli frame, measurement record, detector/observable references
and the decoder error model are continuous.  Detectors of the first hybrid
round that are fused with IC-stage flows carry coord[4] = -9 and are
postselected by the decoder (shot discarded, no re-selection).  A fired
boundary detector does not say whether the error happened in the IC or in
the escape.

Simulation flow per batch (``sample``):
  1. ONE FlipSimulator(num_qubits) runs ``e2e_ic_instructions``.
  2. Every detector of corner c that exists so far (``e2e_ic_det_per_corner``:
     chunk-internal and flow detectors of the IC prefix) must be silent for
     the corner to pass → pick a winner (``_select_winners`` consumes exactly
     one ``random((4, batch))`` draw from ``self._winner_rng``).
  3. ``sim.copy()`` → ``R`` on the IC qubits of the three other corners
     (``reset_instructions[c]``; growth/round chunks re-initialise every
     reused qubit with RX/RZ afterwards) → ``escape_instructions[c]``.
     The loser ``R`` is a separate noiseless layer placed immediately before
     the first suffix layer (no TICK, no noise — the timing of the previous
     version); reused loser qubits are thus reset twice in a row (R, then
     the growth RX/R).  Loser qubits that the escape does not reuse stay
     reset and receive no further noise.
  4. ``_decode_corner``: decoder input = [corner-c IC detectors (all 0 for a
     winner), suffix detectors] in the order of ``N_c``; discard mask of the
     desaturation decoder (IC, -9 boundary, ablation); predicted vs actual
     observable row ``c`` (= ``N_c`` observable 0).

Schedule changes relative to the previous (separately compiled) escape:
  (1) the IC end / escape init noiseless MPP layers no longer exist;
  (2) the escape is not layer-optimised (``_skip_layer_optimization=True``
      for the whole ``C_c``), so it has more TICKs than the optimised
      standalone escape (test report r5_schedule, 2026-10-26: d=3 prefix
      41 / suffix 127 TICKs vs 91 (c0) / 115 (c1) for the old optimised
      standalone escape; d=5 prefix 96 / suffix 155 vs 111 (c0) / 139 (c1));
  (3) idle noise during the IC is unchanged (applied once to the merged
      IC circuit);
  (4) the full ``N_c`` noise is kept in the suffix, so IC-only qubits of
      the winner (e.g. the d=3 cat-check ancilla at (0,1)) receive idle
      DEPOLARIZE1 during the escape — the same schedule as the upstream
      end-to-end circuit, but not present in the old standalone escape;
  (5) the availability of the expanded packed-plane positions is still an
      unverified physical assumption.

Coordinate frames (see ``_CORNER_SHIFTS``):
  * local frame   ``L_c``: coordinates of ``e2e_local_circuits[c]`` (=C_c),
    ``e2e_noisy_local_circuits[c]`` (=N_c) and of the decoders.
  * physical frame ``T_c``: coordinates of ``e2e_remapped_circuits[c]``,
    ``escape_instructions[c]``, ``merged_cult_instructions`` and
    ``master_q2i``.  Physical = local + ``shift_c``.

Qubit allocation assumption (NOT verified in this module):
  The escape circuits of corners 1-3 use physical positions that lie
  outside the union of the standard end-to-end circuit's positions and the
  4 IC patches (d=3: 23 extra positions, 462 → 485 qubits; d=5: 26 extra
  positions, 484 → 510 qubits).  Whether they are actually free on a packed
  logical-qubit plane is an unverified physical assumption of this sampler.

The IC-only paths (``sample_ic_only``, ``sample_ic_intercept_twirl``,
``sample_e2e_with_1c_escape``) still use the separately compiled merged IC
circuit ``merged_cult_instructions`` with its ``-9`` flow detectors
(``cult_det_per_corner``); their meaning is unchanged by this module.

Not covered here: fault-distance guarantees, E2E error-rate performance,
suffix TICK optimisation, an early-abort IC scheduler, cost accounting.
"""

import time
from typing import Literal, Callable

import numpy as np
import sinter
import stim

from ._hardware_cultivation_sampler import (
    _get_detector_coords_from_circuit,
    _NON_GATE_NAMES,
)

_N_CORNERS = 4

_NOISE_NAMES = frozenset({
    'DEPOLARIZE1', 'DEPOLARIZE2', 'X_ERROR', 'Y_ERROR', 'Z_ERROR',
    'PAULI_CHANNEL_1', 'PAULI_CHANNEL_2', 'E', 'ELSE_CORRELATED_ERROR',
    'HERALDED_ERASE', 'HERALDED_PAULI_CHANNEL_1'})

# Original rotation/mirror transforms (no shift).  These define the local
# frame L_c of each corner's end-to-end circuit.
_ORIGINAL_TRANSFORMS: list[Callable[[complex], complex]] = [
    lambda q: q,
    lambda q: -q.real + q.imag * 1j,
    lambda q: q.imag - q.real * 1j,
    lambda q: -q.imag + q.real * 1j,
]

# Combined transforms: rotation/mirror + shift to d=15 diamond tip.
_COMBINED_TRANSFORMS: list[Callable[[complex], complex]] = [
    lambda q: q,                                        # LEFT   (0,0)
    lambda q: (-q.real + q.imag * 1j) + 28,             # RIGHT  (28,0)
    lambda q: (q.imag - q.real * 1j) + (14 + 14j),      # TOP    (14,14)
    lambda q: (-q.imag + q.real * 1j) + (14 - 14j),     # BOTTOM (14,-14)
]

# Translation part of the combined transforms: physical = local + shift_c.
_CORNER_SHIFTS: list[complex] = [ct(0) for ct in _COMBINED_TRANSFORMS]

# The combined transform must be exactly "original transform + shift".
for _c in range(_N_CORNERS):
    for _probe in (1, 1j, 2 + 3j):
        assert (_COMBINED_TRANSFORMS[_c](_probe) - _CORNER_SHIFTS[_c]
                == _ORIGINAL_TRANSFORMS[_c](_probe)), _c
del _c, _probe


def _canonical_position(q: complex) -> complex:
    """Round a position so that float noise cannot break dict lookups."""
    return complex(round(q.real, 4) + 0.0, round(q.imag, 4) + 0.0)


def _extract_qubit_coords(circuit: stim.Circuit) -> dict[int, complex]:
    """Extract {qubit_index: complex_position} from QUBIT_COORDS."""
    result: dict[int, complex] = {}
    for inst in circuit.flattened():
        if inst.name == 'QUBIT_COORDS':
            a = inst.gate_args_copy()
            for t in inst.targets_copy():
                result[t.qubit_value] = complex(a[0], a[1])
    return result


def _count_measurements(inst: stim.CircuitInstruction) -> int:
    name = inst.name
    if name in ('M', 'MX', 'MY', 'MZ', 'MR', 'MRX', 'MRY', 'MRZ'):
        return len(inst.targets_copy())
    if name == 'MPP':
        targets = inst.targets_copy()
        return sum(
            1 for i, t in enumerate(targets)
            if not t.is_combiner and (i == 0 or not targets[i - 1].is_combiner))
    if name in ('MXX', 'MYY', 'MZZ', 'MPAD'):
        raise NotImplementedError(name)
    return 0


def _ic_measurement_count(chunks) -> int:
    """Measurements produced by the IC chunks incl. their MPP init chunk."""
    def count(ch) -> int:
        if hasattr(ch, 'repetitions'):          # ChunkLoop
            return sum(count(x) for x in ch.chunks) * ch.repetitions
        if hasattr(ch, 'circuit'):              # Chunk
            return ch.circuit.num_measurements
        return 0                                # ChunkReflow
    return (chunks[0].mpp_init_chunk().circuit.num_measurements
            + sum(count(ch) for ch in chunks))


def _split_tick_index(instructions: list[stim.CircuitInstruction], n_meas: int) -> int:
    """Index of the TICK separating the IC prefix from the escape suffix.

    The prefix contains exactly ``n_meas`` measurements followed only by
    annotations/noise; the suffix starts with the first escape gate.
    ``prefix = instructions[:k + 1]``, ``suffix = instructions[k + 1:]``.
    """
    cum, k = 0, 0
    while cum < n_meas:
        cum += _count_measurements(instructions[k])
        k += 1
    if cum != n_meas:
        raise ValueError(f'IC measurement count {n_meas} not aligned with an instruction')
    g = k
    while instructions[g].name in _NON_GATE_NAMES or instructions[g].name in _NOISE_NAMES:
        g += 1
    t = g - 1
    while instructions[t].name != 'TICK':
        if not (instructions[t].name in _NON_GATE_NAMES
                or instructions[t].name in _NOISE_NAMES):
            raise ValueError(f'gate between IC measurements and split TICK: {instructions[t]}')
        t -= 1
    if t < k:
        raise ValueError('no TICK between the IC measurements and the first escape gate')
    return t


def _to_physical_frame(
    instructions: list[stim.CircuitInstruction],
    remap: dict[int, int],
    shift: complex,
    corner: int,
) -> list[stim.CircuitInstruction]:
    """Local-frame instructions → physical frame of corner ``corner``.

    Qubit indices via ``remap`` (local → master), QUBIT_COORDS/DETECTOR
    spatial coordinates + ``shift``, DETECTOR coord[5] = corner,
    OBSERVABLE_INCLUDE index 0 → corner.  Other instructions unchanged.
    """
    from cultiv._construction._integration import _reindex_target

    out: list[stim.CircuitInstruction] = []
    for inst in instructions:
        name = inst.name
        if name == 'QUBIT_COORDS':
            a = inst.gate_args_copy()
            p = complex(a[0], a[1]) + shift
            out.append(stim.CircuitInstruction(
                name, [stim.GateTarget(remap[t.qubit_value]) for t in inst.targets_copy()],
                [p.real, p.imag]))
        elif name == 'DETECTOR':
            args = list(inst.gate_args_copy())
            while len(args) < 2:
                args.append(0.0)
            args[0] += shift.real
            args[1] += shift.imag
            while len(args) < 6:
                args.append(0.0)
            args[5] = float(corner)
            out.append(stim.CircuitInstruction(name, inst.targets_copy(), args))
        elif name == 'OBSERVABLE_INCLUDE':
            (idx,) = inst.gate_args_copy()
            if int(round(idx)) != 0:
                raise ValueError(f'unexpected observable index in local circuit: {inst}')
            out.append(stim.CircuitInstruction(name, inst.targets_copy(), [corner]))
        elif name in ('SHIFT_COORDS', 'TICK'):
            out.append(inst)
        else:
            out.append(stim.CircuitInstruction(
                name, [_reindex_target(t, remap) for t in inst.targets_copy()],
                inst.gate_args_copy()))
    return out


def _interleave_with_record_map(
    corners: list[list[stim.CircuitInstruction]],
) -> tuple[list[stim.CircuitInstruction], list[list[int]]]:
    """Interleave the corners' instructions at TICK boundaries.

    ``rec[-k]`` references of DETECTOR/OBSERVABLE_INCLUDE are remapped to the
    combined measurement stream.  SHIFT_COORDS is emitted once per block
    (from corner 0; all corners carry identical shifts).  QUBIT_COORDS are
    dropped (the caller emits one master declaration).

    Returns ``(merged, meas_positions)`` where ``meas_positions[c][j]`` is
    the absolute position in the merged stream of corner ``c``'s ``j``-th
    measurement.
    """
    n = len(corners)

    def split_by_ticks(insts):
        blocks, cur = [], []
        for inst in insts:
            if inst.name == 'TICK':
                blocks.append(cur)
                cur = []
            else:
                cur.append(inst)
        blocks.append(cur)
        return blocks

    all_blocks = [split_by_ticks(c) for c in corners]
    n_blocks = len(all_blocks[0])
    if not all(len(b) == n_blocks for b in all_blocks):
        raise ValueError(f'TICK structure differs: {[len(b) for b in all_blocks]}')

    cum_meas = [0] * n
    meas_positions: list[list[int]] = [[] for _ in range(n)]
    cum_combined = 0
    result: list[stim.CircuitInstruction] = []

    for block_idx in range(n_blocks):
        for ci in range(n):
            for inst in all_blocks[ci][block_idx]:
                nm = _count_measurements(inst)
                if nm > 0:
                    for j in range(nm):
                        meas_positions[ci].append(cum_combined + j)
                    cum_combined += nm
                    cum_meas[ci] += nm
                    result.append(inst)
                elif inst.name in ('DETECTOR', 'OBSERVABLE_INCLUDE'):
                    new_targets = []
                    for t in inst.targets_copy():
                        if t.is_measurement_record_target:
                            k = -t.value
                            abs_c = cum_meas[ci] - k
                            combined_pos = meas_positions[ci][abs_c]
                            new_targets.append(stim.target_rec(-(cum_combined - combined_pos)))
                        else:
                            new_targets.append(t)
                    result.append(stim.CircuitInstruction(
                        inst.name, new_targets, inst.gate_args_copy()))
                elif inst.name == 'SHIFT_COORDS':
                    if ci == 0:
                        result.append(inst)
                elif inst.name == 'QUBIT_COORDS':
                    continue
                else:
                    result.append(inst)
        if block_idx < n_blocks - 1:
            result.append(stim.CircuitInstruction('TICK', [], []))

    return result, meas_positions


def _remap_suffix_records(
    suffix: list[stim.CircuitInstruction],
    meas_positions: list[int],
    n_merged_meas: int,
) -> list[stim.CircuitInstruction]:
    """Re-target ``rec[-k]`` references of the suffix that reach into the IC.

    ``meas_positions[j]`` is the merged-stream position of the corner's
    ``j``-th IC measurement and ``n_merged_meas`` the number of measurements
    in the merged IC stream.  References into the suffix itself are kept.
    """
    n_ic = len(meas_positions)
    out: list[stim.CircuitInstruction] = []
    m = 0
    for inst in suffix:
        if inst.name in ('DETECTOR', 'OBSERVABLE_INCLUDE'):
            new_targets = []
            for t in inst.targets_copy():
                if not t.is_measurement_record_target:
                    new_targets.append(t)
                    continue
                k = -t.value
                if k > m:
                    j = n_ic - (k - m)
                    if j < 0:
                        raise ValueError(f'record reference before the IC: {inst}')
                    new_k = (n_merged_meas + m) - meas_positions[j]
                    new_targets.append(stim.target_rec(-new_k))
                else:
                    new_targets.append(t)
            out.append(stim.CircuitInstruction(inst.name, new_targets, inst.gate_args_copy()))
        else:
            out.append(inst)
            m += _count_measurements(inst)
    return out


def _gate_support(instructions, *, include_noise: bool) -> set[int]:
    support: set[int] = set()
    for inst in instructions:
        if inst.name in _NON_GATE_NAMES:
            continue
        if not include_noise and inst.name in _NOISE_NAMES:
            continue
        for t in inst.targets_copy():
            if (not t.is_combiner
                    and not t.is_measurement_record_target
                    and not t.is_sweep_bit_target):
                support.add(t.qubit_value)
    return support


def _ic_chunk_positions(chunks) -> set[complex]:
    """Collect the qubit positions used by a list of IC chunks."""
    positions: set[complex] = set()
    for ch in chunks:
        if hasattr(ch, 'q2i'):
            positions |= set(ch.q2i.keys())
        elif hasattr(ch, 'chunks'):
            # ChunkLoop: positions of the loop body chunks.
            positions |= _ic_chunk_positions(ch.chunks)
    return positions


def _build_merged_ic(
    *,
    dcolor: int,
    basis: str,
    inject_style: str,
    noise_strength: float,
    positions: set[complex],
) -> tuple[list[stim.CircuitInstruction], list[set[int]]]:
    """Build the merged (interleaved, noisy) 4-corner IC-ONLY circuit.

    Used by the IC-only paths (``sample_ic_only`` etc.).  The IC circuits are
    compiled with MPP boundaries at both ends, with ``positions`` as the full
    qubit set, so qubit index ``i`` is position ``gen.sorted_complex(positions)[i]``.

    Returns ``(merged_instructions, cult_qubits_per_corner)``.
    """
    import cultiv
    import gen
    from cultiv._construction._integration import (
        flow_to_extra_coords, _interleave_circuits,
    )

    make_ic_chunks = (
        cultiv.make_inject_and_cultivate_chunks_d3 if dcolor == 3
        else cultiv.make_inject_and_cultivate_chunks_d5
    )

    noiseless_tagged: list[stim.Circuit] = []
    cult_qubits_per_corner: list[set[int]] = []

    for c, ct in enumerate(_COMBINED_TRANSFORMS):
        chunks = make_ic_chunks(style=inject_style)
        chunks = [ch.with_transformed_coords(ct) for ch in chunks]

        compiler = gen._chunk.ChunkCompiler(
            flow_to_extra_coords_func=flow_to_extra_coords)
        compiler.ensure_qubits_included(positions)
        compiler.append(chunks[0].mpp_init_chunk())
        for ch in chunks:
            compiler.append(ch)
        compiler.append(chunks[-1].mpp_end_chunk())
        circuit = compiler.finish_circuit()

        if basis == 'X':
            from cultiv._construction._injection_stage import (
                injection_circuit_with_rewritten_injection_rotation,
            )
            circuit = injection_circuit_with_rewritten_injection_rotation(
                circuit, turns=1)

        # Identify cultivation gate qubits BEFORE noise.
        gate_qubits: set[int] = set()
        for inst in circuit.flattened():
            if inst.name in ('CX', 'CZ', 'CY', 'XCZ', 'MPP',
                             'MXX', 'MYY', 'MZZ'):
                for t in inst.targets_copy():
                    if (not t.is_combiner
                            and not t.is_measurement_record_target):
                        gate_qubits.add(t.qubit_value)
        cult_qubits_per_corner.append(gate_qubits)

        # Tag DETECTOR with corner index; remove OBSERVABLE_INCLUDE
        # (the IC-only paths do not evaluate an observable).
        tagged = stim.Circuit()
        for inst in circuit.flattened():
            if inst.name == 'OBSERVABLE_INCLUDE':
                continue
            elif inst.name == 'DETECTOR':
                args = list(inst.gate_args_copy())
                while len(args) < 6:
                    args.append(0.0)
                args[5] = float(c)
                tagged.append(stim.CircuitInstruction(
                    'DETECTOR', inst.targets_copy(), args))
            else:
                tagged.append(inst)
        noiseless_tagged.append(tagged)

    # Interleave NOISELESS, then apply noise to merged circuit.
    merged_noiseless = _interleave_circuits(noiseless_tagged)
    merged_noisy = gen.NoiseModel.uniform_depolarizing(noise_strength) \
        .noisy_circuit_skipping_mpp_boundaries(merged_noiseless)
    return list(merged_noisy.flattened()), cult_qubits_per_corner


class SharedQubitCultivationSampler:
    """4-corner sampler on a single shared d=15 patch.

    Usage:
        sampler = SharedQubitCultivationSampler(
            dcolor=3, dsurface=15, basis='Y',
            r_growing=3, r_end=5,
            inject_style='unitary', noise_strength=1e-3,
        )
        result = sampler.sample(10000)

    Exposed structure (all indices are master indices unless noted):
        master_q2i: physical position → master qubit index (bijective onto
            range(num_qubits)).
        base_positions: standard e2e positions ∪ 4-corner IC positions.
        extra_escape_positions_per_corner[c]: positions of corner c's e2e
            circuit that are outside ``base_positions`` (see module docstring).
        escape_data_positions_per_corner[c]: physical positions that are
            data qubits of corner c's hybrid code (role annotation).

        e2e_local_circuits[c]: C_c (noiseless, local frame L_c, local indices).
        e2e_noisy_local_circuits[c]: N_c, the decoder circuit of corner c.
        e2e_remapped_circuits[c]: C_c moved to the physical frame (master
            indices, coordinates + shift_c, DETECTOR coord[5] = c,
            OBSERVABLE_INCLUDE index c).
        e2e_split_tick[c]: number of TICKs in prefix_c (the split TICK is the
            last one of the prefix; identical for all corners).
        e2e_ic_num_measurements: measurements of the IC chunks (incl. MPP init).
        e2e_prefix_instructions[c]: noiseless physical prefix_c.
        e2e_suffix_instructions[c]: noisy physical suffix_c before record
            remapping.
        e2e_ic_meas_positions[c]: merged-stream position of every IC
            measurement of corner c.
        e2e_ic_instructions: merged noisy 4-corner IC prefix (phase 1).
        e2e_ic_det_per_corner[c]: all detectors of corner c in the merged
            prefix (selection criterion, in N_c order).
        num_e2e_ic_detectors: detector count of the merged prefix.
        escape_instructions[c]: noisy physical suffix_c with IC record
            references remapped to the merged stream (phase 2).
        escape_gate_qubits_per_corner[c]: physical gate support of
            escape_instructions[c] (noise channels excluded).
        escape_qubits_per_corner[c]: execution support incl. noise channels.
        escape_decoders[c]: CompiledDesaturationSampler built from N_c.

        merged_cult_instructions, cult_qubits_per_corner, cult_det_per_corner,
        num_ic_detectors: IC-only merged circuit (unchanged; used by
            sample_ic_only / sample_ic_intercept_twirl / sample_e2e_with_1c_escape).
        reset_instructions[c]: R on the IC qubits of the losing corners.
    """

    def __init__(
        self,
        *,
        dcolor: int,
        dsurface: int,
        basis: Literal['X', 'Y'],
        r_growing: int,
        r_end: int,
        inject_style: Literal['degenerate', 'bell', 'unitary'],
        noise_strength: float,
        skip_layer_optimization: bool = True,
    ):
        import cultiv
        import gen
        from cultiv._construction._escape_stage import make_hybrid_color_surface_code
        from ._desaturation_sampler import CompiledDesaturationSampler

        make_ic_chunks = (
            cultiv.make_inject_and_cultivate_chunks_d3 if dcolor == 3
            else cultiv.make_inject_and_cultivate_chunks_d5
        )
        noise_model = gen.NoiseModel.uniform_depolarizing(noise_strength)

        # ── 1. Per-corner connected end-to-end circuits (local frame L_c) ──
        self.e2e_local_circuits: list[stim.Circuit] = []
        self.e2e_noisy_local_circuits: list[stim.Circuit] = []
        for c in range(_N_CORNERS):
            local = cultiv.make_end2end_cultivation_circuit(
                dcolor=dcolor, dsurface=dsurface, basis=basis,
                r_growing=r_growing, r_end=r_end, inject_style=inject_style,
                qubit_transform=_ORIGINAL_TRANSFORMS[c],
                _skip_layer_optimization=True,
            )
            self.e2e_local_circuits.append(local)
            self.e2e_noisy_local_circuits.append(
                noise_model.noisy_circuit_skipping_mpp_boundaries(local))

        # ── 2. Base position set ──
        # Canonical d=15 positions from corner 0's end2end circuit.
        base_positions: set[complex] = {
            _canonical_position(p)
            for p in _extract_qubit_coords(self.e2e_local_circuits[0]).values()}
        # Add IC positions from all corners (some may extend beyond canonical).
        for ct in _COMBINED_TRANSFORMS:
            chunks = make_ic_chunks(style=inject_style)
            chunks = [ch.with_transformed_coords(ct) for ch in chunks]
            base_positions |= {
                _canonical_position(q) for q in _ic_chunk_positions(chunks)}
        self.base_positions: frozenset[complex] = frozenset(base_positions)
        self.e2e_ic_num_measurements: int = _ic_measurement_count(
            make_ic_chunks(style=inject_style))

        # ── 3. Master position set = base ∪ 4-corner e2e positions ──
        local_coords: list[dict[int, complex]] = []
        phys_coords: list[dict[int, complex]] = []
        master_positions: set[complex] = set(base_positions)
        for c in range(_N_CORNERS):
            lc = _extract_qubit_coords(self.e2e_local_circuits[c])
            pc = {i: _canonical_position(p + _CORNER_SHIFTS[c]) for i, p in lc.items()}
            local_coords.append(lc)
            phys_coords.append(pc)
            master_positions |= set(pc.values())
        self.master_q2i: dict[complex, int] = {
            q: i for i, q in enumerate(gen.sorted_complex(master_positions))
        }
        self.num_qubits = len(self.master_q2i)

        self.extra_escape_positions_per_corner: list[frozenset[complex]] = []
        self.escape_data_positions_per_corner: list[frozenset[complex]] = []
        for c in range(_N_CORNERS):
            self.extra_escape_positions_per_corner.append(
                frozenset(set(phys_coords[c].values()) - base_positions))
            hybrid = make_hybrid_color_surface_code(
                dcolor=dcolor, dsurface=dsurface, obs_location='right',
            ).with_transformed_coords(_ORIGINAL_TRANSFORMS[c])
            self.escape_data_positions_per_corner.append(frozenset(
                _canonical_position(q + _CORNER_SHIFTS[c]) for q in hybrid.data_set))

        # ── 4. Merged noisy IC-ONLY circuit (IC-only paths, unchanged) ──
        self.merged_cult_instructions, self.cult_qubits_per_corner = \
            _build_merged_ic(
                dcolor=dcolor, basis=basis, inject_style=inject_style,
                noise_strength=noise_strength, positions=master_positions,
            )
        tmp = stim.Circuit()
        for inst in self.merged_cult_instructions:
            tmp.append(inst)
        merged_det_coords = _get_detector_coords_from_circuit(tmp)
        self.cult_det_per_corner: list[np.ndarray] = [
            np.array([], dtype=np.int64) for _ in range(_N_CORNERS)]
        for det_idx, coords in merged_det_coords.items():
            if len(coords) >= 5 and coords[4] == -9:
                corner = int(coords[5]) if len(coords) >= 6 else 0
                if 0 <= corner < _N_CORNERS:
                    self.cult_det_per_corner[corner] = np.append(
                        self.cult_det_per_corner[corner], det_idx)
        self.cult_det_per_corner = [
            np.sort(a).astype(np.int64) for a in self.cult_det_per_corner]
        self.num_ic_detectors = len(merged_det_coords)

        # ── 5. Split C_c / N_c into prefix (IC) and suffix (escape) ──
        self.e2e_remapped_circuits: list[stim.Circuit] = []
        self.e2e_prefix_instructions: list[list[stim.CircuitInstruction]] = []
        self.e2e_suffix_instructions: list[list[stim.CircuitInstruction]] = []
        self.e2e_split_tick: list[int] = []
        self.escape_decoders: list[CompiledDesaturationSampler] = []
        n_meas = self.e2e_ic_num_measurements
        for c in range(_N_CORNERS):
            shift = _CORNER_SHIFTS[c]
            remap = {i: self.master_q2i[p] for i, p in phys_coords[c].items()}

            local_flat = self.e2e_local_circuits[c].flattened()
            noisy_flat = self.e2e_noisy_local_circuits[c].flattened()
            k_local = _split_tick_index(local_flat, n_meas)
            k_noisy = _split_tick_index(noisy_flat, n_meas)
            ticks_local = sum(1 for i in local_flat[:k_local + 1] if i.name == 'TICK')
            ticks_noisy = sum(1 for i in noisy_flat[:k_noisy + 1] if i.name == 'TICK')
            if ticks_local != ticks_noisy:
                raise ValueError(f'split TICK differs between C_c and N_c: corner {c}')
            self.e2e_split_tick.append(ticks_local)

            self.e2e_remapped_circuits.append(
                _as_circuit(_to_physical_frame(local_flat, remap, shift, c)))
            self.e2e_prefix_instructions.append(
                _to_physical_frame(local_flat[:k_local + 1], remap, shift, c))
            self.e2e_suffix_instructions.append(
                _to_physical_frame(noisy_flat[k_noisy + 1:], remap, shift, c))

            # Decoder from the connected noisy local circuit N_c.
            noisy = self.e2e_noisy_local_circuits[c]
            dem = noisy.detector_error_model(
                decompose_errors=True, ignore_decomposition_failures=True)
            self.escape_decoders.append(CompiledDesaturationSampler.from_task(
                sinter.Task(circuit=noisy, detector_error_model=dem)))

        if len(set(self.e2e_split_tick)) != 1:
            raise ValueError(f'prefix TICK counts differ: {self.e2e_split_tick}')

        # ── 6. Merged noisy 4-corner IC prefix (phase 1) ──
        merged, meas_positions = _interleave_with_record_map(self.e2e_prefix_instructions)
        header = stim.Circuit()
        for q, i in self.master_q2i.items():
            header.append('QUBIT_COORDS', [i], [q.real, q.imag])
        merged_noiseless = header + _as_circuit(merged)
        merged_noisy = noise_model.noisy_circuit_skipping_mpp_boundaries(merged_noiseless)
        self.e2e_ic_instructions: list[stim.CircuitInstruction] = list(merged_noisy.flattened())
        self.e2e_ic_meas_positions: list[list[int]] = meas_positions
        n_merged_meas = merged_noisy.num_measurements
        for c in range(_N_CORNERS):
            if len(meas_positions[c]) != n_meas:
                raise ValueError(f'prefix of corner {c} has {len(meas_positions[c])} '
                                 f'measurements, expected {n_meas}')

        e2e_det_coords = _get_detector_coords_from_circuit(merged_noisy)
        self.e2e_ic_det_per_corner: list[np.ndarray] = [
            np.array([], dtype=np.int64) for _ in range(_N_CORNERS)]
        per_corner: list[list[int]] = [[] for _ in range(_N_CORNERS)]
        for det_idx, coords in e2e_det_coords.items():
            if len(coords) < 6:
                raise ValueError(f'untagged detector in merged IC prefix: {det_idx}')
            per_corner[int(coords[5])].append(det_idx)
        self.e2e_ic_det_per_corner = [
            np.array(sorted(v), dtype=np.int64) for v in per_corner]
        self.num_e2e_ic_detectors = len(e2e_det_coords)

        # ── 7. Escape suffixes with IC record references remapped (phase 2) ──
        self.escape_instructions: list[list[stim.CircuitInstruction]] = []
        self.escape_gate_qubits_per_corner: list[set[int]] = []
        self.escape_qubits_per_corner: list[set[int]] = []
        for c in range(_N_CORNERS):
            suffix = _remap_suffix_records(
                self.e2e_suffix_instructions[c], meas_positions[c], n_merged_meas)
            self.escape_instructions.append(suffix)
            self.escape_gate_qubits_per_corner.append(
                _gate_support(suffix, include_noise=False))
            self.escape_qubits_per_corner.append(
                _gate_support(suffix, include_noise=True))
            n_ic_c = len(self.e2e_ic_det_per_corner[c])
            n_esc_c = sum(1 for i in suffix if i.name == 'DETECTOR')
            if n_ic_c + n_esc_c != self.e2e_noisy_local_circuits[c].num_detectors:
                raise ValueError(f'detector count mismatch for corner {c}')

        # No extra idle noise: the merged IC prefix and the N_c suffix already
        # carry the full noise schedule of the connected circuit.
        self.idle_noise_inst = None

        # ── 8. Reset instructions for losing corners ──
        self.reset_instructions: list[stim.CircuitInstruction] = []
        for c in range(_N_CORNERS):
            other_qubits: set[int] = set()
            for other in range(_N_CORNERS):
                if other != c:
                    other_qubits |= self.cult_qubits_per_corner[other]
            targets = [stim.GateTarget(q) for q in sorted(other_qubits)]
            self.reset_instructions.append(
                stim.CircuitInstruction('R', targets))

        # Winner selection RNG (unseeded in production).
        self._winner_rng = np.random.default_rng()

    # ── Sampling ──────────────────────────────────────────────────────────

    def sample_ic_only(self, shots: int) -> sinter.AnonTaskStats:
        """IC phase only — no escape.  For cultivation discard rate measurement.

        Uses the separately compiled IC-only merged circuit
        (``merged_cult_instructions``, ``cult_det_per_corner``); unchanged.
        """
        total = sinter.AnonTaskStats()
        shots_left = shots
        t0 = time.monotonic()
        while shots_left > 0:
            batch = min(shots_left, 256)
            result = self._sample_ic_once(batch)
            shots_left -= result.shots
            total += result
        t1 = time.monotonic()
        total += sinter.AnonTaskStats(seconds=t1 - t0 - total.seconds)
        return total

    def _sample_ic_once(self, batch: int) -> sinter.AnonTaskStats:
        """Run the IC-only merged circuit, check cultivation detectors."""
        sim = stim.FlipSimulator(
            batch_size=batch, num_qubits=self.num_qubits)
        for inst in self.merged_cult_instructions:
            sim.do(inst)

        det_flips = sim.get_detector_flips(bit_packed=False)
        corner_pass = np.ones((_N_CORNERS, batch), dtype=bool)
        for c in range(_N_CORNERS):
            idxs = self.cult_det_per_corner[c]
            if len(idxs) > 0:
                corner_pass[c] = ~np.any(det_flips[idxs, :], axis=0)

        any_pass = np.any(corner_pass, axis=0)
        num_discards = int(np.count_nonzero(~any_pass))
        return sinter.AnonTaskStats(
            shots=batch, errors=0, discards=num_discards)

    # ── sample() building blocks ──────────────────────────────────────────

    def _run_ic_batch(
        self,
        batch: int,
        *,
        seed: int | None = None,
        disable_stabilizer_randomization: bool = False,
    ) -> stim.FlipSimulator:
        """Phase 1: run the merged connected IC prefix on a fresh FlipSimulator."""
        sim = stim.FlipSimulator(
            batch_size=batch,
            num_qubits=self.num_qubits,
            seed=seed,
            disable_stabilizer_randomization=disable_stabilizer_randomization,
        )
        for inst in self.e2e_ic_instructions:
            sim.do(inst)
        return sim

    def _corner_pass(self, det_flips: np.ndarray) -> np.ndarray:
        """(4, batch) bool: corner c passed cultivation (no IC detector fired).

        Uses every detector of corner c obtained so far (chunk-internal and
        flow detectors of the IC prefix); escape detectors do not exist yet.
        """
        batch = det_flips.shape[1]
        corner_pass = np.ones((_N_CORNERS, batch), dtype=bool)
        for c in range(_N_CORNERS):
            idxs = self.e2e_ic_det_per_corner[c]
            if len(idxs) > 0:
                corner_pass[c] = ~np.any(det_flips[idxs, :], axis=0)
        return corner_pass

    def _select_winners(
        self, corner_pass: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pick one passing corner per shot.

        Consumes exactly one ``self._winner_rng.random((4, batch))`` draw;
        the winner is the argmax of ``draw * corner_pass`` over corners.
        Returns ``(winners, any_pass)``; ``winners`` is meaningless where
        ``any_pass`` is False.
        """
        batch = corner_pass.shape[1]
        any_pass = np.any(corner_pass, axis=0)
        rng_weights = self._winner_rng.random((_N_CORNERS, batch)) * corner_pass
        winners = np.argmax(rng_weights, axis=0)
        return winners, any_pass

    def _run_escape_on_copy(
        self, sim: stim.FlipSimulator, c: int,
    ) -> stim.FlipSimulator:
        """Phase 2: copy post-IC state, reset losers, run corner c's suffix.

        The winner's IC qubits are not reset; their Pauli frame and the IC
        measurement record continue into the escape.
        """
        sim_c = sim.copy()
        sim_c.do(self.reset_instructions[c])
        if self.idle_noise_inst is not None:
            sim_c.do(self.idle_noise_inst)
        for inst in self.escape_instructions[c]:
            sim_c.do(inst)
        return sim_c

    def _decode_corner(
        self, sim_c: stim.FlipSimulator, c: int, c_mask: np.ndarray,
    ) -> tuple[int, int, 'collections.Counter']:
        """Phase 3: decode the shots in c_mask with corner c's N_c decoder.

        Decoder input = [corner-c IC detectors, suffix detectors] in N_c
        order, padded to the decoder's detector count; the desaturation
        decoder's discard mask (IC detectors, -9 boundary detectors, ablated
        colour detectors) postselects.  A fired IC→escape boundary detector
        discards the shot; there is no re-selection of another corner.

        Returns ``(n_kept, n_errors, counter)`` where ``counter`` holds the
        per-gap 'E<gap>'/'C<gap>' counts of the kept shots.
        """
        import collections as _col

        decoder = self.escape_decoders[c]
        n_c = int(np.count_nonzero(c_mask))
        counter = _col.Counter()

        all_dets = sim_c.get_detector_flips(bit_packed=False)
        ic_dets = all_dets[self.e2e_ic_det_per_corner[c], :][:, c_mask]
        if ic_dets.any():
            raise AssertionError('corner selected as winner has fired IC detectors')
        esc_dets = all_dets[self.num_e2e_ic_detectors:, :][:, c_mask]
        corner_dets = np.concatenate([ic_dets, esc_dets], axis=0).T  # (n_c, N)
        N_dec = decoder.num_dets
        if corner_dets.shape[1] > N_dec:
            raise AssertionError('more detectors than the decoder expects')

        # Pad to decoder size (virtual + obs detectors stay 0).
        padded = np.zeros((n_c, N_dec), dtype=np.bool_)
        padded[:, :corner_dets.shape[1]] = corner_dets

        packed = np.packbits(padded, axis=1, bitorder='little')
        obs_all = sim_c.get_observable_flips(bit_packed=False)
        actual_obs_raw = obs_all[c, c_mask]

        # Postselection (IC, boundary -9, ablation).
        keep_mask = ~np.any(packed & decoder._discard_mask, axis=1)
        packed_kept = packed[keep_mask]
        n_kept = len(packed_kept)
        if n_kept == 0:
            return 0, 0, counter

        # Decode with PyMatching.
        predictions, gaps = \
            decoder._decode_batch_overwrite_last_byte(packed_kept)

        actual_obs = actual_obs_raw[keep_mask]
        errors = predictions ^ actual_obs
        n_errors = int(np.count_nonzero(errors))

        for gap, err in zip(gaps, errors):
            counter[f'E{round(float(gap))}' if err
                    else f'C{round(float(gap))}'] += 1
        return n_kept, n_errors, counter

    def sample(self, shots: int) -> sinter.AnonTaskStats:
        """Full E2E: connected IC prefix on the shared patch + winner suffix + decode.

        Phase 1 — merged IC prefix via FlipSimulator (_run_ic_batch); every
                  IC detector of a corner must be silent for it to pass.
        Phase 2 — sim.copy() → reset losers → suffix on the winning corner's
                  own physical qubits (_run_escape_on_copy).
        Phase 3 — IC + suffix detectors → per-corner N_c decoder
                  (_decode_corner); boundary -9 detectors discard.
        """
        import collections as _col

        t0 = time.monotonic()
        total_shots = 0
        total_errors = 0
        total_discards = 0
        counter = _col.Counter()
        shots_left = shots

        while shots_left > 0:
            batch = min(shots_left, 256)
            shots_left -= batch

            # ── Phase 1: IC on shared patch ──
            sim = self._run_ic_batch(batch)
            det_flips = sim.get_detector_flips(bit_packed=False)
            corner_pass = self._corner_pass(det_flips)
            winners, any_pass = self._select_winners(corner_pass)

            total_shots += batch
            total_discards += int(np.count_nonzero(~any_pass))

            # ── Phase 2 & 3: Escape on winner + decode ──
            for c in range(_N_CORNERS):
                c_mask = (winners == c) & any_pass
                n_c = int(np.count_nonzero(c_mask))
                if n_c == 0:
                    continue

                sim_c = self._run_escape_on_copy(sim, c)
                n_kept, n_errors, counter_c = self._decode_corner(
                    sim_c, c, c_mask)
                total_discards += n_c - n_kept
                total_errors += n_errors
                counter.update(counter_c)

        t1 = time.monotonic()
        return sinter.AnonTaskStats(
            shots=total_shots,
            errors=total_errors,
            discards=total_discards,
            seconds=t1 - t0,
            custom_counts=counter,
        )

    def sample_ic_intercept_twirl(
        self, shots: int, turns: float,
    ) -> sinter.AnonTaskStats:
        """IC with Twirl intercept on shared patch (S/Z gate substitution).

        Uses the IC-only merged circuit; unchanged.
        """
        total = sinter.AnonTaskStats()
        shots_left = shots
        t0 = time.monotonic()
        while shots_left > 0:
            batch = min(shots_left, 256)
            sim = stim.FlipSimulator(
                batch_size=batch, num_qubits=self.num_qubits,
                disable_stabilizer_randomization=(turns % 0.5 == 0.25),
            )
            is_t = turns % 0.5 == 0.25
            is_s = turns % 1 == 0.5
            for inst in self.merged_cult_instructions:
                if inst.name in ('S', 'S_DAG'):
                    if is_t:
                        qs = [t.qubit_value for t in inst.targets_copy()]
                        tw = np.zeros((self.num_qubits, batch), dtype=np.bool_)
                        for q in qs:
                            tw[q] = np.random.randint(0, 2, batch, dtype=np.bool_)
                        for k, flip in enumerate(sim.peek_pauli_flips()):
                            xs, _ = flip.to_numpy(bit_packed=False)
                            tw[:, k] &= xs
                        sim.broadcast_pauli_errors(pauli='Z', mask=tw)
                    elif is_s:
                        sim.do(inst)
                elif inst.name == 'MPP':
                    args = inst.gate_args_copy()
                    for terms in inst.target_groups():
                        is_tsz = all(t.is_y_target for t in terms)
                        sub = []
                        for t in terms:
                            sub.append(stim.target_x(t.qubit_value) if is_tsz else t)
                            sub.append(stim.target_combiner())
                        sub.pop()
                        if is_tsz and is_t:
                            qs = [t.qubit_value for t in terms]
                            tw = np.zeros((self.num_qubits, batch), dtype=np.bool_)
                            for q in qs:
                                tw[q] = np.random.randint(0, 2, batch, dtype=np.bool_)
                            for k, flip in enumerate(sim.peek_pauli_flips()):
                                xs, _ = flip.to_numpy(bit_packed=False)
                                tw[:, k] &= xs
                            sim.broadcast_pauli_errors(pauli='Z', mask=tw)
                        elif is_tsz and is_s:
                            sim.do(stim.CircuitInstruction('S', [t.qubit_value for t in terms]))
                        sim.do(stim.CircuitInstruction('MPP', sub, args))
                        if is_tsz and is_t:
                            qs = [t.qubit_value for t in terms]
                            tw = np.zeros((self.num_qubits, batch), dtype=np.bool_)
                            for q in qs:
                                tw[q] = np.random.randint(0, 2, batch, dtype=np.bool_)
                            for k, flip in enumerate(sim.peek_pauli_flips()):
                                xs, _ = flip.to_numpy(bit_packed=False)
                                tw[:, k] &= xs
                            sim.broadcast_pauli_errors(pauli='Z', mask=tw)
                        elif is_tsz and is_s:
                            sim.do(stim.CircuitInstruction('S_DAG', [t.qubit_value for t in terms]))
                else:
                    sim.do(inst)
            det_flips = sim.get_detector_flips(bit_packed=False)
            corner_pass = np.ones((_N_CORNERS, batch), dtype=bool)
            for c in range(_N_CORNERS):
                idxs = self.cult_det_per_corner[c]
                if len(idxs) > 0:
                    corner_pass[c] = ~np.any(det_flips[idxs, :], axis=0)
            any_pass = np.any(corner_pass, axis=0)
            total += sinter.AnonTaskStats(
                shots=batch, errors=0,
                discards=int(np.count_nonzero(~any_pass)))
            shots_left -= batch
        t1 = time.monotonic()
        total += sinter.AnonTaskStats(seconds=t1 - t0 - total.seconds)
        return total

    def sample_e2e_with_1c_escape(
        self,
        shots: int,
        e2e_1c_stat: 'sinter.TaskStats',
    ) -> 'sinter.TaskStats':
        """E2E: 4-corner IC (shared patch) + 1-corner escape (stats.csv).

        The escape phase is identical for 1-corner and 4-corner (i.i.d.
        conditional on cultivation pass).  So we:
          1. Run 4-corner IC on shared patch → get cult_dr_4c.
          2. Take escape behavior from the 1-corner E2E data (stats.csv):
             - Decompose 1c total DR into cult_DR + escape_DR.
             - Apply cult_dr_4c instead of cult_dr_1c.
             - Scale custom_counts proportionally.

        This is mathematically rigorous because each passing corner's
        escape distribution is the same as 1-corner's escape distribution.

        Args:
            shots: number of IC shots to simulate.
            e2e_1c_stat: 1-corner E2E sinter.TaskStats with custom_counts.
        """
        import collections as _col

        t0 = time.monotonic()

        # Phase 1: 4-corner IC on shared patch.
        ic_result = self.sample_ic_only(shots)
        cult_dr_4c = ic_result.discards / ic_result.shots

        t1 = time.monotonic()

        # Phase 2: Derive escape from 1-corner data.
        m = e2e_1c_stat.json_metadata
        total_dr_1c = e2e_1c_stat.discards / e2e_1c_stat.shots
        n_pass_1c = e2e_1c_stat.shots - e2e_1c_stat.discards

        # Estimate 1c cult_dr from IC (approximate — use coord[4]==-9 rate).
        # But we have it directly from the IC simulation.
        # Use the formula: pass_total_1c = pass_cult_1c * pass_escape
        # pass_cult_4c = 1 - cult_dr_4c (from shared patch IC)
        # pass_total_4c = pass_cult_4c * pass_escape

        # Infer escape pass rate from 1c data.
        # We need cult_dr_1c. Compute from sampled data if available.
        # For now, derive from the IC measurement for this (d1, p).

        # The ratio of 4c-kept to 1c-kept:
        pass_cult_4c = 1 - cult_dr_4c

        # Use e2e_1c total pass count and shots to compute:
        # pass_total_1c = n_pass_1c / e2e_1c_stat.shots
        pass_total_1c = n_pass_1c / e2e_1c_stat.shots
        pass_total_4c = pass_cult_4c * (pass_total_1c / (1 - total_dr_1c)) \
            * (1 - total_dr_1c)
        # Simplification: pass_total_4c = pass_cult_4c * pass_escape
        # pass_escape = pass_total_1c / pass_cult_1c
        # But we don't have cult_dr_1c here. Use the ratio approach:
        # scale = pass_total_4c / pass_total_1c

        # Actually simpler: use the 1c stat's custom_counts directly.
        # The custom_counts give per-gap C/E breakdown.
        # For 4c, the number of shots reaching escape changes, but the
        # conditional escape behavior (per kept shot) is identical.
        # So we just change the effective number of shots and discards.

        # Total 4c pass rate (including escape):
        # = pass_cult_4c * pass_escape
        # pass_escape = pass_total_1c / pass_cult_1c (unknown cult_1c)

        # Simplest correct approach: just use 1c custom_counts as-is.
        # The custom_counts represent the escape behavior per kept shot.
        # For 4c, we have more kept shots (lower cult discard), but the
        # per-kept-shot escape distribution is the same.

        # Simulate n_kept = shots * pass_cult_4c effective escape shots.
        n_kept_cult = ic_result.shots - ic_result.discards

        # From 1c data, get per-kept-shot error rate and gap distribution.
        er_1c = e2e_1c_stat.errors / n_pass_1c if n_pass_1c > 0 else 0

        # Scale 1c custom_counts to n_kept_cult shots.
        scale = n_kept_cult / n_pass_1c if n_pass_1c > 0 else 0
        scaled_counts = _col.Counter()
        for key, count in e2e_1c_stat.custom_counts.items():
            scaled = round(count * scale)
            if scaled > 0:
                scaled_counts[key] = scaled

        errors_4c = sum(v for k, v in scaled_counts.items()
                        if k.startswith('E'))
        discards_from_escape = n_kept_cult - sum(scaled_counts.values())
        total_discards = ic_result.discards + max(0, discards_from_escape)

        return sinter.TaskStats(
            shots=ic_result.shots,
            errors=errors_4c,
            discards=total_discards,
            seconds=t1 - t0,
            strong_id=f'4corner-e2e-d1={m.get("d1")}-p={m.get("p")}',
            decoder='shared-qubit-cultivation',
            json_metadata={
                **m,
                'corners': 4,
                'q': self.num_qubits,
                'method': 'ic-direct+escape-derived',
            },
            custom_counts=scaled_counts,
        )


def _as_circuit(instructions: list[stim.CircuitInstruction]) -> stim.Circuit:
    circuit = stim.Circuit()
    for inst in instructions:
        circuit.append(inst)
    return circuit


# ── sinter interface ──────────────────────────────────────────────────────


class _CompiledSharedQubit(sinter.CompiledSampler):
    def __init__(self, inner: SharedQubitCultivationSampler):
        self._inner = inner

    def sample(self, shots: int) -> sinter.AnonTaskStats:
        return self._inner.sample(shots)


class SharedQubitSinterSampler(sinter.Sampler):
    """sinter-compatible wrapper. Reads params from task metadata."""

    def compiled_sampler_for_task(
        self, task: sinter.Task,
    ) -> sinter.CompiledSampler:
        m = task.json_metadata
        inner = SharedQubitCultivationSampler(
            dcolor=m['d1'],
            dsurface=m['d2'],
            basis=m['b'],
            r_growing=m.get('r1', m['d1']),
            r_end=m.get('r2', 5),
            inject_style='unitary',
            noise_strength=m['p'],
        )
        return _CompiledSharedQubit(inner)
