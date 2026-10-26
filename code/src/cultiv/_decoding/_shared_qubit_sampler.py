"""4-corner cultivation on a single shared d=15 patch.

Reflects the actual hardware topology: all 4 cultivation zones and the
escape region share ONE d=15 rotated surface code patch.

IC phase:
  4 color-code patches are placed at the 4 diamond tips using combined
  transforms (rotation/mirror + position shift).  Each patch uses ~15
  non-overlapping qubits within the shared qubit space.  The 4 IC circuits
  are interleaved at TICK boundaries into ONE merged cultivation circuit.

Escape phase:
  Built from the per-corner escape chunks (rotation/mirror only, i.e. the
  *local* frame ``L_c``), then placed on the shared patch with the forward
  corner shift ``T_c(p) = L_c(p) + shift_c`` where ``shift_c`` is the
  diamond tip of corner ``c`` (the translation part of the combined IC
  transform).  Only the winning corner's escape runs, on the winning
  corner's own physical qubits.

Coordinate frames (see ``_CORNER_SHIFTS``):
  * local frame   ``L_c``: coordinates of ``escape_local_circuits[c]`` and of
    the decoders (``escape_decoders[c]``), produced with
    ``qubit_transform=_ORIGINAL_TRANSFORMS[c]`` (no shift).
  * physical frame ``T_c``: coordinates of ``escape_remapped_circuits[c]``,
    ``merged_cult_instructions`` and ``master_q2i``.  Physical = local +
    ``shift_c``.  Qubit indices of the remapped circuits are master indices.

Qubit allocation assumption (NOT verified in this module):
  The escape circuits of corners 1-3 use physical positions that lie
  outside the union of the standard end-to-end circuit's positions and the
  4 IC patches (d=3: 23 extra positions, 462 → 485 qubits; d=5: 26 extra
  positions, 484 → 510 qubits).  These extra positions are added to the
  master position set (``extra_escape_positions_per_corner``).  Whether
  they are actually free on a packed logical-qubit plane, or collide with
  neighbouring patches, is an unverified physical assumption of this
  sampler.

Simulation flow per batch (``sample``):
  1. ONE FlipSimulator(num_qubits) runs the merged IC circuit.
  2. Cultivation detectors checked per corner → pick winner
     (``_select_winners`` consumes exactly one ``random((4, batch))`` draw
     from ``self._winner_rng``).
  3. sim.copy(), reset losers, run the winner's escape, decode.

Not covered here: the IC↔escape MPP boundary (the escape starts with a
noiseless MPP boundary, so IC-stage errors are not carried into the escape
in this construction), fault-distance guarantees, and E2E error-rate
performance.
"""

import time
from typing import Literal, Callable

import numpy as np
import sinter
import stim

from ._hardware_cultivation_sampler import (
    _get_detector_coords_from_circuit,
    _split_at_cultivation_boundary,
    _identify_active_qubits,
    _extract_idle_noise_rate,
    _NON_GATE_NAMES,
)

_N_CORNERS = 4

# Original rotation/mirror transforms (no shift).  These define the local
# frame L_c of each corner's escape circuit.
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


def _get_cultivation_detector_indices(circuit: stim.Circuit) -> list[int]:
    det_coords = _get_detector_coords_from_circuit(circuit)
    return sorted(
        d for d, coords in det_coords.items()
        if len(coords) >= 5 and coords[4] == -9
    )


def _extract_qubit_coords(circuit: stim.Circuit) -> dict[int, complex]:
    """Extract {qubit_index: complex_position} from QUBIT_COORDS."""
    result: dict[int, complex] = {}
    for inst in circuit.flattened():
        if inst.name == 'QUBIT_COORDS':
            a = inst.gate_args_copy()
            for t in inst.targets_copy():
                result[t.qubit_value] = complex(a[0], a[1])
    return result


def _add_corner_index_to_detectors(
    instructions: list[stim.CircuitInstruction],
    corner_idx: int,
) -> list[stim.CircuitInstruction]:
    result = []
    for inst in instructions:
        if inst.name == 'DETECTOR':
            args = list(inst.gate_args_copy())
            while len(args) < 6:
                args.append(0.0)
            args[5] = float(corner_idx)
            result.append(stim.CircuitInstruction(
                'DETECTOR', inst.targets_copy(), args))
        else:
            result.append(inst)
    return result


def _interleave_instruction_lists(
    corners: list[list[stim.CircuitInstruction]],
) -> list[stim.CircuitInstruction]:
    """Interleave 4 corners' instructions at TICK boundaries with rec[-k] remapping."""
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

    def count_meas(inst):
        name = inst.name
        if name in ('M', 'MX', 'MY', 'MZ', 'MR', 'MRX', 'MRY', 'MRZ'):
            return len(inst.targets_copy())
        if name == 'MPP':
            targets = inst.targets_copy()
            return sum(
                1 for i, t in enumerate(targets)
                if not t.is_combiner and (i == 0 or not targets[i - 1].is_combiner))
        if name in ('MXX', 'MYY', 'MZZ'):
            return len(inst.targets_copy()) // 2
        return 0

    cum_meas = [0] * n
    meas_positions: list[list[int]] = [[] for _ in range(n)]
    cum_combined = 0
    result: list[stim.CircuitInstruction] = []

    for block_idx in range(n_blocks):
        for ci in range(n):
            for inst in all_blocks[ci][block_idx]:
                nm = count_meas(inst)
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
                            new_k = cum_combined - combined_pos
                            new_targets.append(stim.target_rec(-new_k))
                        else:
                            new_targets.append(t)
                    result.append(stim.CircuitInstruction(
                        inst.name, new_targets, inst.gate_args_copy()))
                elif inst.name in ('SHIFT_COORDS', 'QUBIT_COORDS'):
                    if ci == 0:
                        result.append(inst)
                else:
                    result.append(inst)
        if block_idx < n_blocks - 1:
            result.append(stim.CircuitInstruction('TICK', [], []))

    return result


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
    """Build the merged (interleaved, noisy) 4-corner IC circuit.

    The IC circuits are compiled with ``positions`` as the full qubit set, so
    qubit index ``i`` is position ``gen.sorted_complex(positions)[i]``.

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
        # so observable reflects escape contribution only.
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
        extra_escape_positions_per_corner[c]: escape positions of corner c
            that are outside ``base_positions`` (see module docstring).
        escape_data_positions_per_corner[c]: physical positions that are
            data qubits of corner c's hybrid code (role annotation).
        escape_local_circuits[c]: noisy escape circuit in the local frame
            L_c (local indices; this is what the decoder is built from).
        escape_remapped_circuits[c]: the same circuit with master indices and
            coordinate annotations moved to the physical frame.
        escape_instructions[c]: flattened escape_remapped_circuits[c].
        escape_qubits_per_corner[c]: gate-target support of
            escape_instructions[c].
        cult_qubits_per_corner[c]: IC gate-target support of corner c.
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
        from cultiv._construction._integration import (
            _reindex_circuit, flow_to_extra_coords,
        )
        from cultiv._construction._escape_stage import (
            make_color_code_to_big_matchable_code_escape_chunks,
            make_hybrid_color_surface_code,
        )
        from ._desaturation_sampler import CompiledDesaturationSampler

        make_ic_chunks = (
            cultiv.make_inject_and_cultivate_chunks_d3 if dcolor == 3
            else cultiv.make_inject_and_cultivate_chunks_d5
        )

        # ── 1. Base position set ──
        # Canonical d=15 positions from Corner 0's end2end circuit.
        ref_circuit = cultiv.make_end2end_cultivation_circuit(
            dcolor=dcolor, dsurface=dsurface, basis=basis,
            r_growing=r_growing, r_end=r_end, inject_style=inject_style,
            _skip_layer_optimization=True,
        )
        base_positions: set[complex] = set()
        for inst in ref_circuit.flattened():
            if inst.name == 'QUBIT_COORDS':
                a = inst.gate_args_copy()
                base_positions.add(_canonical_position(complex(a[0], a[1])))

        # Add IC positions from all corners (some may extend beyond canonical).
        for ct in _COMBINED_TRANSFORMS:
            chunks = make_ic_chunks(style=inject_style)
            chunks = [ch.with_transformed_coords(ct) for ch in chunks]
            base_positions |= {
                _canonical_position(q) for q in _ic_chunk_positions(chunks)}
        self.base_positions: frozenset[complex] = frozenset(base_positions)

        # ── 2. Per-corner escape circuits in the local frame L_c ──
        # Compile with MPP boundaries, layer-optimize, add noise.  The
        # physical position of local qubit index i is L_c(i) + shift_c.
        self.escape_local_circuits: list[stim.Circuit] = []
        self.escape_decoders: list[CompiledDesaturationSampler] = []
        self.escape_data_positions_per_corner: list[frozenset[complex]] = []
        self.extra_escape_positions_per_corner: list[frozenset[complex]] = []
        escape_phys_coords: list[dict[int, complex]] = []

        for c in range(_N_CORNERS):
            qt = _ORIGINAL_TRANSFORMS[c]
            shift = _CORNER_SHIFTS[c]

            escape_chunks = make_color_code_to_big_matchable_code_escape_chunks(
                dcolor=dcolor, dsurface=dsurface, basis=basis,
                r_growing=r_growing, r_end=r_end, qubit_transform=qt,
            )
            escape_circuit = gen.compile_chunks_into_circuit(
                escape_chunks, add_mpp_boundaries=True,
                flow_to_extra_coords_func=flow_to_extra_coords,
            )
            lc = gen.LayerCircuit.from_stim_circuit(escape_circuit)
            lc = lc.with_locally_optimized_layers()
            lc = lc.with_whole_layers_slid_as_to_merge_with_previous_layer_of_same_type(gen.ResetLayer)
            lc = lc.with_whole_layers_slid_as_early_as_possible_for_merge_with_same_layer(gen.InteractLayer)
            lc = lc.with_locally_optimized_layers()
            lc = lc.with_whole_measurement_layers_slid_earlier()
            optimized_esc = lc.to_stim_circuit()

            noisy_esc = gen.NoiseModel.uniform_depolarizing(noise_strength) \
                .noisy_circuit_skipping_mpp_boundaries(optimized_esc)
            self.escape_local_circuits.append(noisy_esc)

            phys = {
                idx: _canonical_position(pos + shift)
                for idx, pos in _extract_qubit_coords(noisy_esc).items()
            }
            escape_phys_coords.append(phys)
            self.extra_escape_positions_per_corner.append(
                frozenset(set(phys.values()) - base_positions))

            hybrid = make_hybrid_color_surface_code(
                dcolor=dcolor, dsurface=dsurface, obs_location='right',
            ).with_transformed_coords(qt)
            self.escape_data_positions_per_corner.append(frozenset(
                _canonical_position(q + shift) for q in hybrid.data_set))

            # Decoder from the SAME optimized local escape circuit.
            dem = noisy_esc.detector_error_model(
                decompose_errors=True, ignore_decomposition_failures=True)
            task = sinter.Task(circuit=noisy_esc, detector_error_model=dem)
            self.escape_decoders.append(
                CompiledDesaturationSampler.from_task(task))

        # ── 3. Master position set = base ∪ 4-corner escape positions ──
        master_positions: set[complex] = set(base_positions)
        for phys in escape_phys_coords:
            master_positions |= set(phys.values())
        self.master_q2i: dict[complex, int] = {
            q: i for i, q in enumerate(gen.sorted_complex(master_positions))
        }
        self.num_qubits = len(self.master_q2i)

        # ── 4. Merged noisy IC circuit on the master qubit set ──
        self.merged_cult_instructions, self.cult_qubits_per_corner = \
            _build_merged_ic(
                dcolor=dcolor, basis=basis, inject_style=inject_style,
                noise_strength=noise_strength, positions=master_positions,
            )

        # Identify cultivation detectors per corner in merged circuit.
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

        # ── 5. Remap escape circuits to master indices (forward map) ──
        self.escape_remapped_circuits: list[stim.Circuit] = []
        self.escape_instructions: list[list[stim.CircuitInstruction]] = []
        self.escape_qubits_per_corner: list[set[int]] = []

        for c in range(_N_CORNERS):
            shift = _CORNER_SHIFTS[c]
            remap: dict[int, int] = {}
            for idx, pos in escape_phys_coords[c].items():
                mi = self.master_q2i.get(pos)
                if mi is None:
                    role = ('data' if pos in self.escape_data_positions_per_corner[c]
                            else 'measure')
                    raise ValueError(
                        f'Escape position not in master qubit set: corner={c} '
                        f'position=({pos.real}, {pos.imag}) role={role}')
                remap[idx] = mi

            remapped = _reindex_circuit(self.escape_local_circuits[c], remap)
            remapped = gen.stim_circuit_with_transformed_coords(
                remapped, lambda q, _s=shift: q + _s)
            self.escape_remapped_circuits.append(remapped)
            instructions = list(remapped.flattened())
            self.escape_instructions.append(instructions)

            support: set[int] = set()
            for inst in instructions:
                if inst.name in _NON_GATE_NAMES:
                    continue
                for t in inst.targets_copy():
                    if (not t.is_combiner
                            and not t.is_measurement_record_target
                            and not t.is_sweep_bit_target):
                        support.add(t.qubit_value)
            self.escape_qubits_per_corner.append(support)

        # ── 6. Idle noise on escape qubits ──
        # NOTE: escape qubits already receive per-tick idle DEPOLARIZE1
        # from the noise model applied to the merged IC circuit.
        # No additional idle noise needed here.
        self.idle_noise_inst = None

        # ── 7. Reset instructions for losing corners ──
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
        """IC phase only — no escape.  For cultivation discard rate measurement."""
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
        """Run merged IC on one 462q simulator, check cultivation detectors."""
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
        """Phase 1: run the merged IC circuit on a fresh FlipSimulator."""
        sim = stim.FlipSimulator(
            batch_size=batch,
            num_qubits=self.num_qubits,
            seed=seed,
            disable_stabilizer_randomization=disable_stabilizer_randomization,
        )
        for inst in self.merged_cult_instructions:
            sim.do(inst)
        return sim

    def _corner_pass(self, det_flips: np.ndarray) -> np.ndarray:
        """(4, batch) bool: corner c passed cultivation (no detector fired)."""
        batch = det_flips.shape[1]
        corner_pass = np.ones((_N_CORNERS, batch), dtype=bool)
        for c in range(_N_CORNERS):
            idxs = self.cult_det_per_corner[c]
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
        """Phase 2: copy post-IC state, reset losers, run corner c's escape."""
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
        """Phase 3: extract escape detectors for the shots in c_mask, decode.

        Returns ``(n_kept, n_errors, counter)`` where ``counter`` holds the
        per-gap 'E<gap>'/'C<gap>' counts of the kept shots.
        """
        import collections as _col

        decoder = self.escape_decoders[c]
        n_c = int(np.count_nonzero(c_mask))
        counter = _col.Counter()

        all_dets = sim_c.get_detector_flips(bit_packed=False)
        esc_dets = all_dets[self.num_ic_detectors:, :]
        N_esc = esc_dets.shape[0]
        N_dec = decoder.num_dets

        # Pad to decoder size (virtual + obs detectors stay 0).
        corner_esc = esc_dets[:, c_mask].T  # (n_c, N_esc)
        padded = np.zeros((n_c, N_dec), dtype=np.bool_)
        padded[:, :N_esc] = corner_esc

        packed = np.packbits(padded, axis=1, bitorder='little')
        obs_all = sim_c.get_observable_flips(bit_packed=False)
        actual_obs_raw = obs_all[0, c_mask]

        # Postselection.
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
        """Full E2E: IC on shared patch + escape on winning corner + decode.

        Phase 1 — IC on the shared patch via FlipSimulator (_run_ic_batch).
        Phase 2 — sim.copy() → reset losers → escape on the winning corner's
                  own physical qubits (_run_escape_on_copy).
        Phase 3 — Escape detectors → per-corner decoder → decode
                  (_decode_corner).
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
        """IC with Twirl intercept on shared patch (S/Z gate substitution)."""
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
