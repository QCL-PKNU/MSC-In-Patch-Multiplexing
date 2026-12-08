"""Hardware-realistic 4-corner parallel cultivation sampler using FlipSimulator.

Strategy:
  - The task circuit must be a 4-corner parallel end-to-end circuit produced by
    make_4corner_end2end_circuit.
  - The circuit is split into cultivation and escape phases at compile time.
  - Phase 1 (Cultivation): All 4 corners run injection + cultivation in
    parallel via FlipSimulator.
  - Mid-circuit check: Cultivation detectors for each corner are inspected.
    A random corner among those passing is selected as the winner.
  - Phase 2 (Escape): The simulator state is copied for the winning corner.
    Failed corners' qubits are Reset (modelling hardware qubit reclamation).
    Idle depolarizing noise is applied to the winning corner's non-cultivation
    qubits, modelling decoherence on escape qubits that were idle during
    cultivation in the shared d=15 matchable-code space.
    The escape phase executes on this copy, preserving the winning corner's
    accumulated Pauli error frame from cultivation.
  - The winning corner's observable (index = corner index) determines the
    logical error.
  - If all 4 corners fail cultivation -> the shot is discarded.

Shared-space modelling:
  On real hardware, all 4 cultivation zones and the escape region share a
  single d=15 physical qubit patch.  The circuit uses separate qubit ranges
  per corner for structural correctness (the existing lattice geometry does
  not support 4 non-overlapping color-code zones in a single e2e circuit).
  To capture the key shared-space physics, idle depolarizing noise is injected
  onto escape qubits after cultivation — modelling the decoherence these
  qubits accumulate while sitting idle during the cultivation phase.

Key advantages over BestOf4Sampler:
  - Uses FlipSimulator so accumulated errors from cultivation propagate
    faithfully through the escape phase (hardware-realistic error model).
  - Mid-circuit cultivation checking with failed-corner qubit Reset mirrors
    real hardware behavior.
  - Idle noise on escape qubits models shared-space decoherence.
  - Only the winning corner's escape result is used.
"""

import time

import numpy as np
import sinter
import stim

_N_CORNERS = 4

# Gate names that are not qubit operations (no qubit targets to scan).
_NON_GATE_NAMES = frozenset({
    'QUBIT_COORDS', 'SHIFT_COORDS', 'TICK',
    'DETECTOR', 'OBSERVABLE_INCLUDE',
})


def _corner_from_coords(x: float, y: float, coords: list[float] = ()) -> int:
    """Return corner index 0-3 for a detector.

    Reads coord[5] (encoded by rotation-based circuit construction) when
    available.  Falls back to spatial thresholds for legacy mirror-only circuits.
    """
    if len(coords) >= 6:
        return int(coords[5])
    # Legacy fallback: spatial thresholds for mirror-only placement.
    right = x >= 10.0
    bottom = y < -3.0
    return int(right) + 2 * int(bottom)


def _get_detector_coords_from_circuit(
    circuit: stim.Circuit,
) -> dict[int, list[float]]:
    """Extract absolute detector coordinates from a circuit.

    Works for both noisy and noiseless circuits (unlike DEM-based approaches
    which may return empty coordinates for noiseless circuits).
    """
    flat = circuit.flattened()
    shift = [0.0] * 10
    det_idx = 0
    coords: dict[int, list[float]] = {}

    for inst in flat:
        if inst.name == 'SHIFT_COORDS':
            args = inst.gate_args_copy()
            for i, a in enumerate(args):
                if i < len(shift):
                    shift[i] += a
        elif inst.name == 'DETECTOR':
            args = inst.gate_args_copy()
            abs_coords = [
                args[i] + (shift[i] if i < len(shift) else 0.0)
                for i in range(len(args))
            ]
            coords[det_idx] = abs_coords
            det_idx += 1

    return coords


def get_cultivation_detector_indices_per_corner(
    circuit: stim.Circuit,
) -> list[list[int]]:
    """Extract cultivation detector indices for each of the 4 corners.

    Cultivation detectors are identified by extra coordinate index 4 == -9
    (set by flow_to_extra_coords when stage=cultivation or stage=injection).

    Returns:
        List of 4 sorted lists of detector indices, one per corner
        (TL=0, TR=1, BL=2, BR=3).
    """
    det_coords = _get_detector_coords_from_circuit(circuit)

    per_corner: list[list[int]] = [[] for _ in range(_N_CORNERS)]
    for d, coords in det_coords.items():
        if len(coords) >= 5 and coords[4] == -9:
            corner = _corner_from_coords(coords[0], coords[1], list(coords))
            per_corner[corner].append(d)

    return [sorted(indices) for indices in per_corner]


def _split_at_cultivation_boundary(
    circuit_flat: stim.Circuit,
    cult_det_indices: set[int],
) -> tuple[list[stim.CircuitInstruction], list[stim.CircuitInstruction]]:
    """Split a flattened circuit into cultivation and escape instruction lists.

    Scans for the last DETECTOR instruction that corresponds to a cultivation
    detector, then splits after the next TICK boundary.  Everything up to and
    including that TICK is the cultivation phase; everything after is escape.
    """
    all_instructions = list(circuit_flat)

    det_counter = 0
    last_cult_det_pos = -1
    for i, inst in enumerate(all_instructions):
        if inst.name == 'DETECTOR':
            if det_counter in cult_det_indices:
                last_cult_det_pos = i
            det_counter += 1

    # Split after the first TICK following the last cultivation detector.
    split_idx = len(all_instructions)
    for i in range(last_cult_det_pos + 1, len(all_instructions)):
        if all_instructions[i].name == 'TICK':
            split_idx = i + 1
            break

    return all_instructions[:split_idx], all_instructions[split_idx:]


def _identify_active_qubits(
    instructions: list[stim.CircuitInstruction],
) -> set[int]:
    """Return the set of qubit indices that appear in gate instructions."""
    active: set[int] = set()
    for inst in instructions:
        if inst.name in _NON_GATE_NAMES:
            continue
        for t in inst.targets_copy():
            if t.is_qubit_target or t.is_x_target or t.is_y_target or t.is_z_target:
                active.add(t.qubit_value)
    return active


def _extract_idle_noise_rate(
    instructions: list[stim.CircuitInstruction],
) -> float:
    """Extract the single-qubit depolarizing rate from the first DEPOLARIZE1."""
    for inst in instructions:
        if inst.name == 'DEPOLARIZE1':
            args = inst.gate_args_copy()
            if args and args[0] > 0:
                return args[0]
    return 0.0


class HardwareCultivationSampler(sinter.Sampler):
    """Sampler implementing hardware-realistic cultivation using FlipSimulator.

    Expects a 4-corner parallel end-to-end circuit (make_4corner_end2end_circuit).
    Performs mid-circuit cultivation checking, failed-corner qubit Reset,
    idle noise injection on escape qubits, and per-corner escape branching.
    """

    def compiled_sampler_for_task(
        self, task: sinter.Task
    ) -> 'CompiledHardwareCultivationSampler':
        return CompiledHardwareCultivationSampler.from_task(task)


class CompiledHardwareCultivationSampler(sinter.CompiledSampler):
    """Compiled HardwareCultivationSampler.

    Execution flow per batch:
      1. Execute cultivation instructions for all 4 corners via FlipSimulator.
      2. Read cultivation detectors mid-circuit to determine pass/fail per corner.
      3. Randomly select a winning corner among those that passed.
      4. For each active winning corner:
         a. Copy the post-cultivation simulator state.
         b. Reset all other corners' qubits (hardware qubit reclamation).
         c. Inject idle depolarizing noise on the winning corner's escape
            qubits (shared-space decoherence model).
         d. Execute escape instructions on the copy.
         e. Read the winning corner's observable.
      5. Aggregate results: errors from winning observables, discards from
         all-fail shots.
    """

    def __init__(
        self,
        cult_instructions: list[stim.CircuitInstruction],
        escape_instructions: list[stim.CircuitInstruction],
        num_qubits: int,
        n_qubits_per_corner: int,
        cult_det_indices_per_corner: list[np.ndarray],
        idle_noise_instructions: list[stim.CircuitInstruction | None],
    ):
        self.cult_instructions = cult_instructions
        self.escape_instructions = escape_instructions
        self.num_qubits = num_qubits
        self.n_qubits_per_corner = n_qubits_per_corner
        self.cult_det_indices_per_corner = cult_det_indices_per_corner
        self.idle_noise_instructions = idle_noise_instructions

        # Pre-build per-corner Reset instructions (reset all OTHER corners).
        self._reset_instructions: list[stim.CircuitInstruction] = []
        for c in range(_N_CORNERS):
            targets = []
            for other in range(_N_CORNERS):
                if other == c:
                    continue
                start_q = other * n_qubits_per_corner
                end_q = (other + 1) * n_qubits_per_corner
                targets.extend(stim.GateTarget(q) for q in range(start_q, end_q))
            self._reset_instructions.append(
                stim.CircuitInstruction('R', targets)
            )

    @staticmethod
    def from_task(task: sinter.Task) -> 'CompiledHardwareCultivationSampler':
        circuit = task.circuit
        circuit_flat = circuit.flattened()
        num_qubits = circuit.num_qubits
        n_qubits_per_corner = num_qubits // _N_CORNERS

        per_corner_lists = get_cultivation_detector_indices_per_corner(circuit)

        # Build set of all cultivation detector indices for splitting.
        cult_det_set: set[int] = set()
        for indices in per_corner_lists:
            cult_det_set.update(indices)

        cult_insts, escape_insts = _split_at_cultivation_boundary(
            circuit_flat, cult_det_set
        )

        cult_arrays = [
            np.array(indices, dtype=np.int64) for indices in per_corner_lists
        ]

        # ── Idle noise: model shared-space decoherence ────────────────
        # Identify which qubits are actively used during cultivation
        # for each corner, and compute idle noise for the rest.
        active_cult_qubits = _identify_active_qubits(cult_insts)
        n_cult_ticks = sum(1 for inst in cult_insts if inst.name == 'TICK')
        base_noise_rate = _extract_idle_noise_rate(cult_insts)

        idle_noise_instructions: list[stim.CircuitInstruction | None] = []
        if base_noise_rate > 0 and n_cult_ticks > 0:
            # Accumulated idle depolarizing probability over cultivation.
            accumulated_p = 1.0 - (1.0 - base_noise_rate) ** n_cult_ticks

            for c in range(_N_CORNERS):
                # Qubits belonging to this corner.
                corner_all = set(range(
                    c * n_qubits_per_corner, (c + 1) * n_qubits_per_corner
                ))
                # Qubits active during cultivation for this corner.
                corner_active = corner_all & active_cult_qubits
                # Idle qubits = corner qubits not used during cultivation.
                idle_qubits = sorted(corner_all - corner_active)

                if idle_qubits:
                    targets = [stim.GateTarget(q) for q in idle_qubits]
                    idle_noise_instructions.append(
                        stim.CircuitInstruction(
                            'DEPOLARIZE1', targets, [accumulated_p]
                        )
                    )
                else:
                    idle_noise_instructions.append(None)
        else:
            idle_noise_instructions = [None] * _N_CORNERS

        return CompiledHardwareCultivationSampler(
            cult_instructions=cult_insts,
            escape_instructions=escape_insts,
            num_qubits=num_qubits,
            n_qubits_per_corner=n_qubits_per_corner,
            cult_det_indices_per_corner=cult_arrays,
            idle_noise_instructions=idle_noise_instructions,
        )

    def _sample_once(self, shots: int) -> sinter.AnonTaskStats:
        batch = min(shots, 256)

        sim = stim.FlipSimulator(
            batch_size=batch,
            num_qubits=self.num_qubits,
        )

        # ── Phase 1: Execute cultivation for all 4 corners ────────────
        for inst in self.cult_instructions:
            sim.do(inst)

        # ── Phase 2: Mid-circuit cultivation check ────────────────────
        det_flips = sim.get_detector_flips(bit_packed=False)
        # det_flips shape: (num_cult_dets, batch)

        corner_pass = np.ones((_N_CORNERS, batch), dtype=bool)
        for c, cult_idxs in enumerate(self.cult_det_indices_per_corner):
            if len(cult_idxs) > 0:
                corner_pass[c] = ~np.any(det_flips[cult_idxs, :], axis=0)

        any_pass = np.any(corner_pass, axis=0)  # (batch,)

        # Randomly select among passing corners per shot.
        rng_weights = np.random.random((_N_CORNERS, batch)) * corner_pass
        winners = np.argmax(rng_weights, axis=0)  # (batch,)

        # ── Phase 3: Per-corner escape with branching ─────────────────
        # For each winning corner: copy post-cultivation state, reset other
        # corners' qubits, inject idle noise, run escape, record observable.
        selected_obs = np.zeros(batch, dtype=bool)

        for c in range(_N_CORNERS):
            c_mask = (winners == c) & any_pass
            if not np.any(c_mask):
                continue

            # Copy post-cultivation simulator state (preserves Pauli frame).
            sim_c = sim.copy()

            # Reset failed corners' qubits (hardware: reclaim for escape).
            sim_c.do(self._reset_instructions[c])

            # Inject idle noise on this corner's escape qubits.
            # Models decoherence on qubits that were idle during cultivation
            # in the shared d=15 matchable-code space.
            idle_inst = self.idle_noise_instructions[c]
            if idle_inst is not None:
                sim_c.do(idle_inst)

            # Execute escape phase on this copy.
            for inst in self.escape_instructions:
                sim_c.do(inst)

            # Read this corner's observable (index = corner index).
            obs_flips = sim_c.get_observable_flips(bit_packed=False)
            selected_obs[c_mask] = obs_flips[c, :][c_mask]

        num_discards = int(np.count_nonzero(~any_pass))
        num_errors = int(np.count_nonzero(selected_obs & any_pass))

        return sinter.AnonTaskStats(
            shots=batch,
            errors=num_errors,
            discards=num_discards,
        )

    def sample(self, shots: int) -> sinter.AnonTaskStats:
        t0 = time.monotonic()

        total = sinter.AnonTaskStats()
        shots_left = shots
        while shots_left > 0:
            result = self._sample_once(shots_left)
            shots_left -= result.shots
            total += result

        t1 = time.monotonic()
        total += sinter.AnonTaskStats(seconds=t1 - t0 - total.seconds)
        return total
