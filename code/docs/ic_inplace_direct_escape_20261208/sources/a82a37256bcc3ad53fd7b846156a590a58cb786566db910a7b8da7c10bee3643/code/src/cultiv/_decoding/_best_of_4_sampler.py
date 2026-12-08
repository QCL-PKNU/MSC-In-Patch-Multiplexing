"""Best-of-4 parallel cultivation sampler.

Strategy:
  - The task circuit must be a 4-corner parallel circuit produced by
    make_4corner_end2end_circuit (or make_4corner_inject_and_cultivate_circuit).
  - Each physical shot runs all 4 corners simultaneously (TICK-interleaved).
  - A corner PASSES cultivation if none of its cultivation detectors fire.
    Cultivation detectors are identified by extra coordinate index 4 == -9.
  - If all 4 corners fail → logical shot is DISCARDED.
  - If ≥1 corner passes → the first passing corner is selected and its
    observable (index = corner index) is used to assess logical error.

Corner assignment: circuits produced by the rotation-based construction encode
the corner index as coord[5] in every DETECTOR annotation.  _corner_from_coords
reads coord[5] when available; otherwise falls back to spatial thresholds for
backward compatibility with older mirror-only circuits.

Rotation-based placement (diamond tips, d=15):
    Corner 0 (LEFT):   apex (0,  0)   escape →+x
    Corner 1 (RIGHT):  apex (28, 0)   escape →−x
    Corner 2 (TOP):    apex (14, 14)  escape →−y
    Corner 3 (BOTTOM): apex (14,−14)  escape →+y
"""

import time

import numpy as np
import sinter
import stim

# Number of parallel corners — must match the circuit construction.
_N_CORNERS = 4


def _corner_from_coords(x: float, y: float, coords: list[float] = ()) -> int:
    """Return corner index 0–3 for a detector.

    Reads coord[5] (encoded by rotation-based circuit construction) when
    available.  Falls back to spatial thresholds for legacy mirror-only circuits.
    """
    if len(coords) >= 6:
        return int(coords[5])
    # Legacy fallback: spatial thresholds for mirror-only placement.
    right = x >= 10.0
    bottom = y < -3.0
    return int(right) + 2 * int(bottom)


class BestOf4Sampler(sinter.Sampler):
    """Sampler implementing the Best-of-4 parallel cultivation strategy.

    Expects a 4-corner parallel circuit (make_4corner_end2end_circuit).
    One physical shot = one logical shot.
    """

    def compiled_sampler_for_task(self, task: sinter.Task) -> 'CompiledBestOf4Sampler':
        return CompiledBestOf4Sampler.from_task(task)


class CompiledBestOf4Sampler(sinter.CompiledSampler):
    """Compiled BestOf4Sampler.

    Attributes:
        cultivation_det_indices_per_corner: list of 4 sorted int arrays,
            each holding the detector indices for one corner's cultivation phase.
    """

    def __init__(
        self,
        circuit: stim.Circuit,
        cultivation_det_indices_per_corner: list[np.ndarray],
    ):
        self.circuit = circuit
        self.cultivation_det_indices_per_corner = cultivation_det_indices_per_corner
        self.stim_sampler = circuit.compile_detector_sampler()

    @staticmethod
    def from_task(task: sinter.Task) -> 'CompiledBestOf4Sampler':
        circuit = task.circuit
        dem = task.detector_error_model
        if dem is None:
            dem = circuit.detector_error_model(allow_gauge_detectors=True)
        det_coords = dem.get_detector_coordinates()

        # Group cultivation detectors by corner based on spatial coordinates.
        per_corner: list[list[int]] = [[] for _ in range(_N_CORNERS)]
        for d, coords in det_coords.items():
            if len(coords) >= 5 and coords[4] == -9:
                corner = _corner_from_coords(coords[0], coords[1], list(coords))
                per_corner[corner].append(d)

        cult_arrays = [
            np.array(sorted(indices), dtype=np.int64)
            for indices in per_corner
        ]
        return CompiledBestOf4Sampler(
            circuit=circuit,
            cultivation_det_indices_per_corner=cult_arrays,
        )

    def sample(self, shots: int) -> sinter.AnonTaskStats:
        t0 = time.monotonic()

        # One physical shot covers all 4 corners simultaneously.
        dets, obs = self.stim_sampler.sample(
            shots=shots,
            bit_packed=False,
            separate_observables=True,
        )
        # dets: bool (shots, num_dets)
        # obs:  bool (shots, num_observables)  — observable c belongs to corner c

        # Per-corner cultivation pass/fail: (shots, 4)
        cult_pass = np.ones((shots, _N_CORNERS), dtype=bool)
        for c, cult_idxs in enumerate(self.cultivation_det_indices_per_corner):
            if len(cult_idxs) > 0:
                cult_pass[:, c] = ~np.any(dets[:, cult_idxs], axis=1)

        # Logical shot is kept when at least one corner passes.
        any_pass = np.any(cult_pass, axis=1)          # (shots,)
        num_discards = int(np.count_nonzero(~any_pass))

        # First passing corner per shot (argmax returns 0 for all-False rows,
        # but those shots are discarded so it doesn't matter).
        first_pass_corner = np.argmax(cult_pass, axis=1)  # (shots,)

        # Observable for the selected corner: obs[shot, corner].
        shot_idx = np.arange(shots)
        selected_obs = obs[shot_idx, first_pass_corner]   # (shots,) bool

        # Count logical errors among kept shots.
        num_errors = int(np.count_nonzero(selected_obs & any_pass))

        t1 = time.monotonic()

        return sinter.AnonTaskStats(
            shots=shots,
            errors=num_errors,
            discards=num_discards,
            seconds=t1 - t0,
        )
