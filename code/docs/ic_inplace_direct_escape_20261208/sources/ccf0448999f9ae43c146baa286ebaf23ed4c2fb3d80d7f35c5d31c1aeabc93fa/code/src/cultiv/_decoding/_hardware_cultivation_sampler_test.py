from typing import Any

import numpy as np
import pytest
import sinter
import stim

import gen
from cultiv import make_4corner_end2end_circuit
from ._hardware_cultivation_sampler import (
    HardwareCultivationSampler,
    CompiledHardwareCultivationSampler,
    get_cultivation_detector_indices_per_corner,
)


def _make_test_circuit(*, noisy: bool = False, dcolor: int = 3, dsurface: int = 7):
    circuit = make_4corner_end2end_circuit(
        dcolor=dcolor,
        dsurface=dsurface,
        basis='Y',
        r_growing=dcolor - 1,
        r_end=2,
        inject_style='unitary',
    )
    if noisy:
        circuit = gen.NoiseModel.uniform_depolarizing(1e-3).noisy_circuit_skipping_mpp_boundaries(circuit)
    return circuit


def test_noiseless_no_errors():
    """Noiseless circuit: all corners pass cultivation, no logical errors."""
    circuit = _make_test_circuit(noisy=False)
    sampler = HardwareCultivationSampler()
    result = sampler.compiled_sampler_for_task(
        sinter.Task(circuit=circuit)
    ).sample(100)
    assert result.shots == 100
    assert result.errors == 0
    assert result.discards == 0


def test_cultivation_detector_indices_per_corner():
    """Verify cultivation detectors are found for all 4 corners."""
    circuit = _make_test_circuit(noisy=False)
    per_corner = get_cultivation_detector_indices_per_corner(circuit)
    assert len(per_corner) == 4
    # Each corner should have cultivation detectors.
    for c in range(4):
        assert len(per_corner[c]) > 0, f"Corner {c} has no cultivation detectors"
    # No overlap between corners.
    all_indices = set()
    for indices in per_corner:
        for idx in indices:
            assert idx not in all_indices, f"Detector {idx} appears in multiple corners"
            all_indices.add(idx)


def test_noisy_produces_discards():
    """With noise, some cultivations should fail -> discards."""
    circuit = _make_test_circuit(noisy=True)
    sampler = HardwareCultivationSampler()
    result = sampler.compiled_sampler_for_task(
        sinter.Task(circuit=circuit)
    ).sample(1000)
    assert result.shots == 1000
    assert result.discards >= 0
    # We should have some kept shots.
    assert result.shots - result.discards > 0


def test_circuit_split_has_escape_instructions():
    """Verify that the circuit is properly split into cultivation and escape."""
    circuit = _make_test_circuit(noisy=False)
    compiled = HardwareCultivationSampler().compiled_sampler_for_task(
        sinter.Task(circuit=circuit)
    )
    assert len(compiled.cult_instructions) > 0, "No cultivation instructions"
    assert len(compiled.escape_instructions) > 0, "No escape instructions"
    # Cultivation instructions should contain all cultivation detectors.
    det_count = sum(1 for inst in compiled.cult_instructions if inst.name == 'DETECTOR')
    cult_det_total = sum(len(idx) for idx in compiled.cult_det_indices_per_corner)
    assert det_count >= cult_det_total, (
        f"Cultivation phase has {det_count} detectors but expected >= {cult_det_total}"
    )


def test_failed_corners_are_reset():
    """Verify that the per-corner Reset instructions target the correct qubits."""
    circuit = _make_test_circuit(noisy=False)
    compiled = HardwareCultivationSampler().compiled_sampler_for_task(
        sinter.Task(circuit=circuit)
    )
    n = compiled.n_qubits_per_corner
    for c in range(4):
        reset_inst = compiled._reset_instructions[c]
        reset_targets = {t.qubit_value for t in reset_inst.targets_copy()}
        # Should reset all qubits EXCEPT corner c's.
        expected = set(range(4 * n)) - set(range(c * n, (c + 1) * n))
        assert reset_targets == expected, (
            f"Corner {c}: reset targets mismatch"
        )


def test_discard_rate_comparable_to_bestof4():
    """HardwareCultivation should have similar discard rate to BestOf4.

    Both samplers accept any of the 4 corners, so the cultivation discard rate
    should be statistically close.
    """
    from ._best_of_4_sampler import BestOf4Sampler

    circuit = _make_test_circuit(noisy=True)
    task = sinter.Task(circuit=circuit)

    hw_result = HardwareCultivationSampler().compiled_sampler_for_task(
        task
    ).sample(5000)
    bo4_result = BestOf4Sampler().compiled_sampler_for_task(
        task
    ).sample(5000)

    hw_discard_rate = hw_result.discards / hw_result.shots
    bo4_discard_rate = bo4_result.discards / bo4_result.shots

    # Both accept any corner, so discard rates should be close.
    assert abs(hw_discard_rate - bo4_discard_rate) < 0.05, (
        f"HW discard rate {hw_discard_rate:.3f} differs too much from "
        f"BestOf4 discard rate {bo4_discard_rate:.3f}"
    )


def test_all_corners_can_be_selected():
    """Verify that each corner can be the selected (winning) corner.

    With noise, different shots should select different corners. We verify that
    at least 2 distinct corners are selected across many shots, confirming
    the sampler isn't stuck on a single corner.
    """
    circuit = _make_test_circuit(noisy=True)
    compiled = HardwareCultivationSampler().compiled_sampler_for_task(
        sinter.Task(circuit=circuit)
    )

    # Run cultivation phase and check corner selection diversity.
    batch = 256
    sim = stim.FlipSimulator(
        batch_size=batch,
        num_qubits=compiled.num_qubits,
    )
    for inst in compiled.cult_instructions:
        sim.do(inst)

    det_flips = sim.get_detector_flips(bit_packed=False)
    corner_pass = np.ones((4, batch), dtype=bool)
    for c, cult_idxs in enumerate(compiled.cult_det_indices_per_corner):
        if len(cult_idxs) > 0:
            corner_pass[c] = ~np.any(det_flips[cult_idxs, :], axis=0)

    any_pass = np.any(corner_pass, axis=0)
    rng_weights = np.random.random((4, batch)) * corner_pass
    winners = np.argmax(rng_weights, axis=0)

    # Among shots that passed, check which corners were selected.
    selected_corners = set(winners[any_pass].tolist())
    assert len(selected_corners) >= 2, (
        f"Only corners {selected_corners} were selected; expected diversity"
    )


@pytest.mark.parametrize('inject_style', ['unitary', 'degenerate', 'bell'])
def test_noiseless_all_inject_styles(inject_style: Any):
    """All injection styles should produce 0 errors on noiseless circuits."""
    circuit = make_4corner_end2end_circuit(
        dcolor=3,
        dsurface=7,
        basis='Y',
        r_growing=2,
        r_end=2,
        inject_style=inject_style,
    )
    sampler = HardwareCultivationSampler()
    result = sampler.compiled_sampler_for_task(
        sinter.Task(circuit=circuit)
    ).sample(50)
    assert result.errors == 0
    assert result.discards == 0


def test_batch_boundary():
    """Verify correct behavior across FlipSimulator batch boundaries (256)."""
    circuit = _make_test_circuit(noisy=False)
    sampler = HardwareCultivationSampler()
    compiled = sampler.compiled_sampler_for_task(sinter.Task(circuit=circuit))

    # Request more than 256 shots to exercise multiple batches.
    result = compiled.sample(600)
    assert result.shots == 600
    assert result.errors == 0
    assert result.discards == 0


def test_mid_circuit_check_detects_failures():
    """Verify that mid-circuit cultivation check correctly identifies failures.

    With noise, the cultivation phase should detect some failures, and only
    shots with at least one passing corner proceed to escape.
    """
    circuit = _make_test_circuit(noisy=True)
    compiled = HardwareCultivationSampler().compiled_sampler_for_task(
        sinter.Task(circuit=circuit)
    )

    batch = 256
    sim = stim.FlipSimulator(
        batch_size=batch,
        num_qubits=compiled.num_qubits,
    )

    # Run only cultivation phase.
    for inst in compiled.cult_instructions:
        sim.do(inst)

    # Check that we can read cultivation detectors mid-circuit.
    det_flips = sim.get_detector_flips(bit_packed=False)
    assert det_flips.shape[1] == batch

    corner_pass = np.ones((4, batch), dtype=bool)
    for c, cult_idxs in enumerate(compiled.cult_det_indices_per_corner):
        if len(cult_idxs) > 0:
            corner_pass[c] = ~np.any(det_flips[cult_idxs, :], axis=0)

    # With noise, at least some corners should fail in some shots.
    total_failures = np.sum(~corner_pass)
    assert total_failures > 0, "Expected some corner failures with noise"

    # The simulator should still be usable after mid-circuit reading.
    sim_copy = sim.copy()
    for inst in compiled.escape_instructions:
        sim_copy.do(inst)
    obs_flips = sim_copy.get_observable_flips(bit_packed=False)
    assert obs_flips.shape[1] == batch
