"""Regress portable sampling against saved circuits and independent historical counts."""

from argparse import Namespace
from pathlib import Path
import json

import pytest

from msc_multiplexing import four_corner as fc
from msc_multiplexing._io import read_json, repository_root


@pytest.fixture(scope="module")
def reference():
    return read_json(repository_root() / "reproduction/experiments/four_corner_reference.json")


@pytest.mark.parametrize("d,p", [(d, p) for d in (3, 5) for p in (.0005, .001, .002)])
def test_all_six_models_and_saved_sampling_counts(d, p, reference):
    model = fc.build_multiplexed(d, p)
    fc.verify_multiplexed(model, d, p)
    old = reference["cases"][f"d{d}_p{round(p * 10000):04d}"]["regression"]
    rows = fc.sample_multiplexed(model, old["shots"], old["seed"])
    actual = {k: sum(r[k] for r in rows) for k in ("win", "kept", "errors")}
    assert actual == {"win": old["ic"], "kept": old["kept"], "errors": old["errors"]}


def test_restart_matches_uninterrupted_run_and_rejects_changed_plan(tmp_path, monkeypatch):
    model = fc.build_multiplexed(3, .001)
    monkeypatch.setattr(fc, "build_multiplexed", lambda d, p: model)
    settings = dict(d=3, p=.001, method="multiplexing", shots=128,
                    block_size=64, batch_size=32, seed="publication-resume-regression")
    interrupted = Namespace(**settings, output=tmp_path / "resumed", max_blocks=1)
    first = fc.run(interrupted)
    assert first["shots"] == 64 and not first["completed"]
    original_block = (interrupted.output / "blocks/000000.json").read_bytes()
    interrupted.max_blocks = None
    resumed = fc.run(interrupted)
    full = fc.run(Namespace(**settings, output=tmp_path / "full", max_blocks=None))
    assert resumed == full and resumed["completed"]
    assert (interrupted.output / "blocks/000000.json").read_bytes() == original_block
    assert fc.run(interrupted) == resumed
    interrupted.shots += 64
    with pytest.raises(ValueError, match="changed shots"):
        fc.run(interrupted)


@pytest.mark.parametrize("d", [3, 5])
def test_frozen_single_reference_sampling(d):
    model, _ = fc.build_single(d, .001)
    first = fc.sample_single(model, 256, "single-reference-regression")
    second = fc.sample_single(model, 256, "single-reference-regression")
    assert first == second
    fc._valid_counts({"shots": 256, "corners": first}, 1)


def test_checkpoint_corruption_is_rejected(tmp_path):
    from msc_multiplexing._io import atomic_json, sha256
    atomic_json(tmp_path / "plan.json", dict(method="multiplexing", d=3, p=.001, shots=64, block_size=64))
    row = {"index": 0, "shots": 64, "plan_sha256": sha256(tmp_path / "plan.json"),
           "corners": [{"ic": 0, "win": 0, "kept": 0, "errors": 0} for _ in range(4)]}
    row["corners"][0]["kept"] = 100
    atomic_json(tmp_path / "blocks/000000.json", row)
    with pytest.raises(ValueError, match="Invalid checkpoint counts"):
        fc.summarize(tmp_path)


def test_production_blocks_preserve_two_million_attempt_boundaries():
    unit = [65_536] * 30 + [33_920]
    sizes = fc.block_sizes(4_000_017, 65_536)
    assert sizes == unit + unit + [17]
    assert sum(sizes) == 4_000_017
    assert fc.block_sizes(2_000_000, 65_536) == unit


def test_valid_count_histogram_tampering_is_rejected(tmp_path):
    from msc_multiplexing._io import atomic_json, sha256

    atomic_json(tmp_path / "plan.json", dict(method="multiplexing", d=3, p=.001,
                                             shots=64, block_size=64))
    corners = [{"ic": 32, "win": 20, "kept": 10, "errors": 2, "C3": 8, "E4": 2}]
    corners.extend({"ic": 0, "win": 0, "kept": 0, "errors": 0} for _ in range(3))
    row = {"index": 0, "shots": 64, "plan_sha256": sha256(tmp_path / "plan.json"),
           "corners": corners}
    row["content_sha256"] = fc._block_digest(row)
    block = tmp_path / "blocks/000000.json"
    atomic_json(block, row)
    assert fc.summarize(tmp_path)["counts"]["kept"] == 10

    # Keep every count total valid while changing the gap distribution.
    row["corners"][0]["C3"] = 7
    row["corners"][0]["C4"] = 1
    fc._valid_counts(row, 4)
    atomic_json(block, row)
    with pytest.raises(ValueError, match="Checkpoint checksum mismatch"):
        fc.summarize(tmp_path)
