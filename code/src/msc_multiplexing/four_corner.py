"""Connected four-corner IC/Escape experiment used for Figures 7 and 11.

The suffix schedule and sampling order are extracted from the verified
fig7_seam_suffix.py / fig7_main.py experiments. Sampling is independent of
the stored paper counts. A fixed plan and atomic block checkpoints permit
safe restart without adding a block twice.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import secrets
from unittest.mock import patch

import cultiv
import gen
import numpy as np
import sinter
import stim
from cultiv._decoding._shared_qubit_sampler import (
    SharedQubitCultivationSampler, _as_circuit, _ic_measurement_count, _split_tick_index,
)

from ._io import atomic_json, exclusive_run_lock, read_json, repository_root, sha256


def mix(seed: str, *items) -> int:
    return int.from_bytes(hashlib.sha256((seed + repr(items)).encode()).digest()[:8], "little")


def block_sizes(shots: int, block_size: int) -> list[int]:
    # The original production run split each 2,000,000-attempt unit into
    # 65,536-attempt blocks and one shorter block. Preserve those boundaries.
    sizes = []
    for unit_start in range(0, shots, 2_000_000):
        unit_size = min(2_000_000, shots - unit_start)
        sizes.extend(min(block_size, unit_size - start) for start in range(0, unit_size, block_size))
    return sizes


def _block_digest(row: dict) -> str:
    payload = {k: v for k, v in row.items() if k != "content_sha256"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def compress_suffix(local: stim.Circuit, measurements: int) -> stim.Circuit:
    """Keep the connected IC prefix unchanged; optimize only Escape layers."""
    circuit = local.flattened()
    split = _split_tick_index(circuit, measurements) + 1
    prefix = circuit[:split]
    layers = gen.LayerCircuit.from_stim_circuit(circuit[split:])
    layers = layers.with_locally_optimized_layers()
    layers = layers.with_whole_layers_slid_as_to_merge_with_previous_layer_of_same_type(gen.ResetLayer)
    layers = layers.with_whole_layers_slid_as_early_as_possible_for_merge_with_same_layer(gen.InteractLayer)
    layers = layers.with_locally_optimized_layers()
    layers = layers.with_whole_measurement_layers_slid_earlier()
    result = (prefix + layers.to_stim_circuit()).flattened()
    if result[:split] != prefix or result.num_measurements != circuit.num_measurements or result.num_detectors != circuit.num_detectors:
        raise ValueError("Suffix optimization changed the fixed IC prefix or measurement inventory")
    return result


def build_multiplexed(d: int, p: float):
    build = cultiv.make_end2end_cultivation_circuit
    chunks = (cultiv.make_inject_and_cultivate_chunks_d3 if d == 3 else cultiv.make_inject_and_cultivate_chunks_d5)(style="unitary")
    measurements = _ic_measurement_count(chunks)

    def optimized(**options):
        return compress_suffix(build(**options).flattened(), measurements)

    with patch.object(cultiv, "make_end2end_cultivation_circuit", optimized):
        sampler = SharedQubitCultivationSampler(
            dcolor=d, dsurface=15, basis="Y", r_growing=d, r_end=5,
            inject_style="unitary", noise_strength=p,
        )
    sampler.pre = _as_circuit(sampler.e2e_ic_instructions)
    sampler.post = [_as_circuit([sampler.reset_instructions[c]] + sampler.escape_instructions[c]) for c in range(4)]
    if sampler.idle_noise_inst is not None:
        raise ValueError("Unexpected extra idle noise in the fixed four-corner protocol")
    return sampler


def _serialized_hash(circuit) -> str:
    return hashlib.sha256((str(circuit) + "\n").encode()).hexdigest()


def _decoder_identity(decoder) -> dict:
    return {
        "gap_dem_sha256": _serialized_hash(decoder.gap_dem),
        "num_detectors": int(decoder.num_dets),
        "postselected_detectors": sorted(map(int, decoder.postselected_detectors)),
        "decibels_per_weight": float(decoder.decibels_per_w),
    }


def _source_pins() -> dict[str, str]:
    root = repository_root()
    files = [Path(__file__), Path(__file__).with_name("_io.py"),
             Path(__file__).with_name("_upstream_desaturation.py")]
    for package in ("cultiv", "gen"):
        files.extend((root / "code/src" / package).rglob("*.py"))
    return {str(p.relative_to(root)): sha256(p) for p in sorted(set(files)) if not p.name.endswith("_test.py")}


def verify_multiplexed(sampler, d: int, p: float) -> dict:
    """Compare generated execution streams with all four frozen winner branches."""
    reference = read_json(repository_root() / "reproduction/experiments/four_corner_reference.json")
    expected = reference["cases"][f"d{d}_p{round(p * 10000):04d}"]
    actual = {"ic": _serialized_hash(sampler.pre), "tails": [], "branches": [], "gap_models": []}
    for c in range(4):
        actual["tails"].append(_serialized_hash(sampler.post[c]))
        branch = stim.Circuit()
        for op in sampler.pre + sampler.post[c]:
            if op.name != "OBSERVABLE_INCLUDE" or int(op.gate_args_copy()[0]) == c:
                branch.append(op)
        actual["branches"].append(_serialized_hash(branch))
        actual["gap_models"].append(_serialized_hash(sampler.escape_decoders[c].gap_dem))
    if actual != expected["sha256"]:
        failures = [k for k in actual if actual[k] != expected["sha256"][k]]
        raise ValueError(f"Four-corner construction differs from the verified paper model: {failures}")
    return {**actual,
            "decoders": [_decoder_identity(dec) for dec in sampler.escape_decoders],
            "ic_detector_groups": [list(map(int, ids)) for ids in sampler.e2e_ic_det_per_corner]}


def decode_counts(decoder, bits: np.ndarray, actual: np.ndarray, prefix_detectors: int) -> Counter:
    padded = np.zeros((len(actual), decoder.num_det_bytes * 8), dtype=np.uint8)
    padded[:, prefix_detectors:prefix_detectors + bits.shape[1]] = bits
    packed = np.packbits(padded, bitorder="little", axis=1)
    keep = ~np.any(packed & decoder._discard_mask, axis=1)
    result = Counter()
    if keep.any():
        prediction, gap = decoder._decode_batch_overwrite_last_byte(packed[keep])
        correct = prediction == actual[keep]
        labels = np.rint(gap).astype(np.int64)
        for mask, prefix in ((correct, "C"), (~correct, "E")):
            histogram = np.bincount(labels[mask])
            result.update({prefix + str(k): int(histogram[k]) for k in np.flatnonzero(histogram)})
    return result


def sample_multiplexed(sampler, shots: int, seed: str) -> list[Counter]:
    sim = stim.FlipSimulator(batch_size=shots, num_qubits=sampler.num_qubits, seed=mix(seed, "prefix"))
    sim.do(sampler.pre)
    passes = sampler._corner_pass(sim.get_detector_flips())
    sampler._winner_rng = np.random.default_rng(mix(seed, "winner"))
    winners, any_pass = sampler._select_winners(passes)
    results = []
    for c in range(4):
        selected = np.flatnonzero(any_pass & (winners == c))
        counts = Counter()
        if len(selected):
            branch = sim.copy(seed=mix(seed, "suffix", c))
            branch.do(sampler.post[c])
            packed = branch.get_detector_flips(bit_packed=True)[sampler.num_e2e_ic_detectors:]
            bits = np.unpackbits(packed, axis=1, bitorder="little")[:, selected].T
            actual = branch.get_observable_flips(observable_index=c)[selected]
            counts = decode_counts(sampler.escape_decoders[c], bits, actual, len(sampler.e2e_ic_det_per_corner[c]))
        results.append(Counter(ic=int(passes[c].sum()), win=len(selected), kept=sum(counts.values()),
                               errors=sum(v for k, v in counts.items() if k.startswith("E")), **counts))
    return results


def build_single(d: int, p: float):
    from ._upstream_desaturation import CompiledDesaturationSampler
    root = repository_root() / f"circuits/for_desaturated_decoding_{d}"
    candidates = list(root.glob(f"*,p={p:g},*.stim"))
    if len(candidates) != 1:
        raise ValueError(f"Expected one frozen reference circuit for d={d}, p={p}")
    circuit = stim.Circuit.from_file(candidates[0])
    task = sinter.Task(circuit=circuit, detector_error_model=circuit.detector_error_model(), decoder="desaturation")
    decoder = CompiledDesaturationSampler.from_task(task)
    return decoder, {"circuit_sha256": sha256(candidates[0]),
                     "gap_circuit_sha256": _serialized_hash(decoder.gap_circuit),
                     "decoder": _decoder_identity(decoder)}


def sample_single(decoder, shots: int, seed: str) -> list[Counter]:
    circuit_sampler = decoder.gap_circuit.compile_detector_sampler(seed=mix(seed, "single"))
    detectors, observables = circuit_sampler.sample(shots, separate_observables=True)
    # The gap circuit has virtual nodes and a final observable-as-detector node;
    # _decode_batch_overwrite_last_byte sets that final node to both hypotheses.
    counts = decode_counts(decoder, detectors, observables[:, 0], 0)
    return [Counter(ic=shots, win=shots, kept=sum(counts.values()),
                    errors=sum(v for k, v in counts.items() if k.startswith("E")), **counts)]


def _valid_counts(row: dict, corners: int) -> None:
    if len(row["corners"]) != corners:
        raise ValueError("Checkpoint winner count differs from the fixed protocol")
    for c in row["corners"]:
        if not (0 <= c["errors"] <= c["kept"] <= c["win"] <= c["ic"] <= row["shots"]):
            raise ValueError("Invalid checkpoint counts")
        if sum(v for k, v in c.items() if k.startswith(("C", "E"))) != c["kept"]:
            raise ValueError("Checkpoint gap counts do not sum to accepted outputs")
        if sum(v for k, v in c.items() if k.startswith("E")) != c["errors"]:
            raise ValueError("Checkpoint error histogram mismatch")
    if sum(c["win"] for c in row["corners"]) > row["shots"]:
        raise ValueError("More winners than attempts")


def summarize(output: Path) -> dict:
    plan = read_json(output / "plan.json")
    plan_hash = sha256(output / "plan.json")
    counts = Counter()
    shots = 0
    paths = sorted((output / "blocks").glob("*.json"))
    sizes = block_sizes(plan["shots"], plan["block_size"])
    for path in paths:
        row = read_json(path)
        i = int(path.stem)
        if not (0 <= i < len(sizes)) or row["index"] != i or row["plan_sha256"] != plan_hash or row["shots"] != sizes[i]:
            raise ValueError(f"Checkpoint does not match the frozen plan: {path}")
        _valid_counts(row, 4 if plan["method"] == "multiplexing" else 1)
        if row.get("content_sha256") != _block_digest(row):
            raise ValueError(f"Checkpoint checksum mismatch: {path}")
        shots += row["shots"]
        for corner in row["corners"]:
            counts.update(corner)
    return {"method": plan["method"], "d": plan["d"], "p": plan["p"], "shots": shots,
            "target_shots": plan["shots"], "completed": shots == plan["shots"],
            "blocks": len(paths), "counts": dict(counts)}


def run(args) -> dict:
    output = args.output.resolve()
    with exclusive_run_lock(output):
        path = output / "plan.json"
        existing = read_json(path) if path.exists() else None
        seed = args.seed or (existing["seed"] if existing else secrets.token_hex(16))
        settings = dict(version=1, d=args.d, p=args.p, method=args.method, shots=args.shots,
                        block_size=args.block_size, batch_size=args.batch_size, seed=seed,
                        D=15, r1=args.d, r2=5, basis="Y", noise="uniform",
                        checkpoint_unit_shots=2_000_000,
                        fixed_before_sampling=True, pooled_with_paper_counts=False,
                        versions={n: importlib.metadata.version(n) for n in ("stim", "numpy", "pymatching")},
                        source_sha256=_source_pins())
        if existing:
            for key, value in settings.items():
                if existing[key] != value:
                    raise ValueError(f"Cannot resume with changed {key}; use another output directory")
        if args.method == "multiplexing":
            sampler = build_multiplexed(args.d, args.p)
            model = verify_multiplexed(sampler, args.d, args.p)
            sample = sample_multiplexed
        else:
            sampler, model = build_single(args.d, args.p)
            sample = sample_single
        settings["model"] = model
        if existing and existing != settings:
            raise ValueError("Cannot resume with a different circuit/decoder model")
        if not existing:
            atomic_json(path, settings)
        plan_hash = sha256(path)
        made = 0
        # Validate existing checkpoints before considering them completed.
        progress = summarize(output)
        accumulated = Counter(progress["counts"])
        for i, n in enumerate(block_sizes(args.shots, args.block_size)):
            dest = output / "blocks" / f"{i:06d}.json"
            if dest.exists():
                continue
            if args.max_blocks is not None and made >= args.max_blocks:
                break
            root_seed = hex(mix(seed, "production", args.d, round(args.p * 10000), i))
            total = [Counter(ic=0, win=0, kept=0, errors=0) for _ in range(4 if args.method == "multiplexing" else 1)]
            for offset in range(0, n, args.batch_size):
                rows = sample(sampler, min(args.batch_size, n - offset), hex(mix(root_seed, offset)))
                for a, b in zip(total, rows):
                    a.update(b)
            row = dict(index=i, shots=n, plan_sha256=plan_hash, seed=root_seed, corners=total)
            _valid_counts(row, len(total))
            row["content_sha256"] = _block_digest(row)
            atomic_json(dest, row)
            made += 1
            progress["shots"] += n
            progress["blocks"] += 1
            progress["completed"] = progress["shots"] == args.shots
            for corner in total:
                accumulated.update(corner)
            progress["counts"] = dict(accumulated)
            atomic_json(output / "status.json", progress)
        result = summarize(output)
        atomic_json(output / "status.json", result)
        return result


def write_gap_sweep(output: Path, destination: Path) -> None:
    result = summarize(output)
    n = result["shots"]
    if n == 0:
        raise ValueError("No completed attempts")
    counts = result["counts"]
    highest = max((int(k[1:]) for k in counts if k.startswith(("C", "E"))), default=0)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["d", "p", "method", "gap_db", "attempts", "kept", "errors", "expected_attempts", "figure_x", "logical_error"])
        writer.writeheader()
        for threshold in range(highest + 1):
            k = sum(v for key, v in counts.items() if key.startswith(("C", "E")) and int(key[1:]) >= threshold)
            e = sum(v for key, v in counts.items() if key.startswith("E") and int(key[1:]) >= threshold)
            writer.writerow(dict(d=result["d"], p=result["p"], method=result["method"], gap_db=threshold,
                                 attempts=n, kept=k, errors=e, expected_attempts=n/k if k else "",
                                 figure_x=(n+1)/(k+1), logical_error=e/k if k else ""))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="Run or resume an identical fixed plan")
    run_parser.add_argument("--d", type=int, choices=(3, 5), required=True)
    run_parser.add_argument("--p", type=float, choices=(.0005, .001, .002), required=True)
    run_parser.add_argument("--method", choices=("single", "multiplexing"), default="multiplexing")
    run_parser.add_argument("--shots", type=int, required=True)
    run_parser.add_argument("--block-size", type=int, default=65536)
    run_parser.add_argument("--batch-size", type=int, default=8192)
    run_parser.add_argument("--seed")
    run_parser.add_argument("--max-blocks", type=int)
    run_parser.add_argument("--output", type=Path, required=True)
    status_parser = sub.add_parser("status")
    status_parser.add_argument("--output", type=Path, required=True)
    sweep_parser = sub.add_parser("summarize")
    sweep_parser.add_argument("--output", type=Path, required=True)
    sweep_parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        if min(args.shots, args.block_size, args.batch_size) <= 0 or (args.max_blocks is not None and args.max_blocks < 0):
            parser.error("Shot, block and batch counts must be positive; max-blocks must be nonnegative")
        result = run(args)
    elif args.command == "status":
        result = summarize(args.output)
    else:
        write_gap_sweep(args.output, args.csv)
        result = {"csv": str(args.csv)}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
