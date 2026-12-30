# Full-layout end-to-end reproduction

This dataset covers 40 matched comparisons: `d=3,5`, `D=15,19,23,27,31`, and physical error probabilities `0.001,0.002,0.003,0.004`. Each comparison contains a Gidney single-site arm and a multiplexed arm (80 arms total).

The compact `sufficient_statistics.json` contains exact integer counters merged from 60,913 verified block checkpoints. It reproduces all published means and confidence intervals without distributing raw shot records. `fixed_plan.json` preserves the separate, prespecified counts of each arm. Historical observations used to choose those counts are not pooled with the final samples.

## Recalculate the published data

```sh
python -m msc_multiplexing experiment analyze --out results/full_layout_analysis
```

This command creates `records.csv`, `comparisons.csv`, and `precision_targets.json`. It generates no new samples. The expected CSVs are numerical regression references. The original plans and released numerical results are identified by hashes inside the sufficient-statistics file.

## Collect a small independent run

```sh
python -m msc_multiplexing experiment run --d 3 --D 15 --p .001 \
  --shots 256 --block-size 128 --out results/full_layout_smoke
```

Both methods run unless `--method Gidney` or `--method Multiplexing` is specified. Probabilities are decimal probabilities: `.001` means 0.1%. Small runs test the pipeline; they do not replace the paper's precision study. Zero accepted outcomes are retained with undefined point estimates and unbounded upper intervals.

## Repeat the fixed-count study

```sh
python -m msc_multiplexing experiment prepare --published-counts \
  --out results/full_layout_replication
python -m msc_multiplexing experiment run --workers 2 \
  --out results/full_layout_replication
```

The full study contains 3,681,341,440 attempts, so it is intentionally opt-in. The new run uses a fresh seed saved before sampling; `--seed HEX` selects a reproducible seed. Repeating the experiment gives independent statistical estimates. Recomputing the exact published numerical results uses `analyze` above.

The original native simulator batch sizes and per-block seed derivations are retained. Changing `--block-size` creates a different seeded experiment, while preserving the physical protocol and fixed-N estimator. A fixed number of attempts is not an outcome-dependent stopping rule; reaching the planned count does not guarantee a target confidence-interval width.

## Pause and resume

```sh
python -m msc_multiplexing experiment status --out results/full_layout_replication
python -m msc_multiplexing experiment stop --out results/full_layout_replication
python -m msc_multiplexing experiment run --resume --workers 2 \
  --out results/full_layout_replication
```

The runner completes its current block before honoring a stop request. A hard interruption reuses committed raw samples and completed decoding certificates, then resumes unfinished work. A partial write without a completion marker is replayed with the frozen block seed. File hashes, frozen input identities, source code and package versions are checked before reuse. The runner takes an exclusive lock to prevent two controllers from writing the same experiment.

For a detached process, use the shell's normal `nohup`/job management with the same `run` command. No AI, external service, network request or token usage is part of the runner. After a server restart, run the documented resume command; automatic operating-system startup is not installed.

## Scientific definitions preserved

Both arms include IC, same-state same-position Escape, Memory10, and final Gap20 selection. Failed attempts contribute to both resource totals. Mean qubit×rounds is the Figure15 coordinate-stop convention, including its accepted terminal `2*q[-1]` term. Mean completion rounds uses the actual measured-round stopping index. Their distinct stopping masks are retained.

Cost ratio is `mean_qubit_rounds(MUX) / mean_qubit_rounds(Gidney)`. Speedup is `mean_completion_rounds(Gidney) / mean_completion_rounds(MUX)` for the same `d,D,p`. This is a measured-round speedup, not simulation wall-clock speedup or a new proof of output T-state fidelity.

Intervals use the original exact-binomial Clopper–Pearson and fixed-range Hoeffding construction, with the original four-event Bonferroni allocation for ratios. They are pointwise 95% intervals, not simultaneous intervals across the plot. The precision report retains all actual target misses without clipping.

The frozen circuit bundles contain compulsory and decoded-flag policies. Decoder error models are generated locally from those circuits, and their bytes must match the archived model hashes. The original upstream Gidney decoder is included as a source snapshot; multiplexed flagged outcomes use the validated restricted minimum-weight hypothesis model and certificate fallback. No layout, flag rule, winner policy, cost formula, or acceptance threshold is optimized by these commands.

`sampling_regression.json` contains hashes, seeds and shapes for the original first native batch of each of the four sampler types. The tests regenerate those batches and compare raw outcomes and final decisions exactly. The file contains no historical raw shots.
