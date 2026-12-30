# Reproducing the revised paper

Use Python 3.12 on Linux and the root README setup. All commands below run from the repository root. Run validation with `./collab.sh check publication`; it runs local Python tests and does not call an AI service.

## Figures and reported statistics

```bash
code/.venv/bin/python -m msc_multiplexing plot --figure all --output results/figures
code/.venv/bin/python -m msc_multiplexing experiment analyze --out results/statistics
```

The first command regenerates Figures 7, 11, 12 (geometry), and 13 (trade-off). Select one with `--figure figure7`, `figure11`, `geometry`, or `tradeoff`. Figure 13's cropped publication file is `results/figures/tradeoff/Figure13_tight.pdf`.

The second command recomputes 80 absolute arms and 40 paired comparisons from exact integer sufficient statistics. It writes `records.csv`, `comparisons.csv`, and `precision_targets.json`. No new samples are collected. Renderer inputs and their provenance are in `reproduction/figures/`; the statistical inputs and fixed plans are in `reproduction/experiments/`.

Figures 7 and 11 use the four-corner protocol at D=15, d=3,5 and p=0.0005,0.001,0.002. Each of the six multiplexed conditions has two billion attempts; Single has separate condition-specific counts. The d5 extrapolated curves are display-only continuations, not observations. Their bands omit uncertainty in the anchor/scaling factors and continuation model. Sparse and zero-error observations remain in the measured CSVs.

Figure 12 uses the ten representative layouts (253 sites), actual local interface checks, full IC supports, and rigid rotations. It does not prove maximum capacity. Figure 13 uses the full layouts at D=15,19,23,27,31 and p=0.001,0.002,0.003,0.004.

## New full-layout samples

```bash
code/.venv/bin/python -m msc_multiplexing experiment run \
  --d 3 --D 15 --p 0.001 --shots 256 --block-size 128 --out results/smoke
code/.venv/bin/python -m msc_multiplexing experiment status --out results/smoke
code/.venv/bin/python -m msc_multiplexing experiment run --resume --out results/smoke
```

`--shots` counts attempts per selected arm. By default both Gidney and Multiplexing are selected. `--workers` controls concurrent cells. A tiny run may spend longer building its decoder cache than sampling. It is an independent smoke run, not a replacement for the paper's precision, and is never pooled with the shipped data.

Prepare a full fixed-N plan without starting collection:

```bash
code/.venv/bin/python -m msc_multiplexing experiment prepare --published-counts --out results/full
```

Inspect `results/full/plan.json` before starting. The full plans contain 5,509,120 d3 attempts, 249,825,280 d5 attempts at p=0.1%–0.3%, and 3,426,007,040 d5 attempts at p=0.4%. These are expensive runs. Installation, rendering, and release tests do not launch production sampling.

```bash
nohup code/.venv/bin/python -m msc_multiplexing experiment run \
  --resume --out results/full --workers 2 > results/full/run.log 2>&1 &
code/.venv/bin/python -m msc_multiplexing experiment stop --out results/full
code/.venv/bin/python -m msc_multiplexing experiment status --out results/full
code/.venv/bin/python -m msc_multiplexing experiment run --resume --out results/full --workers 2
```

Stopping is cooperative at checkpoints. After a server/process interruption, rerun the resume command. Completed raw/decoded/committed blocks are checked and counted once; incomplete writes are rebuilt. Locks prevent two drivers writing the same run. Changed pinned source, environment, inputs, or plan require a new directory.

A completed run writes `release/records.csv`, `release/comparisons.csv`, and `release/precision_targets.json`. Completion and statistical precision are separate. The original design targeted pointwise 95% ratio intervals within ±10% at p=0.1% and ±20% at p=0.2%–0.4%. A new fixed-N run can miss these targets; results are reported without clipping intervals or adding outcome-dependent samples. These are not simultaneous confidence regions over the sweep.

## Four-corner resampling

This is a distinct protocol: D=15, r1=d, r2=5, connected IC prefix, and corrected right-corner Escape ordering. The full-layout runner does not replace it.

```bash
code/.venv/bin/python -m msc_multiplexing four-corner run \
  --d 3 --p 0.001 --method multiplexing --shots 4096 \
  --block-size 2048 --seed example-four-corner --output results/four-corner
code/.venv/bin/python -m msc_multiplexing four-corner status --output results/four-corner
code/.venv/bin/python -m msc_multiplexing four-corner summarize \
  --output results/four-corner --csv results/four-corner/gap_sweep.csv
```

Repeat the identical run command to resume. `--max-blocks 1` stops after one new committed block. Use `--method single` in a separate directory for the preserved original Single circuits and upstream decoder. The three error rates and d=3,5 are explicit choices.

Construction is checked against all four saved winner branches and their gap models. Default batching preserves the original 2,000,000-attempt units, split into 65,536-attempt blocks and one shorter block. Source, model, decoder masks/scales, and seeds are pinned. The CSV distinguishes unsmoothed N/K attempts from the figure coordinate (N+1)/(K+1).

## Scope and historical records

Compressed circuit inputs reproduce the selected verified circuits and policies; they do not repeat the historical optimization search. Decoder models are regenerated and checked against saved identities. Full-layout costs include failed attempts, IC, same-site Escape and ten memory cycles, with the required postselection/flag decisions and final 20 dB gap retained. Speedup compares mean completion rounds, not software wall-clock times.

The scientific scope remains the Clifford/Y proxy with ideal zero-duration loser resets. These checks are not T-state fidelity certificates, proofs of physical circuit distance D, or optimal-capacity claims. See the root README and input-specific READMEs for details.

The previous public tree is commit `7833cca5adcf2561366e7ba533796b1296788d9e`. It retains old exploration scripts, snapshots, intermediate figures, and evidence paths in Git history. This cleanup does not rewrite history. A full clone therefore remains larger than a shallow clone.

The current release has no runtime dependence on old local worktrees, manuscript PDFs, raw historical shot caches, AI sessions, or temporary solver files.
