# MSC In-Patch Multiplexing

## What is MSC?

**Magic-state cultivation (MSC)** prepares high-fidelity magic states for non-Clifford gates through **injection → cultivation → escape**. We call the first two stages **IC**; Escape connects a surviving local state to the larger output patch.

## Why in-patch multiplexing?

Early MSC uses only part of the final patch, and rejected attempts must be retried. We use otherwise idle space for several IC attempts in parallel, then send one surviving candidate to Escape. The aim is fewer retries within the same patch footprint.

## Starting point: four corners

Our original design places one IC site at each corner. The four sites run IC in parallel; one survivor continues through the standard Escape path. If all four fail, the attempt restarts.

![Original four-corner protocol: parallel injection and cultivation, followed by one selected Escape path](code/docs/figures/readme/four_corner_multiplexing.png)

*Figure 3 from [Kim et al., arXiv:2605.03616v2](https://arxiv.org/html/2605.03616v2#S1.F3), reproduced unchanged under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

## Generalizing beyond corners

The current representative layouts place IC sites at corners, edges, and in the interior. Each selected site has a validated same-state, same-position Escape branch.

![Placement principles and the ten verified layouts](code/docs/figures/geometry.png)

| Local IC distance | D = 15 | D = 19 | D = 23 | D = 27 | D = 31 |
| --- | ---: | ---: | ---: | ---: | ---: |
| d = 3 | 12 | 20 | 24 | 48 | 72 |
| d = 5 | 5 | 8 | 16 | 20 | 28 |

These are completed representative layouts, not maximum capacities or a theorem for arbitrary D. The d5, D15 layout includes a separately added central site. Corner protrusions belong to the original permitted geometry.

## Reproduce the revised paper

The December 30 release separates executable experiments, compact scientific inputs, and the final figure renderers. Historical search attempts and discarded figure versions remain in Git history; they are not needed in the current checkout. The original introduction and four-corner illustration above are preserved.

Use **Python 3.12 on Linux**. A shallow clone downloads the cleaned current tree without the large historical research archive.

```bash
git clone --depth 1 https://github.com/QCL-PKNU/MSC-In-Patch-Multiplexing.git
cd MSC-In-Patch-Multiplexing
python3 -m venv code/.venv
code/.venv/bin/python -m pip install -r requirements-lock.txt
code/.venv/bin/python -m pip install --no-deps -e .
./collab.sh check publication
```

The check command runs Python tests only; it does not call an AI service. It checks frozen circuits, decoder inputs, scientific accounting, checkpoint recovery, and final figure generation. Small validation samples are independent of the published data. See the [release validation record](publication/VALIDATION.md) for the tested environment and scope.

Regenerate the final figures and the full-layout cost/completion statistics:

```bash
code/.venv/bin/python -m msc_multiplexing plot --figure all --output results/figures
code/.venv/bin/python -m msc_multiplexing experiment analyze --out results/statistics
```

| Output | Experiment represented |
| --- | --- |
| Figure 7 | LER versus attempts, four corners, D=15, p=0.05%, 0.1%, 0.2% |
| Figure 11 | Accepted errors and outputs per attempt for the same four-corner data |
| Figure 12 | Placement principles and the 253 verified sites |
| Figure 13 | Qubit-rounds cost versus completion speedup, all ten full layouts, p=0.1%–0.4% |

The compact measured aggregates reproduce the paper's results without repeating billions of samples. Figure 13's cropped publication PDF is `results/figures/tradeoff/Figure13_tight.pdf`. Extrapolated curves in Figures 7 and 11 are explicitly separated from measurements.

Run a small new full-layout comparison, with an immutable plan and resumable checkpoints:

```bash
code/.venv/bin/python -m msc_multiplexing experiment run \
  --d 3 --D 15 --p 0.001 --shots 256 --block-size 128 --out results/smoke
code/.venv/bin/python -m msc_multiplexing experiment status --out results/smoke
code/.venv/bin/python -m msc_multiplexing experiment run --resume --out results/smoke
```

The [reproduction guide](publication/REPRODUCING.md) covers four-corner resampling, full fixed-N runs, stopping/restarting, output files, and the scope of the validation. Large runs are explicit opt-ins and may take substantial time; smoke samples do not have the precision of the paper.

## Scientific scope

The published comparisons retain the verified Clifford/Y proxy, original physical-noise and decoder policies, and ideal zero-duration loser resets. Full-layout costs include failed attempts, IC, same-position Escape, and ten subsequent memory cycles, with the final gap threshold of 20 dB. Completion speedup is a ratio of mean completion rounds; it is not a wall-clock software benchmark.

The frozen full-layout inputs contain the selected optimized circuits and decoder policies. Reproduction executes those circuits; it does not repeat the historical optimization search or claim optimality. Actual T-state fidelity and full physical circuit distance D are not certified by these checks. Pointwise 95% intervals are retained without clipping. The S=C line compares two factors; it is not a universal economic break-even criterion.

## Source layout

- `code/src/msc_multiplexing/`: portable experiment, statistics, checkpoint, and plotting entry points.
- `code/src/cultiv/`, `code/src/gen/`, `code/src/latte/`: required circuit/decoder implementation and its dependencies.
- `reproduction/circuits/`: compressed selected circuit inputs and manifests.
- `reproduction/experiments/`: fixed sample plans and exact sufficient statistics.
- `reproduction/figures/`: one renderer and compact inputs for each final figure.
- `tests/`: runnable release regression tests, separated from historical research trials.
- `results/`: local generated outputs, excluded from Git.

The original cultivation code's [license](code/LICENSE) is preserved. [Release notes](publication/RELEASE_NOTES.md) describe the changes from the previous public snapshot.
