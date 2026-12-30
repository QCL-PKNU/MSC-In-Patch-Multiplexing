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

Here, **d** is the local IC distance, **D** is the final escaped-patch distance parameter, and **N** is the number of multiplexed IC sites. The table gives N for each evaluated layout.

![Placement principles and the ten verified layouts](code/docs/figures/geometry.png)

| Local IC distance | D = 15 | D = 19 | D = 23 | D = 27 | D = 31 |
| --- | ---: | ---: | ---: | ---: | ---: |
| d = 3 | 12 | 20 | 24 | 48 | 72 |
| d = 5 | 5 | 8 | 16 | 20 | 28 |

These are completed representative layouts, not maximum capacities or a theorem for arbitrary D. The d5, D15 layout includes a separately added central site. Corner protrusions belong to the original permitted geometry.

## Experiments

This repository compares Gidney's single-site MSC protocol with in-patch multiplexing in two experiment families.

| Experiment | Parameters | Quantities evaluated |
| --- | --- | --- |
| Four-corner multiplexing | d = 3, 5; D = 15; p = 0.05%, 0.1%, 0.2% | Logical error rate, attempts per accepted state, and correct/error output fractions per attempt |
| Full-layout multiplexing | d = 3, 5; D = 15, 19, 23, 27, 31; p = 0.1%, 0.2%, 0.3%, 0.4% | Mean qubit-rounds per accepted state and mean completion rounds |

The four-corner experiments study acceptance and logical errors as the decoder's confidence threshold changes. Logical error rate is the fraction of accepted outputs with an error. The correct and erroneous accepted-output fractions instead use all attempts as their denominator. The full-layout experiments study how the resource and completion-time trade-off depends on the layout and physical error rate p.

Full-layout accounting includes failed attempts, IC, same-position Escape, and ten subsequent memory cycles. A state is accepted only after the required checks and the final 20 dB gap threshold. Mean qubit-rounds and mean completion rounds are each calculated by dividing the accumulated cost or rounds by the number of accepted states.

- **Cost factor:** multiplexing / single-site mean qubit-rounds per accepted state.
- **Completion speedup:** single-site / multiplexing mean completion rounds.

For example, a cost factor of 3 and a speedup of 5 mean that multiplexing uses three times the qubit-rounds and one fifth of the completion rounds. Completion speedup measures circuit rounds, not simulation wall-clock time.

## Installation

Use **Python 3.12 on Linux**.

```bash
git clone --depth 1 https://github.com/QCL-PKNU/MSC-In-Patch-Multiplexing.git
cd MSC-In-Patch-Multiplexing
python3 -m venv code/.venv
code/.venv/bin/python -m pip install -r requirements-lock.txt
code/.venv/bin/python -m pip install --no-deps -e .
./collab.sh check publication
```

The validation command checks circuits, decoder inputs, statistical accounting, checkpoint recovery, and figure generation. See the [validation record](publication/VALIDATION.md) for the tested environment and scope.

## Analyze results and generate figures

The repository includes measured aggregates and exact sufficient statistics. These commands analyze the stored results and generate figures without collecting new samples:

```bash
code/.venv/bin/python -m msc_multiplexing plot --figure all --output results/figures
code/.venv/bin/python -m msc_multiplexing experiment analyze --out results/statistics
```

| Analysis | Output directory under `results/figures/` |
| --- | --- |
| Logical error rate versus attempts for the four-corner protocols (Figure 7) | `figure7/` |
| Correct and erroneous accepted outputs per attempt (Figure 11) | `figure11/` |
| Placement principles and the 253 verified sites (Figure 12) | `geometry/` |
| Qubit-rounds cost versus completion speedup for all ten full layouts (Figure 13) | `tradeoff/` |

The cost/speedup plot is available as `results/figures/tradeoff/Figure13_tight.pdf`. Extrapolated curves in Figures 7 and 11 are stored separately from measurements and are used only for display.

## Run new experiments

Run a small full-layout comparison using both single-site MSC and multiplexing, with a fixed sample plan and resumable checkpoints:

```bash
code/.venv/bin/python -m msc_multiplexing experiment run \
  --d 3 --D 15 --p 0.001 --shots 256 --block-size 128 --out results/smoke
code/.venv/bin/python -m msc_multiplexing experiment status --out results/smoke
code/.venv/bin/python -m msc_multiplexing experiment run --resume --out results/smoke
```

Here, `--shots 256` specifies 256 attempts per method. New samples are independent of the stored results and are never pooled into them. A small run verifies execution but can have few or no accepted states and does not provide the precision of the full experiments.

The [experiment and reproduction guide](publication/REPRODUCING.md) covers four-corner sampling, larger fixed-N runs, stopping/restarting, and output files. The full sample plans require substantial computing time and must be requested explicitly.

## Scientific scope

The simulations use the verified Clifford/Y proxy, original physical-noise and decoder policies, and ideal zero-duration loser resets.

The frozen full-layout inputs contain the selected optimized circuits and decoder policies. Reproduction executes those circuits; it does not repeat the historical optimization search or claim optimality. Actual T-state fidelity and full physical circuit distance D are not certified by these checks. Pointwise 95% intervals are retained without clipping. The S=C line compares two factors; it is not a universal economic break-even criterion.

## Source layout

- `code/src/msc_multiplexing/`: portable experiment, statistics, checkpoint, and plotting entry points.
- `code/src/cultiv/`, `code/src/gen/`, `code/src/latte/`: required circuit/decoder implementation and its dependencies.
- `reproduction/circuits/`: compressed selected circuit inputs and manifests.
- `reproduction/experiments/`: fixed sample plans and exact sufficient statistics.
- `reproduction/figures/`: figure renderers and their compact inputs.
- `tests/`: circuit, sampler, statistics, checkpoint, and figure validation.
- `results/`: local generated outputs, excluded from Git.

The original cultivation code's [license](code/LICENSE) is preserved.
