# Reproducing the research records

Run the commands below from the repository root. For the current validation scope, see the [project overview](../README.md), [ten-panel report](../code/docs/ic_verified_ten_panel_20261210/REPORT_EN.txt), and [D31 report](../code/docs/ic_d31_extension_20261210/REPORT_EN.txt).

## Setup and validation

Create a Python virtual environment on Linux. Historical environment notes are available in [SETUP_NOTES.md](../SETUP_NOTES.md), and recorded package versions in [code/requirements-lock.txt](../code/requirements-lock.txt). The [research dependencies](../code/requirements-research.txt) add PySCIPOpt 6.3.0, the version used for the layout diagnostics. Some historical notes and raw records remain in Korean.

```bash
python3 -m venv code/.venv
code/.venv/bin/python -m pip install -r code/requirements-research.txt
./collab.sh check pytest --target tests/test_ic_direct_escape_existing_bridge_order_20261208.py::test_reverse_bridge_restores_all_borrowed_qubits
```

This command runs the baseline regression checks and verifies the ideal bridge operation. Five checks passed in the recorded run; the [log](../publication/checks/20261208-180048-075279/pytest/stdout.log) is preserved. This is not a full Escape acceptance check.

Check the latest saved evidence and regenerate the English ten-panel figure with:

```bash
./collab.sh check pytest-outer-diagnostic --target tests/test_publication_d31_release_20261210.py
```

This publication check verifies the saved completion records and source/layout/circuit/trial hashes, then writes the English figures to `code/docs/ic_verified_ten_panel_20261210/en/`. It consumes the existing scientific evidence; rerunning IC sampling, exact-channel proofs, single-fault audits, or adaptive trials is not required. Rendering adds no samples.

The ten panels contain completed representative layouts: d3 counts **12, 20, 24, 48, 72** and d5 counts **5, 8, 16, 20, 28** at D = 15, 19, 23, 27, 31. Each panel is a single compatible layout, not a union of overlapping alternatives or partially resolved historical layouts. These counts are not unrestricted maxima or a capacity scaling law.

For D31, all **72 d3** and **28 d5** winner locations are validated. Each final layout has **1,000,000 IC samples** and **10,000 adaptive trials**, yielding **8,368** and **7,081** accepted trials respectively, with **zero observed accepted logical errors**. The frozen evidence is organized as follows:

| Result | Frozen layout | Circuit and winner evidence |
| --- | --- | --- |
| d3 D31, 72 sites | `code/docs/ic_d31_extension_20261210/layouts/d3_D31.json` | `code/docs/ic_d31_extension_20261210/validation/d3_D31/` |
| d5 D31, 28 sites | `code/docs/ic_d31_extension_20261210/compatible/layouts/d5_D31.json` | `code/docs/ic_d31_extension_20261210/compatible/validation/d5_D31/` |

Each evidence directory contains `ic_million.json`, `canonical_acceptance.json`, `jobs/` with accepted JSON/Stim pairs, `branch_validation.json`, and `branch_trials.npz`. Source manifests and check logs are preserved under `code/docs/ic_d31_extension_20261210/check_evidence/`. The original d5 28-site proposal exposed a fixed-logical/local-ancilla conflict; the final 28-site layout was reselected at design time and received a separate IC run. Keep these runs separate. Frozen layout JSON retains its original geometry-stage flags; completed validation records establish the final status.

The scope remains the Clifford/Y proxy at p = 10⁻⁴ with decoder gap ≥ 20 and ideal zero-duration loser resets. The original d5 final static k = 2 criterion is retained. Actual T-state fidelity and full physical circuit distance D are not certified, and zero observed errors do not establish zero error probability. The earlier d3 D15 record includes one accepted logical error; it is preserved in the comparison.

Historical figures and experiments remain available. To regenerate the older December 8 English map:

```bash
IC_ESCAPE_MAP_LANGUAGE=en ./collab.sh check pytest --target tests/test_ic_escape_validation_map_20261208.py
```

That map's 141 IC / 39 direct-Escape / 102 incomplete counts describe the earlier six layouts. They are not the current ten-panel totals. Its [recorded rendering log](../publication/checks/20261208-220536-494876/pytest/stdout.log) is preserved.

The following optional command reruns the physical audit of an earlier rejected bridge candidate. A failure is expected for that historical candidate and does not invalidate the completed layouts above. Scientific reruns can take substantial time and memory and overwrite their experiment output files.

```bash
./collab.sh check pytest-outer-diagnostic --target tests/test_ic_direct_escape_existing_bridge_order_20261208.py::test_reverse_bridge_physical
```

The `tests/` directory contains both passing regression checks and research checks that reject unresolved candidates. The full test suite is not claimed to pass. Use the existing `collab.sh check` runner for validation; these commands do not start model collaboration runs.

## Repository layout and reproducibility

- `code/src/`: circuit construction, validation, and decoding implementations
- `tests/`: research checks and artifact generators
- `code/docs/`: dated results, site maps, audit reports, and source snapshots from those runs
- `circuits/`, `stats.csv`, `code/assets/`: existing circuits and statistical data
- `code/.outer_snapshots/`, `code/.outer_locks/`: source snapshots and evidence for the outer-patch research. Despite the `locks` name, these directories contain records needed for validation.
- `publication/source_manifest.json`: SHA-256 hashes of the research files at initial publication preparation, the base commit, and relocated symlinks

The existing research history and evidence files are preserved. Virtual environments, ordinary Python caches, local model-session transcripts, and separately downloaded paper PDFs are excluded. The three types of directory symlinks in the source snapshots were converted to relative paths for use in another checkout; the hashed source bytes were preserved. Absolute paths in historical logs record the original execution locations. Some older research scripts also retain local temporary paths, so reproducing the full archive in a new environment requires adapting those paths and optional dependencies.
