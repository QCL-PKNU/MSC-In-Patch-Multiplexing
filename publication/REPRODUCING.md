# Reproducing the research records

Run the commands below from the repository root. For the current validation scope, see the [project overview](../README.md) and [latest report](../code/docs/ic_direct_escape_existing_structure_20261208/REPORT_EN.txt).

## Setup and validation

Create a Python virtual environment on Linux. Historical environment notes are available in [SETUP_NOTES.md](../SETUP_NOTES.md), and recorded package versions in [code/requirements-lock.txt](../code/requirements-lock.txt). The [research dependencies](../code/requirements-research.txt) add PySCIPOpt 6.3.0, the version used for the layout diagnostics. Some historical notes and raw records remain in Korean.

```bash
python3 -m venv code/.venv
code/.venv/bin/python -m pip install -r code/requirements-research.txt
./collab.sh check pytest --target tests/test_ic_direct_escape_existing_bridge_order_20261208.py::test_reverse_bridge_restores_all_borrowed_qubits
```

This command runs the baseline regression checks and verifies the ideal bridge operation. Five checks passed in the recorded run; the [log](../publication/checks/20261208-180048-075279/pytest/stdout.log) is preserved. This is not a full Escape acceptance check.

Regenerate the English figures from the saved evidence with:

```bash
IC_ESCAPE_MAP_LANGUAGE=en ./collab.sh check pytest --target tests/test_ic_escape_validation_map_20261208.py
```

This checks the saved site and evidence records and writes the English figures to `code/docs/ic_escape_validation_map_20261208/en/`. Five checks passed in the [recorded English rendering run](../publication/checks/20261208-220536-494876/pytest/stdout.log); no new circuit simulations were run.

Run the physical checks for the research candidates as follows. These candidates currently fail the acceptance criterion, so failures are expected. These checks can take substantial time and memory, and rerunning them rewrites their result files.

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
