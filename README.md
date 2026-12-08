# MSC In-Patch Multiplexing

Research code and validation records for IC placement and direct Escape with the IC kept in place during magic-state cultivation. This project extends an existing cultivation implementation; its original documentation and license are preserved in [code/README.md](code/README.md) and [code/LICENSE](code/LICENSE).

**As of December 8, 2026: IC is validated at 141 sites; IC → direct Escape is validated at 39 sites, with 102 sites still incomplete.** Direct Escape has not been validated at every site. Experimental candidates and failed results are included to support reproducibility and further research.

| IC distance d | Final patch D | IC validated | Direct Escape validated | Direct Escape incomplete |
|---|---:|---:|---:|---:|
| 3 | 15 | 21 | 8 | 13 |
| 3 | 19 | 33 | 6 | 27 |
| 3 | 23 | 49 | 12 | 37 |
| 5 | 15 | 9 | 4 | 5 |
| 5 | 19 | 12 | 5 | 7 |
| 5 | 23 | 17 | 4 | 13 |
| Total | | 141 | 39 | 102 |

![Validated IC and direct Escape sites for d = 3, 5 and D = 15, 19, 23](code/docs/ic_escape_validation_map_20261208/en/validation_map_all.png)

Green marks sites with both IC and direct Escape validation; blue marks sites with IC validation only. Site IDs start at zero. See the [site-level CSV](code/docs/ic_escape_validation_map_20261208/en/sites.csv), [scalable PDF](code/docs/ic_escape_validation_map_20261208/en/validation_map_all.pdf), and [figure provenance](code/docs/ic_escape_validation_map_20261208/en/manifest.json).

Here, direct Escape keeps the IC at its original position and connects to the fixed final D region from the first graft. Routes that Escape through a smaller patch and then expand, or that transfer the state, are excluded from these counts. Validation refers to the saved state-preservation, single-fault, and winner-branch checks; it does not establish distance D for the complete physical circuit.

## Current research status

- [Latest results and research constraints](code/docs/ic_direct_escape_existing_structure_20261208/REPORT_EN.txt), [machine-readable status](code/docs/ic_direct_escape_existing_structure_20261208/STATUS.json)
- [Direct Escape validation contract](code/docs/ic_inplace_direct_escape_20261208/contract.json), [evidence routes by site](code/docs/ic_inplace_direct_escape_20261208/direct_only_routes.json)
- [Recorded check logs for the latest candidates](code/docs/ic_direct_escape_existing_structure_20261208/check_evidence/manifest.json)

The current constraint is to **modify only within the existing measurement structure**. The earlier proposal to add cat-verification measurements after coupling to data was not adopted or implemented. Historical files named `complete`, and earlier proposal documents, describe their scope at that time and do not supersede the current status above.

The latest changes to routes, gate order, and preparation-protection locations at three representative sites produced zero newly accepted circuits. All nine physical-circuit single-fault audits failed. One additional route avoiding counterexample qubits and three nearby-cat layouts failed during construction. The acceptance criterion remains `misdecoded == undetected == opposite_observable_collisions == 0`. Ideal preparation diagnostics or static-distance certificates alone do not qualify a physical circuit for acceptance.

## Setup and validation

Create a Python virtual environment on Linux. Historical environment notes are available in [SETUP_NOTES.md](SETUP_NOTES.md), and recorded package versions in [code/requirements-lock.txt](code/requirements-lock.txt). The [research dependencies](code/requirements-research.txt) add PySCIPOpt 6.3.0, the version used for the layout diagnostics. Some historical notes and raw records remain in Korean.

```bash
python3 -m venv code/.venv
code/.venv/bin/python -m pip install -r code/requirements-research.txt
./collab.sh check pytest --target tests/test_ic_direct_escape_existing_bridge_order_20261208.py::test_reverse_bridge_restores_all_borrowed_qubits
```

This command runs the baseline regression checks and verifies the ideal bridge operation. Five checks passed in the recorded run; the [log](publication/checks/20261208-180048-075279/pytest/stdout.log) is preserved. This is not a full Escape acceptance check.

Regenerate the English figures from the saved evidence with:

```bash
IC_ESCAPE_MAP_LANGUAGE=en ./collab.sh check pytest --target tests/test_ic_escape_validation_map_20261208.py
```

This checks the saved site and evidence records and writes the English figures to `code/docs/ic_escape_validation_map_20261208/en/`. Five checks passed in the [recorded English rendering run](publication/checks/20261208-220536-494876/pytest/stdout.log); no new circuit simulations were run.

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
