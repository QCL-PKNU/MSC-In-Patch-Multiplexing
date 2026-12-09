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

We now extend IC placement to **edges and the interior**, studying local IC distances **d = 3, 5** inside final patches of distance **D = 15, 19, 23**. The goal is direct Escape from every selected location while keeping the IC in place.

![IC and direct Escape validation across six generalized layouts](code/docs/ic_escape_validation_map_20261208/en/validation_map_all.png)

**Green:** IC and direct Escape validated. **Blue:** IC validated; direct Escape incomplete. Site IDs start at zero. [Full-size PDF](code/docs/ic_escape_validation_map_20261208/en/validation_map_all.pdf).

## Current validation status

As of **December 8, 2026**, across these six layouts: **141 IC sites validated; 39 direct Escape sites validated; 102 direct Escape sites remain incomplete.**

Direct Escape connects the IC to the fixed final D region from the first graft, without moving the state or escaping through a smaller intermediate patch. The saved checks cover state preservation, single faults, and winner branches; they do not prove distance D for the complete physical circuit. Generalization remains ongoing research.

[Site-level results](code/docs/ic_escape_validation_map_20261208/en/sites.csv) · [Latest report](code/docs/ic_direct_escape_existing_structure_20261208/REPORT_EN.txt) · [Validation contract](code/docs/ic_inplace_direct_escape_20261208/contract.json)

## Run and reproduce

```bash
python3 -m venv code/.venv
code/.venv/bin/python -m pip install -r code/requirements-research.txt
./collab.sh check pytest --target tests/test_ic_direct_escape_existing_bridge_order_20261208.py::test_reverse_bridge_restores_all_borrowed_qubits
```

This runs the baseline and ideal bridge checks. For full candidate audits, figure generation, and repository structure, see the [reproduction guide](publication/REPRODUCING.md).

Built on the [original cultivation implementation](code/README.md); its [license](code/LICENSE) is preserved.
