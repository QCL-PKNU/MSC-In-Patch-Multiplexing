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

We now extend IC placement to **edges and the interior**, studying local IC distances **d = 3, 5** inside final patches of distance **D = 15, 19, 23, 27, 31**. Every selected location in the ten layouts below has passed IC and direct Escape validation, preserving the same state at the same location.

![Ten completed IC and same-state, same-location direct Escape layouts at a common physical scale](code/docs/ic_verified_ten_panel_20261210/en/ic_direct_escape_d3_d5_D15_D19_D23_D27_D31.png)

**Green:** full IC data/ancilla support whose IC and direct Escape are validated. If any IC passes, one passing site is selected uniformly for Escape. Site IDs are local to each panel. [Full-size PDF](code/docs/ic_verified_ten_panel_20261210/en/ic_direct_escape_d3_d5_D15_D19_D23_D27_D31.pdf).

| Local IC distance | D = 15 | D = 19 | D = 23 | D = 27 | D = 31 |
| --- | ---: | ---: | ---: | ---: | ---: |
| d = 3 | 12 | 20 | 24 | 48 | 72 |
| d = 5 | 5 | 8 | 16 | 20 | 28 |

Each panel is one completed, jointly compatible representative layout. The counts are not unions of sites from different completed or partially resolved layouts, and are not unrestricted maximum capacities. Search coverage differs across sizes, so these counts do not establish a capacity scaling law.

## Current validation status

As of **December 10, 2026**, all **72 d3 and 28 d5 D31 locations** have passed the complete winner-branch checks. Each final D31 layout has **1,000,000 noisy IC trials** and **10,000 adaptive trials**: **8,368 accepted for d3** and **7,081 for d5**, with **zero observed accepted logical errors** in both. Earlier layouts retain their original evidence; their samples are not combined with these runs.

Direct Escape connects the IC to the fixed final D region from the first graft, without moving the state or escaping through a smaller intermediate patch. Checks cover signed X/Y/Z state preservation, single DEM faults, and every rotated winner branch. The scope is the **Clifford/Y proxy**, depolarizing noise at **p = 10⁻⁴**, decoder gap **≥ 20**, and **ideal zero-duration loser resets**. The original d5 final static **k = 2** criterion is retained. Actual T-state fidelity and full physical circuit distance D are not certified; zero observed errors do not prove zero error probability.

[Site-level results](code/docs/ic_verified_ten_panel_20261210/sites.csv) · [Ten-panel report](code/docs/ic_verified_ten_panel_20261210/REPORT_EN.txt) · [D31 report](code/docs/ic_d31_extension_20261210/REPORT_EN.txt) · [Validation contract](code/docs/ic_inplace_direct_escape_20261208/contract.json)

## Run and reproduce

```bash
python3 -m venv code/.venv
code/.venv/bin/python -m pip install -r code/requirements-research.txt
./collab.sh check pytest-outer-diagnostic --target tests/test_publication_d31_release_20261210.py
```

This checks the saved evidence and regenerates the English ten-panel figure; it does not rerun the scientific experiments or add samples. For baseline checks, historical experiments, and repository structure, see the [reproduction guide](publication/REPRODUCING.md).

Built on the [original cultivation implementation](code/README.md); its [license](code/LICENSE) is preserved.
