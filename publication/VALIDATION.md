# Release validation — December 30, 2026

The checks below use the release inputs and pinned environment on Linux x86_64 with Python 3.12. They run ordinary Python processes and do not call AI services.

| Check | Result | Scope |
| --- | --- | --- |
| Frozen circuits | 12 passed | Ten layouts, 253 physical branches, rate policies and structural consistency |
| Full-layout experiment regression | 13 passed | Native seeded replay of four sampler types at D=15, p=0.1%; stored 80-arm statistics and 40 comparisons; checkpoint integrity and resume |
| Four-corner regression | 16 passed | Six d/p cases, exact circuit and decoder identities, native sample-count replay, interrupted execution and corruption detection |
| Final figure regression | 7 passed | Figures 7, 11, 12 and 13; approved PNG bytes and tight PDF bounds |
| Escape construction regression | 56 passed | Reflected geometry and existing construction behavior |

The independent small simulations exercise execution and accounting; they do not replace the published fixed-N samples or establish new statistical precision. This release retains the Clifford/Y-proxy validation scope described in [REPRODUCING.md](REPRODUCING.md).

## Clean-clone verification

A fresh shallow clone of candidate commit `55b5529ad518ce7c6e302132df87a45bd23e25be` was installed into a newly created Python 3.12 virtual environment using `requirements-lock.txt`, followed by `pip install --no-deps -e .`.

- `pip check`: no broken requirements.
- `./collab.sh check publication`: **88 passed in 378.27 seconds**.
- Tracked source and inputs remained unchanged after execution.
- Check identifier: `20261230-145459-591349`.

The later release additions restrict the Python version metadata to the tested 3.12 series, add the large-patch smoke regression and this validation record, and remove three unreferenced legacy illustrations. They do not change the tested experiment, circuit, decoder, statistical, or rendering implementations.

## Large-patch execution and final environment

The same clean clone was fast-forwarded to `6e9d24227a0c0c95e81733f69ae888325807b09c` and the editable package was reinstalled successfully. The additional check was:

```bash
./collab.sh check pytest-outer-diagnostic --target tests/test_publication_large_patch.py
```

It passed **5 checks in 131.98 seconds**: four shared checks and one new large-patch regression. The latter executed D=31, d=3 and 5, p=0.1% and 0.4%, and both methods: eight arms with four attempts each, totaling 32 attempts and 16 durable blocks. It checked interruption/resume, final raw reaccounting, and all four paired outputs. Six arms had zero accepted states; their undefined estimates and unbounded upper intervals were retained. No precision claim or pooling with the paper data was made.

Check identifier: `20261230-150401-419020`. The final dependency check again found no broken requirements, and the clone had no tracked modifications. The release test suite contains 89 distinct checks; the final added check was run separately from the already passing 88-check suite.

The complete multi-billion-attempt production experiments were not rerun during this source cleanup. Their stored sufficient statistics reproduce the published numerical results; the fresh runs above verify execution on independent small samples.
