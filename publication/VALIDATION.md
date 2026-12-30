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

The later release additions restrict the Python version metadata to the tested 3.12 series and add the large-patch smoke regression and this validation record. They do not change the tested experiment, circuit, decoder, statistical, or rendering implementations.
