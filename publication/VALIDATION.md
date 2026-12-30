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

Clean-clone installation and the combined release check are recorded below after completion.
